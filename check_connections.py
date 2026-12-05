"""Check that the project's MAIN path works: MongoDB Atlas (data) and AWS S3 (model store).

    python check_connections.py

Prints PASS / FAIL for each step with the usual fix. Secrets are never printed.
If both pass, training and serving run on MongoDB + S3; the CSV / local-folder fallbacks
are then only a safety net.
"""
import os
import sys
import uuid

from dotenv import load_dotenv

load_dotenv()

from src.constant.database import COLLECTION_NAME, DATABASE_NAME  # noqa: E402
from src.constant.env_variable import (AWS_ACCESS_KEY_ID_ENV_KEY, AWS_DEFAULT_REGION,  # noqa: E402
                                       AWS_SECRET_ACCESS_KEY_ENV_KEY, DATA_SOURCE_ENV_KEY,
                                       MONGODB_URL_KEY, STORAGE_BACKEND_ENV_KEY)
from src.constant.s3_bucket import TRAINING_BUCKET_NAME  # noqa: E402
from src.constant.training_pipeline import MODEL_FILE_NAME  # noqa: E402


def ok(msg):
    print(f"  PASS  {msg}")
    return True


def bad(msg, fix=None):
    print(f"  FAIL  {msg}")
    if fix:
        print(f"        fix: {fix}")
    return False


def check_mongo() -> bool:
    print(f"MongoDB Atlas   (database {DATABASE_NAME}, collection {COLLECTION_NAME})")
    url = os.getenv(MONGODB_URL_KEY)
    if not url:
        return bad(f"{MONGODB_URL_KEY} is not set", f"add {MONGODB_URL_KEY}=\"...\" to .env")
    try:
        import certifi
        import pymongo

        client = pymongo.MongoClient(url, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=10000)
        client.admin.command("ping")
    except Exception as e:  # noqa: BLE001
        text = str(e)
        if "Authentication failed" in text or "bad auth" in text:
            return bad("login rejected", "wrong username or password in MONGO_DB_URL (Atlas > Database Access > Edit Password)")
        if "SSL handshake failed" in text or "TLSV1_ALERT" in text or "timed out" in text.lower():
            return bad("Atlas refused the connection",
                       "add your current IP in Atlas > Network Access. Find it with: Invoke-RestMethod https://api.ipify.org")
        if "getaddrinfo" in text or "DNS" in text:
            return bad("cluster name did not resolve",
                       "the free cluster is probably paused: Atlas > Database > Resume. Also check your internet/VPN")
        return bad(f"{type(e).__name__}: {text[:180]}")
    ok("connected (ping)")
    try:
        count = client[DATABASE_NAME][COLLECTION_NAME].count_documents({})
    except Exception as e:  # noqa: BLE001
        return bad(f"could not read the collection: {str(e)[:150]}", "the database user needs read access")
    if count == 0:
        return bad("collection is empty", "run: python upload_data_mongoDB.py --replace")
    return ok(f"{count:,} documents in the collection")


def _aws_kwargs() -> dict:
    kwargs = {}
    if os.getenv(AWS_DEFAULT_REGION):
        kwargs["region_name"] = os.getenv(AWS_DEFAULT_REGION)
    key, secret = os.getenv(AWS_ACCESS_KEY_ID_ENV_KEY), os.getenv(AWS_SECRET_ACCESS_KEY_ENV_KEY)
    if key and secret:
        kwargs.update(aws_access_key_id=key, aws_secret_access_key=secret)
    return kwargs


def check_s3() -> bool:
    print(f"AWS S3          (bucket {TRAINING_BUCKET_NAME}, region {os.getenv(AWS_DEFAULT_REGION) or 'not set'})")
    try:
        import boto3
        from botocore.exceptions import ClientError, NoCredentialsError
    except ImportError as e:
        return bad(f"boto3 is not installed ({e})", "pip install -r requirements.txt")

    if not os.getenv(AWS_DEFAULT_REGION):
        print("  note  AWS_DEFAULT_REGION is empty; set it to the bucket's region (for example ap-south-1)")
    kwargs = _aws_kwargs()
    if not (os.getenv(AWS_ACCESS_KEY_ID_ENV_KEY) and os.getenv(AWS_SECRET_ACCESS_KEY_ENV_KEY)):
        print("  note  no access keys in .env; trying boto3's default credentials (e.g. an IAM role)")

    try:
        who = boto3.client("sts", **kwargs).get_caller_identity()["Arn"]
        ok(f"credentials accepted as {who.split(':')[-1]}")
    except NoCredentialsError:
        return bad("no AWS credentials found", "set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env")
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in ("InvalidClientTokenId", "SignatureDoesNotMatch", "AuthFailure"):
            return bad("access key rejected", "the key is wrong, deactivated or deleted: create a new one in IAM")
        print(f"  note  could not read the caller identity ({code}); continuing")
    except Exception as e:  # noqa: BLE001
        print(f"  note  identity check skipped ({type(e).__name__})")

    s3 = boto3.client("s3", **kwargs)
    try:
        head = s3.head_bucket(Bucket=TRAINING_BUCKET_NAME)
        ok("bucket exists and is reachable")
        real = head.get("ResponseMetadata", {}).get("HTTPHeaders", {}).get("x-amz-bucket-region")
        configured = os.getenv(AWS_DEFAULT_REGION)
        if real and configured and real != configured:
            print(f"  note  the bucket is in {real} but AWS_DEFAULT_REGION is {configured}; set it to {real}")
    except ClientError as e:
        code = str(e.response.get("Error", {}).get("Code", ""))
        if code in ("404", "NoSuchBucket"):
            return bad(f"bucket '{TRAINING_BUCKET_NAME}' does not exist",
                       "create it in the S3 console (name must be globally unique), same region as AWS_DEFAULT_REGION; "
                       "if the name is taken, change TRAINING_BUCKET_NAME in src/constant/s3_bucket.py")
        if code in ("403", "AccessDenied"):
            return bad("access denied to the bucket (or the name belongs to someone else)",
                       "give the IAM user the policy shown below, or pick another bucket name")
        return bad(f"{code or type(e).__name__}")

    needed = {"s3:ListBucket": False, "s3:PutObject": False, "s3:GetObject": None}  # None = not tested yet
    probe = f"healthcheck/{uuid.uuid4().hex}.txt"
    try:
        s3.list_objects_v2(Bucket=TRAINING_BUCKET_NAME, Prefix=MODEL_FILE_NAME, MaxKeys=1)
        needed["s3:ListBucket"] = True
    except ClientError:
        pass
    try:
        s3.put_object(Bucket=TRAINING_BUCKET_NAME, Key=probe, Body=b"ok")
        needed["s3:PutObject"] = True
        needed["s3:GetObject"] = False  # now actually tested
        s3.get_object(Bucket=TRAINING_BUCKET_NAME, Key=probe)["Body"].read()
        needed["s3:GetObject"] = True
    except ClientError:
        pass
    finally:
        try:
            s3.delete_object(Bucket=TRAINING_BUCKET_NAME, Key=probe)  # tidy up; the app itself does not need this
        except Exception:  # noqa: BLE001
            if needed["s3:PutObject"]:
                print(f"  note  could not delete the test file {probe} (not required by the app)")

    all_ok = True
    for action, passed in needed.items():
        if passed is None:  # PutObject failed, so there was nothing to read back
            print(f"  skip  {action} (could not be tested: it needs PutObject first)")
            all_ok = False
        else:
            all_ok &= ok(action) if passed else bad(f"{action} is not allowed")
    if not all_ok:
        print('        fix: IAM > Users > your user > Add permissions > Create inline policy > JSON:')
        print('        {"Version": "2012-10-17", "Statement": [')
        print(f'          {{"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": "arn:aws:s3:::{TRAINING_BUCKET_NAME}"}},')
        print(f'          {{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": "arn:aws:s3:::{TRAINING_BUCKET_NAME}/*"}}]}}')
    return all_ok


def main() -> int:
    print(f"Settings: {DATA_SOURCE_ENV_KEY}={os.getenv(DATA_SOURCE_ENV_KEY) or 'auto (default)'}, "
          f"{STORAGE_BACKEND_ENV_KEY}={os.getenv(STORAGE_BACKEND_ENV_KEY) or 'both (default)'}\n")
    mongo_ok = check_mongo()
    print()
    s3_ok = check_s3()
    print()
    if mongo_ok and s3_ok:
        print("RESULT: MongoDB and S3 both work. The project runs on its main path (the fallbacks stay idle).")
        return 0
    parts = []
    if not mongo_ok:
        parts.append("training data would come from the CSV fallback")
    if not s3_ok:
        parts.append("the model would be kept in the local folder only")
    print("RESULT: not fully on the main path yet: " + " and ".join(parts) + ". Fix the FAIL lines above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
