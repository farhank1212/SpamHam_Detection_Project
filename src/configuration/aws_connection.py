import os

import boto3

from src.constant.env_variable import (AWS_ACCESS_KEY_ID_ENV_KEY,
                                       AWS_DEFAULT_REGION,
                                       AWS_SECRET_ACCESS_KEY_ENV_KEY)


class S3Client:
    s3_client = None
    s3_resource = None

    def __init__(self, region_name: str = None):
        if S3Client.s3_resource is None or S3Client.s3_client is None:
            # BUG FIX: the constant AWS_DEFAULT_REGION is the NAME of the env
            # variable; it used to be passed to boto3 as if it were the region.
            region = region_name or os.getenv(AWS_DEFAULT_REGION)
            access_key_id = os.getenv(AWS_ACCESS_KEY_ID_ENV_KEY)
            secret_access_key = os.getenv(AWS_SECRET_ACCESS_KEY_ENV_KEY)

            kwargs = {}
            if region:
                kwargs["region_name"] = region
            if access_key_id and secret_access_key:
                kwargs["aws_access_key_id"] = access_key_id
                kwargs["aws_secret_access_key"] = secret_access_key
            elif access_key_id or secret_access_key:
                raise Exception(
                    f"Set both {AWS_ACCESS_KEY_ID_ENV_KEY} and {AWS_SECRET_ACCESS_KEY_ENV_KEY}, or neither "
                    "(then boto3 uses its default credential chain, e.g. an IAM role on EC2)."
                )

            S3Client.s3_resource = boto3.resource("s3", **kwargs)
            S3Client.s3_client = boto3.client("s3", **kwargs)
        self.s3_resource = S3Client.s3_resource
        self.s3_client = S3Client.s3_client
