# Spam / Ham Detection

An end-to-end machine-learning project that classifies text messages (SMS and email) as **spam** or **ham**.
Training data comes from **MongoDB Atlas**, the champion model is stored in **AWS S3**, and a **FastAPI** app serves
predictions from the cloud-hosted model. A CSV file and a local model folder act only as **fallbacks**, so the project
keeps working if MongoDB or AWS is unavailable.

**Headline result** (2,048 held-out messages, 440 of them spam): **spam F1 0.964**, precision 0.974, recall 0.955,
macro F1 0.977, using a TF-IDF + LinearSVC pipeline that trains in under two minutes on one CPU core.

| Home | Result |
|---|---|
| ![Home page](docs/screenshots/home.jpg) | ![Spam result](docs/screenshots/result-spam.jpg) |
| ![Check page](docs/screenshots/check.jpg) | ![Mobile result](docs/screenshots/mobile-result.jpg) |

---

## Main path and fallbacks

| Part | Main path (default) | Fallback (only if the main path fails) |
|---|---|---|
| Training data | **MongoDB Atlas** | `notebooks/spamham.csv` |
| Model store | **AWS S3** | local folder `model_store/` |

Defaults are `DATA_SOURCE=auto` and `STORAGE_BACKEND=both`. Every `/train` response says what was actually used
(`data_source`, `data_fallback_reason`, `s3_state`, `storage`), so a fallback is never silent.

**Safety rule:** S3 is written only when the run could actually *see* what is in S3. If S3 cannot be checked while the new model
is compared with the production model, S3 may hold a better model, so the upload is skipped and only the local copy is
updated. A new model never overwrites production blindly. If S3 is reachable but empty while a local model exists (for example it was trained
before AWS was set up), that local model is copied up to S3 so S3 becomes the main store.

---

## Results

Dataset: about 10,000 SMS and email messages combined (10,162 rows, 10,151 after cleaning; about 79% ham, 21% spam).
Deterministic split: 8,103 train (20.5% spam) / 2,048 test (21.5% spam).

### Why not accuracy?

The data is imbalanced, so accuracy is misleading: a model that always answers "ham" is 78.5% accurate on the test split
but catches **no spam** (spam F1 = 0, macro F1 = 0.44). The project therefore reports:

| Metric | Meaning |
|---|---|
| Spam precision / recall / F1 | Quality on the class that matters |
| **Macro F1** | Ham-F1 and spam-F1 averaged with equal weight |
| Micro F1 | Pooled F1. **For two classes it is identical to accuracy**, so it cannot show imbalance; it is printed next to accuracy to make that visible |
| Confusion matrix | tn / fp / fn / tp |

### Held-out test results (LinearSVC)

| Spam F1 | Precision | Recall | Macro F1 | Micro F1 = Accuracy |
|---|---|---|---|---|
| **0.964** | 0.974 | 0.955 | **0.977** | 0.985 |

Confusion matrix: **420 of 440 spam caught**, 20 missed, **11 of 1,608 ham flagged** as spam.

### Model benchmark (5-fold cross-validation on the training split)

| Model | Spam F1 | Macro F1 | Accuracy |
|---|---|---|---|
| MultinomialNB | 0.919 | 0.949 | 0.966 |
| GaussianNB | 0.739 | 0.819 | 0.854 |
| **LinearSVC** (winner) | **0.947** | **0.967** | 0.978 |
| LogisticRegression | 0.942 | 0.964 | 0.976 |

GaussianNB needs dense arrays, so it is given a 5,000-word vocabulary (see `config/model.yaml`) to keep memory small;
it is included for the benchmark and ranks last on text. The winner is chosen by cross-validated spam F1. The test split is
used only for reporting and for the promotion decision, never for model selection. With 440 spam messages in the test set,
differences of about 0.01 F1 between models are within noise (my estimate).

---

## Architecture

```mermaid
flowchart LR
    DB[("MongoDB Atlas<br/>main data source")] --> ING["Data ingestion<br/>clean + deterministic split"]
    CSV["CSV file<br/>fallback"] -.->|"only if MongoDB fails"| ING
    ING --> VAL["Data validation<br/>schema, labels, overlap, report.json"]
    VAL -->|"checks fail"| STOP["Stop"]
    VAL --> TR["Data transformation<br/>label encoding"]
    TR --> TRAIN["Model trainer<br/>TF-IDF + classifier<br/>4 models, 5-fold grid search"]
    TRAIN --> EVAL["Model evaluation<br/>vs production model"]
    EVAL -->|"not better by margin"| KEEP["Keep production model"]
    EVAL -->|"better"| PUSH["Model pusher"]
    PUSH --> S3[("AWS S3<br/>main model store")]
    PUSH -.->|"local copy; the only copy if S3 fails"| LOCAL[("Local folder<br/>model_store/")]
    S3 --> API["FastAPI app<br/>/predict"]
    LOCAL -.->|"only if S3 fails"| API
```

| Stage | What it does |
|---|---|
| **Data ingestion** | Reads MongoDB (CSV only as fallback), keeps `Message` and `Label`, normalises labels, drops empty rows, duplicates and messages with conflicting labels, then splits train/test by a **SHA-1 hash of the message text**, so a message never changes side when the dataset grows |
| **Data validation** | Hard checks (schema columns, no missing values, allowed labels, at least 500 training rows, both classes in both splits, **no train/test overlap**) stop the run. A light distribution check (spam share and median length, train vs test) only warns. Everything is written to `report.json` |
| **Data transformation** | Encodes labels (ham = 0, spam = 1) and writes the model-ready files |
| **Model trainer** | One scikit-learn `Pipeline` per candidate: custom text cleaning + TF-IDF (1-2 grams) + classifier. Grid-searches MultinomialNB, GaussianNB, LinearSVC and LogisticRegression from `config/model.yaml` with 5-fold CV and picks the best by spam F1. Fails if the best CV F1 is below 0.90 |
| **Model evaluation** | Scores the new model and the current production model on the **same** test split. The new model is promoted only if its spam F1 beats production by more than 0.01 |
| **Model pusher** | Saves the accepted model to S3 and to the local folder, following the safety rule above; seeds an empty S3 from the local model |
| **Prediction** | The API loads the model once (S3 first, local copy as fallback), caches it, and serves predictions |

### Key design decisions

- **TF-IDF lives inside the model pipeline.** The same text cleaning and vocabulary are used in training, evaluation and the
  live API, so there is no train/serve skew. TF-IDF is also re-fitted inside each cross-validation fold, so nothing leaks
  from validation folds.
- **Sparse end to end** for every model except GaussianNB. The saved model is about 4 MB and predicts in well under a millisecond.
- **Safe promotion.** A new model replaces production only if it is clearly better, and S3 is never written blindly.
- **Fallbacks are explicit.** `DATA_SOURCE` and `STORAGE_BACKEND` can force MongoDB-only, S3-only, or the local alternatives.

---

## Quick start (Windows PowerShell; on Linux/macOS use `source .venv/bin/activate`)

Requires Python 3.10 or newer.

```powershell
git clone https://github.com/farhank1212/SpamHam_Detection_Project.git
cd SpamHam_Detection_Project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Connect MongoDB Atlas and AWS S3 (main path)

1. **MongoDB Atlas:** create a free cluster and a database user, and add your IP under *Network Access*.
2. **AWS S3:** create a bucket (set its name in `src/constant/s3_bucket.py`; names are globally unique) and an IAM user with this
   policy (replace the bucket name if you changed it):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    { "Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": "arn:aws:s3:::spamhamdetection" },
    { "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": "arn:aws:s3:::spamhamdetection/*" }
  ]
}
```

3. **Create a `.env` file** (never commit it):

```
MONGO_DB_URL="<your Atlas connection string>"
AWS_ACCESS_KEY_ID="<IAM access key id>"
AWS_SECRET_ACCESS_KEY="<IAM secret>"
AWS_DEFAULT_REGION="<region of your bucket, e.g. ap-south-1>"
TRAIN_API_TOKEN="<a long random string>"
```

Generate the token with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

4. **Check both connections** (prints PASS / FAIL with the usual fix; never prints secrets):

```powershell
python check_connections.py
```

5. **Load the data into MongoDB** (a CSV with columns `Message` and `Label`, `ham` or `spam`, at `notebooks/spamham.csv`;
   the dataset is not included in the repository):

```powershell
python upload_data_mongoDB.py --replace
```

### No MongoDB or AWS account? Run on the fallbacks

Use this `.env` instead; nothing else changes:

```
DATA_SOURCE="csv"
STORAGE_BACKEND="local"
TRAIN_API_TOKEN="<a long random string>"
```

### 2. Run it

**Tests** (28 tests, no network needed; MongoDB and S3 are faked in memory):

```powershell
python -m unittest discover -s tests -t . -v
```

**Start the app** (leave this terminal open):

```powershell
python app.py
```

At first start the log says the model could not be preloaded. That is expected until you train.

**Train** from a second terminal:

```powershell
$token = ((Get-Content .env | Where-Object { $_ -match '^\s*TRAIN_API_TOKEN\s*=' }) -replace '^\s*TRAIN_API_TOKEN\s*=\s*','' -replace '"','').Trim()
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5001/train -TimeoutSec 900 -Headers @{ "X-Train-Token" = $token }
```

Linux/macOS: `curl -X POST -H "X-Train-Token: $TRAIN_API_TOKEN" http://127.0.0.1:5001/train`

It takes about two minutes and returns a JSON summary: the model, spam F1 / macro F1 / micro F1, the confusion matrix, whether the
model was promoted, and which data source and model store were used.

**Predict.** Open <http://127.0.0.1:5001/predict> and paste a message.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `MONGO_DB_URL` | — | MongoDB Atlas connection string (database `SpamHam_Detection`, collection `EmailSMS_data`) |
| `DATA_SOURCE` | `auto` | `auto` = MongoDB, CSV only if MongoDB fails; `mongo` = MongoDB only (errors stop the run); `csv` = CSV only |
| `CSV_DATA_PATH` | `notebooks/spamham.csv` | CSV used by the fallback |
| `STORAGE_BACKEND` | `both` | `both` = S3 main store with local fallback; `s3` = S3 only (errors stop the run); `local` = local folder only |
| `LOCAL_MODEL_DIR` | `model_store` | Folder for the local model copy |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | — | Optional; leave both out to use an IAM role / default AWS credentials |
| `AWS_DEFAULT_REGION` | — | Region of your S3 bucket |
| `TRAIN_API_TOKEN` | — | Required to call `POST /train` (the endpoint is disabled without it) |
| `APP_HOST`, `APP_PORT` | `127.0.0.1`, `5001` | Bind address and port |

## API

| Method and path | Purpose |
|---|---|
| `GET /` | Home page |
| `GET /predict`, `POST /predict` | Web form and classification (messages up to 20,000 characters) |
| `POST /train` | Runs the full pipeline. Needs header `X-Train-Token`; one run at a time |
| `GET /health` | Liveness check |

## Project structure

```
app.py                      FastAPI app (web UI, /train, /health)
check_connections.py        Verifies MongoDB Atlas and AWS S3 from .env
upload_data_mongoDB.py      Loads the CSV into MongoDB
config/                     model.yaml (models, grids, TF-IDF), schema.yaml
src/
  components/               data_ingestion, data_validation, data_transformation,
                            model_trainer, model_evaluation, model_pusher
  pipeline/                 train_pipeline, prediction_pipeline
  ml/                       text_preprocessing, dense, metric, model/s3_estimator
  cloud_storage/            aws_storage, local_storage, dual_storage
  configuration/            AWS and MongoDB clients
  constant/ entity/         settings, config and artifact dataclasses
  data_access/ utils/ logger/ exception/
templates/ static/          web pages, styles and a small script
tests/                      28 end-to-end tests with in-memory fakes
docs/screenshots/           images used in this README
```

Each training run writes its files to `artifact/<timestamp>/` (cleaned data, validation `report.json`, model, training report).
Logs go to `logs/spamham.log`.

## Docker

```powershell
docker build -t spamham .
docker run -d -p 5001:5001 --env-file .env.docker -v spamham_models:/app/model_store spamham
```

Docker does not strip quotes from env files, so write `KEY=value` lines without quotes in `.env.docker`. No secrets are baked into the image.

## Limitations

- The dataset mixes SMS (short) and email (long) messages; results on other kinds of text are untested.
- Evaluation uses one fixed 80/20 split plus cross-validation; there is no external test set.
- The validation "drift" check compares only spam share and median length between train and test. It is not a statistical drift test against past data.
- Models are pickled: anyone who can write to the S3 bucket or the model folder can run code in the app. Restrict access.
- Free tiers have limits: Atlas free clusters pause after inactivity and AWS free plans end. The fallbacks exist for that reason.
- The Docker image and a CI pipeline have not been verified end to end yet.
- `flowchart/` holds the original design diagrams. They predate the rework (they show TF-IDF in the transformation stage, R² evaluation and
  drift detection), so the diagram above is the current one.

## Roadmap

- GitHub Actions workflow that runs the tests on every push
- Verify and document the Docker build
- S3 versioning and a short model card

[CHANGES.md](CHANGES.md) lists every change made when the pipeline was reworked.

## Author

**Farhan Ahmad Khan** — [GitHub](https://github.com/farhank1212) · [LinkedIn](https://www.linkedin.com/in/farhankhan121202)
