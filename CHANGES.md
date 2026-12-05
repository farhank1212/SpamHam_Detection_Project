# Corrected code: what changed and how to use it

Verified here: 8 end-to-end tests pass (fake MongoDB/S3), and a full run on your real
`spamham.csv` (10,162 rows). **Not run here:** `app.py` under FastAPI/uvicorn, real MongoDB,
real S3, `docker build` (none are available in my sandbox). `app.py` and the templates
were only compile/render-checked, so smoke-test them once on your machine.

## Measured on your data (80/20 deterministic split, 8,103 train / 2,048 test)
| | |
|---|---|
| Best model (by 5-fold CV F1) | LinearSVC, C=3, class_weight=balanced (CV F1 0.947; NB 0.919, LogReg 0.942) |
| Held-out test, spam class | F1 0.964, precision 0.975, recall 0.955 |
| Plain baseline (raw TF-IDF 10k + LinearSVC), same split | F1 0.937 |
| Short messages (<300 chars) / long (>=300) | F1 0.949 / 0.980 |
| Training time (1 CPU) | 64 s (all 3 models, 5-fold grid search) |
| Model file | 3.9 MB, loads once, 0.4 ms per prediction |

## Design change in one paragraph
TF-IDF (+ text cleaning) now lives **inside one sklearn Pipeline** with the classifier. It is fitted
on sparse matrices inside each CV fold, and the single pickle that goes to S3 carries its own
cleaning and vocabulary, so the API cannot disagree with training. NLTK, `neuro_mf`, `evidently`
and the dense `.toarray()` matrices are gone. I could not benchmark NLTK stemming here (NLTK is not
installed in my sandbox), so I cannot say stemming would not help; the numbers above are what this
design achieves.

## Fixes (old problem -> fix)
| Problem | Fix |
|---|---|
| Raw text hit a vectorizer trained on stemmed text | Cleaning is part of the pickled pipeline |
| Dense matrices (~2.8 GB train array; 200-330 MB pickle) | Sparse end to end; 3.9 MB model |
| Model downloaded from S3 on **every** request | Loaded once, cached; refreshed after a push |
| Unseeded split; S3 model compared on rows it trained on | Deterministic hash split: a message never changes side |
| S3 errors treated as "no model" -> overwrote production | Errors propagate; only a truly absent key means "first run" |
| Accuracy-style floor 0.6 (always-ham scores 79%) | Floor 0.90 on CV F1 of the spam class |
| 0.02 threshold defined but unused | Applied: new F1 must beat production F1 by 0.01 |
| Hardcoded trainer metrics (0.8/0.8/0.9) | Real test-split precision / recall / F1 |
| `weighted` metrics; `total_cost` template leftover | Spam-class binary metrics; leftover removed |
| Validation never stopped the pipeline; no drift report | Hard checks stop the run; `report.json` written (see note) |
| AWS region passed as the literal string "AWS_DEFAULT_REGION" | Reads the env var; falls back to IAM role / default chain |
| `raise (e, sys)` -> TypeError hid the real error | `raise SpamhamException(...)` |
| Upload script read the wrong env var; re-run doubled data | Reads `MONGO_DB_URL`; refuses to duplicate (`--replace`) |
| `spamham_data` wrapper bug; `"na"` rewrite of message text | Fixed / removed |
| Public GET `/train` (anyone could retrain + push), blocked event loop | `POST /train` + `X-Train-Token`, disabled if unset, runs in a thread, one at a time, honest result |
| `/predict`: one-line input, leaked exception text, wide-open CORS | `<textarea>`, input limits, generic error, CORS removed |
| Timestamp fixed at import -> every `/train` reused one folder | Fresh config per run |
| Artifacts written inside `src/` | `artifact/<timestamp>/` at project root |
| Secrets baked into the Docker image; EOL Python 3.8; reinstall on every edit | Runtime env vars, Python 3.11, cached dependency layer, non-root, healthcheck |
| Nested "Error ... [Error ...]" messages; DEBUG logs without rotation | Single wrapped message; INFO, rotating file + stdout |

Note on "drift": the new check compares train vs test spam share and median length and only warns.
It is not a statistical drift test against past data; describe it that way in interviews.

## Apply it
1. Copy the files into your project. **Delete** `src/ml/model/estimator.py`,
   `config/prediction_schema.yml`, and `train_and_export.py` (superseded; it also used Windows paths).
   `requirements.txt` no longer has `-e .`; run from the project root (or `pip install -e .`).
2. New venv, Python 3.11: `pip install -r requirements.txt`.
3. `.env` (plain `KEY="value"` lines, no prose lines):
   `MONGO_DB_URL`, `AWS_DEFAULT_REGION` (the bucket's real region), `AWS_ACCESS_KEY_ID` /
   `AWS_SECRET_ACCESS_KEY` (omit both on EC2 with an IAM role), and the new
   `TRAIN_API_TOKEN` (`python -c "import secrets; print(secrets.token_urlsafe(32))"`).
4. `python upload_data_mongoDB.py --replace`
5. Tests: `python -m unittest discover -s tests -t . -v`
6. Run: `python app.py`, then train:
   `curl -X POST -H "X-Train-Token: $TRAIN_API_TOKEN" http://localhost:5001/train`
7. Docker: `docker build -t spamham .` and
   `docker run -d -p 5001:5001 --env-file .env.docker spamham`
   (`.env.docker` = the same variables **without quotes**; Docker keeps quotes literally.)
8. S3: the model key is now `spamham_model_v2.pkl`, so the first run counts as "no production
   model". The old `model.pkl` (old wrapper class) can be deleted.

## Git hygiene
```
git rm -r --cached artifacts          # the folder is currently committed
```
Add to `.gitignore`: `artifacts/`, `artifact/`, `logs/`, `*.pkl`, `*.npy`, `.env.*`.
Consider committing `notebooks/` (EDA is your best portfolio material) and fixing `.dockerignore`
with the one included here (the old one had typos and missed `.venv`).

## Still true / limitations
- A pickle from S3 runs code when loaded: restrict who can write to the bucket and enable versioning.
- The dataset mixes SMS and email (about 2/3 of rows are short); the model is solid on both, but
  100% of its training distribution is those two sources.
- README, architecture diagrams and the PDF still describe the old design (CountVectorizer/TF-IDF
  mix, R2, drift detection, CI/CD). Update them to match this code before an interview.
- Still no `.github/workflows`; add a workflow or drop the CI/CD claim.

---

## Update 2: imbalance-aware metrics + AWS and local storage together

### Metrics (data is ~79% ham, so accuracy alone is misleading)
Every model is scored with all of these (cross-validation and the held-out test split):
| Metric | Meaning |
|---|---|
| `f1_score`, `precision_score`, `recall_score` | the **spam** class only |
| `macro_f1_score` | ham-F1 and spam-F1 averaged with equal weight (drops when spam is handled badly) |
| `micro_f1_score` | pooled F1. **For two classes this equals accuracy exactly**, so it cannot expose imbalance; it is shown next to `accuracy` to make that visible |
| `confusion_matrix` | `{"tn", "fp", "fn", "tp"}` |

Quote **spam F1** and **macro F1** in interviews. A model that always says "ham" scores 80% accuracy
and micro F1, but 0.0 spam F1 and 0.44 macro F1 (there is a test for exactly this).
`config/model.yaml` -> `refit: f1` picks the winner by spam F1; use `f1_macro` to pick by macro F1.

Measured on your data (2,048 test rows, 440 spam): spam F1 0.964, precision 0.975, recall 0.955,
macro F1 0.977, micro F1 = accuracy = 0.985. Confusion: 420 of 440 spam caught, 11 of 1,608 ham flagged.

### Storage: `STORAGE_BACKEND` in `.env`
| Value | Behaviour |
|---|---|
| `both` (default) | Saves to the local folder first, then S3. Reads S3 first, then the local copy. |
| `s3` | AWS only (strict: any S3 error stops the run) |
| `local` | Local folder only, no AWS (`LOCAL_MODEL_DIR`, default `model_store`) |

In `both` mode, if S3 fails (free plan ended, bad keys, no network) training still succeeds and the
response says so: `"storage": {"local": true, "s3": false, "s3_error": "..."}`. If S3 is unreachable
**and** no local model exists yet, the run stops with an instruction to set `STORAGE_BACKEND=local`
(it will not guess whether a production model exists). When your AWS plan ends, the local copy keeps
the API running with no code change; set `STORAGE_BACKEND=local` to silence the S3 warnings.
Add `model_store/` to `.gitignore`. In Docker mount a volume: `-v spamham_models:/app/model_store`.

Tests: 19 pass (`python -m unittest discover -s tests -t . -v`), including AWS-up, AWS-down,
upload-only failure, S3-client-cannot-be-created, and S3-up-but-empty cases.

---

## Update 3: train without MongoDB (`DATA_SOURCE`)

`DATA_SOURCE` in `.env` chooses where training data comes from:
| Value | Behaviour |
|---|---|
| `mongo` (default) | MongoDB only; any connection error stops the run |
| `csv` | `notebooks/spamham.csv` (or `CSV_DATA_PATH`); MongoDB is never contacted |
| `auto` | MongoDB first; if it is unreachable, falls back to the CSV and logs a warning |

The `/train` response includes `"data_source"` so you can always see what was really used.
MongoDB connection attempts now give up after 15 s instead of 30 s.

**Combining the two switches.** `STORAGE_BACKEND=both` refuses to run a FIRST training while S3 is
unreachable (for example AccessDenied) and no local model exists, because it cannot know whether a
better production model is already in S3. Use `STORAGE_BACKEND=local` until S3 works; after the first
local model exists, `both` keeps working even while S3 is denied (the local copy is the baseline).

Tests: 24 pass.

---

## Update 4: MongoDB and AWS S3 are the main path

- **Defaults:** `DATA_SOURCE=auto` (MongoDB first, CSV only if MongoDB fails) and `STORAGE_BACKEND=both`
  (S3 main store, local folder as fallback). Strict modes remain: `mongo`, `s3`.
- **Fallbacks are visible:** `/train` reports `data_source`, `data_fallback_reason`, `s3_state` and `storage`.
- **S3 is never overwritten blindly:** if S3 could not be checked during the comparison with the production
  model, the run saves locally and leaves S3 untouched.
- **Empty S3 + existing local model:** the local model is copied to S3 (seeding), even if the new model is not better.
- **GaussianNB is back in the benchmark** (dense step, 5,000-word vocabulary), next to MultinomialNB, LinearSVC and
  LogisticRegression. It ranks last (CV spam F1 0.739).
- **`check_connections.py`:** verifies MongoDB Atlas and AWS S3 (bucket, region, list/put/get permissions) and prints the fix for each FAIL.

Tests: 28 pass.
