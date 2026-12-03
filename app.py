import os
import secrets
import threading
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv

load_dotenv()  # must run before the src imports read os.environ

from fastapi import FastAPI, Form, Header, HTTPException, Request  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.templating import Jinja2Templates  # noqa: E402
from uvicorn import run as app_run  # noqa: E402

from src.constant.application import APP_HOST, APP_PORT  # noqa: E402
from src.constant.env_variable import TRAIN_API_TOKEN_ENV_KEY  # noqa: E402
from src.constant.prediction_pipeline import MAX_INPUT_CHARS  # noqa: E402
from src.logger import logging  # noqa: E402
from src.pipeline.prediction_pipeline import PredictionPipeline  # noqa: E402
from src.pipeline.train_pipeline import TrainPipeline  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:  # warm the model so the first visitor does not wait for the download
        await run_in_threadpool(PredictionPipeline.preload)
    except Exception:
        logging.exception("Model preload failed; it will be retried on the first prediction.")
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
_train_lock = threading.Lock()


def _page(request: Request, status_code: int = 200, **context):
    context.setdefault("context", False)
    return templates.TemplateResponse(request, "prediction.html", context, status_code=status_code)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"context": "Rendering"})


@app.get("/predict", response_class=HTMLResponse)
async def predict_form(request: Request):
    return _page(request)


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, input_text: str = Form("")):
    text = (input_text or "").strip()
    if not text:
        return _page(request, status_code=400, error="Enter a message to classify.")
    if len(text) > MAX_INPUT_CHARS:
        return _page(request, status_code=400, error=f"Messages are limited to {MAX_INPUT_CHARS:,} characters.", text=text)
    try:
        prediction = await run_in_threadpool(PredictionPipeline().run_pipeline, [text])
    except Exception:
        logging.exception("Prediction failed")  # details stay in the log, not in the browser
        return _page(request, status_code=500, error="The classifier is unavailable right now. Try again later.", text=text)
    return _page(request, context=True, prediction=int(prediction[0]), text=text)  # text: shown on the result slip


@app.post("/train")
async def train(x_train_token: Optional[str] = Header(default=None)):
    """Protected: send header  X-Train-Token: <value of TRAIN_API_TOKEN>.

    curl -X POST -H "X-Train-Token: $TRAIN_API_TOKEN" http://localhost:5001/train
    """
    expected = os.getenv(TRAIN_API_TOKEN_ENV_KEY)
    if not expected:
        raise HTTPException(status_code=503, detail=f"Training is disabled: set {TRAIN_API_TOKEN_ENV_KEY}.")
    if not x_train_token or not secrets.compare_digest(x_train_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Train-Token header.")
    if not _train_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A training run is already in progress.")
    try:
        summary = await run_in_threadpool(TrainPipeline().run_pipeline)  # does not block the event loop
        if summary.get("pushed"):
            PredictionPipeline.refresh()  # serve the new model without a restart
        return JSONResponse(summary)
    except Exception:
        logging.exception("Training failed")
        raise HTTPException(status_code=500, detail="Training failed; see the server log.")
    finally:
        _train_lock.release()


if __name__ == "__main__":
    # Local default is loopback; the Dockerfile sets APP_HOST=0.0.0.0.
    app_run(app, host=os.getenv("APP_HOST", APP_HOST), port=int(os.getenv("APP_PORT", APP_PORT)))
