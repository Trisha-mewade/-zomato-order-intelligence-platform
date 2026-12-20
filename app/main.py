from contextlib import asynccontextmanager
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
import json

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from src.features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_response
from mlops.monitoring import metrics


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "models"

ETA_MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"

LOG_DIR = ROOT_DIR / "logs"
PREDICTION_LOG_PATH = LOG_DIR / "predictions.jsonl"

LOG_LOCK = Lock()


# ---------------------------------------------------------
# 2. MODEL VERSION
# ---------------------------------------------------------

def get_model_version(model_path):

    file_hash = sha256(
        model_path.read_bytes()
    ).hexdigest()

    return file_hash[:12]


# ---------------------------------------------------------
# 3. STRUCTURED PREDICTION LOGGING
# ---------------------------------------------------------

def write_prediction_log(
    endpoint,
    model_version,
    prediction,
    confidence,
    latency_ms,
    error_type=None
):
    """
    Write prediction metadata only.
    Raw requests and personal information are never stored.
    """

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    log_entry = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(float(latency_ms), 4)
    }

    if error_type is not None:
        log_entry["error_type"] = error_type

    with LOG_LOCK:

        with open(
            PREDICTION_LOG_PATH,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    log_entry,
                    allow_nan=False
                ) + "\n"
            )


# ---------------------------------------------------------
# 4. REQUEST VALIDATION
# ---------------------------------------------------------

class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="allow")

    restaurant_id: int
    order_ts: str
    city: str

    items: int = Field(ge=1)

    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)

    weather: Literal[
        "clear",
        "rain",
        "heavy_rain"
    ]

    payment_mode: str

    promo_used: int = Field(ge=0, le=1)
    is_value_outlier: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=2000
    )


# ---------------------------------------------------------
# 5. LOAD MODELS ONCE AT STARTUP
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    if not ETA_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"ETA model not found: {ETA_MODEL_PATH}"
        )

    if not CANCEL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Cancellation model not found: {CANCEL_MODEL_PATH}"
        )

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Cancellation threshold file not found: {THRESHOLD_PATH}"
        )

    app.state.eta_pipeline = joblib.load(
        ETA_MODEL_PATH
    )

    app.state.cancel_pipeline = joblib.load(
        CANCEL_MODEL_PATH
    )

    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        threshold_data = json.load(file)

    app.state.cancel_threshold = float(
        threshold_data["threshold"]
    )

    app.state.eta_version = get_model_version(
        ETA_MODEL_PATH
    )

    app.state.cancel_version = get_model_version(
        CANCEL_MODEL_PATH
    )

    app.state.support_assistant = None

    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    description=(
        "API for delivery ETA prediction, cancellation risk "
        "and customer support."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# ---------------------------------------------------------
# 6. HELPER FUNCTIONS
# ---------------------------------------------------------

def request_to_dataframe(request):

    request_data = request.model_dump()

    return pd.DataFrame([request_data])


def get_support_assistant():

    if app.state.support_assistant is None:

        from src.support_service import SupportAssistant

        app.state.support_assistant = SupportAssistant()

    return app.state.support_assistant


# ---------------------------------------------------------
# 7. ROOT ENDPOINT
# ---------------------------------------------------------

@app.get("/")
def welcome():

    return {
        "message": (
            "Welcome to the Zomato Order Intelligence API"
        )
    }


# ---------------------------------------------------------
# 8. HEALTH ENDPOINT
# ---------------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# ---------------------------------------------------------
# 9. MODEL INFORMATION ENDPOINT
# ---------------------------------------------------------

@app.get("/info")
def info():

    return {
        "project": "Zomato Order Intelligence Platform",

        "models": {
            "eta": {
                "name": "ETA Prediction Pipeline",
                "version": app.state.eta_version,
                "features": (
                    NUMERIC_FEATURES
                    + CATEGORICAL_FEATURES
                )
            },

            "cancel_risk": {
                "name": "Cancellation Risk Pipeline",
                "version": app.state.cancel_version,
                "features": (
                    NUMERIC_FEATURES
                    + CATEGORICAL_FEATURES
                ),
                "threshold": app.state.cancel_threshold
            }
        }
    }


# ---------------------------------------------------------
# 10. ETA PREDICTION ENDPOINT
# ---------------------------------------------------------

@app.post("/predict/eta")
def predict_eta(request: PredictionRequest):

    start_time = perf_counter()

    try:

        input_df = request_to_dataframe(request)

        prediction = float(
            app.state.eta_pipeline.predict(
                input_df
            )[0]
        )

    except Exception as error:

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        metrics.record_error(latency_ms)

        write_prediction_log(
            endpoint="/predict/eta",
            model_version=app.state.eta_version,
            prediction=None,
            confidence=None,
            latency_ms=latency_ms,
            error_type=type(error).__name__
        )

        raise

    latency_ms = (
        perf_counter() - start_time
    ) * 1000

    metrics.record_prediction(
        latency_ms=latency_ms,
        endpoint="/predict/eta"
    )

    write_prediction_log(
        endpoint="/predict/eta",
        model_version=app.state.eta_version,
        prediction=prediction,
        confidence=None,
        latency_ms=latency_ms
    )

    return {
        "eta_minutes": prediction,
        "model_version": app.state.eta_version
    }


# ---------------------------------------------------------
# 11. CANCELLATION RISK ENDPOINT
# ---------------------------------------------------------

@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: PredictionRequest):

    start_time = perf_counter()

    try:

        input_df = request_to_dataframe(request)

        probabilities = (
            app.state.cancel_pipeline.predict_proba(
                input_df
            )
        )

        cancel_probability = float(
            probabilities[0][1]
        )

        threshold = app.state.cancel_threshold

        flagged = (
            cancel_probability >= threshold
        )

        confidence = max(
            cancel_probability,
            1 - cancel_probability
        )

        prediction = {
            "cancel_probability": cancel_probability,
            "flagged": bool(flagged)
        }

    except Exception as error:

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        metrics.record_error(latency_ms)

        write_prediction_log(
            endpoint="/predict/cancel-risk",
            model_version=app.state.cancel_version,
            prediction=None,
            confidence=None,
            latency_ms=latency_ms,
            error_type=type(error).__name__
        )

        raise

    latency_ms = (
        perf_counter() - start_time
    ) * 1000

    metrics.record_prediction(
        latency_ms=latency_ms,
        endpoint="/predict/cancel-risk",
        flagged=flagged
    )

    write_prediction_log(
        endpoint="/predict/cancel-risk",
        model_version=app.state.cancel_version,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms
    )

    return {
        "cancel_probability": cancel_probability,
        "flagged": bool(flagged),
        "threshold": threshold,
        "model_version": app.state.cancel_version
    }


# ---------------------------------------------------------
# 12. CUSTOMER SUPPORT ENDPOINT
# ---------------------------------------------------------

@app.post("/support/ask")
def support_ask(request: SupportRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    # Step 1: Apply the existing Part D input guard.
    input_guard_result = check_input(question)

    input_guard_decision = {
        "level1": input_guard_result["level1"],
        "level2": input_guard_result["level2"],
        "combined": input_guard_result["combined"]
    }

    if input_guard_result["combined"] == "BLOCK":

        return {
            "answer": (
                "I can't process this request because it "
                "contains a potentially unsafe instruction."
            ),
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_guard_decision,
                "retrieval_guard": "NOT_RUN",
                "output_guard": "NOT_RUN"
            }
        }

    # Step 2: Run the existing Part D retrieval pipeline.
    try:

        assistant = get_support_assistant()

        support_result = assistant.ask(question)

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=(
                "The support retrieval service is unavailable."
            )
        ) from error

    answer = support_result["answer"]

    refused = bool(
        support_result["refused"]
    )

    # Step 3: Apply the existing Part D output guard.
    sanitized_answer = sanitize_response(answer)

    output_changed = (
        sanitized_answer != answer
    )

    safe_sources = []

    for source in support_result.get("sources", []):

        safe_source = dict(source)

        if "text" in safe_source:

            safe_source["text"] = sanitize_response(
                safe_source["text"]
            )

        safe_sources.append(safe_source)

    return {
        "answer": sanitized_answer,
        "refused": refused,
        "sources": safe_sources,

        "guardrail_decisions": {
            "input_guard": input_guard_decision,

            "retrieval_guard": (
                "REFUSED"
                if refused
                else "ALLOWED"
            ),

            "similarity": support_result.get(
                "similarity"
            ),

            "similarity_threshold": 0.25,

            "output_guard": (
                "SANITIZED"
                if output_changed
                else "PASSED"
            )
        }
    }