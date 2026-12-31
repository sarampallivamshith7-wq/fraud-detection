import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine

from api.db import database_url
from api.routes import alerts, transactions
from src.model_store import load_model

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model, app.state.info = load_model(os.getenv("MODEL_VERSION", "v1"))
    except Exception:
        logger.exception("Could not load the model")
    yield


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)
app.state.engine = create_engine(database_url(), hide_parameters=True)
app.state.model = app.state.info = None
app.include_router(transactions.router)
app.include_router(alerts.router)


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, error: RequestValidationError):
    # leave out the submitted values, which could include a card number
    details = [{"field": e["loc"][-1], "problem": e["msg"]} for e in error.errors()]
    return JSONResponse({"detail": details}, status_code=422)


@app.get("/api/v1/health")
def health():
    loaded = app.state.model is not None
    return {"status": "ok" if loaded else "no model",
            "model_version": app.state.info["version"] if loaded else None}
