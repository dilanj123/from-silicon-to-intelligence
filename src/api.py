"""Phase 5: FastAPI serving for the earlier phases.

Run locally:
    pip install -r requirements-phase5.txt
    uvicorn src.api:app --port 8000
Then open http://127.0.0.1:8000/docs for the interactive API page.

Endpoints:
    GET  /health    is the service up, which model is loaded
    GET  /model     model card: data hash, features, limits
    POST /predict   classify 40 window features
    POST /ask       cited retrieval answer, or a refusal
    POST /agent     bounded agent request (writes disabled via HTTP)
    GET  /metrics   recorded results from every phase
"""

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import Service


app = FastAPI(title="from-silicon-to-intelligence")
# Backend is explicit configuration, defaulting to the numpy
# reference model. MODEL_BACKEND=onnx_fp32|onnx_int8 fails at
# startup if that artifact is missing (no silent fallback).
service = Service(backend=os.environ.get("MODEL_BACKEND", "numpy"))


class PredictRequest(BaseModel):
    features: list[float] = Field(max_length=40,
        description="40 window features, in FEATURE_NAMES order")


class AskRequest(BaseModel):
    question: str = Field(max_length=500)


class AgentRequest(BaseModel):
    request: str = Field(max_length=500)
    approve: bool = False


@app.get("/health")
def health():
    return service.health()


@app.get("/model")
def model():
    return service.model_card()


@app.post("/predict")
def predict(body: PredictRequest):
    try:
        return service.predict(body.features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


@app.post("/ask")
def ask(body: AskRequest):
    return service.ask(body.question)


@app.post("/agent")
def agent(body: AgentRequest):
    return service.run_agent(body.request)  # approve field ignored: caller cannot self-approve


@app.get("/metrics")
def metrics():
    return service.recorded_metrics()
