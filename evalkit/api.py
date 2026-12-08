import os
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import Literal

from evalkit.compare import compare_reports
from evalkit.db import connect, init_db, load_run, save_run
from evalkit.providers import GeminiProvider, MockProvider
from evalkit.runner import load_dataset, run_eval

load_dotenv()
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@asynccontextmanager
async def lifespan(app):
    if os.getenv("DATABASE_URL"):
        try:
            with connect() as conn:
                init_db(conn)
        except psycopg.Error:
            pass
    yield


app = FastAPI(title="evalkit API", lifespan=lifespan)


def get_conn():
    try:
        conn = connect()
    except (RuntimeError, psycopg.Error):
        raise HTTPException(status_code=503, detail="Database unavailable.")
    try:
        yield conn
    finally:
        conn.close()


class ResultRow(BaseModel):
    id: int
    question: str = Field(min_length=1)
    reference: str
    prediction: str
    exact_match: float = Field(ge=0, le=1)
    f1: float = Field(ge=0)
    cosine: float = Field(ge=0)
    latency_s: float = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost: float = Field(ge=0)
    error: str | None = None


class Report(BaseModel):
    summary: dict
    results: list[ResultRow] = Field(min_length=1)


class EvaluateRequest(BaseModel):
    provider: Literal["mock", "gemini"] = "mock"
    model: str = "gemini-3.5-flash-lite"
    dataset: str = "factual_qa.json"
    label: str | None = None


def _load_or_404(conn, run_id):
    try:
        return load_run(conn, run_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="No run with id %d." % run_id)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/runs", status_code=201)
def create_run(report: Report, label: str | None = None, conn=Depends(get_conn)):
    run_id = save_run(conn, report.model_dump(), label=label)
    return {"id": run_id}


@app.get("/runs")
def list_runs(conn=Depends(get_conn)):
    with conn.cursor() as cur:
        cur.execute("SELECT id, created_at, provider, label FROM runs ORDER BY id")
        return [
            {"id": i, "created_at": c.isoformat(), "provider": p, "label": l}
            for i, c, p, l in cur.fetchall()
        ]


@app.get("/runs/{run_id}")
def get_run(run_id: int, conn=Depends(get_conn)):
    return _load_or_404(conn, run_id)


@app.get("/compare")
def compare(
    baseline: int,
    candidate: int,
    tolerance: float = Query(0.0, ge=0.0, le=1.0),
    conn=Depends(get_conn),
):
    return compare_reports(
        _load_or_404(conn, baseline), _load_or_404(conn, candidate), tolerance
    )


@app.post("/evaluate", status_code=201)
def evaluate(req: EvaluateRequest, conn=Depends(get_conn)):
    available = sorted(p.name for p in DATA_DIR.glob("*.json"))
    if req.dataset not in available:
        raise HTTPException(
            status_code=400, detail="Unknown dataset. Available: %s" % available
        )
    if req.provider == "gemini":
        if os.getenv("ALLOW_GEMINI_EVAL") != "1":
            raise HTTPException(
                status_code=403, detail="Gemini evaluation is disabled on this server."
            )
        try:
            provider = GeminiProvider(model=req.model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    else:
        provider = MockProvider()
    report = run_eval(provider, load_dataset(DATA_DIR / req.dataset))
    run_id = save_run(conn, report, label=req.label, dataset=req.dataset)
    return {"id": run_id, "summary": report["summary"]}