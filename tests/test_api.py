import os

import pytest
from fastapi.testclient import TestClient

from evalkit.api import app, get_conn
from evalkit.db import connect, init_db

client = TestClient(app)
needs_db = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"), reason="DATABASE_URL not set"
)


def row(qid, f1):
    return {
        "id": qid, "question": "q%d" % qid, "reference": "r", "prediction": "p",
        "exact_match": 0.0, "f1": f1, "cosine": 0.0, "latency_s": 0.1,
        "input_tokens": 1, "output_tokens": 1, "cost": 0.0, "error": None,
    }


def report(f1):
    return {"summary": {"provider": "test"}, "results": [row(1, f1)]}


@pytest.fixture
def no_db():
    app.dependency_overrides[get_conn] = lambda: None
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def created_ids():
    ids = []
    connection = connect()
    init_db(connection)
    yield ids
    for run_id in ids:
        connection.execute("DELETE FROM runs WHERE id = %s", (run_id,))
    connection.commit()
    connection.close()


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_create_run_rejects_empty_results(no_db):
    response = client.post("/runs", json={"summary": {}, "results": []})
    assert response.status_code == 422


def test_create_run_rejects_negative_tokens(no_db):
    bad = report(1.0)
    bad["results"][0]["input_tokens"] = -1
    assert client.post("/runs", json=bad).status_code == 422


def test_compare_rejects_bad_tolerance(no_db):
    response = client.get("/compare?baseline=1&candidate=2&tolerance=5")
    assert response.status_code == 422


def test_evaluate_rejects_unknown_dataset(no_db):
    response = client.post("/evaluate", json={"dataset": "nope.json"})
    assert response.status_code == 400


def test_evaluate_rejects_path_traversal(no_db):
    response = client.post("/evaluate", json={"dataset": "../README.md"})
    assert response.status_code == 400


def test_evaluate_gemini_is_disabled_by_default(no_db, monkeypatch):
    monkeypatch.delenv("ALLOW_GEMINI_EVAL", raising=False)
    response = client.post("/evaluate", json={"provider": "gemini"})
    assert response.status_code == 403


@needs_db
def test_run_round_trip(created_ids):
    response = client.post("/runs", json=report(1.0))
    assert response.status_code == 201
    run_id = response.json()["id"]
    created_ids.append(run_id)
    fetched = client.get("/runs/%d" % run_id)
    assert fetched.status_code == 200
    assert fetched.json()["results"][0]["id"] == 1


@needs_db
def test_unknown_run_is_404(created_ids):
    assert client.get("/runs/999999").status_code == 404


@needs_db
def test_compare_via_api(created_ids):
    base = client.post("/runs", json=report(1.0)).json()["id"]
    cand = client.post("/runs", json=report(0.0)).json()["id"]
    created_ids.extend([base, cand])
    result = client.get("/compare?baseline=%d&candidate=%d" % (base, cand)).json()
    assert result["summary"]["regressions"] == 1


@needs_db
def test_evaluate_with_mock_saves_a_run(created_ids):
    response = client.post("/evaluate", json={"provider": "mock"})
    assert response.status_code == 201
    body = response.json()
    created_ids.append(body["id"])
    assert body["summary"]["count"] == 10
    assert body["summary"]["accuracy"] == 0.0