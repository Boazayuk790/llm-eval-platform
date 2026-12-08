import os

import pytest

from evalkit.compare import compare_reports
from evalkit.db import connect, init_db, load_run, save_run

pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"), reason="DATABASE_URL not set"
)


def make_report(f1_second):
    return {
        "summary": {"count": 2, "provider": "test"},
        "results": [
            {
                "id": 1, "question": "q1", "reference": "r1", "prediction": "p1",
                "exact_match": 1.0, "f1": 1.0, "cosine": 1.0, "latency_s": 0.5,
                "input_tokens": 10, "output_tokens": 2, "cost": 0.0, "error": None,
            },
            {
                "id": 2, "question": "q2", "reference": "r2", "prediction": "",
                "exact_match": 0.0, "f1": f1_second, "cosine": 0.0, "latency_s": 0.0,
                "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "error": "429",
            },
        ],
    }


@pytest.fixture
def conn():
    connection = connect()
    init_db(connection)
    yield connection
    connection.close()


def delete_run(conn, run_id):
    conn.execute("DELETE FROM runs WHERE id = %s", (run_id,))
    conn.commit()


def test_run_round_trips_through_postgres(conn):
    report = make_report(0.0)
    run_id = save_run(conn, report, label="test")
    try:
        loaded = load_run(conn, run_id)
        assert loaded["summary"] == report["summary"]
        assert loaded["results"] == report["results"]
    finally:
        delete_run(conn, run_id)


def test_rows_without_id_are_rejected(conn):
    report = make_report(0.0)
    report["results"][0]["id"] = None
    with pytest.raises(ValueError):
        save_run(conn, report)


def test_saved_runs_can_be_compared(conn):
    base_id = save_run(conn, make_report(1.0))
    cand_id = save_run(conn, make_report(0.0))
    try:
        result = compare_reports(load_run(conn, base_id), load_run(conn, cand_id))
        # row 2 errored in both runs, so it is set aside, not counted
        assert result["summary"]["not_comparable"] == 1
        assert result["summary"]["unchanged"] == 1
    finally:
        delete_run(conn, base_id)
        delete_run(conn, cand_id)