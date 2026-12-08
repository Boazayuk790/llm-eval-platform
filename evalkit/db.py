import argparse
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

from evalkit.compare import compare_reports, load_report

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    provider TEXT NOT NULL,
    label TEXT,
    dataset TEXT,
    summary JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    question_id INTEGER NOT NULL,
    question TEXT NOT NULL,
    reference TEXT NOT NULL,
    prediction TEXT NOT NULL,
    exact_match DOUBLE PRECISION NOT NULL,
    f1 DOUBLE PRECISION NOT NULL,
    cosine DOUBLE PRECISION NOT NULL,
    latency_s DOUBLE PRECISION NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost DOUBLE PRECISION NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS results_run_id_idx ON results(run_id);
"""

RESULT_COLUMNS = [
    "question_id", "question", "reference", "prediction", "exact_match",
    "f1", "cosine", "latency_s", "input_tokens", "output_tokens", "cost", "error",
]


def connect(url=None):
    url = url or os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set.")
    return psycopg.connect(url)


def init_db(conn):
    conn.execute(SCHEMA)
    conn.commit()


def save_run(conn, report, label=None, dataset=None):
    results = report["results"]
    if any(r.get("id") is None for r in results):
        raise ValueError("Every result needs an 'id' to be saved.")
    summary = report["summary"]
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO runs (provider, label, dataset, summary) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (summary.get("provider", "unknown"), label, dataset, Jsonb(summary)),
        )
        run_id = cur.fetchone()[0]
        cur.executemany(
            "INSERT INTO results (run_id, question_id, question, reference, "
            "prediction, exact_match, f1, cosine, latency_s, input_tokens, "
            "output_tokens, cost, error) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            [
                (
                    run_id, r["id"], r["question"], r["reference"], r["prediction"],
                    r["exact_match"], r["f1"], r["cosine"], r["latency_s"],
                    r["input_tokens"], r["output_tokens"], r["cost"], r.get("error"),
                )
                for r in results
            ],
        )
    conn.commit()
    return run_id


def load_run(conn, run_id):
    with conn.cursor() as cur:
        cur.execute("SELECT summary FROM runs WHERE id = %s", (run_id,))
        row = cur.fetchone()
        if row is None:
            raise ValueError("No run with id %s" % run_id)
        cur.execute(
            "SELECT " + ", ".join(RESULT_COLUMNS) +
            " FROM results WHERE run_id = %s ORDER BY question_id",
            (run_id,),
        )
        results = [dict(zip(RESULT_COLUMNS, r)) for r in cur.fetchall()]
    for r in results:
        r["id"] = r.pop("question_id")
    return {"summary": row[0], "results": results}


def main(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(description="Store and compare evaluation runs.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_save = sub.add_parser("save", help="Save a report JSON file as a run")
    p_save.add_argument("report")
    p_save.add_argument("--label")
    p_save.add_argument("--dataset")

    sub.add_parser("list", help="List saved runs")

    p_cmp = sub.add_parser("compare", help="Compare two saved runs by id")
    p_cmp.add_argument("baseline", type=int)
    p_cmp.add_argument("candidate", type=int)
    p_cmp.add_argument("--tolerance", type=float, default=0.0)

    args = parser.parse_args(argv)

    with connect() as conn:
        init_db(conn)
        if args.command == "save":
            run_id = save_run(conn, load_report(args.report), args.label, args.dataset)
            print("Saved run id %d" % run_id)
            return 0
        if args.command == "list":
            with conn.cursor() as cur:
                cur.execute("SELECT id, created_at, provider, label FROM runs ORDER BY id")
                for run in cur.fetchall():
                    print("%s | %s | %s | %s" % run)
            return 0
        result = compare_reports(
            load_run(conn, args.baseline), load_run(conn, args.candidate), args.tolerance
        )
        print(__import__("json").dumps(result["summary"], indent=2))
        for row in result["rows"]:
            if row["status"] == "regression":
                print(
                    "REGRESSION id=%s: %r -> %r (reference %r)"
                    % (row["id"], row["baseline_answer"], row["candidate_answer"], row["reference"])
                )
        return 1 if result["summary"]["regressions"] else 0


if __name__ == "__main__":
    sys.exit(main())