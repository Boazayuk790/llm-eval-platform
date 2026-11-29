import argparse
import json
import sys
from pathlib import Path


def load_report(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_reports(baseline, candidate, tolerance=0.0):
    """Compare two reports question by question using the F1 score.

    A question is a regression if F1 dropped by more than `tolerance`.
    Rows that errored in either run are not_comparable.
    """
    base = {r["id"]: r for r in baseline["results"]}
    cand = {r["id"]: r for r in candidate["results"]}

    rows = []
    for qid in [i for i in base if i in cand]:
        b, c = base[qid], cand[qid]
        if b.get("error") or c.get("error"):
            status, delta = "not_comparable", None
        else:
            delta = c["f1"] - b["f1"]
            if delta < -tolerance:
                status = "regression"
            elif delta > tolerance:
                status = "improvement"
            else:
                status = "unchanged"
        rows.append(
            {
                "id": qid,
                "question": b["question"],
                "reference": b["reference"],
                "baseline_answer": b["prediction"],
                "candidate_answer": c["prediction"],
                "delta_f1": delta,
                "status": status,
            }
        )

    def count(name):
        return sum(1 for r in rows if r["status"] == name)

    summary = {
        "compared": len(rows),
        "regressions": count("regression"),
        "improvements": count("improvement"),
        "unchanged": count("unchanged"),
        "not_comparable": count("not_comparable"),
        "only_in_baseline": len([i for i in base if i not in cand]),
        "only_in_candidate": len([i for i in cand if i not in base]),
    }
    return {"summary": summary, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare two evaluation reports.")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args(argv)

    result = compare_reports(
        load_report(args.baseline), load_report(args.candidate), args.tolerance
    )
    print(json.dumps(result["summary"], indent=2))
    for row in result["rows"]:
        if row["status"] == "regression":
            print(
                "REGRESSION id=%s: %r -> %r (reference %r)"
                % (row["id"], row["baseline_answer"], row["candidate_answer"], row["reference"])
            )
    return 1 if result["summary"]["regressions"] else 0


if __name__ == "__main__":
    sys.exit(main())