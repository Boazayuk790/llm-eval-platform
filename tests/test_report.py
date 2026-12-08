import pytest

from evalkit.report import failure_analysis, markdown_report


def row(qid, exact, error=None, prediction="p"):
    return {
        "id": qid, "question": "q%d" % qid, "reference": "r",
        "prediction": prediction, "exact_match": exact, "f1": exact,
        "error": error,
    }


def report(*rows):
    return {"summary": {"provider": "test", "mean_f1": 0.5, "mean_latency_s": 1.0},
            "results": list(rows)}


def test_errors_are_separated_from_wrong_answers():
    a = failure_analysis(report(row(1, 1.0), row(2, 0.0), row(3, 0.0, error="429")))
    assert (a["total"], a["answered"], a["errors"], a["wrong"]) == (3, 2, 1, 1)


def test_accuracy_ignores_errored_rows():
    a = failure_analysis(report(row(1, 1.0), row(2, 0.0, error="503")))
    assert a["accuracy_on_answered"] == pytest.approx(1.0)


def test_accuracy_is_none_when_nothing_answered():
    a = failure_analysis(report(row(1, 0.0, error="429")))
    assert a["accuracy_on_answered"] is None


def test_markdown_lists_wrong_answers_and_failed_calls():
    text = markdown_report(7, report(row(1, 0.0, prediction="Lyon"), row(2, 0.0, error="429 quota")))
    assert "run 7" in text
    assert "answer: Lyon" in text
    assert "429 quota" in text


def test_markdown_includes_regressions_from_comparison():
    comparison = {
        "summary": {"regressions": 1, "improvements": 0, "unchanged": 0, "not_comparable": 0},
        "rows": [{"id": 1, "status": "regression", "baseline_answer": "Paris",
                  "candidate_answer": "Lyon", "reference": "Paris"}],
    }
    text = markdown_report(2, report(row(1, 1.0)), comparison)
    assert "Q1 regressed: Paris -> Lyon" in text