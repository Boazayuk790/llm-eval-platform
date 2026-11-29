import pytest

from evalkit.compare import compare_reports


def row(qid, f1, error=None):
    return {
        "id": qid,
        "question": "q%s" % qid,
        "reference": "r",
        "prediction": "p",
        "f1": f1,
        "error": error,
    }


def report(*rows):
    return {"results": list(rows)}


def test_identical_reports_have_no_regressions():
    r = report(row(1, 1.0), row(2, 0.0))
    summary = compare_reports(r, r)["summary"]
    assert summary["regressions"] == 0
    assert summary["unchanged"] == 2


def test_f1_drop_is_a_regression():
    result = compare_reports(report(row(1, 1.0)), report(row(1, 0.0)))
    assert result["summary"]["regressions"] == 1
    assert result["rows"][0]["status"] == "regression"
    assert result["rows"][0]["delta_f1"] == pytest.approx(-1.0)


def test_f1_gain_is_an_improvement():
    result = compare_reports(report(row(1, 0.0)), report(row(1, 1.0)))
    assert result["summary"]["improvements"] == 1


def test_errored_rows_are_not_comparable():
    result = compare_reports(report(row(1, 1.0)), report(row(1, 0.0, error="429")))
    assert result["summary"]["not_comparable"] == 1
    assert result["summary"]["regressions"] == 0


def test_tolerance_ignores_small_drops():
    result = compare_reports(report(row(1, 1.0)), report(row(1, 0.95)), tolerance=0.1)
    assert result["summary"]["regressions"] == 0


def test_questions_missing_from_one_side_are_counted():
    result = compare_reports(report(row(1, 1.0), row(2, 1.0)), report(row(1, 1.0), row(3, 1.0)))
    assert result["summary"]["compared"] == 1
    assert result["summary"]["only_in_baseline"] == 1
    assert result["summary"]["only_in_candidate"] == 1