import json

import pytest

from evalkit.providers import Completion, MockProvider
from evalkit.runner import load_dataset, run_eval

ROWS = [
    {"id": 1, "question": "Capital of France?", "reference": "Paris"},
    {"id": 2, "question": "Capital of Nigeria?", "reference": "Abuja"},
]


class FixedProvider:
    name = "fixed"

    def complete(self, prompt):
        return Completion("Paris", 0.5, 100, 50)


class BrokenProvider:
    name = "broken"

    def complete(self, prompt):
        raise RuntimeError("down")


def test_run_eval_scores_mock_answers():
    mock = MockProvider({"Capital of France?": "Paris", "Capital of Nigeria?": "Lagos"})
    summary = run_eval(mock, ROWS)["summary"]
    assert summary["count"] == 2
    assert summary["accuracy"] == 0.5
    assert summary["errors"] == 0


def test_run_eval_computes_latency_tokens_and_cost():
    summary = run_eval(FixedProvider(), ROWS, price_in_per_1m=1.0, price_out_per_1m=2.0)["summary"]
    assert summary["mean_latency_s"] == pytest.approx(0.5)
    assert summary["total_input_tokens"] == 200
    assert summary["total_output_tokens"] == 100
    assert summary["cost_per_1000_requests"] == pytest.approx(0.2)


def test_provider_failure_is_recorded_not_raised():
    report = run_eval(BrokenProvider(), ROWS)
    assert report["summary"]["errors"] == 2
    assert report["summary"]["accuracy"] == 0.0
    assert "down" in report["results"][0]["error"]


def test_load_dataset_rejects_bad_rows(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"question": "no reference"}]))
    with pytest.raises(ValueError):
        load_dataset(bad)

class FlakyProvider:
    name = "flaky"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.calls < 3:
            raise RuntimeError("503 UNAVAILABLE")
        return Completion("Paris", 0.1, 10, 5)


def test_transient_errors_are_retried(monkeypatch):
    monkeypatch.setattr("evalkit.runner.time.sleep", lambda s: None)
    provider = FlakyProvider()
    report = run_eval(provider, ROWS[:1])
    assert provider.calls == 3
    assert report["summary"]["errors"] == 0
