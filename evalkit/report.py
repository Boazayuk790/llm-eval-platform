def split_results(results):
    answered = [r for r in results if not r.get("error")]
    errored = [r for r in results if r.get("error")]
    wrong = [r for r in answered if r["exact_match"] < 1.0]
    return answered, errored, wrong


def failure_analysis(report):
    """Separate failed calls from wrong answers.

    Accuracy is also given over answered questions only, so a quota or
    overload error is not counted as the model being wrong.
    """
    results = report["results"]
    answered, errored, wrong = split_results(results)
    accuracy = (
        sum(r["exact_match"] for r in answered) / len(answered) if answered else None
    )
    return {
        "total": len(results),
        "answered": len(answered),
        "errors": len(errored),
        "wrong": len(wrong),
        "accuracy_on_answered": accuracy,
        "errored_rows": errored,
        "wrong_rows": wrong,
    }


def markdown_report(run_id, report, comparison=None):
    summary = report["summary"]
    analysis = failure_analysis(report)
    acc = analysis["accuracy_on_answered"]
    lines = [
        "# Evaluation report: run %s" % run_id,
        "",
        "- Provider: %s" % summary.get("provider", "unknown"),
        "- Questions: %d (answered %d, errors %d)"
        % (analysis["total"], analysis["answered"], analysis["errors"]),
        "- Exact match over answered questions: %s"
        % ("n/a" if acc is None else "%.2f" % acc),
        "- Mean F1 (errors count as 0): %.2f" % summary.get("mean_f1", 0.0),
        "- Mean latency: %.2f s" % summary.get("mean_latency_s", 0.0),
        "",
        "## Wrong answers (%d)" % analysis["wrong"],
        "",
    ]
    for r in analysis["wrong_rows"]:
        lines.append(
            "- Q%s %s | reference: %s | answer: %s"
            % (r["id"], r["question"], r["reference"], r["prediction"])
        )
    lines += ["", "## Failed calls, not scored (%d)" % analysis["errors"], ""]
    for r in analysis["errored_rows"]:
        lines.append("- Q%s %s | %s" % (r["id"], r["question"], str(r["error"])[:120]))
    if comparison:
        s = comparison["summary"]
        lines += [
            "",
            "## Comparison",
            "",
            "- Regressions: %d, improvements: %d, unchanged: %d, not comparable: %d"
            % (s["regressions"], s["improvements"], s["unchanged"], s["not_comparable"]),
        ]
        for row in comparison["rows"]:
            if row["status"] == "regression":
                lines.append(
                    "- Q%s regressed: %s -> %s (reference %s)"
                    % (row["id"], row["baseline_answer"], row["candidate_answer"], row["reference"])
                )
    return "\n".join(lines) + "\n"