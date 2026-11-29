import argparse
import json
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

from evalkit.metrics import exact_match, score_all, tfidf_cosine, token_f1
from evalkit.providers import GeminiProvider, MockProvider

PROMPT = "Answer with only the answer, no explanation.\nQuestion: {question}"


def load_dataset(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Dataset must be a non-empty list.")
    for row in data:
        if "question" not in row or "reference" not in row:
            raise ValueError("Every row needs 'question' and 'reference'.")
    return data


RETRYABLE = ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED")


def complete_with_retry(provider, prompt, retries=2, base_delay=10):
    for attempt in range(retries + 1):
        try:
            return provider.complete(prompt)
        except Exception as exc:
            transient = any(code in str(exc) for code in RETRYABLE)
            if attempt == retries or not transient:
                raise
            time.sleep(base_delay * (attempt + 1))

def run_eval(provider, dataset, price_in_per_1m=0.0, price_out_per_1m=0.0):
    results = []
    for i, row in enumerate(dataset, 1):
        print("[%d/%d] %s" % (i, len(dataset), row["question"]), flush=True)
        error = None
        text, latency, tokens_in, tokens_out = "", 0.0, 0, 0
        try:
            c = complete_with_retry(provider, PROMPT.format(question=row["question"]))
            text, latency = c.text.strip(), c.latency_s
            tokens_in, tokens_out = c.input_tokens, c.output_tokens
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        ref = row["reference"]
        cost = (
            tokens_in * price_in_per_1m / 1_000_000
            + tokens_out * price_out_per_1m / 1_000_000
        )
        results.append(
            {
                "id": row.get("id"),
                "question": row["question"],
                "reference": ref,
                "prediction": text,
                "exact_match": exact_match(text, ref),
                "f1": token_f1(text, ref),
                "cosine": tfidf_cosine(text, ref),
                "latency_s": latency,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "cost": cost,
                "error": error,
            }
        )

    n = len(results)
    scores = score_all(
        [r["prediction"] for r in results], [r["reference"] for r in results]
    )
    ok_latencies = [r["latency_s"] for r in results if r["error"] is None]
    total_cost = sum(r["cost"] for r in results)
    summary = {
        **scores,
        "provider": provider.name,
        "errors": sum(1 for r in results if r["error"]),
        "mean_latency_s": statistics.mean(ok_latencies) if ok_latencies else 0.0,
        "total_input_tokens": sum(r["input_tokens"] for r in results),
        "total_output_tokens": sum(r["output_tokens"] for r in results),
        "total_cost": total_cost,
        "cost_per_1000_requests": total_cost / n * 1000,
    }
    return {"summary": summary, "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run an evaluation.")
    parser.add_argument("--provider", choices=["mock", "gemini"], default="mock")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--dataset", default="data/factual_qa.json")
    parser.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    parser.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    parser.add_argument("--out", default="results/latest.json")
    args = parser.parse_args(argv)

    load_dotenv()
    provider = MockProvider() if args.provider == "mock" else GeminiProvider(model=args.model)
    report = run_eval(provider, load_dataset(args.dataset), args.price_in, args.price_out)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Full results saved to {out}")


if __name__ == "__main__":
    main()