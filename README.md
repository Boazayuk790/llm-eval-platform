# llm-eval-platform

A small Python tool that asks an LLM a set of questions, scores each answer against a reference answer, and records latency and token counts. It is the evaluation engine for a larger model-evaluation project (see Limitations for what is not built yet).

## Quickstart (no API key needed)

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m evalkit.runner --provider mock
```

The mock provider returns canned answers, so this checks the pipeline end to end offline. With no canned answers it scores 0, which only shows the plumbing works.

## Run against Gemini

Put a Google AI Studio key in a `.env` file (never commit it):

```
GEMINI_API_KEY=your-key
```

```bash
python -m evalkit.runner --provider gemini --model gemini-3.5-flash-lite
```

Optional flags: `--dataset`, `--out`, `--price-in`, `--price-out` (USD per 1M tokens; cost stays 0 unless you pass prices).

## How it works

- `data/factual_qa.json`: list of `{id, question, reference}` rows.
- `evalkit/providers.py`: a provider is anything with `complete(prompt)` that returns text, latency and token counts. Included: `MockProvider` and `GeminiProvider` (60-second timeout).
- `evalkit/runner.py`: asks each question, retries transient 503/504 errors twice, records any failure per row instead of stopping, and writes a JSON report.
- `evalkit/metrics.py`: exact match, word-overlap F1, and TF-IDF cosine similarity (scikit-learn). Answers are normalized first (case, punctuation, articles, Unicode forms like subscript digits).

## Real result (one saved run)

Report: `reports/gemini-3.5-flash-lite_2026-11-29.json`

| Model | Questions | Errors | Exact match | Mean F1 | Mean cosine | Mean latency |
|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 10 | 0 | 9 / 10 | 0.90 | 0.96 | 1.05 s |

The one exact-match miss is the answer `100°C` against the reference `100`. The answer is correct; strict matching counts the unit as a difference.

## Limitations

- Only 10 questions: this shows the pipeline works. It is not a benchmark, and the numbers say little about model quality.
- Exact match is strict and does not understand units or paraphrases.
- TF-IDF cosine is fit on just two short texts per comparison, so it cannot detect paraphrases and is a weak signal.
- Only Gemini and a mock provider are implemented. No regression comparison between model or prompt versions, no database, no API, no dashboard yet.
- Cost per 1,000 requests reports 0 unless prices are passed; no prices are hardcoded.
- Free-tier quotas are per model and can be low. When tested on 2026-11-29, some models allowed only 20 requests per day, which caused failed runs. Limits may change.
- A single run per model: no repeated trials, so no measure of run-to-run variation.
- In my run, exact match marked `100°C` wrong against the reference `100`, even though the answer is correct.
