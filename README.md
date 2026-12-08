# llm-eval-platform

A small Python tool that asks an LLM a set of questions, scores each answer against a reference answer, and records latency and token counts. It is the evaluation engine for a larger model-evaluation project (see Limitations for what is not built).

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

## Compare runs (regression check)

```bash
python -m evalkit.compare reports/old.json results/new.json
```

Questions are matched by id and flagged as a regression if F1 dropped, an improvement if it rose. Rows where either call failed are set aside as "not comparable", so a quota error is never counted as a regression. The command exits with code 1 if anything regressed.

## API and database (Docker)

```bash
docker compose up --build
```

Starts PostgreSQL and the FastAPI service (http://127.0.0.1:8001, interactive docs at `/docs`). Endpoints: `GET /health`, `POST /runs`, `GET /runs`, `GET /runs/{id}`, `GET /compare?baseline=&candidate=`, `POST /evaluate`. Reports are validated with Pydantic. `/evaluate` only accepts datasets inside `data/`, and Gemini evaluation is disabled unless the server sets `ALLOW_GEMINI_EVAL=1`.

To run the tests with the database, point `DATABASE_URL` at it. On my Windows setup the connection hung until I added `?sslmode=disable&gssencmode=disable` to the URL; this is a local workaround. Without `DATABASE_URL`, the database tests are skipped.

## Dashboard

```bash
pip install -r requirements-dashboard.txt
API_URL=http://127.0.0.1:8001 streamlit run dashboard.py
```

Shows a run's metrics, a table of wrong answers, failed calls listed separately from wrong answers (accuracy is shown over answered questions only), a two-run comparison, and CSV and Markdown downloads. It runs locally and reads data through the API.

CI (GitHub Actions) runs all tests against a real Postgres service and builds the Docker image.
## Limitations

- Only 10 questions: this shows the pipeline works. It is not a benchmark, and the numbers say little about model quality.
- Exact match is strict and does not understand units or paraphrases.
- TF-IDF cosine is fit on just two short texts per comparison, so it cannot detect paraphrases and is a weak signal.
- Only Gemini and a mock provider are implemented. Redis, Celery, embeddings, MLflow, role-based access and Kubernetes are not built.
- Cost per 1,000 requests reports 0 unless prices are passed; no prices are hardcoded.
- Free-tier quotas are per model and can be low. When tested on 2026-11-29, some models allowed only 20 requests per day, which caused failed runs. Limits may change.
- A single run per model: no repeated trials, so no measure of run-to-run variation.
- In my run, exact match marked `100°C` wrong against the reference `100`, even though the answer is correct.
- The API and dashboard have no authentication. `/evaluate` runs synchronously and blocks until finished.
- The dashboard is not containerized and runs locally only.
- CI runs the tests but does not yet fail a build when answers regress.
