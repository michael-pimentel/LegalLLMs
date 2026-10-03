# LegalLLMs

A multi-provider RAG assistant for asking questions about legal contracts. Upload a contract (or try the bundled sample), and an agentic loop retrieves the relevant clauses, calls tools to pull more context when needed, and answers with validated citations back to the source text.

> Pilot software — answers are not legal advice, and data may be reset during testing.

## Run locally
1. `python -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`
2. `copy .env.example .env` and fill in at least one provider (details below)
3. `run-dev.bat` (cmd/PowerShell) or `./run-dev.sh` (Git Bash): activates `.venv`, sets `ENV=development` unless set, serves on port 8000
4. Open http://localhost:8000. Opening `static/index.html` directly (or via Live Server) won't work.

## Local development

```bash
python -m venv .venv
.venv\Scripts\activate        # or `source .venv/bin/activate` on macOS/Linux
pip install -r requirements-dev.txt   # dev + test deps; production images use requirements.txt
copy .env.example .env        # or `cp` on macOS/Linux
```

Edit `.env`. **Routing policy:** documents a user uploads are only ever sent to *paid* providers — set `PRIMARY_PROVIDER` and `FALLBACK_PROVIDER` (two different vendors: `anthropic`, `openai` or `deepseek`), each with its `<PROVIDER>_API_KEY`, `<PROVIDER>_MODEL` and per-million-token prices. Groq, NVIDIA and Cerebras (free tiers) may only serve the bundled sample contract, tried in that order (`SAMPLE_PROVIDERS`); if none is usable the sample reports "temporarily unavailable" and does **not** fall back to the paid providers. There are **no default model ids** (they get retired). At startup each provider is validated: its model must be listed **and** a 1-token probe call must succeed. Auth/billing/not-found failures disable the provider until restart; transient ones (429/5xx/timeouts) are re-probed after 1m, 5m, 15m, then hourly. `/api/health` (public, for the platform's health check) returns 200 `ok`, 200 `degraded` when no sample or no paid provider validates, and 503 only when the database, Chroma or the embedding model is broken. `/api/health/detail` (login required) lists each provider's state and reason.

To just try the app with the bundled sample contract, `GROQ_API_KEY` + `GROQ_MODEL` are enough (the sample works; `/api/health` reports `degraded`, `/api/health/detail` shows `paid_provider: fail`, and uploads are refused until a paid provider is configured). `.env.example` documents every environment variable, including the cost controls (`USER_DAILY_TOKEN_BUDGET`, `GLOBAL_DAILY_SPEND_CAP_USD`), retry/failover settings, and the abuse limits.

Run the web app:

```bash
python server.py
```

Then open http://localhost:8000, sign up, and either click "Try a sample contract" or upload your own PDF/DOCX/TXT.

There's also a CLI for local experimentation without the web layer, which ingests everything in `DATA_FOLDER` under one shared local owner:

```bash
python main.py --verbose --show-chunks
```

## Tests

```bash
pytest
```

Runs the automated suite under `tests/` (auth, rate limiting, chunking, citations, agent loop, tool executor, and multi-tenant owner isolation). `tests/smoke_*.py` and `tests/cross_provider_eval.py` are **not** part of this suite — they're manual scripts that hit live provider APIs (cost money, need real keys) and are run by hand when needed.

## Deployment

See [DEPLOY.md](DEPLOY.md) for the step-by-step Render deployment runbook.
