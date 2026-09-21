# LegalLLMs

A multi-provider RAG assistant for asking questions about legal contracts. Upload a contract (or try the bundled sample), and an agentic loop retrieves the relevant clauses, calls tools to pull more context when needed, and answers with validated citations back to the source text.

> Pilot software — answers are not legal advice, and data may be reset during testing.

## Local development

```bash
python -m venv .venv
.venv\Scripts\activate        # or `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
copy .env.example .env        # or `cp` on macOS/Linux
```

Edit `.env` and set at least one provider API key (Groq's free tier is the quickest to get running — https://console.groq.com). `.env.example` documents every environment variable this app reads, including the public-pilot safety-net vars (`PUBLIC_PROVIDERS_ONLY`, `MAX_UPLOAD_MB`, `SESSION_TTL_DAYS`, `LOGIN_ATTEMPT_LIMIT`/`SIGNUP_ATTEMPT_LIMIT`/`AUTH_ATTEMPT_WINDOW_SECONDS`).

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
