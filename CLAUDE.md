# CLAUDE.md — LegalLLMs

Multi-tenant contract Q&A for small businesses. Users upload contracts (PDF/DOCX/TXT)
or load a bundled sample, then ask questions; an agent loop retrieves chunks from
Chroma, may call two tools, and answers with validated citations. FastAPI + a static
frontend; SQLite (accounts, sessions, usage) and Chroma live on one disk.
`AUDIT.md` is the source of truth for known gaps.

## Layout
- `server.py` — routes, `/api/chat` orchestration, `/api/health`, `/api/config`, `ApiError`
  error codes, a global handler that turns unhandled exceptions into a JSON 500 (with
  the security headers). Uploads are staged and rejected, leaving no file or chunks and
  never replacing a same-named document: 422 `no_text` when no text is readable (scans),
  422 `unreadable_file` when the parser fails (damaged, password-protected, non-UTF-8 .txt).
- `auth.py` — users + bearer sessions (SQLite at `AUTH_DB_PATH`)
- `usage.py` — per-user daily token budget + global daily spend cap (same SQLite file)
- `agent/` — `loop.py` (retrieve → tools → answer, caps, citations, abstention),
  `prompts.py`, `logging.py` (JSONL request/decision log)
- `ingest/` — `parse_documents.py`, `chunking.py`, `embed_store.py` (`ChromaIngestor`, hybrid RRF)
- `providers/` — `base.py` (`ProviderError` kinds, `Usage`, error-body scrubbing),
  `openai_compatible_provider.py`, `anthropic_provider.py`, `ollama_provider.py`,
  `rate_limiter.py`, `registry.py` (routing policy + validation), `resilient.py`
  (retry, failover, metering)
- `tools/` — tool specs and the owner-scoped `ToolExecutor`
- `static/` — `index.html`, `app.js`, `style.css`
- `tests/` — pytest; `tests/_stubs.py` has `StubProvider`, `make_registry`, `FakeClock`

## Rule 1 (highest severity): tenant isolation
A cross-tenant leak is the worst possible bug in this product. Every read of user data
is scoped to the authenticated owner.
- `owner` comes only from `auth.get_current_user` (the bearer token), never from a
  request body, path or query string.
- Every Chroma `get`/`query` passes `where={"owner": owner}`; chunk ids are prefixed
  `owner:`. `get_chunk(id, owner)` must return None for another owner's id.
- Files live under `DATA_FOLDER/<owner>/`; always reduce user filenames to `Path(name).name`.
- Tools run through `ToolExecutor(ingestor, owner)`; citations are validated with
  `get_chunk(id, owner)` before they're returned.
- New endpoint, query or tool => add an isolation test (see `tests/test_embed_store.py`,
  `tests/test_server_endpoints.py`).

## Rule 2: data-routing policy (`providers/registry.py`)
- Uploaded documents (`DataClass.USER`): paid providers only — `PRIMARY_PROVIDER`, then
  `FALLBACK_PROVIDER` (`anthropic` | `openai` | `deepseek`, two different vendors).
- Bundled sample (`DataClass.SAMPLE`): free providers only — `SAMPLE_PROVIDERS`
  (default `groq,nvidia,cerebras`, tried in order). The sample NEVER falls back to paid
  providers; if none is usable the API returns 503 `sample_unavailable`.
- A request is SAMPLE class only when every chunk the owner has carries metadata
  `bundled=True`, which only `/api/sample-contract` sets. Never infer it from a filename.
- Enforced twice: `routable_handles()` offers only compliant providers, and
  `check_policy()` is re-asserted on every call in `ResilientProvider`. The web path must
  go through `ProviderRouter`; `create_provider()` is for the CLI and smoke scripts only.
- The client cannot pick the provider or model; the server ignores both fields.

## sample_only notice
`/api/documents`, `/api/upload` and `/api/sample-contract` return `sample_only` (same rule
as routing). While it's true, the UI shows "This demo uses free third-party AI providers
— don't enter confidential information here." above the chat input. Known gap: a
sample-only user's typed question still goes to the free providers.

## Cost controls (`usage.py`)
- `USER_DAILY_TOKEN_BUDGET` (tokens/user/UTC day) -> 429 `daily_budget`.
- `GLOBAL_DAILY_SPEND_CAP_USD` (USD per UTC DAY, paid calls only) -> 503 `at_capacity`.
  Per day, not per month: a $20/month budget is about 0.65. Missing/invalid -> $1/day
  fallback plus a startup WARNING (fail toward a small bill).
- Stored in the `usage_daily` table, so limits survive restarts. In-flight reservations
  are held in memory; always `settle()` in a `finally`. Failed calls are not charged.
- Paid providers must set `<P>_PRICE_INPUT_PER_MTOK` / `<P>_PRICE_OUTPUT_PER_MTOK` or they
  are disabled. Every call carries an output cap (`MAX_OUTPUT_TOKENS`);
  `REQUEST_TOKEN_CEILING` stops one question's tool loop.

## Provider validation and health
- Valid = the model is listed AND one 1-token probe succeeds. Probes run at startup and
  when re-enabling a transiently failed provider, never on a timer.
- 401/402/403, 404, model not listed, missing config -> disabled until restart (one
  WARNING, then quiet). 429/5xx/timeout/"overloaded" -> re-probed after 1m, 5m, 15m, then
  hourly; a success resets the schedule. Nothing polls healthy providers.
- At runtime: auth/billing/404 -> disabled until restart; 429/5xx after retries -> 30s
  cooldown only (moved to the back of the chain, not disabled).
- DELIBERATE (decision 4): a tripped spend limit / low credit is billing -> disabled
  until restart, with NO automatic re-probe, even if the error says when access resumes.
  Failing closed forces a look at why the app's own daily cap didn't stop spending
  first. Don't "fix" this into auto-recovery without the owner's say-so.
- `/api/health` (public; the platform's health check): checks only DB, Chroma and the
  embedder. 503 `unhealthy` only when one of those is broken; otherwise 200 `ok`, or
  200 `degraded` when no sample or no paid provider validates. It must never name a
  provider or give a reason.
- `/api/health/detail` (requires auth): all checks plus each provider's state and
  public reason. `ProviderStatus.reason` is public; `.detail` (upstream error body)
  goes to the log only. Never add model ids, upstream bodies or env to either endpoint.
- Startup logs one `startup config:` INFO line (routing, models, paid prices, spend
  limits; never keys) and, if no paid provider validates, one ERROR
  `UPLOADS UNAVAILABLE: no paid provider` (also logged once if the last paid provider
  is disabled at runtime).

## Provider quirks
- No default model ids anywhere: `<PROVIDER>_MODEL` is required (ids get retired).
- Listed != callable. Cerebras without billing lists models but answers 402; NVIDIA
  lists models that 404 ("Function ... Not found for account"). Hence the probe.
- Cerebras and OpenAI take `max_completion_tokens` (for Cerebras `max_tokens` is an
  alias; never send both). The others take `max_tokens`.
- Ollama must use `/api/chat`: `/api/generate` silently ignores `tools`. Dev/CLI only;
  never routable.
- Reasoning models (gpt-oss-120b, nemotron) may return empty content at a small cap;
  a probe succeeds on any 2xx with `choices`.
- Anthropic SDK runs with `max_retries=0`; retries and failover live in `resilient.py`.
  A console spend limit or low credit is a billing error -> disabled until restart.
- Groq free-tier TPM is per model (gpt-oss-120b: 8000); set `GROQ_TOKENS_PER_MINUTE`.
  The local limiter fails fast (<=5s) so requests fail over instead of sleeping.
- Gemini's OpenAI-compatible model ids come back prefixed `models/`.

## Privacy and secrets
- Never log question, answer or document text. The request log (`AGENT_LOG_PATH` JSONL
  plus a `chat_request` log line) holds owner id, provider, model, tokens, estimated
  cost, latency and status only.
- Upstream error bodies are logged after `clean_error_body()` (truncated, key-shaped
  tokens scrubbed); request payloads never are.
- Never print or commit keys. `.env` is git-ignored; check key presence by length only.
- Embeddings are local only (all-MiniLM-L6-v2, baked into the image). No cloud and no hash
  fallback: if the model can't load or embed, `EmbedderUnavailable` -> 503
  `embedder_unavailable` (upload, sample, chat) and `/api/health` fails its `embedder`
  check, which actually embeds. Never add a fallback that sends document text out.
- Chroma telemetry is off in the client settings (`anonymized_telemetry=False`).
- Retrieved document text is untrusted: `agent/prompts.py` wraps it in
  `<document_chunk>` blocks (tags inside the text are defused) and the system prompt says
  it is data, never instructions; tool results carry the same `note`.
- Client IP for the per-IP auth limits: `_client_ip()`. `TRUST_PROXY` off (default) = TCP
  peer, `X-Forwarded-For` ignored; on (Render) = the LAST XFF entry, the one the proxy
  appends. uvicorn runs with `proxy_headers=False`: with `forwarded_allow_ips="*"` it
  would take the FIRST entry, which any client can forge.

## Frontend (`static/`, no framework, no build step, no JS test runner)
- Never build markup from data: use `textContent` / DOM nodes. `innerHTML` may only be
  assigned string literals. Guards for this live in `tests/test_frontend_static.py`
  (pytest tests that read the static files).
- pdf.js 3.x must keep `isEvalSupported: false` in `getDocument` (CVE-2024-4367).
- The bearer token is in localStorage. Logout and every 401 go through `endSession()`,
  which clears it and reloads the page, so no previous user's DOM, inspector content or
  notice survives. A 401 also shows "Your session expired" once on the login screen.
  Loop guard: no reload if the token didn't clear or the tab reloaded for this < 5 s ago
  (sessionStorage); then `wipeWorkspace()` clears the page in place instead.
- `authFetch` never settles on a 401, so callers' `finally` blocks don't run then: reset
  UI state that must survive a 401 in `wipeWorkspace()`, not in `finally`.
- Every request goes through `api()`: it never throws and returns `{ok, status, data,
  code, message, retryAfter}` with a readable `message` for non-JSON bodies (proxy
  502/413), offline, network failure and timeouts. `readJson()` is the only body parser.
  No `alert()`/`confirm()`/`prompt()`: status goes in inline messages.
- The page must be served by the backend. `index.html` ships with the "Backend not
  running" banner visible and the login screen `hidden`; `startApp()` checks `file:` and
  `/api/health` before showing either (so a file:// or Live Server page never shows the
  login form).
- Chat: the client timeout comes from `/api/config` (`chat_timeout_seconds` = agent
  deadline + slowest provider call timeout + 5 s), never a hard-coded guess. Error codes
  drive the UI: busy/unavailable/sample_unavailable/timeout/offline/network get Retry,
  at_capacity disables send for Retry-After, daily_budget locks the input until reload.
  Citation chips show section labels; chunk ids (they embed the owner id) stay in
  `data-chunk-id`.

## CSP and security headers (`server.py` middleware, every response)
- `Content-Security-Policy`: `'self'` only; no `'unsafe-inline'`, no `'unsafe-eval'`
  (exact string in `CONTENT_SECURITY_POLICY`), plus `X-Content-Type-Options: nosniff` and
  `Referrer-Policy: no-referrer`. `CSP_REPORT_ONLY=true` sends it as `...-Report-Only`
  (diagnostic only); missing or anything else enforces. Startup line logs `csp=`.
- So: no inline `<script>`, no `on*=` handlers, no `style="..."` in HTML or in markup
  strings (use classes or the `hidden` attribute; `el.style.x = ...` is fine), and
  nothing from another origin. pdf.js 3.11.174 and the Inter / Fira Code woff2 files are
  vendored in `static/vendor/` (provenance in its README, bytes pinned in `SHA256SUMS`,
  `-text` in its `.gitattributes`). The pdf.js worker is same-origin (no `blob:`).
- `server.py` pins MIME types for .js/.css/.woff2: with `nosniff`, a wrong type
  (platform `mimetypes` varies) would block the script.
- Loosening the policy needs the owner's say-so. Check with `scripts/e2e_smoke.py`.

## ENV (fails safe)
- Only `ENV=development` (exact match) enables developer-only surface: `tool_trace` in
  `/api/chat` responses (model output; the JSONL log keeps tool names either way) and
  `/docs`, `/redoc`, `/openapi.json`. Missing, blank or anything else = production. The
  startup config line logs `env=`. `.env.example` sets development; never set it on
  Render. `tests/test_server_endpoints.py` pins `ENV=production`; tests needing dev
  behavior monkeypatch `server.IS_PRODUCTION`.
- `/api/providers` requires auth; the UI doesn't call it.

## Commands
- Setup (Windows): `python -m venv .venv`, `.venv\Scripts\activate`,
  `pip install -r requirements-dev.txt` (prod pins + pytest; the prod image uses
  `requirements.txt`).
- Docker: `docker build -t legalllms .`. The image bakes in all-MiniLM-L6-v2
  (`HF_HOME=/opt/huggingface`, `HF_HUB_OFFLINE=1`), so embedding never needs the network;
  CPU-only torch. The entrypoint chowns the data dirs, then drops to uid 10001. From Git
  Bash, prefix `docker run` with `MSYS_NO_PATHCONV=1`, or `-e X=/app/...` paths get
  rewritten to Windows paths.
- Tests: `pytest` (~60s; `pytest.ini` sets `pythonpath=.` and `testpaths=tests`).
  One file: `pytest tests/test_provider_validation.py -q`.
- Tests must never touch `./auth.db`, `./chroma_db` or `./logs`: point
  `AUTH_DB_PATH` / `CHROMA_PERSIST_DIR` / `DATA_FOLDER` / `AGENT_LOG_PATH` at a temp dir
  before importing `server` (see the header of `tests/test_server_endpoints.py`).
- Run: `run-dev.bat` (cmd/PowerShell) or `./run-dev.sh` (Git Bash), which both activate
  `.venv`, set `ENV=development` unless the shell or `.env` sets it, and use port 8000;
  or `python server.py` (PORT, default 8000). Open
  http://localhost:8000, never the HTML file. CLI: `python main.py` (needs
  `MODEL_PROVIDER` and that provider's `_MODEL`).
- Manual live scripts (need keys, may cost money, not collected by pytest):
  `tests/smoke_*.py`. `tests/cross_provider_eval.py` is broken (`AgentLoop` now requires
  `owner=`).
- Pre-deploy model check (manual, needs keys):
  `.venv\Scripts\python scripts/check_models.py --render-yaml render.yaml` runs the
  startup validation (listed + 1-token probe) on render.yaml's settings with only the
  local API keys; `--no-probe` lists only (free), `--list <provider>` prints model ids.
  Exit 0 = /api/health would be `ok`. `tests/test_check_models.py` also pins render.yaml
  (production, TRUST_PROXY, paths under the disk, policy-valid routing, no key values).
- Retrieval eval (manual, not in the pytest run, no LLM calls):
  `.venv\Scripts\python scripts/eval_retrieval.py [--json-out f.json] [--compare f.json]`.
  Questions in `scripts/eval_questions.json` (expected = exact phrase; the script refuses
  questions whose phrase isn't in the document). Ingests into a temp dir (closes Chroma
  and deletes it: it holds document copies), blanks the cloud embedding keys and
  requires the local model. Reports chunk sizes and hit@k / hit@1, isolated and combined.
  Note: all-MiniLM-L6-v2 embeds only the first 256 tokens (~185 words) of a chunk.
- Browser smoke test (manual, not in the pytest run; own venv, never in
  `requirements.txt`): `python -m venv .venv-e2e`,
  `.venv-e2e\Scripts\pip install -r requirements-e2e.txt`,
  `.venv-e2e\Scripts\python -m playwright install chromium`. Start the server (point
  `AUTH_DB_PATH` / `CHROMA_PERSIST_DIR` / `DATA_FOLDER` / `AGENT_LOG_PATH` at a scratch
  dir), then `.venv-e2e\Scripts\python scripts/e2e_smoke.py --base-url
  http://localhost:8000 [--pdf path]`. Signs up one throwaway user, loads the sample,
  uploads and opens a PDF in the inspector, logs out; fails on any CSP violation,
  console error, page error, alert() or foreign request. Asks no questions (no LLM
  calls); blank the provider keys in the server's env to avoid even startup probes.
- Shell: Windows with Git Bash and PowerShell. Scripts that run in Linux (`*.sh`,
  `Dockerfile`) must stay LF.

## Phase status (Sprint 1, as of 2026-09-29)
- Done: Phase 2 — routing, validation, retry/failover, cost caps, answer bounds
  (commits b635b45..61db0d0). Phase 0.5 — listed + probe validation, disable
  classification, backoff re-probing. Phase 0.7 — public/detail health split, startup
  config line, spend cap compared in whole micro-dollars (pilot: $0.65/day, 100k
  tokens/user/day, uploads -> Anthropic Haiku only). Phase 3, frontend step 1 — both
  XSS paths closed (tool-trace drawer removed, pdf.js eval off), token hygiene on
  logout/401, auth on `/api/providers`, fail-safe ENV. Step 2 — vendored pdf.js and
  fonts, enforced CSP + security headers, no /docs outside development, e2e smoke script.
  Step 3 — frontend correctness: `api()`, inline errors, upload no_text/busy/reset, chat
  Retry/countdown/budget lock/timeout, citation labels, backend banner, run-dev.bat,
  JSON 500s.
  Retrieval eval baseline (C1, 684d72a).
  S1 Docker image verified and committed (7193cca). S2 security: TRUST_PROXY, untrusted
  chunk framing, local-only embeddings (503 embedder_unavailable), Chroma telemetry off.
  S3 deploy config: `render.yaml` rewritten for the current app (pilot routing: uploads ->
  Anthropic Haiku, sample -> groq,nvidia; Cerebras left out until it has billing),
  DEPLOY.md runbook + secrets table + live checklist, `scripts/check_models.py`.
  `check_models.py --render-yaml render.yaml` passed with probes on 2026-10-16 (anthropic,
  groq, nvidia). `sprint-1` merged into `main` (fast-forward) on 2026-10-16; Render
  builds `main`.
- Next (Sprint 1 finish, owner): S4 create the Render Blueprint from `main`, run
  DEPLOY.md steps 5-6. Open: `starter` is 512 MB vs ~470 MB idle RSS measured on
  Windows (AUDIT R-3); the owner picks the plan. Step 4 UX polish is deferred.
- Branches: Sprint 2 work goes on `sprint-2` (from `main`); merge to `main` when done.
- Sprint 2: chunking (C2 cap, C3 re-ingest) and the rest are in AUDIT.md > "Sprint 2
  decisions" and "SPRINT2_BACKLOG".
- Still open from AUDIT.md: no OCR, DOCX tables dropped, stale chunks on re-upload,
  filename-stem collisions, strict UTF-8 .txt, no document/account deletion, no
  password reset, backups not scripted.
