# Deploying LegalLLMs to Render

`render.yaml` is the Blueprint: one Docker web service on the `starter` plan with a
1 GB persistent disk at `/app/storage`. Every non-secret setting (routing, model ids,
prices, spend limits, paths) is in that file; only the API keys are entered in Render.
Policy background (which data may go to which provider, cost caps, health) is in
`CLAUDE.md`.

## 1. Before you deploy (local)

1. **Tests pass:** `.venv\Scripts\python -m pytest`. `tests/test_check_models.py` also
   checks `render.yaml` itself: production mode, `TRUST_PROXY`, every writable path on
   the disk, routing that passes the policy, no key values in the file.
2. **The model ids still work, with the keys you're about to paste into Render:**

   ```
   .venv\Scripts\python scripts/check_models.py --render-yaml render.yaml
   ```

   It uses `render.yaml`'s settings plus only the API keys from your local `.env`, and
   runs the same check as startup: the model must be listed and one 1-token request
   must succeed (a few tokens on Anthropic). `--no-probe` only lists models (free).
   `--list anthropic` prints every model id your key can see, if one was retired. Exit
   status 0 means the deploy would report `ok`.
3. **The code Render builds is the code you tested.** Render builds the branch the
   Blueprint is connected to. Merge `sprint-1` into `main` and push before creating the
   Blueprint, or connect it to `sprint-1`. `main` without the merge is the old app.

## 2. Create the Blueprint

1. Render Dashboard -> **New** -> **Blueprint**, connect the `LegalLLMs` repo and the
   branch from step 1.3. Render reads `render.yaml`.
2. Check what it shows: service `legalllms-web-assistant`, Docker, `starter` plan, disk
   `legalllms-data` (1 GB). Billing starts when you apply.
3. Enter the secrets (next section) when prompted, then **Apply**.

## 3. Secrets

Render prompts for `sync: false` variables only when the Blueprint is first created.
Later changes go in the service's **Environment** tab. Never put a key in
`render.yaml` (a test fails if one appears).

| Variable | Required | Used for | Get it at | If missing or invalid |
|---|---|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Questions about uploaded documents (`PRIMARY_PROVIDER`, Claude Haiku) | console.anthropic.com -> API keys | Uploads can't be answered: `/api/health` says `degraded`, log `UPLOADS UNAVAILABLE: no paid provider` |
| `GROQ_API_KEY` | One of Groq / NVIDIA | The bundled sample contract only (tried first) | console.groq.com | Sample uses NVIDIA |
| `NVIDIA_API_KEY` | One of Groq / NVIDIA | The bundled sample contract only (second) | build.nvidia.com | Sample uses Groq. With neither, the sample returns `sample_unavailable` (it never uses the paid key) |

Not set on purpose, add when needed:

| Variable | When | Also add to `render.yaml` |
|---|---|---|
| `OPENAI_API_KEY` or `DEEPSEEK_API_KEY` (as `sync: false`) | A paid fallback for uploads (AUDIT.md backlog) | `FALLBACK_PROVIDER`, `<P>_MODEL`, `<P>_PRICE_INPUT_PER_MTOK`, `<P>_PRICE_OUTPUT_PER_MTOK` |
| `CEREBRAS_API_KEY` (as `sync: false`) | Once the Cerebras account has billing (today every call is 402) | `CEREBRAS_MODEL`, and `cerebras` in `SAMPLE_PROVIDERS` |

Spend protection outside the app: keep Anthropic auto-reload **off** and a monthly
spend limit in the Anthropic Console. The app's own cap (`GLOBAL_DAILY_SPEND_CAP_USD`,
0.65/day) should always trip first. If the console limit ever trips, Anthropic is
disabled until restart, deliberately, so you look at why the app's cap didn't stop it.

## 4. First build

The image installs CPU-only torch and bakes in the embedding model, so the first build
takes several minutes. Later builds reuse the dependency layers unless
`requirements.txt` changes.

## 5. Read the startup log

In the **Logs** tab, a good boot shows:

- `startup config: env=production csp=enforced trust_proxy=on primary=anthropic fallback=- sample_providers=groq,nvidia models=[...]`
  with `global_daily_spend_cap_usd=0.65 user_daily_token_budget=100000`. Compare it with
  `render.yaml`. It never contains keys.
- `provider ready provider=anthropic`, `provider=groq`, `provider=nvidia`.
- No `PROVIDER CONFIG ERROR`, no `UPLOADS UNAVAILABLE`, no
  `GLOBAL_DAILY_SPEND_CAP_USD is missing` warning.

`PROVIDER DISABLED until restart` names the reason (`auth`, `billing`, `not_found`,
`config`). Fix the key or model id, then restart (saving an environment change
redeploys). `PROVIDER UNAVAILABLE ... next probe in 60s` is transient and retries by
itself.

## 6. Verify the live service

Set `BASE=https://<service>.onrender.com`, then work through the list.

- [ ] **Health:** `curl -s $BASE/api/health` returns
  `{"status":"ok","checks":{"database":"ok","chroma":"ok","embedder":"ok"}}`. `degraded`
  means a provider failed validation (see step 5); `unhealthy` (503) means the disk,
  Chroma or the embedder is broken.
- [ ] **Headers:** `curl -sI $BASE/` shows `content-security-policy` (not
  `-report-only`), `x-content-type-options: nosniff`, `referrer-policy: no-referrer`.
- [ ] **Production mode:** `curl -s -o /dev/null -w "%{http_code}\n" $BASE/docs` prints `404`.
- [ ] **Browser smoke (no LLM calls):** from the `.venv-e2e` set up as in `CLAUDE.md`,
  `.venv-e2e\Scripts\python scripts/e2e_smoke.py --base-url $BASE [--pdf path]`.
  It signs up a throwaway account, loads the sample, uploads and opens the PDF, logs
  out, and fails on any CSP violation, console error or foreign request.
- [ ] **Provider detail:** sign in, then
  `curl -s -H "Authorization: Bearer <token>" $BASE/api/health/detail` shows all three
  providers `ok`. (The token is in the browser's localStorage after login.)
- [ ] **Sample question (free providers):** on a fresh account, load the sample and ask
  "What is the payment term?". You get an answer with a section-label citation chip, and
  the "free third-party AI providers" notice is shown above the input.
- [ ] **Upload question (Anthropic, a fraction of a cent):** upload a real PDF and ask one
  question about it. The answer cites it, and the log's `chat_request` line shows
  `provider=anthropic` with tokens and estimated cost (never the question text).
- [ ] **Memory:** in the **Metrics** tab, after the upload and question, memory stays
  below the 512 MB `starter` limit. The app measured ~470 MB idle on Windows (AUDIT.md
  R-3), so this is the real test. If the service restarts with out-of-memory, set
  `plan: standard` in `render.yaml` and redeploy.
- [ ] **Persistence:** **Manual Deploy** -> **Deploy latest commit**, then sign in with
  the same account. The documents are still listed and a question still works. This
  proves accounts, uploads and the index are on the disk, not in the image.

## 7. Operating it

- **Changing a model id or price:** edit `render.yaml`, run `scripts/check_models.py
  --render-yaml render.yaml`, commit and push. The deploy re-validates every provider.
- **Rotating a key:** update it in the **Environment** tab; saving redeploys.
- **Deploys have downtime.** A service with a disk runs one instance, so each deploy
  stops the old one before the new one boots (about a minute, longer while the
  embedding model loads).
- **Backups are not scripted yet** (AUDIT.md O-4). Check the disk's snapshot options in
  the service's **Disks** tab before real customer data goes in. Accounts, uploads and
  the index must be restored together.
- **Logs:** the `chat_request` lines and `/app/storage/logs/agent_trace.jsonl` hold owner
  id, provider, model, tokens, estimated cost, latency and status, never question,
  answer or document text.
