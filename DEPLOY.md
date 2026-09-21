# Deploying LegalLLMs to Render

This turns the repo's `render.yaml` into a live service. It assumes you already have a Render account — everything below is what happens after that.

## 1. Push the current code

`render.yaml` is already configured for a public pilot: `PUBLIC_PROVIDERS_ONLY=true` (only free-tier providers are selectable), the persistent disk mounted at `/app/storage` (not `/app/data`, so the bundled sample contract used by "Try a sample contract" stays readable from the Docker image), and a 1GB disk holding uploads, the vector index, and the auth database. Make sure these changes are committed and pushed to `origin` (`git@github.com:michael-pimentel/LegalLLMs.git`).

## 2. Create the Blueprint

1. Render Dashboard → **New** → **Blueprint**.
2. Connect the `LegalLLMs` GitHub repo. Render will detect `render.yaml` automatically.
3. Review the plan it shows you: service `legalllms-web-assistant`, Docker runtime, **`starter` plan** (paid — billing starts as soon as the service is created), 1GB disk.
4. Click **Apply**.

## 3. Set the secret environment variables

Render will prompt for the `sync: false` variables during Blueprint creation, or you can set them afterward under the service's **Environment** tab:

- `GROQ_API_KEY`
- `OPENROUTER_API_KEY`
- `GEMINI_API_KEY`
- `NVIDIA_API_KEY`

Set all four so the pilot has a fallback if one free tier gets rate-limited. **Leave `ANTHROPIC_API_KEY` unset** — with `PUBLIC_PROVIDERS_ONLY=true`, the server rejects any request for a non-free provider and never advertises Anthropic in the provider list, so there's no reason to spend the paid key on public traffic. The variable stays declared in `render.yaml` purely so it's a one-click add later if paid providers get re-enabled.

`ALLOWED_ORIGINS` needs no value here — the frontend is served same-origin from the same app, so it's correctly left empty.

## 4. Wait for the first build

The build installs `torch`, `sentence-transformers`, and `chromadb` — it's slow (several minutes). Don't assume it's stuck.

## 5. Confirm it's live

- Check the service shows **Live** in the Render dashboard (this reflects the `/api/health` health check succeeding).
- `curl https://<your-service>.onrender.com/api/health` and confirm `{"status": "ok", ...}`.

## 6. Smoke test end-to-end

Work through this on the live URL before calling it shipped:

- [ ] Load the URL — the app renders (not the "place index.html in static/" fallback message).
- [ ] Sign up with a fresh test account.
- [ ] The provider dropdown shows only Groq / OpenRouter / Gemini / NVIDIA — confirms `PUBLIC_PROVIDERS_ONLY` is active live.
- [ ] Click **Try a sample contract** — it appears in the sidebar document list with a nonzero chunk count. (This is the step that would have silently failed if the disk-mount fix from step 1 hadn't landed.)
- [ ] Click one of the four suggestion cards — get back an answer with at least one citation chip.
- [ ] Click a citation — the document-viewer modal opens with the right passage highlighted.
- [ ] Upload a real PDF or DOCX via the dropzone — it indexes successfully.
- [ ] Upload a file larger than `MAX_UPLOAD_MB` (default 20MB) — get a clean 413 error, not a crash.
- [ ] Log out, confirm you land back on the auth screen; log back in, confirm your documents are still there.
- [ ] Push a trivial commit (e.g. a comment change) to trigger a redeploy, then log in again with the same test account — this proves the persistent disk actually survived the redeploy at its corrected mount path, not just that the app boots.

If any step fails, check the **Logs** tab in the Render dashboard — server-side errors are logged there with full detail even though the client only sees a generic message (by design, see `server.py`'s exception handling).
