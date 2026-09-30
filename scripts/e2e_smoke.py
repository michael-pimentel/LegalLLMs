"""Browser smoke test for the web UI. Manual: it is not collected by pytest, needs a
running server, and needs Playwright from requirements-e2e.txt in its own venv (see
CLAUDE.md > Commands).

Drives headless Chromium against --base-url:
  * the "backend not running" banner, for the page opened as a file and served by
    another server (no login form in either case);
  * sign-up, the sample contract and the inspector, a PDF upload and the PDF
    inspector (pdf.js canvas + text layer), re-uploading the same file, one upload at
    a time, a scan with no text, non-JSON error bodies, offline;
  * chat states with /api/chat MOCKED in the browser (busy -> Retry -> answer with
    human citation labels and the "incomplete" note, at-capacity countdown, daily
    budget lock), so no question ever reaches the server or an LLM;
  * logout.
Throughout, it records every Content-Security-Policy violation, console error,
uncaught page error, alert() and request to another origin, and checks the security
headers. Exit status 0 only if every step passed and nothing was recorded.

Each run creates one account (e2e-<random>@example.com) on the target server.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PDF = REPO / "data" / "sample_contract.pdf"
WORKER_PATH = "/static/vendor/pdfjs/pdf.worker.min.js"
BANNER_TEXT = "Backend not running. Start it with run-dev.bat and open http://localhost:8000."
# The error responses the error-path steps provoke on purpose (the rest must be 2xx/3xx).
EXPECTED_HTTP_ERRORS = sorted([
    "POST /api/upload -> 422",     # scan with no text (real server)
    "POST /api/upload -> 502",     # mocked proxy error page
    "POST /api/upload -> 413",     # mocked proxy error page
    "POST /api/upload -> failed",  # offline
    "POST /api/chat -> 503",       # mocked busy
    "POST /api/chat -> 503",       # mocked at capacity
    "POST /api/chat -> 429",       # mocked daily budget
])

# Injected into every document before the app's scripts (Playwright's init scripts
# bypass the page's CSP); the exposed binding survives reloads.
CSP_LISTENER = """
document.addEventListener("securitypolicyviolation", (e) => {
  window.__reportCsp({
    directive: e.effectiveDirective,
    blocked: e.blockedURI,
    disposition: e.disposition,
    source: `${e.sourceFile}:${e.lineNumber}`,
    sample: e.sample,
  });
});
"""

CANVAS_INK = """() => {
  const c = document.querySelector("#modalDocViewport .pdf-page canvas");
  const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
  let ink = 0;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] > 0 && (d[i] < 128 || d[i + 1] < 128 || d[i + 2] < 128)) ink++;
  }
  return { width: c.width, height: c.height, ink };
}"""

LOADED_FONTS = """async () => {
  await document.fonts.ready;
  return [...document.fonts]
    .filter((f) => f.status === "loaded")
    .map((f) => `${f.family.replace(/["']/g, "")} ${f.weight}`);
}"""

SAMPLE_CHUNKS = """async () => {
  const token = localStorage.getItem("legalllms_token");
  const res = await fetch("/api/documents/service_agreement.txt", { headers: { Authorization: `Bearer ${token}` } });
  return (await res.json()).chunks.slice(0, 2);
}"""


def blank_pdf() -> bytes:
    """A valid one-page PDF with no text layer: what text extraction sees in a scan."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


@dataclass
class Run:
    base_url: str
    planned: int = 0
    steps: list[tuple[bool, str, str, float]] = field(default_factory=list)
    csp: list[dict] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    console_warnings: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    dialogs: list[str] = field(default_factory=list)
    foreign_requests: list[str] = field(default_factory=list)
    workers: list[str] = field(default_factory=list)
    # Every 4xx/5xx response or failed request, as "METHOD /path -> status". Must equal
    # EXPECTED_HTTP_ERRORS: the error-path steps cause exactly those, anything else fails.
    http_errors: list[str] = field(default_factory=list)

    def run_steps(self, steps: list[tuple[str, Callable[[], str | None]]]) -> bool:
        """Runs steps in order and stops at the first failure (later steps depend on it)."""
        self.planned += len(steps)
        for name, check in steps:
            started = time.monotonic()
            try:
                detail, ok = check() or "", True
            except Exception as exc:  # noqa: BLE001 - any failure fails the step; the message is the report
                detail, ok = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}", False
            self.steps.append((ok, name, detail, time.monotonic() - started))
            if not ok:
                return False
        return True


def wait_for_server(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=5) as res:
                if res.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f"server at {base_url} did not answer /api/health within {timeout:.0f}s")
        time.sleep(1)


def wait_until_stable(read: Callable[[], int], *, settle: float, timeout: float) -> int:
    """Poll `read()` until it stops changing for `settle` seconds (pdf.js renders page by page)."""
    deadline = time.monotonic() + timeout
    value, since = read(), time.monotonic()
    while time.monotonic() < deadline:
        time.sleep(0.5)
        current = read()
        if current != value:
            value, since = current, time.monotonic()
        elif time.monotonic() - since >= settle:
            return value
    raise TimeoutError(f"still changing after {timeout:.0f}s (last value {value})")


def security_headers(headers: dict[str, str]) -> str:
    if "content-security-policy" in headers:
        mode = "CSP enforced"
    elif "content-security-policy-report-only" in headers:
        mode = "CSP report-only"
    else:
        raise AssertionError("no Content-Security-Policy header")
    assert headers.get("x-content-type-options") == "nosniff", "X-Content-Type-Options missing"
    assert headers.get("referrer-policy") == "no-referrer", "Referrer-Policy missing"
    return f"{mode}; nosniff; no-referrer"


def attach_recorders(page: Page, run: Run) -> None:
    origin = urlsplit(run.base_url).netloc
    page.expose_binding("__reportCsp", lambda _source, v: run.csp.append(v))
    page.add_init_script(CSP_LISTENER)

    def on_console(msg) -> None:
        text = f"{msg.text} ({msg.location.get('url', '')}:{msg.location.get('lineNumber', '')})"
        if msg.type == "error" and msg.text.startswith("Failed to load resource"):
            return  # the browser's note about a 4xx/5xx; tracked (and checked) via http_errors
        if msg.type == "error":
            run.console_errors.append(text)
        elif msg.type == "warning" or "Content Security Policy" in msg.text:
            run.console_warnings.append(text)

    def on_dialog(dialog) -> None:
        run.dialogs.append(dialog.message)
        dialog.dismiss()

    def on_request(request) -> None:
        parts = urlsplit(request.url)
        if parts.scheme in ("http", "https") and parts.netloc != origin:
            run.foreign_requests.append(request.url)

    def on_response(response) -> None:
        if response.status >= 400:
            run.http_errors.append(f"{response.request.method} {urlsplit(response.url).path} -> {response.status}")

    def on_request_failed(request) -> None:
        run.http_errors.append(f"{request.method} {urlsplit(request.url).path} -> failed")

    page.on("console", on_console)
    page.on("pageerror", lambda exc: run.page_errors.append(str(exc)))
    page.on("dialog", on_dialog)
    page.on("request", on_request)
    page.on("response", on_response)
    page.on("requestfailed", on_request_failed)
    page.on("worker", lambda worker: run.workers.append(worker.url))


class _QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass


def banner_steps(browser: Browser) -> list[tuple[str, Callable[[], str | None]]]:
    """The page opened anywhere but the backend: only the banner, never the login form.
    Runs in its own context (another origin's 404s and requests are expected here)."""

    def only_the_banner(page: Page) -> str:
        assert page.is_visible("#backendBanner"), "banner not visible"
        text = " ".join(page.inner_text("#backendBanner").split())
        assert text == BANNER_TEXT, text
        assert page.is_hidden("#authScreen") and page.is_hidden("#appLayout"), "login form or app visible"
        return f"banner: {text!r}; login form hidden"

    def opened_as_a_file() -> str:
        context = browser.new_context()
        try:
            page = context.new_page()
            page.goto((REPO / "static" / "index.html").as_uri())
            return only_the_banner(page)
        finally:
            context.close()

    def served_by_another_server() -> str:
        handler = functools.partial(_QuietStaticHandler, directory=str(REPO))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        context = browser.new_context()
        try:
            page = context.new_page()
            url = f"http://127.0.0.1:{server.server_address[1]}/static/index.html"
            page.goto(url)
            page.wait_for_selector("#backendBanner.show", timeout=15_000)  # app.js ran and decided
            return f"{url} -> {only_the_banner(page)}"
        finally:
            context.close()
            server.shutdown()

    return [
        ("banner: index.html opened as a file", opened_as_a_file),
        ("banner: page served by another server (like Live Server)", served_by_another_server),
    ]


def app_steps(page: Page, context: BrowserContext, run: Run, pdf: Path, upload_timeout_ms: int) -> list:
    base = run.base_url
    email, password = f"e2e-{secrets.token_hex(6)}@example.com", secrets.token_urlsafe(12)
    state: dict = {}

    def upload_message() -> str:
        """The inline upload message, once the attempt is over. Also checks the file input
        was reset: that is what lets the OS picker fire `change` for the same file again
        (Playwright's set_input_files fires it regardless, so it can't prove that alone)."""
        page.wait_for_selector("#uploadMessage:not([hidden])")
        page.wait_for_selector("#dropzone:not(.busy)")
        value = page.eval_on_selector("#fileInput", "el => el.value + '|' + el.files.length")
        assert value == "|0", f"file input not reset after the attempt: {value!r}"
        return page.inner_text("#uploadMessage")

    def upload(name: str, content: bytes | Path) -> None:
        payload = str(content) if isinstance(content, Path) else {"name": name, "mimeType": "application/pdf", "buffer": content}
        page.set_input_files("#fileInput", payload)

    def load_page() -> str:
        res = page.goto(f"{base}/")
        assert res.ok, res.status
        page.wait_for_selector("#authScreen", state="visible")
        assert page.is_hidden("#backendBanner"), "backend banner shown although the backend answered"
        return security_headers(res.headers)

    def api_headers() -> str:
        return security_headers(page.request.get(f"{base}/api/health").headers)

    def docs_status() -> str:
        return f"/docs -> {page.request.get(f'{base}/docs').status} (404 expected unless ENV=development)"

    def sign_up() -> str:
        page.click("#authToggleBtn")
        assert page.inner_text("#authTitle") == "Sign up"
        page.fill("#authEmail", email)
        page.fill("#authPassword", password)
        page.click("#authSubmitBtn")
        page.wait_for_selector("#appLayout", state="visible")
        assert page.is_hidden("#authScreen")
        assert page.text_content("#authTitle") == "Log in", "card still in sign-up mode after signing up"
        assert page.is_hidden("#sampleNotice"), "sample notice shown before any document"
        return f"{email}; card back in login mode"

    def load_sample() -> str:
        page.click("#trySampleBtn")
        page.wait_for_selector('.doc-item:has-text("service_agreement.txt")')
        assert page.is_visible("#sampleNotice"), "sample notice not shown for a sample-only user"
        page.wait_for_selector("#sampleMessage:not([hidden])")
        return f"inline: {page.inner_text('#sampleMessage')!r}"

    def inspect_sample() -> str:
        page.click('.doc-item:has-text("service_agreement.txt")')
        page.wait_for_selector("#citationModal.active")
        page.wait_for_selector("#modalDocViewport .doc-chunk-block")
        blocks = page.locator("#modalDocViewport .doc-chunk-block").count()
        nav = page.inner_text("#modalChunkNav")
        state["sample_chunks"] = page.evaluate(SAMPLE_CHUNKS)
        state["owner"] = state["sample_chunks"][0]["chunk_id"].split(":")[0]
        assert state["owner"] not in nav, "inspector navigation shows raw chunk ids"
        page.click("#closeModalBtn")
        page.wait_for_selector("#citationModal:not(.active)", state="attached")
        return f"{blocks} chunk blocks; no chunk ids in the section list"

    def fonts() -> str:
        loaded = page.evaluate(LOADED_FONTS)
        ours = sorted({f for f in loaded if f.split(" ")[0] in ("Inter", "Fira")})
        assert any(f.startswith("Inter ") for f in ours), f"Inter not loaded: {loaded}"
        assert any(f.startswith("Fira Code ") for f in ours), f"Fira Code not loaded: {loaded}"
        return ", ".join(ours)

    def upload_pdf() -> str:
        upload(pdf.name, pdf)
        page.wait_for_selector(f'.doc-item:has-text("{pdf.name}")', timeout=upload_timeout_ms)
        assert page.is_hidden("#sampleNotice"), "sample notice still shown after a real upload"
        return f"inline: {upload_message()!r}"

    def same_file_again() -> str:
        with page.expect_request("**/api/upload", timeout=10_000):
            upload(pdf.name, pdf)
        page.wait_for_selector("#dropzone:not(.busy)", timeout=upload_timeout_ms)
        return f"input reset after each attempt; second pick uploaded; inline: {upload_message()!r}"

    def one_upload_at_a_time() -> str:
        held = []
        page.route("**/api/upload", lambda route: held.append(route))
        try:
            upload(pdf.name, pdf)
            page.wait_for_selector("#dropzone.busy")
            label = page.inner_text("#uploadLabel")
            assert page.is_visible("#dropzone .upload-spinner"), "no spinner while uploading"
            upload("other.pdf", blank_pdf())  # ignored while the first is running
            page.wait_for_timeout(700)
            assert len(held) == 1, f"{len(held)} uploads in flight"
            held[0].continue_()
            page.wait_for_selector("#dropzone:not(.busy)", timeout=upload_timeout_ms)
        finally:
            page.unroute("**/api/upload")
        return f"busy label {label!r} with spinner; a second file during it sent nothing"

    def scan_without_text() -> str:
        docs_before = page.locator(".doc-item").count()
        upload("scanned.pdf", blank_pdf())
        page.wait_for_selector("#dropzone:not(.busy)")
        message = upload_message()
        assert "No readable text found. Scanned PDFs aren't supported yet." in message, message
        assert page.is_visible("#uploadMessage.error")
        assert page.locator(".doc-item").count() == docs_before, "scanned.pdf appeared in the list"
        return f"inline error: {message!r}; document list unchanged"

    def mocked_upload_failure(status: int, body: str, expected: str) -> Callable[[], str]:
        def check() -> str:
            page.route("**/api/upload", lambda route: route.fulfill(status=status, content_type="text/html", body=body))
            try:
                upload("proxy.pdf", blank_pdf())
                page.wait_for_selector("#dropzone:not(.busy)")
                message = upload_message()
            finally:
                page.unroute("**/api/upload")
            assert expected in message, message
            return f"HTML {status} -> {message!r}"
        return check

    def offline_upload() -> str:
        context.set_offline(True)
        try:
            upload("offline.pdf", blank_pdf())
            page.wait_for_selector("#dropzone:not(.busy)")
            message = upload_message()
        finally:
            context.set_offline(False)
        assert "You're offline. Check your connection." in message, message
        return f"inline: {message!r}"

    def inspect_pdf() -> str:
        page.click(f'.doc-item:has-text("{pdf.name}")')
        page.wait_for_selector("#modalDocViewport .pdf-page canvas", timeout=60_000)
        page.wait_for_selector("#modalDocViewport .textLayer span", timeout=60_000)
        pages = wait_until_stable(lambda: page.locator("#modalDocViewport .pdf-page").count(), settle=3, timeout=300)
        spans = page.locator("#modalDocViewport .textLayer span").count()
        ink = page.evaluate(CANVAS_INK)
        assert ink["ink"] > 100, f"page 1 canvas looks blank: {ink}"
        workers = [w for w in run.workers if "pdf.worker" in w or w.startswith("blob:")]
        assert workers and all(urlsplit(w).path == WORKER_PATH for w in workers), f"pdf.js workers: {workers}"
        pdf_faces = [f for f in page.evaluate(LOADED_FONTS) if not f.startswith(("Inter ", "Fira Code "))]
        page.click("#closeModalBtn")
        return (f"{pages} pages, {spans} text-layer spans, page-1 canvas {ink['width']}x{ink['height']} "
                f"with {ink['ink']} inked px, worker {WORKER_PATH}, {len(pdf_faces)} PDF font faces loaded")

    question = "How many days does the customer have to pay an invoice?"

    def chat_busy_keeps_the_question() -> str:
        held = []
        page.route("**/api/chat", lambda route: held.append(route))
        page.fill("#questionInput", question)
        page.click("#sendBtn")
        page.wait_for_function("() => document.getElementById('statusText').textContent === 'Reading the contract...'")
        bubble = page.inner_text(".message-row.assistant .message-bubble")
        assert bubble == "Reading the contract...", bubble
        assert page.input_value("#questionInput") == question, "question cleared before the answer"
        held[0].fulfill(status=503, json={"detail": "The assistant is busy right now. Please try again in a moment.", "code": "busy"},
                        headers={"Retry-After": "5"})
        page.unroute("**/api/chat")
        page.wait_for_selector(".message-row.assistant .retry-btn")
        error = page.inner_text(".message-row.assistant .text-content.error")
        assert page.input_value("#questionInput") == question, "question lost after a failure"
        return f"'Reading the contract...' while waiting; busy -> {error!r} + Retry; question still in the input"

    def retry_gets_the_answer() -> str:
        chunks = state["sample_chunks"]
        answer = {
            "answer": "Invoices are due within 30 days.", "incomplete": True, "iterations": 3,
            "provider": "groq", "model": "stub", "abstained": False, "code": None,
            "citations": [{"chunk_id": c["chunk_id"], "parent_section": c["parent_section"], "text": c["text"],
                           "source": "service_agreement.txt"} for c in chunks],
        }
        page.route("**/api/chat", lambda route: route.fulfill(status=200, json=answer))
        try:
            page.click(".message-row.assistant .retry-btn")
            page.wait_for_selector(".message-row.assistant .citation-chip")
        finally:
            page.unroute("**/api/chat")
        rows = page.locator(".message-row.assistant").count()
        assert rows == 1, f"retry added a new row ({rows} rows)"
        chips = page.locator(".citation-chip")
        labels = [chips.nth(i).inner_text() for i in range(chips.count())]
        ids = [chips.nth(i).get_attribute("data-chunk-id") for i in range(chips.count())]
        assert ids == [c["chunk_id"] for c in chunks], ids
        for label, chunk in zip(labels, chunks):
            assert state["owner"] not in label and chunk["chunk_id"] not in label, label
            assert label.startswith(chunk["parent_section"] or "Cited clause"), (label, chunk["parent_section"])
        note = page.inner_text(".answer-note")
        assert note == "This answer may be incomplete. Try a narrower question.", note
        assert page.input_value("#questionInput") == "", "input not cleared after the answer"
        return f"same row; chips {labels}; ids only in data-chunk-id; note {note!r}; input cleared"

    def citation_opens_the_inspector() -> str:
        page.click(".citation-chip >> nth=0")
        page.wait_for_selector("#modalDocViewport .source-highlight-mark")
        tag = page.text_content("#modalChunkId")  # not inner_text: the tag is CSS-uppercased
        assert tag == "Cited clause" and state["owner"] not in page.inner_text(".modal-header"), tag
        page.click("#closeModalBtn")
        return f"inspector tag {tag!r}, cited chunk highlighted"

    def at_capacity_countdown() -> str:
        page.route("**/api/chat", lambda route: route.fulfill(
            status=503, json={"detail": "We're at capacity right now. Please try again later.", "code": "at_capacity"},
            headers={"Retry-After": "3"}))
        try:
            page.fill("#questionInput", question)
            page.click("#sendBtn")
            page.wait_for_selector("#chatNotice:not([hidden])")
            notice = page.inner_text("#chatNotice")
            assert page.is_disabled("#sendBtn"), "send enabled during the Retry-After wait"
            page.wait_for_function("() => !document.getElementById('sendBtn').disabled", timeout=6_000)
            assert page.is_hidden("#chatNotice"), "countdown notice still shown"
        finally:
            page.unroute("**/api/chat")
        return f"send disabled with {notice!r}, re-enabled after Retry-After"

    def daily_budget_locks_the_input() -> str:
        page.route("**/api/chat", lambda route: route.fulfill(
            status=429, json={"detail": "You've reached today's usage limit. It resets at midnight UTC.", "code": "daily_budget"}))
        try:
            page.click("#sendBtn")  # the question is still in the input from the at-capacity step
            page.wait_for_selector("#questionInput:disabled")
        finally:
            page.unroute("**/api/chat")
        notice = page.inner_text("#chatNotice")
        assert "resets at midnight UTC" in notice and page.is_disabled("#sendBtn"), notice
        return f"input and send disabled; notice {notice!r}"

    def log_out() -> str:
        with page.expect_navigation():
            page.click("#logoutBtn")
        page.wait_for_selector("#authScreen", state="visible")
        after = page.evaluate("""() => ({
          token: localStorage.getItem("legalllms_token"),
          appHidden: document.getElementById("appLayout").hidden,
          messages: document.querySelectorAll("#messagesList > *").length,
          docs: document.querySelectorAll(".doc-item").length,
          inspector: document.getElementById("modalDocViewport").textContent.includes("Section"),
          inputDisabled: document.getElementById("questionInput").disabled,
          title: document.getElementById("authTitle").textContent,
        })""")
        assert after["token"] is None, "token still in localStorage"
        assert after["appHidden"] and after["messages"] == 0 and after["docs"] == 0, after
        assert not after["inspector"], "inspector still holds document text"
        assert not after["inputDisabled"], "budget lock survived the reload"
        assert after["title"] == "Log in", f"auth card in {after['title']!r} mode after logout"
        return "reloaded; token gone; no messages, documents or inspector text; card in login mode"

    return [
        ("security headers on the page; banner hidden", load_page),
        ("security headers on an API response", api_headers),
        ("API docs exposure", docs_status),
        ("sign up", sign_up),
        ("load the sample contract", load_sample),
        ("open the sample in the inspector", inspect_sample),
        ("self-hosted fonts loaded", fonts),
        (f"upload {pdf.name}", upload_pdf),
        ("pick the same file again", same_file_again),
        ("one upload at a time", one_upload_at_a_time),
        ("upload a scan with no text", scan_without_text),
        ("upload: proxy 502 with an HTML body", mocked_upload_failure(
            502, "<html><body>502 Bad Gateway</body></html>", "The server is temporarily unavailable. Please try again in a moment.")),
        ("upload: proxy 413 with an HTML body", mocked_upload_failure(
            413, "<html><body>413 Request Entity Too Large</body></html>", "That file is too large to upload.")),
        ("upload while offline", offline_upload),
        (f"open {pdf.name} in the inspector", inspect_pdf),
        ("chat (mocked): busy keeps the question and offers Retry", chat_busy_keeps_the_question),
        ("chat (mocked): Retry gets the answer", retry_gets_the_answer),
        ("chat (mocked): citation opens the inspector", citation_opens_the_inspector),
        ("chat (mocked): at capacity honors Retry-After", at_capacity_countdown),
        ("chat (mocked): daily budget locks the input", daily_budget_locks_the_input),
        ("log out", log_out),
    ]


def _unexpected(actual: list[str], expected: list[str]) -> list[str]:
    """Items of `actual` not matched one-for-one by `expected` (a multiset difference)."""
    remaining = list(expected)
    extra = []
    for item in actual:
        if item in remaining:
            remaining.remove(item)
        else:
            extra.append(item)
    return extra


def detector_self_test(page: Page, run: Run) -> str:
    """Proves the CSP listener works: an injected inline <script> must be reported."""
    before_csp, before_console = len(run.csp), len(run.console_errors)
    page.evaluate("""() => {
      const s = document.createElement("script");
      s.textContent = "window.__inlineRan = true";
      document.body.appendChild(s);
    }""")
    # Not time.sleep(): the sync API only delivers binding/console events while it's
    # inside a Playwright call.
    page.wait_for_timeout(1000)
    ran = page.evaluate("() => window.__inlineRan === true")
    caught = run.csp[before_csp:]
    # Expected, so not counted against the run (the browser also logs it as a console error).
    del run.csp[before_csp:]
    del run.console_errors[before_console:]
    if not caught:
        return "FAILED: an injected inline <script> was NOT reported; the violation counts above can't be trusted"
    return (f"injected inline <script> was reported ({caught[0]['directive']}, {caught[0]['disposition']}) "
            f"and {'RAN (report-only mode)' if ran else 'was blocked'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF to upload and open (default: %(default)s)")
    parser.add_argument("--wait", type=float, default=90, help="seconds to wait for the server to answer /api/health")
    parser.add_argument("--upload-timeout", type=float, default=300, help="seconds to wait for an upload to be indexed")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    pdf = args.pdf.resolve()
    if not pdf.is_file():
        raise SystemExit(f"no such PDF: {pdf}")
    wait_for_server(base_url, args.wait)

    run = Run(base_url)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed)
        run.run_steps(banner_steps(browser))
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        attach_recorders(page, run)
        run.run_steps(app_steps(page, context, run, pdf, int(args.upload_timeout * 1000)))
        self_test = detector_self_test(page, run)
        browser.close()

    print(f"e2e smoke against {base_url} (pdf: {pdf.name}, {pdf.stat().st_size / 1024:.0f} KiB)")
    for ok, name, detail, seconds in run.steps:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail} ({seconds:.1f}s)")
    if len(run.steps) < run.planned:
        print(f"  ...  {run.planned - len(run.steps)} later step(s) skipped after the failure")
    sections = [
        ("CSP violations", [f"{v['disposition']} {v['directive']} blocked={v['blocked']} at {v['source']} {v['sample']!r}" for v in run.csp]),
        ("Console errors", run.console_errors),
        ("Uncaught page errors", run.page_errors),
        ("alert() dialogs", run.dialogs),
        ("Requests to other origins", run.foreign_requests),
        ("Unexpected HTTP errors", _unexpected(run.http_errors, EXPECTED_HTTP_ERRORS)),
        ("Expected HTTP errors that never happened", _unexpected(EXPECTED_HTTP_ERRORS, run.http_errors)),
    ]
    for title, items in sections:
        print(f"{title}: {len(items)}")
        for item in items:
            print(f"    - {item}")
    if run.console_warnings:
        print(f"Console warnings (informational): {len(run.console_warnings)}")
        for item in run.console_warnings:
            print(f"    - {item}")
    print(f"CSP detector self-test: {self_test}")

    passed = (
        len(run.steps) == run.planned
        and all(ok for ok, *_ in run.steps)
        and not any(items for _, items in sections)
        and not self_test.startswith("FAILED")
    )
    print(f"Result: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
