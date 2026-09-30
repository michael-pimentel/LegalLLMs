"""Browser smoke test for the web UI. Manual: it is not collected by pytest, needs a
running server, and needs Playwright from requirements-e2e.txt in its own venv (see
CLAUDE.md > Commands).

Drives headless Chromium against --base-url: signs up a fresh user, loads the sample
contract and opens it in the inspector, uploads a PDF and opens it in the inspector
(pdf.js canvas + text layer), then logs out. Throughout, it records every
Content-Security-Policy violation, console error, uncaught page error, alert() and
request to another origin, and checks the security headers. It asks no questions, so
it makes no LLM calls. Exit status 0 only if every step passed and nothing was recorded.

Each run creates one account (e2e-<random>@example.com) on the target server.
"""
from __future__ import annotations

import argparse
import secrets
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from playwright.sync_api import Page, sync_playwright

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PDF = REPO / "data" / "sample_contract.pdf"
WORKER_PATH = "/static/vendor/pdfjs/pdf.worker.min.js"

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


@dataclass
class Run:
    base_url: str
    steps: list[tuple[bool, str, str, float]] = field(default_factory=list)
    csp: list[dict] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    console_warnings: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    dialogs: list[str] = field(default_factory=list)
    foreign_requests: list[str] = field(default_factory=list)
    workers: list[str] = field(default_factory=list)

    def step(self, name: str, check: Callable[[], str | None]) -> bool:
        started = time.monotonic()
        try:
            detail, ok = check() or "", True
        except Exception as exc:  # noqa: BLE001 - any failure fails the step; the message is the report
            detail, ok = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}", False
            if self.dialogs:
                detail += f" | alert(): {self.dialogs[-1]}"
        self.steps.append((ok, name, detail, time.monotonic() - started))
        return ok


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

    page.on("console", on_console)
    page.on("pageerror", lambda exc: run.page_errors.append(str(exc)))
    page.on("dialog", on_dialog)
    page.on("request", on_request)
    page.on("worker", lambda worker: run.workers.append(worker.url))


def smoke(page: Page, run: Run, pdf: Path, upload_timeout_ms: int) -> None:
    base = run.base_url
    email, password = f"e2e-{secrets.token_hex(6)}@example.com", secrets.token_urlsafe(12)
    main_response = {}

    def load_page() -> str:
        main_response["res"] = page.goto(f"{base}/")
        assert main_response["res"].ok, main_response["res"].status
        page.wait_for_selector("#authScreen", state="visible")
        return security_headers(main_response["res"].headers)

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
        assert page.is_hidden("#sampleNotice"), "sample notice shown before any document"
        return email

    def load_sample() -> str:
        page.click("#trySampleBtn")
        page.wait_for_selector('.doc-item:has-text("service_agreement.txt")')
        assert page.is_visible("#sampleNotice"), "sample notice not shown for a sample-only user"
        return page.inner_text("#statusText")

    def inspect_sample() -> str:
        page.click('.doc-item:has-text("service_agreement.txt")')
        page.wait_for_selector("#citationModal.active")
        page.wait_for_selector("#modalDocViewport .doc-chunk-block")
        blocks = page.locator("#modalDocViewport .doc-chunk-block").count()
        page.click("#closeModalBtn")
        page.wait_for_selector("#citationModal:not(.active)", state="attached")
        return f"{blocks} chunk blocks rendered"

    def fonts() -> str:
        loaded = page.evaluate(LOADED_FONTS)
        ours = sorted({f for f in loaded if f.split(" ")[0] in ("Inter", "Fira")})
        assert any(f.startswith("Inter ") for f in ours), f"Inter not loaded: {loaded}"
        assert any(f.startswith("Fira Code ") for f in ours), f"Fira Code not loaded: {loaded}"
        return ", ".join(ours)

    def upload_pdf() -> str:
        page.set_input_files("#fileInput", str(pdf))
        page.wait_for_selector(f'.doc-item:has-text("{pdf.name}")', timeout=upload_timeout_ms)
        assert page.is_hidden("#sampleNotice"), "sample notice still shown after a real upload"
        return page.inner_text("#statusText")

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

    def log_out() -> str:
        with page.expect_navigation():
            page.click("#logoutBtn")
        page.wait_for_selector("#authScreen", state="visible")
        state = page.evaluate("""() => ({
          token: localStorage.getItem("legalllms_token"),
          appHidden: document.getElementById("appLayout").hidden,
          messages: document.querySelectorAll("#messagesList > *").length,
          docs: document.querySelectorAll(".doc-item").length,
          inspector: document.getElementById("modalDocViewport").textContent.includes("Section"),
          title: document.getElementById("authTitle").textContent,
        })""")
        assert state["token"] is None, "token still in localStorage"
        assert state["appHidden"] and state["messages"] == 0 and state["docs"] == 0, state
        assert not state["inspector"], "inspector still holds document text"
        assert state["title"] == "Log in", f"auth card in {state['title']!r} mode after logout"
        return "reloaded; token gone; no messages, documents or inspector text; card in login mode"

    for name, check in [
        ("security headers on the page", load_page),
        ("security headers on an API response", api_headers),
        ("API docs exposure", docs_status),
        ("sign up", sign_up),
        ("load the sample contract", load_sample),
        ("open the sample in the inspector", inspect_sample),
        ("self-hosted fonts loaded", fonts),
        (f"upload {pdf.name}", upload_pdf),
        (f"open {pdf.name} in the inspector", inspect_pdf),
        ("log out", log_out),
    ]:
        if not run.step(name, check):
            break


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
        page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
        attach_recorders(page, run)
        smoke(page, run, pdf, int(args.upload_timeout * 1000))
        self_test = detector_self_test(page, run)
        browser.close()

    print(f"e2e smoke against {base_url} (pdf: {pdf.name}, {pdf.stat().st_size / 1024:.0f} KiB)")
    for ok, name, detail, seconds in run.steps:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail} ({seconds:.1f}s)")
    sections = [
        ("CSP violations", [f"{v['disposition']} {v['directive']} blocked={v['blocked']} at {v['source']} {v['sample']!r}" for v in run.csp]),
        ("Console errors", run.console_errors),
        ("Uncaught page errors", run.page_errors),
        ("alert() dialogs", run.dialogs),
        ("Requests to other origins", run.foreign_requests),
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
        all(ok for ok, *_ in run.steps)
        and len(run.steps) == 10
        and not any(items for _, items in sections)
        and not self_test.startswith("FAILED")
    )
    print(f"Result: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
