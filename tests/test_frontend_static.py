"""Regression guards for the static frontend. There is no JS test runner, so these
read static/*.{js,html,css} as text and assert the security-relevant shape."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "static"
VENDOR = STATIC / "vendor"
VENDOR_META = {"SHA256SUMS", "README.md", ".gitattributes"}


def _read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def _matched(js: str, start: int, open_: str, close: str) -> int:
    """Index just past the bracket that closes the one at `start`."""
    depth = 0
    for i in range(start, len(js)):
        depth += 1 if js[i] == open_ else -1 if js[i] == close else 0
        if depth == 0:
            return i + 1
    raise AssertionError(f"unbalanced {open_}{close} at {start}")


def _function_body(js: str, name: str) -> str:
    """The `{ ... }` body of `function name(...)` (bracket-matched; parameters may
    contain braces, e.g. defaults or destructuring)."""
    params_end = _matched(js, re.search(rf"function {name}\(", js).end() - 1, "(", ")")
    start = js.index("{", params_end)
    return js[start: _matched(js, start, "{", "}")]


_HTML_SINK = re.compile(r"\.(?:innerHTML|outerHTML)\s*\+?=(?!=)\s*")


def _assigns_only_string_literals(js: str, pos: int) -> bool:
    """True when the expression at `pos` is string literals joined by `+`, up to `;`:
    no variables and no `${...}` interpolation, so no data can become markup."""
    i = pos
    while True:
        while js[i].isspace():
            i += 1
        quote = js[i]
        if quote not in "'\"`":
            return False
        j = i + 1
        while js[j] != quote:
            if js[j] == "\\":
                j += 1
            elif quote == "`" and js.startswith("${", j):
                return False
            j += 1
        i = j + 1
        while js[i].isspace():
            i += 1
        if js[i] == ";":
            return True
        if js[i] != "+":
            return False
        i += 1


def _dynamic_html_sinks(js: str) -> list[str]:
    return [
        js[m.start(): js.index(";", m.end()) + 1]
        for m in _HTML_SINK.finditer(js)
        if not _assigns_only_string_literals(js, m.end())
    ]


@pytest.mark.parametrize("snippet, dynamic", [
    ('el.innerHTML = "";', False),
    ("el.innerHTML = `<div class=\"x\">Loading</div>`;", False),
    ("el.innerHTML =\n  '<svg>' +\n  '</svg>';", False),
    ("el.innerHTML = `<b>${name}</b>`;", True),
    ("el.innerHTML = name;", True),
    ('el.innerHTML = "<b>" + name + "</b>";', True),
    ("el.outerHTML += `${x}`;", True),
    ("if (el.innerHTML === x) {}", False),
])
def test_the_html_sink_guard_itself_catches_dynamic_markup(snippet: str, dynamic: bool) -> None:
    assert bool(_dynamic_html_sinks(snippet)) is dynamic


def test_no_markup_is_ever_built_from_data() -> None:
    js = _read("app.js")

    assert _dynamic_html_sinks(js) == []
    for sink in ("insertAdjacentHTML", "document.write", "outerHTML", "createContextualFragment"):
        assert sink not in js, sink


def test_pdfjs_never_evaluates_pdf_content() -> None:
    js = _read("app.js")

    assert js.count("getDocument(") == 1
    call = js[js.index("getDocument("):]
    call = call[: call.index("});")]
    assert re.search(r"\bisEvalSupported:\s*false\b", call)  # CVE-2024-4367


def test_the_tool_trace_drawer_is_gone() -> None:
    for name in ("app.js", "index.html", "style.css"):
        text = _read(name)
        assert "tool_trace" not in text and "tool-trace" not in text, name


def test_the_ui_no_longer_reads_providers_or_shows_a_model() -> None:
    js, html = _read("app.js"), _read("index.html")

    assert "/api/providers" not in js
    assert "providerSelect" not in html + js and "activeModelTag" not in html + js


def test_logout_and_every_401_clear_the_token_and_reload() -> None:
    js = _read("app.js")

    end = _function_body(js, "endSession")
    assert "localStorage.removeItem(AUTH_TOKEN_KEY)" in end and "location.reload()" in end
    assert js.count("localStorage.removeItem(AUTH_TOKEN_KEY)") == 1  # only endSession clears it
    assert "endSession({ expired: true })" in _function_body(js, "authFetch")
    assert "endSession({ expired: false })" in js  # logout


def test_the_session_reload_cannot_loop() -> None:
    js = _read("app.js")
    end = _function_body(js, "endSession")

    # The only reload in the app, and it's behind both guards.
    assert js.count("location.reload()") == 1
    guard = end.index("if (tokenCleared && claimSessionReload())")
    assert guard < end.index("location.reload()")
    # Guard 1: the token must really be gone before reloading.
    assert "tokenCleared = localStorage.getItem(AUTH_TOKEN_KEY) === null;" in end
    # Guard 2: at most one reload per 5 s, remembered across the reload; no storage -> no reload.
    assert re.search(r"const MIN_MS_BETWEEN_SESSION_RELOADS = 5000;", js)
    claim = _function_body(js, "claimSessionReload")
    assert "sessionStorage.getItem(SESSION_RELOAD_AT_KEY)" in claim
    assert "sessionStorage.setItem(SESSION_RELOAD_AT_KEY" in claim
    assert "< MIN_MS_BETWEEN_SESSION_RELOADS) return false;" in claim
    assert re.search(r"catch \(err\) \{\s*return false;\s*\}", claim)
    # The no-reload fallback still clears the previous user's workspace.
    assert end.index("wipeWorkspace();") > end.index("location.reload()")
    wipe = _function_body(js, "wipeWorkspace")
    for cleared in ("messagesList.replaceChildren()", "modalDocViewport.replaceChildren()",
                    "pdfTextLayers = []", "setSampleNotice(false)", "setProcessing(false)"):
        assert cleared in wipe, cleared


def test_the_session_expired_notice_is_shown_once() -> None:
    js = _read("app.js")

    notice = _function_body(js, "showSessionExpiredNoticeOnce")
    assert 'const SESSION_EXPIRED_MESSAGE = "Your session expired. Please log in again.";' in js
    assert "showAuthMessage(SESSION_EXPIRED_MESSAGE)" in notice
    assert "sessionStorage.removeItem(SESSION_EXPIRED_KEY)" in notice


# --- CSP readiness: nothing inline, nothing from another origin ----------------------------------------

def test_the_page_has_no_inline_code_or_styles() -> None:
    html = _read("index.html")

    assert not re.search(r"\sstyle\s*=", html, re.I)
    assert "<style" not in html.lower()
    assert not re.search(r"\son[a-z]+\s*=", html, re.I)
    assert "javascript:" not in html.lower()
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.S | re.I)
    assert scripts and all("src=" in attrs and not body.strip() for attrs, body in scripts)


def test_app_js_puts_no_style_attributes_in_markup() -> None:
    # style="" in parsed markup is blocked by style-src 'self'; el.style.x (CSSOM) is not.
    assert "style=" not in _read("app.js")


def test_nothing_is_loaded_from_another_origin() -> None:
    html = _read("index.html")

    for name in ("style.css", "app.js"):
        assert not re.search(r"https?://|//cdn|googleapis|gstatic", _read(name)), name
    assert re.findall(r'<script[^>]*\bsrc="([^"]+)"', html) == ["/static/vendor/pdfjs/pdf.min.js", "/static/app.js"]
    assert re.findall(r'<link[^>]*\bhref="([^"]+)"', html) == ["/static/style.css"]
    assert not re.search(r"<(img|iframe|source|embed|object|video|audio)\b", html, re.I)
    # The only absolute URL is the "backend not running" banner's link (a navigation, not a load).
    assert re.findall(r'https?://[^\s"<]+', html) == ["http://localhost:8000/", "http://localhost:8000"]
    assert '"/static/vendor/pdfjs/pdf.worker.min.js"' in _read("app.js")  # same-origin worker, no blob:


def test_css_imports_nothing_and_every_font_url_is_vendored() -> None:
    css = _read("style.css")

    assert "@import" not in css
    urls = re.findall(r"url\(\s*[\"']?([^\"')]+)", css)
    assert urls
    for url in urls:
        assert url.startswith("vendor/fonts/") and (STATIC / url).is_file(), url


def test_inter_is_self_hosted_in_exactly_the_weights_the_css_uses() -> None:
    css = _read("style.css")
    faces = re.findall(r"@font-face\s*\{(.*?)\}", css, re.S)
    inter = {int(re.search(r"font-weight:\s*(\d+)", f).group(1)) for f in faces if "'Inter'" in f}
    rules = re.sub(r"@font-face\s*\{.*?\}", "", css, flags=re.S)

    assert inter == {400} | {int(w) for w in re.findall(r"font-weight:\s*(\d+)", rules)}


def test_the_hidden_attribute_beats_component_display_rules() -> None:
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}", _read("style.css"))


# --- vendored assets ------------------------------------------------------------------------------------

def test_vendored_files_match_their_pinned_hashes() -> None:
    pinned = {}
    for line in (VENDOR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        pinned[path] = digest
    on_disk = {p.relative_to(VENDOR).as_posix() for p in VENDOR.rglob("*") if p.is_file()} - VENDOR_META

    assert set(pinned) == on_disk
    for path, digest in pinned.items():
        assert hashlib.sha256((VENDOR / path).read_bytes()).hexdigest() == digest, path


def test_vendored_pdfjs_is_3_11_174_with_its_license() -> None:
    for name in ("pdf.min.js", "pdf.worker.min.js"):
        assert '"3.11.174"' in (VENDOR / "pdfjs" / name).read_text(encoding="utf-8"), name
    assert "Apache License" in (VENDOR / "pdfjs" / "LICENSE").read_text(encoding="utf-8")
    for license_file in ("LICENSE-Inter.txt", "LICENSE-FiraCode.txt"):
        assert "SIL OPEN FONT LICENSE" in (VENDOR / "fonts" / license_file).read_text(encoding="utf-8").upper()


# --- requests, errors and state ---------------------------------------------------------------------

def _opening_tag(html: str, element_id: str) -> str:
    start = html.index(f'id="{element_id}"')
    return html[html.rfind("<", 0, start): html.index(">", start) + 1]


def _code(js: str) -> str:
    """JS without // line comments (app.js has none inside strings), so guards match code only."""
    return re.sub(r"(^|\s)//[^\n]*", r"\1", js)


def test_no_blocking_dialogs() -> None:
    js = _code(_read("app.js"))
    for dialog in ("alert(", "confirm(", "prompt("):
        assert dialog not in js, dialog


def test_every_request_goes_through_the_safe_response_parser() -> None:
    js = _code(_read("app.js"))

    # One place parses bodies, and it tolerates non-JSON (a proxy's HTML 502, an empty 413).
    assert js.count(".json()") == 1 and ".json()" in _function_body(js, "readJson")
    # fetch() is called only by authFetch and api; authFetch only by api.
    assert len(re.findall(r"\bfetch\(", js)) == 2
    assert re.search(r"\bfetch\(", _function_body(js, "authFetch"))
    assert re.search(r"\bfetch\(", _function_body(js, "api"))
    assert len(re.findall(r"\bauthFetch\(", js)) == 2  # the definition and the call in api()
    api = _function_body(js, "api")
    assert "authFetch(" in api and "readJson(res)" in api and "messageForStatus(res.status)" in api
    assert 'failure(0, "offline", OFFLINE_MESSAGE)' in api
    assert "const OFFLINE_MESSAGE = \"You're offline. Check your connection.\";" in js


def test_without_the_backend_the_page_shows_only_the_banner() -> None:
    html, js = _read("index.html"), _read("app.js")

    # Visible by default (app.js may not even load); the app stays hidden until it reaches the backend.
    assert "hidden" not in _opening_tag(html, "backendBanner")
    assert "hidden" in _opening_tag(html, "authScreen") and "hidden" in _opening_tag(html, "appLayout")
    assert "Backend not running. Start it with run-dev.bat and open" in html
    check = _function_body(js, "backendIsRunning")
    assert 'location.protocol === "file:"' in check and '"/api/health"' in check
    start = _function_body(js, "startApp")
    assert start.index("backendIsRunning()") < start.index("showAuthScreen()")
    assert start.index("backendIsRunning()") < start.index("showApp()")


def test_the_auth_card_is_back_in_login_mode_after_signing_in() -> None:
    js = _read("app.js")

    submit = js[js.index('authForm.addEventListener("submit"'):]
    submit = submit[: submit.index("\n  });")]
    assert submit.index('setAuthMode("login")') < submit.index("showApp()")
    assert "renderAuthMode()" in _function_body(js, "showAuthScreen")


def test_citations_and_the_inspector_never_show_a_raw_chunk_id() -> None:
    js = _read("app.js")

    assert not re.search(r"(textContent|title|innerText)\s*=[^;]*\bchunk_id\b", js)
    assert "chip.dataset.chunkId = c.chunk_id" in js


def test_uploads_never_overlap_and_always_reset_the_file_input() -> None:
    upload = _function_body(_read("app.js"), "handleFileUpload")

    assert upload.index("if (isUploading)") < upload.index("api(")
    assert upload.count('fileInput.value = ""') == 2  # the ignored overlap and after every attempt


def test_the_chat_timeout_comes_from_the_server_config() -> None:
    run = _function_body(_read("app.js"), "runChat")

    assert "await clientConfigReady" in run
    assert "timeoutMs: clientConfig ? clientConfig.chat_timeout_seconds * 1000 : 0" in run
