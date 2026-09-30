"""Regression guards for the static frontend. There is no JS test runner, so these
read static/*.{js,html,css} as text and assert the security-relevant shape."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "static"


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
