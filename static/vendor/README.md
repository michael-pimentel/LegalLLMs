# Vendored third-party assets

Served from this origin so the Content-Security-Policy can be `'self'` only (no CDN,
no `blob:` worker). Do not edit these files; `SHA256SUMS` pins their exact bytes and
`tests/test_frontend_static.py` checks it.

| Path | Source | License |
|---|---|---|
| `pdfjs/pdf.min.js`, `pdfjs/pdf.worker.min.js` | npm `pdfjs-dist@3.11.174`, `build/` (byte-identical to the cdnjs `pdf.js/3.11.174` files the app used before) | Apache-2.0, `pdfjs/LICENSE` |
| `fonts/inter-{latin,latin-ext}-{400,500,600,700}-normal.woff2` | npm `@fontsource/inter@5.3.0`, `files/` | SIL OFL 1.1, `fonts/LICENSE-Inter.txt` |
| `fonts/fira-code-{latin,latin-ext}-{400,500,600}-normal.woff2` | npm `@fontsource/fira-code@5.3.0`, `files/` | SIL OFL 1.1, `fonts/LICENSE-FiraCode.txt` |

Each tarball was checked against the npm registry's `dist.integrity` (sha512) on
2026-09-29. Font weights are only the ones `style.css` uses; `@font-face` rules and
`unicode-range` values come from the packages' own CSS (`latin-ext` downloads only when
a page contains those characters).

pdf.js 3.x is affected by CVE-2024-4367; `app.js` passes `isEvalSupported: false`, and
the CSP (no `'unsafe-eval'`) blocks eval regardless. Upgrading to 4.x is a separate job
(ES modules only, new text-layer API).

To update: replace the files, regenerate `SHA256SUMS` (`sha256sum` format, paths
relative to this folder), and update this table.
