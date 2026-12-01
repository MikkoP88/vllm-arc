# REDACTION — 2026-12-01: r303 T1-census bank

Scope: the pulled census bank
(`results/2026-12-01-p649-r303-t1census/`) — the two leg `serve.log`
files carry the rig address (boot banners, engine log lines) and the
client address (request-origin lines). Law 8: banked-log host
addresses get the byte-exact redaction pass before anything is
tracked (tracked == pushable).

Method: byte-level python rewrite (bytes in / bytes out — MSYS sed
injects CRLF): the rig literal → `10.20.3.REDACTED`, the client
literal → `10.100.8.REDACTED` (the same distinct non-rig 10/8 the
r301 battery note recorded, re-discovered from this bank's own
pre-redaction bytes; fail-loud discovery — no guesses). Occurrences:
**2 rig + 14 client** across the 2 serve.logs (fpc 1/7;
ctrl 1/7). Newline count preserved per file (asserted); no other
byte touched.

Bank integrity: the pull verified the bank against its own manifest
rig-side before transport (50/50) and the unchanged entries again
post-transport (48/48 + exactly the 2 redacted entries changed). The
leg's own pre-redaction manifest is preserved as `SHA256SUMS.rig`;
`SHA256SUMS` regenerates the 2 changed entries (order kept) and joins
`logs/launch.log` + `VERDICT.md` at close-out (the r299 convention).
No other class of secret or credential appears in the bank
(leak_sweep full pattern set re-run after staging).

Original bytes: preserved on the rig at
`/root/build/p649/r303_t1census/` (the pull is a copy; the rig bank
is untouched by this pass).
