# REDACTION — 2026-11-29: r280 cert31 battery bank

Scope: the pulled battery bank
(`results/2026-11-29-p647-cert31-battery-r280/`, 252 files) — the 10
leg `serve.log` files carry the rig address (boot banners, engine
log lines) and, on the probe-bearing legs, the client address
(request-origin lines). Law 8: banked-log host addresses get the
byte-exact redaction pass before anything is tracked (tracked ==
pushable).

Method: byte-level python rewrite (bytes in / bytes out — MSYS sed
injects CRLF): the rig literal → `10.20.3.REDACTED`, the client
literal → `10.100.8.REDACTED`. Occurrences: 171 rig + 168 client
across the 10 serve.logs (ctrl 1/0; gref 1/0; g0 29/28; lmc 8/7;
m4g 36/35; m4q 8/7; m8g 36/35; m8q 8/7; mkg 36/42; mkq 8/7). Newline
count preserved per file (asserted); no other byte touched.

Bank integrity: the bank's `SHA256SUMS` (banked on the rig
pre-redaction, 248 entries) had its 10 `serve.log` entries
regenerated post-redaction; all 248 entries verify (`sha256sum -c`:
248 OK, 0 FAILED). No other class of secret or credential appears in
the bank (leak_sweep re-run after staging).

Original bytes: preserved on the rig at
`/root/build/p647/cert31_r280/` (the pull is a copy; the rig bank is
untouched by this pass).
