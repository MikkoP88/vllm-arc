# REDACTION — 2026-12-01: r301 cert32 battery bank

Scope: the pulled battery bank
(`results/2026-12-01-p649-cert32-battery-r301/`, 283 files) — the 11
leg `serve.log` files carry the rig address (boot banners, engine log
lines) and, on the probe-bearing legs, the client address
(request-origin lines). Law 8: banked-log host addresses get the
byte-exact redaction pass before anything is tracked (tracked ==
pushable).

Method: byte-level python rewrite (bytes in / bytes out — MSYS sed
injects CRLF): the rig literal → `10.20.3.REDACTED`, the client
literal → `10.100.8.REDACTED` (client auto-discovered from the
pre-redaction bank bytes as the one distinct non-rig 10/8 — the
r302 tool's discovery + fail-loud refuses: nothing is redacted on a
guess; ambiguity or any unexpected 172.16-31/192.168 class refuses
boot-loud). Occurrences: **179 rig + 175 client** across the 11
serve.logs (ctrl 1/0; fpc 8/7; g0 29/28; gref 1/0; lmc 8/7; m4g
36/35; m4q 8/7; m8g 36/42; m8q 8/7; mkg 36/35; mkq 8/7). Newline
count preserved per file (asserted); no other byte touched.

Bank integrity: the pull verified the bank against its own manifest
rig-side before transport (279/279) and again post-transport
(279/279). The bank's own pre-redaction manifest is preserved as
`SHA256SUMS.rig` (as banked on the rig — the pull anchor);
`SHA256SUMS` regenerates ONLY the 11 changed files' entries (order
kept), then re-verifies all entries (280/280 OK after VERDICT.md
joined the manifest at close-out — the r299 convention). No other
class of secret or credential appears in the bank (leak_sweep full
pattern set re-run after staging).

Original bytes: preserved on the rig at
`/root/build/p649/cert32_r301/` (the pull is a copy; the rig bank is
untouched by this pass).
