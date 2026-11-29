# REDACTION — 2026-11-29: r281 ramble-capture bank

Scope: the pulled r281 bank
(`results/2026-11-29-p647-r281-ramble/`, 30 files) — the 4 leg
`serve.log` files carry the rig address (boot banners) and the mkg
leg additionally the client address (request-origin lines). Law 8:
banked-log host addresses get the byte-exact redaction pass before
anything is tracked.

Method: byte-level python rewrite (bytes in / bytes out — MSYS sed
injects CRLF): the rig literal → `10.20.3.REDACTED`, the client
literal → `10.100.8.REDACTED`. Occurrences: 18 rig + 7 client
across the 4 serve.logs (m4g 1/0; mkg 1/7; m8g 8/0; g0 8/0).
Newline count preserved per file (asserted); no other byte touched.

Bank integrity: the bank's `SHA256SUMS` (banked on the rig
pre-redaction, 28 entries) had its 4 `serve.log` entries regenerated
post-redaction; all 28 entries verify (`sha256sum -c`: 28 OK,
0 FAILED). `SHA256SUMS.rig` preserves the pre-redaction hashes —
the divergence between the two files IS the redaction record.

Original bytes: preserved on the rig at
`/root/build/p647/r281_ramble/` (the pull is a copy; the rig bank is
untouched by this pass).
