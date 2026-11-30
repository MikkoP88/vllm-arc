# REDACTION 2026-11-30 — r291 acceptance-probe bank (law 8)

Bank: `results/2026-11-30-p650-r291-accept-probe/`

All 3 cell serve logs carried real host addresses (the engine's
request-log lines record the client peer and the serve host bind):

| pattern | files | per-file count |
|---|---|---|
| rig literal | 3/3 serve.log | 1-8 |
| client literal (digit final octet) | 3/3 serve.log | 0-7 |

Method (the r281/r286/r287/r288 byte-exact convention — python, never
MSYS sed):

* byte-level replace on raw file bytes: the rig literal ->
  `10.20.3.REDACTED`; the client literal matched by digit-form regex
  (a bare-prefix replace would leave the final octet behind);
* newline counts asserted unchanged before every write;
* post-redaction asserts: zero surviving literals in BOTH byte forms
  (digit-form regex, not substring — the replacement string contains
  the prefix);
* pre-redaction sha256 preserved in `SHA256SUMS.rig`, post-redaction
  in `SHA256SUMS.serve-post` — the divergence IS the redaction
  record;
* the redacted bank re-scanned by `tools/leak_sweep.sh` (full pattern
  set, all three passes) — clean.

No other bank file carried addresses (face JSONs, census files,
posture/boot/outcome, launch log, shipped.md5 — the runner and
probe tools take the rig address from the environment, never in
bytes).
