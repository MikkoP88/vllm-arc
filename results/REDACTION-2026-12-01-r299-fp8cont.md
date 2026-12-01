# REDACTION 2026-12-01 — r299 fp8cont bank (law 8)

Bank: `results/2026-12-01-p649-r299-fp8cont/`

All three launch serve logs carried the rig literal in the API server's
request-log lines (the engine logs the bind peer; the probes themselves run
in-container via 127.0.0.1, so — unlike the r290 bank — there is no client
literal in these logs):

| pattern | files | per-file count |
|---|---|---|
| rig literal | 3/3 serve.log (launch3, launch4, launch5) | 8 each |

Method (the r290/r291 byte-exact convention — python, never MSYS sed):

* byte-level replace on raw file bytes: the rig literal ->
  `10.20.3.REDACTED`;
* newline counts asserted unchanged before every write;
* post-redaction asserts: zero surviving literals in digit-form regex
  (not substring — the replacement string contains the prefix);
* pre-redaction sha256 in `SHA256SUMS.rig`, post-redaction in
  `SHA256SUMS.serve-post` — the divergence IS the redaction record;
* the redacted bank re-scanned by `tools/leak_sweep.sh` (full pattern
  set, all passes) — clean; a post-split grep over the whole bank
  confirms zero surviving address literals (digit-form, REDACTED
  excluded).

No other bank file carries addresses (boot.txt, posture.txt,
engine_environ.txt, models.json, shipped.md5, launch logs, face JSONs,
codeword.out — the runner and probe tools take the rig address from the
environment, never in bytes).
