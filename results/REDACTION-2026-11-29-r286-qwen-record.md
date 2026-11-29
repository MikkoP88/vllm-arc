# REDACTION 2026-11-29 — r286 qwen record-face bank (law 8)

Bank: `results/2026-11-29-p649-r286-qwen-record/`

Two files in the pulled bank carried real host addresses (the serve logs —
the engine's own request-log lines record the client peer address and the
serve host bind):

| file | rig literal occurrences | client literal occurrences |
|---|---|---|
| `qf3/serve.log` | 8 | 7 |
| `q43/serve.log` | 8 | 7 |

15 occurrences per file, 30 total. All other bank files scanned clean
(face JSONs, census files, posture/boot/outcome, launch.log — the runner
and probe tools take the rig address from the environment, never in bytes).

Method (the r281/r280 byte-exact convention — python, never MSYS sed):

* byte-level replace on the raw file bytes: the rig literal ->
  `10.20.3.REDACTED`; the client literal (digit final octet) matched by
  regex -> `10.100.8.REDACTED` (a bare-prefix replace would leave the client's
  final octet behind — the first pass attempt hit exactly that and was
  discarded; the sha-pinned second pass proved the qf3 bytes still
  matched the rig-side ground truth before touching them);
* newline counts asserted unchanged before every write (qf3 855, q43
  837 lines);
* post-redaction asserts: zero surviving literals in both byte forms;
* pre-redaction sha256 preserved in `SHA256SUMS.rig` (rig-side pristine
  bank re-hashed over ssh — the local copies were only ever copied, never
  modified before the redaction); the divergence between SHA256SUMS.rig
  and SHA256SUMS IS the redaction record;
* the redacted bytes were then re-scanned by `tools/leak_sweep.sh` (full
  pattern set) as part of the bank-time gate run — clean.

Post-redaction hashes:

* `qf3/serve.log` `f8fe39d7ffa04f26d7f40f8abef8e6a70ba42f83e44343116f1bcced54ac3c8c`
* `q43/serve.log` `a77ed90c3edfb87bc91a8483e1686ea58e2c0477fa094b119462e39950530e7f`
