# REDACTION note — the r372 P7.6 IDX-DTYPE A/B close-out pull (2026-12-06)

Bank: `results/2026-12-06-p76-r372-idxdtype-green/`

The close-out pull banked the r372 leg bundle (both cells' boot/serve
evidence, the construction-record captures + environ halves, the A/B
comparison + pool pairs, the battery + wiring + tierlog + RAM/
kernel-health evidence, the W14 restore log).

The sweep at pull time (the direct digit-form grep over the bank bytes
-- the bank's `.log` members are gitignored, so leak_sweep's untracked
pass skips them; the staged re-run after `git add -f` covers the same
pattern set) found exactly TWO literals, one per cell:

- `serve.log:85` and `serveB.log:84` -- the EngineCore
  multiproc_executor line `mq_connect_ip=<rig-addr> (local)`: the rig's
  own address, printed by the engine at worker-group init in BOTH
  cells (the same line class as the r369/r370 banks). Redacted
  byte-exactly via `perl -pi` (never MSYS sed -- CRLF injection) to
  the token `RIG_ADDR`; 1 replacement per file, verified 0 survivors
  bank-wide in digit form. No client-literal addresses appeared (the
  batteries run on-rig).

The rig home of the pre-redaction originals:
`/root/build/p76_r372_idxdtype/` (the bank's SHA256SUMS are cut over
the REDACTED bytes -- the bank is born-redacted).

The note itself follows the r342 convention: literals are never printed
raw in tracked bytes. This note is residue-pinned in the same increment
it was created (the r364 escape lesson).
