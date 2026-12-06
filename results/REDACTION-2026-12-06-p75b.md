# REDACTION note — the r369 PLE layer-voice close-out pull (2026-12-06)

Bank: `results/2026-12-06-p75b-r369-plelayerlog-green/`

The close-out pull banked the r369 leg bundle (boot/serve/leg/probe/
tierlog/process-env/RAM/wiring evidence + the p74d build log from
`/root/build/p75_r369_plelayerlog/`).

The sweep at pull time (the direct digit-form grep over the bank bytes
-- the bank's `.log` members are gitignored, so leak_sweep's untracked
pass skips them; the staged re-run after `git add -f` covers the same
pattern set) found exactly ONE literal:

- `serve.log:84` -- the EngineCore multiproc_executor line
  `mq_connect_ip=<rig-addr> (local)`: the rig's own address, printed by
  the engine at worker-group init (the same line as the r368 bank's
  :84; the r369 log's two NEW lines -- the layer-voice tier records --
  land at :181/:182, below it, so the position is unchanged from r368).
  Redacted byte-exactly via `perl -pi` (never MSYS sed -- CRLF
  injection) to the token `RIG_ADDR`; 1 replacement, verified `0`
  survivors bank-wide in digit form (every other dotted quad in the
  bank is `0.0.0.0` or `127.0.0.1`). The pulled `p74d_build.log` was
  clean (0 literals).

No client-literal addresses appeared in this pull (the r369 battery
runs on-rig). The rig home of the pre-redaction original:
`/root/build/p75_r369_plelayerlog/serve.log` (the bank's SHA256SUMS
are cut over the REDACTED bytes -- the bank is born-redacted).

The note itself follows the r342 convention: literals are never
printed raw in tracked bytes. This note is residue-pinned in the same
increment it was created (the r364 escape lesson).
