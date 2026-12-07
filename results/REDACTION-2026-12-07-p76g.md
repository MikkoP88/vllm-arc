# REDACTION note — the r377/r377a P7.6(g) mxfp4 two-run close-out pull (2026-12-07)

Bank: `results/2026-12-07-p76g-r377-mxfp4-green/`

The close-out pull banked the r377a GREEN re-leg bundle (both cells'
boot/serve evidence, the construction-record captures + the store
census + the environ halves, the A/B comparison + pool pairs, the
battery + wiring + tierlog + RAM/kernel-health evidence, the W14
restore log) AND the r377 RED first-leg bundle (the honest two-run
record: `run1_red_p74h/` — the crash evidence that named the
caller flag-contract defect, preserved verbatim).

The sweep at pull time (the direct digit-form grep over the bank
bytes — the bank's `.log` members are gitignored, so leak_sweep's
untracked pass skips them; the staged re-run after `git add -f`
covers the same bytes and must also exit 0) found exactly FOUR host
literals, one per serve log, all the same form (the
multiproc_executor DP-group-leader line):

- `serve.log:84` — the `mq_connect_ip` line, cell A (GREEN re-leg)
- `serveB.log:85` — the same line, cell B (GREEN re-leg)
- `run1_red_p74h/serve.log:84` — cell A (RED run 1)
- `run1_red_p74h/serveB.log:85` — cell B (RED run 1)

All four were redacted to `mq_connect_ip=<rig-addr> (local)` via the
byte-exact binary-mode replace (python bytes read/write — no newline
translation, no MSYS sed CRLF injection; each file verified to carry
exactly one occurrence before the replace, zero after). The four
redacted serve-log md5s: serve.log
`2d7151c682ab6326a37cf8478cd64450`, serveB.log
`5acd178c6d3e1bb7c4b77108186fe08f`,
`run1_red_p74h/serve.log` `c06dc43fbb3f448935fbe76d4cc6a822`,
`run1_red_p74h/serveB.log` `dcadc91e2fd4fc315e19448aeeb19f94`.

No other host addresses, credentials, or private identities appear in
the bank (the full-pattern digit grep over every member: clean). The
bank was otherwise born-clean — no redaction note owed for the
remaining 59 members (61 once VERDICT.md + SHA256SUMS join; the
SHA256SUMS are cut over the REDACTED bytes).

The rig home of the pre-redaction originals (and of the whole leg
bundle): `/root/build/p76_r377a_mxkv/` (the GREEN re-leg) and
`/root/build/p76_r377_mxkv/` (the RED run-1 evidence, PRESERVED
untouched by the re-leg's own bank-dir law) — the bank's SHA256SUMS
are cut over the REDACTED bytes, the bank is born-redacted (the
r372/r375/r376 note convention).

This note follows the r342 convention: literals are never printed raw
in tracked bytes — the site is referenced as `<rig-addr>`, the token
the logs themselves now carry. This note is residue-pinned in the same
increment it was created (the r364 escape lesson).
