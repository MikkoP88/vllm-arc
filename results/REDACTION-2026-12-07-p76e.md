# REDACTION note — the r375 P7.6 MX-KV A/B close-out pull (2026-12-07)

Bank: `results/2026-12-07-p76e-r375-mxqsa-wiring-green/`

The close-out pull banked the r375 leg bundle (both cells' boot/serve
evidence, the construction-record captures + the store census + the
environ halves, the A/B comparison + pool pairs, the battery + wiring
+ tierlog + RAM/kernel-health evidence, the W14 restore log) plus the
p74f build log.

The sweep at pull time (the direct digit-form grep over the bank
bytes — the bank's `.log` members are gitignored, so leak_sweep's
untracked pass skips them; the staged re-run after `git add -f`
covers the same bytes and must also exit 0) found exactly TWO host
literals, one per serve log, both the same form:

- `serve.log:84` — `mq_connect_ip=<rig-addr> (local)` (the
  multiproc_executor DP-group-leader line, cell A)
- `serveB.log:85` — the same line, cell B

Both were redacted to `mq_connect_ip=RIG_ADDR` via the byte-exact
binary-mode replace (python bytes read/write — no newline
translation, no MSYS sed CRLF injection; each file verified to carry
exactly one occurrence before the replace, zero after). The two
redacted serve-log md5s: serve.log `6bc2a6f5c8cfd5c26a25974bf3f0eb9d`,
serveB.log `a5f573e18c925e7fba7125c45ec26e30`.

No other host addresses, credentials, or private identities appear in
the bank (the full-pattern digit grep over every member: clean). The
bank was otherwise born-clean — no redaction note owed for the
remaining 37 members.

The rig home of the pre-redaction originals (and of the whole leg
bundle): `/root/build/p76_r375_mxkv/` — the bank's SHA256SUMS are cut
over the REDACTED bytes, the bank is born-redacted (the r372 note
convention).

This note follows the r342 convention: literals are never printed raw
in tracked bytes — the site is referenced as `<rig-addr>`, the token
the logs themselves now carry (a sweep hit on this note's own earlier
form was caught by leak_sweep's untracked pass at bank time and
repaired in this same increment, before any staging). This note is
residue-pinned in the same increment it was created (the r364 escape
lesson).
