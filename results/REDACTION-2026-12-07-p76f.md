# REDACTION note — the r376 P7.6 mxk8v4 A/B close-out pull (2026-12-07)

Bank: `results/2026-12-07-p76f-r376-mxk8v4-green/`

The close-out pull banked the r376 leg bundle (both cells' boot/serve
evidence, the construction-record captures + the store census + the
environ halves, the A/B comparison + pool pairs, the battery + wiring
+ tierlog + RAM/kernel-health evidence, the W14 restore log).

The sweep at pull time (the direct digit-form grep over the bank
bytes — the bank's `.log` members are gitignored, so leak_sweep's
untracked pass skips them; the staged re-run after `git add -f`
covers the same bytes and must also exit 0) found exactly TWO host
literals, one per serve log, both the same form (the
multiproc_executor DP-group-leader line):

- `serve.log:84` — the `mq_connect_ip` line, cell A
- `serveB.log:85` — the same line, cell B

Both were redacted to `mq_connect_ip=<rig-addr> (local)` via the
byte-exact binary-mode replace (python bytes read/write — no newline
translation, no MSYS sed CRLF injection; each file verified to carry
exactly one occurrence before the replace, zero after). The two
redacted serve-log md5s: serve.log `fb7f7c1a13b75f46a1da9c05f12aff4d`,
serveB.log `e5b8001addd6e4757fffbceba3f65bd6`.

No other host addresses, credentials, or private identities appear in
the bank (the full-pattern digit grep over every member: clean). The
bank was otherwise born-clean — no redaction note owed for the
remaining 32 members (34 once VERDICT.md + SHA256SUMS join; the
SHA256SUMS are cut over the REDACTED bytes).

The rig home of the pre-redaction originals (and of the whole leg
bundle): `/root/build/p76_r376_mxkv/` — the bank's SHA256SUMS are cut
over the REDACTED bytes, the bank is born-redacted (the r372/r375 note
convention).

This note follows the r342 convention: literals are never printed raw
in tracked bytes — the site is referenced as `<rig-addr>`, the token
the logs themselves now carry. This note is residue-pinned in the same
increment it was created (the r364 escape lesson).
