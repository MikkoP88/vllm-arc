# REDACTION 2026-12-16 — the r430 mxfp4 lane (the qwen4 per-lane LMC matrix, lane 3/3: the mechanical chain's strongest green, one honest MTPACC covariate red)

## Scope

ELEVEN banked files in `results/2026-12-16-p77-r430-lmc-mxfp4/` were born
with real host-address bytes (law 8: tracked == pushable; the literals
live only in the untracked local layer), redacted byte-exact BEFORE the
bank's first commit. The same two service classes as the r423–r430 banks:

- `<rig-addr>` — the main-LAN rig form (the `mq_connect_ip` line in the
  engine's DP-group leader banner; rides the serve-log captures, the
  salvage-round host-side serve-log mirror, and the battery window logs
  through the banner lines they hold)
- `<rig-addr2>` — the request-source docker-pool form (the APIServer
  access-log lines: `<addr>:<port> - "GET /v1/models ..."`), masked to the
  `10.100.8.<client>` form

Per-file byte-occurrence census (main / pool):

| File (under the bank root) | `<rig-addr>` | `<rig-addr2>` |
|---|---:|---:|
| `bat/win/L4.log` | 0 | 7 |
| `bat/win/L5.log` | 7 | 0 |
| `bat/win/LS4.log` | 0 | 7 |
| `bat/win/LS5.log` | 7 | 0 |
| `bat/win/N5.log` | 7 | 7 |
| `bat/win/R2L.log` | 7 | 7 |
| `chunkwin/pre.log` | 1 | 0 |
| `closeout/w14_restore_20261216_024920/serve_posture_before.log` | 36 | 35 |
| `serveC_afterbat.log` | 43 | 42 |
| `serveC_final.log` | 15 | 14 |
| `serve_live_tail.log` | 43 | 42 |

Totals: `<rig-addr>` **166 byte occurrences across 11 files**;
`<rig-addr2>` **161 byte occurrences across 11 files**.

## Method

Byte-exact perl in-place substitution (`perl -pi -e`, the MSYS sed
CRLF-injection law), applied before the first commit of the bank. The
post-pass sweep reads ZERO real addresses across the whole bank tree (the
masked forms `<rig-addr>` and `10.100.8.<client>` only), and ZERO matches
of any other RFC-1918 private class. The posture file's 51 CR bytes are
the as-captured W14 posture form (every bank since the mxfp8 legs banked
the same 51), untouched by the pass. The transport tgz archive was
deleted BOTH SIDES (rig + local) after the extracted trees were proven
complete (the 53-entry legdir + the 18-file closeout tree + the two
as-run tools) — never crossing the leak-sweep boundary as a member.

## Close-out provenance note

The runner's EXIT trap banks `w14_restore.log` into the leg dir and the
restore script's own evidence dir `/root/build/logs/w14_restore_20261216_024920/`
(18 files this close-out — the two-attempt record: the posture capture,
dmesg, kernel, pids, host-view dirs, pyspy, cleanup, the two serve-only
outputs and the real generation) joins the bank at close-out time as
`closeout/w14_restore_20261216_024920/` — the same layout the mxfp8 and
mxk8v4 banks carry.
