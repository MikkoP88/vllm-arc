# REDACTION 2026-12-16 — the r430 mxk8v4 lane run 2 (the qwen4 per-lane LMC matrix, lane 2/3 run 2: the device-level crash captured, no verdict line)

## Scope

FOUR banked files in `results/2026-12-16-p77-r430-lmc-mxk8v4-releg/`
were born with real host-address bytes (law 8: tracked == pushable;
the literals live only in the untracked local layer), redacted
byte-exact BEFORE the bank's first commit. Two address classes, the
same two service classes as the r423–r430 banks:

- `<rig-addr>` — the main-LAN rig form (the `mq_connect_ip` line in
  the engine's DP-group leader banner; in the run-2 bank it also
  rides the salvage round's host-side serve-log mirror and the two
  serve-log captures the crash arm still reached, via the banner
  lines they hold)
- `<rig-addr2>` — the request-source docker-pool form (the APIServer
  access-log lines: `<addr>:<port> - "GET /v1/models ..."`)

Per-file byte-occurrence census (main / pool):

| File (under the bank root) | `<rig-addr>` | `<rig-addr2>` |
|---|---:|---:|
| `closeout/w14_restore_20261216_004156/serve_posture_before.log` (the EXIT-trap restore's posture capture) | 120 | 119 |
| `serve_live_tail.log` (the salvage round's host-side `tail -F` mirror — the crash-evidence capture this bank exists for: the banner + access-log lines it tailed before the engine died) | 8 | 7 |
| `serveC_final.log` (the final docker-cp serve-log capture) | 8 | 7 |
| `serveC_afterbat.log` (the battery-window capture) | 8 | 7 |

Totals: `<rig-addr>` **144 byte occurrences across 4 files**;
`<rig-addr2>` **140 byte occurrences across 4 files**.

## Method

Byte-exact perl in-place substitution (`perl -pi -e`, the MSYS sed
CRLF-injection law), applied before the first commit of the bank;
the post-pass re-sweep reads zero matches for the full RFC-1918
private pattern across the whole bank tree. The transport tgz
archive was deleted BOTH SIDES (rig + local) after the extracted
trees were proven complete (267-file legdir + the 11-file closeout
tree + the two as-run tools) — never crossing the leak-sweep
boundary as a member. The posture file's 51 CR bytes are the
as-captured W14 posture form (every bank since the mxfp8 legs
banked the same 51), untouched by the pass.

## Close-out provenance note

The runner's EXIT trap banks `w14_restore.log` into the leg dir but
does NOT copy the restore script's own evidence dir; per the run-1
bank convention the evidence dir
`/root/build/logs/w14_restore_20261216_004156/` (11 files: the
posture capture `serve_posture_before.log`, dmesg after/new,
kernel, pids-after, host-view-dirs before/after, pyspy-before,
cleanup, the serve-only output and the real generation `gen.txt`)
joins the bank at close-out time as
`closeout/w14_restore_20261216_004156/` — the same layout the
mxfp8 and mxk8v4 run-1 banks carry.
