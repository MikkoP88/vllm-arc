# REDACTION 2026-12-15 — the r430 mxfp8 lane re-leg (the qwen4 per-lane LMC matrix, the fix-round re-leg, lane 1/3 GREEN)

## Scope

Ten banked files in `results/2026-12-15-p77-r430-lmc-mxfp8-releg/` were
born with real host-address bytes (law 8: tracked == pushable; the
literals live only in the untracked local layer), all redacted byte-exact
BEFORE the bank's first commit. Two address classes, the same two service
classes as the r423–r429 banks:

- `<rig-addr>` — the main-LAN rig form (the `mq_connect_ip` line in the
  engine's DP-group leader banner)
- `<rig-addr2>` — the request-source docker-pool form (the APIServer
  access-log lines: `<addr>:<port> - "GET /v1/models ..."`)

Per-file byte-occurrence census (main / pool):

| File (under the bank root) | `<rig-addr>` | `<rig-addr2>` |
|---|---:|---:|
| `closeout/w14_restore_20261215_204345/serve_posture_before.log` (the EXIT-trap restore's posture capture, the heaviest member) | 183 | 182 |
| `serveC_afterbat.log` | 36 | 42 |
| `serveC_final.log` | 15 | 14 |
| `chunkwin/pre.log` | 8 | 7 |
| `bat/win/L10.log` | 7 | 0 |
| `bat/win/N10.log` | 7 | 7 |
| `bat/win/NS4.log` | 7 | 0 |
| `bat/win/L9.log` | 0 | 7 |
| `bat/win/NS3.log` | 0 | 7 |
| `bat/win/R4N.log` | 0 | 7 |

Totals: `<rig-addr>` **263 byte occurrences across 7 files**;
`<rig-addr2>` **273 byte occurrences across 8 files**.

## Method

Byte-exact perl in-place substitution (`perl -pi -e`, the MSYS sed
CRLF-injection law), applied before the first commit of the bank; the
post-pass re-sweep reads zero matches for the full RFC-1918 private
pattern across the whole bank tree. The two transport tgz archives were
deleted BOTH SIDES (rig + local) after the extracted trees were proven
complete 332/332 + 11/11 — never crossing the leak-sweep boundary as
members.

## Close-out provenance note

The runner's EXIT trap banks `w14_restore.log` into the leg dir but does
NOT copy the restore script's own evidence dir; per the run-1 bank
convention the evidence dir
`/root/build/logs/w14_restore_20261215_204345/` (11 files: the posture
capture `serve_posture_before.log`, dmesg before/after/new, kernel,
pids-after, host-view-dirs before/after, pyspy-before, cleanup, the
serve-only output and the real generation `gen.txt`) joins the bank at
close-out time as `closeout/w14_restore_20261215_204345/` — the same
layout the run-1 bank carries.
