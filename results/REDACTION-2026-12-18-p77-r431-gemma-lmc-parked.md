# REDACTION 2026-12-18 — the r431 gemma LMC leg (the six-launch park bank)

## Scope

The banked evidence in `results/2026-12-18-p77-r431-gemma-lmc-parked/`
was born with real host-address bytes (law 8: tracked == pushable; the
literals live only in the untracked local layer), redacted byte-exact
BEFORE the bank's first commit. The same two service classes as the
r423–r430 banks, at six-leg scale:

- the main-LAN rig form — the `mq_connect_ip` line in the engine's
  DP-group leader banner and the restore posture captures; masked to
  `<rig-addr>`
- the request-source docker-pool form — the APIServer access-log lines
  (`<addr>:<port> - "GET /v1/models ..."`); masked to
  `10.100.8.<client>`

The census below covers every address-bearing member of the bank,
including the interiors of the four `bulk-subdirs.tar.gz` archives
(marked `::` — the pass ran over the extracted trees BEFORE the
tarballs were built, so the interiors are redacted and swept as members;
the post-pass sweep extracts every tarball and reads its interiors).
`VERDICT.md` itself mentions the masked forms once each (the record
speaking the convention); it is not a redaction target and is excluded
from the census.

| Bank member (file; `::` marks a bulk-subdirs.tar.gz interior) | rig-form | pool-form |
|---|---:|---:|
| `closeout/w14_restore_20261217_022234/serve_posture_before.log` | 974 | 973 |
| `closeout/w14_restore_20261217_051433/serve_posture_before.log` | 36 | 35 |
| `closeout/w14_restore_20261217_090640/serve_posture_before.log` | 78 | 77 |
| `closeout/w14_restore_20261217_151420/serve_posture_before.log` | 169 | 168 |
| `closeout/w14_restore_20261217_193215/serve_posture_before.log` | 71 | 70 |
| `launch2-bootfail/serve_live_tail.log` | 1 | 0 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/L2.log` | 0 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/L3.log` | 7 | 0 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/L7.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/LS5.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/N1.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/N10.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/N6.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/NS3.log` | 0 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/NS4.log` | 7 | 0 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/P1.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/R4L.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: bat/win/R4N.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: chunkwin/pre.log` | 1 | 0 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: chunkwin/win.log` | 7 | 7 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: serveC_afterbat.log` | 85 | 84 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: serveC_final.log` | 22 | 21 |
| `launch3-instrument-red/bulk-subdirs.tar.gz :: serve_live_tail.log` | 85 | 84 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/L10.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/L2.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/L4.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/L6.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/L8.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/LS1.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/LS4.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/LS6.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/N2.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/N5.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/N7.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/N9.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/NS3.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/P2.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/R1L.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/R1N.log` | 0 | 7 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/R3L.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: bat/win/R3N.log` | 7 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: chunkwin/pre.log` | 8 | 0 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: serveC_afterbat.log` | 85 | 77 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: serveC_final.log` | 22 | 21 |
| `launch4-loadpath-red/bulk-subdirs.tar.gz :: serve_live_tail.log` | 85 | 77 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/L3.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/L7.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/LS5.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/N1.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/N10.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/N6.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/NS3.log` | 0 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/NS4.log` | 7 | 0 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/P1.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/R4L.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: bat/win/R4N.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: chunkwin/pre.log` | 1 | 0 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: chunkwin/win.log` | 7 | 7 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: serveC_afterbat.log` | 85 | 84 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: serveC_final.log` | 22 | 21 |
| `launch5-wrapseat-red/bulk-subdirs.tar.gz :: serve_live_tail.log` | 85 | 84 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/L3.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/L6.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/L9.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/LS4.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/N10.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/N2.log` | 0 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/N3.log` | 7 | 0 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/N6.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/NS1.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/NS6.log` | 0 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/P1.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/P2.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/R1L.log` | 7 | 0 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/R3L.log` | 0 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/R3N.log` | 7 | 7 |
| `launch6-parked/bulk-subdirs.tar.gz :: bat/win/R4L.log` | 7 | 0 |
| `launch6-parked/bulk-subdirs.tar.gz :: chunkwin/pre.log` | 1 | 0 |
| `launch6-parked/bulk-subdirs.tar.gz :: chunkwin/win.log` | 7 | 7 |
| `launch6-parked/serve_live_tail.log` | 106 | 105 |
| `launch6-parked/serveC_afterbat.log` | 106 | 105 |
| `launch6-parked/serveC_final.log` | 29 | 28 |

Totals: rig-form **2472 byte occurrences across 67 files**; pool-form **2429 byte occurrences across 62 files** (of 82 address-bearing members; the two forms co-occur in 47).
## Method

Byte-exact perl in-place substitution (`perl -pi -e`, the MSYS sed
CRLF-injection law avoided), applied to the extracted trees before the
bank was assembled — every copy and every tarball in the bank derives
from the redacted trees. The CR census held exactly: 61,751 CR bytes in
the tree before the pass = 61,751 after (the posture files' 51-CR
as-captured W14 forms untouched). The post-pass sweep reads ZERO real
addresses across the whole bank tree — the raw members AND the
extracted interiors of all four tarballs — and ZERO matches of any
other RFC-1918 private class. The transport archives (the five-leg
pull, the closeout pull, the overlay pull) were deleted after the
extracted trees were proven complete (never crossing the leak-sweep
boundary as a member; the rig side streamed, no rig-side archive).

## Close-out provenance note

Each leg's EXIT trap banks `w14_restore.log` into the leg dir and the
restore script's own evidence dir under the rig's build logs; the five
non-empty evidence trees join the bank as `closeout/w14_restore_*` (the
launch-1 restore was the no-op `W14_ALREADY_HEALTHY` — no evidence dir
exists). The bank layout law and the as-run tool provenance live in the
bank's `VERDICT.md`.
