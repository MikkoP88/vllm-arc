# VERDICT — r430 fix round 2: the D19+D21 reader fixes proven over the banked mxk8v4 run-2 bytes

**`R430_FIXROUND2_REPLAY GREEN proofs=6/6` — 2026-12-16T01:19:23Z (two
consecutive runs byte-identical in all six proof lines; the only delta
between runs is the verdict line's own timestamp)**

The offline closure replay for the r430 mxk8v4 run-2 honest RED's two
root-caused reader defects. No rig, no engine: the corpus is the banked
run-2 leg itself (`results/2026-12-16-p77-r430-lmc-mxk8v4-releg/`,
as-run tool md5 `f01368cfee76beb3e1d38865c2843950` asserted at entry),
and — because the salvage round's host-side serve-log mirror
(`serve_live_tail.log`, the `tail -n +1 -F` redirect) survived the
`--rm` container — the replay reads the SAME bytes the leg read: the
stubbed docker capture over the mirror is proven BYTE-IDENTICAL to the
banked `r421_lines.txt` (42 lines, diff empty). Every reader runs
EXTRACTED from its own tool bytes — the never-retype law — with the
docker seat stubbed onto the banked mirror.

## The two defects closed

- **D19 — the r421 walk census needles pinned LANE GEOMETRY.** The
  needles hard-pinned `fa_gidx=5 fa_gidxs=[5]` — the fp8/mxfp8
  full-attention group index. But the kv-cache group list is
  PAGE-SIZE ORDERED, so the index is a function of the lane's own
  geometry: on mxk8v4 the 25600-B attn page changes the ordering and
  the full-attention group is index 6. The walk FIRED CORRECTLY on
  run-2 — `source=handoff (fa_gidx=6 fa_gidxs=[6] idx_layers=11)`
  exactly once, in the EngineCore, the hybrid sibling printing the
  same 6 — and the pinned needle read it as 0, false-reding a
  correct engine (`walk=0 hybrid_ok=0` on a log whose own bytes hold
  the walk). The fixed needles pin only STRUCTURAL invariants
  (`fa_gidx=[1-9][0-9]* fa_gidxs=[[1-9][0-9]*] idx_layers=11`) and
  add a CROSS-CHECK: the walk's fa must EQUAL the hybrid sibling's
  own fa (the equality is the invariant; the index itself is never a
  truth). The census line now carries `walk_fa=`/`hm_fa=`; the FAIL
  prose names the disagreement class. **Consequence: the
  wrong-slot-plan → OOB → hang hypothesis is DEAD** — the walk
  seated the right slot plan for the lane; run-2's remaining reds
  (FM2/FM3 zero-line) are honest-vacuous (no store ever completed —
  the engine died first).
- **D21 — the bare MTP window markers under `set -u`.** The run-2
  crash arm killed the runner at its own verdict assembly:
  `MTP_S1=$(logmark)` was assigned at the pass-1 window open; the
  engine died mid-probe so the early-FAIL arm returned before
  `MTP_E1=$(logmark)` was ever assigned; `bat_census` then read
  `MTP_E1` BARE — `/root/build/r430_lmc_matrix_p74t.sh: line 1322:
  MTP_E1: unbound variable` (banked leg.log L155) — and the verdict
  line never printed. The fix is SKIP-IF-UNSET guards: an unset
  marker banks a truly EMPTY window file (a FAIL arm MUST reach the
  verdict line). The naive `${MTP_E1:-0}` form is a VACUITY TRAP at
  this seat and was rejected on live evidence: GNU sed treats the
  backward range `1,0` as line 1 (rc=0), so `:-0` would bank
  serve-log line 1 as a bogus P1 window on a crash arm.

## The six proofs (the banked bytes as oracle)

- **`R430_REPLAY2_OLD_WALK_OK`** — the OLD reader (extracted from the
  banked as-run tool) over the mirror reproduces the banked census
  line BYTE-EQUAL (the comparison is replayed bytes vs banked bytes —
  `r421_census hook_ok=4 wrap=4 walk=0 walk_total=1 ... hybrid_ok=0
  ... idx11=3 ... lines=42`, exactly `leg.log` L50) plus the saved
  FAIL's own terms — the pinned needle reading 0 on a correct walk:
  the reader defect, re-derived, not retold.
- **`R430_REPLAY2_LINES_IDENT_OK`** — the stubbed docker capture over
  the mirror == the banked `r421_lines.txt`, diff byte-empty (42
  lines): the mirror IS the leg's own log read. The corpus identity
  law holds — the replay proves over the same bytes the leg read.
- **`R430_REPLAY2_NEW_WALK_OK`** — the NEW reader over the SAME
  mirror bytes: `walk=1 hybrid_ok=3 idx11=3 walk_fa=6 hm_fa=6` (the
  cross-check EQUAL) + its own `R430_C_R421WALK_OK` — the engine's
  walk proven CORRECT on the banked bytes; the honest red closed as
  a reader defect.
- **`R430_REPLAY2_OLD_BATC_OK`** — the OLD bare pair under `set -u`
  with MTP_S1 set and MTP_E1 UNSET (the leg's exact state) dies
  rc=1 with the exact `MTP_E1: unbound variable` — the run-2 runner
  kill chain reproduced; the crash arm took the verdict line with
  it.
- **`R430_REPLAY2_TRAP_OK`** — the `:-0` vacuity trap demonstrated
  live: `sed -n "1,0p"` over a 3-line stub prints LINE 1 with rc=0 —
  why the fix is skip-if-unset, never the naive guard.
- **`R430_REPLAY2_NEW_BATC_OK`** — the NEW guard under the same kill
  conditions reaches rc=0 and banks truly EMPTY windows (0 bytes, no
  bogus line-1 capture); and with the markers set it extracts the
  exact window lines (S1=2 E1=4 → L3 L4; S2=1 E2=3 → L2 L3) — the
  guard changes nothing on the live path.

## The replay tool's own laws

- The never-retype extractions: each anchor asserted exactly-one,
  each extraction parse-gated (`bash -n`) before it runs, plus the
  trailing-newline fusion check; the two block-shaped extractions
  additionally census their own shape (the new_batc guard must carry
  both if/else arms — two `fi` lines — or it is refused).
- The anchors ride the environment, never `awk -v`; the end anchors
  are dynamic regexes where `\$` matches a literal dollar. The
  walk-gate blocks use the +1 idiom (`extract1`): the end anchor pins
  the FAIL echo line and carries the closing `fi` with it, so the
  extraction parses whole.
- The docker seat is stubbed onto the banked mirror (the reader bytes
  verbatim); the md5s of BOTH tools asserted at entry (the banked
  as-run `f01368cf...` AND the tracked emit `3e9db35a...`) — the
  replay refuses a corpus it did not bank and an emit it did not
  author.
- The tracked emitted runner md5 `3e9db35a66023a88e216f193f4e0b0b9`
  + ship `29fc43903c10966a3fcd9ff49bca9c9e` (idempotent x2, the
  parse gate green, ruff 0.17.5 All-checks-passed over the three
  authoring files) — the D19+D21 round re-emitted through the
  authoring chain (`r430_shell_blocks.py` constants + the
  `r430_gen_splice.py` step (2c) + the `r430_make_runner.py` census).
- This replay tool: md5 `4b3feb1edaca4a41ccc23cba2eb7f6cb`, the
  as-run copy byte-identical in `as_run_tools/`.

## What this round does NOT close

The ENGINE red stands, by law 6 (no unevidenced engine change): the
run-2 device-level death (the hung ccs compute job on TP1's card at
00:30:19, guc reset, DEVICE_LOST surfacing at 00:30:51 at
`wait_for_save`'s `slot_mapping.to(device)`, EngineCore's
`sample_tokens` RPC timeout at 00:35:24 — run-1 the SAME fault at
21:21:15, its "python-level" attribution a dmesg reader-window
defect) is NOT a reader defect and is NOT closed by this replay. The
stale `supports_kv_cache_dtype` predicate (rejecting the mxk8v4 lane
its own ClassVar declares supported) is widened in the same landing;
the hang seat itself remains open pending the named kernel.

## NEXT

The mxk8v4 run-2 bank close-out (VERDICT + REDACTION note + the
bankchain re-freeze), then the engine-side disposition on the
captured evidence, then lane 3/3 mxfp4 (272/17408), then r431 the
gemma LMC leg; fp8_e4m3 = r429's banked GREEN never re-run.
