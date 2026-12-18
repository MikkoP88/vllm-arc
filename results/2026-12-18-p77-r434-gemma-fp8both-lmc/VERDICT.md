# VERDICT — r434: the gemma fp8-both × LMC validation leg (GREEN)

**`R434_GEMMA_FP8BOTH_LMC_VERDICT GREEN GATE_FAIL=0` — 2026-12-18T18:04:35Z**
(the launch-3 run; the leg closes the fp8-both LMC matrix's gemma row
and completes the law-12 current queue's last open model row)

## What this leg proves

ONE boot of the cert32 image (`vllm-arc:v0.30.0-b70-cert32` @ fork_sha
`39302ee1…`) at the **gemma g0 fp8 posture VERBATIM**
(`ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_QUANT=fp8
ARC_FP8=0 ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_MAXLEN=40960` + the
gemma chat template, parsers REMOVED; kv `fp8_e4m3` rides the serve
default, NO `ARC_KVDTYPE`) + `ARC_LMC=1` + the three r431-committed
kit vehicles bound (the gemma overlay `9eeaa3d4` over the detector,
the patched adapter `3f166045`, the r418 shadow `6c4dd9f4`, armed
through the committed serve build `e824a9ee`) validates **BOTH gemma
fp8-both matrix cells** — weights-fp8 × LMC and kv-fp8 × LMC — by the
r429 one-posture precedent. It is also the r431 fix bytes' first
on-rig live validation at the fp8 posture. LMCache remains DEFAULT
OFF (law 12): this is a support+validation seat, never a default
posture.

## The GREEN census (launch 3, every value from the banked artifacts)

- **The verdict line** (leg.log, byte-carried):
  `GREEN GATE_FAIL=0 lmcache=7 reseat=3 coerced=4 stores=384
  retrieves=12 lookup=1218 kvhit=1218 fmwrap=3 fm2=2928 fm3=0
  refusals=0 gate_on_post=3` — sixeng `class=EXACT ranks=2 ok=2
  prim_bs=64 prim_kvh=8`, G3 `t1=51.024800 t2=2.575581
  retrieve_before=12 retrieve_after=12`.
- **The lane-true load family live**: `[kvop] op=lookup` ×1218 +
  `[kvhit]` ×1218 + 12 Retrieved-INFO lines + the G3 byte-equal
  re-hit (the QUIETLOG hit form: 2.576s < 50% of 51.02s cold wall) —
  the loads proven at every level the fp8 lane rides.
- **The shadow bound in every process**: `[fmwrap] installed
  seat=instance shadow=True` ×3 + `[fm2]` D2H ×2928 — the
  two-geometry store transfers verified through the shadow.
- **The lane-class zeros banked** (never gated — launch 2's authoring
  lesson): `kvop_retrieve_lines=0` (the explicit-API probe family)
  and `fm3_lines=0` (the MX-lane H2D family) — observed lane facts.
- **The r431 seat fix live at fp8**: reseat ×3 processes, coerced ×4
  (both geometries), `r431side_total=4 == coerced` (no unclassed
  forms), refusals=0 through the whole suite — the C_SIDE gate green
  at its post-first-store seat.
- **The six-engine census EXACT under a two-prefix-loss boot**:
  `orphan_prefix=2` — the launch-2 prefix race (the vLLM logger
  dropping `(Worker_TP pid=)` tags) credited by the orphan-pool
  census while every structural law held (six engines per rank,
  equal layers, two geometries, page equality 262144 at the F2G
  slots).
- **KVSHAPE**: n=12 lines, every one `num_mtp_layers: 0` (MTP
  structurally absent on gemma) — the two-geometry fp8 form banked
  for the next legs' pins.
- **The faces**: text battery 3/3 on the gemma chat skin (the r301
  law: chat endpoint + shape-mode gates + LP_NAN/LP_N vacuity), the
  r113 decode battery `DECODE_BATTERY_DONE`, G2 `n_ok=1`, G4 the
  death sequence 4/4 clean at c32768, G5 zero tracebacks + zero
  LMCache ERROR, `KERNEL_HEALTH fault_lines=0`.
- **The EXIT-trap W14 CLEAN restore verified**:
  `W14_FINAL rc=0 GEN_OK 2026-12-18T18:13:06Z` — the rig left on
  radiance-test / the qwen3.8-flashnext identity.

## The three launches (all banked; the honest record)

1. **launch1-refused/ — the correct hard-stop** (16:12:38Z): the
   KITPROOF refused its own bind set on the bare-venv import surface
   (the vendored lmcache `__init__` hard-imports lmcache-main's
   `CudaIPCWrapper`, renamed `DeviceIPCWrapper` on cert32's 0.5.6).
   rc=1, never booted, W14 untouched (`W14_FINAL rc=0 GEN_OK
   16:12:55Z`). Root cause fixed at the source (70dfc07b): the proof
   now installs `_install_src_overrides()` FIRST — the serve-context
   surface every green boot rides — and gates the finder marker.
2. **launch2-red/ — the full battery, every face green, RED
   GATE_FAIL=4** (17:00:17Z): all four reds were runner-authoring
   defects, not engine defects — the sixeng prefix race (one
   unprefixed line), the P1_PARIS chat-skin (gemma is chat-only at
   the probe layer), and the two lane-class gate confusions
   (`op=retrieve`/`[fm3]` are the probe/MX families; the fp8 lane
   fires `op=lookup`/`[kvhit]`/`[fm2]`). Fixed in 9d7b44d6.
3. **launch3-green/ — GREEN GATE_FAIL=0** (18:04:35Z): all four fixes
   proven live on rig; the matrix cell closed.

## As-run bytes (the committed harness, resolved by md5)

runner `tools/ar/r434_gemma_fp8both_lmc_validation.sh` =
`22bd51a8405247e66b323200d14ab874` (commit 9d7b44d6); shipper
`tools/ar/r434_ship_validation.sh` = `5f8b5ae7…`; twin
`tools/ar/r434_twin_selftest.sh` = `e82670f7…` (106/106 twice);
serve build `e824a9ee…`; p139 `da39fb15…`; overlay `9eeaa3d4…`;
adapter `3f166045…`; shadow `6c4dd9f4…`; template `5cbeda9b…`.

## The bank

- `launch1-refused/`, `launch2-red/`, `launch3-green/` — the three
  complete leg record sets as run on the rig (tarball md5
  `3e9cf9260e5847b29cea71a4302f7fe1` both sides).
- Born redacted BEFORE the first commit (law 8): see
  `results/REDACTION-2026-12-18-p77-r434-gemma-fp8both-lmc.md`
  (22 rig-form + 21 pool-form bytes per serve.log masked; the
  address classes counted separately per file — the r433 lesson;
  CR census preserved at 67).
- SHA256SUMS regenerated LAST, covering every bank file including
  this VERDICT.

## NEXT

The fp8-both matrix is COMPLETE (qwen3.8: weights-fp8 × LMC by the
banked r301 lmc lane + kv-fp8 × LMC by r433; gemma: fp8-both by this
leg). Then the P7.9 law-11 enumeration amendment naming the fp8-both
seats per model. MX×LMC work stays deferred to P8.0–P8.6 (law 12).
p74t remains a WORKING CANDIDATE, UNGATED.
