# VERDICT — the r431 gemma LMC leg PARKED at launch 6 (the six-launch development chain banked; the all-models LMC directive's gemma seat parked per the 2026-12-18 FP8-BOTH LMC RE-PLAN)

**Lane `gemma4-31b_mxfp8_528_1056_270336` — PARKED at launch 6's honest RED,
`GATE_FAIL=12`, 2026-12-17T16:59:43Z → 19:32:15Z verdict, the W14 CLEAN
restore green at 19:40:46Z (the rig left on the W14 incumbent). The park is
the owner's 2026-12-18 FP8-BOTH LMC RE-PLAN DIRECTIVE: every online-quant
MX lane x LMCache and KV-cache MX lane x LMCache issue fix + validation
moves into P8.0–P8.6; launch 7 — the on-rig validation of the committed fix
round — is SKIPPED, never fired. The parked state is a PROVEN-LIVE seat,
not a dead one: launch 6 proved the wrap-seat fix and the caller-coherent
registry LIVE on the engine's own log lines, and the load path ALIVE at
the KVTAG ladder — the twelve red arms decompose into four named reader
classes, every one root-caused and fixed in the committed chain, their
on-rig validation deferred to the P8.5 resumption with GATE_FAIL=0
expected.**

## THE SIX-LAUNCH DEVELOPMENT CHAIN (the launch-to-dir map, byte-anchored)

Every launch's record is banked under its own member; the map is anchored
in each dir's own `leg.log` BEGIN line and the W14 restore evidence stamps.

| Launch | Window (2026-12-17, UTC) | Bank member | Leg verdict | The defect class named on its own evidence | Fixed by |
|---|---|---|---|---|---|
| 1 | 02:02:44 → 02:02:59 (15 s) | `launch1-abort/` | ABORT — `R431_MTPCFG_REFUSED`, exit 1 | THE RETYPED SHELL-QUOTING DEFECT — the MTPN derivation's extra apostrophe pair read `/models/gemma4-31b'/config.json` | `590c2ac2` |
| 2 | 02:18 → 02:30 (serve 02:19:40, refused 02:22:23, restore 02:22:34) | `launch2-bootfail/` | BOOT-FAIL — no leg verdict line (the leg.log truncation below) | THE MISSING MULTI-HEAD POOL CLASS — the r410 fail-loud refusal at the LBNHC geometry, `unrecognized attn pool class ... shape=(2239, 8, 64, 528)` | `a987ab93` + `0cf01350` |
| 3 | 03:15:25 → 05:14:33 | `launch3-instrument-red/` | RED `GATE_FAIL=17` | THE CENSUS INSTRUMENT REDS — the fmcap1 class-naming defect + the growth law authored wrong for the six-engine assembly | `e5acc847` |
| 4 | 07:07:29 → 09:15:11 | `launch4-loadpath-red/` | RED `GATE_FAIL=16` | THE PRIMARY-VIEW PUBLISH SEAT + THE SHARED-POOL REGISTRY COLLISION — the 124 refusals behind the whole zero-load family | `e9ba4e4a` + `19b83dc3` |
| 5 | 13:15:24 → 15:14:20 | `launch5-wrapseat-red/` | RED `GATE_FAIL=16` | THE WRAP-SEAT DEFECT — the module-global rebind never reached the connector's live call object; refusals climbed 4 → 10 with `[r431side]=0` the whole leg | `091ce934` |
| 6 | 16:59:43 → 19:32:15 (restore 19:40:46) | `launch6-parked/` | RED `GATE_FAIL=12` — THE PARKED STATE | THE READER-TIMING DEFECT — the C_SIDE gate reded `coerced=0` at health+34s, ~3 min before the coerce lines fired; the seat fix and the registry PROVEN LIVE (below) | `9e5e5fd9` + `f08a9e53` |

Launch 2's own `leg.log` survives only as the 133-byte stale-legdir guard
line — launch 3's first attempt at 03:14 refused into it (the guard's
truncating write); the boot-fail story lives in `bootC.txt` (the serve
launch 02:19:40), `serve_live_tail.log` (the refusal at 02:22:23), and
`w14_restore.log` (the 02:22:34 restore). Launch 1's 15-second abort log
was fetched from the rig before the relaunch clobbered it and held
untracked at the repo root since `590c2ac2` — this bank is its promised
seat, and its own bytes carry the defect's fingerprint verbatim:
`FileNotFoundError: [Errno 2] No such file or directory:
"/models/gemma4-31b'/config.json"`.

## THE PARKED STATE — what launch 6 PROVED LIVE

The leg of record. Its own evidence, read through the two-reader law
(`serveC_final.log` the census-seat copy vs `serveC_afterbat.log` /
`serve_live_tail.log` the full log through the battery — the two mirrors
byte-identical, md5 `e675a435`):

- **THE WRAP-SEAT FIX LIVE** — `[r431seat] reseat n=1` at pids 483, 727,
  728: three processes (EngineCore + both TP workers) re-bound the
  connector's live call seat by identity, the launch-5 defect repaired.
- **THE CALLER-COHERENT REGISTRY LIVE** — `[r431side] coerced bs=128
  hs=1056 n=10` and `[r431side] coerced bs=64 hs=2112 n=10`: the
  re-publish fired at BOTH geometries of the shared arena, four coerce
  events total.
- **THE REFUSAL CLASS GONE** — zero `r410: unrecognized attn pool class`
  lines in the full serve log (launch 4: 124; launch 5: climbing 4 → 10).
- **THE LOAD PATH ALIVE** — the KVTAG ladder's own fields in the verdict
  line: `retrieve=240 hits=142 hitsum=560 judged=1 rt=1` — 240 real
  retrieves, 142 pool hits, the byte round trip `rt=1` PROVEN; 3,360
  `[fm3]` load-transfer lines in the full log against 0 at the census
  seat.
- **The honest reds decompose into four named classes across the twelve
  arms** (the full decomposition authored at the close-out, every class
  read from the leg's own evidence):
  - **CLASS 1 — the reader-timing family (7 arms: C_SIDE, CHURNLOAD,
    CHUNKLOAD, FM3, RTMISS, RTLINE, EXTHR)**: the census-seat readers ran
    before their evidence existed — `serveC_final` read `fm2=5160 fm3=0
    kvhit=62` while the full log holds `fm2=12312 fm3=3360 kvhit=142`
    with the first `LMCache load event` firing 17:40:42Z, AFTER the
    ~17:39Z gate reads. The fix — the load-family captures and gates
    re-sited to the post-battery seat — is committed (`9e5e5fd9` for
    C_SIDE's post-first-store seat, `f08a9e53` for the post-battery
    LOADFAM block).
  - **CLASS 2 — the probe-verify collision (the FM2 arm)**: `eqbad=56`
    at the census seat decomposes as 51 FROZEN-class + 5 EQ/SLICE-class,
    all confined to the first-store window — the probe's own
    ptr-keyed readback walked the launch-4 collision geometry and its
    snapshot raced by churn; every real content reader green
    (`eqbad2_after_first_load == 0`, `loadbad=0` on every loaded pass,
    `chunk_class L1 EXACT`).
  - **CLASS 3 — the AS-HANDED dim2 class (KVFMT_PRESENT, FORM_PRESENT)**:
    the gemma boot's register recovery hands `form=dim2` — the legitimate
    tail class the FORM gate's own FAIL text names; the fix accepts the
    tail-class disjunction.
  - **CLASS 4 — the census-field defect (SIGNATURE, CONTRACT)**: all 42
    `battery_sig` lines read `fm3=NA fm2=NA` — the per-pass chunk census
    never emitted the fields the sig law requires, while the same lines'
    `chunk_census L1 stored=24 loads=2 loadk=14 loadbad=0` proves the
    loaded passes loaded. Fixed in the committed round (the per-pass
    census fields + the census-arg mismatch at the post-battery block —
    the 15-args-for-14-fields TypeError that would have crashed the
    census, caught by the local twin, never a rig red).

## THE RESUMPTION BASE (committed, unshipped)

The fix round for all four classes is committed at HEAD `f08a9e53` —
runner md5 `6e062bec33b0f33706d03c8ff1c597bf`, ship
`22cc257b02002af1f0a777433efb2a41` — and UNSHIPPED: launch 7 was never
fired (the park directive landed first). The P8.5 resumption re-ships
these bytes (separate ssh + md5 verify), moves the launch-6 leg dir aside
per the stale-legdir law, and fires the validation leg with NO lane argv —
expected `GATE_FAIL=0`: C_SIDE green at the post-first-store seat, the
load family green at the post-battery seat, FM2 green under the
confinement law, FM3 green under the arbitration law, KVFMT/FORM green
under the as-handed disjunction, SIGNATURE green with the census fields
emitted.

## THE AS-RUN TOOLS (provenance)

`as_run_tools/` carries the launch-6 as-run bytes, every md5 verified:

| Member | md5 | Provenance |
|---|---|---|
| `r431_gemma_lmc_p74t.sh` | `a92b89c40e0e3cb62bc6e2650e9392a4` | the `091ce934` emit, cross-checked against the rig's launched copy — exact match |
| `r431_ship_gemma_lmc.sh` | `3945aa27e57a34d8071e470a626d0144` | the `091ce934` tracked emit (the rig's ship copy deleted at its close-out, the house convention) |
| `r431_gemma_probe_det.py` | `9eeaa3d4f2cfdba4619c255fe0676625` | the gemma det overlay, byte-exact against the committed `GEMMA_DET_MD5` pin, pulled from the rig's live install |
| `r429_serve_delta.py` | `b9d909a31755329844576d1a01b6ce8a` | the rig's live serve delta |
| `r431_serve_delta.py` | `186bfcfeff5d616450c6c108b957899e` | the rig's live serve delta |

The per-launch emit chain (each round's runner/ship md5s) lives in the
commit record: `d3cad1c5` → `590c2ac2` (2cd51992) → `0cf01350` →
`e5acc847` (040fa768) → `e9ba4e4a` (1f099f57) → `19b83dc3` (8cea59ab) →
`091ce934` (a92b89c4 — banked here as-run) → `9e5e5fd9` (a1c273718) →
`f08a9e53` (6e062bec — the resumption base).

## THE BANK LAYOUT LAW

- `launch6-parked/` — the leg dir FULL RAW as it stood at the close (the
  51 top-level census files incl. the three serve mirrors; the
  legdir-shape fidelity the r430 banks carry), plus
  `bulk-subdirs.tar.gz` = the `bat/` + `cellC_churn/` + `chunkwin/`
  mechanical bulk.
- `launch3-instrument-red/`, `launch4-loadpath-red/`,
  `launch5-wrapseat-red/` — every top-level census file raw; the three
  serve mirrors ride inside each `bulk-subdirs.tar.gz` (with the
  subdirs) — the size law: six legs bank complete at 49.7 MB under the
  100 MB artifact law.
- `launch2-bootfail/` — the ten-file abort-era set, raw.
- `launch1-abort/leg.log` — the 15-second abort record.
- `closeout/` — the five W14 restore evidence trees (launch 2:
  `w14_restore_20261217_022234`; launch 3: `_051433`; launch 4:
  `_090640`; launch 5: `_151420`; launch 6: `_193215`). Launch 1's
  restore was the no-op — its own log line `W14_ALREADY_HEALTHY ...
  (nothing to do)`; no evidence dir exists and none is banked.
- `as_run_tools/` — the five members above.

## THE HYGIENE (born redaction, before the bank's first commit)

The two service classes, byte-exact perl in-place substitution (the MSYS
sed CRLF-injection law avoided): the main-LAN rig form masked to
`<rig-addr>`, 2,472 byte occurrences across 67 files; the
request-source docker-pool form masked to `10.100.8.<client>`, 2,429 byte
occurrences across 62 files. The CR census held exactly (61,751 CR bytes
before the pass = after; the posture files' as-captured forms untouched).
The post-pass sweep reads ZERO real addresses across the whole bank
tree — the raw members AND the extracted interiors of every
`bulk-subdirs.tar.gz` — and ZERO matches of any other RFC-1918 private
class. The transport archives were deleted after the extracted trees
were proven complete (never crossing the leak-sweep boundary as a
member). Full scope and method: `results/REDACTION-2026-12-18-p77-r431-gemma-lmc-parked.md`.

## THE PARK DIRECTIVE (2026-12-18) AND THE CURRENT QUEUE

The owner's FP8-BOTH LMC RE-PLAN, recorded in the plan, `CLAUDE.local.md`
law 12, and the memory layer: (1) every certified model must support and
be tested/validated on online-quantization fp8 AND KV-cache fp8 WITH
LMCache ON (LMCache stays default off — a support+validation seat, never
a default posture), joining the law-11 cert-cut enumeration; (2) every
MX lane x LMCache issue fix and validation is deferred into P8.0–P8.6.
This leg parks at launch 6; the P8.5 resumption validates the committed
round. The current queue is the fp8-both matrix completion: the qwen3.8
fp8-KV x LMC validation leg (online-quant fp8 x LMC already GREEN via the
certified lmc lane), the qwen4 fp8-KV x LMC validation leg (fp8-checkpoint
x LMC already GREEN via r429), and the gemma NEW LANES — gemma4-31b has
no fp8 quant lanes today (m8g/m4g/mkg + base gates only): the online-quant
fp8 lane and the KV-cache fp8 lane, each battery-proven, each x LMC.

-- p74t remains a WORKING CANDIDATE, UNGATED -- law 11, the WIDENED
all-models precondition stands; the fp8-both law (2026-12-18) joins it
(r431)
