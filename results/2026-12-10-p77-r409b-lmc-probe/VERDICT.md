# VERDICT — r409b: the qwen4 LMCache transfer-path probe (P7.7b, the eighth defect)

**Verdict: HONEST RED — GATE_FAIL=6** (`R409B_PROBE_VERDICT RED GATE_FAIL=6
CELL_A=lmc_tokens_316888_loads_2 MIX_m1_NA_m2_NA CELL_B=lmcoff_tokens_323205
PROBE=captures_view_22-r43_0-fall_22_xfer_d2h_0/h2d_0_seed_226/2`
2026-12-10T18:42:47Z) — the pre-declared expected shape for this leg: the
probe's own capture gates green where the seam was right, honest probe-side
FAILs where the probe's own placement/seam choices were wrong, and the
carried r394f score gates red on the LIVE eighth defect. The probe's
deliverable is the recorded facts — and the prime FM1 facts are all banked
and unanimous.

## THE PRIME FINDING — the eighth defect's transfer route CONFIRMED LIVE

The r409 banked-bytes analysis convicted the route from absence: the r43
byte-true attn-tier machinery's announces never appeared in any qwen4
bank. This leg proves it presence-wise, with the geometry:

- **`[r409view]` — 22 ENTRY marks, 0 R43, 22 FALLTHROUGH** (11 attn
  tensors × 2 TP workers, every hand-off): the raw pool at the register
  hand-off is `dim=4 shape=(301, 1, 1152, 512)
  strides=(6893568, 512, 512, 1) dtype=torch.uint8 contig=False` — a
  pool class the r43 branch guard (`dim()==4 and shape[1]==2`) does not
  match (shape[1] is 1 here, not 2), so `_arc_attn_pool_view` returned
  the raw pool unviewed at its fall-through `return t` on EVERY
  hand-off. 100% fall-through, both workers, zero exceptions.
- **`[r409hook] shadow=False`** on both workers: the op that sat under
  the wrap was the stock `multi_layer_kv_transfer` — the r43 shadow
  never installed over it, exactly the convicted route.
- **`[r409disc]`** (4 lines): the detector guard rejected the raw pool
  immediately (`GUARD-IN dim=4` — the guard requires a contiguous dim-5
  view), and the **stock discovery returned
  `EngineKVFormat.NL_X_NB_BS_NH_CS`** with per-layer views reshaped to
  `(301, 1152, 1, 512)` (strides unchanged, still non-contiguous). The
  stock format declaration is the exact wrong-format mapping the r409
  analysis predicted: a self-consistent store/load addressing over a
  non-contiguous pool the stock ops cannot byte-address in the engine's
  true layout.

**The geometry read (the fix's input, from the banked viewclass lines):**
the page stride 6,893,568 = 11 × 1152 × 544 — every per-layer pool
tensor is a strided view into ONE shared 11-layer backing allocation
(page P of layer L at `base_L + P × 6,893,568`; slot row 544 bytes with
512 visible — the 32-byte tail is the allocator's padding). The visible
512-byte row is the candidate K/V pair row (2 × 256): the byte-true 5-D
form the fix must teach `_arc_attn_pool_view` is the
`(NB, BS, 1, TWO=2, HS=256)` reshape of the row dim — the exact class
the detector guard already accepts (`shape[3]==2, shape[4]>=128`) once
the view is built, with the K/V byte order to be confirmed against the
kernel-side read at fix time.

## The eighth defect REPRODUCED and ISOLATED

- **Pass-2 (LMC-loaded) record: total multilingual salad from token 1**
  (512 tokens, the r394f class reproduced verbatim — load events fired
  ×2 at 18:17:12Z, attn=12672 idx=12672, every load instrument green:
  counts, sizes, equalities, the span, zero seed-guard raises).
- **Pass-1 (native) record: COHERENT but a different answer** — clean
  English reasoning ending `Answer: **1001**` (383 completion tokens),
  where the r394f pass-1 on the same 14,931-token probe carried the
  known answer 1400 (225 tokens). This is the greedy-divergence class
  on the native path — coherent, not salad — the class upstream's own
  XPU CI tolerates (completion comparison disabled for exactly this
  benign class). The identity contract's native reference diverged this
  leg; the r394g re-leg's score-level identity contract must account
  for it (compare the pass-2 record against the pass-1 record's own
  content class, with the known-answer check as the secondary
  evidence — never a gate fudge).
- **Cell B (the FM5 base-corruption control, LMC-off, no overlay):
  GREEN end-to-end** — pool 323,205 tokens = the r386 record EXACTLY
  (the invariant now NINE consecutive generations), acceptance in band
  (mean 2.61, pos1 0.7780), the full LMC-absence proof set, zero kernel
  faults. The base engine is corruption-free; the salad isolates to
  the LMC load path — the standing compare-test law's exact answer.
- **The battery: BYTE-IDENTICAL across cells** (LMC-on + overlay vs
  LMC-off — LMC changes nothing on the native path) and the warm-rehit
  BYTE-IDENTICAL; pool delta −6,317 tokens = the r388 record EXACTLY
  (five image generations stable).

## The honest FAIL decomposition (all six)

| Gate | Class | Reading |
|------|-------|---------|
| `R409B_A_DISCOVER` | **probe placement defect** | The gate read at identity time; the connector's discovery fires later (at the first store — the live discovery-to-store ordering is itself a banked fact). The capture SUCCEEDED: 4 `[r409disc]` lines banked. The gate's FAIL is the probe's own ordering bug, honestly recorded. |
| `R409B_A_ACCEPT` | carried score class | pos1 0.7330 vs the 0.75 band (r394f: 0.7470 — the same below-band class, worse this leg; the LMC-cell draft-path metric; cell B green in band — the divergence is LMC-cell-specific). |
| `R409B_A_CHURNSCORE` | carried eighth defect + the native greedy class | pass-2 salad reproduced; pass-1 coherent-but-1001 (above). |
| `R409B_A_MIX1LOAD` | carried CPU-LRU class | 0 loads for MIX1 — the mix-churn's pressure evicted the probe's CPU chunks (the r394f class repeat). |
| `R409B_A_XFERSTORE` | **probe seam defect** | 0 `[r409xfer]` lines: `multi_layer_kv_transfer` is NEVER called on this lane — the stock CS-format store/load path routes through a different op. The wrap targeted the op the r43 shadow overrides; the stock CS path bypasses it. The FM2 fidelity oracle needs the real seam (the v0.5.6 source read at fix time names it — the `mem_meta_to_uint64`/`extract_kv` class is the candidate). |
| `R409B_A_XFERLOAD` | probe seam defect | Same — no H2D line. |

## The FM4 seed-tier record (banked, for the offline pairing)

226 `[r409seed] STORE` marks (per-chunk, B=1152, n=17,399,808 — the r402
per-layer true page sum, fourth consecutive live leg) and 2 `LOAD` marks
(B=12672, n=17,399,808, rank-local md5s — TP0/TP1 differ, correct).
Zero `Mamba seed size` raises — the r407 expected-size derivation green a
FOURTH consecutive leg. The B-keyed store-vs-parked hash pairing (the
seed-content-order candidate, FM4) is banked in `r409_seed_lines.txt`;
the load-side seed hashes do not match any single stored chunk hash —
expected, as the load seed is the assembled full-span state — the
boundary-keyed derivation is the fix increment's offline work.

## Hygiene

- W14 stopped before cell A; the EXIT-trap restore GREEN
  (`W14_FINAL rc=0` 2026-12-10T18:47:20Z, health-200 + one real
  generation; the rig left on the incumbent radiance-test, no arc
  container running, no foreign container touched).
- Zero oom/kill lines; `R409B_KHEALTH_OK` (zero kernel faults);
  `R409B_RAM_OK`.
- The bank born-redacted in TWO classes (17 main-LAN → `<rig-addr>` +
  14 container-bridge → `<rig-addr2>`, full-bank residue 0 for both;
  `results/REDACTION-2026-12-10-p77-r409b.md` describes the forms).
- The as-run tool set banked byte-exact in `as_run_tools/` (the runner
  md5-identical to the working-tree + rig-side copies; the two overlay
  generators; both overlays; the three derivation diffs).
- The overlays mounted container-layer only (`docker inspect` verified
  the bind mounts live at the derivation md5s): the p74p image bytes
  were NEVER touched — the manifest/kit image gates all ran against
  the image and passed.

## NEXT

1. The fix per the pre-declared shape: teach `_arc_attn_pool_view` the
   FA2 pool class's byte-true 5-D view (the `(NB, BS, 1, TWO=2, HS=256)`
   row reshape over the shared-interleave strided pool; the K/V byte
   order confirmed against the kernel-side read) + extend the detector
   guard, with a fail-loud refusal for unknown classes — the pattern
   that made the dense lane byte-true at r43. The FM2/FM3 seam lands
   with it: identify the real CS-path transfer op from the v0.5.6
   source and verify the store/load byte fidelity at the re-leg.
2. The r394g re-leg on the fixed kit: the unmodified kit, the score
   gates restored, the identity contract re-derived to survive the
   native greedy-divergence class (pass-2 vs pass-1 record identity +
   the known-answer check as secondary evidence).
3. Then the per-lane LMC matrix per the all-MX-and-FP8 lane directive
   (fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so
   every lane inherits them), the dense qwen3.8 churn-cell load proof
   (the zero-ring expectation), the NEW gemma LMC leg (the
   excluded-layer register census + the gemma skin law), the multimodal
   + compile-lane rungs, P7.8 the faces battery, P7.8b the
   professionalization sweep (the 2026-12-10 directive), P7.9 cert
   (the WIDENED all-models precondition), P7.10 the docs-currency final
   phase (the LAST phase).
