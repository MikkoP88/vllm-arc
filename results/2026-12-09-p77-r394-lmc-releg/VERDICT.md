# VERDICT — r394: the qwen4 churn-cell re-leg on p74k (P7.7b) — HONEST RED at a THIRD first-execution register defect, the fix located + written (r398)

**Date**: 2026-12-08/09 (leg 23:19:49Z → close ~00:15Z) · **Image**:
`vllm-arc:v0.30.0-b70-p74k` (the r397 CONVERGED build: r393 itemsize +
r396 per-attention-group, installed kit md5 df6127f9fc6c9fea6673ed98b0cdbf9c)
· **Model**: qwen4-35b-a3b-fp8, TP2, ARC_SPEC=3 + ARC_SPEC_INDEX_SHARE=1 +
IEXP_W13B=1 + ARC_GRAPH=1 + ARC_LMC=1 (cell A) vs the r386 cell-A posture
VERBATIM with ARC_LMC=0 (cell B) — the A/B axis is LMC ONLY · **Kit**:
the fork lmcint kit as installed in the image · **Runner**:
`r394_lmc_releg_p74k.sh` (banked as-run, byte-exact, first-ever tracked)

## The leg's goal

The r392 A/B re-leg's successor: the CHURN-CELL GATE (pass 1 store →
CHURN until native-GPU-prefix eviction → pass 2 local hit 0 + external
full → **THE LOAD FIRES**, the first actual LMC retrieval on any lane) +
the NEW mixed-source arm (local hit at depth X + a deeper external tail
in one request — the upstream #4247 corruption class probed on the
fork's structural defense) + the re-derived 11/31/11 census set + the
acceptance windows in the r383 band (the r384 determinism law) — on the
CONVERGED kit carrying every landed fix.

## THE HONEST RED — cell A died at the mamba whole-pool view (the third first-execution defect in the register chain)

Both TP workers died at 23:23:09Z, ~3 min into the boot, at the kit's
mamba pool view (register_kv_caches, the whole-storage
`[num_blocks, page_bytes]` construction):

```
RuntimeError: shape '[3517, 589981]' is invalid for input of size 2074963968
```

The live numbers name the defect completely:

- shared hybrid buffer `2,074,963,968` B ≈ the whole "Available KV cache
  memory: 1.94 GiB" — on qwen4's HMA wheel ALL pool classes (attn +
  mamba + idx + draft) share ONE raw buffer; a mamba layer's
  `untyped_storage()` spans the ENTIRE buffer;
- `num_blocks = 3517` — PRIME (floor(storage / 589824)): can never divide
  the shared buffer;
- `page_bytes = 589,981` — the floor artifact `storage // 3517`, NOT the
  padded page `589,824`;
- `3517 × 589,981 = 2,074,963,177` — off by 791: **the view cannot
  exist by construction.**

The register chain now reads: r388 (the wrapper-blind walk, fixed r389)
→ r392 (the dtype `element_size` death, fixed r393) → **r394 (the
whole-storage pool view on the padded shared buffer — fixed r398, banked
at `../2026-12-09-p77-r398-mamba-pool-view/`)**. Each defect died exactly
one register site further — the honest-RED-locate-fix-iterate chain
doing its work; the boot reached DEEPER than any prior qwen4 LMC boot.

## Cell A's GREEN deliverables (LIVE-PROVEN on the converged kit — the real cargo)

Every census + fail-loud gate recorded against the in-container serve
log before the death (the gate cascade ran to completion after
boot_wait's honest timeout — the counts are the log's own bytes):

- **The census set ×2 TP ranks** (the r392 census corrections
  REPRODUCED LIVE):
  - `LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5
    fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)` ×2
    — the FOUR mamba interleave groups + the single attn group, at the
    PADDED page;
  - `Hybrid register_kv_caches: 11 attn tensors (engine expects 11
    layers)` ×2;
  - `LMCache compressed idx layers: 11 (third cache class; ...)` ×2;
  - `Hybrid model: forcing lmcache chunk_size 1024 -> 1152` ×2;
  - the mamba CPU pool scale 16 GB → 8 GB ×2 and the QSA idx pool scale
    16 GB → 1 GB ×2 (both dedicated engines built);
- **The v136b override fired live**: `Mamba dtype page override: spec
  page_size_bytes 589824 -> true 573440 (pool padded 917504-class
  invariant: storage / blocks)` — the spec's padded page vs the true
  content page, the exact duality the r398 fix captures (the walk now
  records BOTH);
- **The whole r396 fail-loud set QUIET** (zero raises):
  GEOMETRY / IDXGEOM / P628 (BOTH forms — the r396 per-group gate AND
  the historical whole-pool text) / LCM (the chunk clamp satisfies
  1152 % 1152 == 0 on every group) / R43VIEW / XMISS / XVAC / VACGUARD /
  RETMIS — and the r388 dense-fallback banner count 0 (GONE);
- `eagle_detect` ×2 — the 1-layer draft detected under LMC;
- the engine banner: `kv_dtype=torch.uint8, kv_shape=(11, 2, 1152, 1,
  256), chunk_size=1152, engine_id='arc-p40'` — the index-share law
  visible in the shape;
- **The IDXREG absence is death-order, not a defect**: the idx register
  census (`QSA idx register: 11 tensors`) sits AFTER the mamba pool view
  in the register chain — the boot died one site before it; the r394b
  re-leg on p74l reaches it (the next first-execution site, together
  with the r393 store-path itemsize fix);
- **The LMCINSTALL gate FAIL re-located as a stale form, not a
  regression**: the `[lmcache_connector] _install OK` banner is the
  llm-scaler-era (r30/r31) install print; the current serve path binds
  the kit via the src-override finder before that legacy print ever
  fires — the r392 leg recorded the IDENTICAL FAIL with its boots
  reaching the census set, and the kit-binding proof lives in the
  LMCINIT (`LMCache initialized for role` ×2) / REGISTER (×2) / census
  banners. The r394b runner re-points this gate (the LMCINIT form is
  the binding evidence on this architecture).

## Cell B — the LMC-off control GREEN end-to-end (the r386 posture, ARC_LMC=0)

- `R394_B_BOOT_OK` — health-200 at 00:09:43Z; `R394_B_IDENTITY_OK`.
- **`XPU KV cache size: 323,205 tokens`** — EXACTLY the r386/r388/r392
  record (the LMC-off pool invariant across three image generations).
- **The knob-off identity**: `R394_B_LMC_ABSENT_OK` — ZERO `Registering
  KV caches` lines, no hybrid-mode, no idx census, no load events, no
  `LMCacheConnectorV1` banner, no store worker (the repaired KVTIB
  form — the A/B axis is LMC ONLY, the connector never binds under
  ARC_LMC=0).
- **The 3-prompt battery BYTE-COUNT-IDENTICAL to the r392 cell-B
  record**: Paris 262 / Fibonacci 225 / noble-gases 287, LP_NAN 0 —
  the r384 determinism law across BOTH the p74j→p74k image delta AND
  the r392→r394 run delta (same wheel, same posture, same graph lane →
  same outputs).
- **Acceptance IN the r383 band**: lines=3 accepted=15 mean 2.50
  pos1 0.8000 avg 50.0% (the r392 record 2.59/0.864/53.1% — both in
  band, `R394_B_ACCEPT_OK`).
- `R394_KHEALTH_OK` — zero kernel faults across the leg.

**The A/B reading**: the image + the champion posture + the spec+graph
lane are PROVEN GREEN by cell B end-to-end; cell A's death is
LMC-specific (the pool-view defect) — the A/B axis isolates the defect
to the LMC register chain exactly as designed.

## The verdict line

```
R394_LMC_VERDICT RED GATE_FAIL=12 CELL_A=lmc_tokens_316888_loads_NA_MIX_m1_NA_m2_NA CELL_B=lmcoff_tokens_323205 2026-12-09T00:10:51Z
```

12 gate FAILs, every one the cell-A death cascade (boot, identity, the
stale LMCINSTALL form, the idx-register census — death-order, the store
worker, the warm probe, the acceptance, the churn pass 1/store/load, the
mixed arm skipped-without-baseline). Cell A's LMC-on pool 316,888
tokens EXACTLY the r388/r392 record. The honest RED: the third
first-execution register defect LOCATED with live numbers, the fix
WRITTEN (r398, banked at
`../2026-12-09-p77-r398-mamba-pool-view/`), the re-leg target the p74l
CONVERGED image (the improvement-convergence law — a re-leg on p74k
dies at this same view).

## Hygiene

- **The EXIT-trap W14 restore GREEN**: `W14_RESTORE rc=0
  2026-12-09T00:15:24Z` with `W14_HEALTH_OK 00:15:17Z` +
  `W14_GEN_OK` (a real generation) — the restore evidence banked at
  `w14_restore.log` + `/root/build/logs/w14_restore_20261209_001051`
  on the rig; the rig left on the W14 incumbent (radiance-test), NO
  arc container left running.
- **The tarball + as-run tool md5-verified in SEPARATE ssh calls** (the
  ssh-ship-race law): rig-side `a732f654f8b93b9ec487643eb9d7d012`
  (150 members, 2.8 MB) == local; the as-run runner
  `f3a43910eab83768cde0c6fa74efcc72` == the local
  `tools/ar/r394_lmc_releg_p74k.sh` byte-exact (first-ever tracked this
  landing).
- **Born-redacted**: the oneCCL DP-group banner lines carry the rig's
  network address — 3 occurrences (one per serve log) replaced
  byte-exactly (binary-mode, no newline translation) with `<rig-addr>`;
  residue scan zero; the note at
  `../REDACTION-2026-12-09-p77-r394.md`. No credentials in the bank
  (verified by scan).
- `git add -f` required for the banked `*.log` members (the results-log
  force-add convention).
