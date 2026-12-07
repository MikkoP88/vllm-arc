# R379 — D1 the BF16-base staging leg (P7.6b online-quant parity) — GREEN

**Date:** 2026-12-07 · **Leg class:** read-only rig staging (no GPU, no engine
boot, no image build) · **Gate line:** `R379_STAGE_COMPLETE 2026-12-07T19:33:35Z`

## What this rung is

The r378 research verdict named lane (b) — a BF16 base with the online
menu applied over the whole model — the ONLY parity vehicle for the
quant-parity directive, and D1 its staging leg. The source determination
and the staging are this rung's whole work: no engine bytes, no tool
bytes, a download-and-prove leg.

## The source determination (from the HF artifact bytes)

- **The BF16 artifact EXISTS**: `Qwen/Qwen4-35B-A3B` main branch
  (commit `e45bb952`), 33 shards, `metadata.total_size`
  113,646,523,896 — the ~72.7 GB weights + the 41 GB host-table
  arithmetic the r378 research recorded. NO dequant conversion is
  needed (the [128,128] block scales of the FP8 checkpoint were never
  the only path — the base ships natively).
- **`quantization_config` is ABSENT** from the artifact's config.json
  (json-level + grep-level, zero quant-named keys anywhere in the
  config) — the deferred-shorthand trigger CONFIRMED at the artifact
  level: with checkpoint quant metadata absent, the wheel's
  `_DEFERRED_ONLINE_SHORTHANDS` (mxfp4, mxfp8) resolve ONLINE over the
  whole model. Lane (b) is viable exactly as the research predicted.
- **The routed experts are BF16** packed `[256, 1024, 2048]` with ZERO
  scale tensors (shard 11 header census) — the layer class lane (a)
  could never re-reach is natively unquantized here.
- **The FP8 twin** `Qwen/Qwen4-35B-A3B-FP8` (the staged 57 GB
  checkpoint's source repo) is the structural twin: same 56-entry
  layout, same 33-shard naming, shard sizes the exact ~2.000x half —
  the two checkpoints differ by the weight precision and nothing else.

## The staging (recorded values only)

- Destination `/models/qwen4-35b-a3b-bf16`; 54 files (33 shards + the
  tokenizer/processor/config set + `tokenizer-compat/`), manifest
  `r379_bf16_manifest.txt` cut from the HF API tree (35 files carry
  LFS sha256).
- `R379_DOWNLOAD_DONE nfail=0` — 54/54 `R379_DL_OK`, resumable
  wget with explicit `-O` (the `-P` basename-placement trap), ~50 MB/s
  observed, ~32 min wall.
- `R379_SIZE_OK_COUNT 54 / 54` and `R379_SHA_OK_COUNT 35 / 35` —
  every staged byte verified against the API manifest.
- `R379_DU_BYTES 113675731801` — the manifest total EXACTLY.
- Disk after staging: 276 GB free → 162 GB residual (the 2.9 T volume
  at 91%).

## The census (from the STAGED bytes, the decisive gates)

- `R379_CFG_QUANT_ABSENT_OK` + `R379_CFG_QUANT_KEYS []` +
  `R379_QUANT_ABSENT_GREP_OK` — the lane-(b) trigger proven on the
  bytes that D2 will boot.
- `R379_SHARD11_DTYPES {'BF16': 18}` / `R379_SHARD11_SCALES 0` /
  `R379_EXPERTS_BF16_OK` — experts BF16 `[256,1024,2048]`, zero
  scales.
- `R379_SHARD1_DTYPES {'BF16': 12}` / `R379_SHARD1_NGRAM_TENSORS 12`
  — the n-gram-table shard's plain census.
- `R379_INDEX_SHARDS 33` / `R379_INDEX_NGRAM_TENSORS 128` — the
  index census (the n-gram table spans shards 1-6, 130 'ngram'-named
  tensors of which 128 are `ngram_embedding` shard tensors).

## The honest miss

- The in-image census probe (docker `vllm-arc:v0.30.0-b70-p74i`
  python3) died on the image's site-packages `.pth` auto-import of
  torch — the sycl-loader `urDeviceWaitExp` ImportError, the known
  entrypoint-env class (a stdlib-only probe never needs the image's
  torch). The census re-ran under the HOST python3 (3.12.3) via
  `r379_census_run.sh`; both the failed probe's log line and the
  clean re-run are banked (`stage.log` vs `census.log`). The
  download+verify half was already complete and untouched by the
  re-run.

## Rig posture

W14 `radiance-test` untouched throughout (a pure /models + /root/build
leg); no containers stopped or started; no GPU use. Survey homes:
`/root/build/p76b_r379/` (script, manifest, census, logs, listing).

## NEXT

D2 (r380) — the online mxfp4 leg: boot the BF16 base under
`ARC_QUANT=mxfp4` + the ignore list (`*linear_attn*`, `*ple*`, the
P7.7 draft names; lm_head/embed law-unreachable), gate on the
`Quantized %d layers of types: %s` boot line (base_loader.py:122) +
the battery, A/B vs the FP8-checkpoint champion per the r369
cross-image law. Then D3 (r381) online mxfp8. mxk8v4 online is
closed-by-finding (r378); nvfp4 CLOSED unconditionally.
