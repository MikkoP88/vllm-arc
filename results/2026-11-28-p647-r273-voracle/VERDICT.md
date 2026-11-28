# VERDICT — P6.47 r273 MXKV static voracle (run 4): PASS 16/16, wheel walk PAGE_GRANULAR

- **Phase**: P6.47 (gemma-4-31b corruption root-cause, cert30 gate follow-through)
- **Leg**: r273 static voracle — offline engine-truth oracle over the engine's own
  `mx_decode` (Triton + native wheel arms) and `mx_store` entry points, on the cert30
  image, at the r268c geometries (slide64 D=256, glob128 D=512), all three MX formats
  (mxfp8 / mxfp4 / mxk8v4), both fill seeds (s11 / s29).
- **Rig image**: the cert30 candidate image (the battery's own image, r271 pin).
- **Date**: 2026-11-28
- **Outcome**: `P273_VORACLE PASS cells=16 fails=0` — the static surfaces are clean;
  the walk-boundary finding is the leg's real product (below).

## 1. The four-run chain that got here

| run | verdict | defect found | fixed in |
|---|---|---|---|
| 1 | vacuous rc=0, zero cells | image ENTRYPOINT appends argv to `vllm serve`; kit setvars shadows the venv's pinned ur_loader; no pipefail; set -e killed the verdict | r273b (PR #203) — `--entrypoint /bin/bash` + venv-first `LD_LIBRARY_PATH`, `R273_ORACLE_ENV` capture line, hardened verdict |
| 2 | 16/16 FAIL | the oracle re-derived the slot pitch from memory (784/528/784) instead of importing the engine's `slot_bytes` — unknown pitch raises `StopIteration`, and the wrong mxfp4 pitch (528) masqueraded as mxfp8 | r273c (PR #204) — the oracle imports `vllm_gaudi.xpu.patches.mx_kv.mx_layout.slot_bytes` (single source of truth), banks `slot=` per cell |
| 3 | 12 decode FAILs | e4m3 fills planted NaN codes (`arange%251` wraps into `0x7F`); PC gate misclassified the poison read as FAIL (it is the control firing) | r273d (PR #205) — FINITE4 fills (all 254 non-NaN codes), `pc=NONFINITE=POISON-READ (control fired)` counts PASS, finite-tail twin + wheel/wheelT discriminator pairs |
| 4 | **PASS 16/16** | — | — |

Every failure so far named the harness, never the engine — the run-4 PASS is the
first run where the engine's own code was actually under test on all 16 cells.

## 2. The decisive results (run 4)

| cell class | result | meaning |
|---|---|---|
| 12 decode cells (2 geometries × 3 fmts × 2 seeds) | `triton=0.0000` | the Triton decode is **byte-exact** vs the pure-torch reference on every (format, D) pair — fill law, slot law, e2m1 grid, `exp2(code-127)` scale law all engine-true, never reading past `sl` |
| same 12 cells | `wheelT=0.0000` / `wheelTW=0.0000` | the native wheel's **math is byte-perfect** on the finite-tail twin — the wheel arm is not numerically broken anywhere it reads live bytes |
| same 12 cells | `wheel=NONFINITE` / `wheelW=NONFINITE` on every poison cell | **`P273_WHEEL_CLASS PAGE_GRANULAR cells=12`** — see §3 |
| 4 store cells | `store_vs_raw` 0.112 / 0.035 (slide64), 0.112 / 0.029 (glob128) | the engine's own store path round-trips quantized bytes within the pre-registered band on both geometries — **the static store/decode pair is byte-proven clean at the r268c geometries, k8v4 included** |
| PC control | `NONFINITE=POISON-READ (control fired)` on all 12 | the r268c 400-nan corruption class reproduces on demand from unwritten `0xFF` rows — an e8m0 `0xFF` scale byte alone is `exp2(128)` = inf |

Full per-cell telemetry: `voracle_results.json` (banked alongside); the run log opens
with `R273_ORACLE_ENV ld=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib
ze=0,1 p=0` — the loader identity is itself a capture point.

## 3. The real product: the wheel's walk is PAGE_GRANULAR

The discriminator pairs (poison cache vs finite-tail twin — identical used-prefix bytes,
so the reference is unchanged) classify **all 12 decode cells PAGE_GRANULAR**: the
native wheel (both arms — windowless and windowed, the windowed twin being the mkg
production surface) **reads rows past the live prefix** — tail rows of the last used
block and/or blocks past the prefix — while the Triton decode masks at `seq_lens`
exactly (`triton=0.0000` on every poison cell proves the masked arm never touches them).

Combined with the production allocation chain, this yields a complete, e2e-consistent
root-cause model for the mkg RED:

1. **The production pool is ZERO-initialized.** The engine sets
   `state_content_bytes = mx.slot_size_aligned` (`vllm_gaudi/xpu/patches/mx_kv/engine.py:504-513`),
   which flows to `initialize_kv_cache_tensors` (image `vllm/v1/worker/gpu_model_runner.py:7344`)
   into `allocate_kv_cache` — image `vllm/v1/worker/utils.py:421`:
   `buf = torch.zeros(buf_size, dtype=torch.int8, device=device)`. Unwritten rows
   dequant to ~0 (e8m0 scale byte `0x00` → `exp2(-127)` ≈ 0; payload bytes 0).
2. **The engine's block-table buffer is persistent across requests** — rows past a
   sequence's live prefix hold whatever a previous sequence wrote there (stale block
   ids), and freed pool blocks retain stale quantized bytes.
3. Therefore a page-granular walk reads **state-dependent** bytes past the live prefix:
   - fresh boot / never-written region → zeros → tiny benign dilution (zero-K rows add
     `exp(-m)` softmax mass on zero-V rows) — clean output, and short first prompts on a
     fresh pool can even come out byte-identical to the sl-masked fp8 path (the r271
     m8g/simple `0c1750eb4ee9` ×3 identity);
   - dirty pool → stale finite bytes → coherent wrong-address contributions → the mild
     face (continuation drift / REP-LOOP flags — the r271 compare RED, m4g/simple
     quality class, "even m8g drifts code rehits") and the severe face (stale bytes
     driving accumulation overflow → the 400-nan API-rejected class and the
     `'HEALTH our our our'` state-stability garble — r271 mkg RED, failed_checks=4).
4. This explains every r271 face at once: mkg's first-hit-dirty / clean-re-hit
   state-conditional, prompt-1 ('Paris') clean vs prompts 2/3 dead (short sl stays
   inside written rows), m8g simple byte-identity on the fresh pool, m8g code-rehit
   drift on the dirty pool, and mkq GREEN (qwen geometry runs the r268c-fixed
   block-size path with `cache.shape[1]` — the walk boundary differs there).

The 0xFF poison of the r268c era is the **trap**, not production state: production
never-written rows are zeros. The corruption requires the walk to cross into rows a
**previous request** wrote — which is exactly why it is state-conditional and why the
battery's cold-vs-rehit hashes could not reproduce it deterministically.

## 4. What this leg does NOT yet decide (r274's job, now running)

The static pairs classify the walk boundary but cannot separate the minimal reading
(tail rows of the last live block only) from the wider one (whole blocks past the
prefix, via stale bt rows). The r274 decx e2e trace — launched on the rig at
19:40:26Z immediately before this bank — runs the real production call on the real
mkg posture with per-call walk metadata (block-table rows actually touched, mask
extents, seq_lens) and the T3 france-replay cell on a deliberately dirtied pool. Its
`OUT_OF_RANGE_BT` / walk-extent telemetry names the exact boundary, and T3 tests the
stale-content state-conditional face directly. The fix follows from the named value:
the wheel's walk must mask at `sl` within the last live block (mirror of the Triton
arm's mask), which run 4 proves is the only behavioral difference between the two
decoders.

## 5. Artifacts

| file | sha256 |
|---|---|
| `logs/voracle_run.log` | `923c381c51dc5b33163469ac2f29de24cee13f7a611c34d3f076e2bbece6d707` |
| `voracle_results.json` | `59e876066bad2adcb5e103ed5e98c5edea59f4edd54a417e5352f10b8e02fab1` |
| `logs/w14_restore_r273.log` | `f844bbe5def2333bde70910afadd194f054fb3a6176fdd6dd7a89379208ef035` |

- Rig-side bank: `/root/build/p647/r273_voracle/` (SHA256SUMS.rig matches the table).
- W14 (radiance-test) was restored by the runner's EXIT trap and verified
  (`w14_restore_r273.log`, rc=0 at 19:35:13Z).
- Ship/run scripts: `tools/ar/r273_voracle_run.sh`; oracle:
  `tools/ar/p273/p273_voracle.py` (r273b/c/d revisions, PRs #203/#204/#205).
