# MIGRATION — W14 incumbent → vllm-arc certified stack (dual Arc Pro B70, TP2)

Migration addendum banked at P5 close-out (2026-10-30) per the banking
law; identities re-pointed at each certification close-out — currently
**cert32 (2026-12-01, the r299 fp8-KV continuation override: the
opt-in long-context prefill headroom close; default posture
unchanged — zero wheel/engine-kernel bytes changed)**.
Every prior cert's content, wheels, fork SHAs,
gate evidence, and migration notes live in
[`../CHANGELOG.md`](../CHANGELOG.md). Target: serve
**qwen3.8-27b-fp8** (dense hybrid-GDN, **MTP k3 recommended** — the
real-world campaign of record) on `vllm-arc:v0.30.0-b70-cert32`,
replacing the W14 incumbent (`radiance-test`, flash-next k3) as the
rig's serving stack. Everything below is rig-proven.

## 1. Identities of record

| item | value |
|---|---|
| image | `vllm-arc:v0.30.0-b70-cert32` (arc7mx build34 — the r245a page-128 wheel: `vllm_xpu_kernels-0.1.14.1+arc7mx` md5 `95451e404b463d9d6efa4bd4a4939b26` BAKED, installed `.so` md5s `c20ca75550f29513a0f73b70ebb1243a`/`046e915ebce0eb33a37832377f8c2aed`/`190e261edc79b3b497d8d8e801e65757` asserted in-image — cert32 changes ZERO wheel/engine-kernel bytes; the release's only content delta is the two-file `vllm_gaudi` delta of the r299 fp8-KV continuation override — `vllm_gaudi/xpu/patches/fp8_cont.py` 44f81664 (NEW: `Fp8ContAttentionBackend`/`Fp8ContAttentionImpl` subclassing the wheel FlashAttention backend; on the r298-proven continuation shape only — single-seq chunked prefill, plain causal, window-free, q_len ≥ 128 — it dequant-gathers the cached paged-fp8 prefix into fp16 via the engine's own view chain, rank-safe out-of-kernel `_descale`, concatenates the raw live chunk, dense-varlen flash `fa_version=2`; first chunk skips the pool read; decode + non-continuation calls inherit the wheel) + `vllm_gaudi/xpu/platform.py` c92d5dc2 (routes fp8-KV to the override backend ONLY under `ARC_FP8_CONT=1` — default = the pristine wheel routing, byte-for-byte the pre-override posture); TTFT −23.3 % at 131072 (98.29 → 75.42 s), prefill quadratic b 2.9184e-9 → 1.6140e-9 (ratio 0.55); certified native MX posture on all three lanes on BOTH models inherited verbatim (gemma MX-KV defects closed by the both-pool page-64 walk fix + the windowed-Triton reroute); MX lanes LMCache-free — the combination structurally refused by the engine (`ARC_LMC_MX_REFUSED`), ctrl LMC-on; built via the cert32 bake (`tools/ar/r300_build_cert32.sh` — inline Dockerfile) with build-time asserts + `IMAGE_MANIFEST` rows incl. `cert32_fork_sha`; gate evidence `results/2026-12-01-p649-cert32-battery-r301/` + `results/2026-12-01-p649-r303-t1census/` + `results/2026-12-01-p649-r304-amended-replay/`). Prior images, wheel shas, and Dockerfile asserts: [`../CHANGELOG.md`](../CHANGELOG.md) |
| fork SHA baked | cert32 build commit per the image's `IMAGE_MANIFEST` (`cert32_fork_sha=39302ee15879b9b2a3c9ab860a22277f82cb751f` = the PR #260 r299 in-tree landing — the commit the image was built and gated from; verify: `docker run --rm --entrypoint cat vllm-arc:v0.30.0-b70-cert32 /etc/vllm-arc/IMAGE_MANIFEST`). The annotated tag `rel/v0.30.0-b70-cert32` points at the cert32 close-out merge (docs + banks only, zero engine bytes — both SHAs documented in the CHANGELOG entry). Full per-cert SHA chain: [`../CHANGELOG.md`](../CHANGELOG.md) |
| validation image | `vllm-arc:v0.30.0-b70-cert32` itself — r301 full twelve-leg battery (gref/m8g/m4g/mkg/g0/compare/ctrl/m8q/m4q/mkq/lmc/fpc; disc red=0 on 24/24 cells t0_clean=True on all three gemma lanes, LP_NAN=0, T1_SEED PASS, garbage 15/15, kernel health 0) — the eleven inherited legs GREEN + the fpc validation cell, its single sampled-text T1 flag classified KNOWN-CLASS on the r303 census evidence and dispositioned by the r304 amended-verdict replay on the same banked battery (`R264_CERT_PRECONDITION ... gate_fail=0 -> CERT_CUT_ALLOWED`); the MX record legs (r234 ITL five-face) certified on the same wheel lineage. Offline replay lineage: r225t 12/12 + r226a 8/8 (mxk8v4) + r229 mxfp8 8/8 + mxfp4 8/8 + r245a page-128 oracle 40 faces; evidence `results/2026-12-01-p649-cert32-battery-r301/` + `results/2026-12-01-p649-r303-t1census/` + `results/2026-12-01-p649-r304-amended-replay/` |
| canonical serve script | rig `/root/build/serve_arc_b70.sh` (the uniform boot interface; carries the **25-var chain** incl. `LMCACHE_TRACK_USAGE=false`; run with `ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 ARC_GRAPH=1 ARC_SPEC=3`; lane knobs — **`ARC_KVDTYPE`** kv-cache dtype pass-through, default `fp8_e4m3` (`fp8` ≈ incumbent; `auto` (fp16 KV) refuses at maxlen 262144 but serves at 131072; `turboquant_*` presets servable; `fp8_e5m2` hard-refused on Xe2; the three MX lanes certified on both models; opt-in **`ARC_FP8_CONT=1`** on the `fp8_e4m3` lane — the P6.49 fp8-KV continuation override, TTFT −23.3 % at 131072, unset = the pristine wheel routing, byte-for-byte the pre-override posture); `ARC_SKINNY_M` (unset/off = stock — certified default); `ARC_QUANT=mxfp8` + `ARC_MXFP8_MODE` + **`ARC_MAXLEN`** (gemma 8-bit weights need 40960); `ARC_QUANT=mxfp4` + `ARC_MXFP4_MODE` + `ARC_QUANTCFG` hybrid ignore list; `ARC_ATTN_FA2` (`=0` = pure triton); gemma-4 lane: `ARC_MODEL`/`ARC_SERVED` + **`ARC_TEMPLATE`** (the g3 skin, empty parsers — the r272 skin law: unset = fully removed, qwen values FATAL boot-loud) + **`ARC_LMC=0`** + **`ARC_RPC_TIMEOUT=1200`** + **`ARC_SPEC=0`**; opt-in `export CCL_SYCL_ALLREDUCE_FP8=1`; **the certified default is probabilistic drafting** — unset or `ARC_SPEC_METHOD=probabilistic` (same bytes), `greedy` = opt-out, `ARC_SPEC=0` = no spec; full per-knob semantics: `docs/envs.md` + CONFIGURATION-arc) |
| long-context profile | rig `/root/build/serve_arc_b70_defer2.sh` (the canonical chain + `--long-prefill-token-threshold 2048` + `LMC_DEFER_CHUNK_STORE=1` + `LMC_DEFER_MIN_TOKENS=40960` — opt-in, see CONFIGURATION-arc "fp8 stall levers") |
| A/B fallback | same script with `ARC_SPEC=4` (MTP k4 — documented alternative for near-deterministic workloads) |
| golden reference | rig `/root/build/p25/golden_ref.json` (md5 `e02cbb07…`) |
| regression matrix | rig `/root/build/matrix_arc/leg-2026-10-29-r44-certified/` (12 cells) |
| container name | `arc-test` |

The image is **self-contained**: no cap `PYTHONPATH` overlay, no runtime pip
installs (lmcache 0.5.6+arc1 closure vendored; in-build import gate +
`lmcache_closure=` manifest line). Wheel-module patches load via
the in-image `_WHEEL_HOOKS` registry (`_load_wheel_patch`
standalone loader).

**cert32 migration note**: any existing deployment moves to cert32
with **no action beyond re-pulling the image** — the release's only
delta is the two-file opt-in fp8-KV continuation override (no new mandatory
env vars, no serve-line changes, zero wheel/engine-kernel bytes
changed; `ARC_FP8_CONT` unset = the default posture unchanged, every
certified posture byte-for-byte). To adopt the long-context prefill
headroom on the fp8-KV lane, add `ARC_FP8_CONT=1` (with the default
`ARC_KVDTYPE=fp8_e4m3`): TTFT **−23.3 % at 131072** (98.29 → 75.42 s),
−16.1 % at 65536 — the override engages only on the r298-proven
continuation shape (single-seq chunked prefill, plain causal,
window-free, q_len ≥ 128) and leaves decode untouched (knob
contract: `docs/envs.md` `ARC_FP8_CONT`). To adopt the MX capacity
lane, add `ARC_KVDTYPE=mxfp4` (1.81× KV
tokens at solo decode parity, the full five-face ITL record
43.4→58.1 ms) or `mxk8v4`/`mxfp8` — on qwen directly, on gemma under
its lawful skin (`ARC_TEMPLATE` g3 + empty parsers, `ARC_LMC=0`,
`ARC_RPC_TIMEOUT=1200`, `ARC_SPEC=0`); the engine refuses an
LMCache × MX combination on its own (`ARC_LMC_MX_REFUSED`).
`ARC_MXKV_K2=0`/`ARC_MXKV_K3=0` revert the packed dequant lanes.
Per-prior-cert migration notes:
[`../CHANGELOG.md`](../CHANGELOG.md).

## 2. Boot procedure (from W14-serving state)

```bash
# on the rig host (address lives in the untracked local layer, never in
#                  tracked files — publishing-hygiene law; every ssh:
#                  export SSH_ASKPASS=/tmp/askpass.sh
#                  SSH_ASKPASS_REQUIRE=force DISPLAY=:0)
docker stop radiance-test                      # frees port 8000 + both GPUs
ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 ARC_NAME=arc-test ARC_GRAPH=1 ARC_SPEC=3 \
  bash /root/build/serve_arc_b70.sh            # boot + serve as one unit
# draft posture: unset/probabilistic = CERTIFIED; the certified
# line can be written explicitly as ARC_SPEC_METHOD=probabilistic (same
# bytes); ARC_SPEC_METHOD=greedy = opt-out; ARC_SPEC=0 = no spec
# logs land in the container at /root/serve_full.log (host: docker exec)
# poll health (first-traffic law: batteries run on FIRST traffic after boot)
curl -s -o /dev/null -w "%{http_code}" -m 5 http://127.0.0.1:8000/health
```

The script boots the certified container (`--privileged` REQUIRED —
pidfd IPC law; `--network host --ipc host`, the model
mount, cache mounts, and the 2 boot-layer `-e` vars) and execs the
serve line with the full 25-var chain — env + CLI as one unit by
construction. Boot takes ~5–6 min to health 200 on qwen legs (the ×2
graph captures of the graph-exec double-buffer add ~29 s; gemma
native-KV legs take ~13 min — the larger KV pool profile, r184).
Verify
in `/root/serve_full.log`: wheel hooks install (zero `FAILED`, silent
defer is DEBUG), `fp8 reroute ACTIVE`, `kvfmt TWO_HS`, the re-pin
line both workers (`alloc/free_pinned_ptr re-pinned to the pageable
torch baseline`), `glue-unavailable 0`, `[p41c] wrap live`, posture
lines (mode=none, FULL_DECODE_ONLY [1..320], MTP k3, align), and the
store-worker line after the FIRST request
(`LMC store worker ACTIVE` — the off-thread store, default ON).

## 3. Post-boot verification (any migration or image bump)

The continuous-row battery, in order (harness tools unchanged,
host-side python3):

1. **survival flip-first**: 832-token flip payload as FIRST traffic → 200.
2. **spec gate** (`arc_spec_gate.py`): pos1 ≥ 0.85 target (0.5 hard).
3. **golden** (`p25/p32_golden.py`): 5/5 shas byte-identical to
   `golden_ref.json` (0-drift law).
4. **run7n ×2**: conservative floors solo ≥ 79.74, agg#2 ≥ 274.41;
   certified steady family at k3, prob lane: solo **83.7–84.9** / agg
   **291.4–303.1** — **comparator law**: a fresh-boot FIRST battery on
   the same stack reads lower (~206/64.5 warmup face); gate a fresh
   boot against a same-posture A/B, not the campaign table.
5. **matrix 12 cells** (`r44_matrix.sh`): no face −5% vs
   `leg-2026-10-29-r44-certified` (regression block).
6. **integrity/determinism** (`r42/r42_integrity.py`): 5/5 + 3/3.

Any block → do not migrate; capture per E-law, fix on a branch, re-certify.

## 4. Rollback (arc → W14)

```bash
docker stop arc-test                            # artifacts stay in the container fs
docker start radiance-test
nohup bash /root/build/w14_serve_only.sh > /root/build/w14_restore.log 2>&1 &
# poll health: 200 within ~5–10 min (first polls may be 000 — model load)
```

Keep `arc-test` (Exited) on the rig — it carries the leg's serve logs
(`/root/serve_full.log`). Delete only after the leg's artifacts are banked
to `results/`.

## 5. Rig laws that govern the migration window

- NEVER leave the rig on an arc image overnight; W14 restores after every
  arc block.
- `VLLM_XPU_ENABLE_XPU_GRAPH=1` on all graph legs (set inside the serve
  script).
- Verify interleave/BW matrix after any rig reboot.
- Port 8000 is single-tenant: stop radiance-test before arc legs.
- `--mamba-cache-mode=align` is pinned in the serve line (posture-pin
  law: never ship its removal).

## 6. Evidence

Every phase's evidence bank (`results/` paths, one-line verdicts) is
archived in [`history/MIGRATION_HISTORY.md`](history/MIGRATION_HISTORY.md);
per-cert/per-phase changelog entries:
[`../CHANGELOG.md`](../CHANGELOG.md). The complete control surface
incl. the naming map: [`envs.md`](envs.md).
