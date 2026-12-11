# r415 — LMCache upstream deep-research verdict (P7.7 lane)

**OWNER DIRECTIVE (2026-12-10)**: "run realy deep reasearch and analyze of
LMCache repository, got clone repository to local for research. Goal is check
do any LMCache release support XPU with stock lmcache gpu_connector so issues
can be fixed change fork LMCache release. If newer LMCache release support
fully Intel XPU and solve issues upgrade this project use that release."

**METHOD**: the full upstream LMCache repository cloned locally to
`C:\Projects\lmcache-upstream` (partial clone) with full materialized
worktrees at `/c/Projects/lmc-wt/v0.5.6`, `/c/Projects/lmc-wt/v0.5.9`, and
`/c/Projects/lmc-wt/v0.6.0rc1` — every claim below read directly from the
tagged release bytes, the release/wheel census taken from the packaging
metadata and the PyPI wheel names, and the integration-architecture history
taken from the commit graph (`git log --follow` on the adapter entry points).
No donor remote was added to the fork (fork-model law); the clone is a
read-only research artifact OUTSIDE the tracked tree.

## VERDICT

**NO LMCache release — through v0.6.0rc1 (2026-12) — supports this fork's
lane: in-process v1 integration over the vllm_gaudi XPU bridge with the
TWO_HS per-token interleave on vLLM v0.30.0. The fork STAYS on
lmcache 0.5.6+arc1 (the r30–r33 patch line, `external_patches/lmcache/`)
+ the lmcint kit. No upgrade is taken.**

The directive's conditional ("if newer release supports fully … use that
release") resolves FALSE on every axis examined. The three load-bearing
reasons, each byte-evidenced below:

1. **The kernel axis**: the fork's geometry (per-token interleave,
   `(NB, BS, 1, 2, HS)` views over ONE backing per layer) has NO execution
   path in ANY upstream release — not in the SYCL kernels (TWO_HS is
   CUDA-only, never ported), not in the torch fallback (3 execution
   classes, none matching), and not in the stock VLLM detector (the 5-D
   shape gates reject the fork's form outright). Every release would
   still need the fork's e01–e04 patches + the lmcint kit.
2. **The architecture axis**: the fork rides the IN-PROCESS v1 integration
   (`lmcache/inprocess/` adapter, the vllm_v1_adapter class). Upstream
   ISOLATED that integration at v0.5.7 (commit 032e23da) and DELETED it
   at v0.5.8 — v0.5.9 and v0.6.0rc1 are multiprocess-only. The in-process
   lane the fork depends on no longer exists upstream.
3. **The version axis**: upstream wheels aligned to vLLM v0.32.0 from
   v0.5.7 (commit e58ea5cb, 2026-11-03) — two minors past the fork's
   hard vLLM v0.30.0 pin (the vllm_gaudi v0.30.0 fork base). The only
   adapter-compatible candidate release (v0.5.7, the last with the
   in-process code) buys nothing on the kernel axis and costs a
   version-boundary port.

**The open issues are NOT upstream-fixable by upgrade**: the r394h
decomposition isolates the remaining p2-SALAD content class to THIS
FORK'S live post-transfer consumer (the load-side assembly/blend/seed
application in the engine — the r409b candidate set), with the transfer
seam itself proven byte-true offline (r414, 17/17) and the base proven
clean (r394h cell B). No LMCache release contains any code that runs
inside the fork's consumer. The upgrade directive's goal ("solve
issues") therefore cannot be met by ANY release regardless of XPU
support level.

## The releases + wheel census (what exists)

| Release | date | wheel flavors | vLLM alignment | in-process v1 adapter |
|---|---|---|---|---|
| v0.5.6 | 2026-10 | cpu/cuda (`vllm>=0.29.1` era) | 0.30-class | PRESENT (the fork's base) |
| v0.5.7 | 2026-11 | cpu/cu126/cu128 | **v0.32.0** (e58ea5cb) | isolated to `lmcache/inprocess/` (032e23da) |
| v0.5.8 | 2026-11 | cpu/cu126/cu128 | v0.32.0 | **DELETED** |
| v0.5.9 | 2026-12 | cpu/cu126/cu128 + **-xpu** | v0.32.0 | absent (MP-only) |
| v0.6.0rc1 | 2026-12 | cpu/cu126/cu128 + **-xpu** | v0.32.0 | absent (MP-only) |

The `-xpu` wheel line runs v0.5.5rc1-xpu through v0.6.0rc1-xpu — the XPU
support the directive asks about EXISTS, but it is the
**multiprocess-architecture lane over UPSTREAM vLLM's own XPU platform**
(the official `vllm` `-xpu` wheels), CI-gated on Intel B50/B60 clusters
(`.buildkite/k3_tests/xpu/`, `VLLM_TARGET_DEVICE=xpu`, Qwen/Qwen3-8B;
the build recipe `.github/scripts/build_xpu_wheel.sh` is the same
oneAPI/BUILD_WITH_SYCL/auditwheel recipe this fork itself uses). It is
NOT a lane for vllm_gaudi, and NOT a lane for the in-process adapter.

## The lane map (the owner's framing question answered)

> "How this is possible if fork based on Intel vLLM-Gaudi repository? Do
> LMCache then support any Intel vLLM lane?"

Three distinct "Intel vLLM" lanes exist; they do not interoperate:

- **Lane 1 — vLLM-Gaudi (Intel's HPU distribution)**: this fork's
  upstream. LMCache stock has **NO HPU/Gaudi support at all** (no hpu
  device_ops, no hpu connectors, no hpu CI — census empty at every
  tag). LMCache supports this lane ZERO.
- **Lane 2 — upstream vLLM mainline's own XPU platform** (`VLLM_TARGET_DEVICE=xpu`,
  the official `-xpu` wheels): the lane LMCache's XPU support targets —
  **multiprocess architecture only** (the external KV-transfer process
  protocol over `vllm.distributed`), on vLLM v0.32.0. This fork's
  vehicle (vllm_gaudi v0.30.0 + `vllm_gaudi/xpu/`) is NOT that platform.
- **Lane 3 — THIS FORK**: vllm_gaudi v0.30.0 + the fork's XPU bridge +
  the IN-PROCESS lmcache v1 adapter + the TWO_HS per-token interleave +
  the e01–e04 patch line + the lmcint kit. **NEITHER side serves this
  lane** — it is exactly the gap between the two: too old for the MP
  architecture (v0.30 API surface, in-process adapter), too
  nonstandard for the stock kernels (per-token interleave geometry).

That is "how this is possible": the fork's Intel-GPU lane is neither of
the lanes upstream LMCache codes for. The fork's own patches (e01–e04,
the lmcint kit, the r43 shadow) are the bridge across the gap, and they
were necessary at 0.5.6 and would be EQUALLY necessary at any newer
release.

## The evidence census, axis by axis (tagged bytes)

### Axis A — the SYCL XPU kernels never got the TWO_HS branch

`csrc/cuda/mem_kernels.cu` (v0.5.6, unchanged through v0.6.0rc1) carries
the per-token TWO_HS GQA branch at the CUDA site (~line 310 class).
The SYCL port `csrc/sycl/mem_kernels_sycl.cpp` implements exactly four
formats at every tag: `NL_TWO_BS_NH_HS`, `NL_X_NB_BS_HS`,
`NL_X_NB_TWO_BS_NH_HS`, `NL_X_TWO_NB_BS_NH_HS` — **the TWO_HS per-token
format is absent** (grep for the TWO_HS kernel family in the SYCL file:
zero hits at v0.5.6, v0.5.9, v0.6.0rc1). The format dispatch that
reaches the SYCL kernels has no per-token branch to route to. This is
the r33 finding re-proven at every newer tag: the fork's e0X patches
supplying the transfer path remain REQUIRED at every release.

### Axis B — the torch fallback has three execution classes, none ours

`lmcache/v1/platform/torch_ops/mem_kernels.py` (v0.5.6; the same
three-class structure at v0.6.0rc1): the pure-torch fallback branches on

1. MLA (`is_mla`),
2. BLOCK-interleave: `has_interleaved_kv_blocks` → `(NB, 2, BS, HS)`
   K/V fused along the HEAD axis in blocks,
3. the generic half-plane: `(2, page_bs, hidden)` — K plane / V plane.

There is **no per-token `(NB, BS, 2, HS)` branch anywhere** (the fork's
interleave fuses K/V along the TOKEN axis per head — the TWO_HS
geometry). The fork's per-token views match none of the three classes,
so even with the torch fallback selected (the fork's
`LMCACHE_DISABLE_PINNED_MEMORY`-class posture) the bytes would be
copied with the WRONG layout law. The e01 tensor_from_ptr signed-wrap
override + the r43 shadow transfer ops (which impose the layer shape
over RAW POINTERS, format-spec-blind) remain the only correct movers
for the fork's geometry.

### Axis C — the stock VLLM detector rejects the fork's form outright

`lmcache/v1/common/kv_format/detectors/vllm.py` (v0.6.0rc1; the same
gates at v0.5.9): a 5-D tensor list is admitted ONLY via
`shape[0] == 2` or `shape[1] == 2` (the two stock fused-K/V block
layouts). The fork's recovered register-time form
`(NB, 1, BS, 2, HS)` matches NEITHER gate → `discover` returns None →
`ValueError: unsupported kv_caches structure for EngineType.VLLM`
(detection.py:68) — **the exact crash the r394g leg banked live** and
the r412 ninth-defect fix (the `_nh1`/`_nh2` both-positions guard) now
admits in the fork's kit detector. Upstream's detector has the same
shape gates at v0.6.0rc1 as at v0.5.6: upgrading reproduces the crash
class; the lmcint kit detector remains REQUIRED at every release.

### Axis D — the integration-architecture history

`git log --follow` on the in-process entry points: the fork rides the
v1 IN-PROCESS integration (the `VLLMPagedMemXPUConnectorV2`-class
connector wired inside the engine process — the lane every r394-series
leg exercises). Upstream:

- v0.5.7 — commit 032e23da "[Refactor] Isolate vLLM in-process
  integration (#5831)": the adapter moves to `lmcache/inprocess/`,
  still importable.
- v0.5.8 — the in-process integration is **DELETED** from the tree.
- v0.5.9 / v0.6.0rc1 — **multiprocess-only**: the external
  KV-transfer process protocol (the receiver/worker architecture over
  upstream vLLM v0.32.0 APIs). No in-process adapter exists to port to.

The fork's lane is upstream's REMOVED lane. Any upgrade past v0.5.7
is a re-architecture to the MP protocol, not a version bump — against
the vLLM v0.30.0 pin (Axis E) and the plan's scope law.

### Axis E — the vLLM version alignment

From v0.5.7 (commit e58ea5cb, 2026-11-03) upstream wheels pin to vLLM
**v0.32.0**. The fork is vllm_gaudi **v0.30.0** (the fork base tag;
the v0.30 cache_dtype rename and the whole r-series surface ride it).
Two minors of API drift (the mamba/hybrid handling alone targets
post-0.30 APIs — `lmcache/integration/vllm/kv_cache_groups.py` rides
vllm#63830) sit between the fork's pin and every newer wheel. A v0.5.7
port would carry the v0.32 alignment boundary for zero kernel gain
(Axis A–C all stand at v0.5.7).

### Axis F — what upstream XPU support actually is

The `-xpu` wheel line (v0.5.5rc1-xpu → v0.6.0rc1-xpu) is real and
current, but its architecture is the MP lane over upstream vLLM's XPU
platform: CI `.buildkite/k3_tests/xpu/` (`VLLM_TARGET_DEVICE=xpu`,
Qwen/Qwen3-8B, B50/B60 clusters), build via
`.github/scripts/build_xpu_wheel.sh` (the oneAPI/BUILD_WITH_SYCL/
auditwheel recipe — the same recipe the fork's own XPU wheel builds
use). Its SYCL kernels are the Axis-A set (no TWO_HS); its connectors
are the MP protocol; its engine is upstream vLLM. The directive's
phrase "support XPU with stock lmcache gpu_connector" is TRUE for
Lane 2 only — and Lane 2 is not this fork.

### Axis G — the CS spec is a different geometry, not the fork's

v0.5.9+ introduces `NL_X_NB_BS_NH_CS` (the CS spec,
`lmcache/v1/common/kv_format/specs/nl_x_nb_bs_nh_cs.py`): a
trailing-axis fused K/V (channel-split) format matching upstream
vLLM's NHD blocks-first layout. The stock deprecation warning the
r412 proof recorded (TWO_HS spec superseded by CS) is upstream
aligning ITS two stock layouts, not adopting the fork's per-token
form. The CS spec does not execute the fork's geometry (Axis B
applies to it identically). No action on the fork's side — the fork's
TWO_HS per-token interleave remains a fork-only format served only by
the fork's patched path.

### Axis H — hybrid/mamba handling targets post-0.30 APIs

`lmcache/integration/vllm/kv_cache_groups.py` (v0.5.9+) implements the
mamba/hybrid KV group handling against vllm#63830-class post-v0.30
APIs. The fork's mamba handling (the align pass, the seed guard, the
r405/r407 fixes) is fork-local against the 0.30 surface. No newer
release's hybrid code is portable to the fork's pin.

## The fork-position map (what carries, what does not)

| Fork component | at any newer release | note |
|---|---|---|
| e01 xpu-platform-ops patch | STILL REQUIRED | the SYCL ops + instance-attr re-pin + tensor_from_ptr wrap have no upstream equivalent at any tag |
| e02–e04 patch line | STILL REQUIRED | same-class census; the formats/geometry gaps stand |
| lmcint kit (detector+adapter) | STILL REQUIRED | Axis C gates stand at every tag; the ninth-defect class reproduces on stock |
| r43 shadow transfer ops | STILL REQUIRED | Axis A/B: no per-token mover exists upstream |
| 0.5.6+arc1 wheel | KEEP | the last release with the in-process adapter aligned to the 0.30 class |
| in-process adapter | GONE upstream | v0.5.8+ MP-only (Axis D) |
| vLLM pin | CONFLICTS | every newer wheel pins v0.32.0 (Axis E) |

**Upgrade cost**: a re-architecture to the MP protocol against a
two-minor API boundary, re-porting the entire e0X+r43+kit surface,
with the kernel gaps (Axis A–C) UNCHANGED — i.e., all cost, no issue
solved. **Stay cost**: zero — the current posture (0.5.6+arc1 + kit)
is the certified-32 configuration, the one every green r394-series
leg runs.

## Re-open conditions (recorded, per the arch-aware closes law)

- A future LMCache release ships a SYCL/TWO_HS per-token kernel class
  (Axis A closes), AND
- restores or re-exposes an in-process integration lane compatible with
  a v0.30-class engine (Axis D closes), AND
- the wheel alignment returns to ≤0.30 or the fork rebases past the
  0.32 boundary (Axis E closes).

All three simultaneously — otherwise the verdict stands. Watch the tag
stream at each cert cycle; the next re-open audit is cheap (the census
commands below run in minutes against a fresh clone).

## The census commands (re-runnable at any future tag)

```
git grep -n "TWO_HS" -- csrc/sycl/            # Axis A: zero hits at every tag
git grep -n "has_interleaved_kv_blocks" -- lmcache/v1/platform/torch_ops/
git grep -n "shape\[0\] == 2\|shape\[1\] == 2" -- lmcache/v1/common/kv_format/detectors/vllm.py
git log --oneline --follow -- lmcache/inprocess/   # Axis D: isolation then deletion
git log --oneline -- .github/scripts/build_xpu_wheel.sh   # Axis F recipe
```

## NEXT (unchanged by this verdict)

The standing P7.7 chain: the FM-probe seat fix (wrap the DeviceOps
instance attribute post-ensure_native/bind_native — the e01 bind site)
→ cell C re-run for the LIVE store/load byte-fidelity verdict → the
p2-SALAD hunt on real live captures (the r409b consumer candidate
set — OUR engine's consumer, confirmed in-scope by this research) +
the EXTHR window-accounting capture point + the MIX1 CPU-LRU class →
the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) → the dense qwen3.8
churn-cell load proof → the NEW gemma LMC leg → the multimodal +
compile-lane rungs → P7.8 the faces battery → P7.8b the
professionalization sweep → P7.9 cert (the WIDENED all-models
precondition) → P7.10 the docs-currency final phase (the LAST phase).

*(r415) (2026-12-11)*
