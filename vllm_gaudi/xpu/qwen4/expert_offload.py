# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/xpu/expert_offload.py (CRLF->LF normalized; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: none.
"""Qwen4Exp MXFP4 expert offload for Intel XPU hosts (radiance W8a).

The checkpoint's routed experts are 29.9 GiB per TP rank -- alone nearly
the 30.3 GiB gmu-0.95 budget on a 31.89 GiB Arc B70 -- so the packed
MXFP4 expert weights cannot stay fully on-device.  This module moves them
to a host tier and keeps a bounded per-layer device arena, unlocking the
full serving posture (262144 / 8192).

Design (phase 1, page-in only):

* ``create_weights`` builds the stock loader-shaped expert parameters on
  CPU instead of the ambient XPU device, so model construction no longer
  demands 29.9 GiB of device memory before the first weight is read.
  The stock checkpoint loading path is untouched; it simply copies into
  CPU parameters.

* ``process_weights_after_loading`` pins those CPU tensors as the host
  tier ("host rows"), allocates a per-layer device arena of ``S`` slots
  (four slab tensors matching the stock XPU Experts layout), and rebinds
  ``layer.w13_weight`` / ``layer.w2_weight`` / ``layer.w13_weight_scale``
  / ``layer.w2_weight_scale`` to the arena.  Slot 0 is a permanent zero
  slot; slots ``1..P`` hold the hottest experts from
  ``model-expertprofile.safetensors`` and are never evicted; the rest is
  an LRU pool pre-warmed with the next-hottest experts.  The
  ``XpuFusedMoe`` singleton is pre-primed on first apply over the arena
  views with ``num_experts=S``: the compiled grouped-GEMM op TORCH_CHECKs
  ``ptr_B.size(0) == num_experts`` (inside the extension -- invisible in
  the Python wrapper), so the stock lazy build with
  ``num_local_experts`` (512) would reject the S-row arena.  Primed
  views share arena storage, so in-place slot writes stay visible.

* ``apply`` remaps router ``topk_ids`` to arena slot ids on the host
  (one D2H sync per layer -- decode runs eagerly, XPU graphs are forced
  off), pages missing experts into free pool slots with pinned-host H2D
  copies (stream-ordered ahead of the MoE kernel on the same stream),
  and calls the stock modular kernel over the arena.  Every id in a pass
  is a slot id in ``[0, S)`` and the singleton counts S experts, so the
  rows_per_expert histogram, remap, gather, and grouped-GEMM sizing all
  see one consistent S-expert kernel.

* When a step needs more distinct experts than the arena holds (large
  prefill chunks can touch all 512), the cold expert set is partitioned
  into chunks of at most ``S - 1 - P`` experts and the kernel runs once
  per chunk, accumulating in fp32.  The MoE output is a linear sum over
  the top-k experts, so multi-pass accumulation is exact as long as every
  pair contributes to exactly ONE pass: pairs outside the active pass are
  routed to the zero slot (their weights multiply exact zeros), and the
  pinned residents and shared experts ride the first pass only.

The topology follows the tcclaviger R9700 expert-offload runtime
(host-tier rows, heat-ranked pinned residents, LRU stamps, zero slot) at
https://codeberg.org/StillDeadcode/radiance, reduced to what stock
vLLM 0.30 XPU kernels can serve: no UVA host reads (stock
vllm-xpu-kernels has no ``get_xpu_view_from_cpu_tensor`` op), so the
cold GEMM over pinned host memory is replaced by synchronous page-in.
A later phase can add device-side staging and XPU-graph capture.

Design (phase 2, W8b -- zero-copy decode path):

The R9700 recipe's decisive trick is that the cold GEMM never copies:
routed experts live in pinned host rows and the device reads them in
place over the interconnect.  A hand-forged ``c10::Storage`` carrying
``Device(kXPU)`` over a pinned host pointer (``host_view_ext.cpp``,
verified bit-exact on this stack) recreates that here, so decode
(the ITL-critical shape) drops the per-layer D2H sync and the
synchronous page-in entirely:

* The host tier is laid out with ``E + 1`` rows: row 0 is an exact
  zero row, experts sit at ``+1``.  A second ``XpuFusedMoe`` singleton
  ("cold impl", ``num_experts = E + 1``) is built over XPU views of
  those pinned rows and installed around the cold pass by swapping
  ``fused_experts.fused_moe_impl`` (``XPUExperts.apply`` re-reads it
  every call, so the swap is call-scoped).

* ``loc`` gains a device mirror.  The remap is a device-side gather:
  hot pairs take their arena slot id, cold pairs take ``expert + 1``
  into the host tier, invalid pairs take a zero row in both passes.
  Every pair rides exactly one pass (the W8a multi-pass invariant), so
  the fp32 sum of the two passes is exact.

* Correctness no longer depends on residency: a stale ``loc`` only
  costs a host-row read, never a wrong expert.  Heat is fed by an
  async pinned D2H of each step's ids (drained next step behind a
  ``torch.xpu.Event``), promotions are capped per step and applied
  between forwards, and ``loc_dev`` is refreshed with a 2 KiB H2D.
  Prefill (token count above ``IEXP_W8B_TMAX``) keeps the banked W8a
  page-in path unchanged.

Environment law (IEXP_EXPERT_*):

* ``IEXP_EXPERT_OFFLOAD``      -- 1 to activate (the patch only wraps the
                                   MXFP4 MoE method when this is set).
* ``IEXP_EXPERT_ARENA_GIB``    -- device budget for all layer arenas,
                                   GiB (default 20.0).
* ``IEXP_EXPERT_SLOTS``        -- explicit per-layer slot count
                                   (overrides the arena budget).
* ``IEXP_EXPERT_PINNED``       -- pinned (never-evicted) hot experts per
                                   layer (default 192).
* ``IEXP_EXPERT_HEAT``         -- expertprofile safetensors path.
* ``IEXP_EXPERT_LAYERS``       -- expected MoE layer count when no heat
                                   file is found (default 48).
* ``IEXP_EXPERT_TELEM_STEPS``  -- aggregate telemetry every N steps per
                                   layer (default 200; 0=off).
* ``IEXP_W8B``              -- 1 to arm the W8b zero-copy decode path
                               (default 0 = pure W8a until validated).
* ``IEXP_W8B_TMAX``         -- max token count routed through W8b
                               (default 256; prefill keeps W8a).
* ``IEXP_W8B_PROMOTE``      -- max experts promoted per layer per step
                               from the stale-id heat (default 16).
* ``IEXP_W8B_FP32``         -- 1 to run both W8b passes on fp32 partials so
                               only the final sum rounds to bf16 (default 1;
                               0 keeps per-pass bf16 rounding as an A/B knob).
* ``IEXP_W8B_DRAIN0``       -- 1 (default) to consume the previous step's
                               stashed ids once per engine step at the first
                               MoE forward instead of once per layer
                               (48 blocking event waits per step -> 1);
                               0 restores the per-layer drain as an A/B knob.
* ``IEXP_W8B_GRAPH``        -- 1 (default under IEXP_W8B=1) to keep XPU
                               graphs on with W8b (capture-safe: host heat
                               bookkeeping skips under capture and arena
                               residency freezes; patches.py then leaves
                               VLLM_XPU_ENABLE_XPU_GRAPH=1); 0 restores the
                               unconditional force-off (eager decode).
* ``IEXP_W8B3``          -- 1 to arm the W8n-B3 variable-n_swap promote
                            (Triton kernel reads residency per program, so
                            the fixed-K PCIe floor of the torch-ops chain
                            collapses to the real miss count; device LRU
                            becomes the sole decode owner -- the W8e-2
                            boundary keeps its drain but stops promoting).
                            Requires IEXP_W8B=1 (implies the pre-swap
                            position and the W8c-4a device tables).
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_HEAT_KEY = "expert_routing_counts"


def is_enabled() -> bool:
    raw = os.environ.get("IEXP_EXPERT_OFFLOAD", "").strip().upper()
    return raw in ("1", "ON", "TRUE", "YES", "Y")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    try:
        return int(raw) if raw.strip() else default
    except ValueError:
        logger.warning("expert offload: %s=%r is not an int; using %d", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    try:
        return float(raw) if raw.strip() else default
    except ValueError:
        logger.warning("expert offload: %s=%r is not a float; using %s", name, raw, default)
        return default


# Pinned-host -> XPU view shim (host_view_ext.cpp).  at::from_blob refuses
# host pointers for device tensors, so the shim forges the c10::Storage by
# hand; GEMM reads over it were verified bit-exact on this stack.
_HOST_VIEW_EXT: Any = None
_HOST_VIEW_FAILED = False


def _host_view_ext() -> Any:
    """Lazy-build the host_view_xpu micro extension (cached per process)."""
    global _HOST_VIEW_EXT, _HOST_VIEW_FAILED
    if _HOST_VIEW_EXT is not None:
        return _HOST_VIEW_EXT
    if _HOST_VIEW_FAILED:
        return None
    try:
        from torch.utils import cpp_extension
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "host_view_ext.cpp")
        build_dir = f"/tmp/iexp_host_view_{os.getpid()}"
        os.makedirs(build_dir, exist_ok=True)
        _t0 = time.perf_counter()
        _HOST_VIEW_EXT = cpp_extension.load(
            name="iexp_host_view_ext",
            sources=[src],
            extra_cflags=["-O2"],
            build_directory=build_dir,
            verbose=False,
        )
        logger.warning("expert offload: host_view ext ready in %.1fs (%s)",
                       time.perf_counter() - _t0, build_dir)
    except Exception as e:  # noqa: BLE001 - degrade to pure W8a
        _HOST_VIEW_FAILED = True
        logger.warning("expert offload: host_view ext build failed "
                       "(%s: %s); W8b stays off", type(e).__name__, e)
        return None
    return _HOST_VIEW_EXT


# W8c-4a: eviction-guard constant.  Any slot whose guard value carries one
# of these terms can never be picked as a victim: stamp + pinned_guard
# (slot 0 / pinned head) + used_mask * BIG (referenced by this step).
_LRU_GUARD_BIG = 1 << 40
_W8P2_LOGGED = False   # one banner per worker for the W8n-P2 pre-swap
_W8P2B_LOGGED = False  # one banner per worker for the W8n-P2b boundary
_W8B3_LOGGED = False   # one banner per worker for the W8n-B3 variable swap
_W8B3PF_LOGGED = False  # one banner per worker for the W8n-B3-2 prefill gate
_W12_LOGGED = False     # one banner per worker for the W12 fused planner

# W8n-B3: the variable-n_swap promote kernel (moe_lru_v2 port; see
# docs/W8N_B3_PROBE_AND_DESIGN.md).  Fixed grid = K, but the trip count is
# read from device memory at replay time: the planner computes n_swap (the
# number of live promotes) and partitions live entries to the front, so a
# zero-miss step moves zero bytes -- the fixed-K PCIe floor of the
# torch-ops chain (K x row-bytes of index_select reads every replay,
# needed or not) collapses to the real miss count.  Reads the pinned host
# rows directly (probe b3_probe1 F: tl.load from pinned sysmem + tl.store
# to the arena, capture- and replay-proven with both count and content
# varying between replays).
_B3_SWAP_KERNEL = None
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _b3_swap_k(n_ptr, need_ptr, vict_ptr,
                   w13s, w13d, s13s, s13d, w2s, w2d, s2s, s2d,
                   W13: tl.constexpr, S13: tl.constexpr,
                   W2: tl.constexpr, S2: tl.constexpr,
                   BLK: tl.constexpr):
        pid = tl.program_id(0)
        n = tl.load(n_ptr)
        if pid < n:
            e = (tl.load(need_ptr + pid) + 1).to(tl.int64)
            s = tl.load(vict_ptr + pid).to(tl.int64)
            for off in range(0, W13, BLK):
                idx = off + tl.arange(0, BLK)
                m = idx < W13
                tl.store(w13d + s * W13 + idx,
                         tl.load(w13s + e * W13 + idx, mask=m), mask=m)
            for off in range(0, S13, BLK):
                idx = off + tl.arange(0, BLK)
                m = idx < S13
                tl.store(s13d + s * S13 + idx,
                         tl.load(s13s + e * S13 + idx, mask=m), mask=m)
            for off in range(0, W2, BLK):
                idx = off + tl.arange(0, BLK)
                m = idx < W2
                tl.store(w2d + s * W2 + idx,
                         tl.load(w2s + e * W2 + idx, mask=m), mask=m)
            for off in range(0, S2, BLK):
                idx = off + tl.arange(0, BLK)
                m = idx < S2
                tl.store(s2d + s * S2 + idx,
                         tl.load(s2s + e * S2 + idx, mask=m), mask=m)

    _B3_SWAP_KERNEL = _b3_swap_k
except Exception:  # noqa: BLE001 - B3 stays off without triton
    pass


class _Config:
    """Env-law surface, read once when the first layer registers."""

    def __init__(self) -> None:
        self.arena_gib = _env_float("IEXP_EXPERT_ARENA_GIB", 20.0)
        self.slots = _env_int("IEXP_EXPERT_SLOTS", 0)
        self.pinned = _env_int("IEXP_EXPERT_PINNED", 192)
        self.layers = _env_int("IEXP_EXPERT_LAYERS", 48)
        self.telem_steps = _env_int("IEXP_EXPERT_TELEM_STEPS", 200)
        self.w8b = _env_int("IEXP_W8B", 0) == 1
        self.w8b_tmax = _env_int("IEXP_W8B_TMAX", 256)
        self.w8b_promote = _env_int("IEXP_W8B_PROMOTE", 16)
        self.w8b_fp32 = _env_int("IEXP_W8B_FP32", 1) == 1
        self.w8c4 = _env_int("IEXP_W8C4", 0) == 1
        # W8n-P2: run the W8c-4a device LRU promotion BEFORE the two GEMM
        # passes (the tcclaviger fused->swap->apply order) so this step's
        # coldest pairs land in arena slots and ride the arena kernel the
        # same forward, instead of lagging one step.  Residency ownership
        # is unchanged from W8c-4a (loc_dev is master; prefill reconciles
        # at entry/exit), but the W8e-2 boundary promote and the post-GEMM
        # step are disabled so the device LRU is the sole decode owner.
        self.w8p2 = _env_int("IEXP_W8P2", 0) == 1
        # W8n-B3: replace the torch-ops promote tail of the device LRU
        # (4x index_select/index_copy_ = the fixed-K PCIe floor) with the
        # variable-n Triton swap kernel, and make the device LRU the sole
        # decode owner (no boundary promote -- the P2b dual-owner law).
        # Implies the P2 pre-swap position and the W8c-4a device tables.
        self.w8b3 = _env_int("IEXP_W8B3", 0) == 1
        # W8n-B3-2 prefill gate: on prefill-sized forwards (tokens above
        # this bound; decode verify peaks at 16 reqs x 4 tokens = 64) freeze
        # the arena -- no host-heat drain/stash, no device planner, no
        # swaps.  Every non-resident pair already rides the zero-copy
        # pinned-host cold pass, so residency lag is performance-only, and
        # the decode-hot arena survives the prefill intact (tcclaviger law:
        # install=False above the UVA token bound; their bound is 32).
        # 0 disables the gate.
        self.w8b3_pf_tok = _env_int("IEXP_W8B3_PF_TOK", 64)
        # W8e-2: between-engine-step prefetch (see _State.w8e2_boundary and
        # patch_w8e2_boundary_xpu). w8e2_swap caps promotions per layer per
        # boundary so the page-in burst stays bounded (~swap * 1.3 MiB/layer).
        self.w8e2 = _env_int("IEXP_W8E2", 0) == 1
        self.w8e2_swap = _env_int("IEXP_W8E2_SWAP", 24)
        # W8m: overlapped eager prefill path (device loc_dev gather remap
        # for the resident pass, async pinned ids/loc D2H, legacy tail
        # passes for cold experts -- see the forward() W8m branch).
        self.w8m = _env_int("IEXP_W8M", 0) == 1
        # W12: fused device-side expert-LRU planner + count-bounded swap
        # (the tcclaviger expert_lru port; vllm_gaudi/xpu/w12_lru.py).
        # Replaces the host-paced _step_heat promote lane during decode:
        # one single-block Triton plan kernel per layer per step derives
        # the miss set + LRU victims directly from the routed ids, and a
        # variable-n swap kernel moves exactly n_swap expert rows from
        # the pinned host tier into arena pool slots -- fixed launch
        # shapes throughout, so the chain records into the XPU graph and
        # keeps firing on every replay (no D2H, no host boundary, no
        # fixed-K floor).  loc_dev stays the sole master table; the W8m/
        # prefill reconciliation sites resync/push it exactly like the
        # W8c-4a law.  Implies the W8b two-pass decode route.
        self.w12 = _env_int("IEXP_W12", 0) == 1
        # W12b (IEXP_W12_STREAM=1): fork the W12 swap kernels onto a
        # process-wide side stream behind per-layer fork/join events and
        # run the cold pass between fork and join, so the swap DMA and
        # the cold GEMM's UVA reads share the PCIe link concurrently
        # instead of serializing in front of the hot GEMM (the tcclaviger
        # moe_lru_v2 side-queue piece the P2 pre-swap left out; per-layer
        # join events keep every eager arena-reading path race-free).
        self.w12_stream = _env_int("IEXP_W12_STREAM", 0) == 1
        self.heat_path = os.environ.get(
            "IEXP_EXPERT_HEAT", "/models/target/model-expertprofile.safetensors")


class _State:
    """Per-rank (per-process) offload state across the MoE layers."""

    def __init__(self, cfg: _Config) -> None:
        self.cfg = cfg
        self.heat: np.ndarray | None = None
        self.heat_note = ""
        self._load_heat()
        # Slot sizing needs the per-expert byte count, which is only known
        # once the first layer's loader-shaped parameters exist; resolved
        # in note_created().
        self.slot_bytes = 0
        self.slots = cfg.slots
        self.pinned = 0
        self.created = 0
        self.finished = 0
        self.runtimes: list[ExpertLayerRuntime] = []
        self.calls = 0
        self.swaps = 0
        self.pairs = 0
        self.passes = 0
        self.pin_failed = False
        self.warned_heat = False
        # W8m v2 counters: overlapped-path calls and cold-tail forwards.
        self.w8m_calls = 0
        self.w8m_tail = 0
        self.w8m_logged = False
        # Pipeline decomposition (W8b-T1): where a forward's MoE time goes.
        # All host wall-clock; the D2H sync and page-in blocks serialize the
        # stream, so host time there IS critical-path time.
        self.t_total_ns = 0     # whole forward (layer calls)
        self.t_d2h_ns = 0       # topk_ids D2H sync (one per layer call)
        self.t_host_ns = 0      # numpy remap: unique/loc/isin/member/where
        self.t_kernel_ns = 0    # host time issuing moe_kernel.apply passes
        self.t_h2d_ids_ns = 0   # remapped pass_ids H2D upload
        self.t_pagein_ns = 0    # _ensure_resident bookkeeping + copy issue
        self.pagein_bytes = 0   # bytes moved host->arena by page-ins
        self.cold_experts = 0   # distinct non-resident experts pre-page-in
        self.multipass_calls = 0  # layer calls needing >1 kernel pass
        # W8b: which path actually ran, and whether the cold singleton
        # failed to build (sticky -- that rank stays on W8a).
        self.w8b_calls = 0
        self.w8b_failed = False
        # W8e-2: how many engine-step boundaries have run (see
        # w8e2_boundary; driven by the execute_model wrap in patches.py).
        self.w8e2_steps = 0
        self.t_e2drain_ns = 0   # whole boundary drain (concat D2H + numpy)
        # W8e-2 single-sync drain: one flat int32 staging buffer on the
        # device, sized over all runtimes' histograms; rebuilt lazily on
        # first fire (finish_load has run by then, so the runtime set is
        # final).  Lives outside any capture pool -- the boundary itself
        # is eager-only.
        self._drain_dev: torch.Tensor | None = None
        # W8h decode-step timeline (IEXP_W8H_TIMELINE=1, passive off):
        # XPU event pairs bracket the whole engine step (patches.py
        # execute_model wrap), every QSA transaction (qsa.py op body) and
        # every MoE layer forward (entry + both exits).  Events recorded
        # during capture replay with the graphs, so each replay refreshes
        # them; the W8e-2b boundary's flat D2H sync guarantees completion
        # before the drain reads elapsed times -- zero added mid-step
        # syncs.  Steps are bucketed decode/prefill by the max token
        # count their MoE entries saw (MTP decode shapes are <= 64).
        self.w8h_on = os.environ.get("IEXP_W8H_TIMELINE", "0") == "1"
        self._w8h_pairs: dict = {}       # key -> (ev_a, ev_b)
        self._w8h_fresh: set = set()     # keys recorded this step
        self._w8h_step_ev = None         # (ev_a, ev_b) for the whole step
        self._w8h_step_armed = False     # begin recorded, end pending
        self._w8h_span_valid = False     # a+b recorded, not yet drained
        self._w8h_max_tok = 0
        self.w8h_dec = [0.0] * 4         # step,qsa,moe,other ms sums
        self.w8h_pre = [0.0] * 4
        self.w8h_dec_n = 0
        self.w8h_pre_n = 0
        # MTP split of the decode bucket: verify spans touch all 48 MoE
        # layers, draft-head spans touch ~none, so the fresh-mark count
        # separates them without any wrapper-side plumbing (W8h-3).
        self.w8h_dec_v = [0.0] * 4
        self.w8h_dec_d = [0.0] * 4
        self.w8h_dec_vn = 0
        self.w8h_dec_dn = 0
        # W8h-4: host wall (perf_counter) alongside the stream span --
        # host ~= stream means the step is host-paced (launch bubbles),
        # host << stream means device-bound.
        self._w8h_t0 = 0.0
        self._w8h_host_pending = 0.0
        self.w8h_dec_vh = 0.0
        self.w8h_dec_dh = 0.0
        # W8h-5: MTP draft-phase bracket (speculator.propose — the eager
        # draft loop the runner-level span cannot see; PIECEWISE does not
        # apply to draft decodes) plus the between-runner-calls gap
        # (scheduler + rejection sampling).
        self._w8h_spec_ev = None
        self._w8h_spec_armed = False
        self._w8h_spec_valid = False
        self._w8h_spec_t0 = 0.0
        self._w8h_spec_host_pending = 0.0
        self.w8h_spec_host = 0.0
        self.w8h_spec_dev = 0.0
        self.w8h_spec_n = 0
        self._w8h_t_end = 0.0
        self.w8h_gap_sum = 0.0
        self.w8h_gap_n = 0
        self._w8h_failed = False
        # W8h-deep (IEXP_W8H_DEEP=1): per-engine-step host section profile.
        # One CSV-ish row per step appended to _deep_path: wrapper wall,
        # in-forward sections (drain/hist/pre-swap/remap/hot/cold/post),
        # qsa host, device spans from the drain below, the between-runner
        # gap, the propose bracket, and per-step deltas of the existing
        # t_* counters (covers the W8m prefill path too).  Passive: any
        # failure sticky-disables the dump, never the step.
        self.deep_on = _env_int("IEXP_W8H_DEEP", 0) > 0
        if self.deep_on:
            self.w8h_on = True
        self._deep_path = os.getenv("IEXP_W8H_DEEP_PATH",
                                    "/root/deep_telemetry.log")
        self._deep_row = None          # open (or closed-unwritten) row
        self._deep_gap_ms = 0.0
        self.d_sec: dict = {}          # section -> ns for the open row
        self.d_nlay = 0                # MoE layer calls this step
        self.d_lay_max_ns = 0
        # W8n-P1: cumulative routing-count accumulator for the heat-profile
        # sidecar.  Fed only from the W8e-2 boundary drain (the one usage
        # signal that fires for replays as well as eager forwards) and
        # dumped periodically so a profiling boot survives hard kills.
        self.heat_accum: np.ndarray | None = None
        self.heat_accum_out = os.getenv("IEXP_HEAT_ACCUM_OUT", "")
        self.heat_accum_every = _env_int("IEXP_HEAT_ACCUM_EVERY", 200)
        self.heat_accum_steps = 0

    def _load_heat(self) -> None:
        path = self.cfg.heat_path
        try:
            from safetensors import safe_open
            with safe_open(path, framework="np") as f:
                keys = list(f.keys())
                if _HEAT_KEY not in keys:
                    self.heat_note = f"key {_HEAT_KEY!r} absent ({keys[:4]})"
                    return
                counts = f.get_tensor(_HEAT_KEY)
            counts = np.asarray(counts, dtype=np.float64)
            if counts.ndim != 2:
                self.heat_note = f"rank-{counts.ndim} tensor"
                return
            self.heat = counts
            logger.info(
                "expert offload: heat profile %s -> %s, %d MoE layers x %d experts",
                path, counts.shape, counts.shape[0], counts.shape[1])
        except Exception as e:  # noqa: BLE001 - any miss degrades to identity heat
            self.heat_note = f"{type(e).__name__}: {e}"

    def heat_row(self, pos: int, num_experts: int) -> np.ndarray:
        """Routing counts for layer ``pos``; identity fallback when the
        profile is missing or shaped for another model.  Positions past the
        profile (e.g. the MTP draft layer's MoE) reuse the last row."""
        if self.heat is not None and self.heat.shape[1] == num_experts:
            return self.heat[min(pos, self.heat.shape[0] - 1)]
        if not self.warned_heat:
            self.warned_heat = True
            logger.warning(
                "expert offload: no usable heat profile (%s); ranking "
                "experts by id", self.heat_note or "not loaded")
        return np.arange(num_experts, dtype=np.float64)

    def note_created(self, layer: torch.nn.Module, num_experts: int,
                     per_expert_bytes: int) -> None:
        """Register a layer at create_weights time (creation order = MoE
        layer order) and finalize slot sizing on the first layer."""
        if self.slot_bytes == 0:
            self.slot_bytes = per_expert_bytes
            if self.slots <= 0:
                num_layers = (self.heat.shape[0] if self.heat is not None
                              else self.cfg.layers)
                budget = int(self.cfg.arena_gib * (1 << 30))
                self.slots = max(8, budget // (num_layers * per_expert_bytes))
            self.slots = min(self.slots, num_experts)
            self.pinned = max(0, min(self.cfg.pinned, self.slots - 2))
            # warning, not info: worker processes drop INFO from
            # vllm_gaudi loggers, and this line is the boot-time proof
            # that sizing resolved.
            logger.warning(
                "expert offload: %d slots/layer (%.2f GiB arena for %d "
                "layers), %d pinned, %d bytes/expert/layer",
                self.slots,
                self.slots * self.slot_bytes * self.cfg.layers / (1 << 30),
                self.cfg.layers, self.pinned, per_expert_bytes)
        layer._iexp_offload_pos = self.created
        self.created += 1

    def note_finished(self, rt: "ExpertLayerRuntime") -> None:
        self.runtimes.append(rt)
        self.finished += 1
        if self.finished == self.created:
            logger.warning(
                "expert offload: %d layers armed (%d slots each, %d "
                "pinned), host tier %.2f GiB%s",
                self.finished, rt.slots, rt.pinned_count,
                sum(r.host_bytes for r in self.runtimes) / (1 << 30),
                " [host rows NOT pinned]" if self.pin_failed else "")

    def note_swap(self, n: int) -> None:
        self.swaps += n

    def w8e2_boundary(self) -> None:
        """W8e-2: the between-engine-step tier-swap boundary.

        Drains each runtime's device usage histogram -- refreshed by the
        just-finished step, graph replays included -- and promotes the
        used-but-cold experts so the NEXT engine step finds them hot.
        The drain is single-sync (W8e-2b): all histograms are copied
        device-side into one flat staging buffer (48 x 2 KiB enqueued
        copies, no host round-trip) and then ONE blocking D2H lands the
        whole thing -- replacing 48 per-layer blocking copies whose fixed
        sync overhead dominated the boundary (each one waits on the
        stream behind the step's last replay).  That sync is stream-ordered
        behind the step's last replay, so it reads final values; the
        page-in copies and the loc refresh it issues are stream-ordered
        ahead of the next step's first replay.  This is the only legal
        swap point per the W8e-1 law (mid-step tier swaps change the
        compute path between the MTP draft and target, collapsing
        acceptance and splitting temperature-0 outputs); within a step
        the draft and target always see identical residency.  Every
        decision derives from histogram content plus numpy LRU state --
        never from wall-clock timing.
        """
        if not self.runtimes:
            return
        if self.w8e2_steps == 0:
            logger.warning(
                "expert offload: W8e-2 boundary first fire (%d runtimes)",
                len(self.runtimes))
        _t0 = time.perf_counter_ns()
        rts = [rt for rt in self.runtimes if rt.hist_dev is not None]
        if rts:
            total = sum(rt.num_experts + 1 for rt in rts)
            if self._drain_dev is None or self._drain_dev.numel() != total:
                self._drain_dev = torch.empty(
                    total, dtype=torch.int32,
                    device=rts[0].hist_dev.device)
            spans = []
            off = 0
            for rt in rts:
                n = rt.num_experts + 1
                self._drain_dev[off:off + n].copy_(rt.hist_dev)
                spans.append((off, n))
                off += n
            flat = self._drain_dev.to("cpu").numpy()  # the one sync
            if self.heat_accum is None and self.heat_accum_out:
                rows = max(rt.pos for rt in rts) + 1
                cols = max(rt.num_experts for rt in rts)
                self.heat_accum = np.zeros((rows, cols), dtype=np.int64)
                logger.warning(
                    "expert offload: heat accum on -> %s (%dx%d)",
                    self.heat_accum_out, rows, cols)
            for rt, (off, n) in zip(rts, spans):
                counts = flat[off:off + n]
                if self.heat_accum is not None and rt.pos < self.heat_accum.shape[0]:
                    # last-forward-per-step semantics: hist_dev is zeroed and
                    # re-scattered by each forward, so a layer hit by several
                    # forwards in one engine step keeps the final (target)
                    # forward's histogram -- fine for ranking, slightly
                    # undercounts draft-lane reuse.
                    self.heat_accum[rt.pos] += counts[:rt.num_experts]
                need = np.nonzero(counts[:rt.num_experts])[0]
                if need.size:
                    if self.cfg.w8b3 and rt.slot_expert_dev is not None:
                        # W8n-B3: the device LRU is the SOLE decode owner
                        # (the P2b dual-owner law: a boundary promote on
                        # top of the in-graph variable-n pre-swap is
                        # net-negative churn).  The boundary only refreshes
                        # the numpy mirrors from device truth so prefill's
                        # eager ladder walks real residency; no promote, no
                        # push-back (the device tables already are that
                        # truth the rebuild came from).
                        rt.loc = rt.loc_dev.to("cpu").numpy()
                        se = np.full(rt.slots, -1,
                                     dtype=rt.slot_expert.dtype)
                        _r = np.nonzero(rt.loc >= 1)[0]
                        se[rt.loc[_r]] = _r
                        rt.slot_expert = se
                        self.cold_experts += int((rt.loc[need] < 1).sum())
                    else:
                        # W8n-P2b: restore the between-step promote under
                        # P2 -- boot 53h proved the boundary is
                        # prefill-critical (TTFT +36-42% without it:
                        # per-layer tail page-ins run serialized inside
                        # the step, boundary promotions move the arena
                        # ahead-of-need across steps).  Safe now: the host
                        # FIRST pulls the device mirror (the device LRU
                        # owns decode residency), promotes on that truth,
                        # and pushes BOTH mirrors back -- loc_dev via
                        # _sync_loc inside _promote_need, slot_expert_dev
                        # here (the same reconciliation the prefill tail
                        # push-back does).
                        if self.cfg.w8p2 \
                                and rt.slot_expert_dev is not None:
                            global _W8P2B_LOGGED
                            if not _W8P2B_LOGGED:
                                _W8P2B_LOGGED = True
                                logger.warning(
                                    "expert offload: W8n-P2b boundary "
                                    "promote restored under P2 (pull+"
                                    "rebuild -> promote -> push both "
                                    "mirrors, swap=%d/layer)",
                                    self.cfg.w8e2_swap)
                            rt.loc = rt.loc_dev.to("cpu").numpy()
                            # rebuild the slot->expert inverse from the
                            # pulled table -- the device LRU reassigns
                            # slots during decode, so the stale numpy
                            # mirror must not be trusted (same
                            # reconciliation as the W8m entry).
                            se = np.full(rt.slots, -1,
                                         dtype=rt.slot_expert.dtype)
                            _r = np.nonzero(rt.loc >= 1)[0]
                            se[rt.loc[_r]] = _r
                            rt.slot_expert = se
                        self.cold_experts += int((rt.loc[need] < 1).sum())
                        rt._promote_need(need, self.cfg.w8e2_swap)
                        if self.cfg.w8p2 \
                                and rt.slot_expert_dev is not None:
                            rt.slot_expert_dev.copy_(
                                torch.from_numpy(rt.slot_expert))
            if self.heat_accum is not None:
                self.heat_accum_steps += 1
                if self.heat_accum_steps % self.heat_accum_every == 0:
                    self._dump_heat_accum()
        self.t_e2drain_ns += time.perf_counter_ns() - _t0
        self.w8e2_steps += 1

    def _dump_heat_accum(self) -> None:
        """W8n-P1: atomically write the cumulative routing-count sidecar
        (key matches _load_heat) so the next boot can pre-pin by measured
        traffic instead of id order."""
        if self.heat_accum is None:
            return
        try:
            from safetensors.numpy import save_file
            tmp = self.heat_accum_out + ".tmp"
            save_file({_HEAT_KEY: self.heat_accum}, tmp)
            os.replace(tmp, self.heat_accum_out)
            logger.warning(  # warning-level: workers drop INFO
                "expert offload: heat accum dumped steps=%d total=%d -> %s",
                self.heat_accum_steps, int(self.heat_accum.sum()),
                self.heat_accum_out)
        except Exception as e:  # noqa: BLE001 - profiling aid, never fatal
            logger.warning("expert offload: heat accum dump failed: %s", e)

    # -- W8h: decode-step device timeline (see _State.__init__) ---------

    def _w8h_disable_loud(self, exc=None) -> None:
        self._w8h_failed = True
        self.w8h_on = False
        logger.warning(
            "expert offload: W8h timeline sticky-disabled (%s)",
            repr(exc) if exc is not None else
            "XPU events unsupported/failed on this build")

    @staticmethod
    def _w8h_capturing() -> bool:
        # Boot-38 lesson: event records inside the XPU graph capture walk
        # raise, and the piecewise-compiled layer forwards (MoE entry/exit,
        # QSA op body) run with capture active.  In-graph components simply
        # cannot be host-bracketed -- skip them; the step span (recorded in
        # the execute_model wrapper, outside capture) still measures.
        try:
            return bool(torch.xpu.is_current_stream_capturing())
        except Exception:  # noqa: BLE001 - unknown API: assume eager
            return False

    def _w8h_pair(self, key):
        p = self._w8h_pairs.get(key)
        if p is None:
            p = (torch.xpu.Event(enable_timing=True),
                 torch.xpu.Event(enable_timing=True))
            self._w8h_pairs[key] = p
        return p

    def w8h_mark_a(self, key) -> None:
        if not self.w8h_on:
            return
        if self._w8h_capturing():
            # A capture walk inside this step means it is a compile step
            # (minutes long) -- drop the whole span, do not bucket it.
            self._w8h_step_armed = False
            self._w8h_span_valid = False
            return
        try:
            self._w8h_pair(key)[0].record()
            self._w8h_fresh.add(key)
        except Exception as e:  # noqa: BLE001 - telemetry must never kill
            self._w8h_disable_loud(e)

    def w8h_mark_b(self, key) -> None:
        if not self.w8h_on or key not in self._w8h_fresh:
            return
        try:
            self._w8h_pair(key)[1].record()
        except Exception as e:  # noqa: BLE001
            self._w8h_disable_loud(e)

    def w8h_note_tokens(self, n: int) -> None:
        if self.w8h_on and n > self._w8h_max_tok:
            self._w8h_max_tok = n

    def w8h_step_begin(self) -> None:
        """Drain the previous step's event pairs (the boundary sync above
        guarantees completion), then open the next step's span."""
        if not self.w8h_on:
            return
        try:
            self._w8h_drain()
            # cadence gap: runner-exit -> next runner-entry.  Contains the
            # scheduler + rejection sampling AND the MTP draft phase
            # (speculator.propose runs between the two runner calls).
            if self._w8h_t_end > 0.0:
                _gap = (time.perf_counter() - self._w8h_t_end) * 1e3
                self.w8h_gap_sum += _gap
                self.w8h_gap_n += 1
                self._w8h_t_end = 0.0
                self._deep_gap_ms = _gap
            if self.deep_on:
                try:
                    self._deep_close_open()
                except Exception as e:  # noqa: BLE001 - dump never kills
                    self.deep_on = False
                    logger.warning(
                        "expert offload: W8h-deep sticky-disabled (%s: %s)",
                        type(e).__name__, e)
            if self._w8h_capturing():
                return
            if self._w8h_step_ev is None:
                self._w8h_step_ev = (
                    torch.xpu.Event(enable_timing=True),
                    torch.xpu.Event(enable_timing=True))
            self._w8h_step_ev[0].record()
            self._w8h_step_armed = True
            self._w8h_t0 = time.perf_counter()
        except Exception as e:  # noqa: BLE001
            self._w8h_disable_loud(e)

    def w8h_step_end(self) -> None:
        if not self.w8h_on or self._w8h_step_ev is None:
            return
        if not self._w8h_step_armed:
            return
        if self._w8h_capturing():
            self._w8h_step_armed = False  # drop the half-open span
            self._w8h_span_valid = False
            self._w8h_host_pending = 0.0
            return
        try:
            self._w8h_step_ev[1].record()
            self._w8h_step_armed = False
            self._w8h_span_valid = True
            _now = time.perf_counter()
            self._w8h_host_pending = (_now - self._w8h_t0) * 1e3  # ms
            self._w8h_t_end = _now
            if self.deep_on:
                try:
                    self._deep_close()
                except Exception:  # noqa: BLE001 - dump never kills
                    self.deep_on = False
        except Exception as e:  # noqa: BLE001
            self._w8h_disable_loud(e)

    # -- W8h-deep: row assembly (see _State.__init__) ---------------------

    def _deep_close(self) -> None:
        """step_end: freeze the open row's host side (sections + counter
        deltas).  Device span, gap and propose land at the next begin."""
        row = self._deep_row
        if row is None:
            return
        snap = row["_snap"]
        row["host"] = self._w8h_host_pending
        row["nlay"] = self.d_nlay
        row["laymax"] = self.d_lay_max_ns / 1e6
        row["secs"] = {k: v / 1e6 for k, v in self.d_sec.items()}
        row["d2h"] = (self.t_d2h_ns - snap[0]) / 1e6
        row["hostc"] = (self.t_host_ns - snap[1]) / 1e6
        row["kern"] = (self.t_kernel_ns - snap[2]) / 1e6
        row["h2d"] = (self.t_h2d_ids_ns - snap[3]) / 1e6
        row["pg"] = (self.t_pagein_ns - snap[4]) / 1e6
        row["coldx"] = self.cold_experts - snap[5]
        row["swp"] = self.swaps - snap[6]
        row["ps"] = self.passes - snap[7]
        row["_closed"] = True

    def _deep_close_open(self) -> None:
        """step_begin: write the previous closed row (its device span just
        drained, the gap just measured), then open the next."""
        row = self._deep_row
        if row is not None and row.get("_closed"):
            dev = getattr(self, "_w8h_last_dev", None)
            if dev is not None:
                vals, ph, tok = dev
                row["ph"], row["tok"] = ph, tok
                row["dev"], row["qsa_d"], row["moe_d"] = \
                    vals[0], vals[1], vals[2]
            sp = getattr(self, "_w8h_last_spec", None)
            if sp is not None:
                row["proph"], row["propd"] = sp
            if "gap" not in row:
                row["gap"] = self._deep_gap_ms
            self._deep_write(row)
        self._deep_row = {
            "_snap": (self.t_d2h_ns, self.t_host_ns, self.t_kernel_ns,
                      self.t_h2d_ids_ns, self.t_pagein_ns,
                      self.cold_experts, self.swaps, self.passes),
        }
        self.d_sec = {}
        self.d_nlay = 0
        self.d_lay_max_ns = 0

    def _deep_write(self, row) -> None:
        s = row.get("secs", {})
        line = (
            "DEEP w=%d ph=%s tok=%s nlay=%s host=%.1f dev=%.1f laymax=%.2f | "
            "h: qsa=%.1f wrap=%.1f drain=%.1f hist=%.1f pre=%.1f "
            "remap=%.1f hot=%.1f cold=%.1f post=%.1f hres=%.1f | "
            "d: qsa=%.1f moe=%.1f | ctr: d2h=%.1f host=%.1f kern=%.1f "
            "h2d=%.1f pg=%.1f coldx=%s swp=%s ps=%s | gap=%.1f proph=%.1f "
            "propd=%.1f | v3: gemm=%.1f gtail=%.1f gemmx=%.1f rsync=%.1f "
            "esync=%.1f smap=%.1f" % (
                os.getpid() % 100, row.get("ph", "?"), row.get("tok", -1),
                row.get("nlay", 0),
                row.get("host", 0.0), row.get("dev", 0.0),
                row.get("laymax", 0.0),
                s.get("qsa", 0.0), s.get("wrap", 0.0), s.get("drain", 0.0),
                s.get("hist", 0.0), s.get("pre", 0.0), s.get("remap", 0.0),
                s.get("hot", 0.0), s.get("cold", 0.0), s.get("post", 0.0),
                row.get("host", 0.0)
                - s.get("qsa", 0.0) - s.get("wrap", 0.0),
                row.get("qsa_d", 0.0), row.get("moe_d", 0.0),
                row.get("d2h", 0.0), row.get("hostc", 0.0),
                row.get("kern", 0.0), row.get("h2d", 0.0),
                row.get("pg", 0.0), row.get("coldx", 0), row.get("swp", 0),
                row.get("ps", -1),
                row.get("gap", 0.0), row.get("proph", 0.0),
                row.get("propd", 0.0),
                s.get("gemm", 0.0), s.get("gtail", 0.0),
                s.get("gemmx", 0.0), s.get("rsync", 0.0),
                s.get("esync", 0.0), s.get("smap", 0.0))
        )
        with open(self._deep_path, "a") as fh:
            fh.write(line + "\n")

    def d_lay_done(self, t0_ns: int) -> None:
        """W8h-deep: close one MoE layer-call's wrapper wall (host)."""
        w = time.perf_counter_ns() - t0_ns
        self.d_sec["wrap"] = self.d_sec.get("wrap", 0) + w
        self.d_nlay += 1
        if w > self.d_lay_max_ns:
            self.d_lay_max_ns = w

    def w8h_spec_a(self) -> None:
        """Open the MTP draft-phase bracket (speculator.propose)."""
        if not self.w8h_on:
            return
        try:
            self._w8h_spec_drain()
            if self._w8h_capturing():
                return
            if self._w8h_spec_ev is None:
                self._w8h_spec_ev = (
                    torch.xpu.Event(enable_timing=True),
                    torch.xpu.Event(enable_timing=True))
            self._w8h_spec_ev[0].record()
            self._w8h_spec_armed = True
            self._w8h_spec_t0 = time.perf_counter()
        except Exception as e:  # noqa: BLE001
            self._w8h_disable_loud(e)

    def w8h_spec_b(self) -> None:
        if not self.w8h_on or not self._w8h_spec_armed:
            return
        if self._w8h_capturing():
            self._w8h_spec_armed = False  # capture walk: drop the span
            self._w8h_spec_valid = False
            self._w8h_spec_host_pending = 0.0
            return
        try:
            self._w8h_spec_ev[1].record()
            self._w8h_spec_armed = False
            self._w8h_spec_valid = True
            self._w8h_spec_host_pending = \
                (time.perf_counter() - self._w8h_spec_t0) * 1e3  # ms
        except Exception as e:  # noqa: BLE001
            self._w8h_disable_loud(e)

    def _w8h_spec_drain(self) -> None:
        host_ms = self._w8h_spec_host_pending
        self._w8h_spec_host_pending = 0.0
        if self._w8h_spec_ev is None or self._w8h_spec_armed \
                or not self._w8h_spec_valid:
            return
        self._w8h_spec_valid = False
        try:
            dt = float(self._w8h_spec_ev[0].elapsed_time(
                self._w8h_spec_ev[1]))
        except Exception as e:  # noqa: BLE001
            self._w8h_disable_loud(e)
            return
        if dt != dt or dt < 0.0:
            return
        self.w8h_spec_dev += dt
        self.w8h_spec_host += host_ms
        self.w8h_spec_n += 1
        self._w8h_last_spec = (host_ms, dt)   # W8h-deep

    def _w8h_drain(self) -> None:
        host_ms = self._w8h_host_pending
        self._w8h_host_pending = 0.0
        if self._w8h_step_ev is None or self._w8h_step_armed \
                or not self._w8h_span_valid:
            return
        self._w8h_span_valid = False
        try:
            span = float(self._w8h_step_ev[0].elapsed_time(
                self._w8h_step_ev[1]))
        except Exception as e:  # noqa: BLE001
            self._w8h_disable_loud(e)
            return
        qsa = 0.0
        moe = 0.0
        n_moe_marks = sum(1 for k in self._w8h_fresh if k[0] == "moe")
        # Only pairs whose a-side recorded THIS step (fresh) contribute;
        # stale eager pairs from earlier steps must not leak into this
        # bucket, and capture-skipped in-graph pairs stay simply absent.
        for key in self._w8h_fresh:
            a, b = self._w8h_pairs[key]
            try:
                dt = float(a.elapsed_time(b))
            except Exception:  # noqa: BLE001 - half-recorded: skip
                continue
            if dt != dt or dt < 0.0:  # NaN/negative: unset pair, skip
                continue
            if key[0] == "qsa":
                qsa += dt
            elif key[0] == "moe":
                moe += dt
        self._w8h_fresh.clear()
        if span != span or span < 0.0:
            self._w8h_max_tok = 0
            return
        arr = self.w8h_dec if self._w8h_max_tok <= 64 else self.w8h_pre
        vals = (span, qsa, moe, max(0.0, span - qsa - moe))
        arr[0] += vals[0]
        arr[1] += vals[1]
        arr[2] += vals[2]
        arr[3] += vals[3]
        if arr is self.w8h_dec:
            self.w8h_dec_n += 1
            # verify vs draft split: fresh MoE marks were counted before
            # the clear above (see n_moe_marks)
            sub = self.w8h_dec_v if n_moe_marks >= 8 else self.w8h_dec_d
            sub[0] += vals[0]
            sub[1] += vals[1]
            sub[2] += vals[2]
            sub[3] += vals[3]
            if sub is self.w8h_dec_v:
                self.w8h_dec_vn += 1
                self.w8h_dec_vh += host_ms
            else:
                self.w8h_dec_dn += 1
                self.w8h_dec_dh += host_ms
        else:
            self.w8h_pre_n += 1
        self._w8h_last_dev = (          # W8h-deep: for the closing row
            vals, "D" if arr is self.w8h_dec else "P", self._w8h_max_tok)
        self._w8h_max_tok = 0

    def maybe_telemetry(self) -> None:
        steps = self.cfg.telem_steps
        if steps <= 0 or not self.runtimes:
            return
        if self.calls % (steps * len(self.runtimes)) != 0:
            return
        hit = self.pairs - self.swaps if self.pairs else 0
        # Per-forward view: counters are summed over `calls` layer-calls;
        # a forward is len(runtimes) of them. This is the budget table that
        # says which component to fix next (compare ms/fwd against TPOT).
        fw = max(1, self.calls // max(1, len(self.runtimes)))
        lc = max(1, self.calls)
        ms = lambda ns, div: ns / 1e6 / div  # noqa: E731
        logger.warning(
            "IEXP_OFFLOAD_COUNTERS fw=%d calls=%d w8b=%d pairs=%d cold=%d "
            "pg_in=%d pg_mib=%.1f hit=%.4f passes=%d multipass=%d e2=%d | "
            "ms/fwd: total=%.1f d2h=%.1f host=%.1f kern=%.1f h2d_ids=%.1f "
            "pg=%.1f | ms/layer: d2h=%.3f host=%.3f kern=%.3f | "
            "e2drain=%.2f ms/step | w8m: calls=%d tail=%d",
            fw, self.calls, self.w8b_calls, self.pairs, self.cold_experts,
            self.swaps, self.pagein_bytes / 2**20,
            hit / self.pairs if self.pairs else 0.0,
            self.passes, self.multipass_calls, self.w8e2_steps,
            ms(self.t_total_ns, fw), ms(self.t_d2h_ns, fw),
            ms(self.t_host_ns, fw), ms(self.t_kernel_ns, fw),
            ms(self.t_h2d_ids_ns, fw), ms(self.t_pagein_ns, fw),
            ms(self.t_d2h_ns, lc), ms(self.t_host_ns, lc),
            ms(self.t_kernel_ns, lc),
            ms(self.t_e2drain_ns, max(1, self.w8e2_steps)),
            self.w8m_calls, self.w8m_tail)
        if self.w8h_on and (self.w8h_dec_n or self.w8h_pre_n):
            d = self.w8h_dec_n or 1
            p = self.w8h_pre_n or 1
            vn = self.w8h_dec_vn or 1
            dn = self.w8h_dec_dn or 1
            sn = self.w8h_spec_n or 1
            # MTP: one draft execute_model + one verify per engine step.
            # The v/d split is by fresh MoE marks (verify touches all 48
            # layers, the draft head ~none).  qsa/moe read 0.0 inside a
            # span when those forwards ran in-graph (capture-skipped).
            # vh/dh = host wall of the same spans: host ~= span means
            # host-paced (launch bubbles), host << span device-bound.
            logger.warning(
                "IEXP_W8H_TIMELINE dec[step qsa moe oth]="
                "%.1f/%.1f/%.1f/%.1f ms/step (n=%d) "
                "v=%.1f/%.1f/%.1f/%.1f (n=%d, host=%.1f) "
                "d=%.1f/%.1f/%.1f/%.1f (n=%d, host=%.1f) | pre[...]= "
                "%.1f/%.1f/%.1f/%.1f ms/step (n=%d) | "
                "spec draft host/dev=%.1f/%.1f (n=%d) gap=%.1f",
                *[v / d for v in self.w8h_dec], self.w8h_dec_n,
                *[v / vn for v in self.w8h_dec_v], self.w8h_dec_vn,
                self.w8h_dec_vh / vn,
                *[v / dn for v in self.w8h_dec_d], self.w8h_dec_dn,
                self.w8h_dec_dh / dn,
                *[v / p for v in self.w8h_pre], self.w8h_pre_n,
                self.w8h_spec_host / sn, self.w8h_spec_dev / sn,
                self.w8h_spec_n,
                self.w8h_gap_sum / max(1, self.w8h_gap_n))


_STATE: _State | None = None

# One-shot capture of the exact kernel inputs/outputs at a chosen batch
# size (RADIANCE_EO_DUMP=1): per layer in RADIANCE_EO_DUMP_LAYERS (csv,
# default "0,3"), the first forward whose token count matches
# RADIANCE_EO_DUMP_NT (default 5, the France prefill) saves x,
# topk_weights/ids, slot-remapped pass_ids, the kernel pass_out, and the
# arena bytes of up to RADIANCE_EO_DUMP_MAX_SLOTS used slots (default 4)
# -- enough to verify host-tier->arena fidelity and to replay the kernel
# math offline against ground-truth inputs.
_EO_DUMP = os.getenv("RADIANCE_EO_DUMP", "0") == "1"
_EO_DUMP_NT = int(os.getenv("RADIANCE_EO_DUMP_NT", "5"))
_EO_DUMP_DIR = os.getenv("RADIANCE_EO_DUMP_DIR", "/tmp/radiance_eo")
_EO_DUMP_LAYERS = {
    int(v) for v in os.getenv("RADIANCE_EO_DUMP_LAYERS", "0,3").split(",")
    if v.strip() != ""
}
_EO_DUMP_MAX_SLOTS = int(os.getenv("RADIANCE_EO_DUMP_MAX_SLOTS", "4"))

# W8c-1: once-per-engine-step heat drain.  Each layer still stashes its ids
# (async pinned D2H) at its own forward, but the previous step's stashes are
# consumed by a single cache -- the lowest-pos one to run -- at the first MoE
# forward of the step.  One blocking event wait per step instead of one per
# layer (48 per-step syncs serialized the W8b forward; the R9700 runtime
# drains entirely on device).  IEXP_W8B_DRAIN0=0 restores the per-layer
# drain as an A/B knob.
_DRAIN0 = _env_int("IEXP_W8B_DRAIN0", 1) == 1
_STASHED: list = []  # caches with a pending heat event, in stash order
_DRAINER: Any = None  # elected lowest-pos cache; None re-elects


def _drain_all(cache: Any) -> None:
    """Consume every pending stash (previous engine step's ids) when the
    elected drainer runs; other caches return immediately."""
    global _DRAINER
    if _DRAINER is None or cache.pos < getattr(_DRAINER, "pos", 1 << 30):
        _DRAINER = cache
    if cache is not _DRAINER:
        return
    while _STASHED:
        _STASHED.pop()._step_heat()


def _unelect(cache: Any) -> None:
    """Drop a failed drainer so the next forward re-elects a live one."""
    global _DRAINER
    if _DRAINER is cache:
        _DRAINER = None


def state() -> _State:
    global _STATE
    if _STATE is None:
        _STATE = _State(_Config())
    return _STATE


# -- create_weights (stock shapes, CPU device) ---------------------------

def create_weights_offload(
    quant_method: Any,
    layer: torch.nn.Module,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    params_dtype: torch.dtype,
    **extra_weight_attrs: Any,
) -> None:
    """Stock ``CompressedTensorsW4A4Mxfp4MoEMethod.create_weights`` shape
    for shape and loader attributes, but the four packed expert parameters
    are created on CPU so model construction stays off the XPU budget."""
    from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
    from vllm.model_executor.utils import set_weight_attrs

    layer.num_experts = num_experts
    layer.params_dtype = params_dtype
    shards = quant_method.moe.w13_num_shards
    group = quant_method.group_size

    def make(name: str, shape: tuple[int, ...], attrs: dict) -> torch.nn.Parameter:
        param = torch.nn.Parameter(
            torch.empty(*shape, dtype=torch.uint8, device="cpu"),
            requires_grad=False,
        )
        layer.register_parameter(name, param)
        set_weight_attrs(param, attrs)
        return param

    w13 = make("w13_weight_packed",
               (num_experts, shards * intermediate_size_per_partition,
                hidden_size // 2), extra_weight_attrs)
    w2 = make("w2_weight_packed",
              (num_experts, hidden_size,
               intermediate_size_per_partition // 2), extra_weight_attrs)
    # Stock mutates the attrs dict before creating the scale params, so
    # both scales carry the GROUP quant_method.
    scale_attrs = dict(extra_weight_attrs)
    scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value
    w13_scale = make("w13_weight_scale",
                     (num_experts, shards * intermediate_size_per_partition,
                      hidden_size // group), scale_attrs)
    w2_scale = make("w2_weight_scale",
                    (num_experts, hidden_size,
                     intermediate_size_per_partition // group), scale_attrs)

    per_expert_bytes = (w13.numel() + w2.numel() + w13_scale.numel()
                        + w2_scale.numel()) // num_experts
    state().note_created(layer, num_experts, per_expert_bytes)


# -- process_weights_after_loading ---------------------------------------

def process_weights_after_loading_offload(quant_method: Any,
                                          layer: torch.nn.Module) -> None:
    """Swap the loaded CPU parameters for the host tier + device arena,
    then run the stock kernel-building tail of
    ``CompressedTensorsW4A4Mxfp4MoEMethod.process_weights_after_loading``
    (which the arena rebinding replaces: the stock rename is unnecessary
    and the XPU branch is a no-op)."""
    st = state()
    rt = ExpertLayerRuntime(layer, getattr(layer, "_iexp_offload_pos", 0))
    rt.finish_load(layer)
    layer._iexp_runtime = rt
    st.note_finished(rt)

    quant_method.moe_quant_config = quant_method.get_fused_moe_quant_config(layer)
    if quant_method.moe_quant_config is not None:
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            make_mxfp4_moe_kernel,
        )
        quant_method.moe_kernel = make_mxfp4_moe_kernel(
            moe_quant_config=quant_method.moe_quant_config,
            moe_config=quant_method.moe,
            experts_cls=quant_method.experts_cls,
            mxfp4_backend=quant_method.mxfp4_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        quant_method.moe_kernel.fused_experts.process_weights_after_loading(layer)


# -- apply ----------------------------------------------------------------

def apply_offload(
    quant_method: Any,
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_experts: Any,
    shared_experts_input: torch.Tensor | None,
) -> torch.Tensor:
    return layer._iexp_runtime.forward(
        quant_method, layer, x, topk_weights, topk_ids,
        shared_experts, shared_experts_input)


class ExpertLayerRuntime:
    """Per-layer host tier, device arena, and LRU tables."""

    # host_rows and arena are keyed by these short names.
    SLABS = ("w13", "s13", "w2", "s2")
    _PARAM_NAMES = {
        "w13": "w13_weight_packed",
        "s13": "w13_weight_scale",
        "w2": "w2_weight_packed",
        "s2": "w2_weight_scale",
    }
    _REBOUND = {
        "w13": "w13_weight",
        "s13": "w13_weight_scale",
        "w2": "w2_weight",
        "s2": "w2_weight_scale",
    }

    def __init__(self, layer: torch.nn.Module, pos: int) -> None:
        st = state()
        self.pos = pos
        self.num_experts = int(layer.num_experts)
        self.slots = st.slots
        self.pinned_count = st.pinned
        self.host_rows: dict[str, torch.Tensor] = {}
        self.arena: dict[str, torch.Tensor] = {}
        self.host_bytes = 0
        # Slot layout: 0 = zero slot, 1..P = pinned heat residents,
        # P+1..S-1 = LRU pool.
        self.loc = np.full(self.num_experts, -1, dtype=np.int32)
        self.slot_expert = np.full(self.slots, -1, dtype=np.int32)
        self.stamp = np.zeros(self.slots, dtype=np.int64)
        self.pinned_mask = np.zeros(self.slots, dtype=bool)
        self.step = 0
        self.pool: np.ndarray | None = None
        self.per_expert_bytes = 0
        # W8b: cold singleton over XPU views of the pinned host rows, the
        # device loc mirror, and the stale-heat D2H machinery.
        self.cold_impl: Any = None
        self.loc_pin: torch.Tensor | None = None
        self.loc_dev: torch.Tensor | None = None
        self.heat_buf: torch.Tensor | None = None
        self.heat_n = 0
        self.heat_ev: Any = None
        # W8c-4a: all-device LRU state so promotions keep running during
        # XPU-graph replay (frozen-residency fix).  None until finish_load
        # arms them under IEXP_W8C4=1.
        self.host_view: dict[str, torch.Tensor] | None = None
        self.stamp_dev: torch.Tensor | None = None
        self.pinned_guard: torch.Tensor | None = None
        self.misscnt: torch.Tensor | None = None
        self.used_mask: torch.Tensor | None = None
        self.tick_dev: torch.Tensor | None = None
        self.slot_expert_dev: torch.Tensor | None = None
        # W8e-2: per-step usage histogram (E+1 int32 bins; bin E is the
        # trash bin for invalid pairs). Allocated in finish_load, outside
        # any capture, so the zero_/scatter_add_ recorded in _forward_w8b
        # write a stable address on every eager call and graph replay;
        # drained by _State.w8e2_boundary between engine steps.
        self.hist_dev: torch.Tensor | None = None
        # W8n-B3: per-slab row element counts for the swap kernel launch
        # (all four slabs are uint8, so elements == bytes).  None until
        # the first _lru_step_device call resolves them from the arena.
        self._b3_rows: dict | None = None
        # W12: per-layer fused planner state (vllm_gaudi.xpu.w12_lru).
        # None until finish_load arms it under IEXP_W12=1.
        self.w12_state: Any = None
        self.w12_kmax = 0
        # W12b: per-layer fork/join events over the shared swap stream.
        # None unless armed under IEXP_W12_STREAM=1 at load time.
        self.w12_swap: Any = None

    # -- load -----------------------------------------------------------

    def finish_load(self, layer: torch.nn.Module) -> None:
        """Convert the CPU loader parameters into pinned host rows plus a
        filled device arena, and rebind the layer's expert weights to the
        arena."""
        st = state()
        device = torch.device("xpu")
        # W8b layout: E + 1 rows, row 0 an exact zero row (cold pairs of the
        # two-pass decode route there), experts at +1.  W8a's page-in indexes
        # the same +1 offset, so both paths share one host tier.
        rows: dict[str, torch.Tensor] = {}
        for slab, param_name in self._PARAM_NAMES.items():
            t = getattr(layer, param_name).data
            if t.device.type != "cpu":
                # device_loading_context may have staged the loaded rows on
                # the XPU around this call (see the requires_device_loading
                # override in patches.py); pull them back so the host tier
                # really lives on the host.
                t = t.to("cpu")
            shape = (self.num_experts + 1, *t.shape[1:])
            try:
                host = torch.zeros(*shape, dtype=t.dtype, pin_memory=True)
            except Exception as e:  # noqa: BLE001 - degrade to pageable rows
                if not st.pin_failed:
                    st.pin_failed = True
                    logger.warning(
                        "expert offload: pin_memory on the host rows failed "
                        "(%s: %s); page-ins fall back to pageable copies and "
                        "W8b stays off", type(e).__name__, e)
                host = torch.zeros(*shape, dtype=t.dtype)
            host[1:].copy_(t)
            rows[slab] = host
            self.host_bytes += host.numel() * host.element_size()
            if param_name.endswith("_packed"):
                delattr(layer, param_name)
        self.host_rows = rows

        for slab in self.SLABS:
            src = rows[slab]
            self.arena[slab] = torch.empty(
                (self.slots, *src.shape[1:]), dtype=src.dtype, device=device)
        self.per_expert_bytes = sum(
            int(self.arena[slab][0].numel())
            * self.arena[slab].element_size() for slab in self.SLABS)

        counts = st.heat_row(self.pos, self.num_experts)
        ranked = np.lexsort((np.arange(self.num_experts), -counts))
        p = self.pinned_count
        pinned_ids = ranked[:p]
        warm_ids = ranked[p:p + (self.slots - 1 - p)]
        # Slot 0 stays an exact-zero slot: pairs outside the active pass
        # are routed here and contribute zeros to the gather.
        for slab in self.SLABS:
            self.arena[slab][0].zero_()
            for slot, e in enumerate(pinned_ids, start=1):
                self.arena[slab][slot].copy_(rows[slab][e + 1],
                                             non_blocking=True)
            for i, e in enumerate(warm_ids):
                self.arena[slab][p + 1 + i].copy_(rows[slab][e + 1],
                                                  non_blocking=True)
        for slot, e in enumerate(pinned_ids, start=1):
            self.loc[e] = slot
            self.slot_expert[slot] = e
            self.pinned_mask[slot] = True
        for i, e in enumerate(warm_ids):
            self.loc[e] = p + 1 + i
            self.slot_expert[p + 1 + i] = e
        self.pool = np.arange(p + 1, self.slots)
        # Device mirror of loc for the W8b gather remap (2 KiB H2D refresh
        # on promotion; pinned staging so the refresh can stay non-blocking).
        try:
            self.loc_pin = torch.empty(self.num_experts, dtype=torch.int32,
                                       pin_memory=True)
        except Exception:  # noqa: BLE001 - pageable mirror still works
            self.loc_pin = torch.empty(self.num_experts, dtype=torch.int32)
        self.loc_pin.copy_(torch.from_numpy(self.loc))
        self.loc_dev = self.loc_pin.to(device, non_blocking=True)
        if st.cfg.w8e2:
            # Allocated here (load time, pre-capture) rather than lazily in
            # _forward_w8b so the histogram never lives in a capture pool.
            self.hist_dev = torch.zeros(
                self.num_experts + 1, dtype=torch.int32, device=device)

        if st.cfg.w8c4 or st.cfg.w8p2 or st.cfg.w8b3:
            # W8c-4a device LRU state (see _lru_step_device).  Stamps seed
            # inverse to slot order so the first evictions hit the cold end
            # of the armed warm set; the guard blocks slot 0 (the exact-zero
            # row) and the pinned head forever.
            self.stamp_dev = torch.arange(self.slots, dtype=torch.int64,
                                          device=device)
            self.pinned_guard = torch.zeros(self.slots, dtype=torch.int64,
                                            device=device)
            self.pinned_guard[:self.pinned_count + 1] = _LRU_GUARD_BIG
            self.misscnt = torch.zeros(self.num_experts,
                                       dtype=torch.int32, device=device)
            self.used_mask = torch.zeros(self.slots, dtype=torch.int32,
                                         device=device)
            self.tick_dev = torch.zeros(1, dtype=torch.int64, device=device)
            # Device mirror of the slot->expert inverse, so evictions can
            # clear the evicted experts' loc entries on device (without
            # it, an evicted expert's stale loc would point at a slot that
            # now holds another expert's weights -- silent corruption
            # whenever a victim slot holds a live expert).
            self.slot_expert_dev = torch.from_numpy(
                self.slot_expert.copy()).to(device, torch.int64)

        if st.cfg.w12:
            # W12 arm: planner buffers seeded from the load-time heat
            # layout (stamped arange so the cold end of the armed warm set
            # evicts first, same law as the W8c-4a seeding above).  The
            # planner's loc is REBOUND onto the live loc_dev -- one master
            # table, mutated in place by the plan kernel and read by the
            # W8b gather.  slot_expert_dev is likewise rebound to the
            # planner's int32 inverse so the prefill reconciliation sites
            # (W8m consume, entry resync, tail push) keep it consistent
            # after host-paced page-ins; slot_stamp is deliberately NOT
            # reconciled (stamp skew only shifts victim order, never
            # correctness -- the tail-push law above).
            from vllm_gaudi.xpu import w12_lru as _w12_mod
            self.w12_state = _w12_mod.W12LayerState(
                self.num_experts, self.slots, self.pinned_count, device)
            self.w12_state.seed(
                torch.from_numpy(self.loc.copy()),
                torch.from_numpy(self.slot_expert.copy()))
            self.w12_state.loc = self.loc_dev
            self.w12_kmax = _w12_mod.K_MAX
            self.slot_expert_dev = self.w12_state.slot_expert
            if st.cfg.w12_stream:
                # Armed here (load time, pre-capture) so neither the shared
                # stream nor the events first appear inside a capture.
                try:
                    self.w12_swap = _w12_mod.SwapLane()
                except Exception as e:  # noqa: BLE001 - degrade to serial
                    logger.warning(
                        "expert offload: W12b side stream unavailable "
                        "(%s: %s); swaps stay on the capture stream",
                        type(e).__name__, e)

        for slab, attr in self._REBOUND.items():
            setattr(layer, attr, torch.nn.Parameter(
                self.arena[slab], requires_grad=False))

    # -- forward --------------------------------------------------------

    def forward(
        self,
        quant_method: Any,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        st = state()
        st.calls += 1
        self.step += 1
        _dt0 = time.perf_counter_ns() if st.deep_on else 0
        _t0 = time.perf_counter_ns()
        capturing = hasattr(torch.xpu, "is_current_stream_capturing") \
            and torch.xpu.is_current_stream_capturing()
        if st.w8h_on and not capturing:
            st.w8h_note_tokens(int(x.shape[0]))
            st.w8h_mark_a(("moe", self.pos))
        elif st.w8h_on:
            # capture walk: drop this (compile) step's span, keep dummy
            # shapes out of the bucketing counter
            st._w8h_step_armed = False
            st._w8h_span_valid = False

        fe = getattr(quant_method.moe_kernel, "fused_experts", None)
        if fe is not None and getattr(fe, "fused_moe_impl", None) is None:
            self._prime_singleton(quant_method, layer, topk_ids)

        if st.cfg.w8b and not st.w8b_failed and (
                capturing or int(x.shape[0]) <= st.cfg.w8b_tmax):
            # W8b decode path: zero D2H per layer, cold GEMM reads pinned
            # host rows in place.  Cold singleton is built lazily; any
            # build failure is sticky and this rank falls back to W8a.
            # Under XPU graph capture (W8c-2) the pure-device op chain
            # records; host bookkeeping is skipped and the arena residency
            # freezes at capture -- correct, because cold pairs stay
            # readable through the zero-copy host tier every replay.
            # The tmax gate is an eager-throughput choice (prefill stays
            # on W8a); under capture the W8a page-in cannot run at all, so
            # every captured shape records the W8b chain.  Capture sizes
            # above tmax (272..512) build W8b graphs replay never reaches
            # at max_num_seqs=64 x (k+1)=4 tokens -- they exist only so
            # the capture walk (largest size first) stays recordable.
            if self.cold_impl is None and not st.pin_failed and not capturing:
                self._try_build_cold(quant_method, layer, topk_ids)
            if self.cold_impl is not None:
                try:
                    out = self._forward_w8b(
                        quant_method, layer, x, topk_weights, topk_ids,
                        shared_experts, shared_experts_input)
                    st.w8h_mark_b(("moe", self.pos))
                    st.t_total_ns += time.perf_counter_ns() - _t0
                    st.maybe_telemetry()
                    if _dt0:
                        st.d_lay_done(_dt0)
                    return out
                except Exception as e:  # noqa: BLE001 - sticky W8a fallback
                    st.w8b_failed = True
                    _unelect(self)  # re-elect: this cache stops running
                    try:  # noqa: SIM105 - worker log routing ate this once
                        import traceback as _tb
                        with open("/tmp/w8b_fail.txt", "a") as _fh:
                            _fh.write(f"pos={self.pos} tokens="
                                      f"{int(x.shape[0])}\n"
                                      + _tb.format_exc() + "\n")
                    except Exception:  # noqa: BLE001
                        pass
                    logger.warning(
                        "expert offload: W8b forward failed (%s: %s); this "
                        "rank falls back to the W8a page-in path",
                        type(e).__name__, e)
                    # fall through to the W8a path below for this call

        if capturing:
            # W8a page-in cannot be captured (synchronous D2H every layer);
            # reaching here under capture means W8b was not armed on this
            # rank, so fail the capture loudly instead of corrupting it.
            raise RuntimeError(
                "expert offload: XPU graph capture reached the MoE path "
                f"with no armed W8b (pos={self.pos} tokens={int(x.shape[0])}"
                f" tmax={st.cfg.w8b_tmax} w8b_failed={st.w8b_failed}"
                f" pin_failed={st.pin_failed} cold="
                f"{'built' if self.cold_impl is not None else 'missing'});"
                " the W8a page-in path cannot be captured -- run the eager "
                "warmup first, or boot with IEXP_W8B=1 and "
                "IEXP_W8B_GRAPH=1")

        if self.w12_swap is not None and not capturing:
            # W12b: join any in-flight side-stream swap before the eager
            # arena-reading paths below (W8m pass 1, the W8a page-in
            # ladder) touch this layer's slab.  loc_dev already marks the
            # planner's promotes resident, so reading ahead of the swap
            # would see half-written rows; the wait is free once the swap
            # has landed (the common steady state).
            torch.xpu.current_stream().wait_event(self.w12_swap.join)

        if (st.cfg.w8m and self.loc_dev is not None
                and not getattr(self, "_w8m_failed", False)):
            # W8m v2: overlapped eager path.  Pass 1 launches immediately
            # with a device-side remap -- every resident pair rides
            # loc_dev (slot 0 is the exact-zero row, so cold pairs drop
            # out of this pass exactly like non-member pairs in the
            # legacy masked passes) -- while the topk_ids D2H and the loc
            # mirror refresh run async into pinned buffers beside it, so
            # the single blocking sync waits only for the router with the
            # device busy on pass 1 underneath (the legacy ladder synced
            # BEFORE launching anything: ~50 ms/layer of lockstep at
            # prefill with the device idle through the host segment).
            # Cold experts (257 slots cover the heat-ranked top of 512;
            # ~1-2% of pairs) then page in and run tail passes with the
            # legacy member semantics.  Failures before the first apply
            # sticky-fall back to the untouched legacy ladder below;
            # after it, they propagate (a launched GEMM cannot be
            # un-run -- double-apply must stay impossible).
            try:
                flat = topk_ids.detach().reshape(-1)
                if (getattr(self, "_w8m_pin", None) is None
                        or self._w8m_pin.numel() < flat.numel()
                        or self._w8m_pin.dtype != flat.dtype):
                    self._w8m_pin = torch.empty(
                        max(int(flat.numel()), 64), dtype=flat.dtype,
                        pin_memory=True)
                if getattr(self, "_w8m_ev", None) is None:
                    self._w8m_ev = torch.xpu.Event()
                    self._w8m_loc_ev = torch.xpu.Event()
                self._w8m_pin[:flat.numel()].copy_(flat, non_blocking=True)
                self._w8m_ev.record()
                # loc mirror refresh rides the same window (W8c-4a keeps
                # loc_dev master across decode replays; the numpy tables
                # below must reflect post-replay residency).
                self.loc_pin.copy_(self.loc_dev, non_blocking=True)
                self._w8m_loc_ev.record()
                it = topk_ids if topk_ids.dtype == torch.int64 \
                    else topk_ids.to(torch.int64)
                vm = (it >= 0) & (it < self.num_experts)
                safe = torch.where(vm, it, torch.zeros_like(it))
                g = torch.gather(self.loc_dev, 0, safe.reshape(-1)) \
                    .view(topk_ids.shape)
                pass1_ids = torch.where(vm & (g > 0), g,
                                        torch.zeros_like(g)) \
                    .to(topk_ids.dtype)
            except Exception as e:  # noqa: BLE001 - nothing launched yet
                self._w8m_failed = True
                logger.warning(
                    "expert offload: W8m overlapped path failed (%s: %s); "
                    "layer %d sticky-falls back to the W8a ladder",
                    type(e).__name__, e, self.pos)
                # fall through to the legacy ladder (safe: no apply ran)
            else:
                _dg = 1 if st.deep_on else 0   # W8n-B3-2v3 probe
                if _dg:
                    # a-event executes when the stream reaches this layer's
                    # MoE section (after the previous layer's tails); the
                    # b-event lands after this layer's tail loop.
                    self._gemm_mark_a()
                _t1 = time.perf_counter_ns()
                acc = quant_method.moe_kernel.apply(
                    x,
                    layer.w13_weight,
                    layer.w2_weight,
                    topk_weights,
                    pass1_ids,
                    activation=layer.activation,
                    global_num_experts=layer.global_num_experts,
                    expert_map=layer.expert_map,
                    apply_router_weight_on_input=(
                        layer.apply_router_weight_on_input),
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )
                st.t_kernel_ns += time.perf_counter_ns() - _t1
                st.passes += 1
                st.w8m_calls += 1
                if not st.w8m_logged:
                    st.w8m_logged = True
                    logger.warning(
                        "expert offload: W8m overlapped eager path active "
                        "(slots=%d num_experts=%d)", self.slots,
                        self.num_experts)
                # the one blocking sync of this path: waits the router
                # and the two tiny copies -- NOT pass 1.
                _t1 = time.perf_counter_ns()
                self._w8m_ev.synchronize()
                self._w8m_loc_ev.synchronize()
                st.t_d2h_ns += time.perf_counter_ns() - _t1
                if _dg:
                    # prev layer's pair is complete here (its b-event sat
                    # after its tails, which precede this D2H in-stream).
                    self._gemm_harvest()
                ids_cpu = self._w8m_pin[:flat.numel()].numpy()
                valid = (ids_cpu >= 0) & (ids_cpu < self.num_experts)
                ids_v = ids_cpu[valid]
                st.pairs += int(ids_v.size)
                _drs = time.perf_counter_ns() if _dg else 0
                if st.cfg.w8c4 or st.cfg.w8p2 or st.cfg.w8b3 \
                        or st.cfg.w12:
                    # consume the refreshed loc mirror (loc_dev -> pinned
                    # above) and rebuild the slot->expert inverse the
                    # page-in logic walks.  W8n-B3-2v3: the device push of
                    # the rebuilt inverse is DEFERRED to the tail push below
                    # -- nothing on this rank reads slot_expert_dev before
                    # then, and a blocking pageable H2D here would sit
                    # behind pass 1 in-stream, serializing the host behind
                    # the pass-1 GEMM and defeating the whole overlap
                    # design (v3b probe: 2.2-5.5 s/step of host wall hid
                    # exactly here on the slow rank).
                    self.loc = self.loc_pin.numpy().copy()
                    se = np.full(self.slots, -1, dtype=np.int32)
                    _r = np.nonzero(self.loc >= 1)[0]
                    se[self.loc[_r]] = _r
                    self.slot_expert = se
                if _drs:
                    # W8n-B3-2v3 probe: loc mirror consume + inverse rebuild
                    st.d_sec["rsync"] = st.d_sec.get("rsync", 0) \
                        + time.perf_counter_ns() - _drs
                _t2 = time.perf_counter_ns()
                need = np.unique(ids_v) if ids_v.size \
                    else ids_v.astype(np.int64)
                cold = need[self.loc[need] < 1] if need.size else need
                st.cold_experts += int(cold.size)
                st.t_host_ns += time.perf_counter_ns() - _t2
                # stamp hot usage (LRU ages; victims for tail page-ins)
                if ids_v.size:
                    hot = ids_v[self.loc[ids_v] >= 1]
                    if hot.size:
                        self.stamp[self.loc[np.unique(hot)]] = self.step
                if cold.size:
                    if _dg:
                        self._gemm_ta.record()
                        self._gemm_t = True
                    cap = self.slots - 1 - self.pinned_count
                    chunks = [cold[i:i + cap]
                              for i in range(0, cold.size, cap)]
                    if len(chunks) > 1:
                        st.multipass_calls += 1
                    st.w8m_tail += 1
                    acc = acc.to(torch.float32)
                    for chunk in chunks:
                        self._ensure_resident(chunk)
                        member = np.zeros(self.num_experts, dtype=bool)
                        member[chunk] = True
                        if ids_v.size:
                            used = ids_v[member[ids_v]]
                            if used.size:
                                self.stamp[
                                    self.loc[np.unique(used)]] = self.step
                        slots_full = np.zeros(ids_cpu.size, dtype=np.int32)
                        if ids_v.size:
                            slots_full[valid] = np.where(
                                member[ids_v] & (self.loc[ids_v] >= 0),
                                self.loc[ids_v], 0).astype(np.int32)
                        _t3 = time.perf_counter_ns()
                        pass_ids = torch.from_numpy(slots_full) \
                            .to(x.device).view(topk_ids.shape) \
                            .to(topk_ids.dtype)
                        st.t_h2d_ids_ns += time.perf_counter_ns() - _t3
                        _t4 = time.perf_counter_ns()
                        pass_out = quant_method.moe_kernel.apply(
                            x,
                            layer.w13_weight,
                            layer.w2_weight,
                            topk_weights,
                            pass_ids,
                            activation=layer.activation,
                            global_num_experts=layer.global_num_experts,
                            expert_map=layer.expert_map,
                            apply_router_weight_on_input=(
                                layer.apply_router_weight_on_input),
                            shared_experts=None,
                            shared_experts_input=None,
                        )
                        st.t_kernel_ns += time.perf_counter_ns() - _t4
                        st.passes += 1
                        acc = acc + pass_out.to(torch.float32)
                    acc = acc.to(x.dtype) if acc.dtype != x.dtype else acc
                if _dg:
                    self._gemm_mark_b()
                _des = time.perf_counter_ns() if _dg else 0
                if st.cfg.w8c4 or st.cfg.w8p2 or st.cfg.w8b3 \
                        or st.cfg.w12:
                    # tail page-ins repopulated the numpy tables; push
                    # back so the next decode replay remaps with them
                    # (identical to the legacy tail of this ladder).
                    self._sync_loc()
                    self.slot_expert_dev.copy_(
                        torch.from_numpy(self.slot_expert))
                if _des:
                    # W8n-B3-2v3 probe: post-forward table push wall
                    st.d_sec["esync"] = st.d_sec.get("esync", 0) \
                        + time.perf_counter_ns() - _des
                st.t_total_ns += time.perf_counter_ns() - _t0
                st.maybe_telemetry()
                st.w8h_mark_b(("moe", self.pos))
                if _dt0:
                    st.d_lay_done(_dt0)
                return acc

        flat = topk_ids.detach().reshape(-1)
        _t1 = time.perf_counter_ns()
        ids_cpu = flat.to("cpu", torch.int32).numpy()
        st.t_d2h_ns += time.perf_counter_ns() - _t1
        valid = (ids_cpu >= 0) & (ids_cpu < self.num_experts)
        ids_v = ids_cpu[valid]
        st.pairs += int(ids_v.size)

        _drs = time.perf_counter_ns() if st.deep_on else 0
        if (st.cfg.w8c4 or st.cfg.w8p2 or st.cfg.w8b3 or st.cfg.w12) \
                and self.loc_dev is not None:
            # W8c-4a ran device-side promotions during decode replays, so
            # the numpy mirrors below are stale: loc_dev is the master
            # table now.  Resync once per prefill entry (one blocking D2H;
            # this path already synchronizes for ids_cpu) and rebuild the
            # slot->expert inverse the page-in logic walks.
            self.loc = self.loc_dev.to("cpu").numpy().copy()
            se = np.full(self.slots, -1, dtype=np.int32)
            _r = np.nonzero(self.loc >= 1)[0]
            se[self.loc[_r]] = _r
            self.slot_expert = se
            if self.slot_expert_dev is not None:
                self.slot_expert_dev.copy_(torch.from_numpy(se))
        if _drs:
            # W8n-B3-2v3 probe: host wall of the loc_dev resync block
            # (was unbracketed; a candidate for the slow rank's ~8.8 s
            # of unaccounted per-step layer wall under B3).
            st.d_sec["rsync"] = st.d_sec.get("rsync", 0) \
                + time.perf_counter_ns() - _drs

        _t2 = time.perf_counter_ns()
        need = np.unique(ids_v) if ids_v.size else ids_v.astype(np.int64)
        resident = self.loc[need]
        st.cold_experts += int((resident < 1).sum())
        pinned_keep = need[(resident >= 1)
                           & self.pinned_mask[np.maximum(resident, 0)]]
        pool_capacity = self.slots - 1 - self.pinned_count
        rest = need[~np.isin(need, pinned_keep)]
        chunks = ([rest[i:i + pool_capacity]
                   for i in range(0, rest.size, pool_capacity)]
                  if rest.size else [rest])
        st.t_host_ns += time.perf_counter_ns() - _t2
        if len(chunks) > 1:
            st.multipass_calls += 1

        acc: torch.Tensor | None = None
        out_dtype = x.dtype
        first = True
        _dg = 1 if st.deep_on else 0   # W8n-B3-2v3 probe brackets
        for chunk in chunks:
            _ts = time.perf_counter_ns() if _dg else 0
            self._ensure_resident(chunk)
            member = np.zeros(self.num_experts, dtype=bool)
            if chunk.size:
                member[chunk] = True
            # Pinned residents ride the FIRST pass only: each pass adds its
            # members' weighted outputs to the accumulator, so including the
            # pinned set in every pass of a multi-pass step would count those
            # pairs once per pass (A/B harness: rel 0.59 with 2 passes).
            if first and pinned_keep.size:
                member[pinned_keep] = True
            if ids_v.size:
                used = ids_v[member[ids_v]]
                if used.size:
                    self.stamp[self.loc[np.unique(used)]] = self.step
            slots_full = np.zeros(ids_cpu.size, dtype=np.int32)
            if ids_v.size:
                slots_full[valid] = np.where(
                    member[ids_v] & (self.loc[ids_v] >= 0),
                    self.loc[ids_v], 0).astype(np.int32)
            if _ts:
                # W8n-B3-2v3 probe: per-pass residency/slot-map numpy wall
                st.d_sec["smap"] = st.d_sec.get("smap", 0) \
                    + time.perf_counter_ns() - _ts
            _t3 = time.perf_counter_ns()
            pass_ids = torch.from_numpy(slots_full).to(x.device) \
                .view(topk_ids.shape).to(topk_ids.dtype)
            st.t_h2d_ids_ns += time.perf_counter_ns() - _t3
            if _dg and first:
                # W8n-B3-2v3 probe: harvest the previous layer's pair
                # (its b-event precedes this point's blocking ids D2H
                # in-stream) and open this layer's span.
                self._gemm_harvest()
                self._gemm_mark_a()
            _t4 = time.perf_counter_ns()
            pass_out = quant_method.moe_kernel.apply(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                pass_ids,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts=shared_experts if first else None,
                shared_experts_input=shared_experts_input if first else None,
            )
            st.t_kernel_ns += time.perf_counter_ns() - _t4
            st.passes += 1
            if _EO_DUMP and self.pos in _EO_DUMP_LAYERS \
                    and not getattr(self, "_eo_dumped", False) \
                    and x.shape[0] == _EO_DUMP_NT:
                self._eo_dumped = True
                self._eo_dump(pass_out, x, topk_weights, topk_ids,
                              slots_full, first)
            if acc is None:
                acc = pass_out if len(chunks) == 1 else pass_out.to(torch.float32)
            else:
                acc = acc + pass_out.to(torch.float32)
            first = False

        if _dg:
            self._gemm_mark_b()
        _des = time.perf_counter_ns() if _dg else 0
        if (st.cfg.w8c4 or st.cfg.w8p2 or st.cfg.w8b3 or st.cfg.w12) \
                and self.loc_dev is not None:
            # Prefill owned the numpy tables again; push the (possibly
            # repopulated) tables back so the next decode replay remaps
            # with post-prefill residency.  stamp_dev is untouched: age
            # skew only shifts device-side victim order, never
            # correctness.
            self._sync_loc()
            self.slot_expert_dev.copy_(torch.from_numpy(self.slot_expert))
        if _des:
            # W8n-B3-2v3 probe: host wall of the post-forward table push
            st.d_sec["esync"] = st.d_sec.get("esync", 0) \
                + time.perf_counter_ns() - _des

        st.t_total_ns += time.perf_counter_ns() - _t0
        st.maybe_telemetry()
        st.w8h_mark_b(("moe", self.pos))
        if _dt0:
            st.d_lay_done(_dt0)
        assert acc is not None
        return acc.to(out_dtype) if acc.dtype != out_dtype else acc

    def _eo_dump(self, pass_out, x, topk_weights, topk_ids, slots_full,
                 first_pass) -> None:
        """Save the exact runtime MoE boundary tensors (see _EO_DUMP*)."""
        try:
            d = os.path.join(_EO_DUMP_DIR, f"L{self.pos}")
            os.makedirs(d, exist_ok=True)
            torch.save(x.detach().to("cpu", copy=True), f"{d}/x.pt")
            torch.save(topk_weights.detach().to("cpu", copy=True),
                       f"{d}/topk_weights.pt")
            torch.save(topk_ids.detach().to("cpu", copy=True),
                       f"{d}/topk_ids.pt")
            torch.save(pass_out.detach().to("cpu", copy=True),
                       f"{d}/pass_out.pt")
            used_slots = sorted({int(s) for s in slots_full if s > 0})
            for s in used_slots[:_EO_DUMP_MAX_SLOTS]:
                e = int(self.slot_expert[s])
                for slab in self.SLABS:
                    torch.save(self.arena[slab][s].to("cpu", copy=True),
                               f"{d}/slot{s}_{slab}_e{e}.pt")
            with open(f"{d}/meta.txt", "w") as fh:
                fh.write(f"nt={x.shape[0]} step={self.step} "
                         f"slots={self.slots} pinned={self.pinned_count} "
                         f"first_pass={first_pass} "
                         f"n_used_slots={len(used_slots)}\n")
                fh.write("pairs " + ",".join(
                    f"{int(i)}->{int(s)}"
                    for i, s in enumerate(slots_full)) + "\n")
                fh.write("slots " + ",".join(
                    f"{s}:e{int(self.slot_expert[s])}"
                    for s in used_slots) + "\n")
        except Exception as e:  # noqa: BLE001 - telemetry must never kill
            logger.warning("expert offload: EO dump layer %d failed: %s",
                           self.pos, e)

    # -- W8b: zero-copy decode path ------------------------------------

    def _forward_w8b(
        self,
        quant_method: Any,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Two-pass MoE with a fully device-side remap.

        Hot pairs go to their arena slot (non-members to the arena zero
        slot), cold pairs to ``expert + 1`` in the E+1-row host tier (row
        0 = exact zero), invalid pairs to the zero row of BOTH passes --
        every pair rides exactly one pass, so the fp32 sum of the two
        passes reproduces the single-pass MoE output.  No D2H, no
        synchronous page-in; residency lag is a performance question,
        never a correctness one."""
        st = state()
        st.w8b_calls += 1
        global _W8B3PF_LOGGED
        _dd = 1 if st.deep_on else 0       # W8h-deep section brackets
        # W8n-B3-2: prefill gate -- freeze the arena on prefill-sized
        # forwards (both promotion lanes below stay idle; the cold pass
        # reads the pinned host tier zero-copy either way).
        pf_gate = ((st.cfg.w8b3 or st.cfg.w12) and st.cfg.w8b3_pf_tok > 0
                   and int(x.shape[0]) > st.cfg.w8b3_pf_tok)
        if pf_gate and not _W8B3PF_LOGGED:
            _W8B3PF_LOGGED = True
            logger.warning(
                "expert offload: W8n-B3-2 prefill gate active "
                "(pf_tok=%d; arena frozen above that token count)",
                st.cfg.w8b3_pf_tok)

        flat = topk_ids.detach().reshape(-1)
        st.pairs += int(flat.numel())

        # Drain last step's async id copies: stamps, capped promotions, and
        # the loc_dev refresh all land once per engine step, at the first
        # MoE forward (W8c-1) -- every layer's stash from the previous step
        # is pending by then, so one drain covers all 48.  Inside an XPU
        # graph capture (W8c-2) there is no host bookkeeping at all: the
        # pure-device op chain below records, and the arena residency
        # freezes at capture (cold pairs stay correct via the host tier).
        # Under W8c-4a (IEXP_W8C4=1) the host heat machinery is replaced
        # by _lru_step_device below: promotions are recorded device ops
        # and keep firing on every replay, so residency never freezes.
        capturing = hasattr(torch.xpu, "is_current_stream_capturing") \
            and torch.xpu.is_current_stream_capturing()
        if _dd:
            _d1 = time.perf_counter_ns()
        if not capturing and not st.cfg.w8c4 and not st.cfg.w8p2 \
                and not st.cfg.w12 and not pf_gate:
            if _DRAIN0:
                _drain_all(self)
            else:
                self._step_heat()
            # Stage this step's ids for next step's heat (async pinned D2H).
            self._stash_ids(flat)
        if _dd:
            st.d_sec["drain"] = st.d_sec.get("drain", 0) \
                + time.perf_counter_ns() - _d1

        if _dd:
            _d2 = time.perf_counter_ns()
        ids64 = topk_ids.to(torch.int64)
        # fp32 partials: run both passes on an fp32 activations copy so the
        # wrapper allocates fp32 outputs -- every GEMM, the activation and
        # the weighted gather then stay unrounded, and the single cast back
        # to x.dtype at the end matches single-pass numerics to fp32
        # associativity (bf16 partials would round each pass before the
        # sum; MTP acceptance is hypersensitive to that noise).
        # IEXP_W8B_FP32=0 keeps bf16 partials as an A/B knob.
        if st.cfg.w8b_fp32:
            x = x.to(torch.float32)
        # index_select with out-of-range ids is UB even when the result is
        # masked out afterwards, so clamp (out-of-place: topk_ids may share
        # storage when it is already int64) and carry `valid` separately.
        clamped = ids64.clamp(0, self.num_experts - 1)
        valid = (topk_ids >= 0) & (topk_ids < self.num_experts)
        if _dd:
            st.d_sec["remap"] = st.d_sec.get("remap", 0) \
                + time.perf_counter_ns() - _d2
        if _dd:
            _d1 = time.perf_counter_ns()
        if self.hist_dev is not None:
            # W8e-2: pure-device usage record. Runs eagerly and records
            # into the XPU graph, so every replay re-zeros + re-scatters
            # against the live router ids; the execute_model boundary
            # (patches.py) drains it between engine steps.
            self.hist_dev.zero_()
            flat64 = clamped.reshape(-1)
            idx = torch.where(valid.reshape(-1), flat64,
                              torch.full_like(flat64, self.num_experts))
            self.hist_dev.scatter_add_(
                0, idx, torch.ones_like(idx, dtype=torch.int32))
        if _dd:
            st.d_sec["hist"] = st.d_sec.get("hist", 0) \
                + time.perf_counter_ns() - _d1
        if _dd:
            _d1 = time.perf_counter_ns()
        if st.cfg.w12 and self.w12_state is not None and not pf_gate:
            # W12: the fused planner IS the residency owner -- plan (miss
            # set + LRU victims from this step's routed ids) then the
            # count-bounded swap, both fixed-shape Triton launches that
            # record into the XPU graph and re-fire on every replay.  The
            # host heat lane (_step_heat/_stash_ids) is off under W12
            # (sole-owner law); gated (prefill-sized) forwards skip the
            # planner since those pairs ride the zero-copy host cold pass
            # and the W8m path repopulates residency host-side.
            self._w12_step(clamped, valid)
        elif (st.cfg.w8p2 or st.cfg.w8b3) and self.stamp_dev is not None \
                and not pf_gate:
            # W8n-P2 / W8n-B3: swap this step's coldest experts in BEFORE
            # the residency gather, so they ride the arena pass this
            # forward (the promotion chain itself is the proven W8c-4a
            # device LRU -- same ops, same buffers, one step earlier;
            # under B3 the swap tail is the variable-n Triton kernel).
            # B3-2: skipped on gated (prefill-sized) forwards -- the
            # planner chain, its K swap copies, and the mid-step loc_dev
            # rewrites are pure prefill overhead while the zero-copy cold
            # pass already covers every non-resident pair.
            self._lru_step_device_pre(clamped, valid)
        if _dd:
            st.d_sec["pre"] = st.d_sec.get("pre", 0) \
                + time.perf_counter_ns() - _d1
        if _dd:
            _d2 = time.perf_counter_ns()
        slots = self.loc_dev.index_select(
            0, clamped.reshape(-1)).view(topk_ids.shape)
        hot_mask = valid & (slots >= 1)
        zero = torch.zeros_like(topk_ids)
        hot_ids = torch.where(hot_mask, slots.to(topk_ids.dtype), zero)
        cold_ids = torch.where(
            hot_mask, zero,
            torch.where(valid, (clamped + 1).to(topk_ids.dtype), zero))
        if _dd:
            st.d_sec["remap"] = st.d_sec.get("remap", 0) \
                + time.perf_counter_ns() - _d2

        _tk = time.perf_counter_ns()
        # W12b: with the side stream armed, run the cold pass FIRST (it
        # reads only the pinned host tier, so the in-flight swap cannot
        # affect it) and join the swap before the hot pass reads the
        # freshly promoted arena rows -- the swap DMA then overlaps the
        # cold GEMM's UVA reads instead of blocking the hot GEMM in
        # capture-stream order.  Prefill-gated forwards issued no swap;
        # they keep the hot-first order (nothing to overlap, byte-path
        # parity with the serial lane).
        hot_first = self.w12_swap is None or pf_gate
        k1, k2 = ("hot", "cold") if hot_first else ("cold", "hot")
        if _dd:
            _d3 = time.perf_counter_ns()
        if hot_first:
            hot_out = self._hot_pass(
                quant_method, layer, x, topk_weights, hot_ids,
                shared_experts, shared_experts_input)
        else:
            cold_out = self._cold_pass(quant_method, layer, x, topk_weights,
                                       cold_ids)
        if _dd:
            st.d_sec[k1] = st.d_sec.get(k1, 0) + time.perf_counter_ns() - _d3
            _d4 = time.perf_counter_ns()
        if not hot_first:
            torch.xpu.current_stream().wait_event(self.w12_swap.join)
            hot_out = self._hot_pass(
                quant_method, layer, x, topk_weights, hot_ids,
                shared_experts, shared_experts_input)
        else:
            cold_out = self._cold_pass(quant_method, layer, x, topk_weights,
                                       cold_ids)
        if _dd:
            st.d_sec[k2] = st.d_sec.get(k2, 0) + time.perf_counter_ns() - _d4
            _d5 = time.perf_counter_ns()
        st.t_kernel_ns += time.perf_counter_ns() - _tk
        st.passes += 2
        if st.cfg.w8c4 and not st.cfg.w8p2 and not st.cfg.w8b3 \
                and self.stamp_dev is not None:
            # Runs eagerly now and records into the XPU graph, so every
            # replay re-executes the LRU step against the live buffers.
            # Under W8n-P2 the same chain already ran BEFORE the gather
            # (see _lru_step_device_pre); running it again would double-
            # promote and fight the fresh tables.
            self._lru_step_device(slots, clamped, valid & ~hot_mask)
        if _dd:
            st.d_sec["post"] = st.d_sec.get("post", 0) \
                + time.perf_counter_ns() - _d5
        return (hot_out.to(torch.float32)
                + cold_out.to(torch.float32)).to(x.dtype)

    def _hot_pass(self, quant_method: Any, layer: torch.nn.Module,
                  x: torch.Tensor, topk_weights: torch.Tensor,
                  hot_ids: torch.Tensor, shared_experts: Any,
                  shared_experts_input: torch.Tensor | None) -> torch.Tensor:
        """Hot pass over the arena; shared experts ride here (first-pass
        semantics, exactly like W8a)."""
        return quant_method.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            hot_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    def _cold_pass(self, quant_method: Any, layer: torch.nn.Module,
                   x: torch.Tensor, topk_weights: torch.Tensor,
                   cold_ids: torch.Tensor) -> torch.Tensor:
        """Cold pass reading the pinned host rows zero-copy.  global_num_
        experts covers id E (the last host row); XPUExperts.apply only
        forwards it to the routing prepare, which sizes off it."""
        fe = quant_method.moe_kernel.fused_experts
        hot_impl = fe.fused_moe_impl
        fe.fused_moe_impl = self.cold_impl
        try:
            return quant_method.moe_kernel.apply(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                cold_ids,
                activation=layer.activation,
                global_num_experts=self.num_experts + 1,
                expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts=None,
                shared_experts_input=None,
            )
        finally:
            fe.fused_moe_impl = hot_impl

    def _w12_step(self, clamped: torch.Tensor,
                  valid: torch.Tensor) -> None:
        """W12: fused Triton plan + count-bounded swap (w12_lru.py).

        One single-block plan kernel derives the used set, refreshes LRU
        stamps, and serially assigns this step's misses (ascending expert
        id, capped at K_MAX) to the oldest-stamp pool rows; the swap
        kernels read n_swap from device memory and move exactly that many
        expert rows per slab from the pinned host tier (row e+1) into the
        victim arena rows -- the same UVA reads the cold GEMM performs,
        proven recordable under W8c-4a/B3.  Zero-miss steps move zero
        bytes.  loc_dev/slot_expert_dev stay the sole master tables (the
        planner mutates them in place); the host heat mirrors go stale
        and the prefill paths resync them exactly like the W8c-4a law.
        Under IEXP_W12_STREAM=1 (W12b) the swap tail forks onto the side
        stream and the caller runs the cold pass before joining it."""
        global _W12_LOGGED
        st = state()
        if not _W12_LOGGED:
            _W12_LOGGED = True
            logger.warning(
                "expert offload: W12 fused LRU planner active (K=%d/layer,"
                " %.2f MiB/expert/layer, variable-n swap)",
                self.w12_kmax, self.per_expert_bytes / 2**20)
        # invalid pairs -> -1 (the planner treats ids < 0 as absent)
        ids32 = clamped.reshape(-1).to(torch.int32)
        ids32 = torch.where(valid.reshape(-1), ids32,
                            torch.full_like(ids32, -1))
        w = self.w12_state
        w.plan(ids32)
        slabs = [(self.arena[slab], self.host_rows[slab])
                 for slab in self.SLABS]
        if self.w12_swap is not None:
            # W12b: plan stays on the capture stream (it mutates the loc/
            # slot master tables the gather below reads); the swap kernels
            # fork onto the side stream.  No main-stream op touches the
            # promoted rows before the join wait ahead of the hot pass.
            self.w12_swap.fork.record()
            with torch.xpu.stream(self.w12_swap.stream):
                self.w12_swap.stream.wait_event(self.w12_swap.fork)
                w.swap(slabs)
                self.w12_swap.join.record()
        else:
            w.swap(slabs)
        # Telemetry uses the static cap -- n_swap lives on device and
        # reading it back would sync mid-graph (same overcount law as
        # the B3 tail).
        st.note_swap(self.w12_kmax)
        st.pagein_bytes += self.w12_kmax * self.per_expert_bytes

    def _lru_step_device_pre(self, clamped: torch.Tensor,
                             valid: torch.Tensor) -> None:
        """W8n-P2 wrapper: run the W8c-4a device LRU promotion BEFORE the
        residency gather and both GEMM passes, not after them.

        ``_lru_step_device`` expects the pre-update residency per pair plus
        a cold flag; pre-swap derives both from loc_dev directly --
        ``loc_pre`` is exactly the residency the gather below would have
        seen, and a pair is cold precisely when its expert holds no slot.
        The promoted experts therefore land in arena slots before the
        gather reads loc_dev again, so this step's coldest pairs ride the
        arena kernel the same forward: tcclaviger's fused->swap->apply
        order, minus the side stream.  Records into the XPU graph exactly
        like the post-GEMM original (same op chain, same buffers)."""
        global _W8P2_LOGGED
        st = state()
        K = min(st.cfg.w8b_promote, self.slots - self.pinned_count - 1)
        if K <= 0:
            return
        if not _W8P2_LOGGED:
            _W8P2_LOGGED = True
            logger.warning(
                "expert offload: W8n-P2 device pre-swap active (K=%d/layer,"
                " %.2f MiB/expert/layer)", K, self.per_expert_bytes / 2**20)
        loc_pre = self.loc_dev.index_select(0, clamped.reshape(-1))
        cold_flag = valid.reshape(-1) & (loc_pre < 1)
        self._lru_step_device(loc_pre, clamped, cold_flag)

    def _lru_step_device(self, slots: torch.Tensor, clamped: torch.Tensor,
                         cold_flag: torch.Tensor) -> None:
        """W8c-4a: fixed-shape all-device LRU step, recordable into an XPU
        graph so promotions keep firing during replay (the frozen-residency
        fix for graphed decode).

        Stamps this step's resident slots, counts cold pairs per expert,
        then promotes up to the K most-missed absent experts (real misses
        only; zero-miss steps move zero bytes) from the pinned host tier
        into the oldest-stamp pool slots via device-initiated PCIe
        reads over the UVA host views (same memory the cold GEMM already
        reads inside graphs -- proven recordable).  Victims can never be
        slot 0, a pinned slot, or a slot referenced by this step's hot
        pairs; the arena writes and loc update land after both GEMM
        passes, so residency lags one step -- exactly like the host LRU it
        replaces.  The numpy mirrors go stale; the W8a prefill path resyncs
        from loc_dev on entry.  All indices are clamped host-side shapes:
        ``slots`` carries -1 for absent experts and 0 for invalid pairs,
        so slot indices are clamped to >= 0 before any scatter (a raw -1
        would be a SYCL gather OOB)."""
        st = state()
        K = min(st.cfg.w8b_promote, self.slots - self.pinned_count - 1)
        if K <= 0:
            return
        slots_flat = slots.reshape(-1).to(torch.int64).clamp(min=0)
        clamped_flat = clamped.reshape(-1)
        cold_w = cold_flag.reshape(-1).to(self.misscnt.dtype)

        # Recency: stamp every slot this step actually read (hot pairs;
        # cold/invalid pairs land on slot 0, which is guard-protected).
        self.used_mask.zero_()
        self.used_mask.index_fill_(0, slots_flat, 1)
        self.tick_dev += 1
        self.stamp_dev.scatter_(
            0, slots_flat,
            self.tick_dev.expand(slots_flat.shape[0]).contiguous())

        # Demand: cold-pair counts per expert, with residents sunk to -1
        # so topk only reaches them once fewer than K experts are absent.
        self.misscnt.zero_()
        self.misscnt.scatter_add_(0, clamped_flat, cold_w)
        self.misscnt -= (self.loc_dev > 0).to(self.misscnt.dtype)
        need = self.misscnt.topk(K).indices

        # Residents can enter `need` only when fewer than K experts are
        # absent this step (ties at the -1 sink); zero-miss absent experts
        # fill the rest.  Only entries with a real miss this step are live
        # promotes (misscnt was sunk to -1 for residents, so live ==
        # absent AND missed).  Partition live entries to the front (any
        # order; each keeps its victim via the same index_select) and
        # derive the kernel trip count n_swap = live.sum() -- a zero-miss
        # step then moves zero bytes.  Every non-live entry becomes an
        # idempotent table write: residents redirect onto their own slot
        # (eviction/promotion scatters cancel), zero-miss absent entries
        # onto the pinned head at slot 1 (se[1] is pinned-guarded so it
        # can never be a live victim, and the arena row already holds
        # those bytes).
        own = self.loc_dev.index_select(0, need)

        # Victims: oldest stamp among unguarded pool slots.  Guard also
        # the need entries' own slots, so a self-redirected no-op can
        # never collide with a real victim pick (duplicate index_copy_
        # indices would be nondeterministic).
        self.used_mask.index_fill_(0, own.clamp(min=0).to(torch.int64), 1)
        guard = self.stamp_dev + self.pinned_guard \
            + self.used_mask.to(torch.int64) * _LRU_GUARD_BIG
        victims = guard.topk(K, largest=False).indices

        miss_need = self.misscnt.index_select(0, need)
        live = (own < 1) & (miss_need > 0)
        order = torch.argsort(live.to(torch.int32), descending=True)
        need = need.index_select(0, order)
        victims = victims.index_select(0, order)
        own = own.index_select(0, order)
        live = live.index_select(0, order)
        p0 = self.slot_expert_dev[1:2].expand_as(need)
        s0 = torch.ones_like(victims)
        need = torch.where(live | (own >= 1), need, p0)
        victims = torch.where(live, victims,
                              torch.where(own >= 1, own, s0))
        n_swap = live.sum().to(torch.int32).reshape(1)

        # Promote: the Triton kernel reads n_swap from device memory and
        # copies exactly the live rows from the pinned host tier into the
        # evicted arena slots (fixed grid, variable trip count -- the
        # fixed-K PCIe floor of the torch-ops stopgap collapses to the
        # real miss count; probe b3_probe1 F).  The torch fallback keeps
        # the P2a index_select tail on the same partitioned tables:
        # non-live copies are idempotent byte-equal writes.  Eviction
        # bookkeeping runs BEFORE the promotion write so a need entry
        # that was itself resident moves slots cleanly (its promotion
        # write lands last); empty victims (-1) keep their own loc value
        # via the keep-gather, so the clamp to index 0 stays a no-op
        # there.
        global _W8B3_LOGGED
        if st.cfg.w8b3 and _B3_SWAP_KERNEL is not None and not st.pin_failed:
            if not _W8B3_LOGGED:
                _W8B3_LOGGED = True
                logger.warning(
                    "expert offload: W8n-B3 variable-n_swap Triton swap "
                    "active (K=%d/layer, %.2f MiB/expert/layer; zero-miss "
                    "steps move zero bytes)", K,
                    self.per_expert_bytes / 2**20)
            if self._b3_rows is None:
                self._b3_rows = {
                    slab: int(np.prod(self.arena[slab].shape[1:]))
                    for slab in self.SLABS}
            r = self._b3_rows
            _B3_SWAP_KERNEL[(K,)](
                n_swap, need, victims,
                self.host_rows["w13"], self.arena["w13"],
                self.host_rows["s13"], self.arena["s13"],
                self.host_rows["w2"], self.arena["w2"],
                self.host_rows["s2"], self.arena["s2"],
                W13=r["w13"], S13=r["s13"], W2=r["w2"], S2=r["s2"],
                BLK=8192)
        else:
            for slab in self.SLABS:
                src = self.host_view[slab].index_select(0, need + 1)
                self.arena[slab].index_copy_(0, victims, src)
        old = self.slot_expert_dev.index_select(0, victims)
        old_idx = old.clamp(min=0)
        keep = self.loc_dev.index_select(0, old_idx)
        neg = torch.full_like(keep, -1)
        self.loc_dev.scatter_(0, old_idx, torch.where(old >= 0, neg, keep))
        self.loc_dev.scatter_(0, need, victims.to(self.loc_dev.dtype))
        self.slot_expert_dev.index_copy_(0, victims, need)
        st.note_swap(K)
        st.pagein_bytes += K * self.per_expert_bytes

    def _promote_need(self, need: np.ndarray, cap: int) -> None:
        """Promote the absent experts in ``need`` (ascending id) into pool
        slots -- oldest-stamp eviction only as far as free slots require,
        capped at ``cap`` promotions -- then refresh the device loc
        mirror.  Shared by the eager W8a heat path and the W8e-2 boundary;
        legal only BETWEEN engine steps (the W8e-1 law: mid-step tier
        swaps break draft/target GEMM equivalence)."""
        if need.size == 0 or cap <= 0:
            return
        st = state()
        absent = need[self.loc[need] < 1][:cap]
        if not absent.size:
            return
        pool = self.pool
        holders = self.slot_expert[pool].copy()
        deficit = absent.size - int((holders == -1).sum())
        if deficit > 0:
            occupied = np.where(holders >= 0)[0]
            order = np.argsort(self.stamp[pool[occupied]], kind="stable")
            for i in occupied[order[:deficit]]:
                self.loc[holders[i]] = -1
                self.slot_expert[pool[i]] = -1
                holders[i] = -1
        free_slots = pool[holders == -1][:absent.size]
        if free_slots.size < absent.size:
            absent = absent[:free_slots.size]
        _tp = time.perf_counter_ns()
        for e, s in zip(absent.tolist(), free_slots.tolist()):
            for slab in self.SLABS:
                self.arena[slab][s].copy_(self.host_rows[slab][e + 1],
                                          non_blocking=True)
            self.loc[e] = s
            self.slot_expert[s] = e
            self.stamp[s] = self.step
        st.t_pagein_ns += time.perf_counter_ns() - _tp
        st.note_swap(int(absent.size))
        st.pagein_bytes += int(absent.size) * self.per_expert_bytes
        self._sync_loc()

    def _step_heat(self) -> None:
        """Consume the previous step's stale ids: refresh LRU stamps for
        resident experts, promote a capped slice of absent ones (W8a eager
        path; the W8e-2 boundary calls _promote_need directly), and
        refresh the device loc mirror.  Runs between forwards, off the
        correctness path."""
        st = state()
        if self.heat_ev is not None:
            self.heat_ev.synchronize()
            self.heat_ev = None
        n = self.heat_n
        self.heat_n = 0
        if n == 0:
            return
        ids = self.heat_buf[:n].numpy()
        ids = ids[(ids >= 0) & (ids < self.num_experts)]
        if ids.size == 0:
            return
        need = np.unique(ids)
        st.cold_experts += int((self.loc[need] < 1).sum())
        used = need[self.loc[need] >= 1]
        if used.size:
            self.stamp[self.loc[used]] = self.step
        self._promote_need(need, st.cfg.w8b_promote)

    def _stash_ids(self, flat: torch.Tensor) -> None:
        """Async D2H of this step's flat ids into a pinned ring for the
        next step's heat update (stream-ordered; drained via heat_ev)."""
        n = int(flat.numel())
        if n == 0:
            return
        if self.heat_buf is None or self.heat_buf.numel() < n:
            try:
                self.heat_buf = torch.empty(max(4096, n),
                                            dtype=torch.int32,
                                            pin_memory=True)
            except Exception:  # noqa: BLE001 - blocking copy still correct
                self.heat_buf = torch.empty(max(4096, n),
                                            dtype=torch.int32)
        src = flat if flat.dtype == torch.int32 else flat.to(torch.int32)
        self.heat_buf[:n].copy_(src, non_blocking=self.heat_buf.is_pinned())
        ev = torch.xpu.Event()
        ev.record()
        self.heat_ev = ev
        self.heat_n = n
        if _DRAIN0:
            _STASHED.append(self)

    def _sync_loc(self) -> None:
        """Push the numpy loc table to the device mirror (2 KiB)."""
        self.loc_pin.copy_(torch.from_numpy(self.loc))
        self.loc_dev.copy_(self.loc_pin, non_blocking=True)

    def _try_build_cold(self, quant_method: Any, layer: torch.nn.Module,
                        topk_ids: torch.Tensor) -> None:
        """Build the cold ``XpuFusedMoe`` singleton over XPU views of the
        pinned host rows (E+1 experts).  Sticky failure: the rank keeps
        the W8a page-in path."""
        st = state()
        try:
            from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
            ext = _host_view_ext()
            if ext is None:
                raise RuntimeError("host_view ext unavailable")
            fe = quant_method.moe_kernel.fused_experts
            dev = int(torch.xpu.current_device())
            views = {}
            for slab in self.SLABS:
                src = self.host_rows[slab]
                views[slab] = ext.host_view_xpu(
                    int(src.data_ptr()), tuple(src.shape), src.dtype, dev)
            w13v, w2v = views["w13"], views["w2"]
            # W8c-4a: keep the raw-dtype views for _lru_step_device's
            # index_select promotions (the .view(float4_x2) reinterpret
            # below is per-tensor; the arena and host tiers share the raw
            # dtype, so raw-row gathers are byte-exact).
            self.host_view = views
            if (fe.quant_config is not None
                    and fe.quant_config.weight_quant_dtype == "mxfp4"):
                w13v = w13v.view(torch.float4_e2m1fn_x2)
                w2v = w2v.view(torch.float4_e2m1fn_x2)
            self.cold_impl = XpuFusedMoe(
                w13=w13v,
                w13_scales=views["s13"],
                w13_bias=fe.w1_bias,
                w2=w2v,
                w2_scales=views["s2"],
                w2_bias=fe.w2_bias,
                n_experts_per_token=int(topk_ids.size(-1)),
                activation=layer.activation.value,
                num_experts=self.num_experts + 1,
                ep_rank=fe.moe_config.ep_rank,
                ep_size=fe.moe_config.ep_size,
                gemm1_clamp_limit=fe.gemm1_clamp_limit,
            )
            logger.warning(
                "expert offload: layer %d armed W8b cold pass over %d-row "
                "host tier (zero-copy XPU views)", self.pos,
                self.num_experts + 1)
        except Exception as e:  # noqa: BLE001 - never kill serving
            st.w8b_failed = True
            try:  # noqa: SIM105 - worker log routing ate this once
                import traceback as _tb
                with open("/tmp/w8b_fail.txt", "a") as _fh:
                    _fh.write(f"pos={self.pos} cold-build\n"
                              + _tb.format_exc() + "\n")
            except Exception:  # noqa: BLE001
                pass
            logger.warning(
                "expert offload: W8b cold impl build failed on layer %d "
                "(%s: %s); this rank stays on W8a",
                self.pos, type(e).__name__, e)

    def _prime_singleton(self, quant_method: Any, layer: torch.nn.Module,
                         topk_ids: torch.Tensor) -> None:
        """Build the per-layer ``XpuFusedMoe`` singleton over the arena with
        ``num_experts=S`` instead of the stock ``num_local_experts``.

        The stock lazy build (``XPUExperts.apply``) passes
        ``num_experts=moe_config.num_local_experts`` (512), but the compiled
        ``_xpu_C.cutlass_grouped_gemm_interface`` op TORCH_CHECKs
        ``ptr_B.size(0) == num_experts`` and the arena has S rows -- boot 2
        died exactly there.  Priming here with S keeps every consumer
        (rows_per_expert histogram, remap_hidden_states, moe_gather) sized
        consistently; the stock lazy branch never re-arms because
        ``fused_moe_impl`` is already set."""
        from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
        fe = quant_method.moe_kernel.fused_experts
        w1 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        if (fe.quant_config is not None
                and fe.quant_config.weight_quant_dtype == "mxfp4"):
            w1 = w1.view(torch.float4_e2m1fn_x2)
            w2 = w2.view(torch.float4_e2m1fn_x2)
        fe.fused_moe_impl = XpuFusedMoe(
            w13=w1,
            w13_scales=fe.w1_scale,
            w13_bias=fe.w1_bias,
            w2=w2,
            w2_scales=fe.w2_scale,
            w2_bias=fe.w2_bias,
            n_experts_per_token=int(topk_ids.size(-1)),
            activation=layer.activation.value,
            num_experts=self.slots,
            ep_rank=fe.moe_config.ep_rank,
            ep_size=fe.moe_config.ep_size,
            gemm1_clamp_limit=fe.gemm1_clamp_limit,
        )
        logger.warning(
            "expert offload: layer %d primed XpuFusedMoe singleton over the "
            "arena with num_experts=%d", self.pos, self.slots)

    def _gemm_mark_a(self) -> None:
        """W8n-B3-2v3 probe: open this layer's fused-GEMM event span.
        Two rotating event pairs so the previous layer's pair stays
        un-re-recorded until its harvest (recording over an un-harvested
        a-event makes the pending elapsed read negative)."""
        if getattr(self, "_gemm_pool", None) is None:
            self._gemm_pool = [
                (torch.xpu.Event(enable_timing=True),
                 torch.xpu.Event(enable_timing=True))
                for _ in range(2)]
            self._gemm_ix = 0
            self._gemm_ta = torch.xpu.Event(enable_timing=True)
            self._gemm_rec = None
            self._gemm_done = None
        self._gemm_done = self._gemm_rec
        a, b = self._gemm_pool[self._gemm_ix]
        self._gemm_ix ^= 1
        self._gemm_rec = (a, b)
        a.record()

    def _gemm_mark_b(self) -> None:
        """W8n-B3-2v3 probe: close this layer's fused-GEMM event span."""
        rec = getattr(self, "_gemm_rec", None)
        if rec is not None:
            rec[1].record()
            self._gemm_set = True

    def _gemm_harvest(self) -> None:
        """W8n-B3-2v3 probe: fold the previous layer's fused-GEMM device
        spans into d_sec.  ``gemm`` = pass1..tails span (a->b), ``gtail``
        = page-in + tail-pass span (ta->b), ``gemmx`` = worst single
        layer.  Split against the "moe" section span to separate device
        GEMM time from stream-idle host gaps."""
        if not getattr(self, "_gemm_set", False):
            return
        self._gemm_set = False
        done = getattr(self, "_gemm_done", None)
        if done is None:
            return
        try:
            st = state()
            a, b = done
            # same NaN/negative unset-pair guard as _w8h_drain; the pair
            # is complete by construction (its b-event precedes this
            # layer's blocking ids sync in-stream).
            dt = float(a.elapsed_time(b))
            if dt == dt and dt >= 0.0:
                ns = dt * 1e6
                st.d_sec["gemm"] = st.d_sec.get("gemm", 0.0) + ns
                if ns > st.d_sec.get("gemmx", 0.0):
                    st.d_sec["gemmx"] = ns
            if getattr(self, "_gemm_t", False):
                self._gemm_t = False
                dt2 = float(self._gemm_ta.elapsed_time(b))
                if dt2 == dt2 and dt2 >= 0.0:
                    st.d_sec["gtail"] = st.d_sec.get("gtail", 0.0) \
                        + dt2 * 1e6
        except Exception:  # noqa: BLE001 - probe never kills the path
            pass

    def _ensure_resident(self, chunk: np.ndarray) -> None:
        """Make every expert in ``chunk`` resident in a pool slot.  Pool
        residents outside ``chunk`` are evicted oldest-stamp (LRU) first
        and only as far as free slots require, so overlap between
        consecutive steps survives; pinned slots are never touched."""
        if not chunk.size:
            return
        st = state()
        _tp = time.perf_counter_ns()
        pool = self.pool
        holders = self.slot_expert[pool]
        absent = chunk[self.loc[chunk] < 0]
        if absent.size:
            free_mask = holders == -1
            deficit = absent.size - int(free_mask.sum())
            if deficit > 0:
                evictable = np.where((holders >= 0) & ~np.isin(holders, chunk))[0]
                order = np.argsort(self.stamp[pool[evictable]], kind="stable")
                victims = evictable[order[:deficit]]
                self.loc[holders[victims]] = -1
                self.slot_expert[pool[victims]] = -1
                holders = self.slot_expert[pool]
            free_slots = pool[holders == -1][:absent.size]
            if free_slots.size < absent.size:
                raise RuntimeError(
                    f"expert offload: layer {self.pos} pool exhausted "
                    f"({absent.size} absent, {free_slots.size} free)")
            for e, s in zip(absent.tolist(), free_slots.tolist()):
                for slab in self.SLABS:
                    self.arena[slab][s].copy_(self.host_rows[slab][e + 1],
                                              non_blocking=True)
                self.loc[e] = s
                self.slot_expert[s] = e
                self.stamp[s] = self.step
            st.note_swap(int(absent.size))
            st.pagein_bytes += int(absent.size) * self.per_expert_bytes
        st.t_pagein_ns += time.perf_counter_ns() - _tp
