# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/xpu/draft_quant.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: the vllm_gaudi.models.qwen4_exp self-path -> vllm_gaudi.xpu.qwen4 (the flattened port path; 1 line).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W13: online mxfp4 weight-only quantization of the MTP draft's dense
projections.

What the draft runs today (eager loop, once per draft token, k=3 per engine
step): a bf16 ``lm_head`` [248320, 2560] (~620 MiB/rank read at TP2, the
single biggest weight read of the whole engine step), ``fc_embedding`` /
``fc_hidden`` (2 x 13 MiB/rank), ``self_attn`` q/k/v/o + ``index_qk_proj``
(~55 MiB/rank) and the shared expert (~5 MiB/rank).  ``arm_draft_mxfp4``
packs exactly those tensors to mxfp4 (round-to-nearest, per-32-group UE8M0
scale — the same format ``_dequant_mxfp4_bf16`` decodes) in the TRANSPOSED
layout the W11c Triton W4A16 kernel wants, and swaps each module's
``quant_method`` for :class:`DraftMxfp4Method`, which dequantizes in-kernel
per call (no per-forward unpack; the kernel is XPU-graph-proven from the
W11c shared-expert lane).  Weight-read bytes drop 4x; ~0.5 GiB/rank of
device memory is freed.

The draft only PROPOSES -- the target verifies with its own bf16 head and
greedy verification resamples every rejected position -- so served text is
provably greedy-identical; only the acceptance length can move (measured
in the chain's Phase C cells).

Numerics: RTN against the E2M1 lattice {0,.5,1,1.5,2,3,4,6}x{+,-} with
group scale ``2^floor(log2(absmax/6))`` (clamped to +-127).  Per element
within a group this is optimal for the chosen scale; the W13 unit gate
checks round-trip error and bf16-vs-w4 argmax agreement on synthetic
logits before any serve boot.
"""

from __future__ import annotations

import logging
import os
import re

import torch
from torch.nn.parameter import Parameter

logger = logging.getLogger(__name__)

_W13 = os.environ.get("IEXP_W13", "0")
_W13_TIMER = os.environ.get("IEXP_W13_TIMER", "0") == "1"
_W13B = os.environ.get("IEXP_W13B", "0") == "1"

# RTN thresholds: midpoints of the positive E2M1 lattice
# 0 | .25 | .5 | .75 | 1 | 1.25 | 1.5 | 1.75 | 2 | 2.5 | 3 | 3.5 | 4 | 5 | 6
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

_QUANT_CHUNK = 8192  # output rows per chunk (bounds the fp32 temp at ~90 MiB)

# name suffixes (regex, matched against the module's qualified name inside
# the draft model) of the dense projections to pack.  The routed experts and
# the GatedResidual mix mats are deliberately out of scope for v1: the
# experts run grouped-GEMM through their own path, and the mix mats are
# tiny module-internal linears that do not carry a quant_method seam.
_TARGETS_RE = re.compile(
    r"(?:^|\.)(?:lm_head|fc_embedding|fc_hidden)$"
    r"|(?:^|\.)layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)$"
    r"|(?:^|\.)layers\.\d+\.self_attn\.indexer\.index_qk_proj$"
    r"|(?:^|\.)layers\.\d+\.mlp\.shared_expert\.(?:gate_proj|up_proj"
    r"|gate_up_proj|down_proj)$"
)


def _quant_chunk_mxfp4(wf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack one chunk of bf16 rows [n, K] (K % 32 == 0) into the transposed
    mxfp4 pair: packed uint8 [K//2, n], scale uint8 [K//32, n]."""
    n, k = wf.shape
    g = wf.view(n, k // 32, 32)
    absmax = g.abs().amax(dim=-1).clamp_min(1e-30)
    # ceil maps the group max into (3, 6] so no element clamps at the top
    # lattice code (floor leaves the max in [6, 12) -> clamped to 6)
    e = torch.ceil(torch.log2(absmax / 6.0)).clamp(-127.0, 127.0)
    q = g / torch.exp2(e).unsqueeze(-1)
    aq = q.abs().clamp(max=6.0)
    code = torch.bucketize(aq, torch.tensor(
        _E2M1_MIDS, dtype=torch.float32, device=wf.device), right=True)
    neg = (q < 0) & (aq > 0.0)
    nib = torch.where(neg, code + 8, code).to(torch.uint8)  # [n, K]
    # transposed packing: byte [i, r] = K 2i (low) | K 2i+1 (high) of row r
    pairs = nib.view(n, k // 2, 2).permute(1, 0, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    scale = (e + 127.0).to(torch.uint8).t().contiguous()      # [K//32, n]
    return packed.contiguous(), scale


def quant_mxfp4_rtn(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a bf16 [N, K] weight (K % 32 == 0) chunkwise into the transposed
    mxfp4 pair for the W4A16 Triton kernel."""
    n, k = w.shape
    assert k % 32 == 0, f"w13: K={k} not a multiple of the 32-value group"
    dev = w.device
    packed = torch.empty(k // 2, n, dtype=torch.uint8, device=dev)
    scale = torch.empty(k // 32, n, dtype=torch.uint8, device=dev)
    for s in range(0, n, _QUANT_CHUNK):
        t = min(s + _QUANT_CHUNK, n)
        p, sc = _quant_chunk_mxfp4(w[s:t].to(torch.float32))
        packed[:, s:t] = p
        scale[:, s:t] = sc
    return packed, scale


def _dequant_transposed_bf16(packed: torch.Tensor,
                             scale: torch.Tensor) -> torch.Tensor:
    """Exact inverse of :func:`quant_mxfp4_rtn` (fallback path only):
    transposed pair -> bf16 [N, K] weight."""
    lut = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
                       dtype=torch.float32, device=packed.device)
    lo = (packed & 0xF).long()
    hi = (packed >> 4).long()
    idx = torch.stack([lo, hi], dim=1).flatten(0, 1)    # [K//2, 2, n] -> [K, n]
    w = lut[idx]                                        # [K, n]
    s = torch.exp2(scale.float() - 127.0)
    s = s.repeat_interleave(32, dim=0)                  # [K, n]
    return (w * s).t().to(torch.bfloat16).contiguous()  # [n, K]


class DraftMxfp4Method:
    """quant_method replacement: transposed packed pair + Triton W4A16 GEMM.

    Any unexpected shape/dtype/device falls back to the exact dequant +
    ``F.linear`` path (mirrors the W11c lane guards)."""

    def process_weights_after_loading(self, layer) -> None:
        """No-op: the pair is already packed and resident (arm time)."""

    def apply(self, layer, x, bias=None):  # noqa: D102 - seam contract
        w = layer.weight
        s = getattr(layer, "weight_scale", None)
        if (s is None or w.dtype != torch.uint8 or w.ndim != 2
                or x.dtype != torch.bfloat16 or x.device.type != "xpu"
                or w.shape[0] * 2 != x.shape[-1]):
            if w.dtype != torch.uint8:
                return torch.nn.functional.linear(x, w, bias)
            w_bf = _dequant_transposed_bf16(w.data, s.data)
            return torch.nn.functional.linear(x, w_bf, bias)
        from vllm_gaudi.mxfp4_w4a16 import w4a16_mxfp4_linear
        return w4a16_mxfp4_linear(x, w, s, bias)


def arm_draft_mxfp4(model: torch.nn.Module) -> None:
    """Pack the draft's dense bf16 projections to mxfp4 in place.

    Idempotent (uint8 weights are skipped), per-tensor fault-isolated (a
    failed tensor stays bf16), and never raises: the draft must boot.
    """
    subset = _W13
    if subset == "0":
        return
    from vllm.model_executor.utils import replace_parameter

    head_only = subset == "head"
    n_armed = 0
    bytes_before = bytes_after = 0
    for name, mod in model.named_modules():
        if head_only and not name.endswith("lm_head"):
            continue
        if _TARGETS_RE.search(name) is None:
            continue
        w = getattr(mod, "weight", None)
        if (w is None or not isinstance(w, Parameter) or w.dim() != 2
                or w.dtype != torch.bfloat16 or w.shape[1] % 32 != 0):
            continue
        if not hasattr(mod, "quant_method"):
            continue
        try:
            packed, scale = quant_mxfp4_rtn(w.data)
            replace_parameter(mod, "weight", Parameter(
                packed, requires_grad=False))
            mod.weight_scale = Parameter(scale, requires_grad=False)
            mod.quant_method = DraftMxfp4Method()
            n_armed += 1
            bytes_before += w.numel() * 2
            bytes_after += packed.numel() + scale.numel()
        except Exception as e:  # noqa: BLE001 - one bad tensor never blocks
            logger.warning("w13: keep bf16 %s (%s: %s)",
                           name, type(e).__name__, e)
    if n_armed:
        # warning-level: worker processes drop INFO from vllm_gaudi loggers
        logger.warning(
            "W13 draft mxfp4 armed: %d tensors, %.1f MiB bf16 -> %.1f MiB "
            "packed (ratio %.2fx) [IEXP_W13=%s]",
            n_armed, bytes_before / 2**20, bytes_after / 2**20,
            bytes_before / max(1, bytes_after), subset)


# ---------------------------------------------------------------------------
# IEXP_W13_TIMER=1 -- v2: host-wall class patches, zero device interaction.
#
# v1 wrapped the draft module's forward/compute_logits with XPU event pairs;
# the boot-time speculator capture then bypassed the forward wrap (counter
# froze at the 60th call = end of the eager warmup) while the compute_logits
# wrap kept firing 3x/step forever -- 6 event creations + appends per engine
# step measured as a steady +10 ms/token tax at c1.  v2 brackets at the
# PROPOSER level instead, which no graph replay can bypass, using only
# time.perf_counter(): no events, no syncs, nothing captured.
#
# Patched (idempotently, at draft-model load -- before speculator capture):
#   AutoRegressiveSpeculator.propose        once per engine step (driver)
#   AutoRegressiveSpeculator._prefill       draft position 0 routine
#   AutoRegressiveSpeculator._generate_draft  draft positions > 0 (uncaptured
#                                             sizes only; replays skip host)
#   HpuEagleProposer.propose / prepare_attn_metadata  legacy path detector --
#                                             fires only if that path runs
#   GPUModelRunner.execute_model / _sample   c1 verify-side split (fires even
#                                             under XPU graph replay -- these
#                                             are python entries)
#   RejectionSampler.__call__                rejection sampling share
#   ops.qsa.{mqa_paged,select_paged_tokens,
#            sparse_paged_attention,
#            store_cache_rows}               QSA op walls -- uncaptured paths
#                                             only (prefill / no-graph boots)
# ---------------------------------------------------------------------------

_TIMERS: dict[str, dict] = {}


def _install_propose_timer() -> None:
    import functools
    import time as _time

    every = int(os.environ.get("IEXP_W13_TIMER_EVERY", "40"))
    last_bs = [-1]

    def _mk(label: str, driver: bool = False):
        st = {"n": 0, "ms": 0.0, "win_n": 0, "win_ms": 0.0}
        _TIMERS[label] = st

        def deco(fn):
            @functools.wraps(fn)
            def wrapped(*a, **kw):  # noqa: ANN002, ANN003
                t0 = _time.perf_counter()
                out = fn(*a, **kw)
                dt = (_time.perf_counter() - t0) * 1e3
                st["n"] += 1
                st["ms"] += dt
                st["win_n"] += 1
                st["win_ms"] += dt
                if driver and st["n"] % every == 0:
                    parts = []
                    for k2, s2 in _TIMERS.items():
                        if s2["win_n"]:
                            parts.append("%s %.2f ms x%d" % (
                                k2, s2["win_ms"] / s2["win_n"], s2["win_n"]))
                            s2["win_n"] = 0
                            s2["win_ms"] = 0.0
                        else:
                            parts.append("%s -" % k2)
                    logger.warning(
                        "W13 draft timer: [%s] bs=%d",
                        " | ".join(parts), last_bs[0])
                return out
            return wrapped
        return deco

    def _bs_probe(fn):
        # remember the last propose batch size for the print line
        @functools.wraps(fn)
        def wrapped(self, *a, **kw):  # noqa: ANN002, ANN003
            ib = a[0] if a else kw.get("input_batch")
            try:
                last_bs[0] = int(getattr(
                    ib, "num_reqs",
                    getattr(ib, "num_running_seqs", last_bs[0])))
            except Exception:  # noqa: BLE001 - probe only
                pass
            return fn(self, *a, **kw)
        return wrapped

    patched = []

    def _patch(cls, names_drivers):
        for attr, driver in names_drivers:
            fn = getattr(cls, attr, None)
            if fn is None or getattr(fn, "_w13_timed", False):
                continue
            w = _mk(cls.__name__.rsplit(".", 1)[-1] + "." + attr, driver)
            wrapped = w(fn)
            if driver:  # outermost: bs probe then timing
                wrapped = _bs_probe(wrapped)
            wrapped._w13_timed = True
            setattr(cls, attr, wrapped)
        setattr(cls, "_w13_timed", True)
        patched.append(cls.__name__)

    try:  # the live drafter on this stack (boot log: "Capturing model for
        # speculator..."; QSA backend lacks fused multi-step support so it
        # rebuilds attention metadata between draft steps)
        from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator \
            import AutoRegressiveSpeculator as _Spec
        _patch(_Spec, [("propose", True),
                       ("_prefill", False),
                       ("_generate_draft", False)])
    except Exception as e:  # noqa: BLE001
        logger.warning("W13 timer: speculator patch failed (%s: %s)",
                       type(e).__name__, e)
    try:  # legacy fork proposer -- fires only if it actually runs
        from vllm_gaudi.v1.spec_decode.hpu_eagle import HpuEagleProposer as _Hp
        _patch(_Hp, [("propose", True),
                     ("prepare_attn_metadata", False)])
    except Exception as e:  # noqa: BLE001
        logger.warning("W13 timer: hpu eagle patch failed (%s: %s)",
                       type(e).__name__, e)

    # c1 verify-side brackets (same host-wall pattern).  These python
    # entries fire once per engine step even when the target forward is
    # an XPU graph replay, so the propose-driver line splits the step
    # into: draft (propose) / target wall (execute_model - propose -
    # _sample) / sampling (_sample, with the rejection sampler split
    # out).  The engine-step period minus execute_model is scheduler +
    # output-processing turnaround.
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as _Runner
        _patch(_Runner, [("execute_model", False), ("_sample", False)])
    except Exception as e:  # noqa: BLE001
        logger.warning("W13 timer: runner patch failed (%s: %s)",
                       type(e).__name__, e)
    try:  # the fork's runner subclass OVERRIDES execute_model without
        # calling super's python body, so the base-class wrap above never
        # fires on this stack -- wrap the subclass too (idempotent marks
        # are per class; whichever actually runs reports)
        from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner as _FR
        _patch(_FR, [("execute_model", False)])
    except Exception as e:  # noqa: BLE001
        logger.warning("W13 timer: fork runner patch failed (%s: %s)",
                       type(e).__name__, e)
    try:
        from vllm.v1.sample.rejection_sampler import RejectionSampler as _RS
        _patch(_RS, [("__call__", False)])
    except Exception as e:  # noqa: BLE001
        logger.warning("W13 timer: rejection sampler patch failed (%s: %s)",
                       type(e).__name__, e)

    # QSA op entries (module-level; every live call site imports them
    # function-scoped, so a module-attr wrap is seen).  These fire on
    # uncaptured paths (prefill, warmup, capture) and on any no-graph
    # measurement boot; during a c1 decode graph replay they stay silent
    # (replay bypasses python) -- zero signal there is itself the
    # confirmation the step is captured.
    try:
        from vllm_gaudi.xpu.qwen4.ops import qsa as _qops
        for _name in ("qsa_mqa_paged", "qsa_select_paged_tokens",
                      "qsa_sparse_paged_attention", "qsa_store_cache_rows"):
            _fn = getattr(_qops, _name, None)
            if _fn is None or getattr(_fn, "_w13_timed", False):
                continue
            _w = _mk("qsa." + _name, False)
            _wrapped = _w(_fn)
            _wrapped._w13_timed = True
            setattr(_qops, _name, _wrapped)
        patched.append("qsa.ops")
    except Exception as e:  # noqa: BLE001
        logger.warning("W13 timer: qsa ops patch failed (%s: %s)",
                       type(e).__name__, e)

    logger.warning("W13 draft timer installed (v2 host-wall, no events/"
                   "no syncs; print every %d proposes) on %s",
                   every, "+".join(patched) or "nothing")


# ---------------------------------------------------------------------------
# IEXP_W13B=1 -- fused multi-step draft decode for the QSA draft.
#
# W13a v2 ground truth (host-wall propose timer): at c1 the whole draft
# phase costs ~73 ms of the ~90 ms engine step (~81%) while the draft
# forwards themselves are already FULL-graph replays -- the cost is
# AutoRegressiveSpeculator's non-fused loop rebuilding QSA attention
# metadata on the host between every draft step, because
# QSAStateBackend/QSAMetadataBuilder lacks supports_draft_decode_metadata_
# update (serve log: "Fused multi-step draft decode is not supported by
# attention backend(s) QWEN4_EXP_EXP_QSA_STATE; falling back ...").
#
# This patch declares that support and implements it by reconstruction:
# the builder's build() additionally caches a per-metadata relaunch
# closure (the exact _build_qsa_metadata_kernel launch with all
# shape-derived host ints frozen), and update_draft_decode_metadata()
# re-fires that kernel over the same persistent buffers, reading the
# seq_lens that the speculator's _update_draft_inputs_kernel advanced
# device-side.  Every tensor the replay reads keeps its address (W8j
# staging law), so the speculator captures the whole k-step draft loop
# as ONE FULL graph and rebuilds metadata zero times per step at replay.
# The target model's builders share the class patch but never have
# update_draft_decode_metadata called on them (speculator-only API), and
# the per-metadata closure keeps target builds from leaking into draft
# state.
# ---------------------------------------------------------------------------

_W13B_REL: dict[int, object] = {}   # id(md) -> closure (slots fallback)
_W13B_KEEPALIVE: list[object] = []


def _install_fused_draft() -> None:
    import math

    try:
        from vllm.models.qwen4_exp.common import qsa_cache as qc
    except Exception as e:  # noqa: BLE001 - image layout drift: stay eager
        logger.warning("W13b unavailable: qsa_cache import failed (%s: %s)",
                       type(e).__name__, e)
        return
    Builder = getattr(qc, "QSAMetadataBuilder", None)
    kernel = getattr(qc, "_build_qsa_metadata_kernel", None)
    pdl = getattr(qc, "_metadata_launch_pdl", None)
    if Builder is None or kernel is None or getattr(
            Builder, "_w13b_patched", False):
        if Builder is not None and getattr(Builder, "_w13b_patched", False):
            return
        logger.warning("W13b unavailable: QSAMetadataBuilder symbols missing")
        return

    def _ceil_log2(n: int) -> int:
        return (n - 1).bit_length() if n > 1 else 0

    def _make_relaunch(self, md, cam):
        """Freeze the build_qsa_metadata_triton launch for this metadata.

        Mirrors the image's launch argument-for-argument; everything host-
        readable is captured here (build time), so the relaunch is a pure
        device kernel launch -- capture-safe and replay-stable."""
        num_tokens = int(cam.num_actual_tokens)
        num_reqs = int(cam.query_start_loc.shape[0]) - 1
        build_k = (not self.is_circular_buffer) and self.compress_ratio != 1
        if num_tokens == 0 and not build_k:
            return lambda: None
        num_mapped = int(cam.query_start_loc_cpu[-1])
        block_table = cam.block_table_tensor
        if build_k:
            max_work = int(md.k_work_metadata.shape[0])
            scan = 1 << _ceil_log2(int(self.request_capacity))
            k_arg = md.k_work_metadata
        else:
            max_work = 0
            scan = 1
            k_arg = None
        steps = _ceil_log2(num_reqs)
        grid = (max((num_tokens + 127) // 128,
                    (max_work + 255) // 256 if build_k else 0, 1),)
        out_slot = self.slot_mapping_buffer[:num_tokens]
        launch_pdl = bool(pdl()) if callable(pdl) else False

        def _relaunch():
            kernel[grid](
                cam.query_start_loc, cam.seq_lens, cam.slot_mapping,
                block_table,
                md.token_to_req, md.logical_positions, md.visible_blocks,
                out_slot,
                k_arg,
                block_table.stride(0), block_table.stride(1),
                num_reqs, num_mapped, num_tokens, max_work,
                steps, steps,
                int(self.storage_block_size), int(self.compress_ratio),
                0 if not self.is_circular_buffer
                else int(self.kv_cache_spec.block_size),
                int(block_table.shape[1]),
                launch_pdl=launch_pdl,
                TOKEN_BLOCK_SIZE=128,
                REQUEST_SCAN_SIZE=scan,
                WORK_BLOCK_SIZE=256,
                num_warps=4,
            )
        return _relaunch

    def _build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        md = Builder.__dict__["_w13b_orig_build"](
            self, common_prefix_len, common_attn_metadata, fast_build)
        try:
            rel = _make_relaunch(self, md, common_attn_metadata)
            try:
                setattr(md, "_w13b_relaunch", rel)
            except Exception:  # noqa: BLE001 - slots dataclass: dict path
                _W13B_REL[id(md)] = rel
                _W13B_KEEPALIVE.append(md)
        except Exception as e:  # noqa: BLE001 - exotic shape: this metadata
            # simply has no closure; update() raises if the speculator ever
            # selects it, aborting fused capture instead of replaying stale
            # state (boot falls back to the eager capture path).
            logger.warning("W13b: no relaunch for this shape (%s: %s)",
                           type(e).__name__, e)
        return md

    def _update(self, metadata):
        rel = getattr(metadata, "_w13b_relaunch", None)
        if rel is None:
            rel = _W13B_REL.get(id(metadata))
        if rel is None:
            raise RuntimeError(
                "W13b: metadata without a relaunch closure entered the "
                "fused draft loop (refusing to replay stale QSA state)")
        rel()

    Builder._w13b_orig_build = Builder.build
    Builder.build = _build
    Builder.update_draft_decode_metadata = _update
    Builder.supports_draft_decode_metadata_update = True
    Builder._w13b_patched = True
    logger.warning(
        "W13b fused draft decode armed: QSAMetadataBuilder declares "
        "supports_draft_decode_metadata_update; speculator will fuse the "
        "k-step draft loop into one FULL graph [IEXP_W13B=1]")


def _prewarm_fused_topk() -> None:
    """W13K: compile the fused topk+expand at serve shapes BEFORE any cold
    pass or graph capture runs.

    Boots w13j 1/3/4 hung at W8b cold-pass layer 2 with the fused path on:
    the Triton JIT (+ device module create) inside the cold pass never
    completed its first launch.  Offline (b70_probe11/12) every shape
    compiles in ~7 s and runs clean, so pre-warming at import removes the
    only serve-context difference we can control.
    """
    if os.environ.get("IEXP_QSA_FUSED_TOPK", "1") != "1":
        return
    try:
        from .ops import qsa as _q
        for rows in (513, 64, 8, 4):
            logits = torch.rand((rows, 8192), device="xpu")
            visible = torch.full((rows,), 19, dtype=torch.int32,
                                 device="xpu")
            qpos = torch.full((rows,), 73, dtype=torch.int64, device="xpu")
            seq = torch.zeros((1,), dtype=torch.int32, device="xpu")
            t2r = torch.zeros((rows,), dtype=torch.int32, device="xpu")
            out = torch.empty((rows, 67), dtype=torch.int32, device="xpu")
            _q._qsa_topk_expand_xpu(logits, visible, qpos, seq, t2r,
                                    64, 4, out)
        torch.xpu.synchronize()
        logger.info("W13K fused topk pre-warmed at serve shapes "
                    "(rows 513/64/8/4, COLUMNS 8192)")
    except Exception as e:  # noqa: BLE001 - never block a boot
        logger.warning("W13K fused topk prewarm failed (%s: %s)",
                       type(e).__name__, e)


def maybe_arm_draft_mxfp4(model: torch.nn.Module) -> None:
    """Seam called at the end of ``Qwen4ExpMTP.load_weights``."""
    if _W13 != "0":
        try:
            arm_draft_mxfp4(model)
        except Exception as e:  # noqa: BLE001 - never block a boot
            logger.warning("W13 arm failed, draft stays bf16 (%s: %s)",
                           type(e).__name__, e)
    try:
        _prewarm_fused_topk()
    except Exception as e:  # noqa: BLE001
        logger.warning("W13K prewarm wrapper failed (%s: %s)",
                       type(e).__name__, e)
    if _W13_TIMER:
        try:
            _install_propose_timer()
        except Exception as e:  # noqa: BLE001
            logger.warning("W13 timer install failed (%s: %s)",
                           type(e).__name__, e)
    if _W13B:
        try:
            _install_fused_draft()
        except Exception as e:  # noqa: BLE001 - never block a boot
            logger.warning("W13b install failed, draft stays per-step "
                           "(%s: %s)", type(e).__name__, e)
