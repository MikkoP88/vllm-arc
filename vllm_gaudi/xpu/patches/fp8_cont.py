# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fp8-KV continuation override: the r298 lever, in-tree.

Evidence chain (all banked):

- r296 (results/2026-11-30-p649-r296-burst-analysis): the fp8-KV lanes'
  prefill-attention cost fits a*ctx + b*ctx^2 with b ~ 2x the MX-KV lanes'
  (q-lane 2.69-2.92e-9 vs 1.47-1.53e-9 s/token^2, identical linear terms).
- r297 (results/2026-11-30-p649-r297-prefill-path-read): the gap is the
  kernel path, LMC-free, not byte width.
- r298 (results/2026-11-30-p649-r298-kernel-probe): fp8_e4m3 KV routes to
  the STANDARD FlashAttention backend on a paged fp8 pool (never
  TurboQuant); the A/B probe measured fp8 over the whole MX continuation
  pipeline at 1.90-1.93x per rung with paging FREE (paged-fp16 == dense-fp16
  within 2.3%) and the MX pre-stages at 1.1% of lane cost -- the entire 2x
  is the IN-KERNEL fp8 dtype path of the paged-fp8 flash walk (reads half
  the bytes at 2x the time: conversion-bound, the Xe2 no-native-FP8-dot
  law). The probe's dense-fp16 lane is BYTE-EXACT against the paged-fp8
  lane (value cells 0.00000 at rungs 8192/16384, SDPA concurrence).

So: dequant the cached fp8 prefix to an fp16 workspace, concatenate the raw
live chunk, and run the dense-varlen flash -- the exact structure the MX
backend proves (engine.py _continuation_prefill, PR #217/#259 lineage).
The first chunk (cached_len == 0) skips the pool read entirely (the MX
first-chunk fast path form). DECODE IS UNTOUCHED: the override gates on
q_len >= _CONT_MIN_Q_LEN (single-sequence chunked prefill only) and every
other shape falls back to the wheel's paged path -- spec-decode, mixed
batches, cascade, windows, non-causal all inherit the wheel behavior.

Enabled only when ArcXpuPlatform.get_attn_backend_cls routes fp8_e4m3 to
this backend (ARC_FP8_CONT=1); the default remains the pristine wheel.
"""

from __future__ import annotations

import torch
from vllm._xpu_ops import xpu_ops
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
)

# House convention (launch-3 lesson): the plugin's loggers live under the
# configured "vllm" logger tree as "vllm.platforms.arc" -- a bare
# init_logger(__name__) creates a top-level "vllm_gaudi..." logger OUTSIDE
# that tree (the dictConfig configures only "vllm"), so INFO records fall
# through to the handlerless root and are silently dropped: the impl
# census line never printed in launch-3 even while the impl ran.
logger = init_logger("vllm.platforms.arc")

# Chunked-prefill continuation threshold, mirroring the wheel TQ
# continuation/decode split (_CONTINUATION_DECODE_THRESHOLD = 128): at or
# above it a single-sequence batch is a prefill chunk (MNBT = 8192 on our
# lanes) and the pre-stage amortizes (the r298 bound: <= 1.1% of lane
# cost); below it (decode, spec-decode drafts) the wheel paged path runs
# untouched -- the r296 gap attribution is the PREFILL quadratic.
_CONT_MIN_Q_LEN = 128

_FP8_KV_DTYPES = ("fp8", "fp8_e4m3")


def _descale(scale: torch.Tensor, hk: int, dtype: torch.dtype) -> torch.Tensor:
    """A rank-3-safe descale view for the (cached_len, hk, d) prefix buffer.

    The wheel expands _k_scale/_v_scale to (n_seq, num_kv_heads) inside its
    kernel (broadcast rules are rank-free there); out of kernel, an
    in-place mul_ requires the joint broadcast to match the buffer's shape
    INCLUDING rank, so the scale must arrive as 0-dim (scalar storage) or
    (hk, 1, 1) (per-head storage) -- never a 4D view (see _dense_continuation).
    """
    s = scale.to(dtype)
    return s.view(()) if s.numel() == 1 else s.reshape(hk, 1, 1)


class Fp8ContAttentionBackend(FlashAttentionBackend):
    """The wheel's FlashAttention backend with the dense-fp16 prefill override.

    Everything but the impl class is inherited: the fp8 pool geometry, the
    metadata builder, the name (FLASH_ATTN), the dtype admissions. The
    override is an implementation choice for the SAME cache format, not a
    new backend family -- the platform routes to it only under
    ARC_FP8_CONT=1.
    """

    @staticmethod
    def get_impl_cls() -> type[Fp8ContAttentionImpl]:
        return Fp8ContAttentionImpl


class Fp8ContAttentionImpl(FlashAttentionImpl):
    """fp8_e4m3 KV with chunked prefill on the dense-fp16 flash lane.

    forward() gates on the r298-proven continuation shape (one sequence,
    plain causal, window-free, q_len >= 128, no padding, no cascade /
    mm-prefix / rswa / dynamic-causal, no fused output quant) and runs the
    dequant-prefix + raw-live-chunk + dense-varlen-flash sequence; every
    other call inherits the wheel's paged-fp8 path unchanged.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Lazily-built int32 cu_seqlens pair (the MX engine's _cu_2 idiom:
        # allocate once per impl, mutate the tail per call -- no per-call
        # H2D tensor construction on the hot path).
        self._cu_q = None
        self._cu_k = None
        logger.info_once(
            "Using fp8 continuation override (%s KV: dense fp16 chunked prefill, decode untouched).",
            self.kv_cache_dtype,
        )

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is None and output_block_scale is None and self._can_override(attn_metadata):
            return self._dense_continuation(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
            )
        return super().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )

    def _can_override(self, attn_metadata) -> bool:
        """True only on the probe-proven continuation shape.

        Attribute reads only (ints and .shape) -- no .item() on device
        tensors (the D2H-sync hot-path trap); max_query_len / max_seq_len /
        num_actual_tokens are scheduler-side ints.
        """
        if attn_metadata is None:
            return False  # profiling run -> wheel's fill_(0)
        if self.kv_cache_dtype not in _FP8_KV_DTYPES:
            return False
        if attn_metadata.use_cascade:
            return False
        if attn_metadata.causal is not True:
            return False  # not plain causal (False or a per-seq tensor)
        if self.sliding_window[0] >= 0:
            return False  # windowed layers keep the wheel path
        if attn_metadata.mm_prefix_query_range_tensor is not None:
            return False
        if attn_metadata.rswa_prefix_lens is not None:
            return False
        if attn_metadata.query_start_loc.shape[0] != 2:
            return False  # multi-sequence batch -> wheel path
        q_len = attn_metadata.max_query_len
        seq_len = attn_metadata.max_seq_len
        if q_len < _CONT_MIN_Q_LEN or seq_len < q_len:
            return False
        if attn_metadata.num_actual_tokens != q_len:
            return False  # padded batch -> wheel path
        # A continuation without a block table (never seen on the DECODER
        # path) falls back too.
        return not (seq_len > q_len and attn_metadata.block_table is None)

    def _dense_continuation(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Dequant the cached fp8 prefix, concatenate the live chunk, flash.

        The pool layout is the wheel flash form: (num_blocks, num_kv_heads,
        block_size, 2*head_size) byte-typed, K then V along the last dim --
        the same view chain the wheel's forward walks (transpose(1,2) then
        split), here materialized once into the fp16 workspace instead of
        converted per element inside the flash kernel.
        """
        q_len = attn_metadata.max_query_len
        seq_len = attn_metadata.max_seq_len
        cached_len = seq_len - q_len
        q = query[:q_len]
        qdtype = query.dtype
        device = query.device
        hk = key.shape[1]
        d = self.head_size

        if cached_len == 0:
            # First chunk: the raw live K/V, no pool read (the MX
            # first-chunk fast path -- the wheel instead re-reads its own
            # just-stored quantized copy at the fp8 rate).
            k_full = key[:q_len]
            v_full = value[:q_len]
        else:
            block_size = kv_cache.shape[2]
            num_blocks = (seq_len + block_size - 1) // block_size
            rows = attn_metadata.block_table[0, :num_blocks].to(torch.long)
            blk = kv_cache[rows]
            # The gather result is contiguous: the fp8 view is valid here
            # (it is NOT valid after the transpose below).
            blk = blk.view(current_platform.fp8_dtype())
            blk = blk.transpose(1, 2)  # (num_blocks, block_size, hk, 2*d)
            k8, v8 = blk.split(d, dim=-1)  # fp8 views, stride-cast below
            flat = num_blocks * block_size
            # .to() materializes contiguous (nb, block_size, hk, d) buffers
            # in logical token order -- the block table maps sequence
            # position [j*bs, (j+1)*bs) to row j, so the (nb, bs) flatten
            # IS the token order.
            k_pre = k8.to(qdtype).reshape(flat, hk, d)[:cached_len]
            v_pre = v8.to(qdtype).reshape(flat, hk, d)[:cached_len]
            # Apply the per-tensor descales out of kernel (the wheel paged
            # path expands them inside). _k_scale must expand to
            # (n_seq, num_kv_heads) per the wheel's contract, so its
            # storage is one of () / (1,) / (hk,) / (1, hk) -- and an
            # out-of-kernel in-place mul_ is RANK-STRICT: the joint
            # broadcast shape must equal self's shape including rank.
            # Launch-3 crashed both workers here: view(1, -1, 1, 1) built a
            # rank-4 joint [1, cached, hk, d] against the rank-3 k_pre
            # (RuntimeError: output [6656, 2, 256] doesn't match the
            # broadcast shape [1, 6656, 2, 256]) on the first continuation
            # chunk of the engine's own warmup. 0-dim for scalar storage,
            # (hk, 1, 1) for per-head: both give a rank-3 joint; the qdtype
            # cast still satisfies the in-place promotion rule, and the
            # descale is exact on the uncalibrated fp8_e4m3 lane (1.0).
            k_pre.mul_(_descale(layer._k_scale, hk, qdtype))
            v_pre.mul_(_descale(layer._v_scale, hk, qdtype))
            k_full = torch.empty(seq_len, hk, d, dtype=qdtype, device=device)
            v_full = torch.empty_like(k_full)
            k_full[:cached_len] = k_pre
            k_full[cached_len:] = key[:q_len]
            v_full[:cached_len] = v_pre
            v_full[cached_len:] = value[:q_len]

        if self._cu_q is None:
            self._cu_q = torch.zeros(2, dtype=torch.int32, device=device)
            self._cu_k = torch.zeros(2, dtype=torch.int32, device=device)
        self._cu_q[1:2] = q_len
        self._cu_k[1:2] = seq_len

        # The probe's make_dense form, byte-for-byte (r298 value cells
        # 0.00000 vs the paged-fp8 lane): cu_seqlens_k (no block table),
        # out allocated inside, fa_version=2, no descales.
        out = xpu_ops.flash_attn_varlen_func(
            q=q,
            k=k_full,
            v=v_full,
            out=None,
            cu_seqlens_q=self._cu_q,
            max_seqlen_q=q_len,
            cu_seqlens_k=self._cu_k,
            max_seqlen_k=seq_len,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=None,
            window_size=None,
            softcap=0.0,
            scheduler_metadata=None,
            fa_version=2,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            dynamic_causal=None,
            num_splits=0,
            s_aux=None,
            mask_mod=None,
            aux_tensors=None,
        )
        output[:q_len].view(q_len, *out.shape[1:]).copy_(out)
        return output
