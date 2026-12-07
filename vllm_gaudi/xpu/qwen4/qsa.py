# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/xpu/qsa.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: the vllm_gaudi.models.qwen4_exp self-path -> vllm_gaudi.xpu.qwen4 (the flattened port path; 1 line).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Intel XPU QSA owner with Triton kernels.

The main K/V cache is BF16 or FP8-E4M3 (``--kv-cache-dtype fp8_e4m3``): the
inherited ``reshape_and_cache_flash`` quantizes at write with the layer's
``_k_scale``/``_v_scale`` buffers and the sparse kernel widens and descales
each tile at read — the radiance fp8-KV posture ported to XPU. Compute inside
the QSA kernels stays BF16; an fp16 model dtype casts at the owner boundary.

r375 (P7.6(e)) adds the packed mxfp8 mode (``--kv-cache-dtype mxfp8`` — the
same CLI surface the dense MX lane rides; the platform patches the
CacheDType Literal at register time): ONE uint8 slot row per (token,
kv-head) carries K + V E4M3 bytes with inline E8M0 group scales (mx_layout
the byte-geometry source of truth).  The store routes to the dense lane's
``triton_mx_store`` (bit-exact at this geometry, the r374 P3 proof) and the
sparse kernel decodes every tile in place — NO per-layer scales anywhere
(the scale-free law, the r374 P7 record).

r376 (P7.6(f)) adds mxk8v4 to the same packed mode — the champion
candidate: K stays e4m3, V drops to e2m1 nibbles (slot 400 B at D=256,
the 0.78125x champion arithmetic; the V decode takes the dense lane's
certified nibble-unpack branch, the r374 P8A cycle bit-exact at this
geometry).  The store and the spec are FORMAT-PARAMETRIC already (the
dense ``triton_mx_store`` infers the format from the slot width; the
spec's ``state_content_bytes`` derives from mx_layout), so the only
wiring is the V-side decode leg.  Default cache dtypes stay
byte-identical (unset = the donor behavior verbatim).

r377 (P7.6(g)) adds mxfp4 — the max-capacity rung completing the
parity menu's KV half: BOTH sides drop to e2m1 nibbles (slot 272 B at
D=256 = 0.53125x the fp8 slot; the K decode takes the dense kernel's
certified K4 join form in the (BLOCK_N, HEAD_DIM) orientation with
tl.trans for the scores dot, and the V region start moves up by D//2
— the dense kernel's own v_off line).  Same CLI surface, same
scale-free law, store and spec stay format-parametric.  The 4-bit-K
QUALITY question is this lane's own to measure (the P7.8 faces — the
dense lane's recorded 4-bit-K degradation does not transfer across
families; mx_layout's docstring carries the dense-side caveat as the
recorded precedent, not this lane's verdict).
"""

from __future__ import annotations

import os
from typing import ClassVar, cast

import torch
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.platforms import current_platform
from vllm.logger import logger
from vllm.models.qwen4_exp.common.qsa_cache import QSAForwardMetadata
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
    weak_ref_tensor,
)

# r375 (P7.6(e)): the packed MX main-KV formats THIS family accepts —
# mxfp8 lands at r375 (the fidelity format, every mechanism r374-proven);
# r376 (P7.6(f)) adds mxk8v4 (the champion candidate: K stays e4m3,
# V drops to e2m1 nibbles — the 0.78125x slot, the quality-doctrine mix;
# the r374 P8A store+decode cycle already bit-exact at this geometry);
# r377 (P7.6(g)) adds mxfp4 (max capacity: BOTH sides e2m1 nibbles —
# the 272 B slot at D=256, 0.53125x; the r374 P8A mxfp4 store+decode
# cycle bit-exact at this geometry, the K leg the dense kernel's
# certified K4 join form with tl.trans for the scores dot).
# Selection rides --kv-cache-dtype (the dense MX lane's own surface — the
# platform appends these strings to the wheel's CacheDType Literal at
# register time, platform.py's P6.47 leg-B patch); the mode branches
# INSIDE this existing backend, never a new registry member (the r373
# 5d routing law).  The construction-time record (owner __init__, once
# per worker process — the indexer_qsa.py:221 latch idiom) proves the
# resolved posture in the engine's voice x2 ranks at TP2.
QSA_MX_KV_DTYPES = ("mxfp8", "mxk8v4", "mxfp4")
_mx_kv_dtype_recorded = False

try:
    # W8c-2 (historical): the QSA transaction had to run as an eager break
    # during breakable XPU graph capture because the indexer metadata path
    # branched on device data via torch.equal, which host-syncs and cannot
    # record.  W8c-3 fixed that guard (indexer_qsa._metadata probes only on
    # CPU tensors), so the transaction now records into the piecewise graph
    # by default; _qsa_try_break keeps the eager-break machinery alive
    # behind IEXP_QSA_EAGER_BREAK=1.  Implemented in-body rather than via
    # stock's eager_break_during_capture decorator because custom-op schema
    # inference evals annotation strings in the registered function's
    # globals -- a wrapper defined in another module cannot resolve qsa.py's
    # LayerNameType alias.
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture as _BreakableCUDAGraphCapture,
    )
except ImportError:  # pragma: no cover - builds without breakable graphs
    _BreakableCUDAGraphCapture = None  # type: ignore[assignment]

# First-replay diagnostics (W8c-2): counts QSA eager-break entries so a
# graphs-on hang pinpoints the segment family that never drains.
_W8C_TRACE_N = 0
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    get_kv_quant_mode,
)

from . import model
from .indexer_qsa import QSAIndexer


class Qwen4ExpQSAMetadataBuilder(FlashAttentionMetadataBuilder):
    """Flash metadata supporting uniform decode and target-verify graphs."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH


class Qwen4ExpQSAFlashAttentionBackend(FlashAttentionBackend):
    """FullAttentionSpec backend used by the merged QSA owner."""

    # Compute inside the QSA kernels is BF16 (the radiance law: the query
    # dtype stays bf16 whatever the model runs); an fp16 model dtype casts at
    # the owner boundary. The main KV cache is BF16, or E4M3 codes with one
    # descale per layer under --kv-cache-dtype fp8_e4m3 (written by the
    # inherited reshape_and_cache_flash quantize, read by the sparse kernel's
    # widen-and-descale tiles).
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.bfloat16,
        torch.float16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        # r375 (P7.6(e)): the packed mxfp8 main-KV mode — the QSA
        # family's own MX branch (the dense MX backend is NOT this
        # model's vehicle; the hybrid pins THIS backend per layer, so
        # the menu extension here is what lets the selector accept the
        # MX string for the qwen4 lane).
        "mxfp8",
        # r376 (P7.6(f)): the champion candidate — same selection
        # surface, V-side 4-bit; the construction record renders
        # page_bytes at the PRE-alignment block size (the phase-truth
        # law, the r375 rung's own law: 64 x 1 x 400 = 25600).
        "mxk8v4",
        # r377 (P7.6(g)): the max-capacity format — BOTH sides 4-bit;
        # same phase-truth law: 64 x 1 x 272 = 17408 at the record.
        "mxfp4",
    ]

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAFlashAttentionImpl]:
        return Qwen4ExpQSAFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAMetadataBuilder]:
        return Qwen4ExpQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen4ExpQSAFlashAttentionImpl(FlashAttentionImpl):
    """Run paged sparse GQA with the QSA Triton kernel."""

    supports_dcp: bool = False
    supports_pcp: bool = False
    # W10 dense fast path: latched off for the process after the first
    # uncompiled-shape RuntimeError from the native flash wrapper.
    _dense_dead: bool = False
    # r375 (P7.6(e)): the packed mxfp8 main-KV mode flag — derived from
    # the cache dtype string at construction (both construction paths go
    # through __init__), so every forward can branch on it.
    mx_m8: bool = False
    # r376 (P7.6(f)): the V-side 4-bit flag — mxk8v4 rides the SAME
    # packed mode (ONE uint8 pool, inline E8M0 decode, scale-free), with
    # the V region at e2m1 nibbles: the kernel's V decode branches on
    # this while K stays e4m3 (the only K/V layout difference between
    # the two formats, mx_layout the byte-geometry source of truth).
    mx_v4: bool = False
    # r377 (P7.6(g)): the K-side 4-bit flag — mxfp4 packs BOTH sides
    # as e2m1 nibbles (the V leg rides mx_v4; the K leg is this flag),
    # so the kernel's K decode takes the dense kernel's certified K4
    # join form and the V region start moves up by D//2 (the dense
    # kernel's own v_off line, mx_layout the byte-geometry source of
    # truth).
    mx_k4: bool = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not is_flash_attn_varlen_func_available():
            raise NotImplementedError("Qwen4Exp QSA requires FlashAttention")
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if self.kv_cache_dtype in QSA_MX_KV_DTYPES:
            # r375 (P7.6(e)): the mxfp8 packed main-KV mode — the read
            # routes the ONE uint8 pool view through the sparse kernel's
            # inline E8M0 decode (scale-free); the dense fast path and
            # the fp8 widen are MX-gated OFF (the IEXP_QSA_DENSE
            # landmine, the r373 5b record — this rung's FIRST
            # correctness gate).
            self.mx_m8 = True
            # r376 (P7.6(f)): mxk8v4 — the V-side 4-bit decode leg
            # (the r374 P8A cycle bit-exact at this geometry).  mxfp8
            # keeps the flag False, so the mxfp8 call bytes are
            # unchanged (the default-identical law).  r377a: mxfp4
            # sets this flag TOO — its V side IS the MX_V4 nibble
            # branch at the mxfp4 offsets (the dispatcher's contract,
            # and this module's own mx_k4 commentary above).  The
            # first p74h leg crashed boot-loud on the impossible-pair
            # refusal: the too-narrow derivation sent mx_v4=False with
            # mx_k4=True, and the refusal (rightly) refused — the
            # defect was a FORM-invisible cross-file flag-contract
            # mismatch, caught by the engine's own warmup, never by
            # silent garbage.
            self.mx_v4 = self.kv_cache_dtype in ("mxk8v4", "mxfp4")
            # r377 (P7.6(g)): mxfp4 — the K-side 4-bit decode leg (the
            # r374 P8A mxfp4 cycle bit-exact at this geometry).  The
            # default-identical law holds per flag: every landed format
            # keeps the flags it does not use False, so the mxfp8 and
            # mxk8v4 call bytes are unchanged.
            self.mx_k4 = self.kv_cache_dtype == "mxfp4"
        else:
            self.mx_m8 = False
            self.mx_v4 = False
            self.mx_k4 = False
            if self.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
                raise NotImplementedError(
                    "Qwen4Exp QSA requires a BF16 or FP8-E4M3 main KV cache"
                )
        self.supports_quant_query_input = False

    def forward_qsa(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("QSA does not support fused output quantization")
        if self.alibi_slopes is not None or self.sinks is not None:
            raise NotImplementedError("QSA does not support ALiBi or attention sinks")
        if self.sliding_window != (-1, -1):
            raise NotImplementedError("QSA does not support sliding-window attention")

        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        if self.mx_m8:
            # r375 (P7.6(e)): the packed MX main-KV read.  ONE uint8
            # pool view serves K and V: the pool binds HND
            # [pages, Hk, tokens, slot] and the kernels walk NHD — the
            # same transpose(1, 2) the bf16/fp8 path applies before its
            # split, minus the split (each slot row carries K, its E8M0
            # group scales, V, and V's scales; the kernel derives the V
            # byte offsets from the mx_layout geometry).  No descale
            # buffers: the E8M0 group scales travel in-slot (the
            # scale-free law, the r374 P7 record).
            # canonicalize_singleton_dim_strides is deliberately skipped:
            # the Hk axis is arithmetically dead in the kernel
            # (kv_head == 0 at every legal TP split for this model), and
            # a stride fix-up that materialized a copy on a cache view
            # would be a correctness hazard, not a convenience.
            if query.dtype == torch.float16:
                query = query.to(torch.bfloat16)
            if query.dtype != torch.bfloat16:
                raise NotImplementedError("Qwen4Exp QSA computes in BF16")
            pool = kv_cache.transpose(1, 2)
            if pool.dtype != torch.uint8:
                raise NotImplementedError(
                    "Qwen4Exp QSA mxfp8 main KV cache must bind a uint8 pool"
                )
            from .ops.qsa import qsa_sparse_paged_attention

            qsa_sparse_paged_attention(
                query[:num_tokens],
                pool,
                pool,
                logical_indices,
                attn_metadata.block_table,
                token_to_req,
                output[:num_tokens],
                k_scale=None,
                v_scale=None,
                mx_m8=True,
                mx_v4=self.mx_v4,
                mx_k4=self.mx_k4,
            )
            return output
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        # The sparse kernel computes in BF16: an fp16 model dtype casts its
        # query on the way in (the output keeps the model's fp16 buffer).
        # BF16 or E4M3 cache codes are both fine — the kernel widens and
        # descales fp8 tiles itself using the layer's scale buffers.
        if query.dtype == torch.float16:
            query = query.to(torch.bfloat16)
        if query.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA computes in BF16")
        # vLLM 0.30 stores an fp8 KV cache as raw uint8 codes; reinterpret as
        # E4M3 for the sparse kernel exactly like the write-side wrapper does
        # before its launch (same-byte view, strides preserved).
        if (
            self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            and key_cache.dtype == torch.uint8
        ):
            key_cache = key_cache.view(torch.float8_e4m3fn)
            value_cache = value_cache.view(torch.float8_e4m3fn)
        if key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16 or FP8-E4M3 main KV cache"
            )

        from .ops.qsa import qsa_sparse_paged_attention

        # W10 dense prefill fast path (w9g probe, /root/build/w9g_dense.py):
        # when a request's context fits the indexer budget (2048 tokens =
        # 512 groups x 4), the selection covers [0, qp+1) completely with no
        # duplicates, so QSA is EXACTLY dense causal paged attention
        # (maxabs 2.4e-4 = bf16 ULP against the sparse kernel).  The
        # platform flash kernel runs that 3.6x faster at chunk shapes; the
        # sparse Triton kernel keeps every decode-class step (0.56 vs
        # 6.08 ms there) and therefore everything under graph capture.
        # IEXP_QSA_DENSE=1 enables; >64 rows AND max_query_len > 16 =
        # real prefill chunks only (draft iters are q<=3, verify is q=4,
        # warmup spec batches are N x 4 — all excluded, so the wrapper's
        # spec fast path (uniform q_len <= 16 -> split-K decode kernel,
        # not compiled for GQA 12:1 / hd 256 / fp8) is unreachable and NO
        # boot env is needed; W10c proved VLLM_XPU_SPEC_DECODE_MAX_QLEN=1
        # alone costs c1 +14 ms TPOT by starving q 2..4 calls of the fast
        # split-K kernel).  Any other uncompiled shape raises during
        # host-side config lookup, which latches a permanent fallback to
        # the sparse kernel (server never dies on this route).
        # MX main-KV (r375, P7.6(e)): NEVER taken under the packed mode —
        # flash_attn_varlen has no packed-slot cache-dtype term and would
        # read MX bytes as values (the r373 5b landmine).  The query/
        # output bf16 conditions below cannot see the cache dtype; the
        # mode's early return above makes this block unreachable under
        # MX — the rung's FIRST correctness gate.
        if (
            os.environ.get("IEXP_QSA_DENSE", "0") == "1"
            and not Qwen4ExpQSAFlashAttentionImpl._dense_dead
            and num_tokens > 64
            and attn_metadata.max_query_len > 16
            and attn_metadata.max_seq_len <= 2048
            and query.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
        ):
            try:
                from vllm.v1.attention.backends.fa_utils import (
                    flash_attn_varlen_func as _fa_varlen,
                )

                _fa_varlen(
                    q=query[:num_tokens],
                    k=key_cache,
                    v=value_cache,
                    out=output[:num_tokens],
                    cu_seqlens_q=attn_metadata.query_start_loc,
                    max_seqlen_q=attn_metadata.max_query_len,
                    max_seqlen_k=attn_metadata.max_seq_len,
                    softmax_scale=self.scale,
                    causal=True,
                    block_table=attn_metadata.block_table,
                    seqused_k=attn_metadata.seq_lens,
                    k_descale=layer._k_scale,
                    v_descale=layer._v_scale,
                )
                return output
            except RuntimeError:
                Qwen4ExpQSAFlashAttentionImpl._dense_dead = True

        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            output[:num_tokens],
            k_scale=layer._k_scale,
            v_scale=layer._v_scale,
        )
        return output


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA index side branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        # BF16 is the designed compute precision (and what the checkpoint
        # stores); fp16 is accepted with casts at the owner boundary. The
        # main KV cache adds FP8-E4M3 codes with per-layer descales — the
        # radiance fp8-KV posture (E4M3 storage, calibrated scales defaulting
        # to 1.0 until a scale sidecar loads).
        if model_config.dtype not in (torch.bfloat16, torch.float16):
            raise NotImplementedError("Qwen4Exp QSA runs in BF16 or FP16")
        if cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            # r375 (P7.6(e)) / r376 (P7.6(f)) / r377 (P7.6(g)): the
            # packed MX main-KV formats join the accepted set here too
            # (all three menu sites extend per format, the r373 D5
            # record); the tuple rides every landing.
            *QSA_MX_KV_DTYPES,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16 or FP8-E4M3 main KV cache"
            )
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if self.dual_chunk_attention_config is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support dual-chunk RoPE")
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and text_only
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_config.cache_dtype
        if self.kv_cache_dtype in QSA_MX_KV_DTYPES:
            # r375 (P7.6(e)) / r376 (P7.6(f)) / r377 (P7.6(g)): the
            # packed MX main-KV mode.  The pool is ONE uint8 slot row
            # per (token, kv-head) — K + V element bytes per mx_layout's
            # format geometry (mxfp8: both e4m3; mxk8v4: K e4m3,
            # V e2m1 nibbles; mxfp4: both e2m1 nibbles) with inline E8M0
            # group scales; slot bytes DERIVED from the parametric
            # source (mx_layout), never a transcribed constant (the
            # r374 P1 display-slip law).  The wheel's
            # kv_cache_dtype_str_to_dtype cannot parse the packed
            # formats (the dense MX lane bypasses it the same way): the
            # storage dtype is uint8 and the geometry is mx_layout's.
            from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes

            self.mx_m8 = True
            self.mx_slot_bytes = slot_bytes(self.head_dim, self.kv_cache_dtype)
            self.kv_cache_torch_dtype = torch.uint8
            global _mx_kv_dtype_recorded
            if not _mx_kv_dtype_recorded:
                _mx_kv_dtype_recorded = True
                logger.info(
                    "QSA main-KV cache: format=%s slot_bytes=%d "
                    "page_bytes=%d source=cache_dtype",
                    self.kv_cache_dtype,
                    self.mx_slot_bytes,
                    cache_config.block_size
                    * self.num_kv_heads
                    * self.mx_slot_bytes,
                )
        else:
            self.mx_m8 = False
            self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
                self.kv_cache_dtype, model_config
            )
        # uint8 is 0.30's raw-code storage for the fp8 modes (the true fp8
        # dtype only appears via "fp8_inc"); both mean E4M3 codes here.
        if self.kv_cache_torch_dtype not in (
            torch.bfloat16,
            torch.uint8,
            torch.float8_e4m3fn,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA main KV storage is BF16 or FP8-E4M3"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSAFlashAttentionBackend
        self.impl = Qwen4ExpQSAFlashAttentionImpl(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            None,
            None,
            self.kv_cache_dtype,
            None,
            AttentionType.DECODER,
            None,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices_buffer",
            torch.empty(
                max_tokens,
                self.indexer.output_width,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        if self.mx_m8:
            # r375 (P7.6(e)) / r376 (P7.6(f)) / r377 (P7.6(g)): the
            # packed MX pool — the wheel's own state_content_bytes
            # mechanism (the r374 P5 form, consumed verbatim into the
            # page byte math; the group-merge paths carry the field
            # through unchanged, the r373 4a record, so the hybrid's
            # full-attention group leader publishes it into allocation).
            # Format-parametric: state_content_bytes derives from
            # mx_layout via mx_slot_bytes for every packed format.
            return FullAttentionSpec(
                block_size=vllm_config.cache_config.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                head_size_v=self.head_dim,
                dtype=torch.uint8,
                state_content_bytes=self.mx_slot_bytes,
            )
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
        )

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = cast(FlashAttentionMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        side_metadata = cast(
            QSAForwardMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
        )
        if selected.shape != (
            num_tokens,
            self.indexer.output_width,
        ):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        impl = cast(Qwen4ExpQSAFlashAttentionImpl, self.impl)
        if self.mx_m8:
            # r375 (P7.6(d)): the mxfp8 store — the dense lane's
            # triton_mx_store at the QSA geometry (the r374 P3 proof:
            # bit-exact vs the mx_quant reference pack at this exact pool
            # shape).  The inherited C++ reshape_and_cache_flash writes
            # dtype-strided K/V with per-layer fp8 scales and cannot
            # produce MX-packed bytes (the r373 4c record), so the MX
            # mode routes here; negative slots are skipped INSIDE the
            # kernel (the P6.47 guard, proven live at this geometry).
            # The pool binds HND [pages, Hk, tokens, slot]; mx_store
            # walks NHD [pages, tokens, Hk, slot] — the same
            # transpose(1, 2) the read path applies.  Pure device
            # arithmetic (the dense _store_kv form): graph-safe.
            from vllm_gaudi.xpu.patches.mx_kv.triton_mx_store import mx_store

            pool = self.kv_cache.transpose(1, 2)
            block_size = pool.shape[1]
            slot_mapping = main_metadata.slot_mapping
            tok_block = torch.div(slot_mapping, block_size, rounding_mode="floor")
            tok_pos = slot_mapping - tok_block * block_size
            mx_store(
                key,
                value,
                pool,
                tok_block.to(torch.int32),
                tok_pos.to(torch.int32),
            )
        else:
            impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )
        impl.forward_qsa(
            self,
            query,
            key,
            value,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=side_metadata.token_to_req,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        num_tokens = hidden_states.shape[0]
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        encoded_layer_name = _encode_layer_name(self.layer_name)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        else:
            qwen4_exp_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        flat_output = attn_output.view(num_tokens, -1)
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = self.o_proj(flat_output)
        return output


def _qsa_try_break(args: tuple) -> bool:
    """Defer the QSA transaction to an eager break when breakable XPU graph
    capture is active (W8c-2) -- but only on explicit request.

    W8c-3: with the indexer's CPU-only consistency probe fixed
    (``indexer_qsa._metadata`` no longer torch.equal-syncs device
    tensors), the whole transaction is recordable and now records into
    the piecewise graph by default.  ``IEXP_QSA_EAGER_BREAK=1``
    restores the W8c-2 eager break if a capture hang ever reappears.

    When enabled, mirrors stock vLLM's ``eager_break_during_capture``
    decorator: end the current graph segment, record a zero-arg replay
    lambda over weak-ref'd args, resume capture.  ``add_eager`` runs the
    lambda immediately with ``_capturing`` cleared, so the re-entrant
    call falls through to the real body instead of recursing.
    """
    if _BreakableCUDAGraphCapture is None:
        return False
    capture = _BreakableCUDAGraphCapture.current()
    if capture is None or not capture._capturing:
        return False
    if is_forward_context_available() and (
        get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    ):
        return False
    if os.environ.get("IEXP_QSA_EAGER_BREAK", "0") != "1":
        global _W8C_TRACE_N
        if _W8C_TRACE_N == 0:
            print(
                "[w8c-3] QSA transaction recording into XPU graph capture "
                "(IEXP_QSA_EAGER_BREAK=1 restores the W8c-2 eager break)",
                flush=True,
            )
            _W8C_TRACE_N = 1
        return False
    weak_args = tuple(weak_ref_tensor(a) for a in args)
    capture.add_eager(lambda: qwen4_exp_qsa_with_output(*weak_args))
    return True


def qwen4_exp_qsa_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the complete QSA state/update/attend transaction.

    W8c-3: the transaction records into breakable XPU graph capture like
    any other op (all its device-side metadata buffers are persistent
    UNIFORM_BATCH buffers).  With IEXP_QSA_EAGER_BREAK=1 it instead runs
    as an eager break: the current graph segment ends, the body runs
    eagerly, and capture resumes -- the W8c-2 treatment.
    """
    if _qsa_try_break(
        (hidden_states, positions, query, key, value, output, layer_name)
    ):
        return

    if os.environ.get("IEXP_W8C_TRACE", "0") in ("1", "2"):
        global _W8C_TRACE_N
        _W8C_TRACE_N += 1
        print(f"[w8c-trace] qsa #{_W8C_TRACE_N}", flush=True)

    layer_name = _resolve_layer_name(layer_name)
    # W8h timeline: bracket the transaction with device events (recorded
    # into the graph during capture, refreshed by every replay; drained at
    # the W8e-2b boundary).  Passive unless IEXP_W8H_TIMELINE=1.
    _w8h = None
    if os.environ.get("IEXP_W8H_TIMELINE", "0") == "1":
        from vllm_gaudi.xpu.qwen4.expert_offload import state \
            as _w8h_state
        _w8h = _w8h_state()
        _w8h.w8h_mark_a(("qsa", str(layer_name)))
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    layer._run_qsa(
        hidden_states,
        positions,
        query,
        key,
        value,
        output,
    )
    if _w8h is not None:
        _w8h.w8h_mark_b(("qsa", str(layer_name)))


direct_register_custom_op(
    op_name="qwen4_exp_qsa_with_output",
    op_func=qwen4_exp_qsa_with_output,
    mutates_args=["output"],
)


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSAFlashAttentionBackend",
    "Qwen4ExpQSAFlashAttentionImpl",
    "qwen4_exp_qsa_with_output",
]
