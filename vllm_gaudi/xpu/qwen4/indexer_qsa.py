# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/xpu/indexer_qsa.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: r372 (P7.6, 2026-12-06) makes the compressed cache's element dtype
# env-derived (VLLM_QSA_INDEXER_KV_DTYPE; the upstream recipe's
# --attention-config.indexer_kv_dtype semantic — the pinned base wheel carries no
# --attention-config arg surface, so the family-neutral serve knob carries it; the
# r371 form-probe decision: fp8/fp8_e4m3 opt-in, auto/bfloat16 the byte-identical
# default, the raw key ring BF16 ALWAYS, FORM_PICK=implicit with zero kernel edits)
# and adds the construction-time dtype record (one logger.info per worker process,
# the r369 ple_nvme.py layer-voice precedent — vllm's own logger object so worker
# constructions land formatted). Everything else verbatim from the port.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp weight-free QSA indexer."""

from __future__ import annotations

import os
from typing import cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.models.qwen4_exp.common.qsa_cache import (
    QSACompressedKeyCache,
    QSAForwardMetadata,
    QSAKeyStateCache,
    canonical_qsa_rope_positions,
)
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)

# r372 (P7.6): the compressed QSA indexer cache's element dtype, resolved from
# VLLM_QSA_INDEXER_KV_DTYPE — the upstream recipe's `--attention-config
# .indexer_kv_dtype fp8` semantic (recipes.vllm.ai/Qwen/Qwen4-35B-A3B; the
# compressed cache only). Our pinned base wheel carries no --attention-config
# arg surface, so the family-neutral serve knob (tools/serve_arc_b70.sh
# ARC_INDEXER_KV_DTYPE, the ARC_PLE_CACHE_GB pass-through precedent) exports
# this env. Accepted strings mirror the wheel's own QSAStateBackend menu
# (auto/bfloat16/fp8/fp8_e4m3); unset/empty = BF16, the byte-identical donor
# behavior. The raw key ring is BF16 ALWAYS — only the compressed cache
# follows the knob (the r371 form probe: FORM_PICK=implicit, zero kernel
# edits — the shipped store/scorer kernels carry fp8 storage bit-exact).
_INDEXER_KV_DTYPE_MENU = {
    "auto": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp8": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
}

# One construction-time record per worker process (the r369 ple_nvme.py
# precedent: the layer's own voice is the engine-side proof of the posture
# it resolved; INFO rides vllm's own logger object so the worker-process
# record lands formatted — a __name__-scoped logger drops INFO in workers).
_indexer_kv_dtype_recorded = False


def resolve_indexer_kv_dtype() -> tuple[torch.dtype, str]:
    """Resolve the compressed cache dtype from VLLM_QSA_INDEXER_KV_DTYPE.

    Returns the resolved dtype and the recorded source string (the raw
    knob value, or "auto" when unset/empty). An unknown value raises
    loudly at construction — never a silent bf16 fallback (the telemetry
    law: one capture point per failure mode).
    """
    raw = os.environ.get("VLLM_QSA_INDEXER_KV_DTYPE", "").strip()
    if not raw:
        raw = "auto"
    key = raw.lower()
    if key not in _INDEXER_KV_DTYPE_MENU:
        valid = "/".join(_INDEXER_KV_DTYPE_MENU)
        raise ValueError(
            f"VLLM_QSA_INDEXER_KV_DTYPE={raw!r} is not one of {valid}; "
            "unset it for the BF16 default. The knob governs the "
            "compressed cache only; the raw key ring is BF16 always."
        )
    return _INDEXER_KV_DTYPE_MENU[key], raw



def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply the main attention's exact 1D/MRoPE composition to QSA heads."""

    num_tokens, _, head_dim = tensor.shape
    rotary_dim = rotary_emb.rotary_dim
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if positions.ndim == 2:
        shape = tensor.shape
        tensor, _ = triton_mrope(
            tensor.reshape(num_tokens, -1),
            tensor.new_empty((num_tokens, head_dim)),
            cos,
            sin,
            rotary_emb.mrope_section,
            head_dim,
            rotary_dim,
            rotary_emb.mrope_interleaved,
            rotary_emb.is_neox_style,
        )
        return tensor.reshape(shape)

    rotated = rotary_emb.apply_rotary_emb(
        tensor[..., :rotary_dim],
        cos,
        sin,
    )
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


def apply_qsa_rmsnorm(
    norm: GemmaRMSNorm,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Use vLLM's portable RMSNorm implementation on XPU."""

    return cast(torch.Tensor, norm(tensor))


class QSAIndexer(nn.Module):
    """Replicated Q/K projection plus paged, weight-free QSA selection.

    ``prefix`` must be the checkpoint's indexer prefix, normally
    ``model.layers.N.self_attn.indexer``.  Consequently the trainable names are
    ``index_qk_proj``, ``q_layernorm`` and ``k_layernorm`` under that prefix.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        # The indexer's raw/compressed key caches and scoring kernels are
        # BF16 by design (the radiance law); an fp16 model dtype casts its
        # projections in project_qk rather than re-engineering the kernels.
        if vllm_config.model_config.dtype not in (torch.bfloat16, torch.float16):
            raise NotImplementedError("Qwen4Exp QSA runs in BF16 or FP16")

        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.rotary_emb = rotary_emb
        self.prefix = prefix
        # MTP step 0 selects the target-aligned rows; later steps reuse them
        # while continuing to update the QSA side cache.
        self.skip_topk = False

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        # r372: the raw key ring is BF16 ALWAYS; only the compressed cache
        # follows VLLM_QSA_INDEXER_KV_DTYPE (the r371 form-probe decision —
        # bf16 default byte-identical, fp8_e4m3 opt-in with zero kernel
        # edits: the shipped store writes bf16 rows into fp8 storage
        # bit-exact via Triton's implicit tl.store conversion, and the
        # shipped scorer widens fp8 loads before its dots).
        compressed_kv_dtype, compressed_kv_source = resolve_indexer_kv_dtype()
        self.compressed_kv_dtype = compressed_kv_dtype
        self.raw_key_cache = QSAKeyStateCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            cache_rope_positions=vllm_config.model_config.uses_mrope,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=compressed_kv_dtype,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )
        # The construction-time record (one per worker process — TP2 boots
        # print it x2): the engine's own voice proving the side-cache dtype
        # this process actually resolved. The boot gate greps this line.
        global _indexer_kv_dtype_recorded
        if not _indexer_kv_dtype_recorded:
            _indexer_kv_dtype_recorded = True
            logger.info(
                "QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s",
                str(compressed_kv_dtype).replace("torch.", ""),
                compressed_kv_source,
            )

    @property
    def output_width(self) -> int:
        return self.token_topk + self.compress_ratio - 1

    def project_qk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project replicated Q/K, normalize+rotate Q, and preserve raw K."""

        qk, _ = self.index_qk_proj(hidden_states)
        q_raw, token_k = qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        q = q_raw.reshape(-1, self.index_n_heads, self.index_head_dim)
        q = apply_qsa_rmsnorm(
            self.q_layernorm,
            q.reshape(-1, self.index_head_dim),
        ).reshape_as(q)
        q = apply_qsa_rope(self.rotary_emb, positions, q)
        # BF16 side caches: cast an fp16 model's projections here so the
        # scoring and store kernels keep their bf16 operands.
        if q.dtype != torch.bfloat16:
            q = q.to(torch.bfloat16)
        token_k = token_k.reshape(-1, 1, self.index_head_dim)
        if token_k.dtype != torch.bfloat16:
            token_k = token_k.to(torch.bfloat16)
        return q, token_k

    def normalize_compressed_keys(
        self,
        compressed_keys: torch.Tensor,
        first_rope_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize pooled K and apply the first token's exact group position."""

        keys = compressed_keys.reshape(-1, self.index_head_dim)
        keys = apply_qsa_rmsnorm(self.k_layernorm, keys).reshape(
            -1, 1, self.index_head_dim
        )
        if getattr(self.rotary_emb, "mrope_section", None):
            positions = first_rope_positions.transpose(0, 1)
        else:
            positions = first_rope_positions[:, 0]
        return apply_qsa_rope(self.rotary_emb, positions, keys)

    def _metadata(
        self,
    ) -> tuple[QSAForwardMetadata, QSAForwardMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAForwardMetadata, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAForwardMetadata, metadata[self.compressed_key_cache.prefix]
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        # CPU-only consistency probe.  The original guard tested
        # ``not ...is_cuda`` -- which is also True for XPU tensors, so on
        # Gaudi torch.equal (a blocking D2H sync) fired every layer every
        # step, stalling the device queue and making the whole QSA
        # transaction un-recordable during XPU graph capture (W8c-2's
        # eager break existed only to dodge this).
        if raw.logical_positions.is_cpu and (
            not torch.equal(raw.logical_positions, compressed.logical_positions)
        ):
            raise RuntimeError("QSA side-cache metadata positions disagree")
        return raw, compressed

    def _update_and_compress(
        self,
        token_k: torch.Tensor,
        positions: torch.Tensor,
        raw_metadata: QSAForwardMetadata,
        compressed_metadata: QSAForwardMetadata,
    ) -> None:
        num_tokens = raw_metadata.num_actual_tokens
        raw_key_cache = self.raw_key_cache.key_cache
        rope_position_cache = self.raw_key_cache.rope_position_cache
        from .ops.qsa import qsa_compress_groups_with_ratio, qsa_store_cache_rows

        if rope_position_cache is None:
            position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                -1, 1, 3
            )
        else:
            position_rows = canonical_qsa_rope_positions(positions)[:num_tokens].to(
                device=raw_key_cache.device
            )
        pooled, first_positions = qsa_compress_groups_with_ratio(
            token_k[:num_tokens],
            position_rows,
            raw_key_cache,
            raw_metadata.block_table,
            raw_metadata.token_to_req,
            raw_metadata.query_start_loc,
            raw_metadata.logical_positions,
            compressed_metadata.slot_mapping,
            self.compress_ratio,
            rope_position_cache,
        )
        normalized = self.normalize_compressed_keys(pooled, first_positions)
        qsa_store_cache_rows(
            self.compressed_key_cache.kv_cache,
            compressed_metadata.slot_mapping,
            normalized,
        )
        qsa_store_cache_rows(
            raw_key_cache,
            raw_metadata.slot_mapping,
            token_k[:num_tokens],
        )
        if rope_position_cache is not None:
            qsa_store_cache_rows(
                rope_position_cache,
                raw_metadata.slot_mapping,
                position_rows,
            )

    def _select(
        self,
        q: torch.Tensor,
        metadata: QSAForwardMetadata,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        from .ops.qsa import qsa_select_paged_tokens

        return qsa_select_paged_tokens(
            q,
            self.compressed_key_cache.kv_cache,
            metadata.block_table,
            metadata.token_to_req,
            metadata.logical_positions,
            metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return fixed-width request-relative token indices padded with ``-1``."""

        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out
            result = torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )
            if out is not None:
                out.copy_(result)
                return out
            return result
        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        q, token_k = self.project_qk(
            hidden_states[:num_tokens], positions[..., :num_tokens]
        )
        self._update_and_compress(
            token_k,
            positions[..., :num_tokens],
            raw_metadata,
            compressed_metadata,
        )
        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out
        return self._select(q, compressed_metadata, out)


__all__ = ["QSAIndexer", "apply_qsa_rope"]
