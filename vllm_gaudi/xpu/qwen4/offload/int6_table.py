# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/offload/int6_table.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: none.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""int6 layout and dequantization for the PLE n-gram table.

The staged PLE table packs each row of signed 6-bit values into
little-endian 3-byte groups of 4 values (bit fields LSB-first, sign bit =
bit 5 of each 6-bit field): a 160-value row occupies 120 bytes, with one
fp16 scale per group of 32 values carried in the parallel scales file
(5 scales, 10 bytes, per 160-value row).

:func:`unpack_int6` is the reference scalar decode; :func:`unpack_rows`
and :func:`dequant_rows` are the vectorized torch paths used per forward
step by the paged PLE embedding.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass

_SIGNED_6BIT_MASK = 0x3F
_SIGN_BIT = 0x20


@dataclass(frozen=True)
class Int6Layout:
    """Packing description for one int6 table file.

    ``group_bytes`` bytes decode to ``values_per_group`` signed 6-bit
    values (bit fields laid LSB-first within each little-endian group).
    """

    group_bytes: int = 3
    values_per_group: int = 4
    bit_width: int = 6
    name: str = "packed-le-3b4v"

    @property
    def values_per_byte(self) -> float:
        return self.values_per_group / self.group_bytes

    def row_bytes(self, row_values: int) -> int:
        return (row_values + self.values_per_group - 1) // self.values_per_group * self.group_bytes


#: Layout of the staged PLE table (confirmed by the store-staging audit).
DEFAULT_LAYOUT = Int6Layout()


def unpack_int6(data: bytes, layout: Int6Layout = DEFAULT_LAYOUT) -> list[int]:
    """Unpack ``data`` (a multiple of ``group_bytes``) to signed int6 values.

    Reference scalar decode of the bit math; the serving path uses the
    vectorized :func:`unpack_rows`.
    """
    if len(data) % layout.group_bytes:
        raise ValueError(
            f"int6 data length {len(data)} not a multiple of "
            f"{layout.group_bytes} (layout {layout.name})"
        )
    out: list[int] = []
    for i in range(0, len(data), layout.group_bytes):
        group = int.from_bytes(data[i : i + layout.group_bytes], "little")
        for slot in range(layout.values_per_group):
            field = (group >> (slot * layout.bit_width)) & _SIGNED_6BIT_MASK
            if field & _SIGN_BIT:
                field -= 1 << layout.bit_width
            out.append(field)
    return out


def unpack_rows(packed: torch.Tensor, layout: Int6Layout = DEFAULT_LAYOUT) -> torch.Tensor:
    """Vectorized decode of a packed row block.

    ``packed`` is a ``(rows, row_bytes)`` uint8 CPU tensor; returns a
    ``(rows, values)`` int8 tensor of sign-extended 6-bit values.
    """
    if packed.dim() != 2 or packed.dtype != torch.uint8:
        raise ValueError(
            f"packed rows must be a 2D uint8 tensor, got "
            f"{tuple(packed.shape)} {packed.dtype}"
        )
    groups = packed.to(torch.int32).reshape(packed.shape[0], -1, layout.group_bytes)
    words = groups[..., 0] | (groups[..., 1] << 8) | (groups[..., 2] << 16)
    fields = []
    for slot in range(layout.values_per_group):
        value = (words >> (slot * layout.bit_width)) & _SIGNED_6BIT_MASK
        fields.append(value - ((value >> (layout.bit_width - 1)) << layout.bit_width))
    return (
        torch.stack(fields, dim=-1)
        .reshape(packed.shape[0], -1)
        .to(torch.int8)
    )


def dequant_rows(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 32,
    layout: Int6Layout = DEFAULT_LAYOUT,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize packed rows with per-group scales.

    ``packed`` is ``(rows, row_bytes)`` uint8 and ``scales`` is
    ``(rows, values // group_size)`` float; each value decodes as
    ``int6 * scale[value // group_size]``.
    """
    values = unpack_rows(packed, layout).to(torch.float32)
    expanded = scales.to(torch.float32).repeat_interleave(group_size, dim=1)
    if expanded.shape != values.shape:
        raise ValueError(
            f"scale shape {tuple(expanded.shape)} does not match "
            f"decoded values {tuple(values.shape)}"
        )
    return (values * expanded).to(out_dtype)


__all__ = [
    "DEFAULT_LAYOUT",
    "Int6Layout",
    "dequant_rows",
    "unpack_int6",
    "unpack_rows",
]
