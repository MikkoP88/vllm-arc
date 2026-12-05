# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/offload/__init__.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: the docs/RADIANCE_PORT.md docstring pointer -> this port bank (1 -> 2 lines, the repo 120-col face).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp PLE n-gram NVMe offload.

The Qwen4Exp PLE n-gram embedding table (~38.4 GB of int6-packed rows plus
~3.2 GB of fp16 group scales on the staged store) is far larger than a
single device: serving it as a dense weight costs ~47.7 GiB per rank even
under TP2. When ``VLLM_PLE_NVME_DIR`` points at the staged store, the XPU
PLE layer serves n-gram lookups from NVMe through the paged reader in
:mod:`.ple_nvme` instead of allocating the dense weight.

Configuration knobs (see the port record
``results/2026-12-05-p72-r355-qwen4-radiance-port/VERDICT.md``): ``VLLM_PLE_NVME_DIR``,
``VLLM_PLE_CACHE_GB``, ``VLLM_PLE_CACHE_REUSE``, ``VLLM_PLE_PAGE_SIZE``,
and ``VLLM_PLE_TABLE_NAME``.
"""

from .int6_table import DEFAULT_LAYOUT, Int6Layout, dequant_rows, unpack_int6
from .ple_nvme import PleCacheConfig, PleNvmePager, PleScalesFile

__all__ = [
    "DEFAULT_LAYOUT",
    "Int6Layout",
    "PleCacheConfig",
    "PleNvmePager",
    "PleScalesFile",
    "dequant_rows",
    "unpack_int6",
]
