# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/xpu/low_latency_gemm.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: none.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp low-latency GEMM hook for Intel XPU."""

import torch
from torch import nn


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    """Keep the standard vLLM linear methods on Intel XPU."""

    del module, dtype
