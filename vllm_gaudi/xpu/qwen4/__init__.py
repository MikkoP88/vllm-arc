# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# PORT r355 (P7.2, 2026-12-05): new package init -- the radiance donor's two
# package-init docstrings (vllm_gaudi/models/qwen4_exp/__init__.py and
# vllm_gaudi/models/qwen4_exp/xpu/__init__.py, raw sha256s in
# results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt) adapted to the flattened port layout.
"""Qwen4Exp model family, Intel XPU implementation (flattened port).

Architecture classes live in :mod:`.model` and :mod:`.mtp`; the model
registry resolves them lazily from the dotted paths registered in
``vllm_gaudi`` (the P7.3 wiring). Shared math and configuration come
from core vLLM (``vllm.models.qwen4_exp.common`` and
``vllm.transformers_utils.configs.qwen4_exp``) and are not duplicated
here. The PLE n-gram NVMe offload lives in :mod:`.offload`. Import leaf
modules directly.
"""
