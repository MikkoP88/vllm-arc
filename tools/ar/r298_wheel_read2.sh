#!/bin/bash
# r298 wheel read 2: the REAL q-lane fp8_e4m3 path — selection function +
# the standard backend's fp8-KV handling (CPU-only file reads).
V=/opt/venv/lib/python3.12/site-packages/vllm
echo "=== xpu.py selection function (lines 100-210) ==="
sed -n '100,210p' "$V/platforms/xpu.py"
echo "=== flash_attn.py size ==="
wc -l "$V/v1/attention/backends/flash_attn.py"
echo "=== flash_attn.py: fp8/descale/cast lines ==="
grep -n "fp8\|e4m3\|descale\|k_scale\|v_scale" "$V/v1/attention/backends/flash_attn.py" | head -30
echo "=== flash_attn.py: structure map ==="
grep -n "^class \|^    def " "$V/v1/attention/backends/flash_attn.py" | head -40
