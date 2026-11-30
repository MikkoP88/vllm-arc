#!/bin/bash
# r298 wheel source read: which backend does kv_cache_dtype=fp8_e4m3 select?
# CPU-only container, file reads, no GPU, no port.
P=$(python3 -m pip show vllm 2>/dev/null | grep "^Location:" | awk '{print $2}')
[ -z "$P" ] && P=$(python3 -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))")
echo "SITE=$P"
V="$P/vllm"
echo "=== attention dir ==="
ls "$V/v1/attention/"
echo "=== selector: kv_cache_dtype lines ==="
grep -n "kv_cache_dtype" "$V/v1/attention/selector.py" | head -20
echo "=== selector: turboquant/fp8 lines ==="
grep -n "turboquant\|fp8" "$V/v1/attention/selector.py" | head -20
echo "=== platforms xpu: backend selection for fp8 kv ==="
grep -n "fp8_e4m3\|TURBOQUANT\|kv_cache_dtype" "$V/platforms/xpu.py" 2>/dev/null | head -20
echo "=== xpu attention backends dir ==="
ls "$V/v1/attention/backends/" 2>/dev/null | head -30
