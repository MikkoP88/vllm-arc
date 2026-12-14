#!/bin/bash
# r428 -- THE LOG-FORM PRE-SOURCE CAPTURE, take 5: the BODIES. Take 4
# found the construction site (vllm/utils/system_utils.py:209
# f"({worker_name} pid={pid}) " + the colored twin at 211 + decorate_logs
# at 237). This prints the bodies verbatim from the image OWN bytes (the
# stdout/stderr proxy write/flush semantics -- per-line or per-write
# prefixing, what happens to a bare newline -- decide the census strip
# grammar). In-image transient: a docker run --rm --network none over the
# image OWN bytes; NO engine boot, NO GPU, W14 untouched.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
echo "FILE vllm/utils/system_utils.py md5=$(md5sum $SP/vllm/utils/system_utils.py | cut -d" " -f1) lines=$(wc -l < $SP/vllm/utils/system_utils.py)"
echo "=== vllm/utils/system_utils.py 150-262 (the proxy class + decorate_logs)"
sed -n "150,262p" $SP/vllm/utils/system_utils.py | cat -n | sed "s/^ *\([0-9]*\)/L\1+149/"
echo "=== vllm/v1/engine/core.py 1285-1306 (the EngineCore decorator)"
sed -n "1285,1306p" $SP/vllm/v1/engine/core.py
echo "=== vllm/v1/executor/multiproc_executor.py 1062-1096 (the worker decorator)"
sed -n "1062,1096p" $SP/vllm/v1/executor/multiproc_executor.py
' > "$P/logform5.txt" 2>&1 || true
echo "LOGFORM5_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/logform5.txt"
