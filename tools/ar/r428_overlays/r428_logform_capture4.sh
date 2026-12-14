#!/bin/bash
# r428 -- THE LOG-FORM PRE-SOURCE CAPTURE, take 4: WHERE the live serve
# log prefix "(Worker_TP0 pid=963) " is BUILT. Take 3 showed the image
# vllm 0.30.0 logger format carries no process name -- the prefix is
# built elsewhere: a plain-text scan of the image OWN bytes (vllm/ +
# vllm_gaudi/ + lmcache/) for the pid= construction, the process-title
# decorators, and the stdout/stderr swaps. In-image transient: a docker
# run --rm --network none, NO engine boot, NO GPU, W14 untouched.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
echo "=== vllm/logging_utils/__init__.py (full) + vllm/logger.py format/config lines"
cat -n $SP/vllm/logging_utils/__init__.py
sed -n "20,60p" $SP/vllm/logger.py | cat -n
echo "=== the pid= construction sites (vllm, vllm_gaudi, lmcache)"
grep -rnE "pid=%|pid=\{|pid=%\(|\(pid=| pid=|f\"\(\{|process_name\)|proc_title|decorate_logs|_PrefixedStringIO|sys\.stdout = |sys\.stderr = |set_process_title|setproctitle" $SP/vllm/v1/executor $SP/vllm/v1/engine $SP/vllm/v1/worker $SP/vllm/logger.py $SP/vllm/logging_utils $SP/vllm/utils $SP/vllm/entrypoints $SP/vllm_gaudi $SP/lmcache/v1 --include=*.py 2>/dev/null | grep -v "/tests/" | cut -c1-210
' > "$P/logform4.txt" 2>&1 || true
echo "LOGFORM4_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/logform4.txt"
