#!/bin/bash
# r428 -- THE LOG-FORM + HASHES-BRANCH PRE-SOURCE CAPTURE (the in-image
# transient: a docker run --rm --network none over the image's OWN bytes; NO
# engine boot, NO GPU, W14 untouched). Two questions the r427 verdict left
# to inference are answered from SOURCE, not from a guess:
#   (1) THE CENSUS LINE-FORM DEFECT: every worker print() in the serve log
#       carries a logger prefix -- "(Worker_TP0 pid=963) [r427mx] store ..."
#       -- and the r427 census matched startswith("[r427mx] store") at
#       column 0. The prefix GRAMMAR is read here from the image's own vllm
#       logging module (decorate_logs + the stdout proxy + the logger
#       prefix), so the r428 census strip is derived from the source.
#   (2) THE MAM SEAT'S START GEOMETRY: all 134 mamba registry stores logged
#       start=0 while every mamba load carried the true chunk start. The
#       adapter's mamba store rides the hashes branch (tokens=None,
#       hashes+offsets, dummy slots); the engine's token_database hashes
#       branch is read here -- it yields the (start, end) pair per hash the
#       connector sees.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker image inspect "$IMG" --format '{{.Id}} {{.Architecture}}' > "$P/image.txt" 2>&1 || true
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
echo "vllm_version=$(/opt/venv/bin/python -c "import vllm; print(vllm.__version__)" 2>&1 | tail -1)"
echo "lmcache_version=$(/opt/venv/bin/python -c "import lmcache; print(lmcache.__version__)" 2>&1 | tail -1)"
for f in vllm/logging_utils.py vllm/logger.py lmcache/v1/token_database.py lmcache/v1/cache_engine.py; do
  echo "FILE $f md5=$(md5sum $SP/$f | cut -d" " -f1) lines=$(wc -l < $SP/$f)"
done
echo "=== vllm/logging_utils.py: decorate_logs + the stdout proxy + the prefix"
grep -nE "class _PrefixedStringIO|def decorate_logs|def write|def flush|self\.prefix|pid=|sys\.std(out|err) = |VLLM_LOGGING_PREFIX|_FORMAT|def process|class VllmLogger|class NewLineFormatter|_configure_vllm_root_logger|def init_logger" $SP/vllm/logging_utils.py | cut -c1-170
echo "=== vllm/logging_utils.py: the proxy class + decorate_logs bodies"
awk "/^class _PrefixedStringIO/,/^class [A-Z].*Logger/" $SP/vllm/logging_utils.py | head -60
awk "/^def decorate_logs/,/^def [a-z_]+\(/" $SP/vllm/logging_utils.py | head -45
echo "=== vllm/logging_utils.py: the logger prefix application"
awk "/^class VllmLogger/,/^def init_logger/" $SP/vllm/logging_utils.py | head -70
echo "=== lmcache/v1/token_database.py: process_tokens (the hashes branch)"
awk "/def process_tokens/,/^    def [a-z_]+\(|^class /" $SP/lmcache/v1/token_database.py | head -120
echo "=== lmcache/v1/cache_engine.py: the connector calls"
grep -nE "batched_from_gpu|batched_to_gpu|\.from_gpu\(|\.to_gpu\(|lmc_seed" $SP/lmcache/v1/cache_engine.py | cut -c1-170
' > "$P/logform.txt" 2>&1 || true
echo "LOGFORM_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat "$P/image.txt"
wc -l "$P/logform.txt"
