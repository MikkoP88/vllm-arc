#!/bin/bash
# r428 -- THE LOG-FORM + HASHES-BRANCH PRE-SOURCE CAPTURE, take 2 (the
# in-image transient: a docker run --rm --network none over the image's OWN
# bytes; NO engine boot, NO GPU, W14 untouched). Take 1 missed because the
# image's vllm 0.30.0 keeps logging under the PACKAGE vllm/logging_utils/
# (no logging_utils.py) and the awk range ended on its own start line.
# The excerpts are printed by the image's OWN interpreter through
# inspect.getsource -- the bytes the image executes, never a retype.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
echo "vllm_version=$(/opt/venv/bin/python -c "import vllm; print(vllm.__version__)" 2>&1 | tail -1)"
echo "lmcache_version=$(/opt/venv/bin/python -c "import lmcache; print(lmcache.__version__)" 2>&1 | tail -1)"
for f in vllm/logging_utils/__init__.py vllm/logging_utils/formatter.py vllm/logger.py lmcache/v1/token_database.py lmcache/v1/cache_engine.py; do
  echo "FILE $f md5=$(md5sum $SP/$f | cut -d" " -f1) lines=$(wc -l < $SP/$f)"
done
echo "=== vllm/logging_utils/__init__.py: the prefix grammar sites"
grep -nE "class |def write|def flush|pid=|sys\.std(out|err) = |_FORMAT|def process|_LOG_SINK|def init_logger|def decorate_logs|VLLM_LOGGING_PREFIX|_configure_vllm_root_logger" $SP/vllm/logging_utils/__init__.py | cut -c1-170
echo "=== inspect.getsource: decorate_logs + the stdout proxy + the logger prefix"
/opt/venv/bin/python - <<'"'"'PYEOF'"'"'
import inspect
import vllm.logging_utils as L
names = [n for n in dir(L) if ("Prefix" in n or "Proxy" in n or "StringIO" in n)]
print("proxy_candidates=" + ",".join(names))
for n in names + ["VllmLogger", "_VllmLogger"]:
    o = getattr(L, n, None)
    if o is None:
        continue
    try:
        src = inspect.getsource(o)
    except Exception as e:  # noqa: BLE001
        print(f"--- {n}: NO SOURCE {e!r}")
        continue
    print(f"--- {n} ({len(src.splitlines())} lines)")
    print(src[:6000])
for fn in ("decorate_logs", "init_logger", "_configure_vllm_root_logger", "configure_logged_outputs"):
    o = getattr(L, fn, None)
    if o is None:
        continue
    try:
        print(f"--- {fn}")
        print(inspect.getsource(o)[:4000])
    except Exception as e:  # noqa: BLE001
        print(f"--- {fn}: NO SOURCE {e!r}")
print("=== lmcache: ChunkCacheTokenDatabase.process_tokens")
import lmcache.v1.token_database as T
for cn in ("ChunkCacheTokenDatabase", "TokenDatabase"):
    c = getattr(T, cn, None)
    if c is None:
        continue
    try:
        print(f"--- {cn}.process_tokens")
        print(inspect.getsource(c.process_tokens)[:6000])
    except Exception as e:  # noqa: BLE001
        print(f"--- {cn}: NO SOURCE {e!r}")
PYEOF
' > "$P/logform.txt" 2>&1 || true
echo "LOGFORM_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat "$P/image.txt" 2>/dev/null
wc -l "$P/logform.txt"
