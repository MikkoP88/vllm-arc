#!/bin/bash
# r428 -- THE LOG-FORM + HASHES-BRANCH PRE-SOURCE CAPTURE, take 3 (the
# in-image transient: a docker run --rm --network none over the image OWN
# bytes; NO engine boot, NO GPU, W14 untouched). Take 2 found the image
# vllm 0.30.0 keeps the logger under vllm/logger.py (logging_utils/ is a
# 21-line shell) and lmcache 0.5.6 names its concrete token database
# differently than the upstream class the first take looked for. The
# excerpts are printed by the image OWN interpreter through
# inspect.getsource -- the bytes the image executes, never a retype.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
echo "=== vllm/logger.py: the prefix grammar sites"
grep -nE "^class |^def |def write|def flush|pid=|sys\.std(out|err) = |_FORMAT|def process|_LOG_SINK|VLLM_LOGGING_PREFIX|%(message)s|%(name)s" $SP/vllm/logger.py | cut -c1-170
echo "=== inspect.getsource over vllm.logger + lmcache token databases"
/opt/venv/bin/python - <<'"'"'PYEOF'"'"' 2>/dev/null
import inspect
import vllm.logger as L
names = [n for n in dir(L) if ("Prefix" in n or "Proxy" in n or "StringIO" in n or "Logger" in n)]
print("logger_candidates=" + ",".join(names))
for n in names:
    o = getattr(L, n, None)
    try:
        src = inspect.getsource(o)
    except Exception as e:  # noqa: BLE001
        print(f"--- {n}: NO SOURCE {e!r}")
        continue
    print(f"--- {n} ({len(src.splitlines())} lines)")
    print(src[:5000])
for fn in ("decorate_logs", "init_logger", "_configure_vllm_root_logger", "configure_logged_outputs", "set_vllm_process_name"):
    o = getattr(L, fn, None)
    if o is None:
        continue
    try:
        print(f"--- {fn}")
        print(inspect.getsource(o)[:3000])
    except Exception as e:  # noqa: BLE001
        print(f"--- {fn}: NO SOURCE {e!r}")
print("=== lmcache.v1.token_database classes")
import lmcache.v1.token_database as T
for cn in [n for n in dir(T) if n[0].isupper()]:
    c = getattr(T, cn)
    if not inspect.isclass(c):
        continue
    pt = getattr(c, "process_tokens", None)
    if pt is None:
        continue
    try:
        print(f"--- {cn}.process_tokens")
        print(inspect.getsource(pt)[:7000])
    except Exception as e:  # noqa: BLE001
        print(f"--- {cn}: NO SOURCE {e!r}")
PYEOF
' > "$P/logform.txt" 2>&1 || true
echo "LOGFORM_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat "$P/image.txt" 2>/dev/null
wc -l "$P/logform.txt"
