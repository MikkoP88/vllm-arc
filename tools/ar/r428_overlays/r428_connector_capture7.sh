#!/bin/bash
# r428 -- THE CONNECTOR-GATING + STORE-PATH PRE-SOURCE CAPTURE, take 7: the
# source seats THE CROSSING-STEP SKEW LAW needs. Two banked legs share ONE
# decode page crossing (prompt 14,931 tokens, page 1152 -> boundary 14,976)
# and differ only in the mamba tier: the r426 bank holds 2 in-window mamba
# stores + the third at the NEXT request's first wait_for_save (serve line
# 900 = window end + 1); the r427 bank holds 3 in-window (the third logged
# 146 ms BEFORE the block-12 idx store). The fork adapter names the class
# in its own words ("a request's final wfs row can be dropped by the
# async-overlap empty-row class (P84/v60c) or its deepest boundary can
# materialize one step AFTER its last wfs") but the r427 verdict modeled
# the third store as a deterministic decode-boundary term -- which would
# read the r426 capture as a false DRIFT. This pins, from the image OWN
# bytes: (1) the worker-side kv-connector context-manager gate -- does
# wait_for_save run when the metadata carries NO rows? (2) the
# scheduler-side build_connector_meta call site, (3) lmcache 0.5.6's store
# path through the image OWN interpreter -- the hashes branch (the mamba
# store: one (start,end) per (hash,offset) pair) and process_tokens (the
# mam `start=0` record's source), and (4) the installed kit's
# ARC_SNAP_PROBE seats (the boundary-registry capture point). In-image
# transient: docker run --rm --network none over the image OWN bytes; NO
# engine boot, NO GPU, W14 untouched.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
md5f() { echo "FILE $1 md5=$(md5sum $SP/$1 | cut -d" " -f1) lines=$(wc -l < $SP/$1)"; }
ctx() { # $1 = file (site-packages relative), $2 = pattern, $3 = before, $4 = after
  L=$(grep -n -- "$2" "$SP/$1" | head -1 | cut -d: -f1)
  if [ -n "$L" ]; then
    echo "--- $1 : /$2/ first hit L$L [$3,$4]"
    sed -n "$((L-$3)),$((L+$4))p" "$SP/$1" | cat -n | sed "s/^ *\([0-9]*\)/L\1+$((L-$3-1))\t/"
  else
    echo "--- $1 : /$2/ NOT FOUND"
  fi
}
md5f vllm/v1/worker/gpu_model_runner.py
echo "=== gpu_model_runner: every connector seat"
grep -n "maybe_get_kv_connector\|kv_connector_metadata\|wait_for_save\|get_kv_connector" $SP/vllm/v1/worker/gpu_model_runner.py | cut -c1-220
ctx vllm/v1/worker/gpu_model_runner.py "def maybe_get_kv_connector" 3 30
echo "=== where the connector context manager lives + every wait_for_save caller"
grep -rn "def maybe_get_kv_connector" $SP/vllm/ $SP/lmcache/ $SP/vllm_gaudi/ | cut -c1-220
grep -rn "wait_for_save(" $SP/vllm/ $SP/lmcache/ | grep -v "def wait_for_save" | cut -c1-220
md5f vllm/v1/core/sched/scheduler.py
echo "=== scheduler: the build_connector_meta call site"
grep -n "build_connector_meta\|kv_connector_metadata" $SP/vllm/v1/core/sched/scheduler.py | cut -c1-220
ctx vllm/v1/core/sched/scheduler.py "build_connector_meta" 14 6
md5f vllm/v1/core/sched/output.py
grep -n "kv_connector_metadata" $SP/vllm/v1/core/sched/output.py | cut -c1-220
md5f vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
md5f vllm_gaudi/xpu/patches/mamba_lmcache_glue.py
echo "=== the installed kit: the ARC_SNAP_PROBE seats"
grep -n "ARC_SNAP_PROBE" $SP/vllm_gaudi/xpu/patches/mamba_lmcache_glue.py $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py | cut -c1-200
echo "=== lmcache: the store path (through the image OWN interpreter)"
/opt/venv/bin/python - <<'"'"'PYEOF'"'"'
import hashlib
import inspect

import lmcache
from lmcache.v1 import cache_engine as ce
from lmcache.v1 import token_database as td

print("LMCACHE_VERSION", lmcache.__version__)
for m in (ce, td):
    b = open(m.__file__, "rb").read()
    print("FILE", m.__file__, "md5", hashlib.md5(b).hexdigest(), "lines", b.count(b"\n"))
for name, obj in [
    ("LMCacheEngine.store", ce.LMCacheEngine.store),
    ("LMCacheEngine.lookup", ce.LMCacheEngine.lookup),
    ("ChunkedTokenDatabase.process_tokens", td.ChunkedTokenDatabase.process_tokens),
]:
    print("=== " + name)
    try:
        src = inspect.getsource(obj)
        n = obj.__code__.co_firstlineno
        for i, ln in enumerate(src.split("\n")):
            print("L%d\t%s" % (n + i, ln))
    except Exception as e:
        print("ERR", repr(e)[:200])
PYEOF
echo "=== lmcache: the seed-bytes branch (the mamba store payload seat)"
grep -rn "lmc_seed_bytes" $SP/lmcache/ | cut -c1-220 | head -60
' > "$P/connector7.txt" 2>&1 || true
echo "CONNECTOR7_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/connector7.txt"
md5sum "$P/connector7.txt"
