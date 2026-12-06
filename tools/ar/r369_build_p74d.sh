#!/bin/bash
# r369_build_p74d.sh -- P7.5b LAYER-VOICE image (run on the rig):
# vllm-arc:v0.30.0-b70-p74d = p74c + the 1-file ple_nvme.py overlay of
# the 0bb0040a content commit (PR #339, the r369 landing):
#   - THE R369 CONSTRUCTION-TIME TIER RECORD in
#     vllm_gaudi/xpu/qwen4/offload/ple_nvme.py (the ONLY vllm_gaudi byte
#     that differs from the p74c content commit 0c1d9347): ONE
#     logger.info in PleNvmePager.__init__ immediately after the PageLRU
#     construction -- "PLE paged tier: %s cache_pages=%d cache_gb=%s
#     page_size=%d" -- so every pager construction prints the resolved
#     cache tier: the whole-table 15 GiB posture prints
#     cache_pages=3932160, the 8 GB donor default 2097152. The r368
#     instrument finding's remedy: /proc/<pid>/environ proved
#     unfaithful for titled engine processes, ple_nvme.py had no
#     construction-time log, and the demand-grown tier meant no RAM
#     delta discriminates 15 GiB from 8 GB on a 3-prompt battery -- so
#     the layer's own voice becomes the engine-side proof of the tier,
#     the same way the skin/quant/compile/dtype/topk posture lines
#     already prove their axes at boot.
#   - THE LOGGER MECHANICS (root-caused from the banked r368 evidence):
#     the record rides vllm's own logger object (from vllm.logger
#     import logger -- the ple_layer.py:21 precedent) at INFO level,
#     because vllm-namespace INFO lands FORMATTED from worker processes
#     (the banked (Worker_TP0 pid=739) INFO ... [model_runner.py:396]
#     proof) while a __name__-scoped vllm_gaudi logger only surfaces
#     lastResort WARNING-only (the expert_offload.py:687 "workers drop
#     INFO" mechanism) -- an INFO that never lands would be a second
#     instrument finding, not the remedy.
# This build re-proves the record's FORM against the image's OWN
# INSTALLED bytes (the live layerlog-form assert) + the tier ARITHMETIC
# the leg gate depends on (PleCacheConfig.from_env on synthetic env
# dicts: 15 -> 3932160, the default -> 2097152, CPU-only, no device, no
# table files) + the registration/adapter/config chain (inherited from
# the p74c assert -- the overlay touched only offload/ple_nvme.py, but
# the assert re-proves the package still imports and registers cleanly).
# The serve-side vehicle is UNCHANGED: serve_arc_b70.sh r368
# (6d048b02cf17ea615e0c6a685b1447a0) -- the layer-voice leg boots the
# r368 champion posture verbatim (ARC_PLE_CACHE_GB=15 + ARC_QSA_FUSED=1
# on the qwen4 candidate posture).
# Overlay follows the r300 staged-delta pattern (md5-verified files
# OVER the installed wheel bytes, __pycache__ purged in-image). This is
# a WORKING CANDIDATE, not a certificate -- law 11: a candidate image
# may exist ungated; the certificate is the cut. No container is
# stopped or started by this script (docker build only; W14
# undisturbed). Ship step (separate ssh call, md5-verified both sides)
# staged the delta tarball + sidecar at /root/build/p74stage_r369
# BEFORE this runner (tools/ar/r369_ship_p74d.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74dctx_r369
STAGE=$R/p74stage_r369
IMG=vllm-arc:v0.30.0-b70-p74d
BASE=vllm-arc:v0.30.0-b70-p74c
FORK_SHA=0bb0040a300f658958c6759bf84365efbce36e87
P74C_SHA=0c1d9347b8958f3c8ac2458b44822da20c99e2dd
PLEF=vllm_gaudi/xpu/qwen4/offload/ple_nvme.py

# --- base image refuses: p74c built on the 0c1d9347 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R369_NO_BASE (p74c)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74c_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74c_fork_sha=$P74C_SHA" ] \
  || { echo "R369_BASE_STALE ($MFB -- need p74c built on 0c1d9347)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74d_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74d_fork_sha=$FORK_SHA")
      echo "R369_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R369_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R369_UNEXPECTED_P74D_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r369 ship step) ---
[ -f "$STAGE/p74d_delta_r369.tar" ] \
  || { echo "R369_NO_STAGED_TARBALL (run the ship step tools/ar/r369_ship_p74d.sh)"; exit 1; }
[ -f "$STAGE/p74d_delta_r369.tar.md5" ] \
  || { echo "R369_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74d_delta_r369.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74d_delta_r369.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R369_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R369_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74d_delta_r369.tar" -C "$CTX"
[ -f "$CTX/$PLEF" ] \
  || { echo "R369_EXTRACT_MISSING $PLEF"; exit 1; }
( cd "$CTX" && md5sum "$PLEF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R369_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
# the r369 FORM preflight: the staged bytes must carry the layer voice
# BEFORE the build spends anything on them (byte-form keys, the r363b
# law)
LOGIMP=$(grep -c '^from vllm.logger import logger$' "$CTX/$PLEF" || true)
LOGCALL=$(grep -c '^        logger.info($' "$CTX/$PLEF" || true)
LOGMSG=$(grep -c '^            "PLE paged tier: %s cache_pages=%d cache_gb=%s page_size=%d",$' "$CTX/$PLEF" || true)
LRUANCHOR=$(grep -c '^        self._lru = PageLRU(config.cache_pages, on_evict=self._note_evict)$' "$CTX/$PLEF" || true)
HDR=$(grep -c '^# Rewrites: r369' "$CTX/$PLEF" || true)
[ "$LOGIMP" = "1" ] && [ "$LOGCALL" = "1" ] && [ "$LOGMSG" = "1" ] && [ "$LRUANCHOR" = "1" ] && [ "$HDR" = "1" ] \
  || { echo "R369_STAGED_FORM_WRONG (import=$LOGIMP call=$LOGCALL msg=$LOGMSG lru=$LRUANCHOR hdr=$HDR -- not the r369 layer-voice bytes)"; exit 1; }
echo "R369_CONTEXT_OK (1 file extracted, manifest cut, the r369 tier-record forms present)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74d_image_assert.py" <<'ASSERT_EOF'
"""p74d_image_assert.py -- the r369 P7.5b-candidate in-image proof.
Runs INSIDE the image build (and is byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 1-file ple_nvme.py
overlay installed byte-identical to the staged committed bytes; the
r369 construction-time tier record's FORM live in the installed pager
(the vllm-logger import + the 8-space logger.info call + the tierlog
message + the LRU anchor + the header rewrite record -- byte-form keys,
never bare tokens, the r363b law); the tier ARITHMETIC the leg gate
depends on (PleCacheConfig.from_env on synthetic env dicts, CPU-only);
py_compile clean; and the inherited registration/adapter/config chain
still whole (the overlay touched only offload/ple_nvme.py -- the
re-proves guard against an overlay that broke the package import).
CPU-only (no device dependency; no table files -- the config resolve
check never constructs the pager)."""
import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74st")

# 1) the byte law: the staged file installed byte-identical
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 1, "manifest files {} != 1".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(
        rel, got, man[rel])
print("P74D_BYTES_OK 1 file installed byte-identical (offload/ple_nvme.py)")

# 2) THE LIVE LAYERLOG-FORM ASSERT: the r369 tier record present in the
# INSTALLED pager -- byte-form keys, never bare tokens (the r363b law;
# the port header legitimately names the rewrite)
kp = (SP / "vllm_gaudi/xpu/qwen4/offload/ple_nvme.py").read_text(
    encoding="utf-8")
lines = kp.splitlines()
def count_form(prefix):
    return sum(1 for ln in lines if ln == prefix)
logimp = count_form("from vllm.logger import logger")
logcall = count_form("        logger.info(")
logmsg = count_form('            "PLE paged tier: %s cache_pages=%d '
                    'cache_gb=%s page_size=%d",')
lruanchor = count_form("        self._lru = PageLRU(config.cache_pages, "
                       "on_evict=self._note_evict)")
hdr = sum(1 for ln in lines if ln.startswith("# Rewrites: r369"))
assert logimp == 1, "vllm-logger import count {} != 1".format(logimp)
assert logcall == 1, "8-space logger.info call count {} != 1".format(logcall)
assert logmsg == 1, "tierlog message line count {} != 1".format(logmsg)
assert lruanchor == 1, "PageLRU anchor count {} != 1".format(lruanchor)
assert hdr == 1, "header rewrite record count {} != 1".format(hdr)
print("P74D_LAYERLOG_FORM_OK the r369 tier record live in the installed"
      " pager (vllm-logger import x1, logger.info call x1, tierlog"
      " message x1, LRU anchor x1, header record x1)")

# 3) THE TIER ARITHMETIC (the leg gate depends on these exact numbers):
# from_env on synthetic dicts -- CPU-only, no os.environ mutation, no
# table files, never constructs the pager
from vllm_gaudi.xpu.qwen4.offload.ple_nvme import PleCacheConfig  # noqa: E402
cfg15 = PleCacheConfig.from_env({"VLLM_PLE_NVME_DIR": "/x",
                                 "VLLM_PLE_CACHE_GB": "15"})
assert cfg15.cache_gb == 15.0, "cache_gb {} != 15.0".format(cfg15.cache_gb)
assert cfg15.cache_bytes == 16106127360, \
    "cache_bytes {} != 16106127360".format(cfg15.cache_bytes)
assert cfg15.cache_pages == 3932160, \
    "whole-table cache_pages {} != 3932160".format(cfg15.cache_pages)
cfg8 = PleCacheConfig.from_env({"VLLM_PLE_NVME_DIR": "/x"})
assert cfg8.cache_gb == 8.0, "default cache_gb {} != 8.0".format(cfg8.cache_gb)
assert cfg8.cache_pages == 2097152, \
    "default cache_pages {} != 2097152".format(cfg8.cache_pages)
rendered = "PLE paged tier: {} cache_pages={} cache_gb={} page_size={}".format(
    cfg15.table_name, cfg15.cache_pages, cfg15.cache_gb, cfg15.page_size)
assert rendered == ("PLE paged tier: ple_ngram.int6 cache_pages=3932160"
                    " cache_gb=15.0 page_size=4096"), rendered
print("P74D_TIERLOG_RESOLVE_OK from_env arithmetic exact"
      " (15 -> 3932160 pages; the 8 GB default -> 2097152;"
      " rendered: " + rendered + ")")

# 4) py_compile the overlay + the whole qwen4 tree (the overlay must not
# break the package)
py_compile.compile(str(SP / "vllm_gaudi/xpu/qwen4/offload/ple_nvme.py"),
                   doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18".format(len(q4py))
for p in sorted(q4py):
    py_compile.compile(str(p), doraise=True)
print("P74D_PYCOMPILE_OK offload/ple_nvme.py + the qwen4 tree 18 .py")

# 5) the inherited chain re-proves: the registration + the adapter
# (the overlay touched only offload/ple_nvme.py -- these prove the
# package still imports and wires cleanly on top of the new bytes)
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74D_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74D_ADAPTER_OK qwen4_moe registered")

# 6) the installed offload.ple_nvme module imports (the overlay added a
# module-level vllm-logger import -- this proves the module loads with
# it; PleNvmePager + PleCacheConfig present on the installed surface)
import vllm_gaudi.xpu.qwen4.offload.ple_nvme as ple_nvme  # noqa: E402
assert hasattr(ple_nvme, "PleNvmePager"), "PleNvmePager absent"
assert hasattr(ple_nvme, "PleCacheConfig"), "PleCacheConfig absent"
assert hasattr(ple_nvme, "logger"), "the vllm logger import is absent"
print("P74D_PLENVME_IMPORT_OK the installed offload.ple_nvme module"
      " imports (PleNvmePager + PleCacheConfig + the vllm logger live)")
print("P74D_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74d (r369) -- P7.5b LAYER-VOICE CANDIDATE: p74c + the
# 1-file ple_nvme.py overlay of the \${FORK_SHA} content commit (PR
# #339): THE R369 CONSTRUCTION-TIME TIER RECORD (one logger.info in
# PleNvmePager.__init__ naming the resolved cache tier -- cache_pages/
# cache_gb/page_size; the whole-table 15 GiB posture prints 3932160,
# the 8 GB donor default 2097152), the r368 instrument finding's
# remedy. INFO rides vllm's own logger object (the ple_layer.py
# precedent -- vllm-namespace INFO lands formatted from workers).
# The in-image assert re-proves the record's FORM against the
# installed bytes + the tier arithmetic + the inherited
# registration/adapter chain. Serve vehicle UNCHANGED (serve_arc_b70.sh
# r368, 6d048b02 -- the layer-voice leg boots the r368 champion posture
# verbatim).  WORKING CANDIDATE -- NOT a certificate (law 11).  Wheel +
# .so pins inherited from p74c.
FROM vllm-arc:v0.30.0-b70-p74c

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74d_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py \\
       \$SP/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74d_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74d=P7.5b LAYER-VOICE CANDIDATE -- p74c + the 1-file ple_nvme.py overlay of the \${FORK_SHA} content commit (PR #339): THE R369 CONSTRUCTION-TIME TIER RECORD (one logger.info in PleNvmePager.__init__ immediately after the PageLRU construction -- 'PLE paged tier: <table> cache_pages=<N> cache_gb=<G> page_size=<S>' -- so every pager construction prints the resolved cache tier: the whole-table 15 GiB posture prints cache_pages=3932160, the 8 GB donor default 2097152; the r368 instrument finding's remedy: /proc/<pid>/environ proved unfaithful for titled engine processes, the layer had no construction-time log, and the demand-grown tier meant no RAM delta discriminates the budgets on a 3-prompt battery -- the layer's own voice becomes the engine-side proof, the same way the skin/quant/compile/dtype/topk posture lines prove their axes. INFO rides vllm's own logger object at INFO level -- the ple_layer.py precedent: vllm-namespace INFO lands formatted from worker processes (the banked model_runner.py:396 proof), while a __name__-scoped vllm_gaudi logger only surfaces lastResort WARNING-only (the expert_offload.py:687 law). In-image asserts: the overlay installed byte-identical; the live layerlog FORM on the installed bytes; the tier arithmetic (15 -> 3932160, default -> 2097152); py_compile over the 18-file qwen4 tree; the registration/adapter chain; the installed offload.ple_nvme module import). Serve vehicle UNCHANGED (serve_arc_b70.sh r368 6d048b02 -- the layer-voice leg boots the r368 champion posture: ARC_PLE_CACHE_GB=15 + ARC_QSA_FUSED=1 on the qwen4 candidate posture, W14 restore discipline). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74d_fork_sha=\${FORK_SHA}"; \\
      echo "p74d_built=\${BUILT}"; \\
      echo "p74d_built_by=r369"; \\
      echo "p74d_parent=p74c_fork_sha=$P74C_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74d; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74d /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -5 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r369] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R369_P74D_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -4 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74d_fork_sha=$FORK_SHA\$" \
  || { echo "R369_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R369_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R369_IMAGE_OK $IMG p74d_fork_sha=$FORK_SHA (1 file verified installed, the r369 construction-time tier record live)"
echo "R369_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.5b candidate cut; NEXT: the layer-voice re-leg (ARC_PLE_CACHE_GB=15 + ARC_QSA_FUSED=1 on the qwen4 posture: text-only, checkpoint-native quant, paged PLE, TRUE eager, checkpoint-native dtype, the fixed fused selection, the R369_LAYERLOG_OK gate on cache_pages=3932160; W14 restore discipline)"
