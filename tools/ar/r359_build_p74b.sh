#!/bin/bash
# r359_build_p74b.sh -- P7.4b WORKING-CANDIDATE image (run on the rig):
# vllm-arc:v0.30.0-b70-p74b = cert32 + the 21-file vllm_gaudi delta of
# the 3b51130d content commit (PR #322, the r358c landing):
#   - the P7.2 qwen4 port tree, 19 files under vllm_gaudi/xpu/qwen4/
#     (incl. offload/ + ops/); host_view_ext.cpp ships as SOURCE --
#     expert_offload's lazy runtime JIT (torch cpp_extension.load into
#     /tmp/iexp_host_view_<pid>, warning-fallback on failure), an
#     expert-offload-leg boundary, never a first-serve dependency;
#   - the P7.3 wiring: vllm_gaudi/models/__init__.py (the lazy XPU
#     registration block) + vllm_gaudi/xpu/patches/qwen4_moe_config.py
#     (the qwen4_moe config adapter class);
#   - THE R358C FIX: vllm_gaudi/xpu/qwen4/model.py WITHOUT the
#     radiance W8A16-rename crutch (_normalize_w8a16_scale_suffix
#     removed -- the r358b paged re-leg's routed-experts death: the
#     recipe checkpoint ships plain fp8 block quant whose
#     .weight_scale_inv names are already the load-time param names;
#     the official r354-extracted load_weights applies no rename).  The
#     in-image assert proves the crutch ABSENT from the installed
#     bytes (a negative assert -- the defect class must not ship
#     again).
# The serve-side half of r358c (the --quantization fp8 override
# removal, the qwen4 checkpoint-native QUANT posture) is a SERVE
# SCRIPT fix staged by the ship step, not an image byte -- the re-leg
# gates on its boot.txt quant=<config-driven> line.
# Wheel half unchanged (inherited cert32/build34; the overlay follows
# the r300 staged-delta pattern: md5-verified files OVER the installed
# wheel bytes, __pycache__ purged in-image).  The wiring was proven
# live at r356 (R356_P73_WIRING_VERIFIED, 32 checks green, banked
# results/2026-12-05-p73-r356-qwen4-moe-wiring) and the adapter
# exonerated live in the p74 image at r358c (R358C_TOP_QC carrying
# the full fp8 block scheme, tools/ar/r358c_parse_probe.py); this
# build re-proves the same facts against the IMAGE's own installed
# bytes.  This is a WORKING CANDIDATE, not a certificate -- law 11:
# a candidate image may exist ungated; the certificate is the cut.
# No container is stopped or started by this script (docker build
# only; W14 undisturbed).
# Ship step (separate ssh call, md5-verified both sides) staged the
# delta tarball + sidecar at /root/build/p74stage_r359 BEFORE this
# runner (tools/ar/r359_ship_p74b.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74bctx_r359
STAGE=$R/p74stage_r359
IMG=vllm-arc:v0.30.0-b70-p74b
BASE=vllm-arc:v0.30.0-b70-cert32
FORK_SHA=3b51130dda2112bbba3ebec3d7d13c2a4f35fe77
CERT32_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
CFG_MD5=e60c338b9d205870348ee0a3f09a2c6d
CFG_SRC=/models/qwen4-35b-a3b-fp8/config.json
FILES=(
  vllm_gaudi/models/__init__.py
  vllm_gaudi/xpu/patches/qwen4_moe_config.py
  vllm_gaudi/xpu/qwen4/__init__.py
  vllm_gaudi/xpu/qwen4/draft_quant.py
  vllm_gaudi/xpu/qwen4/expert_offload.py
  vllm_gaudi/xpu/qwen4/host_view_ext.cpp
  vllm_gaudi/xpu/qwen4/hyperconnection.py
  vllm_gaudi/xpu/qwen4/indexer_qsa.py
  vllm_gaudi/xpu/qwen4/low_latency_gemm.py
  vllm_gaudi/xpu/qwen4/model.py
  vllm_gaudi/xpu/qwen4/model_state.py
  vllm_gaudi/xpu/qwen4/mtp.py
  vllm_gaudi/xpu/qwen4/offload/__init__.py
  vllm_gaudi/xpu/qwen4/offload/int6_table.py
  vllm_gaudi/xpu/qwen4/offload/ple_nvme.py
  vllm_gaudi/xpu/qwen4/ops/__init__.py
  vllm_gaudi/xpu/qwen4/ops/hc.py
  vllm_gaudi/xpu/qwen4/ops/qsa.py
  vllm_gaudi/xpu/qwen4/ple_layer.py
  vllm_gaudi/xpu/qwen4/qsa.py
  vllm_gaudi/xpu/qwen4/telemetry.py
)

# --- base image refuses: cert32 built on the 39302ee1 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R359_NO_BASE (cert32)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "cert32_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "cert32_fork_sha=$CERT32_SHA" ] \
  || { echo "R359_BASE_STALE ($MFB -- need cert32 built on 39302ee1)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74b_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74b_fork_sha=$FORK_SHA")
      echo "R359_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R359_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R359_UNEXPECTED_P74B_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r359 ship step) ---
[ -f "$STAGE/p74b_delta_r359.tar" ] \
  || { echo "R359_NO_STAGED_TARBALL (run the ship step tools/ar/r359_ship_p74b.sh)"; exit 1; }
[ -f "$STAGE/p74b_delta_r359.tar.md5" ] \
  || { echo "R359_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74b_delta_r359.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74b_delta_r359.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R359_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R359_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- the released checkpoint's config.json (staged read-only; the
# --- in-image assert parses it end-to-end through the wiring) ---
[ -f "$CFG_SRC" ] || { echo "R359_NO_CONFIG_JSON ($CFG_SRC)"; exit 1; }
GCM=$(md5sum "$CFG_SRC" | cut -d' ' -f1)
[ "$GCM" = "$CFG_MD5" ] \
  || { echo "R359_CONFIG_MD5_MISMATCH $GCM != $CFG_MD5"; exit 1; }

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74b_delta_r359.tar" -C "$CTX"
for f in "${FILES[@]}"; do
  [ -f "$CTX/$f" ] || { echo "R359_EXTRACT_MISSING $f"; exit 1; }
done
( cd "$CTX" && md5sum "${FILES[@]}" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "21" ] \
  || { echo "R359_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 21"; exit 1; }
cp "$CFG_SRC" "$CTX/cfg_config.json"
# the r358c negative preflight: the crutch must be absent from the
# staged bytes BEFORE the build spends anything on them
CRUTCH=$(grep -c "_normalize_w8a16_scale_suffix" "$CTX/vllm_gaudi/xpu/qwen4/model.py" || true)
[ "$CRUTCH" = "0" ] \
  || { echo "R359_STAGED_CRUTCH_PRESENT ($CRUTCH lines -- wrong tarball, the r358c fix is not in it)"; exit 1; }
echo "R359_CONTEXT_OK (21 files extracted, manifest cut, crutch absent)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74b_image_assert.py" <<'ASSERT_EOF'
"""p74b_image_assert.py -- the r359 P7.4b-candidate in-image proof.
Runs INSIDE the image build (and is byte-staged, not arg-templated).
Proves: the 21 overlay files installed byte-identical to the staged
committed bytes; py_compile clean; the four lazy registrations live
via the real register_model() under the no-habana arm; the adapter
registered + idempotent; the released config.json parsed end-to-end
through the image's own wiring to Qwen4ExpConfig with the dispatch
key preserved; and the r358c negative assert -- the W8A16-rename
crutch (_normalize_w8a16_scale_suffix) ABSENT from the installed
model.py.  CPU-only (no device dependency at config/registry time)."""
import hashlib
import pathlib
import py_compile
import shutil
import tempfile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74st")

# 1) the byte law: every staged file installed byte-identical
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 21, "manifest files {} != 21".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(
        rel, got, man[rel])
print("P74B_BYTES_OK 21 files installed byte-identical")

# 1b) the r358c negative assert: the W8A16-rename crutch is GONE from
# the installed bytes (the p74 defect must not ship again).  The
# provenance comment mentions the OLD name in prose -- the assert is
# on the live identifier: the def/call form
# "_normalize_w8a16_scale_suffix(" (with the call paren) matches code,
# never prose.
mod = (SP / "vllm_gaudi/xpu/qwen4/model.py").read_text(encoding="utf-8")
assert "_normalize_w8a16_scale_suffix(" not in mod, \
    "the W8A16-rename crutch is STILL in the installed model.py"
assert "def _normalize_w8a16_scale_suffix" not in mod, \
    "the W8A16-rename crutch def is STILL in the installed model.py"
print("P74B_CRUTCH_ABSENT the r358c fix installed (no W8A16 rename)")

# 2) py_compile every overlay python file; the qwen4 tree .py count
pys = sorted(rel for rel in man if rel.endswith(".py"))
assert len(pys) == 20, "overlay .py files {} != 20 (21 - the .cpp)".format(
    len(pys))
for rel in pys:
    py_compile.compile(str(SP / rel), doraise=True)
q4py = [p for p in (SP / "vllm_gaudi/xpu/qwen4").rglob("*.py")]
assert len(q4py) == 18, "qwen4 .py count {} != 18 (19 tree files - the cpp)".format(
    len(q4py))
print("P74B_PYCOMPILE_OK 20 overlay .py + qwen4 tree 18 .py + 1 .cpp")

# 3) the registration: the real register_model() under the XPU arm
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
EXPECT = {
    "Qwen4ExpForCausalLM": ("vllm_gaudi.xpu.qwen4.model",
                            "Qwen4ExpForCausalLM"),
    "Qwen4ExpForConditionalGeneration":
        ("vllm_gaudi.xpu.qwen4.model",
         "Qwen4ExpForConditionalGeneration"),
    "Qwen4ExpMTP": ("vllm_gaudi.xpu.qwen4.mtp", "Qwen4ExpMTP"),
    "Qwen4MoeForConditionalGeneration":
        ("vllm_gaudi.xpu.qwen4.model",
         "Qwen4ExpForConditionalGeneration"),
}
for name in sorted(EXPECT):
    assert name in ModelRegistry.models, "unregistered: " + name
    ent = ModelRegistry.models[name]
    strs = sorted(v for v in vars(ent).values()
                  if isinstance(v, str) and len(v) > 3)
    mod, cls = EXPECT[name]
    assert mod in strs and cls in strs, (name, strs)
print("P74B_REGISTRATION_OK 4 lazy paths live in ModelRegistry")

# 4) the adapter: registered, the idempotence guard
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
import vllm_gaudi.xpu.patches.qwen4_moe_config as ad  # noqa: E402
ad.apply()  # second call: the registry-key guard must no-op cleanly
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74B_ADAPTER_OK qwen4_moe registered + apply() idempotent")

# 5) the released config.json end-to-end through THIS image's wiring
# (the r358c probe proved the adapter preserves quantization_config;
# here it is asserted as part of the image's own parse)
d = pathlib.Path(tempfile.mkdtemp())
shutil.copy(ST / "cfg_config.json", d / "config.json")
from vllm.transformers_utils.config import get_config  # noqa: E402
cfg = get_config(str(d), trust_remote_code=False)
assert type(cfg).__name__ == "Qwen4ExpConfig", type(cfg).__name__
assert cfg.model_type == "qwen4_exp", cfg.model_type
assert list(getattr(cfg, "architectures", [])) == \
    ["Qwen4MoeForConditionalGeneration"], getattr(cfg, "architectures", None)
qc = getattr(cfg, "quantization_config", None)
assert isinstance(qc, dict) and qc.get("quant_method") == "fp8", qc
assert list(qc.get("weight_block_size", [])) == [128, 128], qc
t = cfg.text_config
assert t.num_hidden_layers == 40, t.num_hidden_layers
assert t.num_experts == 256 and t.num_experts_per_tok == 8
assert list(t.ple_layer_ids) == [2], t.ple_layer_ids
assert t.indexer_budget == 2048, t.indexer_budget
assert t.full_attention_interval == 4, t.full_attention_interval
assert t.vocab_size == 248320, t.vocab_size
assert type(getattr(cfg, "vision_config", None)).__name__ == \
    "Qwen4ExpVisionConfig"
assert hasattr(cfg.text_config, "mtp"), "mtp block absent at text level"
print("P74B_CONFIG_PARSE_OK released config.json -> Qwen4ExpConfig"
      " (dispatch key preserved, fp8 block scheme preserved, all fields present)")
print("P74B_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74b (r359) -- P7.4b WORKING CANDIDATE: cert32 + the
# 21-file vllm_gaudi delta of the \${FORK_SHA} content commit (PR
# #322, the r358c landing): the P7.2 qwen4 port tree (19 files,
# vllm_gaudi/xpu/qwen4/ incl. offload/ + ops/; host_view_ext.cpp as
# source -- the lazy runtime JIT of expert_offload, warning-fallback,
# a P7.5+ boundary) + the P7.3 wiring (models/__init__.py the lazy
# XPU registration block + patches/qwen4_moe_config.py the qwen4_moe
# config adapter) + THE R358C FIX (model.py WITHOUT the radiance
# W8A16-rename crutch -- the recipe checkpoint ships plain fp8 block
# quant whose .weight_scale_inv names are already the load-time param
# names; the official r354-extracted load_weights applies no rename).
# Wiring proven live at r356 (R356_P73_WIRING_VERIFIED, 32 checks,
# banked results/2026-12-05-p73-r356-qwen4-moe-wiring) + the adapter
# exonerated live at r358c (R358C_TOP_QC full fp8 block scheme,
# tools/ar/r358c_parse_probe.py); the in-image assert re-proves the
# same facts against the image's own installed bytes + the crutch-
# absent negative assert.  WORKING CANDIDATE -- NOT a certificate
# (law 11).  Wheel + .so pins inherited from cert32.
FROM vllm-arc:v0.30.0-b70-cert32

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 cfg_config.json p74b_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    mkdir -p \$SP/vllm_gaudi/xpu/qwen4/offload \\
             \$SP/vllm_gaudi/xpu/qwen4/ops; \\
    cp -r /tmp/p74st/vllm_gaudi/xpu/qwen4/. \\
          \$SP/vllm_gaudi/xpu/qwen4/; \\
    cp /tmp/p74st/vllm_gaudi/xpu/patches/qwen4_moe_config.py \\
       \$SP/vllm_gaudi/xpu/patches/qwen4_moe_config.py; \\
    cp /tmp/p74st/vllm_gaudi/models/__init__.py \\
       \$SP/vllm_gaudi/models/__init__.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74b_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74b=P7.4b WORKING CANDIDATE -- cert32 + the 21-file vllm_gaudi delta of the \${FORK_SHA} content commit (PR #322, the r358c landing): the P7.2 qwen4 port tree (19 files, vllm_gaudi/xpu/qwen4/ incl. offload/ + ops/) + the P7.3 wiring (models/__init__.py the lazy XPU registration block: three Qwen4Exp names + the Qwen4MoeForConditionalGeneration alias; patches/qwen4_moe_config.py the qwen4_moe config adapter class) + THE R358C FIX: model.py WITHOUT the radiance W8A16-rename crutch (_normalize_w8a16_scale_suffix removed -- the r358b paged re-leg's routed-experts death: the recipe checkpoint ships plain fp8 block quant [128,128] whose .weight_scale_inv names are already the load-time param names; the official r354-extracted load_weights applies no rename; the in-image assert proves the crutch ABSENT). Adapter exonerated live at r358c (R358C_TOP_QC full fp8 block scheme, tools/ar/r358c_parse_probe.py). Serve-side half of r358c = the qwen4 checkpoint-native QUANT posture in serve_arc_b70.sh (staged by the r359 ship). WORKING CANDIDATE -- NOT a certificate (law 11): first serve = P7.4 re-leg, qwen4 text-only, W14 restore discipline."; \\
      echo "p74b_fork_sha=\${FORK_SHA}"; \\
      echo "p74b_built=\${BUILT}"; \\
      echo "p74b_built_by=r359"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74b; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74b /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -5 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r359] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R359_P74B_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -4 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74b_fork_sha=$FORK_SHA\$" \
  || { echo "R359_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run -i --rm --entrypoint /bin/bash "$IMG" -c \
  'cd /opt/venv/lib/python3.12/site-packages && md5sum -c -' \
  < "$CTX/overlay.md5" \
  || { echo "R359_INSTALLED_BYTES_MISMATCH"; exit 1; }
echo "R359_IMAGE_OK $IMG p74b_fork_sha=$FORK_SHA (21 files verified installed, crutch absent)"
echo "R359_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.4b candidate cut; NEXT: the first-serve re-leg (qwen4 text-only, checkpoint-native quant, the paged PLE posture, W14 restore discipline)"
