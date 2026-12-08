#!/bin/bash
# r391_build_p74j.sh -- the P7.7b r389+r390 kit-repair image (run on the
# rig): vllm-arc:v0.30.0-b70-p74j = p74i + the 1-file lmcint kit
# overlay of the 12c3fd7cc6f43d5565e4adedafab7583c038b758 content
# commit (PR #376, the r389+r390 kit repair -- the ONLY vllm_gaudi bytes
# that differ from the p74i content commit 62e9c60c):
#   - r389 THE WRAPPER-BLIND WALK HEALED: the UniformTypeKVCacheSpecs
#     branch FIRST iterating kv_cache_specs.items() (the wheel's own
#     iter_layer_specs() convention), per-layer classification with the
#     MLAAttentionSpec idx THIRD CLASS before the Full/Sliding branch
#     (the subclass trap: MLA SUBCLASSES FullAttentionSpec -- on the
#     wrong order the 128-wide idx rows join _attn_layer_names and the
#     p628 uniform-row gate refires), the CircularBufferSpec ring
#     skipped (prefix_cacheable False), the plain chains kept VERBATIM
#     below (the dense lane's certified ARC_LMC=0 path byte-preserved).
#   - r390 THE COMPRESSED IDX CACHE JOINS THE STORE/RETRIEVE SET as the
#     third cache class: QSAIdxPageConnector (block-granular, the
#     index-share law -- ONE block-id space), _init_qsa_idx_engine
#     (CPU-only, sync, the floored pool ratio so the idx horizon >= the
#     attn horizon), the register laws (structural states/width, the
#     dtype-true row_bytes override, the index-share block-count law) +
#     the register-tail VACUITY guard, the lockstep lag-path "i"-tuple
#     capture + the mamba -> idx -> attn flush replay with the
#     failure-propagation consistency laws (no attn row ever banked
#     without its idx row), the idx-first immediate store, the retrieve
#     equality check, and THE LOAD-EVENT INSTRUMENT (the non-vacuity
#     proof: lmcache 0.5.6 logs STORE events but has NO INFO-level
#     retrieval event).
# This build re-proves the repair's FORM against the image's OWN
# INSTALLED bytes: the 22 needle forms count=1 + the p74i wrapper-blind
# walk head PROVEN GONE (the stale-image refusal -- an image carrying
# the defect bytes must fail the build) + the EIGHT inherited kit md5s
# (the r387-proven set -- the overlay is 1 file) + the AST structure
# census (the connector's 8 methods, the walk isinstance LINE order,
# the engine builder) + py_compile over the whole kit + the import
# smoke (the kit module imports, the new symbols live) + the inherited
# registration/adapter chain + the r372 idx-dtype resolver. CPU-only
# (no device dependency). The serve-side vehicle is UNCHANGED (the
# r386 build c02fa7a2). Overlay follows the r300 staged-delta pattern.
# WORKING CANDIDATE, not a certificate -- law 11. No container is
# stopped or started (docker build only; W14 undisturbed). Ship step
# (separate ssh call) staged the delta tarball + sidecar at
# /root/build/p74stage_r391 BEFORE this runner
# (tools/ar/r391_ship_p74j.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74jctx_r391
STAGE=$R/p74stage_r391
IMG=vllm-arc:v0.30.0-b70-p74j
BASE=vllm-arc:v0.30.0-b70-p74i
FORK_SHA=12c3fd7cc6f43d5565e4adedafab7583c038b758
P74I_SHA=62e9c60c0ce5166ebdab8fad7b583169481490fa
P74G_SHA=7c6bdf08aac14f544ae3f4d5441831132932d268
KITF=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
NEW_KIT_MD5=f080d9121e887058dd26296238112995   # the repaired kit (12c3fd7c)

# --- base image refuses: p74i built on the 62e9c60c content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R391_NO_BASE (p74i)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74i_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74i_fork_sha=$P74I_SHA" ] \
  || { echo "R391_BASE_STALE ($MFB -- need p74i built on 62e9c60c)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74i_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74i_built_by=r377a" ] \
  || { echo "R391_BASE_NOT_R377A_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74j_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74j_fork_sha=$FORK_SHA")
      echo "R391_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R391_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R391_UNEXPECTED_P74J_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r391 ship step) ---
[ -f "$STAGE/p74j_delta_r391.tar" ] \
  || { echo "R391_NO_STAGED_TARBALL (run the ship step tools/ar/r391_ship_p74j.sh)"; exit 1; }
[ -f "$STAGE/p74j_delta_r391.tar.md5" ] \
  || { echo "R391_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74j_delta_r391.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74j_delta_r391.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R391_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R391_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74j_delta_r391.tar" -C "$CTX"
[ -f "$CTX/$KITF" ] \
  || { echo "R391_EXTRACT_MISSING $KITF"; exit 1; }
NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)
[ "$NCTX" = "1" ] \
  || { echo "R391_EXTRACT_UNEXPECTED ($NCTX files -- the overlay is 1 file)"; exit 1; }
( cd "$CTX" && md5sum "$KITF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R391_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
STAGE_MD5=$(cut -d' ' -f1 "$CTX/overlay.md5")
[ "$STAGE_MD5" = "$NEW_KIT_MD5" ] \
  || { echo "R391_STAGE_MD5_WRONG (extracted $STAGE_MD5 != the repaired kit $NEW_KIT_MD5 -- the tarball is not the 12c3fd7c bytes)"; exit 1; }

# the r389+r390 FORM preflight on the EXTRACTED bytes (the same 22-form
# set the ship proved on the pinned bytes, the r363b law)
need() {  # need <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/$KITF" || true)
  [ "$n" = "1" ] || { echo "R391_STAGED_KIT_FORM_WRONG ($2 count=$n)"; exit 1; }
}
need '                if isinstance(spec, UniformTypeKVCacheSpecs):' "THE R389 WRAPPER BRANCH"
need '                            isinstance(layer_spec, MLAAttentionSpec)' "THE IDX THIRD CLASS"
need '                            and getattr(layer_spec, "tokens_per_state", 1) > 1' "the compressed-cache discriminator"
need '                elif isinstance(spec, MambaSpec):' "the plain mamba chain"
need '                elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):' "the plain attn chain"
need 'class QSAIdxPageConnector(GPUConnectorInterface):' "THE R390 CONNECTOR"
need 'def _init_qsa_idx_engine(' "the idx engine builder"
need '    engine_name = f"{ENGINE_NAME}-qsa_idx"' "the dedicated engine name"
need '                    "LMCache compressed idx layers: %d (third cache class; "' "the walk census"
need '                        "QSA idx register: %d tensors (blocks=%d, "' "the register census"
need '                            "QSA idx dtype override: row_bytes %d -> %d "' "the dtype override census"
need '            "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, "' "the pool census"
need '                        "LMCache load event: req=%s attn=%d idx=%d tokens",' "THE LOAD-EVENT INSTRUMENT"
need '                "arc r390: QSA idx engine built but no idx tensors "' "the vacuity guard"
need '                            f"QSA idx retrieve mismatch for req "' "the retrieve equality raise"
need '                            "i",' "the lag i-tuple capture"
need '                if kind != "i" or rid in failed or rid in idx_failed:' "the flush idx filter"
need '            if kind != "a" or rid in failed or rid in idx_failed:' "the attn consistency law"
need '                        "Lagged QSA idx store failed for req %s; dropping "' "the flush propagation law"
OLDWALK=$(grep -cE '^                if isinstance\(spec, MambaSpec\):$' "$CTX/$KITF" || true)
[ "$OLDWALK" = "0" ] \
  || { echo "R391_STAGED_KIT_FORM_WRONG (the p74i wrapper-blind walk head present, count=$OLDWALK -- stale bytes)"; exit 1; }
echo "R391_CONTEXT_OK (1 file extracted, md5 $STAGE_MD5 = the repaired kit; the r389+r390 forms present with the wrapper-blind walk head GONE)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74j_image_assert.py" <<'ASSERT_EOF'
"""p74j_image_assert.py -- the r391 P7.7b kit-repair candidate
in-image proof. Runs INSIDE the image build (byte-staged, not
arg-templated). Proves against the image's OWN INSTALLED bytes: the
1-file kit overlay installed byte-identical to the staged committed
bytes; the EIGHT inherited kit md5s (the r387-proven set -- the overlay
is 1 file); the 22 r389+r390 repair forms live with the p74i
wrapper-blind walk head PROVEN GONE (the stale-image refusal); the AST
structure census (the connector's 8 methods, the walk isinstance LINE
order: the wrapper branch first + the MLA-compressed class before every
Full/Sliding classification); py_compile clean over the whole kit; the
import smoke (the kit module imports, the new symbols live) + the
inherited registration/adapter chain + the r372 idx-dtype resolver.
CPU-only (no device dependency)."""
import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74st")

# 1) the byte law: the staged file installed byte-identical (1 file)
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 1, "manifest files {} != 1".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(rel, got, man[rel])
print("P74J_BYTES_OK 1 file installed byte-identical (the repaired"
      " lmcint/vllm_v1_adapter.py, md5 {})".format(got))

# 2) the EIGHT inherited kit md5s (the r387-proven set -- the overlay
#    is 1 file; a corrupted base refuses here)
INHERITED = [
    ("vllm_gaudi/xpu/patches/lmcache_hma_connector.py",
     "8348b5bbf3d1ea1d318594d2e7740ccf"),
    ("vllm_gaudi/xpu/patches/mamba_lmcache_glue.py",
     "631473074ec3ac3a4e2ef5c3226f534e"),
    ("vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py",
     "fcfd5db732ca318f8b24ff5a2f82e06c"),
    ("vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py",
     "04408d2e12cbdd8587cac4633624b7bc"),
    ("vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py",
     "6ecc121ed92f56355948f7d9644552b7"),
    ("vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py",
     "51c89c6374d3e47d1fa37e1a73f63f7d"),
    ("vllm_gaudi/xpu/patches/lmcint/__init__.py",
     "1f3e97d33cc8c0875c68138ff44b2e4b"),
    ("vllm_gaudi/xpu/patches/lmcint/utils.py",
     "b5300ee017ce5e3c833b0d438372066b"),
]
for rel, want in INHERITED:
    p = SP / rel
    assert p.is_file(), "missing inherited kit file {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == want, "INHERITED KIT DRIFTED {}: {} != {}".format(rel, got, want)
print("P74J_INHERITED_OK the 8 inherited kit files byte-identical to"
      " the r387-proven set (the overlay is 1 file)")

# 3) THE LIVE WIRING-FORM ASSERT: the r389+r390 forms present in the
#    INSTALLED module, the p74i wrapper-blind walk head GONE (the
#    stale-image refusal -- byte-form keys, never bare tokens)
KQF = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
lines = KQF.read_text(encoding="utf-8").splitlines()

def count_form(form):
    return sum(1 for ln in lines if ln == form)

FORMS = [
    ('                MLAAttentionSpec,', "the r389 import entry"),
    ('                UniformTypeKVCacheSpecs,', "the wrapper import entry"),
    ('                if isinstance(spec, UniformTypeKVCacheSpecs):', "THE R389 WRAPPER BRANCH (walk head)"),
    ('                        if isinstance(layer_spec, MambaSpec):', "per-layer mamba classification"),
    ('                            isinstance(layer_spec, MLAAttentionSpec)', "THE IDX THIRD CLASS"),
    ('                            and getattr(layer_spec, "tokens_per_state", 1) > 1', "the compressed-cache discriminator"),
    ('                elif isinstance(spec, MambaSpec):', "the plain mamba chain (dense preserved)"),
    ('                elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):', "the plain attn chain (dense preserved)"),
    ('class QSAIdxPageConnector(GPUConnectorInterface):', "THE R390 CONNECTOR"),
    ('def _init_qsa_idx_engine(', "the idx engine builder"),
    ('    engine_name = f"{ENGINE_NAME}-qsa_idx"', "the dedicated engine name"),
    ('                    "LMCache compressed idx layers: %d (third cache class; "', "the walk census line"),
    ('                        "QSA idx register: %d tensors (blocks=%d, "', "the register census line"),
    ('                            "QSA idx dtype override: row_bytes %d -> %d "', "the dtype-true override census"),
    ('            "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, "', "the pool scale-down census"),
    ('                        "LMCache load event: req=%s attn=%d idx=%d tokens",', "THE LOAD-EVENT INSTRUMENT"),
    ('                "arc r390: QSA idx engine built but no idx tensors "', "the register-tail vacuity guard"),
    ('                            f"QSA idx retrieve mismatch for req "', "the retrieve equality raise"),
    ('                            "i",', "the lag-path lockstep i-tuple capture"),
    ('                if kind != "i" or rid in failed or rid in idx_failed:', "the flush idx replay filter"),
    ('            if kind != "a" or rid in failed or rid in idx_failed:', "the attn replay consistency law"),
    ('                        "Lagged QSA idx store failed for req %s; dropping "', "the flush failure-propagation law"),
]
for form, label in FORMS:
    n = count_form(form)
    assert n == 1, "kit form {} count {} != 1 ({!r})".format(label, n, form)
oldwalk = sum(1 for ln in lines if ln == "                if isinstance(spec, MambaSpec):")
assert oldwalk == 0, ("THE P74I WRAPPER-BLIND WALK HEAD STILL PRESENT"
                     " (count={}) -- this image would re-die at the p628"
                     " gate on the first qwen4 LMC boot".format(oldwalk))
print("P74J_KIT_FORM_OK the r389+r390 repair lives in the installed kit"
      " (22 forms count=1: the wrapper-first per-layer walk with the"
      " idx third class, the connector, the engine, the register/store/"
      "retrieve/load-event instruments; the wrapper-blind walk head GONE)")

# 4) THE AST STRUCTURE CENSUS (the banked r389_r390_structure_probe
#    logic, adapted to the installed path): the connector's method
#    census + the walk isinstance LINE order
import ast

src = KQF.read_text(encoding="utf-8")
tree = ast.parse(src)
classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
funcs = {n.name: n for n in tree.body
         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
conn = classes.get("QSAIdxPageConnector")
assert conn is not None, "QSAIdxPageConnector missing"
methods = [m.name for m in conn.body
           if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
assert methods == ["__init__", "get_shape", "initialize_kvcaches_ptr",
                   "_block_ids", "from_gpu", "to_gpu",
                   "batched_from_gpu", "batched_to_gpu"], \
    "connector methods drifted: {}".format(methods)
assert "_init_qsa_idx_engine" in funcs, "_init_qsa_idx_engine missing"
init = None
for m in classes["LMCacheConnectorV1Impl"].body:
    if isinstance(m, ast.FunctionDef) and m.name == "__init__":
        init = m
        break
assert init is not None, "LMCacheConnectorV1Impl.__init__ not found"

tests = []
for node in ast.walk(ast.Module(body=init.body, type_ignores=[])):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance" and node.args):
        second = node.args[1]
        if isinstance(second, ast.Name):
            tests.append((node.lineno, second.id))
        elif isinstance(second, ast.Tuple):
            tests.extend((node.lineno, e.id) for e in second.elts
                         if isinstance(e, ast.Name))
tests.sort()
watch = ("UniformTypeKVCacheSpecs", "MambaSpec", "MLAAttentionSpec",
         "FullAttentionSpec", "SlidingWindowSpec")
seq = [t for _, t in tests if t in watch]
uni = [i for i, t in enumerate(seq) if t == "UniformTypeKVCacheSpecs"]
mla = [i for i, t in enumerate(seq) if t == "MLAAttentionSpec"]
full = [i for i, t in enumerate(seq) if t == "FullAttentionSpec"]
assert uni and min(uni) < min(full), (
    "walk isinstance LINE order wrong: {} (the wrapper branch must come"
    " FIRST)".format(seq))
assert min(mla) < min(full), (
    "walk isinstance LINE order wrong: {} (the MLA-compressed class"
    " must classify before every Full/Sliding classification -- the"
    " subclass trap)".format(seq))
assert "MambaSpec" in seq, "mamba classification vanished from the walk"
print("P74J_AST_OK the connector's 8 methods + the walk isinstance"
      " LINE order ({}): the wrapper branch FIRST, the MLA-compressed"
      " class before every Full/Sliding classification".format(seq))

# 5) py_compile the overlay + the whole kit tree
py_compile.compile(str(KQF), doraise=True)
kit_py = sorted((SP / "vllm_gaudi/xpu/patches/lmcint").glob("*.py"))
assert len(kit_py) == 5, "lmcint .py count {} != 5".format(len(kit_py))
for p in kit_py:
    py_compile.compile(str(p), doraise=True)
for rel, _ in INHERITED:
    if rel.endswith(".py"):
        py_compile.compile(str(SP / rel), doraise=True)
print("P74J_PYCOMPILE_OK the repaired kit + the whole lmcint tree + the"
      " inherited patch files")

# 6) the import smoke + the inherited chain re-proofs: the kit module
#    imports with the new symbols live, the registration + the adapter
#    + the r372 idx-dtype resolver
import os  # noqa: E402
import torch  # noqa: E402
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74J_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74J_ADAPTER_OK qwen4_moe registered")
import importlib  # noqa: E402
from vllm_gaudi.xpu.patches.lmcache_hma_connector import (  # noqa: E402
    _install_src_overrides,
)
# THE RESOLUTION-ORDER LAW (the r42/p45 circular-import lesson): the kit
# NEVER imports bare -- the src-override finder installs FIRST (exactly
# the boot order: the lmcache_connector hook runs _install ->
# _install_src_overrides -> the vendored lmcache_integration package
# execs the fork's light lmcint/__init__ instead of the stock one, which
# would import multi_process_adapter -> CudaIPCWrapper -> ImportError on
# lmcache 0.5.6+arc1). Importing through the ENGINE path proves the real
# boot chain works with the repaired kit.
_install_src_overrides()
kit = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1."
    "lmcache_integration.vllm_v1_adapter")
assert hasattr(kit, "QSAIdxPageConnector"), "the r390 connector missing at import"
assert hasattr(kit, "_init_qsa_idx_engine"), "the idx engine builder missing at import"
print("P74J_IMPORT_OK the repaired kit imports through the ENGINE path"
      " (src-override finder first, the lmcint sources swapped in --"
      " QSAIdxPageConnector + _init_qsa_idx_engine live)")
from vllm_gaudi.xpu.qwen4.indexer_qsa import (  # noqa: E402
    resolve_indexer_kv_dtype,
)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
dt, srcv = resolve_indexer_kv_dtype()
assert dt is torch.bfloat16 and srcv == "auto", \
    "unset resolve {} {} != bfloat16/auto".format(dt, srcv)
os.environ["VLLM_QSA_INDEXER_KV_DTYPE"] = "fp8"
dt, srcv = resolve_indexer_kv_dtype()
assert dt is torch.float8_e4m3fn and srcv == "fp8", \
    "fp8 resolve {} {} != float8_e4m3fn/fp8".format(dt, srcv)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
print("P74J_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74J_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74j (r391) -- the P7.7b KIT-REPAIR CANDIDATE:
# p74i + the 1-file lmcint kit overlay of the \${FORK_SHA} content
# commit (PR #376, the r389+r390 kit repair): r389 the wrapper-blind
# walk healed (the UniformTypeKVCacheSpecs branch FIRST per the wheel's
# own iter_layer_specs() convention, the MLAAttentionSpec idx THIRD
# CLASS classified before Full/Sliding -- it SUBCLASSES
# FullAttentionSpec -- the CircularBufferSpec ring skipped, the plain
# chains VERBATIM so the dense lane's certified ARC_LMC=0 path stays
# byte-preserved); r390 the compressed idx cache joins the store/
# retrieve set as the third cache class (QSAIdxPageConnector
# block-granular under the index-share law, the CPU-only dedicated
# engine with the floored pool ratio, the register laws + the vacuity
# guard, the lockstep lag-path capture + the mamba -> idx -> attn flush
# replay with the consistency laws, the idx-first immediate store, the
# retrieve equality check, THE LOAD-EVENT INSTRUMENT -- the non-vacuity
# proof). The r388 first-EVER qwen4 LMCache boot died at the kit's own
# fail-loud p628 gate on the wrapper-blind walk (the five-width raise
# [128, 140, 512, 196608, 573440]); the r388b survey located both root
# defects and THIS overlay fixes both. In-image asserts: the overlay
# installed byte-identical; the 8 inherited kit md5s (the r387-proven
# set); the 22 repair forms PRESENT + the p74i wrapper-blind walk head
# PROVEN GONE (the stale-image refusal); the AST structure census (the
# connector's 8 methods, the walk isinstance LINE order); py_compile
# over the whole kit; the import smoke + the registration/adapter
# chain + the r372 resolver. Serve vehicle UNCHANGED (the r386 build
# c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law 11).
FROM vllm-arc:v0.30.0-b70-p74i

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74st/vllm_gaudi
COPY overlay.md5 p74j_image_assert.py /tmp/p74st/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74st/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \\
       \$SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74st/p74j_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74j=P7.7b KIT-REPAIR CANDIDATE -- p74i + the 1-file lmcint kit overlay of the \${FORK_SHA} content commit (PR #376, the r389+r390 kit repair): r389 the wrapper-blind group-classification walk HEALED (the r388 first-EVER qwen4 LMCache boot died at the kit's own fail-loud p628 gate: the 0.30 hybrid-manager assembly wraps each group's spec in UniformTypeKVCacheSpecs so the kit's raw isinstance chain matched NOTHING -- attn_names=[], the dense-form metadata fallback, the five-width raise [128, 140, 512, 196608, 573440]; the repair walks the per-layer kv_cache_specs.items() per the wheel's own iter_layer_specs() convention with the MLAAttentionSpec idx THIRD CLASS classified BEFORE the Full/Sliding branch -- it SUBCLASSES FullAttentionSpec, the subclass trap -- the CircularBufferSpec ring skipped [prefix_cacheable False], the plain chains kept VERBATIM below so the dense lane's certified ARC_LMC=0 path stays byte-preserved); r390 the compressed QSA idx cache JOINS the store/retrieve set as the third cache class (the r388b survey answer: no tolerance mechanism exists, idx states are not re-derivable on externally hit tokens, and the unloaded external region holds unzeroed freed-block residue that can win topk slots = silent quality corruption -- QSAIdxPageConnector block-granular under the index-share law [ONE block-id space], the CPU-only sync dedicated engine with the FLOORED pool ratio [idx horizon >= attn horizon, the attn engine the lookup authority], the register laws [structural states/width, the dtype-true row_bytes override, the index-share block-count law] + the register-tail VACUITY guard, the lockstep lag-path i-tuple capture + the mamba -> idx -> attn flush replay with the failure-propagation consistency laws [no attn row ever banked without its idx row], the idx-first immediate store, the retrieve equality check, and THE LOAD-EVENT INSTRUMENT 'LMCache load event: req=%s attn=%d idx=%d tokens' -- the non-vacuity proof: lmcache 0.5.6 logs STORE events but has NO INFO-level retrieval event and the r388b dense-lane vacuity proved ZERO actual LMC retrievals have EVER fired on ANY lane). Both defects upstream-inherited (the r388b wheel census). In-image asserts: the overlay installed byte-identical; the 8 inherited kit md5s (the r387-proven set); the 22 repair forms PRESENT + the p74i wrapper-blind walk head PROVEN GONE (the stale-image refusal); the AST structure census; py_compile over the whole kit; the import smoke + the registration/adapter chain + the r372 resolver. Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74j_fork_sha=\${FORK_SHA}"; \\
      echo "p74j_built=\${BUILT}"; \\
      echo "p74j_built_by=r391"; \\
      echo "p74j_parent=p74i_fork_sha=$P74I_SHA"; \\
      echo "p74j_grandparent=p74g_fork_sha=$P74G_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74j; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74j /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74st; \\
    tail -7 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r391] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R391_P74J_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -6 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74j_fork_sha=$FORK_SHA\$" \
  || { echo "R391_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  | grep -q "$NEW_KIT_MD5" \
  || { echo "R391_INSTALLED_KIT_MD5_MISMATCH (want $NEW_KIT_MD5)"; exit 1; }
echo "R391_IMAGE_OK $IMG p74j_fork_sha=$FORK_SHA (1 file verified installed, md5 $NEW_KIT_MD5: the r389 wrapper-first per-layer walk + the r390 third cache class end-to-end, the p74i wrapper-blind walk head GONE, the 8 inherited kit files byte-identical)"
echo "R391_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7b kit-repair candidate cut; NEXT: the churn-cell re-leg (tools/ar/r392_lmc_releg_ab.sh -- cell A the champion+LMC posture: the walk census 10 idx layers + the idx register census + THE CHURN-CELL GATE [pass 1 a long probe -> CHURN ~384k unique tokens until native eviction -> pass 2 local-hit-0/external-full THE LOAD FIRES, the first actual LMC retrieval on any lane, the load-event line the non-vacuity proof + the LMC-served byte-identity]; cell B the LMC-off control with the REPAIRED KVTC/KVTIB gate forms; W14 restore discipline)"
