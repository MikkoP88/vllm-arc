#!/bin/bash
# r399_build_p74l.sh -- the P7.7b r398-kit image (run on the rig):
# vllm-arc:v0.30.0-b70-p74l = p74k + the 1-file lmcint kit overlay of
# the 50c4f0758467bf39210a939633817255dd2a9326 content commit (PR
# #381, the r398 mamba pool-view fix -- the ONLY vllm_gaudi bytes
# that differ from the p74k content commit 3d367f82):
#   - r398 the mamba pool-view fix (the r394 cell-A death: the legacy
#     whole-storage [num_blocks, page_bytes] view raised "shape
#     '[3517, 589981]' is invalid" on qwen4's HMA wheel -- ALL pool
#     classes share ONE raw buffer there (a mamba layer's
#     untyped_storage() spans the whole 1.94 GiB KV budget), the
#     mamba pages are PADDED (573440 true + pad = 589824) while the
#     floored page_bytes was 589981, and num_blocks 3517 is PRIME --
#     the view cannot exist on that pool by construction; the third
#     first-execution defect in the register chain r388 -> r392 ->
#     r394, each dying exactly ONE register site further): the legacy
#     view survives GATED -- taken ONLY when exact AND page_bytes ==
#     the walk's padded-page capture (every proven dense-GDN lane
#     byte-preserved, the gate proven on banked dense live numbers
#     6035 x 917504 = 5537136640 exact) -- otherwise per-GROUP dense
#     page-REGION views derived from the tensors THEMSELVES, never
#     from config counts (storage_offset x element_size -> region
#     start, the second layer's offset delta -> _g_psb cross-checked
#     against the walk capture -- a layout drift REFUSES at boot
#     never corrupts at first store, stride(0) in {L*psb, psb} both
#     page-grid orders, the region bounds-checked, one view per
#     group); the connector dedup key is now the tuple (data_ptr,
#     storage_offset, shape) -- a bare data_ptr() key would collapse
#     the FOUR distinct per-group region views of the one shared
#     buffer down to the first, silently losing three pools; the
#     seedless single-view to_gpu/from_gpu REFUSE LOUDLY on
#     multi-view pools (both live store/load paths ride the v136
#     boundary SEEDS and never touch the pool pages); new walk
#     captures _mamba_group_layers + _mamba_page_size_padded (the
#     SPEC's padded page at classification time -- the register-time
#     derivation needs it after the v136b override re-points
#     _mamba_page_size_bytes to the TRUE content page).
# This build re-proves the converged repair's FORM against the image's
# OWN INSTALLED bytes: the 109-form needle set (103 positive forms at
# expected counts + 6 stale forms PROVEN GONE -- the stale-image
# refusal: an image carrying the pre-r393/r396/r398 bytes must fail
# the build) + the EIGHT inherited kit md5s (the overlay is 1 file) +
# the AST structure census (the connector's 8 methods, the walk
# isinstance LINE order in BOTH arms, the engine builders
# module-level) + THE r398 ORDERING LAWS (the register chain: the
# padded capture before the exact gate before the region loop before
# the census log before the wiring; the store guard before the load
# guard; the tuple key before the dedup collapse) + py_compile over
# the whole kit + the import smoke (the kit module imports through
# the ENGINE path, the symbols live) + the inherited
# registration/adapter chain + the r372 idx-dtype resolver + THE
# ITEMSIZE PROBE (the r393 law: the torch dtype-API assumption
# re-proven ON THIS IMAGE before any boot rides it). CPU-only (no
# device dependency). The serve-side vehicle is UNCHANGED (the r386
# build c02fa7a2). Overlay follows the r300 staged-delta pattern.
# WORKING CANDIDATE, not a certificate -- law 11. No container is
# stopped or started (docker build only; W14 undisturbed). Ship step
# (separate ssh call) staged the delta tarball + sidecar at
# /root/build/p74stage_r399 BEFORE this runner
# (tools/ar/r399_ship_p74l.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74lctx_r399
STAGE=$R/p74stage_r399
IMG=vllm-arc:v0.30.0-b70-p74l
BASE=vllm-arc:v0.30.0-b70-p74k
FORK_SHA=50c4f0758467bf39210a939633817255dd2a9326
P74K_SHA=3d367f824f265ccf91f0cf4cf2ba86b5b3a3da44
P74J_SHA=12c3fd7cc6f43d5565e4adedafab7583c038b758
P74I_SHA=62e9c60c0ce5166ebdab8fad7b583169481490fa
KITF=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
NEW_KIT_MD5=c3d6c9973fbee61ae74b9e89e611ba81   # the r398 kit (50c4f075, 5180 lines)

# --- base image refuses: p74k built on the 3d367f82 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R399_NO_BASE (p74k)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74k_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74k_fork_sha=$P74K_SHA" ] \
  || { echo "R399_BASE_STALE ($MFB -- need p74k built on 3d367f82)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74k_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74k_built_by=r397" ] \
  || { echo "R399_BASE_NOT_R397_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74l_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74l_fork_sha=$FORK_SHA")
      echo "R399_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R399_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R399_UNEXPECTED_P74L_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r399 ship step) ---
[ -f "$STAGE/p74l_delta_r399.tar" ] \
  || { echo "R399_NO_STAGED_TARBALL (run the ship step tools/ar/r399_ship_p74l.sh)"; exit 1; }
[ -f "$STAGE/p74l_delta_r399.tar.md5" ] \
  || { echo "R399_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74l_delta_r399.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74l_delta_r399.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R399_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R399_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74l_delta_r399.tar" -C "$CTX"
[ -f "$CTX/$KITF" ] \
  || { echo "R399_EXTRACT_MISSING $KITF"; exit 1; }
NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)
[ "$NCTX" = "1" ] \
  || { echo "R399_EXTRACT_UNEXPECTED ($NCTX files -- the overlay is 1 file)"; exit 1; }
( cd "$CTX" && md5sum "$KITF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R399_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
STAGE_MD5=$(cut -d' ' -f1 "$CTX/overlay.md5")
[ "$STAGE_MD5" = "$NEW_KIT_MD5" ] \
  || { echo "R399_STAGE_MD5_WRONG (extracted $STAGE_MD5 != the r398 kit $NEW_KIT_MD5 -- the tarball is not the 50c4f075 bytes)"; exit 1; }

# the converged-repair FORM preflight on the EXTRACTED bytes (the same
# needle set the ship proved on the pinned bytes, the r363b law)
need() {  # need <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF" || true)
  [ "$n" = "$1" ] || { echo "R399_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
# r389 anchors (inherited from p74j)
need 1 "if isinstance(spec, UniformTypeKVCacheSpecs):" "the r389 wrapper branch"
need 1 "isinstance(layer_spec, MLAAttentionSpec)" "the r389 idx third class"
need 1 'getattr(layer_spec, "tokens_per_state", 1) > 1' "the r389 compressed discriminator"
need 1 "elif isinstance(spec, MambaSpec):" "the r389 plain mamba chain"
need 1 "elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):" "the r389 plain attn chain"
# r390 anchors (inherited from p74j)
need 1 "class QSAIdxPageConnector(GPUConnectorInterface):" "the r390 connector"
need 1 "def _init_qsa_idx_engine(" "the r390 idx engine builder"
need 1 'engine_name = f"{ENGINE_NAME}-qsa_idx"' "the r390 dedicated engine name"
need 1 "QSA idx register: %d tensors (blocks=%d, " "the r390 register census"
need 1 "QSA idx dtype override: row_bytes %d -> %d " "the r390 dtype override census"
need 1 "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, " "the r390 pool census"
need 1 "arc r390: QSA idx engine built but no idx tensors " "the r390 vacuity guard"
need 1 "QSA idx retrieve mismatch for req " "the r390 retrieve equality"
# r393 anchors (inherited from p74k)
need 1 'if not hasattr(_kv_dtype, "itemsize"):' "the r393 itemsize guard"
need 1 "_attn_chunk_bytes = int(_kv_dtype.itemsize)" "the r393 chunk-bytes itemsize"
need 1 "row_bytes=int(_ihs * _idt.itemsize)" "the r393 row-bytes itemsize"
# r396 anchors (inherited from p74k)
need 1 'len(getattr(kv_cache_config, "kv_cache_groups", [])) > 1' "the r396 walk-entry widening"
need 1 "if _walk_needed:" "the r396 walk gate"
need 2 "attn_groups.append(" "the r396 per-group census append"
need 2 'attn_groups[0]["layer_names"]' "the r396 primary layer-names law"
need 1 "chunk-shrink class" "the r396 chunk LCM raise"
need 1 'config.chunk_size % int(_ag["block_size"]) != 0' "the r396 chunk LCM modulo"
need 1 "Multi-group attention models do not support" "the r396 layerwise disable"
need 1 "LMCache multi-group attention:" "the r396 census log"
need 1 "_sched_kvh, _sched_hs = self._attn_primary_geom" "the r396 scheduler mirror"
need 1 "f\"{ENGINE_NAME}-attn{_xg['group_idx']}\"" "the r396 worker extras loop"
need 1 "LMCache attn extra engine built:" "the r396 extra engine log"
need 1 "carries mixed per-layer " "the r396 per-group gate raise"
need 1 "bug, not a model limitation" "the r396 per-group gate bug text"
need 1 "boot with ARC_LMC=0 for this model." "the walk-less gate (historical, kept)"
need 1 "if self._attn_layer_names and self._mamba_group_idx is None:" "the r396 pure-attn register branch"
need 1 'Multi-group register_kv_caches: %d primary attn ' "the r396 multi-group register log"
need 1 "self._attn_extra_kvcaches.append(_xkvs)" "the r396 extras registration block"
need 1 "LMCache extra attn register:" "the r396 extras registration log"
need 1 "'s tensors missing from " "the r396 extras missing raise"
need 1 "extra attention engines built but not all" "the r396 generalized vacuity"
need 1 '"ax",' "the r396 lag ax tuple"
need 1 "extra_failed: set[str] = set()" "the r396 flush extra_failed set"
need 1 "or rid in extra_failed" "the r396 flush attn skip law"
need 1 "_extra_imm_failed = False" "the r396 immediate extras flag"
need 1 "Immediate extra attn store failed" "the r396 immediate consistency law"
need 1 "dropping its pending primary attn" "the r396 flush consistency law"
need 1 "x_ret = _xeng.retrieve(" "the r396 load extras retrieve"
need 1 "slot_mapping=_xms[_xi].to(device)[" "the r396 load extras slot slice"
need 1 "Extra attn retrieve mismatch" "the r396 load equality raise"
need 1 "extras_served = 0" "the r396 extras served counter"
need 1 '"extras=%d tokens",' "the r396 instrument extras form"
need 1 "attn pool view permute is not contiguous" "the r396 r43 guard"
need 1 "refusing to reshape a silent copy" "the r396 r43 refusal law"
need 1 "_attn_bs = attn_block_size if attn_block_size is not None else block_size" "the r396 factory attn_bs resolve"
need 1 "enumerate(request.attn_extra_slot_mappings)" "the r396 factory extra mapping loop"
need 4 "attn_block_size=self._attn_block_size," "the r396 call-site attn_block_size"
need 4 "attn_extra_groups=(self._attn_extra_groups or None)," "the r396 call-site extra groups"
# the kept tensor element_size calls (r393 record: TENSOR calls survive)
need 1 "_tt.element_size() * self.width_elems != self.row_bytes" "the kept tensor element_size"
need 1 "_meas_row = _meas_width * _i0.element_size()" "the kept meas tensor element_size"
# r398 anchors (the mamba pool-view fix -- new this rung)
need 1 "self._mamba_group_layers: list[list[str]] = []" "the r398 group-layers field"
need 1 "self._mamba_page_size_padded: int | None = None" "the r398 padded-page field"
need 2 "mamba_group_layers: list[list[str]] = []" "the r398 walk local group lists (field+local)"
need 1 "group_mamba_names: list[str] = []" "the r398 walk group_mamba_names"
need 1 "mamba_group_layers.append(list(group_mamba_names))" "the r398 uniform-arm append"
need 1 "mamba_group_layers.append(list(group.layer_names))" "the r398 mambaspec-arm append"
need 1 "self._mamba_group_layers = mamba_group_layers" "the r398 walk assign group layers"
need 1 "self._mamba_page_size_padded = spec.page_size_bytes" "the r398 mambaspec-arm padded assign"
need 4 "self._mamba_page_size_padded" "the r398 padded-page bare count"
need 3 "self._mamba_group_layers" "the r398 group-layers bare count"
need 2 "mamba_group_layers.append(" "the r398 walk append count"
need 1 "num_blocks * page_bytes == storage.nbytes()" "the r398 exact-branch storage gate"
need 1 "page_bytes == _psb_padded" "the r398 exact-branch padded gate"
need 1 "_psb_padded = self._mamba_page_size_padded" "the r398 padded capture read"
need 1 "arc r398: mamba pool view reached without the walk's " "the r398 padded capture assert"
need 1 "raw.view(torch.uint8).view(num_blocks, page_bytes)" "the r398 legacy view now gated"
need 1 "pool_views = []" "the r398 region-views init"
need 1 "_raw_u8 = raw.view(torch.uint8)" "the r398 raw u8 base"
need 1 "for g_layers in self._mamba_group_layers:" "the r398 register group loop"
need 1 "arc r398: empty mamba group layer list" "the r398 empty-group assert"
need 1 "arc r398: mamba group head tensor missing " "the r398 group-head missing assert"
need 1 "_eb = _t0.element_size()" "the r398 head element_size"
need 1 "_npages = int(_t0.shape[0])" "the r398 head npages"
need 1 "_stride0_b = int(_t0.stride(0)) * _eb" "the r398 head stride0 bytes"
need 1 "_off0_b = int(_t0.storage_offset()) * _eb" "the r398 head offset bytes"
need 1 "arc r398: mamba group second tensor " "the r398 second-tensor assert"
need 1 "_g_psb = _psb_padded" "the r398 psb seed"
need 1 "_g_psb == _psb_padded" "the r398 psb cross-check"
need 1 "the page-grid layout law" "the r398 page-grid law text"
need 1 "assert _npages > 0" "the r398 npages assert"
need 1 "assert _stride0_b in (" "the r398 stride law"
need 1 "len(g_layers) * _g_psb," "the r398 stride L*psb form"
need 1 "dense (B,L) page-grid law broke on group " "the r398 stride law text"
need 1 "_region = _npages * len(g_layers) * _g_psb" "the r398 region bytes"
need 1 "assert _off0_b + _region <= storage.nbytes()" "the r398 bounds assert"
need 1 "does not describe this pool" "the r398 bounds law text"
need 1 ".view(_npages * len(g_layers), _g_psb)" "the r398 region view"
need 1 "Mamba pool (arc r398 per-group regions): storage " "the r398 region census log"
need 1 "self._mamba_kvcaches = pool_views" "the r398 kvcaches assign"
need 1 "self.mamba_engine.post_init(kvcaches=pool_views)" "the r398 post_init views"
need 2 "kvcaches=pool_views" "the r398 views wiring count"
need 1 "seen: dict[tuple, torch.Tensor] = {}" "the r398 tuple dedup decl"
need 1 "int(t.storage_offset())," "the r398 tuple key offset"
need 1 "tuple(t.shape)," "the r398 tuple key shape"
need 1 "arc r398: seedless mamba store on a padded multi-group " "the r398 seedless store guard"
need 1 "arc r398: seedless mamba load on a padded multi-group " "the r398 seedless load guard"
need 2 "if len(self.kvcaches or []) != 1:" "the r398 seedless single-view law"
need 2 "the v136 boundary-" "the r398 seed law text count"
# the stale-kit refusals: the p74j-era + p74k-era forms PROVEN GONE
GONE() {  # GONE <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/$KITF" || true)
  [ "$n" = "0" ] || { echo "R399_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
GONE 'LMCache load event: req=%s attn=%d idx=%d tokens",' "the p74j one-line load-event instrument"
GONE "_kv_dtype.element_size()" "the p74j dtype element_size call (the r392 death)"
GONE "_idt.element_size()" "the p74j idt element_size call (the r393 latent twin)"
GONE "pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)" "the p74k unconditional legacy view (the r394 death)"
GONE "seen.setdefault(t.untyped_storage().data_ptr(), t)" "the p74k bare data_ptr dedup key"
GONE "[pool_view]" "the p74k single-view wiring"
echo "R399_CONTEXT_OK (1 file extracted, md5 $STAGE_MD5 = the r398 kit; the r389+r390+r393+r396+r398 forms at expected counts -- 103 positive, the 6 stale forms GONE)"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74l_image_assert.py" <<'ASSERT_EOF'
"""p74l_image_assert.py -- the r399 P7.7b r398-kit candidate in-image
proof. Runs INSIDE the image build (byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 1-file kit overlay
installed byte-identical to the staged committed bytes; the EIGHT
inherited kit md5s (the r387-proven set -- the overlay is 1 file); the
converged-repair forms live (r389 walk + r390 third class + r393
itemsize + r396 per-attention-group + r398 the mamba pool-view fix)
with the 6 stale forms PROVEN GONE (the stale-image refusal); the AST
structure census (the connector's 8 methods, the walk isinstance LINE
order in BOTH arms: the wrapper branch first + the MLA-compressed
class before every Full/Sliding classification, the engine builders
module-level); THE r398 ORDERING LAWS (the register chain: the padded
capture before the exact gate before the region loop before the census
log before the wiring; the store guard before the load guard; the
tuple key before the dedup collapse); py_compile clean over the whole
kit; the import smoke (the kit module imports through the ENGINE
path, the new symbols live) + the inherited registration/adapter chain
+ the r372 idx-dtype resolver + THE ITEMSIZE PROBE (the r393 law: the
torch dtype-API assumption re-proven on THIS image before any boot
rides it). CPU-only (no device dependency)."""
import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74lst")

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
print("P74L_BYTES_OK 1 file installed byte-identical (the r398"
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
print("P74L_INHERITED_OK the 8 inherited kit files byte-identical to"
      " the r387-proven set (the overlay is 1 file)")

# 3) THE LIVE WIRING-FORM ASSERT: the converged set present in the
#    INSTALLED module, the stale forms GONE (byte-form keys, never
#    bare tokens)
KQF = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
text = KQF.read_text(encoding="utf-8")

# (label, needle, expected_count)
FORMS = [
    ("r389 wrapper branch", "if isinstance(spec, UniformTypeKVCacheSpecs):", 1),
    ("r389 idx third class", "isinstance(layer_spec, MLAAttentionSpec)", 1),
    ("r389 compressed discriminator", 'getattr(layer_spec, "tokens_per_state", 1) > 1', 1),
    ("r389 plain mamba chain", "elif isinstance(spec, MambaSpec):", 1),
    ("r389 plain attn chain", "elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):", 1),
    ("r390 connector", "class QSAIdxPageConnector(GPUConnectorInterface):", 1),
    ("r390 idx engine builder", "def _init_qsa_idx_engine(", 1),
    ("r390 dedicated engine name", 'engine_name = f"{ENGINE_NAME}-qsa_idx"', 1),
    ("r390 register census", "QSA idx register: %d tensors (blocks=%d, ", 1),
    ("r390 dtype override census", "QSA idx dtype override: row_bytes %d -> %d ", 1),
    ("r390 pool census", "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, ", 1),
    ("r390 vacuity guard", "arc r390: QSA idx engine built but no idx tensors ", 1),
    ("r390 retrieve equality", "QSA idx retrieve mismatch for req ", 1),
    ("r393 itemsize guard", 'if not hasattr(_kv_dtype, "itemsize"):', 1),
    ("r393 chunk-bytes itemsize", "_attn_chunk_bytes = int(_kv_dtype.itemsize)", 1),
    ("r393 row-bytes itemsize", "row_bytes=int(_ihs * _idt.itemsize)", 1),
    ("r396 walk-entry widening", 'len(getattr(kv_cache_config, "kv_cache_groups", [])) > 1', 1),
    ("r396 walk gate", "if _walk_needed:", 1),
    ("r396 per-group census append", "attn_groups.append(", 2),
    ("r396 primary layer-names law", 'attn_groups[0]["layer_names"]', 2),
    ("r396 chunk LCM raise", "chunk-shrink class", 1),
    ("r396 chunk LCM modulo", 'config.chunk_size % int(_ag["block_size"]) != 0', 1),
    ("r396 layerwise disable", "Multi-group attention models do not support", 1),
    ("r396 census log", "LMCache multi-group attention:", 1),
    ("r396 scheduler mirror", "_sched_kvh, _sched_hs = self._attn_primary_geom", 1),
    ("r396 worker extras loop", "f\"{ENGINE_NAME}-attn{_xg['group_idx']}\"", 1),
    ("r396 extra engine log", "LMCache attn extra engine built:", 1),
    ("r396 per-group gate raise", "carries mixed per-layer ", 1),
    ("r396 per-group gate bug text", "bug, not a model limitation", 1),
    ("walk-less gate (historical, kept)", "boot with ARC_LMC=0 for this model.", 1),
    ("r396 pure-attn register branch", "if self._attn_layer_names and self._mamba_group_idx is None:", 1),
    ("r396 multi-group register log", "Multi-group register_kv_caches: %d primary attn ", 1),
    ("r396 extras registration block", "self._attn_extra_kvcaches.append(_xkvs)", 1),
    ("r396 extras registration log", "LMCache extra attn register:", 1),
    ("r396 extras missing raise", "'s tensors missing from ", 1),
    ("r396 generalized vacuity", "extra attention engines built but not all", 1),
    ("r396 lag ax tuple", '"ax",', 1),
    ("r396 flush extra_failed set", "extra_failed: set[str] = set()", 1),
    ("r396 flush attn skip law", "or rid in extra_failed", 1),
    ("r396 immediate extras flag", "_extra_imm_failed = False", 1),
    ("r396 immediate consistency law", "Immediate extra attn store failed", 1),
    ("r396 flush consistency law", "dropping its pending primary attn", 1),
    ("r396 load extras retrieve", "x_ret = _xeng.retrieve(", 1),
    ("r396 load extras slot slice", "slot_mapping=_xms[_xi].to(device)[", 1),
    ("r396 load equality raise", "Extra attn retrieve mismatch", 1),
    ("r396 extras served counter", "extras_served = 0", 1),
    ("r396 instrument extras form", '"extras=%d tokens",', 1),
    ("r396 r43 guard", "attn pool view permute is not contiguous", 1),
    ("r396 r43 refusal law", "refusing to reshape a silent copy", 1),
    ("r396 factory attn_bs resolve", "_attn_bs = attn_block_size if attn_block_size is not None else block_size", 1),
    ("r396 factory extra mapping loop", "enumerate(request.attn_extra_slot_mappings)", 1),
    ("r396 call-site attn_block_size", "attn_block_size=self._attn_block_size,", 4),
    ("r396 call-site extra groups", "attn_extra_groups=(self._attn_extra_groups or None),", 4),
    ("kept tensor element_size", "_tt.element_size() * self.width_elems != self.row_bytes", 1),
    ("kept meas tensor element_size", "_meas_row = _meas_width * _i0.element_size()", 1),
    ("r398 group-layers field", "self._mamba_group_layers: list[list[str]] = []", 1),
    ("r398 padded-page field", "self._mamba_page_size_padded: int | None = None", 1),
    ("r398 walk local group lists (field+local)", "mamba_group_layers: list[list[str]] = []", 2),
    ("r398 walk group_mamba_names", "group_mamba_names: list[str] = []", 1),
    ("r398 uniform-arm append", "mamba_group_layers.append(list(group_mamba_names))", 1),
    ("r398 mambaspec-arm append", "mamba_group_layers.append(list(group.layer_names))", 1),
    ("r398 walk assign group layers", "self._mamba_group_layers = mamba_group_layers", 1),
    ("r398 mambaspec-arm padded assign", "self._mamba_page_size_padded = spec.page_size_bytes", 1),
    ("r398 padded-page bare count", "self._mamba_page_size_padded", 4),
    ("r398 group-layers bare count", "self._mamba_group_layers", 3),
    ("r398 walk append count", "mamba_group_layers.append(", 2),
    ("r398 exact-branch storage gate", "num_blocks * page_bytes == storage.nbytes()", 1),
    ("r398 exact-branch padded gate", "page_bytes == _psb_padded", 1),
    ("r398 padded capture read", "_psb_padded = self._mamba_page_size_padded", 1),
    ("r398 padded capture assert", "arc r398: mamba pool view reached without the walk's ", 1),
    ("r398 legacy view now gated", "raw.view(torch.uint8).view(num_blocks, page_bytes)", 1),
    ("r398 region-views init", "pool_views = []", 1),
    ("r398 raw u8 base", "_raw_u8 = raw.view(torch.uint8)", 1),
    ("r398 register group loop", "for g_layers in self._mamba_group_layers:", 1),
    ("r398 empty-group assert", "arc r398: empty mamba group layer list", 1),
    ("r398 group-head missing assert", "arc r398: mamba group head tensor missing ", 1),
    ("r398 head element_size", "_eb = _t0.element_size()", 1),
    ("r398 head npages", "_npages = int(_t0.shape[0])", 1),
    ("r398 head stride0 bytes", "_stride0_b = int(_t0.stride(0)) * _eb", 1),
    ("r398 head offset bytes", "_off0_b = int(_t0.storage_offset()) * _eb", 1),
    ("r398 second-tensor assert", "arc r398: mamba group second tensor ", 1),
    ("r398 psb seed", "_g_psb = _psb_padded", 1),
    ("r398 psb cross-check", "_g_psb == _psb_padded", 1),
    ("r398 page-grid law text", "the page-grid layout law", 1),
    ("r398 npages assert", "assert _npages > 0", 1),
    ("r398 stride law", "assert _stride0_b in (", 1),
    ("r398 stride L*psb form", "len(g_layers) * _g_psb,", 1),
    ("r398 stride law text", "dense (B,L) page-grid law broke on group ", 1),
    ("r398 region bytes", "_region = _npages * len(g_layers) * _g_psb", 1),
    ("r398 bounds assert", "assert _off0_b + _region <= storage.nbytes()", 1),
    ("r398 bounds law text", "does not describe this pool", 1),
    ("r398 region view", ".view(_npages * len(g_layers), _g_psb)", 1),
    ("r398 region census log", "Mamba pool (arc r398 per-group regions): storage ", 1),
    ("r398 kvcaches assign", "self._mamba_kvcaches = pool_views", 1),
    ("r398 post_init views", "self.mamba_engine.post_init(kvcaches=pool_views)", 1),
    ("r398 views wiring count", "kvcaches=pool_views", 2),
    ("r398 tuple dedup decl", "seen: dict[tuple, torch.Tensor] = {}", 1),
    ("r398 tuple key offset", "int(t.storage_offset()),", 1),
    ("r398 tuple key shape", "tuple(t.shape),", 1),
    ("r398 seedless store guard", "arc r398: seedless mamba store on a padded multi-group ", 1),
    ("r398 seedless load guard", "arc r398: seedless mamba load on a padded multi-group ", 1),
    ("r398 seedless single-view law", "if len(self.kvcaches or []) != 1:", 2),
    ("r398 seed law text count", "the v136 boundary-", 2),
]
for label, form, want in FORMS:
    got = text.count(form)
    assert got == want, "kit form {} count {} != {} ({!r})".format(label, got, want, form)
GONE_FORMS = [
    ("the p74j one-line load-event instrument",
     'LMCache load event: req=%s attn=%d idx=%d tokens",'),
    ("the p74j dtype element_size call (the r392 death)",
     "_kv_dtype.element_size()"),
    ("the p74j idt element_size call (the r393 latent twin)",
     "_idt.element_size()"),
    ("the p74k unconditional legacy view (the r394 death)",
     "pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)"),
    ("the p74k bare data_ptr dedup key",
     "seen.setdefault(t.untyped_storage().data_ptr(), t)"),
    ("the p74k single-view wiring",
     "[pool_view]"),
]
for label, form in GONE_FORMS:
    got = text.count(form)
    assert got == 0, ("STALE KIT FORM STILL PRESENT: {} count {} --"
                     " this image would re-die the r392/r394 class at"
                     " the first fp8-KV register / mamba pool"
                     " view".format(label, got))
print("P74L_KIT_FORM_OK the converged set lives in the installed kit"
      " (109 forms at expected counts: the r389 wrapper-first walk, the"
      " r390 third cache class, the r393 itemsize law, the r396"
      " per-attention-group engines end-to-end, the r398 mamba"
      " pool-view fix end-to-end; the 6 stale forms GONE -- 3"
      " p74j-era + 3 p74k-era)")

# 4) THE AST STRUCTURE CENSUS: the connector's method census + the
#    walk isinstance LINE order (BOTH arms) + the engine builders
import ast

tree = ast.parse(text)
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
assert "_init_lmcache_engine" in funcs, "_init_lmcache_engine missing"
# _arc_attn_pool_view is a METHOD of the impl class (the r43 view
# guard lives there), NOT a module-level function -- assert it on the
# class body
_impl_view = any(
    isinstance(m, ast.FunctionDef) and m.name == "_arc_attn_pool_view"
    for m in classes["LMCacheConnectorV1Impl"].body)
assert _impl_view, "_arc_attn_pool_view missing from LMCacheConnectorV1Impl"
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
print("P74L_AST_OK the connector's 8 methods + the module-level engine"
      " builders + the walk isinstance LINE order ({}): the wrapper"
      " branch FIRST, the MLA-compressed class before every"
      " Full/Sliding classification".format(seq))

# 4b) THE r398 ORDERING LAWS (the register-chain + guard-order laws
#     the r398 banked probe proved on the fork side; re-proven here on
#     the installed bytes at text-offset level -- a reorder that
#     keeps every form but breaks the chain refuses the build)
def before(a, b):
    ia = text.index(a)
    ib = text.index(b)
    assert ia < ib, "r398 order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)

# the register chain: the padded capture read BEFORE the exact gate
# BEFORE the region loop BEFORE the census log BEFORE the wiring
before("_psb_padded = self._mamba_page_size_padded",
       "num_blocks * page_bytes == storage.nbytes()")
before("num_blocks * page_bytes == storage.nbytes()",
       "pool_views = []")
before("pool_views = []",
       "for g_layers in self._mamba_group_layers:")
before("for g_layers in self._mamba_group_layers:",
       "Mamba pool (arc r398 per-group regions): storage ")
before("Mamba pool (arc r398 per-group regions): storage ",
       "self._mamba_kvcaches = pool_views")
# the guard order: the store (to_gpu) guard BEFORE the load (from_gpu)
# guard -- to_gpu precedes from_gpu in the connector class
before("arc r398: seedless mamba store on a padded multi-group ",
       "arc r398: seedless mamba load on a padded multi-group ")
# the dedup order: the tuple key assembled BEFORE the dedup collapse
before("seen: dict[tuple, torch.Tensor] = {}",
       "int(t.storage_offset()),")
before("int(t.storage_offset()),",
       "kvs = list(seen.values())")
# the walk-order law: the field decls BEFORE the walk locals BEFORE
# the walk assign (the register site consumes the capture)
before("self._mamba_page_size_padded: int | None = None",
       "self._mamba_page_size_padded = spec.page_size_bytes")
before("self._mamba_page_size_padded = spec.page_size_bytes",
       "_psb_padded = self._mamba_page_size_padded")
print("P74L_R398_ORDER_OK the r398 ordering chains live (the register"
      " chain: padded capture -> exact gate -> region loop -> census"
      " log -> wiring; the store guard before the load guard; the"
      " tuple key before the dedup collapse; the field decls before"
      " the walk capture before the register read)")

# 5) py_compile the overlay + the whole kit tree
py_compile.compile(str(KQF), doraise=True)
kit_py = sorted((SP / "vllm_gaudi/xpu/patches/lmcint").glob("*.py"))
assert len(kit_py) == 5, "lmcint .py count {} != 5".format(len(kit_py))
for p in kit_py:
    py_compile.compile(str(p), doraise=True)
for rel, _ in INHERITED:
    if rel.endswith(".py"):
        py_compile.compile(str(SP / rel), doraise=True)
print("P74L_PYCOMPILE_OK the r398 kit + the whole lmcint tree +"
      " the inherited patch files")

# 6) the import smoke + the inherited chain re-proofs: the kit module
#    imports through the ENGINE path with the symbols live, the
#    registration + the adapter + the r372 idx-dtype resolver + THE
#    ITEMSIZE PROBE (the r393 law, re-proven on THIS image)
import os  # noqa: E402
import torch  # noqa: E402
# THE ITEMSIZE PROBE: dtype-byte math rides .itemsize -- re-prove the
# API assumption on THIS image's torch before any boot rides it (the
# r393 lesson: py_compile passes code assuming a modern-torch API; the
# first EXECUTION on the real wheel is what kills it)
assert torch.uint8.itemsize == 1 and not callable(torch.uint8.itemsize)
assert torch.bfloat16.itemsize == 2
assert torch.float16.itemsize == 2
assert torch.float32.itemsize == 4
assert torch.float8_e4m3fn.itemsize == 1
assert torch.float8_e5m2.itemsize == 1
print("P74L_ITEMSIZE_OK the dtype itemsize INT attribute probe-proven"
      " on THIS image (uint8=1 bfloat16=2 float16=2 float32=4"
      " fp8_e4m3fn=1 fp8_e5m2=1, none callable)")
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74L_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74L_ADAPTER_OK qwen4_moe registered")
import importlib  # noqa: E402
from vllm_gaudi.xpu.patches.lmcache_hma_connector import (  # noqa: E402
    _install_src_overrides,
)
# THE RESOLUTION-ORDER LAW (the r42/p45 circular-import lesson): the kit
# NEVER imports bare -- the src-override finder installs FIRST (exactly
# the boot order: the lmcache_connector hook runs _install ->
# _install_src_overrides -> the vendored lmcache_integration package
# execs the fork's light lmcint/__init__ instead of the stock one).
# Importing through the ENGINE path proves the real boot chain works
# with the r398 kit.
_install_src_overrides()
kit = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1."
    "lmcache_integration.vllm_v1_adapter")
assert hasattr(kit, "QSAIdxPageConnector"), "the r390 connector missing at import"
assert hasattr(kit, "_init_qsa_idx_engine"), "the idx engine builder missing at import"
assert hasattr(kit, "_init_lmcache_engine"), "the r396 engine builder missing at import"
assert hasattr(kit.LMCacheConnectorV1Impl, "_arc_attn_pool_view"), \
    "the r43 pool view missing from the impl class at import"
print("P74L_IMPORT_OK the r398 kit imports through the ENGINE path"
      " (src-override finder first, the lmcint sources swapped in --"
      " QSAIdxPageConnector + _init_qsa_idx_engine +"
      " _init_lmcache_engine + _arc_attn_pool_view live)")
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
print("P74L_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74L_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74l (r399) -- the P7.7b R398-KIT CANDIDATE:
# p74k + the 1-file lmcint kit overlay of the \${FORK_SHA} content
# commit (PR #381, the r398 mamba pool-view fix): the legacy
# whole-storage [num_blocks, page_bytes] mamba view raised on qwen4's
# HMA wheel (ALL pool classes share ONE raw buffer, mamba pages
# PADDED 573440 -> 589824 while the floored page_bytes was 589981,
# num_blocks 3517 prime -- the view cannot exist by construction; the
# third first-execution register defect r388 -> r392 -> r394); the
# fix: the legacy view GATED (exact AND page_bytes == the walk's
# padded-page capture -- every proven dense-GDN lane byte-preserved,
# proven on banked dense live numbers), otherwise per-GROUP dense
# page-REGION views derived from the tensors THEMSELVES (the second
# layer's offset delta -> _g_psb cross-checked against the walk
# capture, stride(0) in {L*psb, psb} both page-grid orders,
# bounds-checked, one view per group); the connector dedup key now
# the tuple (data_ptr, storage_offset, shape); the seedless
# single-view to_gpu/from_gpu REFUSE LOUDLY on multi-view pools (both
# live store/load paths ride the v136 boundary SEEDS and never touch
# the pool pages). In-image asserts: the overlay installed
# byte-identical; the 8 inherited kit md5s (the r387-proven set); the
# 109 forms at expected counts + the 6 stale forms PROVEN GONE (the
# stale-image refusal); the AST structure census + the r398 ordering
# laws; py_compile over the whole kit; the import smoke + the
# registration/adapter chain + the r372 resolver + THE ITEMSIZE PROBE
# (the r393 law re-proven on THIS image). Serve vehicle UNCHANGED
# (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a certificate
# (law 11).
FROM vllm-arc:v0.30.0-b70-p74k

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74lst/vllm_gaudi
COPY overlay.md5 p74l_image_assert.py /tmp/p74lst/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74lst/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \\
       \$SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74lst/p74l_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74l=P7.7b R398-KIT CANDIDATE -- p74k + the 1-file lmcint kit overlay of the \${FORK_SHA} content commit (PR #381, the r398 mamba pool-view fix): the legacy whole-storage [num_blocks, page_bytes] mamba view raised on qwen4's HMA wheel (ALL pool classes share ONE raw buffer there, mamba pages PADDED 573440 -> 589824 while the floored page_bytes was 589981, num_blocks 3517 PRIME -- the view cannot exist on that pool by construction; the third first-execution register defect in the chain r388 -> r392 -> r394, each dying exactly ONE register site further); the fix: the legacy view survives GATED (taken ONLY when exact AND page_bytes == the walk's padded-page capture -- every proven dense-GDN lane byte-preserved, the gate proven on banked dense live numbers 6035 x 917504 = 5537136640 exact), otherwise per-GROUP dense page-REGION views derived from the tensors THEMSELVES never from config counts (storage_offset x element_size -> region start, the second layer's offset delta -> _g_psb cross-checked against the walk capture -- a layout drift REFUSES at boot never corrupts at first store, stride(0) in {L*psb, psb} both page-grid orders, the region bounds-checked, one view per group); the connector dedup key now the tuple (data_ptr, storage_offset, shape) -- a bare data_ptr() key would collapse the FOUR distinct per-group region views of the one shared buffer down to the first, silently losing three pools; the seedless single-view to_gpu/from_gpu REFUSE LOUDLY on multi-view pools (both live store/load paths ride the v136 boundary SEEDS and never touch the pool pages); new walk captures _mamba_group_layers + _mamba_page_size_padded (the SPEC's padded page at classification time -- the register-time derivation needs it after the v136b override re-points _mamba_page_size_bytes to the TRUE content page). In-image asserts: the overlay installed byte-identical; the 8 inherited kit md5s (the r387-proven set); the 109 forms at expected counts (103 positive + 6 stale GONE -- the stale-image refusal); the AST structure census + the r398 ordering laws; py_compile over the whole kit; the import smoke + the registration/adapter chain + the r372 resolver + THE ITEMSIZE PROBE (the r393 law re-proven on THIS image). Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74l_fork_sha=\${FORK_SHA}"; \\
      echo "p74l_built=\${BUILT}"; \\
      echo "p74l_built_by=r399"; \\
      echo "p74l_parent=p74k_fork_sha=$P74K_SHA"; \\
      echo "p74l_grandparent=p74j_fork_sha=$P74J_SHA"; \\
      echo "p74l_greatgrandparent=p74i_fork_sha=$P74I_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74l; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74l /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74lst; \\
    tail -8 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r399] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R399_P74L_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -7 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74l_fork_sha=$FORK_SHA\$" \
  || { echo "R399_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  | grep -q "$NEW_KIT_MD5" \
  || { echo "R399_INSTALLED_KIT_MD5_MISMATCH (want $NEW_KIT_MD5)"; exit 1; }
echo "R399_IMAGE_OK $IMG p74l_fork_sha=$FORK_SHA (1 file verified installed, md5 $NEW_KIT_MD5: the r389 walk + the r390 third class + the r393 itemsize law + the r396 per-attention-group engines end-to-end + the r398 mamba pool-view fix, the 6 stale forms GONE, the 8 inherited kit files byte-identical, the r398 ordering laws + the itemsize probe green on this image)"
echo "R399_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7b r398-kit candidate cut; NEXT: the r394b qwen4 re-leg on THIS image (a separate leg -- the churn-cell gate [pass 1 store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE LOAD FIRES] + the NEW mixed-source arm [local hit at depth X + a deeper external tail, MTP-enabled retrieve the sharpest probe, completion_tokens == max_tokens the salad discriminator] + the LCM assertion + the four re-derived census forms 11/31/11 + the LMCINIT gate + the STORES1 guard + the acceptance windows in the r383 band) on the champion env posture unchanged, then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin law)"
