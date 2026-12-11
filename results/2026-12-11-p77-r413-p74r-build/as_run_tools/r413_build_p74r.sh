#!/bin/bash
# r413_build_p74r.sh -- the P7.7b R412-KIT image (run on the rig):
# vllm-arc:v0.30.0-b70-p74r = p74q + the 1-FILE lmcint kit overlay (the
# detector) of the 166e69b8f10557c14e3796fff67d6f8352dff0e8 content
# commit (PR #398, the r412 ninth-defect fix -- the ONLY vllm_gaudi bytes
# that differ from the p74q content commit 5b724a4fdef6):
#   - r412 THE NINTH-DEFECT FIX (located live by the r394g re-leg on
#     p74q: the register-time stock recovery (initialize_kvcaches_ptr
#     -> attempt_permute_to_contiguous_view, gpu_connectors.py:137-145)
#     re-sorts the kit's strided 5-D views BEFORE discover() ever sees
#     them -- the size-1 head axis's torch-2.13 natural stride bs*row
#     (589,824) EXCEEDS the token stride (512), so the descending stride
#     sort moves the singleton NH dim-2 -> dim-1; the r410 guard's
#     dim-1 token-stride pin rejected the recovered form, stock discovery
#     returned None -> ValueError detection.py:68 -> the first attn store
#     died -> ZERO attn-tier external stores -> zero loads, ALL SIX
#     LMC-path FAILs ONE root cause): the guard accepts BOTH
#     singleton-NH positions (_nh2 the r410 triple EXACTLY; _nh1 the
#     stock-recovered form) with a METADATA-ONLY permute(0, 2, 1, 3, 4)
#     canonicalization back (data_ptr preserved; the r396 silent-copy law
#     forbids reshape on the strided class), stock
#     get_num_blocks/get_block_size reading 301/1152 through the format
#     spec on the RETURNED canonical structure, the [r43kvfmt] announce
#     carrying the form=dim2 / form=dim1rec tail. Construction-proven
#     GREEN (tools/ar/r412_strideproof.py, 25/25 PASS on the p74q image's
#     own environment, as-run in a transient CPU container). Kit: the
#     detector 113 -> 155 lines (md5 bc109e47 -> ed68d379); the adapter
#     BYTE-UNCHANGED (md5 1c4ae5e9, the p74q bytes). Bank
#     results/2026-12-11-p77-r412-strideproof/, PR #398.
# This build re-proves the converged repair's FORM against the image's
# OWN INSTALLED bytes: the 255-pin needle set (232 positive forms at
# expected counts [201 carried adapter forms at IDENTICAL counts -- the
#     r413 derivation proved the file byte-identical to the p74q bytes --
#     + 31 detector forms: 12 carried r410 + 19 NEW r412] + 23 stale
#     forms GONE [16 carried adapter: 3 p74j-era + 3 p74k-era + 4 p74l-era
#     + 3 p74m-era + 2 p74n-era + 1 p74o-era; 7 detector: 4 p74p-era
#     carried + 3 NEW p74q-era]), proven against BOTH prior
#     generations: every r412 form absent from the p74q-era AND p74p-era
#     bytes, every stale form PRESENT in the era it discriminates
#     (the p74q bytes fail this set with 19 missing + 3 stale-present;
#     the p74p bytes fail worse -- the stale-image refusal, proven at
#     generation time by the r413 needle derivation, banked with this
#     leg).
# The in-image assert runs INSIDE the docker build (byte-staged, not
# arg-templated): BYTES (1 file installed byte-identical) + INHERITED
# (the 8 kit md5s -- the adapter + the 7) + KIT_FORM (the 232+23 set,
# per file) + AST (the connector's 8 methods + the walk isinstance LINE
# order in BOTH arms) + the R398_ORDER + R400_ORDER + R402_ORDER +
# R405_ORDER + R407_ORDER + R410_ORDER + THE NEW R412_ORDER chains (the
#     detector: comment -> stride read -> ninth-defect comment -> _nh2 ->
#     _nh1 -> disjunction gate -> metadata-only canonicalization -> bs
#     resolve -> announce with the form= tail LAST) + PYCOMPILE + the
# ITEMSIZE probe (the r393 law re-proven on THIS image) +
# REGISTRATION + ADAPTER + IMPORT (the ENGINE path, src-override
# finder first -- the resolution-order law) + the DETECTOR ROUTE
# PROOF (the wheel-hook install: VLLM_Detector.discover IS
# _arc_discover, the _nh1 flag + the metadata-only permute + the
# form= tail live in its source, the p74p-era gate + the r410 triple
# GONE) + IDXDTYPE (the r372 resolver). Then the manifest quintet
# verify + the installed-kit md5 verify (both files).
# Ship: ARC_RIG=root@<rig> tools/ar/r413_ship_p74r.sh
# (tools/ar/r413_make_tool_pair.py generated this pair; the needle set
# is DERIVED, never asserted).
set -euo pipefail
R=/root/build
CTX=$R/p74rctx_r413
STAGE=$R/p74stage_r413
IMG=vllm-arc:v0.30.0-b70-p74r
BASE=vllm-arc:v0.30.0-b70-p74q
FORK_SHA=166e69b8f10557c14e3796fff67d6f8352dff0e8
P74Q_SHA=5b724a4fdef693300955621df4530ac93311d148
P74P_SHA=c95a9744eddb61184c7d3530bd8e1e24491ee8a5
P74O_SHA=6281109abd73a764179be7429bb4136c20d39298
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
NEW_AD_MD5=1c4ae5e92f6179db074c93952d89a869   # the kit adapter (UNCHANGED, the p74q bytes, 5431 lines)
NEW_DE_MD5=ed68d3793e481417bd5cfd8977b88169   # the r412 kit detector (166e69b, 155 lines)

# --- base image refuses: p74q built on the 5b724a4f content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R413_NO_BASE (p74q)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74q_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74q_fork_sha=$P74Q_SHA" ] \
  || { echo "R413_BASE_STALE ($MFB -- need p74q built on 5b724a4f)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74q_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74q_built_by=r411" ] \
  || { echo "R413_BASE_NOT_R411_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74r_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74r_fork_sha=$FORK_SHA")
      echo "R413_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R413_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R413_UNEXPECTED_P74R_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r413 ship step) ---
[ -f "$STAGE/p74r_delta_r413.tar" ] \
  || { echo "R413_NO_STAGED_TARBALL (run the ship step tools/ar/r413_ship_p74r.sh)"; exit 1; }
[ -f "$STAGE/p74r_delta_r413.tar.md5" ] \
  || { echo "R413_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74r_delta_r413.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74r_delta_r413.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R413_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R413_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74r_delta_r413.tar" -C "$CTX"
[ -f "$CTX/$KITF_DE" ] \
  || { echo "R413_EXTRACT_MISSING $KITF_DE"; exit 1; }
NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)
[ "$NCTX" = "1" ] \
  || { echo "R413_EXTRACT_UNEXPECTED ($NCTX files -- the overlay is 1 file)"; exit 1; }
( cd "$CTX" && md5sum "$KITF_DE" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R413_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
STAGE_DE_MD5=$(sed -n '1p' "$CTX/overlay.md5" | cut -d' ' -f1)
[ "$STAGE_DE_MD5" = "$NEW_DE_MD5" ] \
  || { echo "R413_STAGE_DE_MD5_WRONG (extracted $STAGE_DE_MD5 != the r412 detector $NEW_DE_MD5 -- the tarball is not the 166e69b8 bytes)"; exit 1; }
# the 1-file overlay means the ADAPTER arrives from the BASE image: the
# ship's delta gate proved it byte-identical p74q -> pin, and THIS gate
# pins the base's installed bytes at the r410-kit md5 BEFORE any needle
# reads them (the in-image 8-md5 assert re-proves the whole inherited
# set after the build)
docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  > "$CTX/base_adapter.py"
BASE_AD_MD5=$(md5sum "$CTX/base_adapter.py" | cut -d' ' -f1)
[ "$BASE_AD_MD5" = "$NEW_AD_MD5" ] \
  || { echo "R413_BASE_ADAPTER_MD5_WRONG ($BASE_AD_MD5 != $NEW_AD_MD5 -- the p74q base's adapter is not the r410-kit bytes)"; exit 1; }

# the converged-repair FORM preflight on the EXTRACTED bytes (the same
# needle set the ship proved on the pinned bytes, the r363b law -- and
# byte-identical to the ship's block: the tool-pair consistency; the
# adapter needles read the base's byte-identical bytes, pinned at the
# r410-kit md5 above)
needA() {  # needA <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/base_adapter.py" || true)
  [ "$n" = "$1" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needD() {  # needD <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF_DE" || true)
  [ "$n" = "$1" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
GONEA() {  # GONEA <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/base_adapter.py" || true)
  [ "$n" = "0" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
GONED() {  # GONED <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/$KITF_DE" || true)
  [ "$n" = "0" ] || { echo "R413_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
# r389 anchors (inherited from p74j)
needA 1 "if isinstance(spec, UniformTypeKVCacheSpecs):" "the r389 wrapper branch"
needA 1 "isinstance(layer_spec, MLAAttentionSpec)" "the r389 idx third class"
needA 1 'getattr(layer_spec, "tokens_per_state", 1) > 1' "the r389 compressed discriminator"
needA 1 "elif isinstance(spec, MambaSpec):" "the r389 plain mamba chain"
needA 1 "elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):" "the r389 plain attn chain"
# r390 anchors (inherited from p74j)
needA 1 "class QSAIdxPageConnector(GPUConnectorInterface):" "the r390 connector"
needA 1 "def _init_qsa_idx_engine(" "the r390 idx engine builder"
needA 1 'engine_name = f"{ENGINE_NAME}-qsa_idx"' "the r390 dedicated engine name"
needA 1 "QSA idx register: %d tensors (blocks=%d, " "the r390 register census"
needA 1 "QSA idx dtype override: row_bytes %d -> %d " "the r390 dtype override census"
needA 1 "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, " "the r390 pool census"
needA 1 "arc r390: QSA idx engine built but no idx tensors " "the r390 vacuity guard"
needA 1 "QSA idx retrieve mismatch for req " "the r390 retrieve equality"
# r393 anchors (inherited from p74k)
needA 1 'if not hasattr(_kv_dtype, "itemsize"):' "the r393 itemsize guard"
needA 1 "_attn_chunk_bytes = int(_kv_dtype.itemsize)" "the r393 chunk-bytes itemsize"
needA 1 "row_bytes=int(_ihs * _idt.itemsize)" "the r393 row-bytes itemsize"
# r396 anchors (inherited from p74k)
needA 1 'len(getattr(kv_cache_config, "kv_cache_groups", [])) > 1' "the r396 walk-entry widening"
needA 1 "if _walk_needed:" "the r396 walk gate"
needA 2 "attn_groups.append(" "the r396 per-group census append"
needA 2 'attn_groups[0]["layer_names"]' "the r396 primary layer-names law"
needA 1 "chunk-shrink class" "the r396 chunk LCM raise"
needA 1 'config.chunk_size % int(_ag["block_size"]) != 0' "the r396 chunk LCM modulo"
needA 1 "Multi-group attention models do not support" "the r396 layerwise disable"
needA 1 "LMCache multi-group attention:" "the r396 census log"
needA 1 "_sched_kvh, _sched_hs = self._attn_primary_geom" "the r396 scheduler mirror"
needA 1 "f\"{ENGINE_NAME}-attn{_xg['group_idx']}\"" "the r396 worker extras loop"
needA 1 "LMCache attn extra engine built:" "the r396 extra engine log"
needA 1 "carries mixed per-layer " "the r396 per-group gate raise"
needA 1 "bug, not a model limitation" "the r396 per-group gate bug text"
needA 1 "boot with ARC_LMC=0 for this model." "the walk-less gate (historical, kept)"
needA 1 "if self._attn_layer_names and self._mamba_group_idx is None:" "the r396 pure-attn register branch"
needA 1 'Multi-group register_kv_caches: %d primary attn ' "the r396 multi-group register log"
needA 1 "self._attn_extra_kvcaches.append(_xkvs)" "the r396 extras registration block"
needA 1 "LMCache extra attn register:" "the r396 extras registration log"
needA 1 "'s tensors missing from " "the r396 extras missing raise"
needA 1 "extra attention engines built but not all" "the r396 generalized vacuity"
needA 1 '"ax",' "the r396 lag ax tuple"
needA 1 "extra_failed: set[str] = set()" "the r396 flush extra_failed set"
needA 1 "or rid in extra_failed" "the r396 flush attn skip law"
needA 1 "_extra_imm_failed = False" "the r396 immediate extras flag"
needA 1 "Immediate extra attn store failed" "the r396 immediate consistency law"
needA 1 "dropping its pending primary attn" "the r396 flush consistency law"
needA 1 "x_ret = _xeng.retrieve(" "the r396 load extras retrieve"
needA 1 "slot_mapping=_xms[_xi].to(device)[" "the r396 load extras slot slice"
needA 1 "Extra attn retrieve mismatch" "the r396 load equality raise"
needA 1 "extras_served = 0" "the r396 extras served counter"
needA 1 '"extras=%d tokens",' "the r396 instrument extras form"
needA 1 "attn pool view permute is not contiguous" "the r396 r43 guard"
needA 1 "refusing to reshape a silent copy" "the r396 r43 refusal law"
needA 1 "_attn_bs = attn_block_size if attn_block_size is not None else block_size" "the r396 factory attn_bs resolve"
needA 1 "enumerate(request.attn_extra_slot_mappings)" "the r396 factory extra mapping loop"
needA 4 "attn_block_size=self._attn_block_size," "the r396 call-site attn_block_size"
needA 4 "attn_extra_groups=(self._attn_extra_groups or None)," "the r396 call-site extra groups"
# the kept tensor element_size calls (r393 record: TENSOR calls survive)
needA 1 "_tt.element_size() * self.width_elems != self.row_bytes" "the kept tensor element_size"
needA 1 "_meas_row = _meas_width * _i0.element_size()" "the kept meas tensor element_size"
# r398 anchors (inherited from p74l)
needA 1 "self._mamba_group_layers: list[list[str]] = []" "the r398 group-layers field"
needA 1 "self._mamba_page_size_padded: int | None = None" "the r398 padded-page field"
needA 2 "mamba_group_layers: list[list[str]] = []" "the r398 walk local group lists (field+local)"
needA 1 "group_mamba_names: list[str] = []" "the r398 walk group_mamba_names"
needA 1 "mamba_group_layers.append(list(group_mamba_names))" "the r398 uniform-arm append"
needA 1 "mamba_group_layers.append(list(group.layer_names))" "the r398 mambaspec-arm append"
needA 1 "self._mamba_group_layers = mamba_group_layers" "the r398 walk assign group layers"
needA 1 "self._mamba_page_size_padded = spec.page_size_bytes" "the r398 mambaspec-arm padded assign"
needA 4 "self._mamba_page_size_padded" "the r398 padded-page bare count"
needA 3 "self._mamba_group_layers" "the r398 group-layers bare count"
needA 2 "mamba_group_layers.append(" "the r398 walk append count"
needA 1 "num_blocks * page_bytes == storage.nbytes()" "the r398 exact-branch storage gate"
needA 1 "page_bytes == _psb_padded" "the r398 exact-branch padded gate"
needA 1 "_psb_padded = self._mamba_page_size_padded" "the r398 padded capture read"
needA 1 "arc r398: mamba pool view reached without the walk's " "the r398 padded capture assert"
needA 1 "raw.view(torch.uint8).view(num_blocks, page_bytes)" "the r398 legacy view now gated"
needA 1 "pool_views = []" "the r398 region-views init"
needA 1 "_raw_u8 = raw.view(torch.uint8)" "the r398 raw u8 base"
needA 1 "for g_layers in self._mamba_group_layers:" "the r398 register group loop"
needA 1 "arc r398: empty mamba group layer list" "the r398 empty-group assert"
needA 1 "arc r398: mamba group head tensor missing " "the r398 group-head missing assert"
needA 1 "_eb = _t0.element_size()" "the r398 head element_size"
needA 1 "_npages = int(_t0.shape[0])" "the r398 head npages"
needA 1 "_stride0_b = int(_t0.stride(0)) * _eb" "the r398 head stride0 bytes"
needA 1 "_off0_b = int(_t0.storage_offset()) * _eb" "the r398 head offset bytes"
needA 1 "arc r398: mamba group second tensor " "the r398 second-tensor assert"
needA 1 "_g_psb = _psb_padded" "the r398 psb seed"
needA 1 "_g_psb == _psb_padded" "the r398 psb cross-check"
needA 1 "int(_t1.storage_offset()) * _eb - _off0_b" "the r398 psb cross-check arithmetic"
needA 1 "the page-grid layout law" "the r398 page-grid law text (carried into the r400 assert)"
needA 1 "assert _npages > 0" "the r398 npages assert"
needA 1 "assert _stride0_b in (" "the else-branch stride law frame"
needA 1 "len(g_layers) * _g_psb," "the else-branch stride L*psb form"
needA 1 "_region = _npages * len(g_layers) * _g_psb" "the else-branch region bytes"
needA 1 "assert _off0_b + _region <= storage.nbytes()" "the else-branch bounds assert"
needA 1 ".view(_npages * len(g_layers), _g_psb)" "the else-branch region view"
needA 1 "Mamba pool (arc r398 per-group regions): storage " "the r398 region census log"
needA 1 "self._mamba_kvcaches = pool_views" "the r398 kvcaches assign"
needA 1 "self.mamba_engine.post_init(kvcaches=pool_views)" "the r398 post_init views"
needA 2 "kvcaches=pool_views" "the r398 views wiring count"
needA 1 "seen: dict[tuple, torch.Tensor] = {}" "the r398 tuple dedup decl"
needA 1 "int(t.storage_offset())," "the r398 tuple key offset"
needA 1 "tuple(t.shape)," "the r398 tuple key shape"
needA 1 "arc r398: seedless mamba store on a padded multi-group " "the r398 seedless store guard"
needA 1 "arc r398: seedless mamba load on a padded multi-group " "the r398 seedless load guard"
needA 2 "if len(self.kvcaches or []) != 1:" "the r398 seedless single-view law"
needA 2 "the v136 boundary-" "the r398 seed law text count"
# r400 anchors (inherited from p74m)
# the carried span-bounds text (an r399 positive: the r400 span assert
# reuses the r398 bounds-law tail -- count unchanged p74l -> p74m ->
# p74n -> p74o -> p74p, re-proven against the r410 bytes this rung)
needA 1 "does not describe this pool" "the span-bounds law text (carried: the r400 span assert reuses it)"
needA 1 "Two pool classes (arc r400, the r394b" "the r400 two-pool-classes comment"
needA 1 "arc r400 (the r394b honest RED): the page-row" "the r400 block-outermost law head"
needA 1 "arc r400: mamba strided region spans " "the r400 strided span assert"
needA 1 "arc r400: mamba layer page stride " "the r400 stride-law assert"
needA 1 "arc r400: mamba group region " "the r400 region-bound assert"
needA 1 "torch.as_strided(" "the r400 as_strided window"
needA 1 "(_npages, len(g_layers), _g_psb)" "the r400 strided shape"
needA 1 "(_stride0_b, _g_psb, 1)" "the r400 strided strides"
needA 1 "_pool_bpb = (" "the r400 pool pitch deriv"
needA 1 "storage.nbytes() // _npages" "the r400 pool pitch division"
needA 1 "storage.nbytes() % _npages == 0" "the r400 pool pitch exactness gate"
needA 1 "_span = (" "the r400 span head"
needA 1 "(_npages - 1) * _stride0_b" "the r400 span block term"
needA 1 "+ len(g_layers) * _g_psb" "the r400 span layer term (the newline tail form: bash-literal)"
needA 1 "_span <= storage.nbytes()" "the r400 span bound check"
needA 1 "seed_page_bytes_sum: int | None = None," "the r402 ctor sum param"
needA 1 "self.seed_page_bytes_sum = seed_page_bytes_sum" "the r402 ctor field assign"
needA 1 "arc r402 (P7.7b): size the row from the per-LAYER true page" "the r402 get_shape law comment"
needA 1 "_bpt = self.seed_page_bytes_sum" "the r402 get_shape sum read"
needA 1 "_bpt = self.page_size_bytes * self.num_layers" "the r402 legacy fallback read"
needA 1 "-(-_bpt // self.tokens_per_page)," "the r402 ceil row on _bpt"
needA 1 "arc r402 (P7.7b): the drift canary." "the r402 canary comment"
needA 1 "and (end - start) == self.tokens_per_page" "the r402 canary full-chunk condition"
needA 1 "and src.numel() != self.seed_page_bytes_sum" "the r402 canary register-sum equality"
needA 1 "arc r402: full-chunk seed " "the r402 canary raise text"
needA 1 "arc r402 (P7.7b): measure EVERY mamba layer, not just" "the r402 measure-every-layer comment"
needA 1 "for _ln in self._mamba_layer_names:" "the r402 per-layer loop"
needA 1 "_layer_pages.append(_lbytes)" "the r402 per-layer page list"
needA 1 "_seed_sum += _lbytes" "the r402 sum accumulation"
needA 1 "layer_page_bytes = _layer_pages[0]" "the r402 layer0 from the list"
needA 1 "_legacy_bpt = max(" "the r402 legacy row deriv"
needA 1 "_sum_bpt = (" "the r402 sum row deriv"
needA 1 "_layer_pages = []" "the r402 exception list-wipe tail (the bash-literal needle law)"
needA 2 "_seed_sum = 0" "the r402 sum init + exception wipe (the bash-literal needle law)"
needA 1 "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (" "the r402 connector field set"
needA 1 "if _sum_bpt != _legacy_bpt or (" "the r402 row-block condition"
needA 1 "# arc r31 fork delta (2026-10-29) applied to the r402" "the r402 r31-law-carried comment"
needA 1 "                        _sum_bpt," "the r402 kv_shape row (the rewrapped unique form)"
needA 1 "arc r402 seed sizing: %d mamba layers, per-chunk " "the r402 census log line"
needA 1 "sorted(set(_layer_pages))," "the r402 distinct-page census"
needA 1 "arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel" "the r405 comment head"
needA 1 "died at this exact write on the FIRST authorized external" "the r405 sixth-defect naming"
needA 1 "champion idx posture; the main-attn + mamba tiers ride" "the r405 tier analysis line"
needA 1 "moves the same bytes -- fp8 (itemsize 1, the r393 law)," "the r405 route law line"
needA 1 "inherit the same route (the all-MX-and-fp8 directive)." "the r405 MX-inheritance line"
needA 1 "GREEN): the dtype-typed form raises exactly as banked," "the r405 probe-proof line"
needA 1 "_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)" "the r405 byte-view route"
needA 1 "rows_u8 = (" "the r405 byte rows deriv head"
needA 1 ".reshape(n, 1, self.states_per_block, self.row_bytes)" "the r405 byte rows reshape"
# r407 anchors (inherited from p74p)
needA 1 "arc r407 (P7.7b): the load-side expected seed size shares" "the r407 comment head"
needA 1 "the r402 register-time sizing terms BY CONSTRUCTION -- the" "the r407 by-construction line"
needA 1 "per-layer TRUE page sum the register walk measured and" "the r407 true-page-sum line"
needA 1 "parked on the connector (seed_page_bytes_sum), with the" "the r407 connector-parking line"
needA 1 "legacy uniform product kept as the exact fallback when" "the r407 fallback line"
needA 1 "that measurement never ran (the r402 exception path) and" "the r407 exception-path line"
needA 1 "byte-identical on uniform pools where the sum EQUALS the" "the r407 uniform-byte line"
needA 1 "product (every dense-GDN lane). The r394e leg located the" "the r407 dense-lane line"
needA 1 "asymmetry live on qwen4: the PLE singleton's 196,608 B page" "the r407 PLE-delta line"
needA 1 "by 376,832 B (17,776,640 vs the stored 17,399,808), so the" "the r407 over-count line"
needA 1 "first load event any lane ever fired -- one site past the" "the r407 first-load line"
needA 1 "r405 byte-view write -- died at the guard below (\"Mamba" "the r407 guard-death line"
needA 1 "seed size 17399808 != expected 17776640\" x2 TP ranks). The" "the r407 banked-raise line"
needA 1 "store side seeds by the measured sum; the load side now" "the r407 symmetry line"
needA 1 "expects the same bytes." "the r407 symmetry tail"
needA 1 "getattr(self.mamba_engine, \"gpu_connector\", None)," "the r407 nested getattr"
needA 1 "\"seed_page_bytes_sum\"," "the r407 sum read"
# r410 anchors (the FA2-pool view + the fail-loud refusal -- CARRIED
# from p74q, the adapter half)
needA 1 "arc r410 (2026-12-10): the FlashAttention wrapper pool class" "the r410 producing-branch comment head"
needA 1 "The wheel's FlashAttentionImpl" "the r410 wheel-contract naming"
needA 1 "flash_attn.py:1184 -- the docstring" "the r410 pool-contract source cite"
needA 1 "kv_cache.transpose(1, 2).split(head_size, dim=-1) -> key FIRST," "the r410 K/V order read side"
needA 1 "flash_attn.py:1233 the attention read side, :1454" "the r410 K/V order both directions"
needA 1 "the reshape_and_cache_flash write side -- the definitive K/V byte" "the r410 write-side order line"
needA 1 "strides (6893568, 512, 512, 1)) and splits the row as" "the r410 banked-geometry line"
needA 1 "r43 guard wants shape[1] == 2; the TQ branch is flag-gated off on" "the r410 both-prior-branches-reject line"
needA 1 "a transfer self-consistent" "the r410 self-consistent-wrong class line"
needA 1 "r409b live conviction, results/2026-12-10-p77-r409b-lmc-probe)." "the r410 live-conviction cite line"
needA 1 "The byte-true view: unflatten the pair row (a pure view op on a" "the r410 view-law comment head"
needA 1 "t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)" "the r410 view construction"
needA 1 "int(t.shape[3]) >= 256" "the r410 row-min guard"
needA 1 "and int(t.shape[3]) % 2 == 0" "the r410 row-even guard"
needA 1 "_hs = int(t.shape[3]) // 2" "the r410 head-size deriv"
needA 1 "_view.data_ptr() != t.data_ptr()" "the r410 data_ptr identity proof"
needA 1 "or int(_vs[4]) != 1" "the r410 stride-triple proof s4"
needA 1 "or int(_vs[3]) != _hs" "the r410 stride-triple proof s3"
needA 1 "or int(_vs[1]) != 2 * _hs" "the r410 stride-triple proof s1"
needA 1 "arc r410: FA2 attn pool view is not byte-true" "the r410 in-branch refusal head"
needA 1 "arc r410: unrecognized attn pool class" "the r410 fail-loud refusal head"
needA 1 "r394f/r409b salad class)" "the r410 salad-class naming (the in-branch refusal tail)"
needA 1 "a class no branch recognizes must refuse at" "the r410 register-time refusal law line"
needA 1 "REGISTER (the r396 posture), never corrupt at request time" "the r410 r396-posture line"
needA 1 "the same fail-loud pattern that made the dense lane byte-true" "the r410 r43-pattern line"
needA 1 "element (P, N, 0, two, hs) addresses byte P*stride0 +" "the r410 element-addressing law line"
needA 1 "page stride the wrapper group's full pitch 6,893,568)," "the r410 BLNHC-pitch line"
needA 1 "admits exactly this strided class and the r43 shadow transfer" "the r410 detector+shadow handoff line"
needA 1 "stride-true for any page pitch, contiguous or not." "the r410 pitch-free law tail"
needA 1 "data_ptr identity -- a silent unflatten/permute copy can never" "the r410 proof-law line"
needA 1 "the stride triple (the pair-row addressing)." "the r410 proof-law tail"
# the fall-through COUNT law (the r409b convicted site: the OLD silent
# `return t` tail is GONE; exactly the three `return torch...` sites
# remain at this indent -- the p74p bytes carried FOUR and refuse
# here)
needA 3 "        return t" "the r410 fall-through count law (3 surviving sites, the 4th was the convicted fall-through)"
# the stale-kit refusals: the p74j-era + p74k-era + p74l-era +
# p74m-era + p74n-era + p74o-era + p74p-era forms PROVEN GONE (a
# tarball of the p74j, p74k, p74l, p74m, p74n, p74o, OR p74p bytes --
# or any pre-r410 ADAPTER -- fails HERE, at ship time; the detector
# refusals below add the p74q era)
GONEA 'LMCache load event: req=%s attn=%d idx=%d tokens",' "the p74j one-line load-event instrument"
GONEA "_kv_dtype.element_size()" "the p74j dtype element_size call (the r392 death)"
GONEA "_idt.element_size()" "the p74j idt element_size call (the r393 latent twin)"
GONEA "pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)" "the p74k unconditional legacy view (the r394 death)"
GONEA "seen.setdefault(t.untyped_storage().data_ptr(), t)" "the p74k bare data_ptr dedup key"
GONEA "[pool_view]" "the p74k single-view wiring"
GONEA "dense (B,L) page-grid law broke on group " "the p74l stride-law text (the r394b death assert tail)"
GONEA "arc r398: mamba layer page stride " "the p74l r398 stride assert (the r394b death)"
GONEA "arc r398: mamba group region " "the p74l r398 region assert"
GONEA "# wheel's own compute_layout_strides page-grid assert makes" "the p74l region-branch leading comment"
GONEA "_mt = kv_caches.get(self._mamba_layer_names[0])" "the p74m layer[0]-only measurement (the r394c sizing death)"
GONEA "-layer_page_bytes" "the p74m old row operand"
GONEA "layer_page_bytes = 0" "the p74m old zero-init"
GONEA ".reshape(n, 1, self.states_per_block, self.width_elems)" "the p74n dtype-viewed rows chain tail (the r394d load-path death site)"
GONEA "_tt.index_copy_(0, ids, rows)" "the p74n dtype-typed pool write (the exact r394d death line)"
GONEA 'self._mamba_page_size_bytes * len(self._mamba_layer_names)' "the p74o one-line legacy load-side product (the r394e seed-guard death)"
# the detector needle block -- the r413 derivation output (the r397
# law: DERIVED against the actual 166e69b bytes + proven against BOTH
# prior generations; byte-identical to the build tool's block, the
# tool-pair consistency law)
needD 1 "arc r410: the OLD t.is_contiguous() gate here rejected" "the r410 detector comment head"
needD 1 "if (t.dim() == 5 and int(t.shape[0]) >= 16 and int(t.shape[3]) == 2" "the r410 reformed outer guard"
needD 1 "_s = t.stride()" "the r410 stride read"
needD 1 "_hs = int(t.shape[4])" "the r410 head-size capture"
needD 1 "strided={not t.is_contiguous()}" "the r410 strided= announce form"
needD 1 "BLNHC-strided on the r410 FlashAttention-wrapper lane" "the r410 header lane-class line"
needD 1 "the page pitch (stride0) stays free -- the" "the r410 pitch-free line"
needD 1 "the pair-row class the" "the r410 admitted-class line"
needD 1 "advanced indexing is stride-true for" "the r410 advanced-indexing line"
needD 1 "the qwen4 FlashAttention wrapper's BLNHC strided views" "the r410 banked-geometry class line"
needD 1 "dropped the lane back onto stock" "the r410 stock-fallback naming line"
needD 1 "layout-wrong transfer the r394f/r409b salad class" "the r410 salad-conviction line"
# the NEW r412 detector forms (the ninth-defect fix -- proven new=expected/old=0 by this derivation)
needD 1 "arc r412 (the ninth defect, located live at r394g): the" "the r412 ninth-defect comment head"
needD 1 "initialize_kvcaches_ptr ->" "the r412 register-time recovery cite"
needD 1 "attempt_permute_to_contiguous_view, gpu_connectors.py:145)" "the r412 recovery op cite"
needD 1 "re-sorts the strided kit views BEFORE discover() ever sees" "the r412 recovery law line"
needD 1 "descending stride sort moves NH dim-2 -> dim-1" "the r412 sort-move line"
needD 1 "_nh2 = int(_s[1]) == 2 * _hs" "the r412 nh2 flag"
needD 1 "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1" "the r412 nh1 flag"
needD 1 "and (_nh2 or _nh1):" "the r412 disjunction gate"
needD 1 "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]" "the r412 metadata-only canonicalization"
needD 1 "_form = \"dim1rec\"" "the r412 recovered-form tag"
needD 1 "f\"form={_form})\"," "the r412 announce form= tail"
needD 1 "(r412 correction: this note originally" "the r412 honest-correction note head"
needD 1 "the register-time recovery proved otherwise," "the r412 honest-correction tail"
needD 1 "NH at dim 2 (the view" "the r412 header dim-2 line"
needD 1 "NH at dim 1 (the" "the r412 header dim-1 line"
needD 1 "dim-1 form back with a metadata-only permute" "the r412 header canonicalization line"
needD 1 "residual reshape canonicalization only ever sees contiguous" "the r412 header residual-reshape law"
needD 1 "_nh2 keeps the r410 triple" "the r412 nh2-keeps-triple law"
needD 1 "A contiguous dim-1 form satisfies BOTH flags; _nh2" "the r412 order law line"
# the stale-kit refusals: the p74p-era + the NEW p74q-era forms PROVEN GONE (a tarball of the p74p or p74q bytes -- or any pre-r412 kit -- fails HERE)
GONED "t.is_contiguous() and int(t.shape[0]) >= 16" "the p74p contiguity gate (the r409b GUARD-IN conviction)"
GONED "contiguous zero-copy 5-D view" "the p74p header contiguity-only line"
GONED "canonicalizes via reshape (contiguous => view)." "the p74p header canonicalize tail"
GONED "TWO=2 HS={int(t.shape[4])})\"," "the p74p one-line announce tail (no strided=)"
GONED "int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs" "the r410 pair-row stride triple"
GONED "r410 strided class always arrives with NH already at dim 2, so the" "the r410 header no-canonicalize line"
GONED "the r396 silent-copy law cannot fire here." "the r410 silent-copy-law tail"
echo "R413_CONTEXT_OK (1 file extracted, detector md5 $STAGE_DE_MD5 = the r412 kit; the base adapter extracted + pinned at the r410-kit md5 $NEW_AD_MD5; the r389+r390+r393+r396+r398+r400+r402+r405+r407+r410+r412 forms at expected counts -- 232 positive [201 adapter incl. the fall-through count law + 31 detector: 12 carried r410 + 19 NEW r412], the 23 stale forms GONE [16 carried adapter + 4 p74p-era detector + 3 NEW p74q-era detector])"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74r_image_assert.py" <<'ASSERT_EOF'
"""p74r_image_assert.py -- the r413 P7.7b r412-kit candidate in-image
proof. Runs INSIDE the image build (byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 1-file kit overlay
(the r412 detector) installed byte-identical to the staged committed
bytes; the EIGHT inherited kit md5s (the adapter -- byte-identical to
the p74q bytes, proven by the ship's delta gate -- + the
r387-proven 7); the converged-repair forms live (r389 walk + r390
third class + r393 itemsize + r396 per-attention-group + r398 the
mamba pool-view fix + r400 the block-outermost stride-law fix + r402
the per-layer seed-sizing fix + r405 the load-path byte-view fix +
r407 the load-side seed-expectation fix + the r410 FA2-pool view +
fail-loud refusal + detector pair-row guard + THE r412 ninth-defect
detector fix) with the 23 stale forms PROVEN GONE (the stale-image
refusal: 16 carried adapter + 4 p74p-era detector + 3 NEW p74q-era
detector); the AST structure census; the r398 + r400 + r402 + r405 +
r407 + r410 ORDERING LAWS (carried) + THE r412 DETECTOR ORDERING LAW
(the r410 comment before the stride read before the r412
ninth-defect comment before the _nh2 flag before the _nh1 flag before
the disjunction gate before the metadata-only canonicalization before
the bs resolve before the announce -- the strided= tail before the
form= tail, the form= LAST); py_compile clean over the whole kit; the
import smoke (the kit module imports through the ENGINE path, the new
symbols live) + the inherited registration/adapter chain + THE
DETECTOR ROUTE PROOF (the r410+r412 override installs through the
ENGINE-path wheel hook: VLLM_Detector.discover IS _arc_discover, the
_nh1 flag + the metadata-only permute + the form= announce tail live
in its source, the p74p-era contiguity gate + the r410-era dim-1-only
triple GONE -- the exact registration route the ninth-defect fix
rides) + the r372 idx-dtype resolver + THE ITEMSIZE PROBE (the r393
law: the torch dtype-API assumption re-proven on THIS image before any
boot rides it). CPU-only (no device dependency)."""
import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74rst")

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
print("P74R_BYTES_OK 1 file installed byte-identical (the r412"
      " lmcint/lmc_kvfmt_detector.py md5 {})".format(
          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py").read_bytes()).hexdigest()))

# 2) the EIGHT inherited kit md5s (the adapter -- byte-identical
#    to the p74q bytes, proven by the ship's delta gate -- + the
#    r387-proven 7; a corrupted base refuses here)
INHERITED = [
    ("vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py",
     "1c4ae5e92f6179db074c93952d89a869"),
    ("vllm_gaudi/xpu/patches/lmcache_hma_connector.py",
     "8348b5bbf3d1ea1d318594d2e7740ccf"),
    ("vllm_gaudi/xpu/patches/mamba_lmcache_glue.py",
     "631473074ec3ac3a4e2ef5c3226f534e"),
    ("vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py",
     "fcfd5db732ca318f8b24ff5a2f82e06c"),
    ("vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py",
     "04408d2e12cbdd8587cac4633624b7bc"),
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
print("P74R_INHERITED_OK the 8 inherited kit files byte-identical (the"
      " adapter == the p74q bytes + the r387-proven 7 -- the overlay is"
      " 1 file)")

# 3) THE LIVE WIRING-FORM ASSERT: the converged set present in the
#    INSTALLED modules, the stale forms GONE (byte-form keys, never
#    bare tokens)
KQA = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
KQD = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
text = KQA.read_text(encoding="utf-8")
text2 = KQD.read_text(encoding="utf-8")

# (label, needle, expected_count)
FORMS_AD = [
    ("the r389 wrapper branch", "if isinstance(spec, UniformTypeKVCacheSpecs):", 1),
    ("the r389 idx third class", "isinstance(layer_spec, MLAAttentionSpec)", 1),
    ("the r389 compressed discriminator", 'getattr(layer_spec, "tokens_per_state", 1) > 1', 1),
    ("the r389 plain mamba chain", "elif isinstance(spec, MambaSpec):", 1),
    ("the r389 plain attn chain", "elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):", 1),
    ("the r390 connector", "class QSAIdxPageConnector(GPUConnectorInterface):", 1),
    ("the r390 idx engine builder", "def _init_qsa_idx_engine(", 1),
    ("the r390 dedicated engine name", 'engine_name = f"{ENGINE_NAME}-qsa_idx"', 1),
    ("the r390 register census", "QSA idx register: %d tensors (blocks=%d, ", 1),
    ("the r390 dtype override census", "QSA idx dtype override: row_bytes %d -> %d ", 1),
    ("the r390 pool census", "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, ", 1),
    ("the r390 vacuity guard", "arc r390: QSA idx engine built but no idx tensors ", 1),
    ("the r390 retrieve equality", "QSA idx retrieve mismatch for req ", 1),
    ("the r393 itemsize guard", 'if not hasattr(_kv_dtype, "itemsize"):', 1),
    ("the r393 chunk-bytes itemsize", "_attn_chunk_bytes = int(_kv_dtype.itemsize)", 1),
    ("the r393 row-bytes itemsize", "row_bytes=int(_ihs * _idt.itemsize)", 1),
    ("the r396 walk-entry widening", 'len(getattr(kv_cache_config, "kv_cache_groups", [])) > 1', 1),
    ("the r396 walk gate", "if _walk_needed:", 1),
    ("the r396 per-group census append", "attn_groups.append(", 2),
    ("the r396 primary layer-names law", 'attn_groups[0]["layer_names"]', 2),
    ("the r396 chunk LCM raise", "chunk-shrink class", 1),
    ("the r396 chunk LCM modulo", 'config.chunk_size % int(_ag["block_size"]) != 0', 1),
    ("the r396 layerwise disable", "Multi-group attention models do not support", 1),
    ("the r396 census log", "LMCache multi-group attention:", 1),
    ("the r396 scheduler mirror", "_sched_kvh, _sched_hs = self._attn_primary_geom", 1),
    ("the r396 worker extras loop", "f\"{ENGINE_NAME}-attn{_xg['group_idx']}\"", 1),
    ("the r396 extra engine log", "LMCache attn extra engine built:", 1),
    ("the r396 per-group gate raise", "carries mixed per-layer ", 1),
    ("the r396 per-group gate bug text", "bug, not a model limitation", 1),
    ("the walk-less gate (historical, kept)", "boot with ARC_LMC=0 for this model.", 1),
    ("the r396 pure-attn register branch", "if self._attn_layer_names and self._mamba_group_idx is None:", 1),
    ("the r396 multi-group register log", "Multi-group register_kv_caches: %d primary attn ", 1),
    ("the r396 extras registration block", "self._attn_extra_kvcaches.append(_xkvs)", 1),
    ("the r396 extras registration log", "LMCache extra attn register:", 1),
    ("the r396 extras missing raise", "'s tensors missing from ", 1),
    ("the r396 generalized vacuity", "extra attention engines built but not all", 1),
    ("the r396 lag ax tuple", '"ax",', 1),
    ("the r396 flush extra_failed set", "extra_failed: set[str] = set()", 1),
    ("the r396 flush attn skip law", "or rid in extra_failed", 1),
    ("the r396 immediate extras flag", "_extra_imm_failed = False", 1),
    ("the r396 immediate consistency law", "Immediate extra attn store failed", 1),
    ("the r396 flush consistency law", "dropping its pending primary attn", 1),
    ("the r396 load extras retrieve", "x_ret = _xeng.retrieve(", 1),
    ("the r396 load extras slot slice", "slot_mapping=_xms[_xi].to(device)[", 1),
    ("the r396 load equality raise", "Extra attn retrieve mismatch", 1),
    ("the r396 extras served counter", "extras_served = 0", 1),
    ("the r396 instrument extras form", '"extras=%d tokens",', 1),
    ("the r396 r43 guard", "attn pool view permute is not contiguous", 1),
    ("the r396 r43 refusal law", "refusing to reshape a silent copy", 1),
    ("the r396 factory attn_bs resolve", "_attn_bs = attn_block_size if attn_block_size is not None else block_size", 1),
    ("the r396 factory extra mapping loop", "enumerate(request.attn_extra_slot_mappings)", 1),
    ("the r396 call-site attn_block_size", "attn_block_size=self._attn_block_size,", 4),
    ("the r396 call-site extra groups", "attn_extra_groups=(self._attn_extra_groups or None),", 4),
    ("the kept tensor element_size", "_tt.element_size() * self.width_elems != self.row_bytes", 1),
    ("the kept meas tensor element_size", "_meas_row = _meas_width * _i0.element_size()", 1),
    ("the r398 group-layers field", "self._mamba_group_layers: list[list[str]] = []", 1),
    ("the r398 padded-page field", "self._mamba_page_size_padded: int | None = None", 1),
    ("the r398 walk local group lists (field+local)", "mamba_group_layers: list[list[str]] = []", 2),
    ("the r398 walk group_mamba_names", "group_mamba_names: list[str] = []", 1),
    ("the r398 uniform-arm append", "mamba_group_layers.append(list(group_mamba_names))", 1),
    ("the r398 mambaspec-arm append", "mamba_group_layers.append(list(group.layer_names))", 1),
    ("the r398 walk assign group layers", "self._mamba_group_layers = mamba_group_layers", 1),
    ("the r398 mambaspec-arm padded assign", "self._mamba_page_size_padded = spec.page_size_bytes", 1),
    ("the r398 padded-page bare count", "self._mamba_page_size_padded", 4),
    ("the r398 group-layers bare count", "self._mamba_group_layers", 3),
    ("the r398 walk append count", "mamba_group_layers.append(", 2),
    ("the r398 exact-branch storage gate", "num_blocks * page_bytes == storage.nbytes()", 1),
    ("the r398 exact-branch padded gate", "page_bytes == _psb_padded", 1),
    ("the r398 padded capture read", "_psb_padded = self._mamba_page_size_padded", 1),
    ("the r398 padded capture assert", "arc r398: mamba pool view reached without the walk's ", 1),
    ("the r398 legacy view now gated", "raw.view(torch.uint8).view(num_blocks, page_bytes)", 1),
    ("the r398 region-views init", "pool_views = []", 1),
    ("the r398 raw u8 base", "_raw_u8 = raw.view(torch.uint8)", 1),
    ("the r398 register group loop", "for g_layers in self._mamba_group_layers:", 1),
    ("the r398 empty-group assert", "arc r398: empty mamba group layer list", 1),
    ("the r398 group-head missing assert", "arc r398: mamba group head tensor missing ", 1),
    ("the r398 head element_size", "_eb = _t0.element_size()", 1),
    ("the r398 head npages", "_npages = int(_t0.shape[0])", 1),
    ("the r398 head stride0 bytes", "_stride0_b = int(_t0.stride(0)) * _eb", 1),
    ("the r398 head offset bytes", "_off0_b = int(_t0.storage_offset()) * _eb", 1),
    ("the r398 second-tensor assert", "arc r398: mamba group second tensor ", 1),
    ("the r398 psb seed", "_g_psb = _psb_padded", 1),
    ("the r398 psb cross-check", "_g_psb == _psb_padded", 1),
    ("the r398 psb cross-check arithmetic", "int(_t1.storage_offset()) * _eb - _off0_b", 1),
    ("the r398 page-grid law text (carried into the r400 assert)", "the page-grid layout law", 1),
    ("the r398 npages assert", "assert _npages > 0", 1),
    ("the else-branch stride law frame", "assert _stride0_b in (", 1),
    ("the else-branch stride L*psb form", "len(g_layers) * _g_psb,", 1),
    ("the else-branch region bytes", "_region = _npages * len(g_layers) * _g_psb", 1),
    ("the else-branch bounds assert", "assert _off0_b + _region <= storage.nbytes()", 1),
    ("the else-branch region view", ".view(_npages * len(g_layers), _g_psb)", 1),
    ("the r398 region census log", "Mamba pool (arc r398 per-group regions): storage ", 1),
    ("the r398 kvcaches assign", "self._mamba_kvcaches = pool_views", 1),
    ("the r398 post_init views", "self.mamba_engine.post_init(kvcaches=pool_views)", 1),
    ("the r398 views wiring count", "kvcaches=pool_views", 2),
    ("the r398 tuple dedup decl", "seen: dict[tuple, torch.Tensor] = {}", 1),
    ("the r398 tuple key offset", "int(t.storage_offset()),", 1),
    ("the r398 tuple key shape", "tuple(t.shape),", 1),
    ("the r398 seedless store guard", "arc r398: seedless mamba store on a padded multi-group ", 1),
    ("the r398 seedless load guard", "arc r398: seedless mamba load on a padded multi-group ", 1),
    ("the r398 seedless single-view law", "if len(self.kvcaches or []) != 1:", 2),
    ("the r398 seed law text count", "the v136 boundary-", 2),
    ("the span-bounds law text (carried: the r400 span assert reuses it)", "does not describe this pool", 1),
    ("the r400 two-pool-classes comment", "Two pool classes (arc r400, the r394b", 1),
    ("the r400 block-outermost law head", "arc r400 (the r394b honest RED): the page-row", 1),
    ("the r400 strided span assert", "arc r400: mamba strided region spans ", 1),
    ("the r400 stride-law assert", "arc r400: mamba layer page stride ", 1),
    ("the r400 region-bound assert", "arc r400: mamba group region ", 1),
    ("the r400 as_strided window", "torch.as_strided(", 1),
    ("the r400 strided shape", "(_npages, len(g_layers), _g_psb)", 1),
    ("the r400 strided strides", "(_stride0_b, _g_psb, 1)", 1),
    ("the r400 pool pitch deriv", "_pool_bpb = (", 1),
    ("the r400 pool pitch division", "storage.nbytes() // _npages", 1),
    ("the r400 pool pitch exactness gate", "storage.nbytes() % _npages == 0", 1),
    ("the r400 span head", "_span = (", 1),
    ("the r400 span block term", "(_npages - 1) * _stride0_b", 1),
    ("the r400 span layer term (the newline tail form: bash-literal)", "+ len(g_layers) * _g_psb", 1),
    ("the r400 span bound check", "_span <= storage.nbytes()", 1),
    ("the r402 ctor sum param", "seed_page_bytes_sum: int | None = None,", 1),
    ("the r402 ctor field assign", "self.seed_page_bytes_sum = seed_page_bytes_sum", 1),
    ("the r402 get_shape law comment", "arc r402 (P7.7b): size the row from the per-LAYER true page", 1),
    ("the r402 get_shape sum read", "_bpt = self.seed_page_bytes_sum", 1),
    ("the r402 legacy fallback read", "_bpt = self.page_size_bytes * self.num_layers", 1),
    ("the r402 ceil row on _bpt", "-(-_bpt // self.tokens_per_page),", 1),
    ("the r402 canary comment", "arc r402 (P7.7b): the drift canary.", 1),
    ("the r402 canary full-chunk condition", "and (end - start) == self.tokens_per_page", 1),
    ("the r402 canary register-sum equality", "and src.numel() != self.seed_page_bytes_sum", 1),
    ("the r402 canary raise text", "arc r402: full-chunk seed ", 1),
    ("the r402 measure-every-layer comment", "arc r402 (P7.7b): measure EVERY mamba layer, not just", 1),
    ("the r402 per-layer loop", "for _ln in self._mamba_layer_names:", 1),
    ("the r402 per-layer page list", "_layer_pages.append(_lbytes)", 1),
    ("the r402 sum accumulation", "_seed_sum += _lbytes", 1),
    ("the r402 layer0 from the list", "layer_page_bytes = _layer_pages[0]", 1),
    ("the r402 legacy row deriv", "_legacy_bpt = max(", 1),
    ("the r402 sum row deriv", "_sum_bpt = (", 1),
    ("the r402 exception list-wipe tail (the bash-literal needle law)", "_layer_pages = []", 1),
    ("the r402 sum init + exception wipe (the bash-literal needle law)", "_seed_sum = 0", 2),
    ("the r402 connector field set", "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (", 1),
    ("the r402 row-block condition", "if _sum_bpt != _legacy_bpt or (", 1),
    ("the r402 r31-law-carried comment", "# arc r31 fork delta (2026-10-29) applied to the r402", 1),
    ("the r402 kv_shape row (the rewrapped unique form)", "                        _sum_bpt,", 1),
    ("the r402 census log line", "arc r402 seed sizing: %d mamba layers, per-chunk ", 1),
    ("the r402 distinct-page census", "sorted(set(_layer_pages)),", 1),
    ("the r405 comment head", "arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel", 1),
    ("the r405 sixth-defect naming", "died at this exact write on the FIRST authorized external", 1),
    ("the r405 tier analysis line", "champion idx posture; the main-attn + mamba tiers ride", 1),
    ("the r405 route law line", "moves the same bytes -- fp8 (itemsize 1, the r393 law),", 1),
    ("the r405 MX-inheritance line", "inherit the same route (the all-MX-and-fp8 directive).", 1),
    ("the r405 probe-proof line", "GREEN): the dtype-typed form raises exactly as banked,", 1),
    ("the r405 byte-view route", "_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)", 1),
    ("the r405 byte rows deriv head", "rows_u8 = (", 1),
    ("the r405 byte rows reshape", ".reshape(n, 1, self.states_per_block, self.row_bytes)", 1),
    ("the r407 comment head", "arc r407 (P7.7b): the load-side expected seed size shares", 1),
    ("the r407 by-construction line", "the r402 register-time sizing terms BY CONSTRUCTION -- the", 1),
    ("the r407 true-page-sum line", "per-layer TRUE page sum the register walk measured and", 1),
    ("the r407 connector-parking line", "parked on the connector (seed_page_bytes_sum), with the", 1),
    ("the r407 fallback line", "legacy uniform product kept as the exact fallback when", 1),
    ("the r407 exception-path line", "that measurement never ran (the r402 exception path) and", 1),
    ("the r407 uniform-byte line", "byte-identical on uniform pools where the sum EQUALS the", 1),
    ("the r407 dense-lane line", "product (every dense-GDN lane). The r394e leg located the", 1),
    ("the r407 PLE-delta line", "asymmetry live on qwen4: the PLE singleton's 196,608 B page", 1),
    ("the r407 over-count line", "by 376,832 B (17,776,640 vs the stored 17,399,808), so the", 1),
    ("the r407 first-load line", "first load event any lane ever fired -- one site past the", 1),
    ("the r407 guard-death line", 'r405 byte-view write -- died at the guard below ("Mamba', 1),
    ("the r407 banked-raise line", 'seed size 17399808 != expected 17776640" x2 TP ranks). The', 1),
    ("the r407 symmetry line", "store side seeds by the measured sum; the load side now", 1),
    ("the r407 symmetry tail", "expects the same bytes.", 1),
    ("the r407 nested getattr", 'getattr(self.mamba_engine, "gpu_connector", None),', 1),
    ("the r407 sum read", '"seed_page_bytes_sum",', 1),
    ("the r410 producing-branch comment head", "arc r410 (2026-12-10): the FlashAttention wrapper pool class", 1),
    ("the r410 wheel-contract naming", "The wheel's FlashAttentionImpl", 1),
    ("the r410 pool-contract source cite", "flash_attn.py:1184 -- the docstring", 1),
    ("the r410 K/V order read side", "kv_cache.transpose(1, 2).split(head_size, dim=-1) -> key FIRST,", 1),
    ("the r410 K/V order both directions", "flash_attn.py:1233 the attention read side, :1454", 1),
    ("the r410 write-side order line", "the reshape_and_cache_flash write side -- the definitive K/V byte", 1),
    ("the r410 banked-geometry line", "strides (6893568, 512, 512, 1)) and splits the row as", 1),
    ("the r410 both-prior-branches-reject line", "r43 guard wants shape[1] == 2; the TQ branch is flag-gated off on", 1),
    ("the r410 self-consistent-wrong class line", "a transfer self-consistent", 1),
    ("the r410 live-conviction cite line", "r409b live conviction, results/2026-12-10-p77-r409b-lmc-probe).", 1),
    ("the r410 view-law comment head", "The byte-true view: unflatten the pair row (a pure view op on a", 1),
    ("the r410 view construction", "t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)", 1),
    ("the r410 row-min guard", "int(t.shape[3]) >= 256", 1),
    ("the r410 row-even guard", "and int(t.shape[3]) % 2 == 0", 1),
    ("the r410 head-size deriv", "_hs = int(t.shape[3]) // 2", 1),
    ("the r410 data_ptr identity proof", "_view.data_ptr() != t.data_ptr()", 1),
    ("the r410 stride-triple proof s4", "or int(_vs[4]) != 1", 1),
    ("the r410 stride-triple proof s3", "or int(_vs[3]) != _hs", 1),
    ("the r410 stride-triple proof s1", "or int(_vs[1]) != 2 * _hs", 1),
    ("the r410 in-branch refusal head", "arc r410: FA2 attn pool view is not byte-true", 1),
    ("the r410 fail-loud refusal head", "arc r410: unrecognized attn pool class", 1),
    ("the r410 salad-class naming (the in-branch refusal tail)", "r394f/r409b salad class)", 1),
    ("the r410 register-time refusal law line", "a class no branch recognizes must refuse at", 1),
    ("the r410 r396-posture line", "REGISTER (the r396 posture), never corrupt at request time", 1),
    ("the r410 r43-pattern line", "the same fail-loud pattern that made the dense lane byte-true", 1),
    ("the r410 element-addressing law line", "element (P, N, 0, two, hs) addresses byte P*stride0 +", 1),
    ("the r410 BLNHC-pitch line", "page stride the wrapper group's full pitch 6,893,568),", 1),
    ("the r410 detector+shadow handoff line", "admits exactly this strided class and the r43 shadow transfer", 1),
    ("the r410 pitch-free law tail", "stride-true for any page pitch, contiguous or not.", 1),
    ("the r410 proof-law line", "data_ptr identity -- a silent unflatten/permute copy can never", 1),
    ("the r410 proof-law tail", "the stride triple (the pair-row addressing).", 1),
    ("the r410 fall-through count law (3 surviving sites, the 4th was the convicted fall-through)", "        return t", 3),
]
for label, form, want in FORMS_AD:
    got = text.count(form)
    assert got == want, "kit form {} count {} != {} ({!r})".format(label, got, want, form)
FORMS_DE = [
    ("the r410 detector comment head", 'arc r410: the OLD t.is_contiguous() gate here rejected', 1),
    ("the r410 reformed outer guard", 'if (t.dim() == 5 and int(t.shape[0]) >= 16 and int(t.shape[3]) == 2', 1),
    ("the r410 stride read", '_s = t.stride()', 1),
    ("the r410 head-size capture", '_hs = int(t.shape[4])', 1),
    ("the r410 strided= announce form", 'strided={not t.is_contiguous()}', 1),
    ("the r410 header lane-class line", 'BLNHC-strided on the r410 FlashAttention-wrapper lane', 1),
    ("the r410 pitch-free line", 'the page pitch (stride0) stays free -- the', 1),
    ("the r410 admitted-class line", 'the pair-row class the', 1),
    ("the r410 advanced-indexing line", 'advanced indexing is stride-true for', 1),
    ("the r410 banked-geometry class line", "the qwen4 FlashAttention wrapper's BLNHC strided views", 1),
    ("the r410 stock-fallback naming line", 'dropped the lane back onto stock', 1),
    ("the r410 salad-conviction line", 'layout-wrong transfer the r394f/r409b salad class', 1),
    ("the r412 ninth-defect comment head", 'arc r412 (the ninth defect, located live at r394g): the', 1),
    ("the r412 register-time recovery cite", 'initialize_kvcaches_ptr ->', 1),
    ("the r412 recovery op cite", 'attempt_permute_to_contiguous_view, gpu_connectors.py:145)', 1),
    ("the r412 recovery law line", 're-sorts the strided kit views BEFORE discover() ever sees', 1),
    ("the r412 sort-move line", 'descending stride sort moves NH dim-2 -> dim-1', 1),
    ("the r412 nh2 flag", '_nh2 = int(_s[1]) == 2 * _hs', 1),
    ("the r412 nh1 flag", '_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1', 1),
    ("the r412 disjunction gate", 'and (_nh2 or _nh1):', 1),
    ("the r412 metadata-only canonicalization", 'kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]', 1),
    ("the r412 recovered-form tag", '_form = "dim1rec"', 1),
    ("the r412 announce form= tail", 'f"form={_form})",', 1),
    ("the r412 honest-correction note head", '(r412 correction: this note originally', 1),
    ("the r412 honest-correction tail", 'the register-time recovery proved otherwise,', 1),
    ("the r412 header dim-2 line", 'NH at dim 2 (the view', 1),
    ("the r412 header dim-1 line", 'NH at dim 1 (the', 1),
    ("the r412 header canonicalization line", 'dim-1 form back with a metadata-only permute', 1),
    ("the r412 header residual-reshape law", 'residual reshape canonicalization only ever sees contiguous', 1),
    ("the r412 nh2-keeps-triple law", '_nh2 keeps the r410 triple', 1),
    ("the r412 order law line", 'A contiguous dim-1 form satisfies BOTH flags; _nh2', 1),
]
for label, form, want in FORMS_DE:
    got = text2.count(form)
    assert got == want, "detector form {} count {} != {} ({!r})".format(label, got, want, form)
GONE_FORMS_AD = [
    ("the p74j one-line load-event instrument", 'LMCache load event: req=%s attn=%d idx=%d tokens",'),
    ("the p74j dtype element_size call (the r392 death)", "_kv_dtype.element_size()"),
    ("the p74j idt element_size call (the r393 latent twin)", "_idt.element_size()"),
    ("the p74k unconditional legacy view (the r394 death)", "pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)"),
    ("the p74k bare data_ptr dedup key", "seen.setdefault(t.untyped_storage().data_ptr(), t)"),
    ("the p74k single-view wiring", "[pool_view]"),
    ("the p74l stride-law text (the r394b death assert tail)", "dense (B,L) page-grid law broke on group "),
    ("the p74l r398 stride assert (the r394b death)", "arc r398: mamba layer page stride "),
    ("the p74l r398 region assert", "arc r398: mamba group region "),
    ("the p74l region-branch leading comment", "# wheel's own compute_layout_strides page-grid assert makes"),
    ("the p74m layer[0]-only measurement (the r394c sizing death)", "_mt = kv_caches.get(self._mamba_layer_names[0])"),
    ("the p74m old row operand", "-layer_page_bytes"),
    ("the p74m old zero-init", "layer_page_bytes = 0"),
    ("the p74n dtype-viewed rows chain tail (the r394d load-path death site)", ".reshape(n, 1, self.states_per_block, self.width_elems)"),
    ("the p74n dtype-typed pool write (the exact r394d death line)", "_tt.index_copy_(0, ids, rows)"),
    ("the p74o one-line legacy load-side product (the r394e seed-guard death)", "self._mamba_page_size_bytes * len(self._mamba_layer_names)"),
]
for label, form in GONE_FORMS_AD:
    got = text.count(form)
    assert got == 0, ("STALE KIT FORM STILL PRESENT: {} count {} --"
                      " this image would re-die the r392/r394/r394b"
                      " class at the first fp8-KV register / mamba"
                      " pool view / mamba page-stride".format(label, got))
GONE_FORMS_DE = [
    ("the p74p contiguity gate (the r409b GUARD-IN conviction)", 't.is_contiguous() and int(t.shape[0]) >= 16'),
    ("the p74p header contiguity-only line", 'contiguous zero-copy 5-D view'),
    ("the p74p header canonicalize tail", 'canonicalizes via reshape (contiguous => view).'),
    ("the p74p one-line announce tail (no strided=)", 'TWO=2 HS={int(t.shape[4])})",'),
    ("the r410 pair-row stride triple", 'int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs'),
    ("the r410 header no-canonicalize line", 'r410 strided class always arrives with NH already at dim 2, so the'),
    ("the r410 silent-copy-law tail", 'the r396 silent-copy law cannot fire here.'),
]
for label, form in GONE_FORMS_DE:
    got = text2.count(form)
    assert got == 0, ("STALE DETECTOR FORM STILL PRESENT: {} count {} --"
                      " this image would re-die the r394f/r409b salad"
                      " class (the unviewed-pool transfer)".format(label, got))
print("P74R_KIT_FORM_OK the converged set lives in the installed kit"
      " (255 forms at expected counts: the r389 wrapper-first walk, the"
      " r390 third cache class, the r393 itemsize law, the r396"
      " per-attention-group engines end-to-end, the r398 mamba"
      " pool-view fix end-to-end, the r400 block-outermost stride-law"
      " fix end-to-end, the r402 per-layer seed-sizing fix end-to-end,"
      " the r405 load-path byte-view fix end-to-end, the r407 load-side"
      " seed-expectation fix end-to-end, the r410 FA2-pool view +"
      " fail-loud refusal + detector pair-row guard end-to-end + THE"
      " r412 ninth-defect detector fix [the 201 adapter forms incl."
      " the fall-through count law + the 31 detector forms: 12 carried"
      " r410 + 19 NEW r412]; the 23 stale forms GONE -- 16 carried"
      " adapter [3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era +"
      " 2 p74n-era + 1 p74o-era] + 7 detector [4 p74p-era carried +"
      " 3 NEW p74q-era])")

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
print("P74R_AST_OK the connector's 8 methods + the module-level engine"
      " builders + the walk isinstance LINE order ({}): the wrapper"
      " branch FIRST, the MLA-compressed class before every"
      " Full/Sliding classification".format(seq))

# 4b) THE ORDERING LAWS (text-offset level: a reorder that keeps every
#     form but breaks a chain refuses the build)
def before(a, b):
    ia = text.index(a)
    ib = text.index(b)
    assert ia < ib, "order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)

def before2(a, b):
    ia = text2.index(a)
    ib = text2.index(b)
    assert ia < ib, "detector order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)

# the r398 register chain: the padded capture read BEFORE the exact gate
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
# the r398 guard order: the store (to_gpu) guard BEFORE the load (from_gpu)
# guard -- to_gpu precedes from_gpu in the connector class
before("arc r398: seedless mamba store on a padded multi-group ",
       "arc r398: seedless mamba load on a padded multi-group ")
# the r398 dedup order: the tuple key assembled BEFORE the dedup collapse
before("seen: dict[tuple, torch.Tensor] = {}",
       "int(t.storage_offset()),")
before("int(t.storage_offset()),",
       "kvs = list(seen.values())")
# the r398 walk-order law: the field decls BEFORE the walk locals BEFORE
# the walk assign (the register site consumes the capture)
before("self._mamba_page_size_padded: int | None = None",
       "self._mamba_page_size_padded = spec.page_size_bytes")
before("self._mamba_page_size_padded = spec.page_size_bytes",
       "_psb_padded = self._mamba_page_size_padded")
print("P74R_R398_ORDER_OK the r398 ordering chains live (the register"
      " chain: padded capture -> exact gate -> region loop -> census"
      " log -> wiring; the store guard before the load guard; the"
      " tuple key before the dedup collapse; the field decls before"
      " the walk capture before the register read)")

# the r400 ordering laws: the block-outermost stride-law region
before("num_blocks * page_bytes == storage.nbytes()",
       "arc r400 (the r394b honest RED): the page-row")
before("Two pool classes (arc r400, the r394b",
       "_pool_bpb = (")
before("_pool_bpb = (",
       "torch.as_strided(")
before("arc r400: mamba strided region spans ",
       "torch.as_strided(")
before("torch.as_strided(",
       "arc r400: mamba layer page stride ")
before("arc r400: mamba layer page stride ",
       "arc r400: mamba group region ")
before("arc r400: mamba group region ",
       ".view(_npages * len(g_layers), _g_psb)")
before("torch.as_strided(",
       "Mamba pool (arc r398 per-group regions)")
print("P74R_R400_ORDER_OK the r400 ordering chains live (the exact"
      " gate before the r400 law head; the two-pool-classes comment"
      " before the pool-pitch derivation before the span assert"
      " before the strided append; the strided branch BEFORE the"
      " else stride law; the else region bound BEFORE the .view"
      " append; the loop closes BEFORE the census log)")

# the r402 ordering laws: the per-layer seed-sizing region
before("arc r402 (P7.7b): size the row from the per-LAYER true page",
       "_bpt = self.seed_page_bytes_sum")
before("arc r402: full-chunk seed ",
       "# arc r31 fork delta (2026-10-29): the C v136 object sizing")
before("arc r402 (P7.7b): measure EVERY mamba layer, not just",
       "_seed_sum = 0")
before("_seed_sum += _lbytes",
       "_legacy_bpt = max(")
before("_legacy_bpt = max(",
       "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (")
before("self.mamba_engine.gpu_connector.seed_page_bytes_sum = (",
       "if _sum_bpt != _legacy_bpt or (")
before("Mamba dtype page override: spec page_size_bytes %d ",
       "self._mamba_page_size_bytes = layer_page_bytes")
before("self._mamba_page_size_bytes = layer_page_bytes",
       "if _sum_bpt != _legacy_bpt or (")
before("if _sum_bpt != _legacy_bpt or (",
       "arc r402 seed sizing: %d mamba layers, per-chunk ")
before("arc r402 seed sizing: %d mamba layers, per-chunk ",
       "Two pool classes (arc r400, the r394b")
print("P74R_R402_ORDER_OK the r402 ordering chains live (the get_shape"
      " law comment before the sum read; the canary before the r31"
      " tolerance guard; the register comment before the measurement"
      " before the row derivs before the connector field set before"
      " the row block before the census log; the census before the"
      " r400 regions code)")

# the r405 ordering laws: the load-path byte-view route
before("arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel",
       "rows_u8 = (")
before("rows_u8 = (",
       "_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)")
print("P74R_R405_ORDER_OK the r405 ordering chains live (the sixth-"
      "defect comment before the byte rows deriv before the byte-view"
      " write -- the load-path route cannot silently reorder)")

# the r407 ordering laws: the load-side seed-expectation site
before("_seed_bytes_expected = (",
       "arc r407 (P7.7b): the load-side expected seed size shares")
before("arc r407 (P7.7b): the load-side expected seed size shares",
       "getattr(self.mamba_engine, \"gpu_connector\", None),")
before("getattr(self.mamba_engine, \"gpu_connector\", None),",
       "\"seed_page_bytes_sum\",")
before("\"seed_page_bytes_sum\",",
       "if seed.numel() < _seed_bytes_expected:")
print("P74R_R407_ORDER_OK the r407 ordering chains live (the"
      " assignment head before the seventh-defect comment before the"
      " nested getattr before the sum read; the fixed expectation"
      " lands BEFORE the guard pair that consumes it -- the sizing"
      " term cannot silently move)")

# 4g) THE r410 ORDERING LAWS (carried from p74q: the FA2-pool view +
#     the fail-loud refusal -- the adapter half; the chains the r413
#     needle derivation re-proved on the committed bytes; re-proven
#     here on the installed bytes at text-offset level)
before("arc r43 (2026-10-29): this engine's hybrid FA-XPU pool",
       "arc r410 (2026-12-10): the FlashAttention wrapper pool class")
before("arc r410 (2026-12-10): the FlashAttention wrapper pool class",
       "and int(t.shape[3]) % 2 == 0")
before("and int(t.shape[3]) % 2 == 0",
       "t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)")
before("t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)",
       "_view.data_ptr() != t.data_ptr()")
before("arc r410: FA2 attn pool view is not byte-true",
       "arc r410: unrecognized attn pool class")
before("arc r410: unrecognized attn pool class",
       "def register_kv_caches")
print("P74R_R410_ORDER_OK the r410 ADAPTER ordering chains live (the"
      " r43 branch before the FA2 branch, the comment before the row-even"
      " guard before the view before the data_ptr proof, the in-branch"
      " refusal before the fail-loud tail refusal before the next"
      " method)")
# 4g-det) the detector half, the r412 form: the header lane-class
#     line before the function; the r410 comment before the stride read
#     before the r412 ninth-defect comment before the _nh2 flag before
#     the _nh1 flag before the disjunction gate before the
#     metadata-only canonicalization before the bs resolve before the
#     announce -- and the form= tail lands LAST in the announce (the
#     r394h re-leg presence gate order)
before2("BLNHC-strided on the r410 FlashAttention-wrapper lane",
        "def _arc_discover")
before2("arc r410: the OLD t.is_contiguous() gate here rejected",
        "_s = t.stride()")
before2("_s = t.stride()",
        "arc r412 (the ninth defect, located live at r394g): the")
before2("arc r412 (the ninth defect, located live at r394g): the",
        "_nh2 = int(_s[1]) == 2 * _hs")
before2("_nh2 = int(_s[1]) == 2 * _hs",
        "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1")
before2("_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1",
        "and (_nh2 or _nh1):")
before2("and (_nh2 or _nh1):",
        "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]")
before2("kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]",
        "if int(t.shape[2]) == 1 and int(t.shape[1]) >= 16:")
before2("if int(t.shape[2]) == 1 and int(t.shape[1]) >= 16:",
        "[r43kvfmt] arc interleaved attn pool -> ")
before2("[r43kvfmt] arc interleaved attn pool -> ",
        "strided={not t.is_contiguous()}")
before2("strided={not t.is_contiguous()}",
        "form={_form}")
print("P74R_R412_ORDER_OK the r412 detector ordering chains live (the"
      " header lane-class line before the function; the r410 comment"
      " before the stride read before the r412 ninth-defect comment"
      " before the _nh2 flag before the _nh1 flag before the"
      " disjunction gate before the metadata-only canonicalization"
      " before the bs resolve before the announce -- the strided= tail"
      " before the form= tail, the form= LAST)")

# 5) py_compile the overlay + the whole kit tree
py_compile.compile(str(KQA), doraise=True)
py_compile.compile(str(KQD), doraise=True)
kit_py = sorted((SP / "vllm_gaudi/xpu/patches/lmcint").glob("*.py"))
assert len(kit_py) == 5, "lmcint .py count {} != 5".format(len(kit_py))
for p in kit_py:
    py_compile.compile(str(p), doraise=True)
for rel, _ in INHERITED:
    if rel.endswith(".py"):
        py_compile.compile(str(SP / rel), doraise=True)
print("P74R_PYCOMPILE_OK the r410+r412 kit + the whole lmcint tree +"
      " the inherited patch files")

# 6) the import smoke + the inherited chain re-proofs: the kit module
#    imports through the ENGINE path with the symbols live, the
#    registration + the adapter + the r372 idx-dtype resolver + THE
#    ITEMSIZE PROBE (the r393 law, re-proven on THIS image) + THE NEW
#    DETECTOR ROUTE PROOF (the r411 addition)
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
print("P74R_ITEMSIZE_OK the dtype itemsize INT attribute probe-proven"
      " on THIS image (uint8=1 bfloat16=2 float16=2 float32=4"
      " fp8_e4m3fn=1 fp8_e5m2=1, none callable)")
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74R_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74R_ADAPTER_OK qwen4_moe registered")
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
# with the r410 kit.
_install_src_overrides()
kit = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1."
    "lmcache_integration.vllm_v1_adapter")
assert hasattr(kit, "QSAIdxPageConnector"), "the r390 connector missing at import"
assert hasattr(kit, "_init_qsa_idx_engine"), "the idx engine builder missing at import"
assert hasattr(kit, "_init_lmcache_engine"), "the r396 engine builder missing at import"
assert hasattr(kit.LMCacheConnectorV1Impl, "_arc_attn_pool_view"), \
    "the r43 pool view missing from the impl class at import"
print("P74R_IMPORT_OK the r410+r412 kit imports through the ENGINE path"
      " (src-override finder first, the lmcint sources swapped in --"
      " QSAIdxPageConnector + _init_qsa_idx_engine +"
      " _init_lmcache_engine + _arc_attn_pool_view live)")
# THE DETECTOR ROUTE PROOF (extended at r413, probe-proven CPU-only
# on the p74q image pre-build): the ninth-defect fix's detector half
# installs through the ENGINE-path wheel hook -- the exact registration
# route the r394h re-leg's [r43kvfmt] presence gate watches live. A kit
# detector that compiles but never installs (the r409b shadow=False
# class) refuses HERE.
from vllm_gaudi.xpu.platform import _install_wheel_hooks  # noqa: E402
_install_wheel_hooks()
import inspect  # noqa: E402
dmod = importlib.import_module(
    "lmcache.v1.gpu_connector.kv_format.detectors.vllm")
_disc = dmod.VLLM_Detector.discover
assert getattr(_disc, "__qualname__", "") == "_arc_discover", \
    "the r43 detector override not installed on the ENGINE path"
_dsrc = inspect.getsource(_disc)
assert "strided={not t.is_contiguous()}" in _dsrc, \
    "the installed detector override is not the r410+r412 bytes"
assert "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1" in _dsrc, \
    "the r412 recovered-form guard missing from the installed override"
assert "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]" in _dsrc, \
    "the r412 metadata-only canonicalization missing from the override"
assert 'f"form={_form})",' in _dsrc, \
    "the r412 form= announce tail missing from the installed override"
assert "t.is_contiguous() and int(t.shape[0])" not in _dsrc, \
    "the p74p-era contiguity gate still present in the override"
assert "int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs" \
    not in _dsrc, \
    "the r410-era dim-1-only triple still present (the ninth-defect" \
    " crash class)"
print("P74R_DETECTOR_OK the r412 detector override installs through"
      " the ENGINE-path wheel hook (VLLM_Detector.discover ->"
      " _arc_discover, the _nh1 flag + the metadata-only permute + the"
      " form= tail live in its source, the p74p-era contiguity gate +"
      " the r410-era dim-1-only triple GONE)")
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
print("P74R_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74R_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74r (r413) -- the P7.7b R412-KIT CANDIDATE: p74q + the
# 1-file lmcint kit overlay (the detector) of the \${FORK_SHA} content
# commit (PR #398, the r412 ninth-defect fix): the r394g re-leg on the
# p74q image located the ninth defect live -- the register-time stock
# recovery (initialize_kvcaches_ptr ->
# attempt_permute_to_contiguous_view, gpu_connectors.py:137-145)
# re-sorts the kit's strided 5-D views BEFORE discover() ever sees
# them; the size-1 head axis of the r410 unflatten+permute view carries
# the torch-2.13 natural stride bs*row (589,824), EXCEEDING the token
# stride (512), so the descending stride sort moves the singleton NH
# dim-2 -> dim-1: the r410 guard's dim-1 token-stride pin rejected the
# recovered form, stock discovery returned None -> ValueError
# detection.py:68 -> the first attn store died inside the kit's
# lagged-store wrapper -> zero attn-tier external stores -> zero loads
# (ALL SIX r394g LMC-path FAILs one root cause). The fix, contained to
# the detector: the guard accepts BOTH singleton-NH positions (_nh2
# the r410 triple exactly; _nh1 the stock-recovered form -- token
# stride at dim 2, NH singleton at dim 1) with a METADATA-ONLY
# permute(0, 2, 1, 3, 4) canonicalization back (data_ptr preserved;
# the r396 silent-copy law forbids reshape on the strided class),
# stock get_num_blocks/get_block_size reading 301/1152 through the
# format spec on the RETURNED canonical structure (the
# un-canonicalized counterfactual reads block_size 1), the
# [r43kvfmt] announce carrying the form=dim2 / form=dim1rec tail (the
# r394h re-leg presence gate). Construction-proven GREEN
# (tools/ar/r412_strideproof.py, 25/25 PASS on the p74q image's own
# environment, as-run in a transient CPU container). Kit: the
# detector 113 -> 155 lines (md5 bc109e47 -> ed68d379); the adapter
# byte-unchanged (md5 1c4ae5e9).
# In-image asserts: the 1-file overlay installed byte-identical; the 8
# inherited kit md5s (the adapter joins the inherited set); the 255
# forms at expected counts + the 23 stale forms PROVEN GONE (the
# stale-image refusal); the AST census + the r398/r400/r402/r405/
# r407/r410 + THE r412 ordering laws; py_compile over the whole kit;
# the import smoke + the registration/adapter chain + the r372 resolver
# + THE ITEMSIZE PROBE (the r393 law re-proven on this image) + THE
# DETECTOR ROUTE PROOF (the wheel-hook install live, the r412 forms
# in the installed source, the r410 triple GONE).
# Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING CANDIDATE
# -- NOT a certificate (law 11).
FROM vllm-arc:v0.30.0-b70-p74q

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74rst/vllm_gaudi
COPY overlay.md5 p74r_image_assert.py /tmp/p74rst/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74rst/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py \\
       \$SP/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74rst/p74r_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74r=P7.7b R412-KIT CANDIDATE -- p74q + the 1-file lmcint kit overlay (the detector) of the \${FORK_SHA} content commit (PR #398, the r412 ninth-defect fix): the r394g re-leg located the ninth defect live -- the register-time stock recovery (initialize_kvcaches_ptr -> attempt_permute_to_contiguous_view) re-sorts the kit's strided 5-D views BEFORE discover() sees them, the size-1 head axis's torch-2.13 natural stride (589,824) exceeding the token stride (512) moves the singleton NH dim-2 -> dim-1, the r410 guard's dim-1 token-stride pin rejected the recovered form, stock discovery returned None -> ValueError detection.py:68 -> the first attn store died -> zero external stores -> zero loads (all six r394g LMC-path FAILs one root cause); the fix: the guard accepts BOTH singleton-NH positions (_nh2 the r410 triple exactly, _nh1 the recovered form) with a metadata-only permute(0, 2, 1, 3, 4) canonicalization back (data_ptr preserved), stock get_num_blocks/get_block_size read 301/1152 through the format spec on the returned canonical structure, the [r43kvfmt] announce carries the form=dim2 / form=dim1rec tail; construction-proven GREEN (tools/ar/r412_strideproof.py, 25/25 PASS on the p74q image's own environment, as-run in a transient CPU container); kit: the detector 113 -> 155 lines (md5 bc109e47 -> ed68d379), the adapter byte-unchanged (md5 1c4ae5e9). In-image asserts: the 1-file overlay installed byte-identical; the 8 inherited kit md5s; the 255 forms at expected counts + the 23 stale forms PROVEN GONE; the AST census + the r398/r400/r402/r405/r407/r410/r412 ordering laws; py_compile over the whole kit; the import smoke + the registration/adapter chain + the r372 resolver + the itemsize probe + the DETECTOR ROUTE PROOF (the wheel-hook install live, the r412 forms in the installed source, the r410 triple GONE). Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74r_fork_sha=\${FORK_SHA}"; \\
      echo "p74r_built=\${BUILT}"; \\
      echo "p74r_built_by=r413"; \\
      echo "p74r_parent=p74q_fork_sha=$P74Q_SHA"; \\
      echo "p74r_grandparent=p74p_fork_sha=$P74P_SHA"; \\
      echo "p74r_greatgrandparent=p74o_fork_sha=$P74O_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74r; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74r /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74rst; \\
    tail -8 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r413] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R413_P74R_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -7 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74r_fork_sha=$FORK_SHA\$" \
  || { echo "R413_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  | grep -q "$NEW_AD_MD5" \
  || { echo "R413_INSTALLED_AD_MD5_MISMATCH (want $NEW_AD_MD5)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py' \
  | grep -q "$NEW_DE_MD5" \
  || { echo "R413_INSTALLED_DE_MD5_MISMATCH (want $NEW_DE_MD5)"; exit 1; }
echo "R413_IMAGE_OK $IMG p74r_fork_sha=$FORK_SHA (2 files verified installed: the inherited adapter md5 $NEW_AD_MD5 [byte-identical to the p74q bytes] + the overlay detector md5 $NEW_DE_MD5 [the r412 ninth-defect fix]; the 255 forms at expected counts, the 23 stale forms GONE, the 8 inherited kit files byte-identical, the r398/r400/r402/r405/r407/r410/r412 ordering laws + the itemsize probe + the extended DETECTOR ROUTE PROOF green on this image)"
echo "R413_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7b r412-kit candidate cut; NEXT: the r394h qwen4 re-leg on THIS image (a separate leg -- the churn cell [pass 1 store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE LOAD FIRES] + the score-level identity contract [pass-2 compared against pass-1's OWN content class with the known-answer check as secondary evidence, per the r409b greedy-divergence finding] + the [r43kvfmt] strided=True form=dim1rec + [r43xfer] presence gates + the FM2/FM3 store/load byte-fidelity probe at the shadow seam + the LMC-off control cell per the 2026-12-10 compare-test law) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the per-lane LMC matrix (the MX menu -- the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase)"
