#!/bin/bash
# r408_build_p74p.sh -- the P7.7b r407-kit image (run on the rig):
# vllm-arc:v0.30.0-b70-p74p = p74o + the 1-file lmcint kit overlay of
# the c95a9744eddb61184c7d3530bd8e1e24491ee8a5 content commit (PR
# #390, the r407 load-side seed-expectation fix -- the ONLY
# vllm_gaudi bytes that differ from the p74o content commit 6281109a):
#   - r407 the load-side seed-expectation fix (the r394e cell-A
#     finding: THE LOAD FIRED -- the first actual LMC retrieval on any
#     lane ran END-TO-END [register -> store x32 -> the joint prefix
#     lookup -> the retrieve -> the r405 byte-view idx-pool write, the
#     r394d index_copy_xpu death class CLOSED -- the banked
#     NotImplementedError did NOT fire] -- then ONE SECOND LATER both
#     TP workers died at the kit's vllm_v1_adapter.py:3614:
#     RuntimeError: Mamba seed size 17399808 != expected 17776640 --
#     the SEVENTH first-execution defect in the chain r388 -> r392 ->
#     r394 -> r394b -> r394c -> r394d -> r394e, each dying exactly ONE
#     site further; the root cause: the r394c sizing class ONE SITE
#     DEEPER on the retrieve path -- the store side seeds by the r402
#     register-measured per-layer TRUE page sum [30 GDN x 573,440 + the
#     PLE singleton 196,608 = 17,399,808 B/chunk, the r402 fix PASSED
#     LIVE a SECOND consecutive leg] while the load-side expected-seed
#     derivation still used the LEGACY uniform product psb x L =
#     17,776,640; the PLE page delta 376,832 B made every loaded seed
#     look undersized and the r31 fail-loud guard killed both workers
#     right after the load events fired -- a defect that could not
#     surface before the five register fixes and the r405 byte-view
#     write stood in front of it): ONE site -- the load side now reads
#     the SAME register-time sum the store side parked on the connector
#     (seed_page_bytes_sum, the r402 attribute) via a defensive nested
#     getattr [a missing connector never raises], with the legacy
#     product kept as the exact fallback -- the r402 exception-path law
#     [the measurement never ran -> the exact legacy semantics] +
#     byte-identity on every uniform pool [the sum EQUALS the product
#     there -- every dense-GDN lane] -- and the r31 guard pair
#     UNTOUCHED (undersized still raises, oversized still takes the
#     ceil-pad slice; only the SIZING TERM moved). Probe-proven pure
#     host arithmetic against the committed kit bytes (R407_PROBE_GREEN,
#     19 gates, the no-eighth-site CONSUMER proof). Kit 5,335 -> 5,359
#     lines, +25/-1. Bank results/2026-12-10-p77-r394e-lmc-releg/ +
#     results/2026-12-10-p77-r407-seed-expect/, PR #390. A re-leg on
#     p74o dies at this same guard (the banked traceback is the proof).
# This build re-proves the converged repair's FORM against the image's
# OWN INSTALLED bytes: the 185-pin needle set (169 positive forms at
# expected counts [152 carried from the r406 set at IDENTICAL counts
# -- the r408 derivation proved carried=152 changed=0 vanished=0
# against the ACTUAL c95a9744 bytes -- + 17 new r407 forms] + 16 stale
# forms GONE [3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2
# p74n-era + 1 p74o-era]), proven against BOTH prior generations:
# every r407 form absent from the p74o-era AND p74n-era bytes, every
# stale form PRESENT in the era it discriminates (the p74o bytes fail
# this set with 17 missing + 1 stale-present; the p74n bytes fail with
# 26 missing + 3 stale-present -- the stale-image refusal, proven at
# generation time by the r408 needle derivation, banked with this
# leg).
# The in-image assert runs INSIDE the docker build (byte-staged, not
# arg-templated): BYTES + INHERITED (the 8 kit md5s) + KIT_FORM (the
# 169+16 set) + AST (the connector's 8 methods + the walk isinstance
# LINE order in BOTH arms: the wrapper branch first + the
# MLA-compressed class before every Full/Sliding classification) +
# the R398_ORDER + R400_ORDER + R402_ORDER + R405_ORDER + THE NEW
# R407_ORDER chains + PYCOMPILE + the ITEMSIZE probe (the r393 law
# re-proven on THIS image) + REGISTRATION + ADAPTER + IMPORT (the
# ENGINE path, src-override finder first -- the resolution-order law)
# + IDXDTYPE (the r372 resolver). Then the manifest quintet verify +
# the installed-kit md5 verify.
# Ship: ARC_RIG=root@<rig> tools/ar/r408_ship_p74p.sh
# (tools/ar/r408_ship_p74p.sh).
set -euo pipefail
R=/root/build
CTX=$R/p74pctx_r408
STAGE=$R/p74stage_r408
IMG=vllm-arc:v0.30.0-b70-p74p
BASE=vllm-arc:v0.30.0-b70-p74o
FORK_SHA=c95a9744eddb61184c7d3530bd8e1e24491ee8a5
P74O_SHA=6281109abd73a764179be7429bb4136c20d39298
P74N_SHA=9e0cbbe10dbe9c635cfd5b861c141529a06671e8
P74M_SHA=9f64442479d0bea3efdcfd8b4abb4f010683e9fd
KITF=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
NEW_KIT_MD5=7454b6392fc3825c4317a7a6e44d6d2b   # the r407 kit (c95a9744, 5359 lines)

# --- base image refuses: p74o built on the 6281109a content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R408_NO_BASE (p74o)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74o_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74o_fork_sha=$P74O_SHA" ] \
  || { echo "R408_BASE_STALE ($MFB -- need p74o built on 6281109a)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74o_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74o_built_by=r406" ] \
  || { echo "R408_BASE_NOT_R408_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74p_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74p_fork_sha=$FORK_SHA")
      echo "R408_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R408_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R408_UNEXPECTED_P74P_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi

# --- staged delta refuses (the r408 ship step) ---
[ -f "$STAGE/p74p_delta_r408.tar" ] \
  || { echo "R408_NO_STAGED_TARBALL (run the ship step tools/ar/r408_ship_p74p.sh)"; exit 1; }
[ -f "$STAGE/p74p_delta_r408.tar.md5" ] \
  || { echo "R408_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74p_delta_r408.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74p_delta_r408.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R408_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R408_STAGE_OK tarball md5-verified ($GOT_MD5)"

# --- build context: extract the committed bytes + the md5 manifest ---
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74p_delta_r408.tar" -C "$CTX"
[ -f "$CTX/$KITF" ] \
  || { echo "R408_EXTRACT_MISSING $KITF"; exit 1; }
NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)
[ "$NCTX" = "1" ] \
  || { echo "R408_EXTRACT_UNEXPECTED ($NCTX files -- the overlay is 1 file)"; exit 1; }
( cd "$CTX" && md5sum "$KITF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "1" ] \
  || { echo "R408_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 1"; exit 1; }
STAGE_MD5=$(cut -d' ' -f1 "$CTX/overlay.md5")
[ "$STAGE_MD5" = "$NEW_KIT_MD5" ] \
  || { echo "R408_STAGE_MD5_WRONG (extracted $STAGE_MD5 != the r407 kit $NEW_KIT_MD5 -- the tarball is not the c95a9744 bytes)"; exit 1; }

# the converged-repair FORM preflight on the EXTRACTED bytes (the same
# needle set the ship proved on the pinned bytes, the r363b law -- and
# byte-identical to the ship's block: the tool-pair consistency)
need() {  # need <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF" || true)
  [ "$n" = "$1" ] || { echo "R408_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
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
# r398 anchors (inherited from p74l)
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
need 1 "int(_t1.storage_offset()) * _eb - _off0_b" "the r398 psb cross-check arithmetic"
need 1 "the page-grid layout law" "the r398 page-grid law text (carried into the r400 assert)"
need 1 "assert _npages > 0" "the r398 npages assert"
need 1 "assert _stride0_b in (" "the else-branch stride law frame"
need 1 "len(g_layers) * _g_psb," "the else-branch stride L*psb form"
need 1 "_region = _npages * len(g_layers) * _g_psb" "the else-branch region bytes"
need 1 "assert _off0_b + _region <= storage.nbytes()" "the else-branch bounds assert"
need 1 ".view(_npages * len(g_layers), _g_psb)" "the else-branch region view"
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
# r400 anchors (the block-outermost stride fix -- new this rung)
# the carried span-bounds text (an r399 positive: the r400 span assert
# reuses the r398 bounds-law tail -- count unchanged p74l -> p74m ->
# p74n -> p74o, re-proven against the r407 bytes this rung)
need 1 "does not describe this pool" "the span-bounds law text (carried: the r400 span assert reuses it)"
need 1 "Two pool classes (arc r400, the r394b" "the r400 two-pool-classes comment"
need 1 "arc r400 (the r394b honest RED): the page-row" "the r400 block-outermost law head"
need 1 "arc r400: mamba strided region spans " "the r400 strided span assert"
need 1 "arc r400: mamba layer page stride " "the r400 stride-law assert"
need 1 "arc r400: mamba group region " "the r400 region-bound assert"
need 1 "torch.as_strided(" "the r400 as_strided window"
need 1 "(_npages, len(g_layers), _g_psb)" "the r400 strided shape"
need 1 "(_stride0_b, _g_psb, 1)" "the r400 strided strides"
need 1 "_pool_bpb = (" "the r400 pool pitch deriv"
need 1 "storage.nbytes() // _npages" "the r400 pool pitch division"
need 1 "storage.nbytes() % _npages == 0" "the r400 pool pitch exactness gate"
need 1 "_span = (" "the r400 span head"
need 1 "(_npages - 1) * _stride0_b" "the r400 span block term"
need 1 "+ len(g_layers) * _g_psb" "the r400 span layer term (the newline tail form: bash-literal)"
need 1 "_span <= storage.nbytes()" "the r400 span bound check"
need 1 "seed_page_bytes_sum: int | None = None," "the r402 ctor sum param"
need 1 "self.seed_page_bytes_sum = seed_page_bytes_sum" "the r402 ctor field assign"
need 1 "arc r402 (P7.7b): size the row from the per-LAYER true page" "the r402 get_shape law comment"
need 1 "_bpt = self.seed_page_bytes_sum" "the r402 get_shape sum read"
need 1 "_bpt = self.page_size_bytes * self.num_layers" "the r402 legacy fallback read"
need 1 "-(-_bpt // self.tokens_per_page)," "the r402 ceil row on _bpt"
need 1 "arc r402 (P7.7b): the drift canary." "the r402 canary comment"
need 1 "and (end - start) == self.tokens_per_page" "the r402 canary full-chunk condition"
need 1 "and src.numel() != self.seed_page_bytes_sum" "the r402 canary register-sum equality"
need 1 "arc r402: full-chunk seed " "the r402 canary raise text"
need 1 "arc r402 (P7.7b): measure EVERY mamba layer, not just" "the r402 measure-every-layer comment"
need 1 "for _ln in self._mamba_layer_names:" "the r402 per-layer loop"
need 1 "_layer_pages.append(_lbytes)" "the r402 per-layer page list"
need 1 "_seed_sum += _lbytes" "the r402 sum accumulation"
need 1 "layer_page_bytes = _layer_pages[0]" "the r402 layer0 from the list"
need 1 "_legacy_bpt = max(" "the r402 legacy row deriv"
need 1 "_sum_bpt = (" "the r402 sum row deriv"
need 1 "_layer_pages = []" "the r402 exception list-wipe tail (the bash-literal needle law)"
need 2 "_seed_sum = 0" "the r402 sum init + exception wipe (the bash-literal needle law)"
need 1 "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (" "the r402 connector field set"
need 1 "if _sum_bpt != _legacy_bpt or (" "the r402 row-block condition"
need 1 "# arc r31 fork delta (2026-10-29) applied to the r402" "the r402 r31-law-carried comment"
need 1 "                        _sum_bpt," "the r402 kv_shape row (the rewrapped unique form)"
need 1 "arc r402 seed sizing: %d mamba layers, per-chunk " "the r402 census log line"
need 1 "sorted(set(_layer_pages))," "the r402 distinct-page census"
need 1 "arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel" "the r405 comment head"
need 1 "died at this exact write on the FIRST authorized external" "the r405 sixth-defect naming"
need 1 "champion idx posture; the main-attn + mamba tiers ride" "the r405 tier analysis line"
need 1 "moves the same bytes -- fp8 (itemsize 1, the r393 law)," "the r405 route law line"
need 1 "inherit the same route (the all-MX-and-fp8 directive)." "the r405 MX-inheritance line"
need 1 "GREEN): the dtype-typed form raises exactly as banked," "the r405 probe-proof line"
need 1 "_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)" "the r405 byte-view route"
need 1 "rows_u8 = (" "the r405 byte rows deriv head"
need 1 ".reshape(n, 1, self.states_per_block, self.row_bytes)" "the r405 byte rows reshape"
# r407 anchors (the load-side seed-expectation fix -- new this rung)
need 1 "arc r407 (P7.7b): the load-side expected seed size shares" "the r407 comment head"
need 1 "the r402 register-time sizing terms BY CONSTRUCTION -- the" "the r407 by-construction line"
need 1 "per-layer TRUE page sum the register walk measured and" "the r407 true-page-sum line"
need 1 "parked on the connector (seed_page_bytes_sum), with the" "the r407 connector-parking line"
need 1 "legacy uniform product kept as the exact fallback when" "the r407 fallback line"
need 1 "that measurement never ran (the r402 exception path) and" "the r407 exception-path line"
need 1 "byte-identical on uniform pools where the sum EQUALS the" "the r407 uniform-byte line"
need 1 "product (every dense-GDN lane). The r394e leg located the" "the r407 dense-lane line"
need 1 "asymmetry live on qwen4: the PLE singleton's 196,608 B page" "the r407 PLE-delta line"
need 1 "by 376,832 B (17,776,640 vs the stored 17,399,808), so the" "the r407 over-count line"
need 1 "first load event any lane ever fired -- one site past the" "the r407 first-load line"
need 1 "r405 byte-view write -- died at the guard below (\"Mamba" "the r407 guard-death line"
need 1 "seed size 17399808 != expected 17776640\" x2 TP ranks). The" "the r407 banked-raise line"
need 1 "store side seeds by the measured sum; the load side now" "the r407 symmetry line"
need 1 "expects the same bytes." "the r407 symmetry tail"
need 1 "getattr(self.mamba_engine, \"gpu_connector\", None)," "the r407 nested getattr"
need 1 "\"seed_page_bytes_sum\"," "the r407 sum read"
# the stale-kit refusals: the p74j-era + p74k-era + p74l-era +
# p74m-era + p74n-era + p74o-era forms PROVEN GONE
GONE() {  # GONE <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/$KITF" || true)
  [ "$n" = "0" ] || { echo "R408_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
GONE 'LMCache load event: req=%s attn=%d idx=%d tokens",' "the p74j one-line load-event instrument"
GONE "_kv_dtype.element_size()" "the p74j dtype element_size call (the r392 death)"
GONE "_idt.element_size()" "the p74j idt element_size call (the r393 latent twin)"
GONE "pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)" "the p74k unconditional legacy view (the r394 death)"
GONE "seen.setdefault(t.untyped_storage().data_ptr(), t)" "the p74k bare data_ptr dedup key"
GONE "[pool_view]" "the p74k single-view wiring"
GONE "dense (B,L) page-grid law broke on group " "the p74l stride-law text (the r394b death assert tail)"
GONE "arc r398: mamba layer page stride " "the p74l r398 stride assert (the r394b death)"
GONE "arc r398: mamba group region " "the p74l r398 region assert"
GONE "# wheel's own compute_layout_strides page-grid assert makes" "the p74l region-branch leading comment"
GONE "_mt = kv_caches.get(self._mamba_layer_names[0])" "the p74m layer[0]-only measurement (the r394c sizing death)"
GONE "-layer_page_bytes" "the p74m old row operand"
GONE "layer_page_bytes = 0" "the p74m old zero-init"
GONE ".reshape(n, 1, self.states_per_block, self.width_elems)" "the p74n dtype-viewed rows chain tail (the r394d load-path death site)"
GONE "_tt.index_copy_(0, ids, rows)" "the p74n dtype-typed pool write (the exact r394d death line)"
GONE 'self._mamba_page_size_bytes * len(self._mamba_layer_names)' "the p74o one-line legacy load-side product (the r394e seed-guard death)"
echo "R408_CONTEXT_OK (1 file extracted, md5 $STAGE_MD5 = the r407 kit; the r389+r390+r393+r396+r398+r400+r402+r405+r407 forms at expected counts -- 169 positive, the 16 stale forms GONE [3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era])"

# --- the in-image assert (staged as a FILE: no docker-arg escaping) ---
cat > "$CTX/p74p_image_assert.py" <<'ASSERT_EOF'
"""p74p_image_assert.py -- the r408 P7.7b r407-kit candidate in-image
proof. Runs INSIDE the image build (byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 1-file kit overlay
installed byte-identical to the staged committed bytes; the EIGHT
inherited kit md5s (the r387-proven set -- the overlay is 1 file); the
converged-repair forms live (r389 walk + r390 third class + r393
itemsize + r396 per-attention-group + r398 the mamba pool-view fix +
r400 the block-outermost stride-law fix + r402 the per-layer
seed-sizing fix + r405 the load-path byte-view fix + r407 the
load-side seed-expectation fix) with the 16 stale forms PROVEN GONE
(the stale-image refusal: 3 p74j-era + 3 p74k-era + 4 p74l-era + 3
p74m-era + 2 p74n-era + 1 p74o-era); the AST structure census (the
connector's 8 methods, the walk isinstance LINE order in BOTH arms:
the wrapper branch first + the MLA-compressed class before every
Full/Sliding classification, the engine builders module-level); THE
r398 ORDERING LAWS (carried) + THE r400 ORDERING LAWS (carried) + THE
r402 ORDERING LAWS (carried) + THE r405 ORDERING LAWS (carried) +
THE r407 ORDERING LAWS (NEW: the load-side seed-expectation chain);
py_compile clean over the whole kit; the
import smoke (the kit module imports through the ENGINE path, the new
symbols live) + the inherited registration/adapter chain + the r372
idx-dtype resolver + THE ITEMSIZE PROBE (the r393 law: the torch
dtype-API assumption re-proven on THIS image before any boot rides
it). CPU-only (no device dependency)."""
import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74pst")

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
print("P74P_BYTES_OK 1 file installed byte-identical (the r407"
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
print("P74P_INHERITED_OK the 8 inherited kit files byte-identical to"
      " the r387-proven set (the overlay is 1 file)")

# 3) THE LIVE WIRING-FORM ASSERT: the converged set present in the
#    INSTALLED module, the stale forms GONE (byte-form keys, never
#    bare tokens)
KQF = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
text = KQF.read_text(encoding="utf-8")

# (label, needle, expected_count)
FORMS = [
    ("the r389 wrapper branch", 'if isinstance(spec, UniformTypeKVCacheSpecs):', 1),
    ("the r389 idx third class", 'isinstance(layer_spec, MLAAttentionSpec)', 1),
    ("the r389 compressed discriminator", "getattr(layer_spec, \"tokens_per_state\", 1) > 1", 1),
    ("the r389 plain mamba chain", 'elif isinstance(spec, MambaSpec):', 1),
    ("the r389 plain attn chain", 'elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):', 1),
    ("the r390 connector", 'class QSAIdxPageConnector(GPUConnectorInterface):', 1),
    ("the r390 idx engine builder", 'def _init_qsa_idx_engine(', 1),
    ("the r390 dedicated engine name", "engine_name = f\"{ENGINE_NAME}-qsa_idx\"", 1),
    ("the r390 register census", 'QSA idx register: %d tensors (blocks=%d, ', 1),
    ("the r390 dtype override census", 'QSA idx dtype override: row_bytes %d -> %d ', 1),
    ("the r390 pool census", 'QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, ', 1),
    ("the r390 vacuity guard", 'arc r390: QSA idx engine built but no idx tensors ', 1),
    ("the r390 retrieve equality", 'QSA idx retrieve mismatch for req ', 1),
    ("the r393 itemsize guard", "if not hasattr(_kv_dtype, \"itemsize\"):", 1),
    ("the r393 chunk-bytes itemsize", '_attn_chunk_bytes = int(_kv_dtype.itemsize)', 1),
    ("the r393 row-bytes itemsize", 'row_bytes=int(_ihs * _idt.itemsize)', 1),
    ("the r396 walk-entry widening", "len(getattr(kv_cache_config, \"kv_cache_groups\", [])) > 1", 1),
    ("the r396 walk gate", 'if _walk_needed:', 1),
    ("the r396 per-group census append", 'attn_groups.append(', 2),
    ("the r396 primary layer-names law", "attn_groups[0][\"layer_names\"]", 2),
    ("the r396 chunk LCM raise", 'chunk-shrink class', 1),
    ("the r396 chunk LCM modulo", "config.chunk_size % int(_ag[\"block_size\"]) != 0", 1),
    ("the r396 layerwise disable", 'Multi-group attention models do not support', 1),
    ("the r396 census log", 'LMCache multi-group attention:', 1),
    ("the r396 scheduler mirror", '_sched_kvh, _sched_hs = self._attn_primary_geom', 1),
    ("the r396 worker extras loop", "f\"{ENGINE_NAME}-attn{_xg['group_idx']}\"", 1),
    ("the r396 extra engine log", 'LMCache attn extra engine built:', 1),
    ("the r396 per-group gate raise", 'carries mixed per-layer ', 1),
    ("the r396 per-group gate bug text", 'bug, not a model limitation', 1),
    ("the walk-less gate (historical, kept)", 'boot with ARC_LMC=0 for this model.', 1),
    ("the r396 pure-attn register branch", 'if self._attn_layer_names and self._mamba_group_idx is None:', 1),
    ("the r396 multi-group register log", 'Multi-group register_kv_caches: %d primary attn ', 1),
    ("the r396 extras registration block", 'self._attn_extra_kvcaches.append(_xkvs)', 1),
    ("the r396 extras registration log", 'LMCache extra attn register:', 1),
    ("the r396 extras missing raise", '\'s tensors missing from ', 1),
    ("the r396 generalized vacuity", 'extra attention engines built but not all', 1),
    ("the r396 lag ax tuple", "\"ax\",", 1),
    ("the r396 flush extra_failed set", 'extra_failed: set[str] = set()', 1),
    ("the r396 flush attn skip law", 'or rid in extra_failed', 1),
    ("the r396 immediate extras flag", '_extra_imm_failed = False', 1),
    ("the r396 immediate consistency law", 'Immediate extra attn store failed', 1),
    ("the r396 flush consistency law", 'dropping its pending primary attn', 1),
    ("the r396 load extras retrieve", 'x_ret = _xeng.retrieve(', 1),
    ("the r396 load extras slot slice", 'slot_mapping=_xms[_xi].to(device)[', 1),
    ("the r396 load equality raise", 'Extra attn retrieve mismatch', 1),
    ("the r396 extras served counter", 'extras_served = 0', 1),
    ("the r396 instrument extras form", "\"extras=%d tokens\",", 1),
    ("the r396 r43 guard", 'attn pool view permute is not contiguous', 1),
    ("the r396 r43 refusal law", 'refusing to reshape a silent copy', 1),
    ("the r396 factory attn_bs resolve", '_attn_bs = attn_block_size if attn_block_size is not None else block_size', 1),
    ("the r396 factory extra mapping loop", 'enumerate(request.attn_extra_slot_mappings)', 1),
    ("the r396 call-site attn_block_size", 'attn_block_size=self._attn_block_size,', 4),
    ("the r396 call-site extra groups", 'attn_extra_groups=(self._attn_extra_groups or None),', 4),
    ("the kept tensor element_size", '_tt.element_size() * self.width_elems != self.row_bytes', 1),
    ("the kept meas tensor element_size", '_meas_row = _meas_width * _i0.element_size()', 1),
    ("the r398 group-layers field", 'self._mamba_group_layers: list[list[str]] = []', 1),
    ("the r398 padded-page field", 'self._mamba_page_size_padded: int | None = None', 1),
    ("the r398 walk local group lists (field+local)", 'mamba_group_layers: list[list[str]] = []', 2),
    ("the r398 walk group_mamba_names", 'group_mamba_names: list[str] = []', 1),
    ("the r398 uniform-arm append", 'mamba_group_layers.append(list(group_mamba_names))', 1),
    ("the r398 mambaspec-arm append", 'mamba_group_layers.append(list(group.layer_names))', 1),
    ("the r398 walk assign group layers", 'self._mamba_group_layers = mamba_group_layers', 1),
    ("the r398 mambaspec-arm padded assign", 'self._mamba_page_size_padded = spec.page_size_bytes', 1),
    ("the r398 padded-page bare count", 'self._mamba_page_size_padded', 4),
    ("the r398 group-layers bare count", 'self._mamba_group_layers', 3),
    ("the r398 walk append count", 'mamba_group_layers.append(', 2),
    ("the r398 exact-branch storage gate", 'num_blocks * page_bytes == storage.nbytes()', 1),
    ("the r398 exact-branch padded gate", 'page_bytes == _psb_padded', 1),
    ("the r398 padded capture read", '_psb_padded = self._mamba_page_size_padded', 1),
    ("the r398 padded capture assert", 'arc r398: mamba pool view reached without the walk\'s ', 1),
    ("the r398 legacy view now gated", 'raw.view(torch.uint8).view(num_blocks, page_bytes)', 1),
    ("the r398 region-views init", 'pool_views = []', 1),
    ("the r398 raw u8 base", '_raw_u8 = raw.view(torch.uint8)', 1),
    ("the r398 register group loop", 'for g_layers in self._mamba_group_layers:', 1),
    ("the r398 empty-group assert", 'arc r398: empty mamba group layer list', 1),
    ("the r398 group-head missing assert", 'arc r398: mamba group head tensor missing ', 1),
    ("the r398 head element_size", '_eb = _t0.element_size()', 1),
    ("the r398 head npages", '_npages = int(_t0.shape[0])', 1),
    ("the r398 head stride0 bytes", '_stride0_b = int(_t0.stride(0)) * _eb', 1),
    ("the r398 head offset bytes", '_off0_b = int(_t0.storage_offset()) * _eb', 1),
    ("the r398 second-tensor assert", 'arc r398: mamba group second tensor ', 1),
    ("the r398 psb seed", '_g_psb = _psb_padded', 1),
    ("the r398 psb cross-check", '_g_psb == _psb_padded', 1),
    ("the r398 psb cross-check arithmetic", 'int(_t1.storage_offset()) * _eb - _off0_b', 1),
    ("the r398 page-grid law text (carried into the r400 assert)", 'the page-grid layout law', 1),
    ("the r398 npages assert", 'assert _npages > 0', 1),
    ("the else-branch stride law frame", 'assert _stride0_b in (', 1),
    ("the else-branch stride L*psb form", 'len(g_layers) * _g_psb,', 1),
    ("the else-branch region bytes", '_region = _npages * len(g_layers) * _g_psb', 1),
    ("the else-branch bounds assert", 'assert _off0_b + _region <= storage.nbytes()', 1),
    ("the else-branch region view", '.view(_npages * len(g_layers), _g_psb)', 1),
    ("the r398 region census log", 'Mamba pool (arc r398 per-group regions): storage ', 1),
    ("the r398 kvcaches assign", 'self._mamba_kvcaches = pool_views', 1),
    ("the r398 post_init views", 'self.mamba_engine.post_init(kvcaches=pool_views)', 1),
    ("the r398 views wiring count", 'kvcaches=pool_views', 2),
    ("the r398 tuple dedup decl", 'seen: dict[tuple, torch.Tensor] = {}', 1),
    ("the r398 tuple key offset", 'int(t.storage_offset()),', 1),
    ("the r398 tuple key shape", 'tuple(t.shape),', 1),
    ("the r398 seedless store guard", 'arc r398: seedless mamba store on a padded multi-group ', 1),
    ("the r398 seedless load guard", 'arc r398: seedless mamba load on a padded multi-group ', 1),
    ("the r398 seedless single-view law", 'if len(self.kvcaches or []) != 1:', 2),
    ("the r398 seed law text count", 'the v136 boundary-', 2),
    ("the span-bounds law text (carried: the r400 span assert reuses it)", 'does not describe this pool', 1),
    ("the r400 two-pool-classes comment", 'Two pool classes (arc r400, the r394b', 1),
    ("the r400 block-outermost law head", 'arc r400 (the r394b honest RED): the page-row', 1),
    ("the r400 strided span assert", 'arc r400: mamba strided region spans ', 1),
    ("the r400 stride-law assert", 'arc r400: mamba layer page stride ', 1),
    ("the r400 region-bound assert", 'arc r400: mamba group region ', 1),
    ("the r400 as_strided window", 'torch.as_strided(', 1),
    ("the r400 strided shape", '(_npages, len(g_layers), _g_psb)', 1),
    ("the r400 strided strides", '(_stride0_b, _g_psb, 1)', 1),
    ("the r400 pool pitch deriv", '_pool_bpb = (', 1),
    ("the r400 pool pitch division", 'storage.nbytes() // _npages', 1),
    ("the r400 pool pitch exactness gate", 'storage.nbytes() % _npages == 0', 1),
    ("the r400 span head", '_span = (', 1),
    ("the r400 span block term", '(_npages - 1) * _stride0_b', 1),
    ("the r400 span layer term (the newline tail form: bash-literal)", '+ len(g_layers) * _g_psb', 1),
    ("the r400 span bound check", '_span <= storage.nbytes()', 1),
    ("the r402 ctor sum param", 'seed_page_bytes_sum: int | None = None,', 1),
    ("the r402 ctor field assign", 'self.seed_page_bytes_sum = seed_page_bytes_sum', 1),
    ("the r402 get_shape law comment", 'arc r402 (P7.7b): size the row from the per-LAYER true page', 1),
    ("the r402 get_shape sum read", '_bpt = self.seed_page_bytes_sum', 1),
    ("the r402 legacy fallback read", '_bpt = self.page_size_bytes * self.num_layers', 1),
    ("the r402 ceil row on _bpt", '-(-_bpt // self.tokens_per_page),', 1),
    ("the r402 canary comment", 'arc r402 (P7.7b): the drift canary.', 1),
    ("the r402 canary full-chunk condition", 'and (end - start) == self.tokens_per_page', 1),
    ("the r402 canary register-sum equality", 'and src.numel() != self.seed_page_bytes_sum', 1),
    ("the r402 canary raise text", 'arc r402: full-chunk seed ', 1),
    ("the r402 measure-every-layer comment", 'arc r402 (P7.7b): measure EVERY mamba layer, not just', 1),
    ("the r402 per-layer loop", 'for _ln in self._mamba_layer_names:', 1),
    ("the r402 per-layer page list", '_layer_pages.append(_lbytes)', 1),
    ("the r402 sum accumulation", '_seed_sum += _lbytes', 1),
    ("the r402 layer0 from the list", 'layer_page_bytes = _layer_pages[0]', 1),
    ("the r402 legacy row deriv", '_legacy_bpt = max(', 1),
    ("the r402 sum row deriv", '_sum_bpt = (', 1),
    ("the r402 exception list-wipe tail (the bash-literal needle law)", '_layer_pages = []', 1),
    ("the r402 sum init + exception wipe (the bash-literal needle law)", '_seed_sum = 0', 2),
    ("the r402 connector field set", 'self.mamba_engine.gpu_connector.seed_page_bytes_sum = (', 1),
    ("the r402 row-block condition", 'if _sum_bpt != _legacy_bpt or (', 1),
    ("the r402 r31-law-carried comment", '# arc r31 fork delta (2026-10-29) applied to the r402', 1),
    ("the r402 kv_shape row (the rewrapped unique form)", '                        _sum_bpt,', 1),
    ("the r402 census log line", 'arc r402 seed sizing: %d mamba layers, per-chunk ', 1),
    ("the r402 distinct-page census", 'sorted(set(_layer_pages)),', 1),
    ("the r405 comment head", 'arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel', 1),
    ("the r405 sixth-defect naming", 'died at this exact write on the FIRST authorized external', 1),
    ("the r405 tier analysis line", 'champion idx posture; the main-attn + mamba tiers ride', 1),
    ("the r405 route law line", 'moves the same bytes -- fp8 (itemsize 1, the r393 law),', 1),
    ("the r405 MX-inheritance line", 'inherit the same route (the all-MX-and-fp8 directive).', 1),
    ("the r405 probe-proof line", 'GREEN): the dtype-typed form raises exactly as banked,', 1),
    ("the r405 byte-view route", '_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)', 1),
    ("the r405 byte rows deriv head", 'rows_u8 = (', 1),
    ("the r405 byte rows reshape", '.reshape(n, 1, self.states_per_block, self.row_bytes)', 1),
    ("the r407 comment head", 'arc r407 (P7.7b): the load-side expected seed size shares', 1),
    ("the r407 by-construction line", 'the r402 register-time sizing terms BY CONSTRUCTION -- the', 1),
    ("the r407 true-page-sum line", 'per-layer TRUE page sum the register walk measured and', 1),
    ("the r407 connector-parking line", 'parked on the connector (seed_page_bytes_sum), with the', 1),
    ("the r407 fallback line", 'legacy uniform product kept as the exact fallback when', 1),
    ("the r407 exception-path line", 'that measurement never ran (the r402 exception path) and', 1),
    ("the r407 uniform-byte line", 'byte-identical on uniform pools where the sum EQUALS the', 1),
    ("the r407 dense-lane line", 'product (every dense-GDN lane). The r394e leg located the', 1),
    ("the r407 PLE-delta line", "asymmetry live on qwen4: the PLE singleton's 196,608 B page", 1),
    ("the r407 over-count line", 'by 376,832 B (17,776,640 vs the stored 17,399,808), so the', 1),
    ("the r407 first-load line", 'first load event any lane ever fired -- one site past the', 1),
    ("the r407 guard-death line", 'r405 byte-view write -- died at the guard below ("Mamba', 1),
    ("the r407 banked-raise line", 'seed size 17399808 != expected 17776640" x2 TP ranks). The', 1),
    ("the r407 symmetry line", 'store side seeds by the measured sum; the load side now', 1),
    ("the r407 symmetry tail", 'expects the same bytes.', 1),
    ("the r407 nested getattr", 'getattr(self.mamba_engine, "gpu_connector", None),', 1),
    ("the r407 sum read", '"seed_page_bytes_sum",', 1),
]
for label, form, want in FORMS:
    got = text.count(form)
    assert got == want, "kit form {} count {} != {} ({!r})".format(label, got, want, form)
GONE_FORMS = [
    ("the p74j one-line load-event instrument",
     "LMCache load event: req=%s attn=%d idx=%d tokens\","),
    ("the p74j dtype element_size call (the r392 death)",
     "_kv_dtype.element_size()"),
    ("the p74j idt element_size call (the r393 latent twin)",
     "_idt.element_size()"),
    ("the p74k unconditional legacy view (the r394 death)",
     'pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)'),
    ("the p74k bare data_ptr dedup key",
     'seen.setdefault(t.untyped_storage().data_ptr(), t)'),
    ("the p74k single-view wiring",
     '[pool_view]'),
    ("the p74l stride-law text (the r394b death assert tail)",
     'dense (B,L) page-grid law broke on group '),
    ("the p74l r398 stride assert (the r394b death)",
     'arc r398: mamba layer page stride '),
    ("the p74l r398 region assert",
     'arc r398: mamba group region '),
    ("the p74l region-branch leading comment",
     "# wheel's own compute_layout_strides page-grid assert makes"),
    ('the p74m layer[0]-only measurement (the r394c sizing death)',
     '_mt = kv_caches.get(self._mamba_layer_names[0])'),
    ('the p74m old row operand',
     '-layer_page_bytes'),
    ('the p74m old zero-init',
     'layer_page_bytes = 0'),
    ('the p74n dtype-viewed rows chain tail (the r394d load-path death site)',
     '.reshape(n, 1, self.states_per_block, self.width_elems)'),
    ('the p74n dtype-typed pool write (the exact r394d death line)',
     '_tt.index_copy_(0, ids, rows)'),
    ('the p74o one-line legacy load-side product (the r394e seed-guard death)',
     'self._mamba_page_size_bytes * len(self._mamba_layer_names)'),
]
for label, form in GONE_FORMS:
    got = text.count(form)
    assert got == 0, ("STALE KIT FORM STILL PRESENT: {} count {} --"
                      " this image would re-die the r392/r394/r394b"
                      " class at the first fp8-KV register / mamba"
                      " pool view / mamba page-stride".format(label, got))
print("P74P_KIT_FORM_OK the converged set lives in the installed kit"
      " (185 forms at expected counts: the r389 wrapper-first walk, the"
      " r390 third cache class, the r393 itemsize law, the r396"
      " per-attention-group engines end-to-end, the r398 mamba"
      " pool-view fix end-to-end, the r400 block-outermost stride-law"
      " fix end-to-end, the r402 per-layer seed-sizing fix end-to-end,"
      " the r405 load-path byte-view fix end-to-end, the r407 load-side"
      " seed-expectation fix end-to-end; the 16 stale"
      " forms GONE -- 3 p74j-era + 3 p74k-era + 4 p74l-era + 3"
      " p74m-era + 2 p74n-era + 1 p74o-era)")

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
print("P74P_AST_OK the connector's 8 methods + the module-level engine"
      " builders + the walk isinstance LINE order ({}): the wrapper"
      " branch FIRST, the MLA-compressed class before every"
      " Full/Sliding classification".format(seq))

# 4b) THE r398 ORDERING LAWS (carried from the r399 assert: the
#     register-chain + guard-order laws the r398 banked probe proved
#     on the fork side; re-proven here on the installed bytes at
#     text-offset level -- a reorder that keeps every form but breaks
#     the chain refuses the build)
def before(a, b):
    ia = text.index(a)
    ib = text.index(b)
    assert ia < ib, "order law broke: {!r} ({}) !< {!r} ({})".format(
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
print("P74P_R398_ORDER_OK the r398 ordering chains live (the register"
      " chain: padded capture -> exact gate -> region loop -> census"
      " log -> wiring; the store guard before the load guard; the"
      " tuple key before the dedup collapse; the field decls before"
      " the walk capture before the register read)")

# 4c) THE r400 ORDERING LAWS (NEW: the block-outermost stride-law
#     region -- the chains the r400 structure probe proved on the
#     fork bytes; re-proven here on the installed bytes at
#     text-offset level)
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
print("P74P_R400_ORDER_OK the r400 ordering chains live (the exact"
      " gate before the r400 law head; the two-pool-classes comment"
      " before the pool-pitch derivation before the span assert"
      " before the strided append; the strided branch BEFORE the"
      " else stride law; the else region bound BEFORE the .view"
      " append; the loop closes BEFORE the census log)")

# 4d) THE r402 ORDERING LAWS (NEW: the per-layer seed-sizing region --
#     the chains the r402 structure probe proved on the fork bytes;
#     re-proven here on the installed bytes at text-offset level)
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
print("P74P_R402_ORDER_OK the r402 ordering chains live (the get_shape"
      " law comment before the sum read; the canary before the r31"
      " tolerance guard; the register comment before the measurement"
      " before the row derivs before the connector field set before"
      " the row block before the census log; the census before the"
      " r400 regions code)")

# 4e) THE r405 ORDERING LAWS (NEW: the load-path byte-view route --
#     the chains the r408 needle derivation proved on the committed
#     bytes; re-proven here on the installed bytes at text-offset
#     level)
before("arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel",
       "rows_u8 = (")
before("rows_u8 = (",
       "_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)")
print("P74P_R405_ORDER_OK the r405 ordering chains live (the sixth-"
      "defect comment before the byte rows deriv before the byte-view"
      " write -- the load-path route cannot silently reorder)")

# 4f) THE r407 ORDERING LAWS (NEW: the load-side seed-expectation
#     site -- the chains the r408 needle derivation proved on the
#     committed bytes; re-proven here on the installed bytes at
#     text-offset level)
before("_seed_bytes_expected = (",
       "arc r407 (P7.7b): the load-side expected seed size shares")
before("arc r407 (P7.7b): the load-side expected seed size shares",
       "getattr(self.mamba_engine, \"gpu_connector\", None),")
before("getattr(self.mamba_engine, \"gpu_connector\", None),",
       "\"seed_page_bytes_sum\",")
before("\"seed_page_bytes_sum\",",
       "if seed.numel() < _seed_bytes_expected:")
print("P74P_R407_ORDER_OK the r407 ordering chains live (the"
      " assignment head before the seventh-defect comment before the"
      " nested getattr before the sum read; the fixed expectation"
      " lands BEFORE the guard pair that consumes it -- the sizing"
      " term cannot silently move)")

# 5) py_compile the overlay + the whole kit tree
py_compile.compile(str(KQF), doraise=True)
kit_py = sorted((SP / "vllm_gaudi/xpu/patches/lmcint").glob("*.py"))
assert len(kit_py) == 5, "lmcint .py count {} != 5".format(len(kit_py))
for p in kit_py:
    py_compile.compile(str(p), doraise=True)
for rel, _ in INHERITED:
    if rel.endswith(".py"):
        py_compile.compile(str(SP / rel), doraise=True)
print("P74P_PYCOMPILE_OK the r407 kit + the whole lmcint tree +"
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
print("P74P_ITEMSIZE_OK the dtype itemsize INT attribute probe-proven"
      " on THIS image (uint8=1 bfloat16=2 float16=2 float32=4"
      " fp8_e4m3fn=1 fp8_e5m2=1, none callable)")
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74P_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74P_ADAPTER_OK qwen4_moe registered")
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
# with the r407 kit.
_install_src_overrides()
kit = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1."
    "lmcache_integration.vllm_v1_adapter")
assert hasattr(kit, "QSAIdxPageConnector"), "the r390 connector missing at import"
assert hasattr(kit, "_init_qsa_idx_engine"), "the idx engine builder missing at import"
assert hasattr(kit, "_init_lmcache_engine"), "the r396 engine builder missing at import"
assert hasattr(kit.LMCacheConnectorV1Impl, "_arc_attn_pool_view"), \
    "the r43 pool view missing from the impl class at import"
print("P74P_IMPORT_OK the r407 kit imports through the ENGINE path"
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
print("P74P_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74P_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74p (r408) -- the P7.7b R407-KIT CANDIDATE:
# p74o + the 1-file lmcint kit overlay of the \${FORK_SHA} content
# commit (PR #390, the r407 load-side seed-expectation fix): the r394e
# cell-A finding -- THE LOAD FIRED (the first actual LMC retrieval on
# any lane ran END-TO-END: register -> store x32 -> the joint prefix
# lookup -> the retrieve -> the r405 byte-view idx-pool write, the
# r394d index_copy_xpu death class CLOSED), then ONE SECOND LATER both
# TP workers died at the kit's load-side seed guard: Mamba seed size
# 17399808 != expected 17776640 -- the SEVENTH first-execution defect
# in the chain r388 -> r392 -> r394 -> r394b -> r394c -> r394d ->
# r394e; the root cause: the store side seeds by the r402
# register-measured per-layer TRUE page sum (30 GDN x 573,440 + the PLE
# singleton 196,608 = 17,399,808 B/chunk) while the load-side
# expected-seed derivation still used the LEGACY uniform product
# (psb x L = 17,776,640); the PLE page delta 376,832 B made every
# loaded seed look undersized and the r31 fail-loud guard killed both
# workers right after the load events fired; the fix: ONE site -- the
# load side now reads the SAME register-time sum the store side parked
# on the connector (seed_page_bytes_sum) via a defensive nested
# getattr, with the legacy product kept as the exact fallback (the
# r402 exception path + byte-identity on every uniform pool) and the
# r31 guard pair UNTOUCHED; probe-proven pure host arithmetic
# (R407_PROBE_GREEN, 19 gates, the no-eighth-site CONSUMER proof).
# Kit 5,335 -> 5,359 lines, +25/-1.
# In-image asserts: the overlay installed byte-identical; the 8
# inherited kit md5s (the r387-proven set); the 185 forms at expected
# counts + the 16 stale forms PROVEN GONE (the stale-image refusal);
# the AST structure census + the r398 + r400 + r402 + r405 + r407
# ordering laws; py_compile over the whole kit; the import smoke + the
# registration/adapter chain + the r372 resolver + THE ITEMSIZE PROBE
# (the r393 law re-proven on THIS image). Serve vehicle UNCHANGED
# (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a certificate
# (law 11).
FROM vllm-arc:v0.30.0-b70-p74o

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74pst/vllm_gaudi
COPY overlay.md5 p74p_image_assert.py /tmp/p74pst/

RUN set -euxo pipefail; \\
    SP=/opt/venv/lib/python3.12/site-packages; \\
    cp /tmp/p74pst/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \\
       \$SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py; \\
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \\
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \\
    /opt/venv/bin/python /tmp/p74pst/p74p_image_assert.py; \\
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \\
      echo "p74p=P7.7b R407-KIT CANDIDATE -- p74o + the 1-file lmcint kit overlay of the \${FORK_SHA} content commit (PR #390, the r407 load-side seed-expectation fix): the r394e cell-A finding -- THE LOAD FIRED (the first actual LMC retrieval on any lane ran END-TO-END: register -> store x32 -> the joint prefix lookup -> the retrieve -> the r405 byte-view idx-pool write, the r394d index_copy_xpu death class CLOSED), then ONE SECOND LATER both TP workers died at the kit's load-side seed guard: Mamba seed size 17399808 != expected 17776640 -- the SEVENTH first-execution defect in the chain r388 -> r392 -> r394 -> r394b -> r394c -> r394d -> r394e, each dying exactly ONE site further; the root cause: the store side seeds by the r402 register-measured per-layer TRUE page sum (30 GDN x 573,440 + the PLE singleton 196,608 = 17,399,808 B/chunk) while the load-side expected-seed derivation still used the LEGACY uniform product (psb x L = 17,776,640); the PLE page delta 376,832 B made every loaded seed look undersized and the r31 fail-loud guard killed both workers right after the load events fired; the fix: ONE site -- the load side now reads the SAME register-time sum the store side parked on the connector (seed_page_bytes_sum) via a defensive nested getattr (a missing connector never raises), with the legacy product kept as the exact fallback (the r402 exception-path law + byte-identity on every uniform pool) and the r31 guard pair UNTOUCHED (undersized still raises, oversized still takes the ceil-pad slice; only the SIZING TERM moved), probe-proven pure host arithmetic against the committed kit bytes (R407_PROBE_GREEN, 19 gates, the no-eighth-site CONSUMER proof); kit 5,335 -> 5,359 lines, +25/-1. In-image asserts: the overlay installed byte-identical; the 8 inherited kit md5s (the r387-proven set); the 185 forms at expected counts (169 positive + 16 stale GONE -- the stale-image refusal); the AST structure census + the r398 + r400 + r402 + r405 + r407 ordering laws; py_compile over the whole kit; the import smoke + the registration/adapter chain + the r372 resolver + THE ITEMSIZE PROBE (the r393 law re-proven on this image). Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law 11)."; \\
      echo "p74p_fork_sha=\${FORK_SHA}"; \\
      echo "p74p_built=\${BUILT}"; \\
      echo "p74p_built_by=r408"; \\
      echo "p74p_parent=p74o_fork_sha=$P74O_SHA"; \\
      echo "p74p_grandparent=p74n_fork_sha=$P74N_SHA"; \\
      echo "p74p_greatgrandparent=p74m_fork_sha=$P74M_SHA"; \\
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74p; \\
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74p /etc/vllm-arc/IMAGE_MANIFEST; \\
    rm -rf /tmp/p74pst; \\
    tail -8 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r408] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R408_P74P_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -7 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74p_fork_sha=$FORK_SHA\$" \
  || { echo "R408_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  | grep -q "$NEW_KIT_MD5" \
  || { echo "R408_INSTALLED_KIT_MD5_MISMATCH (want $NEW_KIT_MD5)"; exit 1; }
echo "R408_IMAGE_OK $IMG p74p_fork_sha=$FORK_SHA (1 file verified installed, md5 $NEW_KIT_MD5: the r389 walk + the r390 third class + the r393 itemsize law + the r396 per-attention-group engines end-to-end + the r398 mamba pool-view fix + the r400 block-outermost stride-law fix + the r402 per-layer seed-sizing fix + the r405 load-path byte-view fix + the r407 load-side seed-expectation fix, the 16 stale forms GONE, the 8 inherited kit files byte-identical, the r398 + r400 + r402 + r405 + r407 ordering laws + the itemsize probe green on this image)"
echo "R408_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7b r407-kit candidate cut; NEXT: the r394f qwen4 re-leg on THIS image (a separate leg -- the churn-cell gate [pass 1 store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE LOAD FIRES] + the score-level identity contract [the pass-2 record CARRIES the KNOWN ANSWER 1400; the r394e pass-1 native record already carries it] + the STOREWORKER gate read post-churn + the mixed-source arm + the LCM assertion + the four re-derived census forms 11/31/11 + the LMCINIT gate + the align-mode assert) on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the per-lane LMC matrix (the MX menu -- the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase)"
