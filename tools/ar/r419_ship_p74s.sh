#!/bin/bash
# r419_ship_p74s.sh -- ship the P7.7b r418-kit image delta to the rig:
# vllm-arc:v0.30.0-b70-p74s = p74r + the 2-FILE lmcint kit overlay (the
# detector + the r43 transfer shadow) of the 0646e706 content commit
# (PR #405, the r418 tenth-defect fix -- the ONLY vllm_gaudi bytes
# that differ from the p74r content commit 166e69b8):
#   - r418 THE TENTH-DEFECT FIX (convicted in bytes OFFLINE on the
#     p74r image's own environment, tools/ar/r418_ptrsproof.py,
#     43/43): the stock XPU connector keeps only the ADDRESSES of
#     the certified kit views (a uint64 pointer tensor,
#     xpu_connectors.py:130) and hands THAT to multi_layer_kv_transfer
#     -- the live form is always ptrs (the r394i bank: form=ptrs
#     22/22). A pointer carries no stride: the shadow's ptrs branch
#     rebuilt each layer through _tensor_from_ptr, the C-contiguous
#     stride product -- page pitch 589,824 over a BLNHC pool whose
#     page pitch is 6,893,568 -- so address'(l, p, t) =
#     (l + p) * 589,824 + t * 512: the engine's own address ONLY at
#     block 0. Every other stored and loaded row was a foreign row,
#     self-consistent through the same view -- the served pass-2
#     salad with zero draft acceptance.
#   - THE FIX: the detector (the one seat that still sees the
#     certified tensors) publishes the certified page views
#     (NB, BS, 2, HS) keyed by data pointer into a per-process
#     registry on lmcache_native; the shadow's ptrs branch consumes
#     them shape-guarded (ValueError on a geometry disagreement --
#     fail-loud) with a LOUD once-only C-contiguous fallback for
#     unregistered pointers. The dense lanes stay behavior-preserving
#     (a per-layer-contiguous pool: the e01 pitch IS the true pitch).
#   - Kit: the detector 155 -> 220 lines (md5 ed68d379 -> 56383217); the shadow 130 -> 191 lines (md5 51c89c63 -> 6c4dd9f4); the adapter BYTE-UNCHANGED (md5 1c4ae5e9, the p74r bytes). Bank results/2026-12-12-p77-r418-
#     ptrs-stride-loss/, PR #405.
# This ship re-proves the overlay set against BOTH prior generations
# (the r397 law: DERIVED, never asserted): tools/ar/
# r419_derive_needles.py re-derived the r413 255-pin block against
#     the actual 0646e70 bytes: 312 pins = 286 positive [201 adapter carried + 47 detector: 31 carried (30 r413-carried + the registry's shared lmcache_native import) + 16 NEW r418] + 
#     38 shadow [19 carried r43 + 19 NEW r418, the shadow's first needle set beyond its md5] + 26 stale GONE [
#     16 adapter carried + 9 detector: 7 carried + 2 NEW p74r-era (the note heads the r418 rewrap retired) + 1 shadow (the convicted from-ptr line)];
#     every r418 form PROVEN new=expected/old=0, every stale form
#     PRESENT in the era it discriminates. The derivation CAUGHT
#     two bad hand-authored NEW candidates at generation time (both
#     already in the p74r bytes: the detector's lmcache_native
#     import, the shadow's install global decl -- the r397/r413
#     derive-defect class, reclassified carried). The p74r bytes
#     (the INSTALLED base kit) fail this set with 35 missing + 3
#     stale-present; the p74q bytes with 53 + 4 -- the stale-image
#     refusal, proven at generation time, banked with this leg.
# The overlay keeps the 2-FILE form (the p74q precedent): the DELTA
# gate names exactly the detector + the shadow and the inherited
# hard-gate stays at SEVEN files (the adapter + the 6 other kit
# files byte-unchanged p74r -> pin, re-proven in-image on 7 md5s).
# NEW at r419: the rig-side PRE-BUILD PROBE -- the FULL in-image
# assert (all 24 markers, sections 1-6: the byte law, the census,
# the ordering laws, py_compile, the import smoke, the publish +
# shadow route proofs, the r418 handshake) runs on the p74r base
# with the staged overlay bind-mounted read-only BEFORE the image
# build (the r418 proof pattern, made standing -- section 6's first
# execution is the probe's, never the docker build's); the build
# gates on its ok-marker (the tarball + the build-runner md5s), and
# every ship DELETES the marker
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11). Then probe + build in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r419_ship_p74s.sh
#   ssh rig: nohup setsid bash /root/build/r419_probe_p74s.sh \
#     > /root/build/p74s_r419_probe.log 2>&1 &
#   ssh rig: (after the probe prints R419_PROBE_OK) nohup setsid \
#     bash /root/build/r419_build_p74s.sh \
#     > /root/build/p74s_r419_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r419
R419_SHA=0646e7066dceae57a1454660de5d1b714f6371eb
P74R_SHA=166e69b8f10557c14e3796fff67d6f8352dff0e8
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
KITF_TS=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup
NEW_AD_MD5=1c4ae5e92f6179db074c93952d89a869   # the kit adapter (UNCHANGED, the p74r bytes, 5431 lines)
NEW_DE_MD5=563832177444610436af5d15639ed46c   # the r418 kit detector (0646e70, 220 lines)
NEW_TS_MD5=6c4dd9f4372b895a8bfa7811b3ab9619   # the r418 kit shadow (0646e70, 191 lines)

echo "== r419 P7.7b r418-kit ship (the 2-file lmcint kit delta [the detector + the r43 transfer shadow] + the build runner + the PRE-BUILD probe runner; the serve build UNCHANGED, verified in place)"
# content-pin, never HEAD-pin (the r300 law); the five shipped files
# TRACKED-COMMITTED-CLEAN: ls-files first (git diff --quiet is
# vacuous for an untracked path -- the existence-only gate class),
# then HEAD (a staged-but-uncommitted tool must refuse), then the pin
for f in "$KITF_DE" "$KITF_TS" tools/ar/r419_ship_p74s.sh \
         tools/ar/r419_build_p74s.sh tools/ar/r419_probe_p74s.sh; do
  [ -f "$REPO/$f" ] || { echo "R419_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R419_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R419_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
for f in "$KITF_DE" "$KITF_TS"; do
  git -C "$REPO" diff --quiet "$R419_SHA" -- "$f" \
    || { echo "R419_SHIP_REFUSED ($f differs from the content commit $R419_SHA)"; exit 1; }
done
# the 2-file overlay law, hard-gated: the vllm_gaudi delta from the
# p74r content commit to the pin names EXACTLY the kit detector + the
# r43 transfer shadow (the adapter + the 6 other kit files are the
# inherited set -- byte-unchanged, re-proven in-image on 7 md5s)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74R_SHA" "$R419_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "2" ] \
  || { echo "R419_SHIP_REFUSED (the p74r->pin vllm_gaudi delta names $DELTA_N files, expected exactly 2)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74R_SHA" "$R419_SHA" -- vllm_gaudi/ | sort | tr '\n' ' ')
[ "$DELTA_F" = "$KITF_DE $KITF_TS " ] \
  || { echo "R419_SHIP_REFUSED (the delta files are '$DELTA_F', expected exactly '$KITF_DE $KITF_TS ')"; exit 1; }
git -C "$REPO" diff --quiet "$P74R_SHA" "$R419_SHA" -- \
  vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \
  vllm_gaudi/xpu/patches/lmcint/__init__.py \
  vllm_gaudi/xpu/patches/lmcint/utils.py \
  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \
  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \
  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \
  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \
  || { echo "R419_SHIP_REFUSED (an inherited kit file drifted p74r->pin -- the overlay is 2 files)"; exit 1; }
echo "R419_DELTA_OK (p74r $P74R_SHA -> pin $R419_SHA: exactly 2 vllm_gaudi files, the kit detector + the r43 transfer shadow -- the adapter + the 6 other kit files byte-unchanged, the shadow now an overlay file)"

# the pinned kit must really carry the CONVERGED repair set (r389 +
# r390 inherited + r393 + r396 inherited + r398 inherited + r400
# inherited + r402 inherited + r405 inherited + r407 inherited +
# r410 inherited + the r412 ninth-defect fix inherited + THE NEW
# r418 tenth-defect fix): every instrument byte-form at its expected
# count + the p74j-era AND p74k-era AND p74l-era AND p74m-era AND
# p74n-era AND p74o-era adapter forms AND the p74p-era + p74q-era +
# p74r-era detector forms AND the convicted p74r shadow line PROVEN
# GONE (byte-form keys, the r363b law -- the same set the build's
# in-image assert re-proves on the installed bytes; the set was
# DERIVED against the ACTUAL 0646e70 bytes and proven against BOTH
# prior generations: every r418 form absent from the p74r-era and
# p74q-era bytes, every stale form present in the era it
# discriminates)
PIN_AD=$(git -C "$REPO" show "$R419_SHA:$KITF_AD")
PIN_DE=$(git -C "$REPO" show "$R419_SHA:$KITF_DE")
PIN_TS=$(git -C "$REPO" show "$R419_SHA:$KITF_TS")
needA() {  # needA <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_AD" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R419_SHIP_REFUSED (pinned adapter form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
needD() {  # needD <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_DE" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R419_SHIP_REFUSED (pinned detector form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
needS() {  # needS <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_TS" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R419_SHIP_REFUSED (pinned shadow form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
GONEA() {  # GONEA <form> <label>
  local n
  n=$(printf '%s' "$PIN_AD" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R419_SHIP_REFUSED (stale adapter form present: $2 count=$n -- '$1')"; exit 1; }
}
GONED() {  # GONED <form> <label>
  local n
  n=$(printf '%s' "$PIN_DE" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R419_SHIP_REFUSED (stale detector form present: $2 count=$n -- '$1')"; exit 1; }
}
GONES() {  # GONES <form> <label>
  local n
  n=$(printf '%s' "$PIN_TS" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R419_SHIP_REFUSED (stale shadow form present: $2 count=$n -- '$1')"; exit 1; }
}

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
# refusals below add the p74q + p74r eras)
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

# the detector needle block -- the r419 derivation output (the r397
# law: the r413 pin block RE-DERIVED against the actual 0646e706
# bytes + proven against the p74r AND p74q generations; byte-identical to
# the build tool's block, the tool-pair consistency law)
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
needD 1 "the register-time recovery proved otherwise," "the r412 honest-correction tail"
needD 1 "NH at dim 2 (the view" "the r412 header dim-2 line"
needD 1 "NH at dim 1 (the" "the r412 header dim-1 line"
needD 1 "dim-1 form back with a metadata-only permute" "the r412 header canonicalization line"
needD 1 "residual reshape canonicalization only ever sees contiguous" "the r412 header residual-reshape law"
needD 1 "_nh2 keeps the r410 triple" "the r412 nh2-keeps-triple law"
needD 1 "A contiguous dim-1 form satisfies BOTH flags; _nh2" "the r412 order law line"
# the detector forms newly pinned at r419, carried class (the registry's shared
# object -- present in every generation, proven new==old==n)
needD 1 "import lmcache.lmcache_native as lmcache_native" "the lmcache_native import (the registry's shared object)"
# the NEW r418 detector forms (the tenth-defect fix -- proven new=expected/old=0 by this derivation)
needD 1 "the pointer. r412 correction: this note originally" "the r418 rewrap of the r412 correction note"
needD 1 "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS." "the r418 tenth-defect comment head"
needD 1 "xpu_connectors.py:130) and hands THAT to" "the r418 connector-cite line"
needD 1 "multi_layer_kv_transfer -- the live form is always ptrs (the r394i" "the r418 live-form law line"
needD 1 "_REG_ATTR = \"_arc_pool_page_views\"" "the r418 registry attr"
needD 1 "def _arc_pool_registry():" "the r418 registry getter def"
needD 1 "reg = getattr(lmcache_native, _REG_ATTR, None)" "the r418 registry read"
needD 1 "setattr(lmcache_native, _REG_ATTR, reg)" "the r418 registry create"
needD 1 "def _arc_publish_pool_views(kv_caches, bs):" "the r418 publish function def"
needD 1 "page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))" "the r418 page-view reshape"
needD 1 "arc r418: the page-view reshape COPIED (data_ptr " "the r418 copy refusal head"
needD 1 "publish a third buffer to the transfer registry" "the r418 copy refusal tail"
needD 1 "reg[int(x.data_ptr())] = page" "the r418 registry write"
needD 2 "_arc_publish_pool_views(kv_caches, bs)" "the r418 publish def + call"
needD 1 "arc r418: publish the certified views -- the" "the r418 publish comment"
needD 1 "(r418 correction: that holds ONLY for the" "the r418 correction note head"
# the stale-kit refusals: the p74p-era + p74q-era forms PROVEN GONE (carried) + the NEW
# p74r-era form (the line the r418 rewrap retired -- present in the installed p74r bytes)
GONED "t.is_contiguous() and int(t.shape[0]) >= 16" "the p74p contiguity gate (the r409b GUARD-IN conviction)"
GONED "contiguous zero-copy 5-D view" "the p74p header contiguity-only line"
GONED "canonicalizes via reshape (contiguous => view)." "the p74p header canonicalize tail"
GONED "TWO=2 HS={int(t.shape[4])})\"," "the p74p one-line announce tail (no strided=)"
GONED "int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs" "the r410 pair-row stride triple"
GONED "r410 strided class always arrives with NH already at dim 2, so the" "the r410 header no-canonicalize line"
GONED "the r396 silent-copy law cannot fire here." "the r410 silent-copy-law tail"
GONED "any pitch. (r412 correction: this note originally" "the p74r r412 note head (the line the r418 rewrap retired)"
GONED "(r412 correction: this note originally" "the r412 honest-correction note head (the p74r line form, rewrapped at r418)"
# the NEW shadow needle class (the shadow had no prior needles -- md5-only): the r43 contract
# forms carried + the r418 forms proven new=expected/old=0
needS 1 "arc r43 (2026-10-29): TWO_HS interleaved-pool branch for the torch-baseline" "the r43 header"
needS 1 "Source-override kit file (p41b exec_module pattern); the installed" "the r43 source-override law"
needS 1 "_TWO_HS = int(EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)" "the TWO_HS format pin"
needS 1 "_H2D = int(TransferDirection.H2D)" "the H2D direction pin"
needS 1 "if fmt != _TWO_HS or block_size <= 0:" "the format pass-through guard"
needS 1 "layer_shape = (num_blocks, block_size, 2, hidden_size)" "the layer shape derivation"
needS 1 "block_indices = valid_slots // block_size" "the block index derivation"
needS 1 "block_offsets = valid_slots % block_size" "the block offset derivation"
needS 1 "h2d = int(direction) == _H2D" "the h2d flag"
needS 1 "\"[r43xfer] TWO_HS interleaved branch live: \"" "the presence announce"
needS 1 "paged = key_value_ptrs[layer_id]" "the list-form branch"
needS 1 "src = key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1)" "the store source view"
needS 1 "paged[block_indices, block_offsets, :, :] = src.to(paged_memory_device, non_blocking=False)" "the h2d store index"
needS 1 "gathered = paged[block_indices, block_offsets, :, :].to(kv_device, non_blocking=False)" "the d2h load index"
needS 1 "key_value[:, layer_id, valid_mask_kv, :] = gathered.transpose(0, 1)" "the load writeback"
needS 1 "_ORIG = mod.multi_layer_kv_transfer" "the orig capture"
needS 1 "_TENSOR_FROM_PTR = mod._tensor_from_ptr" "the from-ptr install capture"
needS 1 "global _ORIG, _TENSOR_FROM_PTR" "the install global decl (the second hand-authored r418 candidate this run reclassified: the OLD shadow's _install already declared it)"
needS 1 "mod.multi_layer_kv_transfer = _arc_multi_layer_kv_transfer" "the install hook"
needS 1 "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The" "the r418 tenth-defect comment head"
needS 1 "uint64 pointer tensor at register time (xpu_connectors.py:130) and passes" "the r418 connector-cite line"
needS 1 "import lmcache.lmcache_native as lmcache_native" "the r418 lmcache_native import"
needS 1 "_TENSOR_FROM_PTR = None" "the r418 from-ptr capture slot"
needS 1 "_UNREGISTERED_WARNED = False" "the r418 unregistered flag"
needS 1 "_REG_ATTR = \"_arc_pool_page_views\"" "the r418 registry attr"
needS 1 "def _arc_pool_registry():" "the r418 registry getter def"
needS 1 "reg = getattr(lmcache_native, _REG_ATTR, None)" "the r418 registry read"
needS 1 "setattr(lmcache_native, _REG_ATTR, reg)" "the r418 registry create"
needS 1 "def _arc_page_view(ptr, layer_shape, dtype, device):" "the r418 page-view function def"
needS 1 "global _UNREGISTERED_WARNED" "the r418 unregistered global decl"
needS 1 "page = _arc_pool_registry().get(ptr)" "the r418 registry lookup"
needS 1 "\"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback \"" "the r418 fallback announce"
needS 1 "return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)" "the r418 fallback return"
needS 1 "if tuple(page.shape) != tuple(layer_shape):" "the r418 shape guard"
needS 1 "\"arc r418: the registered page view \"" "the r418 refusal head"
needS 1 "\"refusing the transfer\"" "the r418 refusal tail"
needS 1 "arc r418: the registered stride-true view, never the" "the r418 certified-view comment"
needS 1 "paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)" "the r418 page-view consumption"
# the tenth-defect refusal: the convicted stride-blind from-ptr reconstruction (present in the
# installed p74r shadow, absent from the overlay)
GONES "paged = _TENSOR_FROM_PTR(ptr, layer_shape, key_value.dtype, paged_memory_device)" "the p74r stride-blind from-ptr reconstruction (the tenth defect)"


echo "R419_PIN_KIT_OK (pinned kit carries the CONVERGED set: r389 walk + r390 third class + r393 itemsize + r396 per-attention-group + r398 mamba pool-view + r400 block-outermost stride + r402 per-layer seed-sizing + r405 load-path byte-view + r407 load-side seed-expectation + r410 FA2-pool view + fail-loud refusal + detector pair-row guard + the r412 ninth-defect fix + THE r418 tenth-defect fix -- 312 forms at expected counts [201 adapter incl. the fall-through count law + 47 detector: 31 carried + 16 NEW r418 + 38 shadow: 19 carried r43 + 19 NEW r418], the 26 stale forms GONE [16 carried adapter: 3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era; 9 detector: 4 p74p-era carried + 3 p74q-era + 2 NEW p74r-era; 1 shadow: the convicted stride-blind from-ptr line])"

# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R419_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R419_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R419_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"



TARBALL="$DST/p74s_delta_r419.tar"
LOCAL_TB=$(mktemp -d)/p74s_delta_r419.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R419_SHA" -- "$KITF_DE" "$KITF_TS"
NFILES=$(git -C "$REPO" archive --format=tar "$R419_SHA" -- "$KITF_DE" "$KITF_TS" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "2" ] \
  || { echo "R419_SHIP_REFUSED (archive carries $NFILES files, expected 2)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
# every ship INVALIDATES the probe ok-marker: the build re-requires a
# probe pass on THIS shipped set (a re-generated assert over a
# byte-identical tarball must never ride an earlier probe's pass)
ssh "$RIG" "mkdir -p $DST && rm -f $DST/p74s_probe_ok" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74s_delta_r419.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r419_build_p74s.sh" "$RIG:/root/build/r419_build_p74s.sh"
scp -q "$REPO/tools/ar/r419_probe_p74s.sh" "$RIG:/root/build/r419_probe_p74s.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R419_SHIP_MD5_MISMATCH p74s_delta_r419.tar rig=$R local=$TMD5"; exit 1; }
echo "R419_SHIP_MD5_OK p74s_delta_r419.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74s_delta_r419.tar" ] \
  || { echo "R419_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74s_delta_r419.tar'"; exit 1; }
L=$(md5sum "$REPO/tools/ar/r419_build_p74s.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r419_build_p74s.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] \
  || { echo "R419_SHIP_MD5_MISMATCH r419_build_p74s.sh rig=$R local=$L"; exit 1; }
echo "R419_BUILD_MD5 $L (the rig-side build runner)"
P=$(md5sum "$REPO/tools/ar/r419_probe_p74s.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r419_probe_p74s.sh | cut -d' ' -f1" < /dev/null)
[ "$P" = "$R" ] \
  || { echo "R419_SHIP_MD5_MISMATCH r419_probe_p74s.sh rig=$R local=$P"; exit 1; }
echo "R419_PROBE_MD5 $P (the rig-side pre-build probe runner)"
echo "R419_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung)"
echo "R419_AD_MD5 $NEW_AD_MD5 (the kit adapter at the content pin -- the p74r bytes, UNCHANGED)"
echo "R419_DE_MD5 $NEW_DE_MD5 (the r418 kit detector at the content pin)"
echo "R419_TS_MD5 $NEW_TS_MD5 (the r418 kit shadow at the content pin)"
echo "R419_SHIPPED $DST (2 files, tar md5 $TMD5)"
echo "R419_NEXT: the PRE-BUILD PROBE in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r419_probe_p74s.sh \\"
echo "    > /root/build/p74s_r419_probe.log 2>&1 &"
echo "  (poll for R419_PROBE_OK; the probe runs the byte-identical assert on the p74r base + the read-only overlay: --network none, no GPU, no engine boot)"
echo "  then the BUILD in a SEPARATE ssh call: nohup setsid bash /root/build/r419_build_p74s.sh > /root/build/p74s_r419_build.log 2>&1 & (poll for R419_DONE)"
echo "  then the r420 qwen4 re-leg on THIS image (a separate leg: the regenerated FM overlay -- the new detector pin, the readback through the REGISTERED view -- + the derived runner: the churn cell, the score-level identity contract, the MTP acceptance discriminator, the EXTHR pattern fix, the UNREGISTERED-fallback ABSENCE gate), then the frozen-snapshot compare, then the per-lane LMC matrix (the MX menu), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg."
echo "R419_DONE_SHIP"
