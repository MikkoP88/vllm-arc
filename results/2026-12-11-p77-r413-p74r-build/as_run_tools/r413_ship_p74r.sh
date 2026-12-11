#!/bin/bash
# r413_ship_p74r.sh -- ship the P7.7b R412-KIT image delta to the rig:
# vllm-arc:v0.30.0-b70-p74r = p74q + the 1-FILE lmcint kit overlay (the
# detector) of the 166e69b8f10557c14e3796fff67d6f8352dff0e8 content
# commit (PR #398, the r412 ninth-defect fix -- the ONLY vllm_gaudi bytes
# that differ from the p74q content commit 5b724a4fdef6):
#   - r412 THE NINTH-DEFECT FIX (located live by the r394g re-leg on
#     p74q: the register-time stock recovery (initialize_kvcaches_ptr
#     -> attempt_permute_to_contiguous_view, gpu_connectors.py:137-145)
#     re-sorts the kit's strided 5-D views BEFORE discover() ever sees
#     them -- the size-1 head axis of the r410 unflatten+permute view
#     carries the torch-2.13 natural stride bs*row (589,824), EXCEEDING
#     the token stride (512), so the descending stride sort moves the
#     singleton NH dim-2 -> dim-1: discover receives (301, 1, 1152, 2,
#     256) strides (6893568, 589824, 512, 256, 1), the r410 guard's
#     dim-1 token-stride pin rejects the recovered form, stock
#     discovery returns None -> ValueError detection.py:68 -> the first
#     attn store dies inside the kit's lagged-store wrapper -> the
#     two-traceback pattern -> ZERO attn-tier external stores -> zero
#     loads, ALL SIX LMC-path FAILs ONE root cause): the guard accepts
#     BOTH singleton-NH positions (_nh2 the r410 triple EXACTLY; _nh1
#     the stock-recovered form -- token stride at dim 2, NH singleton
#     at dim 1) with a METADATA-ONLY permute(0, 2, 1, 3, 4)
#     canonicalization back (data_ptr preserved, view-proven; the r396
#     silent-copy law forbids reshape on the strided class), stock
#     get_num_blocks/get_block_size reading 301/1152 through the format
#     spec on the RETURNED canonical structure (the un-canonicalized
#     counterfactual reads block_size 1 -- a proven wrong-answer
#     control), the [r43kvfmt] announce gaining the form=dim2 /
#     form=dim1rec tail (the r394h re-leg presence gate).
#     Construction-proven GREEN (R412_VERDICT:
#     tools/ar/r412_strideproof.py, 25/25 PASS on the p74q image's own
#     environment, as-run in a transient CPU container). Kit: the
#     detector 113 -> 155 lines (md5 bc109e47 -> ed68d379); the adapter
#     BYTE-UNCHANGED (md5 1c4ae5e9, the p74q bytes). Bank
#     results/2026-12-11-p77-r412-strideproof/, PR #398. A re-leg on
#     p74q reproduces the convicted crash (the r394g leg banked the
#     r410 bytes raising the LIVE ValueError replay).
#   - The needle set DERIVED NOT ASSERTED (the r397 law):
#     tools/ar/r413_derive_needles.py re-derived the r411 236-pin set
#     against BOTH detector generations and the actual 166e69b bytes:
#     201 adapter needles CARRIED at identical counts (the file
#     byte-identical, proven), 12 detector needles carried, 3 stale ->
#     the NEW p74q-era GONED refusal set (the r410 pair-row triple +
#     the convicted no-canonicalize header line + the silent-copy-law
#     tail), 19 NEW r412 forms each PROVEN new=expected/old=0 (the
#     derivation CAUGHT three bad hand-authored candidates at
#     generation time -- two already in the p74q bytes, one crossing a
#     newline -- exactly the r411 derive-defect class). A p74q-bytes
#     tarball fails this set: 19 missing + 3 stale-present; the p74p
#     bytes fail worse (31 + 4 detector, 32 adapter) -- the
#     stale-image refusal, proven at generation time, banked with the
#     leg.
#   - The overlay returns to the 1-FILE form (the p74j-through-p74p
#     convention; p74q was the 2-file exception): the DELTA gate names
#     exactly the detector and the inherited hard-gate widens to EIGHT
#     files (the adapter joins the inherited set -- byte-unchanged
#     p74q -> pin, re-proven in-image by the 8-md5 assert).
#   - The in-image assert set grows the R412_ORDER chains (the
#     detector: the r410 comment before the stride read before the
#     r412 ninth-defect comment before the _nh2 flag before the _nh1
#     flag before the disjunction gate before the metadata-only
#     canonicalization before the bs resolve before the announce --
#     the strided= tail before the form= tail, the form= LAST) + the
#     DETECTOR_OK extension (the _nh1 flag + the form= tail live in
#     the installed override source, the r410 pair-row triple GONE --
#     the ninth-defect crash class).
# Provenance/laws: the overlay follows the r300 staged-delta pattern (a
# CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a certificate
# (law 11). Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r413_ship_p74r.sh
#   ssh rig: nohup setsid bash /root/build/r413_build_p74r.sh \
#     > /root/build/p74r_r413_build.log 2>&1 &
#   ssh rig: (after the build prints R413_DONE) the r394h re-leg
#     launch (a separate leg).
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r413
R412_SHA=166e69b8f10557c14e3796fff67d6f8352dff0e8
P74Q_SHA=5b724a4fdef693300955621df4530ac93311d148
P74P_SHA=c95a9744eddb61184c7d3530bd8e1e24491ee8a5
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup
NEW_AD_MD5=1c4ae5e92f6179db074c93952d89a869   # the kit adapter (UNCHANGED, the p74q bytes, 5431 lines)
NEW_DE_MD5=ed68d3793e481417bd5cfd8977b88169   # the r412 kit detector (166e69b, 155 lines)

echo "== r413 P7.7b r412-kit ship (the 1-file lmcint detector delta + the build runner; the serve build UNCHANGED, verified in place)"
# content-pin, never HEAD-pin (the r300 law)
for f in "$KITF_DE" tools/ar/r413_ship_p74r.sh tools/ar/r413_build_p74r.sh; do
  [ -f "$REPO/$f" ] || { echo "R413_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R413_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the overlay file must match the content pin EXACTLY (byte law)
git -C "$REPO" diff --quiet "$R412_SHA" -- "$KITF_DE" \
  || { echo "R413_SHIP_REFUSED ($KITF_DE differs from the content commit $R412_SHA)"; exit 1; }
# the 1-file overlay law, hard-gated: the vllm_gaudi delta from the
# p74q content commit to the pin names EXACTLY the kit detector (the
# adapter joins the inherited set -- byte-unchanged, the inherited-bytes
# half the build re-proves in-image on EIGHT md5s)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74Q_SHA" "$R412_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "1" ] \
  || { echo "R413_SHIP_REFUSED (the p74q->pin vllm_gaudi delta names $DELTA_N files, expected exactly 1)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74Q_SHA" "$R412_SHA" -- vllm_gaudi/ | sort | tr '\n' ' ')
[ "$DELTA_F" = "$KITF_DE " ] \
  || { echo "R413_SHIP_REFUSED (the delta file is '$DELTA_F', expected exactly '$KITF_DE ')"; exit 1; }
git -C "$REPO" diff --quiet "$P74Q_SHA" "$R412_SHA" -- \
  vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \
  vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \
  vllm_gaudi/xpu/patches/lmcint/__init__.py \
  vllm_gaudi/xpu/patches/lmcint/utils.py \
  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \
  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \
  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \
  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \
  || { echo "R413_SHIP_REFUSED (an inherited kit file drifted p74q->pin -- the overlay is 1 file)"; exit 1; }
echo "R413_DELTA_OK (p74q $P74Q_SHA -> pin $R412_SHA: exactly 1 vllm_gaudi file, the kit detector -- the adapter + the 7 other kit files byte-unchanged, the adapter now an inherited file)"

# the pinned kit must really carry the CONVERGED repair set (r389 +
# r390 inherited + r393 + r396 inherited + r398 inherited + r400
# inherited + r402 inherited + r405 inherited + r407 inherited +
# r410 inherited + THE NEW r412 ninth-defect fix): every instrument
# byte-form at its expected count + the p74j-era AND p74k-era AND
# p74l-era AND p74m-era AND p74n-era AND p74o-era adapter forms AND
# the p74p-era + p74q-era detector forms PROVEN GONE (byte-form keys,
# the r363b law -- the same set the build's in-image assert re-proves
# on the installed bytes; the set was DERIVED against the ACTUAL
# 166e69b bytes and proven against BOTH prior generations: every r412
# form absent from the p74q-era and p74p-era bytes, every stale form
# present in the era it discriminates)
PIN_AD=$(git -C "$REPO" show "$R412_SHA:$KITF_AD")
PIN_DE=$(git -C "$REPO" show "$R412_SHA:$KITF_DE")
needA() {  # needA <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_AD" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R413_SHIP_REFUSED (pinned adapter form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
needD() {  # needD <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_DE" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R413_SHIP_REFUSED (pinned detector form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
GONEA() {  # GONEA <form> <label>
  local n
  n=$(printf '%s' "$PIN_AD" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R413_SHIP_REFUSED (stale adapter form present: $2 count=$n -- '$1')"; exit 1; }
}
GONED() {  # GONED <form> <label>
  local n
  n=$(printf '%s' "$PIN_DE" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R413_SHIP_REFUSED (stale detector form present: $2 count=$n -- '$1')"; exit 1; }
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
echo "R413_PIN_KIT_OK (pinned kit carries the CONVERGED set: r389 walk + r390 third class + r393 itemsize + r396 per-attention-group + r398 mamba pool-view + r400 block-outermost stride + r402 per-layer seed-sizing + r405 load-path byte-view + r407 load-side seed-expectation + r410 FA2-pool view + fail-loud refusal + detector pair-row guard + THE r412 ninth-defect fix -- 232 forms at expected counts [201 adapter incl. the fall-through count law + 31 detector: 12 carried r410 + 19 NEW r412], the 23 stale forms GONE [16 carried adapter: 3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era; 7 detector: 4 p74p-era carried + 3 NEW p74q-era])"

# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R413_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R413_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R413_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

TARBALL="$DST/p74r_delta_r413.tar"
LOCAL_TB=$(mktemp -d)/p74r_delta_r413.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R412_SHA" -- "$KITF_DE"
NFILES=$(git -C "$REPO" archive --format=tar "$R412_SHA" -- "$KITF_DE" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R413_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74r_delta_r413.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r413_build_p74r.sh" "$RIG:/root/build/r413_build_p74r.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R413_SHIP_MD5_MISMATCH p74r_delta_r413.tar rig=$R local=$TMD5"; exit 1; }
echo "R413_SHIP_MD5_OK p74r_delta_r413.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74r_delta_r413.tar" ] \
  || { echo "R413_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74r_delta_r413.tar'"; exit 1; }
L=$(md5sum "$REPO/tools/ar/r413_build_p74r.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r413_build_p74r.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] \
  || { echo "R413_SHIP_MD5_MISMATCH r413_build_p74r.sh rig=$R local=$L"; exit 1; }
echo "R413_SHIP_MD5_OK tools/ar/r413_build_p74r.sh $L"
echo "R413_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R413_BUILD_MD5 $L (the rig-side build runner)"
echo "R413_AD_MD5 $NEW_AD_MD5 (the kit adapter at the $R412_SHA content commit -- the p74q bytes, UNCHANGED)"
echo "R413_DE_MD5 $NEW_DE_MD5 (the r412 kit detector at the $R412_SHA content commit)"
echo "R413_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R413_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r413_build_p74r.sh \\"
echo "    > /root/build/p74r_r413_build.log 2>&1 &"
echo "  then poll /root/build/p74r_r413_build.log for R413_DONE; then the"
echo "  r394h re-leg runner (a separate leg: the churn cell + THE LOAD"
echo "  with the score-level identity contract [pass-2 compared against"
echo "  pass-1's own content class with the known-answer check as"
echo "  secondary evidence, per the r409b greedy-divergence finding] +"
echo "  the [r43kvfmt] strided=True form=dim1rec + [r43xfer] presence"
echo "  gates + the FM2/FM3 store/load byte-fidelity probe at the shadow"
echo "  seam + the LMC-off control cell per the 2026-12-10 compare-test"
echo "  law), then the per-lane LMC matrix (the MX menu), then the dense"
echo "  qwen3.8 churn-cell load proof, then the NEW gemma LMC leg."
