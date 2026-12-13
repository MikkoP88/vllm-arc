#!/bin/bash
# r422_ship_p74t.sh -- ship the P7.7 r421-fix image delta to the rig:
# vllm-arc:v0.30.0-b70-p74t = p74s + the 3-FILE overlay (the r421
# adapter + the NEW sched_kv_config_handoff wheel hook + the platform
# _WHEEL_HOOKS entry) of the fad813da content commit (PR #408, the
# r421 wrong-slot-plan fix -- the ONLY vllm_gaudi bytes that differ
# from the p74s content commit 0646e706):
#   - r421 THE WRONG-SLOT-PLAN FIX (convicted on the REAL scheduler
#     offline, tools/ar/r421_derive_oracle.py + the r422 handoff proof,
#     64/64): upstream v0.30.0's generate_scheduler_kv_cache_config
#     deep-copies the worker KVCacheConfig and FLATTENS every
#     UniformTypeKVCacheSpecs wrapper group to its FIRST per-layer
#     spec -- on qwen4 the group-5 wrapper over the 22 per-layer
#     attention specs has the 11 compressed idx MLAAttentionSpec
#     members first, so the scheduler config carries group 5 as a
#     bare idx spec, the adapter's scheduler-role walk takes the
#     plain-idx arm, _fa_group_idx stays at its MAMBA group-0
#     initializer and the slot formula reads the WRONG TABLE: 174 of
#     368 attention events per rank on the request's GDN rows, 194 on
#     the null block 0, NOT ONE on a block the request holds (the
#     r420 p2-SALAD + 0-of-1536 MTP acceptance over a byte-true
#     seam -- the plan wrong, the transfer faithful).
#   - THE FIX: the NEW wheel hook sched_kv_config_handoff wraps
#     generate_scheduler_kv_cache_config on vllm.v1.engine.core, lets
#     the upstream flatten STAND and attaches the ORIGINAL unflattened
#     worker config as arc_worker_kv_cache_config (NOT a backport of
#     43c1db8c, first released v0.35.0); one _WHEEL_HOOKS entry in
#     platform.py; the adapter's scheduler-role walk reads the handoff
#     and FAILS LOUD at boot on the unhooked flatten -- all 368 events
#     onto the request's REAL fa-group rows.
#   - Kit: the adapter 5431 -> 5514 lines (md5 1c4ae5e9 -> 49f4d10b);
#     the NEW hook 99 lines (md5 83b4baa1); the platform +1 entry
#     (md5 c92d5dc2 -> 6dc9ad4b). Bank results/2026-12-12-p77-r421-
#     sched-slotplan/, PR #408; the offline proof tools/ar/
#     r422_handoffproof_p74s.py 47/47.
# This ship re-proves the overlay set per the r397 law (DERIVED, never
# asserted): tools/ar/r422_derive_needles.py re-derived the r419
# 312-pin block against the actual fad813da bytes + the r421 fix:
#     410 pins = 383 positive [adapter 237: 201 carried byte-exact +
#     19 NEW r421 + 17 coverage-remainder; hook 37: 26 curated + 11
#     surface-remainder; platform 24: the 11-entry _WHEEL_HOOKS AST
#     census incl. the r421 entry + 13 installer-route forms; detector
#     47; shadow 38] + 27 stale GONE [adapter 17: the 16 r419-era + the
#     retired p74s FLATTENED-config walk loop; detector 9; shadow 1];
#     THE TWO-READER LAW new at r422: grep -cF counts MATCHING LINES,
#     str.count counts OCCURRENCES, every pin carries both numbers and
#     this set has 0 divergences; the stale-image refusal MECHANICAL
#     and two-sided on every old era (p74q 120 missing + 5 stale,
#     p74r 102 + 4, p74s 67 + 1 -- the retired walk loop).
# The overlay keeps the 3-FILE form: the DELTA gate names exactly the
# adapter + the hook + the platform and the inherited hard-gate
# widens to EIGHT files (the detector + the shadow leave the overlay
# -- they ARE the p74s kit bytes now -- re-proven in-image on 8 md5s).
# The PRE-BUILD PROBE is standing (the r419 pattern): the FULL
# in-image assert (all 32 markers) runs on the p74s base with the
# staged overlay bind-mounted read-only BEFORE the image build; the
# build gates on its ok-marker; every ship DELETES the marker.
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11). Then probe + build in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r422_ship_p74t.sh
#   ssh rig: nohup setsid bash /root/build/r422_probe_p74t.sh \
#     > /root/build/p74t_r422_probe.log 2>&1 &
#   ssh rig: (after the probe prints R422_PROBE_OK) nohup setsid \
#     bash /root/build/r422_build_p74t.sh \
#     > /root/build/p74t_r422_build.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r422
R422_SHA=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
P74S_SHA=0646e7066dceae57a1454660de5d1b714f6371eb
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_HK=vllm_gaudi/xpu/patches/sched_kv_config_handoff.py
KITF_PF=vllm_gaudi/xpu/platform.py
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
KITF_TS=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup
NEW_AD_MD5=49f4d10b7920539151493044fbaab328   # the r421 kit adapter (fad813da, 5514 lines)
NEW_HK_MD5=83b4baa183958a4e44618fa0e3c0a062   # the NEW r421 wheel hook (fad813da, 99 lines)
NEW_PF_MD5=6dc9ad4bab035cc5955ba2454011070e   # the r421 platform (+1 _WHEEL_HOOKS entry)
NEW_DE_MD5=563832177444610436af5d15639ed46c   # the r418 kit detector (INHERITED, the p74s bytes)
NEW_TS_MD5=6c4dd9f4372b895a8bfa7811b3ab9619   # the r418 kit shadow (INHERITED, the p74s bytes)

echo "== r422 P7.7 r421-fix ship (the 3-file overlay [the r421 adapter + the NEW sched_kv_config_handoff wheel hook + the platform _WHEEL_HOOKS entry] + the build runner + the PRE-BUILD probe runner; the serve build UNCHANGED, verified in place)"
# content-pin, never HEAD-pin (the r300 law); the six shipped files
# TRACKED-COMMITTED-CLEAN: ls-files first (git diff --quiet is
# vacuous for an untracked path -- the existence-only gate class),
# then HEAD (a staged-but-uncommitted tool must refuse), then the pin
for f in "$KITF_AD" "$KITF_HK" "$KITF_PF" tools/ar/r422_ship_p74t.sh \
         tools/ar/r422_build_p74t.sh tools/ar/r422_probe_p74t.sh; do
  [ -f "$REPO/$f" ] || { echo "R422_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R422_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R422_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
for f in "$KITF_AD" "$KITF_HK" "$KITF_PF"; do
  git -C "$REPO" diff --quiet "$R422_SHA" -- "$f" \
    || { echo "R422_SHIP_REFUSED ($f differs from the content commit $R422_SHA)"; exit 1; }
done
# the 3-file overlay law, hard-gated: the vllm_gaudi delta from the
# p74s content commit to the pin names EXACTLY the r421 adapter + the
# NEW wheel hook + the platform entry (the detector + the shadow +
# the 6 other kit files are the inherited set -- byte-unchanged,
# re-proven in-image on 8 md5s)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74S_SHA" "$R422_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "3" ] \
  || { echo "R422_SHIP_REFUSED (the p74s->pin vllm_gaudi delta names $DELTA_N files, expected exactly 3)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74S_SHA" "$R422_SHA" -- vllm_gaudi/ | sort | tr '\n' ' ')
[ "$DELTA_F" = "$KITF_AD $KITF_HK $KITF_PF " ] \
  || { echo "R422_SHIP_REFUSED (the delta files are '$DELTA_F', expected exactly '$KITF_AD $KITF_HK $KITF_PF ')"; exit 1; }
git -C "$REPO" diff --quiet "$P74S_SHA" "$R422_SHA" -- \
  vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py \
  vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \
  vllm_gaudi/xpu/patches/lmcint/__init__.py \
  vllm_gaudi/xpu/patches/lmcint/utils.py \
  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \
  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \
  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \
  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \
  || { echo "R422_SHIP_REFUSED (an inherited kit file drifted p74s->pin -- the overlay is 3 files)"; exit 1; }
echo "R422_DELTA_OK (p74s $P74S_SHA -> pin $R422_SHA: exactly 3 vllm_gaudi files, the r421 adapter + the NEW wheel hook + the platform entry -- the detector + the shadow + the 6 other kit files byte-unchanged, the detector + the shadow now inherited p74s bytes)"

# the pinned kit must really carry the CONVERGED repair set + THE R421
# WRONG-SLOT-PLAN FIX: every instrument byte-form at its expected
# count (THE TWO-READER LAW: this grep -cF block counts MATCHING
# LINES, the in-image assert's str.count counts OCCURRENCES -- the
# derivation records both numbers per pin, and the two agree on every
# pin of this set) + the r419-era AND the retired p74s FLATTENED-config
# walk loop adapter forms AND the p74p/p74q/p74r-era detector forms AND
# the convicted p74r shadow line PROVEN GONE (byte-form keys, the
# r363b law -- the same set the build's in-image assert re-proves on
# the installed bytes; the set was DERIVED against the ACTUAL
# fad813da bytes by tools/ar/r422_derive_needles.py, committed
# c2e4eb69: the -U0 hunks rebuild the new adapter byte-exact from the
# old, all 36 added code lines pinned, the 8 cross-file wiring laws
# verified, the stale-image refusal proven two-sided on p74q/p74r/p74s)
PIN_AD=$(git -C "$REPO" show "$R422_SHA:$KITF_AD")
PIN_HK=$(git -C "$REPO" show "$R422_SHA:$KITF_HK")
PIN_PF=$(git -C "$REPO" show "$R422_SHA:$KITF_PF")
PIN_DE=$(git -C "$REPO" show "$R422_SHA:$KITF_DE")
PIN_TS=$(git -C "$REPO" show "$R422_SHA:$KITF_TS")
needA() {  # needA <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_AD" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R422_SHIP_REFUSED (pinned adapter form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
needD() {  # needD <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_DE" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R422_SHIP_REFUSED (pinned detector form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
needS() {  # needS <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_TS" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R422_SHIP_REFUSED (pinned shadow form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
needH() {  # needH <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_HK" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R422_SHIP_REFUSED (pinned hook form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
needP() {  # needP <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_PF" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R422_SHIP_REFUSED (pinned platform form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
}
GONEA() {  # GONEA <form> <label>
  local n
  n=$(printf '%s' "$PIN_AD" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R422_SHIP_REFUSED (stale adapter form present: $2 count=$n -- '$1')"; exit 1; }
}
GONED() {  # GONED <form> <label>
  local n
  n=$(printf '%s' "$PIN_DE" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R422_SHIP_REFUSED (stale detector form present: $2 count=$n -- '$1')"; exit 1; }
}
GONES() {  # GONES <form> <label>
  local n
  n=$(printf '%s' "$PIN_TS" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R422_SHIP_REFUSED (stale shadow form present: $2 count=$n -- '$1')"; exit 1; }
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
# ---- the r421 delta (the r422 derivation output, the r397 law: derived,
# never asserted -- the r419 block RE-DERIVED against the actual fad813da
# bytes; THE TWO-READER LAW, new at r422: the ship's grep -cF counts
# MATCHING LINES and the in-image assert's str.count counts OCCURRENCES,
# so the derivation marries the two per pin -- the carried lines keep
# their r419 bytes, a count-moved line carries its derived count, the
# retired line is refused below): the scheduler-role walk reads the
# worker-config handoff + the fail-loud gate + the walk-source INFO line
needA 1 "_ARC_WORKER_CONFIG_ATTR = \"arc_worker_kv_cache_config\"" "the r421 handoff attribute constant (the same literal in the hook)"
needA 1 "_arc_walk_source = \"scheduler-config\"" "the r421 walk-source initializer (the no-handoff default)"
needA 1 "_walk_kv_cache_config = kv_cache_config" "the r421 walked-config initializer"
needA 1 "if role == KVConnectorRole.SCHEDULER and kv_cache_config is not None:" "the r421 scheduler-role handoff read gate"
needA 1 "_arc_handoff = getattr(" "the r421 handoff getattr head"
needA 1 "kv_cache_config, _ARC_WORKER_CONFIG_ATTR, None" "the r421 handoff getattr tail (the attribute + the None default)"
needA 1 "if _arc_handoff is not None:" "the r421 handoff-present gate"
needA 1 "_walk_kv_cache_config = _arc_handoff" "the r421 walked-config switch"
needA 1 "_arc_walk_source = \"handoff\"" "the r421 walk-source switch (the handoff announce value the live leg greps)"
needA 1 "for g_idx, group in enumerate(_walk_kv_cache_config.kv_cache_groups):" "the r421 walk loop over the WALKED config"
needA 1 "# failure mode). arc r421 RECORD CORRECTION: the old" "the r421 record-correction comment head"
needA 1 "\"arc r421: LMCache scheduler-role walk classified \"" "the r421 fail-loud ValueError head (the live leg ABSENCE needle)"
needA 1 "and not fa_group_ids" "the r421 fail-loud 'NO full-attention group' leg"
needA 1 "isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)" "the r421 fail-loud 'no wrapper group left' leg"
needA 1 "\"MAMBA group-0 slot plan (the r420 wrong-slot-plan \"" "the r421 fail-loud text names the convicted plan"
needA 1 "\"from patches/sched_kv_config_handoff.py) never \"" "the r421 fail-loud text cites the hook module (the cross-file law)"
needA 1 "\"defect). Fix the wheel hook; do not run this lane.\"" "the r421 fail-loud tail (the refuse-to-run sentence)"
needA 1 "\"LMCache scheduler walk source=%s (fa_gidx=%d \"" "the r421 walk-source INFO format head (the live leg PRESENCE needle)"
needA 1 "\"fa_gidxs=%s idx_layers=%d)\"," "the r421 walk-source INFO format tail"
# the r421 coverage remainder (added code lines no curated form
# reaches -- the stripped line itself, its count derived)
needA 27 "if (" "the r421 coverage remainder (adapter line 2273; the count law 26 -> 27)"
needA 4 "role == KVConnectorRole.SCHEDULER" "the r421 coverage remainder (adapter line 2274; the count law 1 -> 4)"
needA 1 "and idx_names" "the r421 coverage remainder (adapter line 2275)"
needA 1 "and not any(" "the r421 coverage remainder (adapter line 2277)"
needA 1 "for g in _walk_kv_cache_config.kv_cache_groups" "the r421 coverage remainder (adapter line 2279)"
needA 28 "raise ValueError(" "the r421 coverage remainder (adapter line 2282; the count law 27 -> 28)"
needA 1 "f\"{len(idx_names)} idx layers but NO full-attention \"" "the r421 coverage remainder (adapter line 2284)"
needA 1 "\"group, and the walked config holds no \"" "the r421 coverage remainder (adapter line 2285)"
needA 1 "\"UniformTypeKVCacheSpecs wrapper -- the walk consumed \"" "the r421 coverage remainder (adapter line 2286)"
needA 1 "\"the FLATTENED scheduler kv_cache_config and the \"" "the r421 coverage remainder (adapter line 2287)"
needA 1 "f\"worker-config handoff ({_ARC_WORKER_CONFIG_ATTR} \"" "the r421 coverage remainder (adapter line 2288)"
needA 1 "\"arrived. Every attention store/load would use the \"" "the r421 coverage remainder (adapter line 2290)"
needA 28 "logger.info(" "the r421 coverage remainder (adapter line 2295; the count law 27 -> 28)"
needA 1 "_arc_walk_source," "the r421 coverage remainder (adapter line 2298)"
needA 6 "self._fa_group_idx," "the r421 coverage remainder (adapter line 2299; the count law 5 -> 6)"
needA 2 "fa_group_ids," "the r421 coverage remainder (adapter line 2300; the count law 1 -> 2)"
needA 2 "len(idx_names)," "the r421 coverage remainder (adapter line 2301; the count law 1 -> 2)"
# the stale-kit refusals: the p74j-era + p74k-era + p74l-era +
# p74m-era + p74n-era + p74o-era + p74p-era forms PROVEN GONE (a
# tarball of the p74j, p74k, p74l, p74m, p74n, p74o, OR p74p bytes --
# or any pre-r410 ADAPTER -- fails HERE, at ship time; the detector
# refusals below add the p74q + p74r eras; the r421 delta under the
# carried lines adds the p74s era -- the FLATTENED-config walk loop)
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
# the p74s-era refusal (NEW at r422, the r422 derivation output): the
# form the INSTALLED p74s adapter carries and fad813da retires -- the
# walk over the FLATTENED scheduler config (the r420 wrong-slot-plan
# defect); a p74s image fails here, stale-present
GONEA "for g_idx, group in enumerate(kv_cache_config.kv_cache_groups):" "the p74s walk loop over the FLATTENED scheduler config (the r420 wrong-slot-plan defect, retired at r421)"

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

# the r421 wheel-hook needle block (NEW at r422 -- the r422 derivation
# output, the r397 law: derived, never asserted): the hook file is
# absent from every earlier generation; the curated contract + the
# surface-census remainder over EVERY code line of the new file;
# byte-identical to the build tool's block, the tool-pair consistency law
needH 1 "import functools" "the wraps dependency"
needH 1 "logger = init_logger(\"vllm.platforms.arc\")" "the fork logger tree (the vllm plugin logger law)"
needH 1 "WORKER_CONFIG_ATTR = \"arc_worker_kv_cache_config\"" "the handoff attribute literal (the same literal in the adapter)"
needH 1 "_HOOK_MARKER = \"_arc_r421_handoff\"" "the idempotence marker"
needH 1 "def _install(mod) -> None:" "the install entry (the name both platform routes call)"
needH 1 "fn = getattr(mod, \"generate_scheduler_kv_cache_config\", None)" "the wrap target read (the wheel function this hook wraps)"
needH 1 "if fn is None:" "the wheel-drift gate"
needH 1 "\"sched_kv_config_handoff: target module has no \"" "the wheel-drift refusal head"
needH 1 "if getattr(fn, _HOOK_MARKER, False):" "the idempotence gate"
needH 1 "@functools.wraps(orig)" "the transparent wrapper (the wheel function's name + docstring kept)"
needH 1 "def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):" "the wrapper def"
needH 1 "cfg = orig(kv_cache_configs, *args, **kwargs)" "the wheel function called first (the upstream flatten stands)"
needH 1 "if not kv_cache_configs:" "the empty-list pass-through gate"
needH 1 "setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])" "THE HANDOFF (the unflattened worker config attached to the scheduler config)"
needH 1 "except Exception as e:  # noqa: BLE001" "the loud seam"
needH 1 "\"arc r421: sched_kv_config_handoff could not attach \"" "the attach-refusal head"
needH 1 ") from e" "the refusal raise chained to its cause (the loud seam stays diagnosable)"
needH 1 "raise RuntimeError(" "the attach-refusal raise"
needH 1 "from vllm.logger import init_logger" "the logger import (the fork logger tree)"
needH 1 "orig = fn" "the original wheel function kept (the wrap delegates to it)"
needH 1 "raise AttributeError(" "the wheel-drift refusal raise"
needH 2 "return cfg" "the two pass-through / return sites of the wrapper"
needH 2 "WORKER_CONFIG_ATTR," "the attribute read by the setattr and by the announce (the count law)"
needH 1 "setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)" "the wrapper marked (the idempotence the second install route reads)"
needH 1 "mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg" "THE INSTALL (the module attribute replaced)"
needH 1 "\"arc r421: generate_scheduler_kv_cache_config wrapped -- worker \"" "the wrap announce (the live leg PRESENCE needle)"
needH 1 "from __future__ import annotations" "the r421 hook surface-census remainder (hook line 33)"
needH 1 "\"generate_scheduler_kv_cache_config (wheel drift -- re-survey \"" "the r421 hook surface-census remainder (hook line 59)"
needH 1 "\"before re-pointing this hook)\"" "the r421 hook surface-census remainder (hook line 60)"
needH 5 "return" "the r421 hook surface-census remainder (hook line 63)"
needH 1 "try:" "the r421 hook surface-census remainder (hook line 80)"
needH 1 "f\"{WORKER_CONFIG_ATTR} to the scheduler KVCacheConfig \"" "the r421 hook surface-census remainder (hook line 85)"
needH 1 "f\"({e!r}) -- the lmcint scheduler walk would use the \"" "the r421 hook surface-census remainder (hook line 86)"
needH 1 "\"FLATTENED config and misaddress every attention \"" "the r421 hook surface-census remainder (hook line 87)"
needH 1 "\"store/load (the r420 wrong-slot-plan defect)\"" "the r421 hook surface-census remainder (hook line 88)"
needH 1 "logger.info(" "the r421 hook surface-census remainder (hook line 94)"
needH 1 "\"config handoff attached as %s\"," "the r421 hook surface-census remainder (hook line 96)"

# the r421 platform needle block (NEW at r422 -- the r422 derivation
# output): the _WHEEL_HOOKS ENTRY CENSUS read off the AST (the carried
# entries + the r421 entry) + the installer route contract both install
# routes travel; byte-identical to the build tool's block
needP 1 "(\"vllm.v1.worker.mamba_utils\", \"mamba_lmcache_glue\")" "the _WHEEL_HOOKS entry 1/11: vllm.v1.worker.mamba_utils <- patches.mamba_lmcache_glue"
needP 1 "(\"vllm.v1.worker.gpu.model_states.mamba_hybrid\", \"mamba_hybrid_snap_glue\")" "the _WHEEL_HOOKS entry 2/11: vllm.v1.worker.gpu.model_states.mamba_hybrid <- patches.mamba_hybrid_snap_glue"
needP 1 "(\"vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector\", \"lmcache_hma_connector\")" "the _WHEEL_HOOKS entry 3/11: vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector <- patches.lmcache_hma_connector"
needP 1 "(\"lmcache.v1.gpu_connector.kv_format.detectors.vllm\", \"lmcint.lmc_kvfmt_detector\")" "the _WHEEL_HOOKS entry 4/11: lmcache.v1.gpu_connector.kv_format.detectors.vllm <- patches.lmcint.lmc_kvfmt_detector"
needP 1 "(\"lmcache.v1.platform.torch_ops\", \"lmcint.lmc_twohs_transfer\")" "the _WHEEL_HOOKS entry 5/11: lmcache.v1.platform.torch_ops <- patches.lmcint.lmc_twohs_transfer"
needP 1 "(\"vllm.v1.core.sched.scheduler\", \"sched_tail_split\")" "the _WHEEL_HOOKS entry 6/11: vllm.v1.core.sched.scheduler <- patches.sched_tail_split"
needP 1 "(\"vllm.v1.attention.backends.turboquant_attn\", \"tq_spec_fix\")" "the _WHEEL_HOOKS entry 7/11: vllm.v1.attention.backends.turboquant_attn <- patches.tq_spec_fix"
needP 1 "(\"vllm.utils.torch_utils\", \"mx_dtype_map\")" "the _WHEEL_HOOKS entry 8/11: vllm.utils.torch_utils <- patches.mx_dtype_map"
needP 1 "(\"vllm.v1.kv_cache_interface\", \"mx_kv_mode\")" "the _WHEEL_HOOKS entry 9/11: vllm.v1.kv_cache_interface <- patches.mx_kv_mode"
needP 1 "(\"vllm.distributed.kv_transfer.kv_connector.factory\", \"lmc_mx_boot_gate\")" "the _WHEEL_HOOKS entry 10/11: vllm.distributed.kv_transfer.kv_connector.factory <- patches.lmc_mx_boot_gate"
needP 1 "(\"vllm.v1.engine.core\", \"sched_kv_config_handoff\")" "the _WHEEL_HOOKS entry 11/11: vllm.v1.engine.core <- patches.sched_kv_config_handoff (NEW at r421)"
needP 1 "def _load_wheel_patch(patch_name: str):" "the patch loader def (the standalone sub-package route)"
needP 1 "return import_module(f\"vllm_gaudi.xpu.patches.{patch_name}\")" "the top-level patch import route (the hook has no dot)"
needP 1 "self._targets = {t for t, _ in _WHEEL_HOOKS}" "the finder's target set read off the hook table"
needP 1 "patch_name = dict(_WHEEL_HOOKS)[fullname]" "the exec-wrap route: the patch name looked up per target"
needP 1 "patch = _load_wheel_patch(patch_name)" "the exec-wrap route: the patch module loaded"
needP 1 "patch._install(module)" "the exec-wrap route: the install call"
needP 1 "\"ArcXpuPlatform: wheel hook %s <- patches.%s OK\"," "the exec-wrap route: the OK line"
needP 1 "\"ArcXpuPlatform: wheel hook %s <- patches.%s FAILED: %r\", fullname, patch_name, e)" "the exec-wrap route: the FAILED line (the live leg ABSENCE needle)"
needP 1 "def _install_wheel_hooks() -> None:" "the installer def (register-time, every vllm process)"
needP 1 "sys.meta_path.insert(0, _WheelHookFinder())" "the finder installed at the meta-path head"
needP 1 "for target, patch_name in _WHEEL_HOOKS:" "the already-imported route: the table walk"
needP 1 "_load_wheel_patch(patch_name)._install(mod)" "the already-imported route: the install call"
needP 1 "\"ArcXpuPlatform: in-place wheel hook %s <- patches.%s FAILED: %r\"," "the already-imported route: the FAILED line (the live leg ABSENCE needle)"


echo "R422_PIN_KIT_OK (pinned kit carries the CONVERGED set: the r419 block re-derived against the actual fad813da bytes + the r421 fix -- 383 forms at expected counts [adapter 237: 201 carried + 0 count-moved + 19 NEW r421 + 17 coverage-remainder; hook 37: 26 curated + 11 surface-remainder; platform 24: 11 _WHEEL_HOOKS entries incl. the r421 entry + 13 installer route forms; detector 47; shadow 38], the 27 stale forms GONE [adapter 17: 16 r419-era + 1 retired at r421; detector 9; shadow 1])"


# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R422_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R422_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R422_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"



TARBALL="$DST/p74t_delta_r422.tar"
LOCAL_TB=$(mktemp -d)/p74t_delta_r422.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R422_SHA" -- "$KITF_AD" "$KITF_HK" "$KITF_PF"
NFILES=$(git -C "$REPO" archive --format=tar "$R422_SHA" -- "$KITF_AD" "$KITF_HK" "$KITF_PF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "3" ] \
  || { echo "R422_SHIP_REFUSED (archive carries $NFILES files, expected 3)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
# every ship INVALIDATES the probe ok-marker: the build re-requires a
# probe pass on THIS shipped set (a re-generated assert over a
# byte-identical tarball must never ride an earlier probe's pass)
ssh "$RIG" "mkdir -p $DST && rm -f $DST/p74t_probe_ok" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74t_delta_r422.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r422_build_p74t.sh" "$RIG:/root/build/r422_build_p74t.sh"
scp -q "$REPO/tools/ar/r422_probe_p74t.sh" "$RIG:/root/build/r422_probe_p74t.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R422_SHIP_MD5_MISMATCH p74t_delta_r422.tar rig=$R local=$TMD5"; exit 1; }
echo "R422_SHIP_MD5_OK p74t_delta_r422.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74t_delta_r422.tar" ] \
  || { echo "R422_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74t_delta_r422.tar'"; exit 1; }
L=$(md5sum "$REPO/tools/ar/r422_build_p74t.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r422_build_p74t.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] \
  || { echo "R422_SHIP_MD5_MISMATCH r422_build_p74t.sh rig=$R local=$L"; exit 1; }
echo "R422_BUILD_MD5 $L (the rig-side build runner)"
P=$(md5sum "$REPO/tools/ar/r422_probe_p74t.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r422_probe_p74t.sh | cut -d' ' -f1" < /dev/null)
[ "$P" = "$R" ] \
  || { echo "R422_SHIP_MD5_MISMATCH r422_probe_p74t.sh rig=$R local=$P"; exit 1; }
echo "R422_PROBE_MD5 $P (the rig-side pre-build probe runner)"
echo "R422_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung)"
echo "R422_AD_MD5 $NEW_AD_MD5 (the r421 kit adapter at the content pin)"
echo "R422_HK_MD5 $NEW_HK_MD5 (the NEW r421 wheel hook at the content pin)"
echo "R422_PF_MD5 $NEW_PF_MD5 (the r421 platform, +1 _WHEEL_HOOKS entry, at the content pin)"
echo "R422_DE_MD5 $NEW_DE_MD5 (the r418 kit detector -- INHERITED, the p74s bytes)"
echo "R422_TS_MD5 $NEW_TS_MD5 (the r418 kit shadow -- INHERITED, the p74s bytes)"
echo "R422_SHIPPED $DST (3 files, tar md5 $TMD5)"
echo "R422_NEXT: the PRE-BUILD PROBE in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r422_probe_p74t.sh \\"
echo "    > /root/build/p74t_r422_probe.log 2>&1 &"
echo "  (poll for R422_PROBE_OK; the probe runs the byte-identical assert on the p74s base + the read-only overlay: --network none, no GPU, no engine boot)"
echo "  then the BUILD in a SEPARATE ssh call: nohup setsid bash /root/build/r422_build_p74t.sh > /root/build/p74t_r422_build.log 2>&1 & (poll for R422_DONE)"
echo "  then the r422 LIVE cell-C re-leg on THIS image (a separate leg: the PRESENCE gates [arc r421: generate_scheduler_kv_cache_config wrapped + LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11) in the EngineCore process only] + the ABSENCE gates [the r421 fail-loud ValueError, the r418 unregistered-fallback line, any wheel-hook FAILED line] + the FM overlay through the REGISTERED view + no null-block attention label + the score-level identity contract + the MTP acceptance discriminator + the EXTHR pattern), then the LIVE dense-lane walk-line gate, then the per-lane LMC matrix, then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg."
echo "R422_DONE_SHIP"
