#!/usr/bin/env bash
# r403_ship_p74n.sh -- ship the P7.7b r402-kit delta to the rig
# (the staging step BEFORE tools/ar/r403_build_p74n.sh runs there).
#
# WHY THIS IMAGE EXISTS (the improvement-convergence law): the p74m
# candidate carries the r389/r390/r393/r396/r398/r400 kit repair set
# ONLY. One further fix has since landed in the fork kit, and the re-leg
# must run on an image that carries ALL of them:
#   - r402 the per-layer seed-sizing fix (the r394c cell-A finding: THE
#     FIRST FULLY-BOOTED qwen4 LMC CELL EVER -- health-200 06:29Z, the
#     r400 strided pool-view PASSED live x2 TP ranks at the exact
#     r394b death site, the idx register site ran for the FIRST time,
#     census 11/31/11 x2, kv_tokens 316,888 -- then EVERY mamba store
#     was refused by the kit's own consistency guard: "Mamba store
#     seed size mismatch: 17399808 vs obj 17777664" x232, ZERO
#     corruptions -- the FIFTH first-execution register defect in the
#     chain r388 -> r392 -> r394 -> r394b -> r394c, each dying exactly
#     ONE register site further; the root cause: MambaPageConnector
#     .get_shape sized the chunk object's row as ceil(psb x L / tpp) =
#     15,432 B/token while the boundary seed is the per-LAYER true page
#     sum 30 x 573,440 (GDN) + 196,608 (PLE short-conv) = 17,399,808
#     B/chunk = 15,104 B/token -- the PLE singleton's page is 376,832
#     B smaller than a GDN page and the spec walk CANNOT see this (GDN
#     + PLE publish the IDENTICAL PADDED spec page 589,824 via the
#     platform's max->pad->inject; the v136b override re-points psb to
#     the GDN true page then multiplies it by ALL 31 layers),
#     over-allocation 377,856 B/chunk): FOUR sites -- the register-time
#     per-layer measurement (the register-time twin of
#     _lmc_snap_boundary's own page collection, object and seed share
#     sizing terms BY CONSTRUCTION), get_shape ceil(sum/tpp) with the
#     byte-identical legacy fallback (the dense-GDN lanes
#     byte-preserved: row 24,906 on the r383 fp8 lane both forms), the
#     metadata.kv_shape re-point (fires on the row drift 15,432 ->
#     15,104 OR the v136b dtype drift alone), and the full-chunk drift
#     canary in batched_from_gpu. Kit 5,230 -> 5,321 lines (255,284 B),
#     +115/-24 (the r394c/r402 record's +116/5,322 figures were
#     header-inclusive/off-by-one -- corrected at r403 derivation time
#     against the committed 9e0cbbe1 bytes). Bank results/2026-12-09-
#     p77-r394c-lmc-releg/ + results/2026-12-09-p77-r402-seed-sizing/,
#     PR #385. A re-leg on p74m dies at the mamba store guard (the
#     r394c leg proved it live: 232 refusals banked).
#
# THE OVERLAY IS ONE FILE: the lmcint/vllm_v1_adapter.py kit ONLY (the
# other EIGHT kit files byte-identical p74m -> p74n -- the delta gate
# below hard-proves it on the committed bytes; the build's in-image
# assert re-proves the inherited set on the INSTALLED bytes). The p74n
# candidate = p74m + this 1-file overlay.
#
# THE SERVE VEHICLE IS UNCHANGED AND IS A RIG-SIDE PIN (the r388/r391
# precedent): the r386 build serve_arc_b70.sh md5
# c02fa7a2ea0b999eb6c74b3316e53ecc lives at /root/build/serve_arc_b70.sh
# on the rig (persisted since the r386 leg). It is VERIFIED IN PLACE by
# this ship and NEVER re-shipped: the repo's tools/serve_arc_b70.sh is
# the r372 lineage and shipping it would CLOBBER the rig's r386 build.
# ARC_LMC is the base script's own knob (the r388/r394/r394b/r394c legs
# ran with ZERO serve-side edits on this exact file).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 1-file kit delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive (content pin, never HEAD);
#   - tools/ar/r403_build_p74n.sh (the rig-side build runner).
# The r394d re-leg runner is a SEPARATE future leg and ships then.
#
# THE NEEDLE SET IS DERIVED NOT ASSERTED (the r397 law): 143 positive
# forms (118 carried from the r401 set at IDENTICAL counts -- the r403
# derivation proved carried=118 changed=0 vanished=0 against the
# ACTUAL 9e0cbbe1 bytes -- + 25 new r402 forms [23 single-line probe
# forms + the 2 bash-literal tails standing in for the probe's
# python-newline exception-wipe pair, the bash-literal needle law]) +
# 13 stale forms GONE (3 p74j-era + 3 p74k-era + 4 p74l-era + 3
# p74m-era -- the 4th p74m-era GONE needle, the old multi-line row
# head, is SUBSUMED by the '-layer_page_bytes' operand form), proven
# against BOTH prior generations: every r402 form absent from the
# p74m-era AND p74l-era bytes, every stale form PRESENT in the era it
# discriminates (the p74m bytes fail this set with 25 missing + 3
# stale-present; the p74l bytes fail with 40 missing + 7
# stale-present -- the stale-image refusal, proven at generation time).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern (a
# CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a certificate
# (law 11). Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r403_ship_p74n.sh
#   ssh rig: nohup setsid bash /root/build/r403_build_p74n.sh \
#     > /root/build/p74n_r403_build.log 2>&1 &
#   ssh rig: (after the build prints R403_DONE) the r394d re-leg
#     launch (a separate leg).
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r403
R402_SHA=9e0cbbe10dbe9c635cfd5b861c141529a06671e8
P74M_SHA=9f64442479d0bea3efdcfd8b4abb4f010683e9fd
P74L_SHA=50c4f0758467bf39210a939633817255dd2a9326
KITF=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup
NEW_KIT_MD5=0365d6e4f3b0e272391fd96a94a91b25   # the r402 kit (9e0cbbe1, 5321 lines)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r403_build_p74n.sh" | cut -d' ' -f1)

echo "== r403 P7.7b r402-kit ship (the 1-file lmcint delta + the build runner; the serve build UNCHANGED, verified in place)"
# content-pin, never HEAD-pin (the r300 law)
for f in "$KITF" tools/ar/r403_ship_p74n.sh tools/ar/r403_build_p74n.sh; do
  [ -f "$REPO/$f" ] || { echo "R403_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R403_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the overlay file must match the content pin EXACTLY (byte law)
git -C "$REPO" diff --quiet "$R402_SHA" -- "$KITF" \
  || { echo "R403_SHIP_REFUSED ($KITF differs from the content commit $R402_SHA)"; exit 1; }
# the 1-file overlay law, hard-gated: the vllm_gaudi delta from the p74l
# content commit to the pin names EXACTLY the kit adapter (the other
# eight kit files byte-unchanged -- the inherited-bytes half the build
# re-proves in-image)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74M_SHA" "$R402_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "1" ] \
  || { echo "R403_SHIP_REFUSED (the p74l->pin vllm_gaudi delta names $DELTA_N files, expected exactly 1)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74M_SHA" "$R402_SHA" -- vllm_gaudi/)
[ "$DELTA_F" = "$KITF" ] \
  || { echo "R403_SHIP_REFUSED (the delta file is '$DELTA_F', expected exactly $KITF)"; exit 1; }
git -C "$REPO" diff --quiet "$P74M_SHA" "$R402_SHA" -- \
  vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py \
  vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \
  vllm_gaudi/xpu/patches/lmcint/__init__.py \
  vllm_gaudi/xpu/patches/lmcint/utils.py \
  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \
  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \
  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \
  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \
  || { echo "R403_SHIP_REFUSED (an inherited kit file drifted p74l->pin -- the overlay is 1 file)"; exit 1; }
echo "R403_DELTA_OK (p74m $P74M_SHA -> pin $R402_SHA: exactly 1 vllm_gaudi file, the kit adapter -- the 8 inherited kit files byte-unchanged)"

# the pinned kit must really carry the CONVERGED repair set (r389 +
# r390 inherited + r393 + r396 inherited + r398 inherited + r400):
# every instrument byte-form at its expected count + the p74j-era AND
# p74k-era AND p74l-era forms PROVEN GONE (byte-form keys, the r363b
# law -- the same set the build's in-image assert re-proves on the
# installed bytes; the set was DERIVED against the ACTUAL 9f644424
# bytes and proven against BOTH prior generations: every r400 form
# absent from the p74l-era and p74k-era bytes, every stale form
# present in the era it discriminates)
PIN_K=$(git -C "$REPO" show "$R402_SHA:$KITF")
need() {  # need <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_K" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R403_SHIP_REFUSED (pinned kit form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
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
# reuses the r398 bounds-law tail -- count unchanged p74l -> p74m)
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
# the stale-kit refusals: the p74j-era + p74k-era + p74l-era +
# p74m-era forms PROVEN GONE (a tarball of the p74j, p74k, p74l,
# OR p74m bytes -- or any pre-r402 kit -- fails HERE, at ship time;
# the 4th p74m-era GONE needle, the old multi-line row head, is
# SUBSUMED by the -layer_page_bytes operand form)
GONE() {  # GONE <form> <label>
  local n
  n=$(printf '%s' "$PIN_K" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R403_SHIP_REFUSED (stale form present: $2 count=$n -- '$1')"; exit 1; }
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
echo "R403_PIN_KIT_OK (pinned adapter carries the CONVERGED set: r389 walk + r390 third class + r393 itemsize + r396 per-attention-group + r398 mamba pool-view + r400 block-outermost stride + r402 per-layer seed-sizing end-to-end -- 143 forms at expected counts, the 13 stale forms GONE [3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era])"

# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R403_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R403_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R403_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

TARBALL="$DST/p74n_delta_r403.tar"
LOCAL_TB=$(mktemp -d)/p74n_delta_r403.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R402_SHA" -- "$KITF"
NFILES=$(git -C "$REPO" archive --format=tar "$R402_SHA" -- "$KITF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R403_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74n_delta_r403.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r403_build_p74n.sh" "$RIG:/root/build/r403_build_p74n.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R403_SHIP_MD5_MISMATCH p74n_delta_r403.tar rig=$R local=$TMD5"; exit 1; }
echo "R403_SHIP_MD5_OK p74m_delta_r401.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74n_delta_r403.tar" ] \
  || { echo "R403_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74n_delta_r403.tar'"; exit 1; }
L=$(md5sum "$REPO/tools/ar/r403_build_p74n.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r403_build_p74n.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] \
  || { echo "R403_SHIP_MD5_MISMATCH r403_build_p74n.sh rig=$R local=$L"; exit 1; }
echo "R403_SHIP_MD5_OK tools/ar/r403_build_p74n.sh $L"
echo "R403_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R403_BUILD_MD5 $L (the rig-side build runner)"
echo "R403_KIT_MD5 $NEW_KIT_MD5 (the r402 kit adapter at the $R402_SHA content commit)"
echo "R403_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R403_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r403_build_p74n.sh \\"
echo "    > /root/build/p74n_r403_build.log 2>&1 &"
echo "  then poll /root/build/p74n_r403_build.log for R403_DONE; then the"
echo "  r394d re-leg runner (a separate leg: the churn-cell gate pass 1"
echo "  store -> CHURN until native-GPU-prefix eviction -> pass 2 local"
echo "  hit 0, external full, THE LOAD FIRES + byte-identity + the"
echo "  native-vs-native identity control pair [the CHURNIDENT lesson] +"
echo "  the STOREWORKER gate read re-pointed post-battery [the timing"
echo "  lesson] + the mixed-source arm + the LCM assertion + the census"
echo "  forms 11/31/11 + the LMCINIT gate), then the dense qwen3.8"
echo "  churn-cell load proof, then the NEW gemma LMC leg."
