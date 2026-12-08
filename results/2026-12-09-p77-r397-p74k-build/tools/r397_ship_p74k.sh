#!/usr/bin/env bash
# r397_ship_p74k.sh -- ship the P7.7c converged kit delta to the rig
# (the staging step BEFORE tools/ar/r397_build_p74k.sh runs there).
#
# WHY THIS IMAGE EXISTS (the improvement-convergence law): the p74j
# candidate carries the r389/r390 kit repair ONLY. Two further fixes
# have since landed in the fork kit, and the legs must run on an image
# that carries ALL of them:
#   - r393 the dtype itemsize fix (the r392 cell-A death: torch.dtype
#     objects carry NO element_size on torch 2.13.0+xpu -- the guard
#     tripped on the fp8-KV storage dtype under the r370-established
#     champion fp8 main-KV posture, the FIRST lane that ever reached
#     the sizing site; dtype-byte math uses .itemsize, the probe-proven
#     INT attribute);
#   - r396 the gemma two-head-size fix (the owner all-models LMC
#     directive's headline): the arc p628 whole-pool two-head-size
#     boot refusal RETIRED -- ONE LMCache ENGINE PER ATTENTION GROUP
#     (the design corrected per-identity -> per-GROUP from the banked
#     wheel evidence: gemma-4's equal-page-size assembly yields SIX
#     plain-spec attention groups, each with its OWN block table,
#     identity uniform WITHIN a group but REPEATING ACROSS groups);
#     the latent qwen4 64-vs-1152 slot-mapping defect fixed (the
#     attn_block_size factory param); the r43 view guard (reshape of
#     a non-contiguous permute silently COPIES); the chunk LCM law
#     fail-loud at boot; the walk entry widened to
#     has_mamba_layers OR len(kv_cache_groups) > 1; the flush order
#     mamba -> idx -> EXTRAS -> primary LAST; the load-event
#     instrument extended to extras=; the dense lane byte-preserved
#     (the walk never runs, every new consumer gated on the new
#     bookkeeping being truthy). Bank
#     results/2026-12-09-p77-r396-gemma-twohead-fix/, PR #379.
#
# THE OVERLAY IS ONE FILE: the lmcint/vllm_v1_adapter.py kit ONLY (the
# other EIGHT kit files byte-identical p74j -> p74k -- the delta gate
# below hard-proves it on the committed bytes; the build's in-image
# assert re-proves the inherited set on the INSTALLED bytes). The p74k
# candidate = p74j + this 1-file overlay.
#
# THE SERVE VEHICLE IS UNCHANGED AND IS A RIG-SIDE PIN (the r388/r391
# precedent): the r386 build serve_arc_b70.sh md5
# c02fa7a2ea0b999eb6c74b3316e53ecc lives at /root/build/serve_arc_b70.sh
# on the rig (persisted since the r386 leg). It is VERIFIED IN PLACE by
# this ship and NEVER re-shipped: the repo's tools/serve_arc_b70.sh is
# the r372 lineage and shipping it would CLOBBER the rig's r386 build.
# ARC_LMC is the base script's own knob (the r388 leg ran with ZERO
# serve-side edits on this exact file).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 1-file kit delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive (content pin, never HEAD);
#   - tools/ar/r397_build_p74k.sh (the rig-side build runner).
# The r394 re-leg runner is a SEPARATE future leg and ships then.
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern (a
# CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a certificate
# (law 11). Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r397_ship_p74k.sh
#   ssh rig: nohup setsid bash /root/build/r397_build_p74k.sh \
#     > /root/build/p74k_r397_build.log 2>&1 &
#   ssh rig: (after the build prints R397_DONE) the re-leg launch (the
#     r394 runner, a separate leg).
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r397
R396_SHA=3d367f824f265ccf91f0cf4cf2ba86b5b3a3da44
P74J_SHA=12c3fd7cc6f43d5565e4adedafab7583c038b758
P74I_SHA=62e9c60c0ce5166ebdab8fad7b583169481490fa
KITF=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup
NEW_KIT_MD5=df6127f9fc6c9fea6673ed98b0cdbf9c  # the r393+r396 kit (3d367f82)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r397_build_p74k.sh" | cut -d' ' -f1)

echo "== r397 P7.7c converged-kit ship (the 1-file lmcint delta + the build runner; the serve build UNCHANGED, verified in place)"
# content-pin, never HEAD-pin (the r300 law)
for f in "$KITF" tools/ar/r397_ship_p74k.sh tools/ar/r397_build_p74k.sh; do
  [ -f "$REPO/$f" ] || { echo "R397_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R397_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the overlay file must match the content pin EXACTLY (byte law)
git -C "$REPO" diff --quiet "$R396_SHA" -- "$KITF" \
  || { echo "R397_SHIP_REFUSED ($KITF differs from the content commit $R396_SHA)"; exit 1; }
# the 1-file overlay law, hard-gated: the vllm_gaudi delta from the p74j
# content commit to the pin names EXACTLY the kit adapter (the other
# eight kit files byte-unchanged -- the inherited-bytes half the build
# re-proves in-image)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74J_SHA" "$R396_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "1" ] \
  || { echo "R397_SHIP_REFUSED (the p74j->pin vllm_gaudi delta names $DELTA_N files, expected exactly 1)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74J_SHA" "$R396_SHA" -- vllm_gaudi/)
[ "$DELTA_F" = "$KITF" ] \
  || { echo "R397_SHIP_REFUSED (the delta file is '$DELTA_F', expected exactly $KITF)"; exit 1; }
git -C "$REPO" diff --quiet "$P74J_SHA" "$R396_SHA" -- \
  vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py \
  vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \
  vllm_gaudi/xpu/patches/lmcint/__init__.py \
  vllm_gaudi/xpu/patches/lmcint/utils.py \
  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \
  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \
  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \
  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \
  || { echo "R397_SHIP_REFUSED (an inherited kit file drifted p74j->pin -- the overlay is 1 file)"; exit 1; }
echo "R397_DELTA_OK (p74j $P74J_SHA -> pin $R396_SHA: exactly 1 vllm_gaudi file, the kit adapter -- the 8 inherited kit files byte-unchanged)"

# the pinned kit must really carry the CONVERGED repair set (r389 +
# r390 inherited + r393 + r396): every instrument byte-form at its
# expected count + the p74j-era forms PROVEN GONE (byte-form keys, the
# r363b law -- the same set the build's in-image assert re-proves on
# the installed bytes)
PIN_K=$(git -C "$REPO" show "$R396_SHA:$KITF")
need() {  # need <count> <form> <label>
  local n
  n=$(printf '%s' "$PIN_K" | grep -cF -- "$2" || true)
  [ "$n" = "$1" ] \
    || { echo "R397_SHIP_REFUSED (pinned kit form wrong: $3 count=$n != $1 -- '$2')"; exit 1; }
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
# r393 anchors (the itemsize fix)
need 1 'if not hasattr(_kv_dtype, "itemsize"):' "the r393 itemsize guard"
need 1 "_attn_chunk_bytes = int(_kv_dtype.itemsize)" "the r393 chunk-bytes itemsize"
need 1 "row_bytes=int(_ihs * _idt.itemsize)" "the r393 row-bytes itemsize"
# r396 anchors (the per-attention-group fix)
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
# the stale-kit refusals: the p74j-era forms PROVEN GONE (a tarball of
# the p74j bytes -- or any pre-r396 kit -- fails HERE, at ship time)
GONE() {  # GONE <form> <label>
  local n
  n=$(printf '%s' "$PIN_K" | grep -cF -- "$1" || true)
  [ "$n" = "0" ] \
    || { echo "R397_SHIP_REFUSED (stale form present: $2 count=$n -- '$1')"; exit 1; }
}
GONE 'LMCache load event: req=%s attn=%d idx=%d tokens",' "the p74j one-line load-event instrument"
GONE "_kv_dtype.element_size()" "the p74j dtype element_size call (the r392 death)"
GONE "_idt.element_size()" "the p74j idt element_size call (the r393 latent twin)"
# the tensor element_size calls SURVIVE by design (r393 record: :1186/
# :2437 are TENSOR calls -- tensors carry element_size; the defect was
# the dtype-object call)
need 1 "_tt.element_size() * self.width_elems != self.row_bytes" "the kept tensor element_size"
need 1 "_meas_row = _meas_width * _i0.element_size()" "the kept meas tensor element_size"
echo "R397_PIN_KIT_OK (pinned adapter carries the CONVERGED set: r389 walk + r390 third class + r393 itemsize + r396 per-attention-group end-to-end [engines/register/store/flush/load/instrument/guards] -- 58 forms at expected counts, the 3 p74j-era stale forms GONE)"

# the serve build law, RIG-SIDE (the r388/r391 precedent: the r386 build
# is the rig's persisted file -- verified in place, NEVER re-shipped)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R397_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R397_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R397_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

TARBALL="$DST/p74k_delta_r397.tar"
LOCAL_TB=$(mktemp -d)/p74k_delta_r397.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$R396_SHA" -- "$KITF"
NFILES=$(git -C "$REPO" archive --format=tar "$R396_SHA" -- "$KITF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R397_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74k_delta_r397.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r397_build_p74k.sh" "$RIG:/root/build/r397_build_p74k.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R397_SHIP_MD5_MISMATCH p74k_delta_r397.tar rig=$R local=$TMD5"; exit 1; }
echo "R397_SHIP_MD5_OK p74k_delta_r397.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74k_delta_r397.tar" ] \
  || { echo "R397_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74k_delta_r397.tar'"; exit 1; }
L=$(md5sum "$REPO/tools/ar/r397_build_p74k.sh" | cut -d' ' -f1)
R=$(ssh "$RIG" "md5sum /root/build/r397_build_p74k.sh | cut -d' ' -f1" < /dev/null)
[ "$L" = "$R" ] \
  || { echo "R397_SHIP_MD5_MISMATCH r397_build_p74k.sh rig=$R local=$L"; exit 1; }
echo "R397_SHIP_MD5_OK tools/ar/r397_build_p74k.sh $L"
echo "R397_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R397_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"
echo "R397_KIT_MD5 $NEW_KIT_MD5 (the r393+r396 kit adapter at the $R396_SHA content commit)"
echo "R397_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R397_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r397_build_p74k.sh \\"
echo "    > /root/build/p74k_r397_build.log 2>&1 &"
echo "  then poll /root/build/p74k_r397_build.log for R397_DONE; then the"
echo "  r394 re-leg runner (a separate leg: the churn-cell gate + the"
echo "  mixed-source arm + the LCM assertion + the census forms 11/31/11"
echo "  + the STORES1 guard), then the dense qwen3.8 churn-cell load"
echo "  proof, then the NEW gemma LMC leg."
