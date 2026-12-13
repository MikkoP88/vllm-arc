#!/bin/bash
# r422_build_p74t.sh -- build the P7.7 R421-FIX CANDIDATE image:
# vllm-arc:v0.30.0-b70-p74t = p74s + the 3-FILE overlay (the r421
# adapter + the NEW sched_kv_config_handoff wheel hook + the platform
# _WHEEL_HOOKS entry) of the fad813da content commit (PR #408, the
# r421 wrong-slot-plan fix). The build:
#   - refuses on a wrong-era base (the manifest must carry
#     p74s_built_by=r419 + p74s_fork_sha=0646e706, never a p74t sha);
#   - refuses without the PRE-BUILD PROBE's ok-marker for THIS
#     tarball md5 + THIS build-runner md5 (the r419 probe-gate law);
#   - THE BASE-ERA PROOF: the base's installed adapter is the
#     CONVICTED bytes (md5 1c4ae5e9, still carrying the retired
#     FLATTENED-config walk loop), the base's platform carries NO
#     r421 _WHEEL_HOOKS entry (md5 c92d5dc2), the hook file ABSENT,
#     and the detector + the shadow at the inherited r418 kit md5s --
#     the exact starting state the r421 conviction + the overlay
#     delta assume;
#   - the 410-pin needle preflight on the EXTRACTED bytes (the
#     derivation's own emission, byte-identical to the ship's block;
#     the adapter/hook/platform needles read the STAGED overlay, the
#     detector/shadow needles read the BASE-extracted bytes);
#   - the in-image assert inside the docker RUN (all 32 markers:
#     the carried r419 sections + THE R421 HOOK-ORDER CHAIN + THE
#     HANDOFF SLICE -- the offline proof's own 47-check slice
#     embedded verbatim) + the 8-line lineage manifest;
#   - the installed-kit SET verify (5 files, name-keyed) + THE
#     POST-BUILD INSTALLED-BYTES ASSERT RE-RUN (no cp: the image's
#     OWN bytes must pass the same staged assert in a transient
#     --network none container)
# WORKING CANDIDATE, not a certificate (law 11). Run AFTER the
# probe printed R422_PROBE_OK, in a SEPARATE ssh call:
#   nohup setsid bash /root/build/r422_build_p74t.sh \
#     > /root/build/p74t_r422_build.log 2>&1 &
set -euo pipefail
R=/root/build
CTX=$R/p74tctx_r422
STAGE=$R/p74stage_r422
IMG=vllm-arc:v0.30.0-b70-p74t
BASE=vllm-arc:v0.30.0-b70-p74s
FORK_SHA=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
P74S_SHA=0646e7066dceae57a1454660de5d1b714f6371eb
P74R_SHA=166e69b8f10557c14e3796fff67d6f8352dff0e8
P74Q_SHA=5b724a4fdef693300955621df4530ac93311d148
P74P_SHA=c95a9744eddb61184c7d3530bd8e1e24491ee8a5
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_HK=vllm_gaudi/xpu/patches/sched_kv_config_handoff.py
KITF_PF=vllm_gaudi/xpu/platform.py
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
KITF_TS=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
NEW_AD_MD5=49f4d10b7920539151493044fbaab328   # the r421 kit adapter (fad813da, 5514 lines)
NEW_HK_MD5=83b4baa183958a4e44618fa0e3c0a062   # the NEW r421 wheel hook (fad813da, 99 lines)
NEW_PF_MD5=6dc9ad4bab035cc5955ba2454011070e   # the r421 platform (+1 _WHEEL_HOOKS entry)
NEW_DE_MD5=563832177444610436af5d15639ed46c   # the r418 kit detector (INHERITED, the p74s bytes)
NEW_TS_MD5=6c4dd9f4372b895a8bfa7811b3ab9619   # the r418 kit shadow (INHERITED, the p74s bytes)
OLD_AD_MD5=1c4ae5e92f6179db074c93952d89a869   # the p74s-era adapter (THE BASE-ERA PROOF pin: the CONVICTED bytes)
OLD_PF_MD5=c92d5dc2d8212f29342364b9b6120604   # the p74s-era platform (NO r421 entry)
WALK_LOOP='for g_idx, group in enumerate(kv_cache_config.kv_cache_groups):'
HOOK_ENTRY='("vllm.v1.engine.core", "sched_kv_config_handoff")'

# --- base image refuses: p74s built on the 0646e706 content commit ---
docker image inspect "$BASE" >/dev/null 2>&1 \
  || { echo "R422_NO_BASE (p74s)"; exit 1; }
MFB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74s_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MFB" = "p74s_fork_sha=$P74S_SHA" ] \
  || { echo "R422_BASE_STALE ($MFB -- need p74s built on 0646e706)"; exit 1; }
MBB=$(docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'grep -o "p74s_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1')
[ "$MBB" = "p74s_built_by=r419" ] \
  || { echo "R422_BASE_NOT_R419_BUILT ($MBB)"; exit 1; }
if docker image inspect "$IMG" >/dev/null 2>&1; then
  MFOLD=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
    'grep -o "p74t_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || MFOLD=""
  case "$MFOLD" in
    "p74t_fork_sha=$FORK_SHA")
      echo "R422_ALREADY_BUILT ($MFOLD) -- rebuilding the same content commit" ;;
    "")
      echo "R422_PRIOR_TAG_UNMARKED -- refusing to move an unknown image"; exit 1 ;;
    *)
      echo "R422_UNEXPECTED_P74T_TAG ($MFOLD) -- refusing"; exit 1 ;;
  esac
fi


# --- staged delta refuses (the r422 ship step) ---
[ -f "$STAGE/p74t_delta_r422.tar" ] \
  || { echo "R422_NO_STAGED_TARBALL (run the ship step tools/ar/r422_ship_p74t.sh)"; exit 1; }
[ -f "$STAGE/p74t_delta_r422.tar.md5" ] \
  || { echo "R422_NO_STAGED_SIDECAR"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$STAGE/p74t_delta_r422.tar.md5")
GOT_MD5=$(md5sum "$STAGE/p74t_delta_r422.tar" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R422_TARBALL_MD5_MISMATCH rig=$GOT_MD5 sidecar=$EXP_MD5"; exit 1; }
echo "R422_STAGE_OK tarball md5-verified ($GOT_MD5)"



# --- build context: extract the committed bytes + the md5 manifest
rm -rf "$CTX"
mkdir -p "$CTX"
tar -xf "$STAGE/p74t_delta_r422.tar" -C "$CTX"
[ -f "$CTX/$KITF_AD" ] \
  || { echo "R422_EXTRACT_MISSING $KITF_AD"; exit 1; }
[ -f "$CTX/$KITF_HK" ] \
  || { echo "R422_EXTRACT_MISSING $KITF_HK"; exit 1; }
[ -f "$CTX/$KITF_PF" ] \
  || { echo "R422_EXTRACT_MISSING $KITF_PF"; exit 1; }
NCTX=$(find "$CTX/vllm_gaudi" -type f | wc -l)
[ "$NCTX" = "3" ] \
  || { echo "R422_EXTRACT_UNEXPECTED ($NCTX files -- the overlay is 3 files)"; exit 1; }
( cd "$CTX" && md5sum "$KITF_AD" "$KITF_HK" "$KITF_PF" ) > "$CTX/overlay.md5"
[ "$(wc -l < "$CTX/overlay.md5")" = "3" ] \
  || { echo "R422_OVERLAY_MANIFEST_LEN ($(wc -l < "$CTX/overlay.md5")) != 3"; exit 1; }
STAGE_AD_MD5=$(awk -v p="$KITF_AD" '$2 == p {print $1}' "$CTX/overlay.md5")
STAGE_HK_MD5=$(awk -v p="$KITF_HK" '$2 == p {print $1}' "$CTX/overlay.md5")
STAGE_PF_MD5=$(awk -v p="$KITF_PF" '$2 == p {print $1}' "$CTX/overlay.md5")
[ "$STAGE_AD_MD5" = "$NEW_AD_MD5" ] \
  || { echo "R422_STAGE_AD_MD5_WRONG (extracted $STAGE_AD_MD5 != the r421 adapter" \
         "$NEW_AD_MD5 -- the tarball is not the fad813da bytes)"; exit 1; }
[ "$STAGE_HK_MD5" = "$NEW_HK_MD5" ] \
  || { echo "R422_STAGE_HK_MD5_WRONG (extracted $STAGE_HK_MD5 != the r421 wheel hook" \
         "$NEW_HK_MD5 -- the tarball is not the fad813da bytes)"; exit 1; }
[ "$STAGE_PF_MD5" = "$NEW_PF_MD5" ] \
  || { echo "R422_STAGE_PF_MD5_WRONG (extracted $STAGE_PF_MD5 != the r421 platform" \
         "$NEW_PF_MD5 -- the tarball is not the fad813da bytes)"; exit 1; }
# --- THE BASE-ERA PROOF: the p74s base holds the CONVICTED bytes --
# --- the exact starting state the r421 conviction + the overlay's
# --- delta assume (the base adapter CARRIES the retired FLATTENED-
# --- config walk loop the r421 fix retires; the base platform
# --- carries NO r421 _WHEEL_HOOKS entry; the hook file ABSENT; the
# -- detector + the shadow at the inherited r418 kit md5s the needle
# --- preflight reads below)
docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  > "$CTX/base_adapter.py"
BASE_AD_MD5=$(md5sum "$CTX/base_adapter.py" | cut -d' ' -f1)
[ "$BASE_AD_MD5" = "$OLD_AD_MD5" ] \
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed adapter" \
         "$BASE_AD_MD5 != the convicted p74s bytes $OLD_AD_MD5 -- the era" \
         "assumption broke)"; exit 1; }
NG=$(grep -cF -- "$WALK_LOOP" "$CTX/base_adapter.py" || true)
[ "$NG" = "1" ] \
  || { echo "R422_BASE_ERA_MISMATCH (the base adapter's retired FLATTENED-config walk loop count=$NG != 1 -- the base is not the convicted era)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py' \
  > "$CTX/base_detector.py"
BASE_DE_MD5=$(md5sum "$CTX/base_detector.py" | cut -d' ' -f1)
[ "$BASE_DE_MD5" = "$NEW_DE_MD5" ] \
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed detector" \
         "$BASE_DE_MD5 != the inherited r418 kit $NEW_DE_MD5 -- the era" \
         "assumption broke)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py' \
  > "$CTX/base_shadow.py"
BASE_TS_MD5=$(md5sum "$CTX/base_shadow.py" | cut -d' ' -f1)
[ "$BASE_TS_MD5" = "$NEW_TS_MD5" ] \
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed shadow" \
         "$BASE_TS_MD5 != the inherited r418 kit $NEW_TS_MD5 -- the era" \
         "assumption broke)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$BASE" -c \
  'cat /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py' \
  > "$CTX/base_platform.py"
BASE_PF_MD5=$(md5sum "$CTX/base_platform.py" | cut -d' ' -f1)
[ "$BASE_PF_MD5" = "$OLD_PF_MD5" ] \
  || { echo "R422_BASE_ERA_MISMATCH (the p74s base's installed platform" \
         "$BASE_PF_MD5 != the pre-r421 platform $OLD_PF_MD5 -- the era" \
         "assumption broke)"; exit 1; }
NG=$(grep -cF -- "$HOOK_ENTRY" "$CTX/base_platform.py" || true)
[ "$NG" = "0" ] \
  || { echo "R422_BASE_ERA_MISMATCH (the base platform already carries the r421 entry count=$NG != 0)"; exit 1; }
if docker run --rm --entrypoint /bin/bash "$BASE" -c \
     'test -e /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py'; then
  echo "R422_BASE_ERA_MISMATCH (the p74s base already carries the hook file -- the base is not the convicted era)"; exit 1
fi
echo "R422_BASE_ERA_OK (the p74s base holds the convicted bytes: the adapter $OLD_AD_MD5 WITH the retired FLATTENED-config walk loop + the platform $OLD_PF_MD5 with NO r421 entry + the hook file ABSENT + the detector $NEW_DE_MD5 + the shadow $NEW_TS_MD5 at the inherited r418 kit md5s -- the overlay is exactly the r421 delta)"

# --- THE PRE-BUILD PROBE GATE (the r419 standing law): the
# --- byte-identical FULL assert must have PASSED on the p74s base
# --- with THIS VERY tarball AND THIS VERY build runner (the probe
# --- runner binds the staged overlay read-only into a transient
# --- --network none container on the base + runs the assert text
# --- this file embeds, md5-pinned to the generator's bytes; its
# --- ok-marker carries the tarball md5 + the build-runner md5, and
# --- every ship deletes it -- a re-generated assert can never ride
# --- an earlier probe's pass)
[ -f "$STAGE/p74t_probe_ok" ] \
  || { echo "R422_NO_PROBE (run the PRE-BUILD probe first: nohup setsid bash /root/build/r422_probe_p74t.sh > /root/build/p74t_r422_probe.log 2>&1 &)"; exit 1; }
PM=$(cat "$STAGE/p74t_probe_ok")
SELF_MD5=$(md5sum "$0" | cut -d' ' -f1)
[ "$PM" = "$GOT_MD5 $SELF_MD5" ] \
  || { echo "R422_PROBE_STALE (the probe passed for [$PM]; this build is tarball $GOT_MD5 + runner $SELF_MD5 -- re-run the probe)"; exit 1; }
echo "R422_PROBE_GATE_OK (the pre-build probe passed for THIS tarball md5 $GOT_MD5 + THIS build runner md5 $SELF_MD5)"

# the converged-repair FORM preflight on the EXTRACTED bytes (the same
# needle set the ship proved on the pinned bytes, the r363b law -- and
# byte-identical to the ship's block: the tool-pair consistency; the
# adapter + the hook + the platform needles read the STAGED overlay,
# the detector + the shadow needles read the BASE-extracted bytes
# pinned at the inherited r418 kit md5s above)
needA() {  # needA <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF_AD" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needD() {  # needD <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/base_detector.py" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needS() {  # needS <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/base_shadow.py" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needH() {  # needH <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF_HK" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
needP() {  # needP <count> <form> <label>
  local n
  n=$(grep -cF -- "$2" "$CTX/$KITF_PF" || true)
  [ "$n" = "$1" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($3 count=$n != $1)"; exit 1; }
}
GONEA() {  # GONEA <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/$KITF_AD" || true)
  [ "$n" = "0" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
GONED() {  # GONED <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/base_detector.py" || true)
  [ "$n" = "0" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
}
GONES() {  # GONES <form> <label>
  local n
  n=$(grep -cF -- "$1" "$CTX/base_shadow.py" || true)
  [ "$n" = "0" ] || { echo "R422_STAGED_KIT_FORM_WRONG ($2 STILL PRESENT count=$n -- stale bytes)"; exit 1; }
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


cat > "$CTX/p74t_image_assert.py" <<'ASSERT_EOF'
"""p74t_image_assert.py -- the r422 P7.7 R421-FIX CANDIDATE
in-image proof. Runs INSIDE the image build (byte-staged, not
arg-templated). Proves against the image's OWN INSTALLED bytes: the
3-FILE overlay (the r421 kit adapter + the NEW sched_kv_config_handoff
wheel hook + the platform _WHEEL_HOOKS entry) installed byte-identical
to the staged committed bytes; the EIGHT inherited kit md5s (the
r387-proven 6 + the detector + the shadow == the p74s kit bytes, both
the r418 tenth-defect fix); the converged-repair forms live (r389 walk
+ r390 third class + r393 itemsize + r396 per-attention-group + r398
the mamba pool-view fix + r400 the block-outermost stride-law fix +
r402 the per-layer seed-sizing fix + r405 the load-path byte-view fix +
r407 the load-side seed-expectation fix + the r410 FA2-pool view +
fail-loud refusal + detector pair-row guard + the r412 ninth-defect
detector fix + THE r418 TENTH-DEFECT FIX [the detector publishes the
certified page views keyed by data pointer + the shadow's ptrs branch
consumes them] + THE R421 WRONG-SLOT-PLAN FIX [the NEW wheel hook
attaches the ORIGINAL unflattened worker config as
arc_worker_kv_cache_config, the upstream flatten STANDING -- NOT a
backport of 43c1db8c, first released v0.35.0; the adapter's
scheduler-role walk reads the handoff and FAILS LOUD on the unhooked
flatten]) with the 27 stale forms PROVEN GONE (the stale-image
refusal: 16 carried adapter + the retired p74s FLATTENED-config walk
loop [the r420 wrong-slot-plan defect] + 9 detector + 1 shadow [the
convicted stride-blind from-ptr line]); THE TWO-READER LAW: the 383
positive forms at expected counts, this str.count census counting
OCCURRENCES where the ship's grep -cF block counts MATCHING LINES --
both numbers derived per pin, 0 divergences in this set; the AST
structure census; the r398 + r400 + r402 + r405 + r407 + r410 ORDERING
LAWS (carried) + THE r412 DETECTOR ORDERING LAW (carried) + THE r418
DETECTOR + SHADOW ORDERING LAWS (carried) + THE R421 HOOK-ORDER CHAIN
(the new hook's every structural form in its committed source order,
each link anchored on its neighbour); py_compile clean over the whole
kit + the NEW hook + the platform; the import smoke (the kit module
imports through the ENGINE path, the new symbols live) + the inherited
registration/adapter chain + THE DETECTOR ROUTE PROOF + THE PUBLISH
PROOF + THE SHADOW ROUTE PROOF + THE R418 HANDSHAKE + the r372
idx-dtype resolver + THE ITEMSIZE PROBE + THE HANDOFF SLICE (the r422
offline proof's own 47-check region embedded VERBATIM with its 7
P74T_HANDOFF markers: both install routes in fresh processes, the
handoff identity, the scheduler-role walk through the REAL connector
factory + THE SINGLETON-MUTATION LAW, the fail-loud on the unhooked
flatten, the dense-lane walk identity). CPU-only (no device
dependency; --network none safe)."""

import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74t_st")

# 1) the byte law: the staged files installed byte-identical (2 files)
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 3, "manifest files {} != 3 (the r421 overlay: the adapter + the hook + the platform)".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(rel, got, man[rel])
print("P74T_BYTES_OK 3 files installed byte-identical (the r421"
      " kit adapter md5 {} + the NEW sched_kv_config_handoff wheel"
      " hook md5 {} + the platform md5 {} [+1 _WHEEL_HOOKS"
      " entry])".format(
          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py").read_bytes()).hexdigest(),
          hashlib.md5((SP / "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py").read_bytes()).hexdigest(),
          hashlib.md5((SP / "vllm_gaudi/xpu/platform.py").read_bytes()).hexdigest()))

# 2) the EIGHT inherited kit md5s (the r387-proven 6 + the detector
#    + the shadow == the p74s kit bytes, both the r418 tenth-defect
#    fix; the adapter leaves the inherited set for the overlay, its
#    installed md5 + the hook's + the platform's proven by the byte
#    law above; a corrupted base refuses here)
INHERITED = [
    ("vllm_gaudi/xpu/patches/lmcache_hma_connector.py",
     "8348b5bbf3d1ea1d318594d2e7740ccf"),
    ("vllm_gaudi/xpu/patches/mamba_lmcache_glue.py",
     "631473074ec3ac3a4e2ef5c3226f534e"),
    ("vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py",
     "fcfd5db732ca318f8b24ff5a2f82e06c"),
    ("vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py",
     "04408d2e12cbdd8587cac4633624b7bc"),
    ("vllm_gaudi/xpu/patches/lmcint/__init__.py",
     "1f3e97d33cc8c0875c68138ff44b2e4b"),
    ("vllm_gaudi/xpu/patches/lmcint/utils.py",
     "b5300ee017ce5e3c833b0d438372066b"),
    ("vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py",
     "563832177444610436af5d15639ed46c"),
    ("vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py",
     "6c4dd9f4372b895a8bfa7811b3ab9619"),
]
for rel, want in INHERITED:
    p = SP / rel
    assert p.is_file(), "missing inherited kit file {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == want, "INHERITED KIT DRIFTED {}: {} != {}".format(rel, got, want)
print("P74T_INHERITED_OK the 8 inherited kit files byte-identical (the"
      " r387-proven 6 + the detector + the shadow == the p74s kit bytes"
      " [the r418 tenth-defect fix] -- the overlay is 3 files: the"
      " adapter + the NEW hook + the platform, their installed md5s"
      " proven by the byte law above)")

# 3) THE LIVE WIRING-FORM ASSERT: the converged set + THE R421 FIX
#    present in the INSTALLED modules, the stale forms GONE (byte-form
#    keys, never bare tokens)
KQA = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
KQD = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
text = KQA.read_text(encoding="utf-8")
text2 = KQD.read_text(encoding="utf-8")
KTS = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"
text3 = KTS.read_text(encoding="utf-8")
KHK = SP / "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py"
text4 = KHK.read_text(encoding="utf-8")
KPF = SP / "vllm_gaudi/xpu/platform.py"
text5 = KPF.read_text(encoding="utf-8")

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
    ('the r421 handoff attribute constant (the same literal in the hook)', '_ARC_WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"', 1),
    ('the r421 walk-source initializer (the no-handoff default)', '_arc_walk_source = "scheduler-config"', 1),
    ('the r421 walked-config initializer', '_walk_kv_cache_config = kv_cache_config', 1),
    ('the r421 scheduler-role handoff read gate', 'if role == KVConnectorRole.SCHEDULER and kv_cache_config is not None:', 1),
    ('the r421 handoff getattr head', '_arc_handoff = getattr(', 1),
    ('the r421 handoff getattr tail (the attribute + the None default)', 'kv_cache_config, _ARC_WORKER_CONFIG_ATTR, None', 1),
    ('the r421 handoff-present gate', 'if _arc_handoff is not None:', 1),
    ('the r421 walked-config switch', '_walk_kv_cache_config = _arc_handoff', 1),
    ('the r421 walk-source switch (the handoff announce value the live leg greps)', '_arc_walk_source = "handoff"', 1),
    ('the r421 walk loop over the WALKED config', 'for g_idx, group in enumerate(_walk_kv_cache_config.kv_cache_groups):', 1),
    ('the r421 record-correction comment head', '# failure mode). arc r421 RECORD CORRECTION: the old', 1),
    ('the r421 fail-loud ValueError head (the live leg ABSENCE needle)', '"arc r421: LMCache scheduler-role walk classified "', 1),
    ("the r421 fail-loud 'NO full-attention group' leg", 'and not fa_group_ids', 1),
    ("the r421 fail-loud 'no wrapper group left' leg", 'isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)', 1),
    ('the r421 fail-loud text names the convicted plan', '"MAMBA group-0 slot plan (the r420 wrong-slot-plan "', 1),
    ('the r421 fail-loud text cites the hook module (the cross-file law)', '"from patches/sched_kv_config_handoff.py) never "', 1),
    ('the r421 fail-loud tail (the refuse-to-run sentence)', '"defect). Fix the wheel hook; do not run this lane."', 1),
    ('the r421 walk-source INFO format head (the live leg PRESENCE needle)', '"LMCache scheduler walk source=%s (fa_gidx=%d "', 1),
    ('the r421 walk-source INFO format tail', '"fa_gidxs=%s idx_layers=%d)",', 1),
    ('the r421 coverage remainder (adapter line 2273; the count law 26 -> 27)', 'if (', 27),
    ('the r421 coverage remainder (adapter line 2274; the count law 1 -> 4)', 'role == KVConnectorRole.SCHEDULER', 4),
    ('the r421 coverage remainder (adapter line 2275)', 'and idx_names', 1),
    ('the r421 coverage remainder (adapter line 2277)', 'and not any(', 1),
    ('the r421 coverage remainder (adapter line 2279)', 'for g in _walk_kv_cache_config.kv_cache_groups', 1),
    ('the r421 coverage remainder (adapter line 2282; the count law 27 -> 28)', 'raise ValueError(', 28),
    ('the r421 coverage remainder (adapter line 2284)', 'f"{len(idx_names)} idx layers but NO full-attention "', 1),
    ('the r421 coverage remainder (adapter line 2285)', '"group, and the walked config holds no "', 1),
    ('the r421 coverage remainder (adapter line 2286)', '"UniformTypeKVCacheSpecs wrapper -- the walk consumed "', 1),
    ('the r421 coverage remainder (adapter line 2287)', '"the FLATTENED scheduler kv_cache_config and the "', 1),
    ('the r421 coverage remainder (adapter line 2288)', 'f"worker-config handoff ({_ARC_WORKER_CONFIG_ATTR} "', 1),
    ('the r421 coverage remainder (adapter line 2290)', '"arrived. Every attention store/load would use the "', 1),
    ('the r421 coverage remainder (adapter line 2295; the count law 27 -> 28)', 'logger.info(', 28),
    ('the r421 coverage remainder (adapter line 2298)', '_arc_walk_source,', 1),
    ('the r421 coverage remainder (adapter line 2299; the count law 5 -> 6)', 'self._fa_group_idx,', 6),
    ('the r421 coverage remainder (adapter line 2300; the count law 1 -> 2)', 'fa_group_ids,', 2),
    ('the r421 coverage remainder (adapter line 2301; the count law 1 -> 2)', 'len(idx_names),', 2),
]
for label, form, want in FORMS_AD:
    got = text.count(form)
    assert got == want, "kit form {} count {} != {} ({!r})".format(label, got, want, form)
FORMS_DE = [
    ('the r410 detector comment head', 'arc r410: the OLD t.is_contiguous() gate here rejected', 1),
    ('the r410 reformed outer guard', 'if (t.dim() == 5 and int(t.shape[0]) >= 16 and int(t.shape[3]) == 2', 1),
    ('the r410 stride read', '_s = t.stride()', 1),
    ('the r410 head-size capture', '_hs = int(t.shape[4])', 1),
    ('the r410 strided= announce form', 'strided={not t.is_contiguous()}', 1),
    ('the r410 header lane-class line', 'BLNHC-strided on the r410 FlashAttention-wrapper lane', 1),
    ('the r410 pitch-free line', 'the page pitch (stride0) stays free -- the', 1),
    ('the r410 admitted-class line', 'the pair-row class the', 1),
    ('the r410 advanced-indexing line', 'advanced indexing is stride-true for', 1),
    ('the r410 banked-geometry class line', "the qwen4 FlashAttention wrapper's BLNHC strided views", 1),
    ('the r410 stock-fallback naming line', 'dropped the lane back onto stock', 1),
    ('the r410 salad-conviction line', 'layout-wrong transfer the r394f/r409b salad class', 1),
    ('the r412 ninth-defect comment head', 'arc r412 (the ninth defect, located live at r394g): the', 1),
    ('the r412 register-time recovery cite', 'initialize_kvcaches_ptr ->', 1),
    ('the r412 recovery op cite', 'attempt_permute_to_contiguous_view, gpu_connectors.py:145)', 1),
    ('the r412 recovery law line', 're-sorts the strided kit views BEFORE discover() ever sees', 1),
    ('the r412 sort-move line', 'descending stride sort moves NH dim-2 -> dim-1', 1),
    ('the r412 nh2 flag', '_nh2 = int(_s[1]) == 2 * _hs', 1),
    ('the r412 nh1 flag', '_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1', 1),
    ('the r412 disjunction gate', 'and (_nh2 or _nh1):', 1),
    ('the r412 metadata-only canonicalization', 'kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]', 1),
    ('the r412 recovered-form tag', '_form = "dim1rec"', 1),
    ('the r412 announce form= tail', 'f"form={_form})",', 1),
    ('the r412 honest-correction tail', 'the register-time recovery proved otherwise,', 1),
    ('the r412 header dim-2 line', 'NH at dim 2 (the view', 1),
    ('the r412 header dim-1 line', 'NH at dim 1 (the', 1),
    ('the r412 header canonicalization line', 'dim-1 form back with a metadata-only permute', 1),
    ('the r412 header residual-reshape law', 'residual reshape canonicalization only ever sees contiguous', 1),
    ('the r412 nh2-keeps-triple law', '_nh2 keeps the r410 triple', 1),
    ('the r412 order law line', 'A contiguous dim-1 form satisfies BOTH flags; _nh2', 1),
    ("the lmcache_native import (the registry's shared object)", 'import lmcache.lmcache_native as lmcache_native', 1),
    ('the r418 rewrap of the r412 correction note', 'the pointer. r412 correction: this note originally', 1),
    ('the r418 tenth-defect comment head', 'arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.', 1),
    ('the r418 connector-cite line', 'xpu_connectors.py:130) and hands THAT to', 1),
    ('the r418 live-form law line', 'multi_layer_kv_transfer -- the live form is always ptrs (the r394i', 1),
    ('the r418 registry attr', '_REG_ATTR = "_arc_pool_page_views"', 1),
    ('the r418 registry getter def', 'def _arc_pool_registry():', 1),
    ('the r418 registry read', 'reg = getattr(lmcache_native, _REG_ATTR, None)', 1),
    ('the r418 registry create', 'setattr(lmcache_native, _REG_ATTR, reg)', 1),
    ('the r418 publish function def', 'def _arc_publish_pool_views(kv_caches, bs):', 1),
    ('the r418 page-view reshape', 'page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))', 1),
    ('the r418 copy refusal head', 'arc r418: the page-view reshape COPIED (data_ptr ', 1),
    ('the r418 copy refusal tail', 'publish a third buffer to the transfer registry', 1),
    ('the r418 registry write', 'reg[int(x.data_ptr())] = page', 1),
    ('the r418 publish def + call', '_arc_publish_pool_views(kv_caches, bs)', 2),
    ('the r418 publish comment', 'arc r418: publish the certified views -- the', 1),
    ('the r418 correction note head', '(r418 correction: that holds ONLY for the', 1),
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
    ('the p74s walk loop over the FLATTENED scheduler config (the r420 wrong-slot-plan defect, retired at r421)', 'for g_idx, group in enumerate(kv_cache_config.kv_cache_groups):'),
]
for label, form in GONE_FORMS_AD:
    got = text.count(form)
    assert got == 0, ("STALE KIT FORM STILL PRESENT: {} count {} --"
                      " this image would re-die the r392/r394/r394b"
                      " class at the first fp8-KV register / mamba"
                      " pool view / mamba page-stride".format(label, got))
GONE_FORMS_DE = [
    ('the p74p contiguity gate (the r409b GUARD-IN conviction)', 't.is_contiguous() and int(t.shape[0]) >= 16'),
    ('the p74p header contiguity-only line', 'contiguous zero-copy 5-D view'),
    ('the p74p header canonicalize tail', 'canonicalizes via reshape (contiguous => view).'),
    ('the p74p one-line announce tail (no strided=)', 'TWO=2 HS={int(t.shape[4])})",'),
    ('the r410 pair-row stride triple', 'int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs'),
    ('the r410 header no-canonicalize line', 'r410 strided class always arrives with NH already at dim 2, so the'),
    ('the r410 silent-copy-law tail', 'the r396 silent-copy law cannot fire here.'),
    ('the p74r r412 note head (the line the r418 rewrap retired)', 'any pitch. (r412 correction: this note originally'),
    ('the r412 honest-correction note head (the p74r line form, rewrapped at r418)', '(r412 correction: this note originally'),
]
for label, form in GONE_FORMS_DE:
    got = text2.count(form)
    assert got == 0, ("STALE DETECTOR FORM STILL PRESENT: {} count {} --"
                      " this image would re-die the r394f/r409b salad"
                      " class (the unviewed-pool transfer)".format(label, got))
FORMS_TS = [
    ('the r43 header', 'arc r43 (2026-10-29): TWO_HS interleaved-pool branch for the torch-baseline', 1),
    ('the r43 source-override law', 'Source-override kit file (p41b exec_module pattern); the installed', 1),
    ('the TWO_HS format pin', '_TWO_HS = int(EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)', 1),
    ('the H2D direction pin', '_H2D = int(TransferDirection.H2D)', 1),
    ('the format pass-through guard', 'if fmt != _TWO_HS or block_size <= 0:', 1),
    ('the layer shape derivation', 'layer_shape = (num_blocks, block_size, 2, hidden_size)', 1),
    ('the block index derivation', 'block_indices = valid_slots // block_size', 1),
    ('the block offset derivation', 'block_offsets = valid_slots % block_size', 1),
    ('the h2d flag', 'h2d = int(direction) == _H2D', 1),
    ('the presence announce', '"[r43xfer] TWO_HS interleaved branch live: "', 1),
    ('the list-form branch', 'paged = key_value_ptrs[layer_id]', 1),
    ('the store source view', 'src = key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1)', 1),
    ('the h2d store index', 'paged[block_indices, block_offsets, :, :] = src.to(paged_memory_device, non_blocking=False)', 1),
    ('the d2h load index', 'gathered = paged[block_indices, block_offsets, :, :].to(kv_device, non_blocking=False)', 1),
    ('the load writeback', 'key_value[:, layer_id, valid_mask_kv, :] = gathered.transpose(0, 1)', 1),
    ('the orig capture', '_ORIG = mod.multi_layer_kv_transfer', 1),
    ('the from-ptr install capture', '_TENSOR_FROM_PTR = mod._tensor_from_ptr', 1),
    ("the install global decl (the second hand-authored r418 candidate this run reclassified: the OLD shadow's _install already declared it)", 'global _ORIG, _TENSOR_FROM_PTR', 1),
    ('the install hook', 'mod.multi_layer_kv_transfer = _arc_multi_layer_kv_transfer', 1),
    ('the r418 tenth-defect comment head', 'arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The', 1),
    ('the r418 connector-cite line', 'uint64 pointer tensor at register time (xpu_connectors.py:130) and passes', 1),
    ('the r418 lmcache_native import', 'import lmcache.lmcache_native as lmcache_native', 1),
    ('the r418 from-ptr capture slot', '_TENSOR_FROM_PTR = None', 1),
    ('the r418 unregistered flag', '_UNREGISTERED_WARNED = False', 1),
    ('the r418 registry attr', '_REG_ATTR = "_arc_pool_page_views"', 1),
    ('the r418 registry getter def', 'def _arc_pool_registry():', 1),
    ('the r418 registry read', 'reg = getattr(lmcache_native, _REG_ATTR, None)', 1),
    ('the r418 registry create', 'setattr(lmcache_native, _REG_ATTR, reg)', 1),
    ('the r418 page-view function def', 'def _arc_page_view(ptr, layer_shape, dtype, device):', 1),
    ('the r418 unregistered global decl', 'global _UNREGISTERED_WARNED', 1),
    ('the r418 registry lookup', 'page = _arc_pool_registry().get(ptr)', 1),
    ('the r418 fallback announce', '"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "', 1),
    ('the r418 fallback return', 'return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)', 1),
    ('the r418 shape guard', 'if tuple(page.shape) != tuple(layer_shape):', 1),
    ('the r418 refusal head', '"arc r418: the registered page view "', 1),
    ('the r418 refusal tail', '"refusing the transfer"', 1),
    ('the r418 certified-view comment', 'arc r418: the registered stride-true view, never the', 1),
    ('the r418 page-view consumption', 'paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)', 1),
]
for label, form, want in FORMS_TS:
    got = text3.count(form)
    assert got == want, "shadow form {} count {} != {} ({!r})".format(label, got, want, form)
GONE_FORMS_TS = [
    ('the p74r stride-blind from-ptr reconstruction (the tenth defect)', 'paged = _TENSOR_FROM_PTR(ptr, layer_shape, key_value.dtype, paged_memory_device)'),
]
FORMS_HK = [
    ('the wraps dependency', 'import functools', 1),
    ('the fork logger tree (the vllm plugin logger law)', 'logger = init_logger("vllm.platforms.arc")', 1),
    ('the handoff attribute literal (the same literal in the adapter)', 'WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"', 1),
    ('the idempotence marker', '_HOOK_MARKER = "_arc_r421_handoff"', 1),
    ('the install entry (the name both platform routes call)', 'def _install(mod) -> None:', 1),
    ('the wrap target read (the wheel function this hook wraps)', 'fn = getattr(mod, "generate_scheduler_kv_cache_config", None)', 1),
    ('the wheel-drift gate', 'if fn is None:', 1),
    ('the wheel-drift refusal head', '"sched_kv_config_handoff: target module has no "', 1),
    ('the idempotence gate', 'if getattr(fn, _HOOK_MARKER, False):', 1),
    ("the transparent wrapper (the wheel function's name + docstring kept)", '@functools.wraps(orig)', 1),
    ('the wrapper def', 'def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):', 1),
    ('the wheel function called first (the upstream flatten stands)', 'cfg = orig(kv_cache_configs, *args, **kwargs)', 1),
    ('the empty-list pass-through gate', 'if not kv_cache_configs:', 1),
    ('THE HANDOFF (the unflattened worker config attached to the scheduler config)', 'setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])', 1),
    ('the loud seam', 'except Exception as e:  # noqa: BLE001', 1),
    ('the attach-refusal head', '"arc r421: sched_kv_config_handoff could not attach "', 1),
    ('the refusal raise chained to its cause (the loud seam stays diagnosable)', ') from e', 1),
    ('the attach-refusal raise', 'raise RuntimeError(', 1),
    ('the logger import (the fork logger tree)', 'from vllm.logger import init_logger', 1),
    ('the original wheel function kept (the wrap delegates to it)', 'orig = fn', 1),
    ('the wheel-drift refusal raise', 'raise AttributeError(', 1),
    ('the two pass-through / return sites of the wrapper', 'return cfg', 2),
    ('the attribute read by the setattr and by the announce (the count law)', 'WORKER_CONFIG_ATTR,', 2),
    ('the wrapper marked (the idempotence the second install route reads)', 'setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)', 1),
    ('THE INSTALL (the module attribute replaced)', 'mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg', 1),
    ('the wrap announce (the live leg PRESENCE needle)', '"arc r421: generate_scheduler_kv_cache_config wrapped -- worker "', 1),
    ('the r421 hook surface-census remainder (hook line 33)', 'from __future__ import annotations', 1),
    ('the r421 hook surface-census remainder (hook line 59)', '"generate_scheduler_kv_cache_config (wheel drift -- re-survey "', 1),
    ('the r421 hook surface-census remainder (hook line 60)', '"before re-pointing this hook)"', 1),
    ('the r421 hook surface-census remainder (hook line 63)', 'return', 5),
    ('the r421 hook surface-census remainder (hook line 80)', 'try:', 1),
    ('the r421 hook surface-census remainder (hook line 85)', 'f"{WORKER_CONFIG_ATTR} to the scheduler KVCacheConfig "', 1),
    ('the r421 hook surface-census remainder (hook line 86)', 'f"({e!r}) -- the lmcint scheduler walk would use the "', 1),
    ('the r421 hook surface-census remainder (hook line 87)', '"FLATTENED config and misaddress every attention "', 1),
    ('the r421 hook surface-census remainder (hook line 88)', '"store/load (the r420 wrong-slot-plan defect)"', 1),
    ('the r421 hook surface-census remainder (hook line 94)', 'logger.info(', 1),
    ('the r421 hook surface-census remainder (hook line 96)', '"config handoff attached as %s",', 1),
]
FORMS_PF = [
    ('the _WHEEL_HOOKS entry 1/11: vllm.v1.worker.mamba_utils <- patches.mamba_lmcache_glue', '("vllm.v1.worker.mamba_utils", "mamba_lmcache_glue")', 1),
    ('the _WHEEL_HOOKS entry 2/11: vllm.v1.worker.gpu.model_states.mamba_hybrid <- patches.mamba_hybrid_snap_glue', '("vllm.v1.worker.gpu.model_states.mamba_hybrid", "mamba_hybrid_snap_glue")', 1),
    ('the _WHEEL_HOOKS entry 3/11: vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector <- patches.lmcache_hma_connector', '("vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector", "lmcache_hma_connector")', 1),
    ('the _WHEEL_HOOKS entry 4/11: lmcache.v1.gpu_connector.kv_format.detectors.vllm <- patches.lmcint.lmc_kvfmt_detector', '("lmcache.v1.gpu_connector.kv_format.detectors.vllm", "lmcint.lmc_kvfmt_detector")', 1),
    ('the _WHEEL_HOOKS entry 5/11: lmcache.v1.platform.torch_ops <- patches.lmcint.lmc_twohs_transfer', '("lmcache.v1.platform.torch_ops", "lmcint.lmc_twohs_transfer")', 1),
    ('the _WHEEL_HOOKS entry 6/11: vllm.v1.core.sched.scheduler <- patches.sched_tail_split', '("vllm.v1.core.sched.scheduler", "sched_tail_split")', 1),
    ('the _WHEEL_HOOKS entry 7/11: vllm.v1.attention.backends.turboquant_attn <- patches.tq_spec_fix', '("vllm.v1.attention.backends.turboquant_attn", "tq_spec_fix")', 1),
    ('the _WHEEL_HOOKS entry 8/11: vllm.utils.torch_utils <- patches.mx_dtype_map', '("vllm.utils.torch_utils", "mx_dtype_map")', 1),
    ('the _WHEEL_HOOKS entry 9/11: vllm.v1.kv_cache_interface <- patches.mx_kv_mode', '("vllm.v1.kv_cache_interface", "mx_kv_mode")', 1),
    ('the _WHEEL_HOOKS entry 10/11: vllm.distributed.kv_transfer.kv_connector.factory <- patches.lmc_mx_boot_gate', '("vllm.distributed.kv_transfer.kv_connector.factory", "lmc_mx_boot_gate")', 1),
    ('the _WHEEL_HOOKS entry 11/11: vllm.v1.engine.core <- patches.sched_kv_config_handoff (NEW at r421)', '("vllm.v1.engine.core", "sched_kv_config_handoff")', 1),
    ('the patch loader def (the standalone sub-package route)', 'def _load_wheel_patch(patch_name: str):', 1),
    ('the top-level patch import route (the hook has no dot)', 'return import_module(f"vllm_gaudi.xpu.patches.{patch_name}")', 1),
    ("the finder's target set read off the hook table", 'self._targets = {t for t, _ in _WHEEL_HOOKS}', 1),
    ('the exec-wrap route: the patch name looked up per target', 'patch_name = dict(_WHEEL_HOOKS)[fullname]', 1),
    ('the exec-wrap route: the patch module loaded', 'patch = _load_wheel_patch(patch_name)', 1),
    ('the exec-wrap route: the install call', 'patch._install(module)', 1),
    ('the exec-wrap route: the OK line', '"ArcXpuPlatform: wheel hook %s <- patches.%s OK",', 1),
    ('the exec-wrap route: the FAILED line (the live leg ABSENCE needle)', '"ArcXpuPlatform: wheel hook %s <- patches.%s FAILED: %r", fullname, patch_name, e)', 1),
    ('the installer def (register-time, every vllm process)', 'def _install_wheel_hooks() -> None:', 1),
    ('the finder installed at the meta-path head', 'sys.meta_path.insert(0, _WheelHookFinder())', 1),
    ('the already-imported route: the table walk', 'for target, patch_name in _WHEEL_HOOKS:', 1),
    ('the already-imported route: the install call', '_load_wheel_patch(patch_name)._install(mod)', 1),
    ('the already-imported route: the FAILED line (the live leg ABSENCE needle)', '"ArcXpuPlatform: in-place wheel hook %s <- patches.%s FAILED: %r",', 1),
]
for label, form in GONE_FORMS_TS:
    got = text3.count(form)
    assert got == 0, ("STALE SHADOW FORM STILL PRESENT: {} count {} --"
                      " this image would re-fire the tenth-defect"
                      " stride-loss class (the from-ptr"
                      " reconstruction)".format(label, got))
for label, form, want in FORMS_HK:
    got = text4.count(form)
    assert got == want, "hook form {} count {} != {} ({!r})".format(label, got, want, form)
for label, form, want in FORMS_PF:
    got = text5.count(form)
    assert got == want, "platform form {} count {} != {} ({!r})".format(label, got, want, form)
print("P74T_KIT_FORM_OK the converged set + THE R421 WRONG-SLOT-PLAN FIX"
      " live in the installed kit (410 forms at expected counts, THE"
      " TWO-READER LAW: this str.count census counts OCCURRENCES where"
      " the ship's grep -cF block counts MATCHING LINES -- both numbers"
      " derived per pin, 0 divergences in this set: the 383 positive"
      " [adapter 237: 201 carried + 19 NEW r421 + 17 coverage-remainder;"
      " hook 37: 26 curated + 11 surface-remainder; platform 24: the"
      " 11-entry _WHEEL_HOOKS census incl. the r421 entry + 13"
      " installer-route forms; detector 47; shadow 38] + the 27 stale"
      " GONE [adapter 17: 16 r419-era + the retired p74s FLATTENED-config"
      " walk loop -- the r420 wrong-slot-plan defect; detector 9; shadow"
      " 1 -- the convicted stride-blind from-ptr reconstruction])")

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
print("P74T_AST_OK the connector's 8 methods + the module-level engine"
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

def before3(a, b):
    ia = text3.index(a)
    ib = text3.index(b)
    assert ia < ib, "shadow order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)

def before4(a, b):
    ia = text4.index(a)
    ib = text4.index(b)
    assert ia < ib, "hook order law broke: {!r} ({}) !< {!r} ({})".format(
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
print("P74T_R398_ORDER_OK the r398 ordering chains live (the register"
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
print("P74T_R400_ORDER_OK the r400 ordering chains live (the exact"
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
print("P74T_R402_ORDER_OK the r402 ordering chains live (the get_shape"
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
print("P74T_R405_ORDER_OK the r405 ordering chains live (the sixth-"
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
print("P74T_R407_ORDER_OK the r407 ordering chains live (the"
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
print("P74T_R410_ORDER_OK the r410 ADAPTER ordering chains live (the"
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
print("P74T_R412_ORDER_OK the r412 detector ordering chains live (the"
      " header lane-class line before the function; the r410 comment"
      " before the stride read before the r412 ninth-defect comment"
      " before the _nh2 flag before the _nh1 flag before the"
      " disjunction gate before the metadata-only canonicalization"
      " before the bs resolve before the announce -- the strided= tail"
      " before the form= tail, the form= LAST)")

# 4h) THE r418 ORDERING LAWS (the tenth-defect fix, BOTH kit halves --
#     text-offset level, the COMPLETE chain: every r418 form in its
#     committed source order, each link anchored on its neighbour -- a
#     reorder that keeps every form but breaks a link refuses the build)
# the detector half: the import -> the tenth-defect comment head -> the
# connector cite -> the live-form law -> the registry attr -> the getter
# def -> the registry read -> the registry create -> the publish def ->
# the page-view reshape -> the copy refusal -> the registry write -> the
# correction note -> the r412 note rewrap -> the honest-correction tail
# -> the publish comment -> the strided= announce -> the form= tail
before2("import lmcache.lmcache_native as lmcache_native",
        "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.")
before2("arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.",
        "xpu_connectors.py:130) and hands THAT to")
before2("xpu_connectors.py:130) and hands THAT to",
        "multi_layer_kv_transfer -- the live form is always ptrs (the r394i")
before2("multi_layer_kv_transfer -- the live form is always ptrs (the r394i",
        '_REG_ATTR = "_arc_pool_page_views"')
before2('_REG_ATTR = "_arc_pool_page_views"',
        "def _arc_pool_registry():")
before2("def _arc_pool_registry():",
        "reg = getattr(lmcache_native, _REG_ATTR, None)")
before2("reg = getattr(lmcache_native, _REG_ATTR, None)",
        "setattr(lmcache_native, _REG_ATTR, reg)")
before2("setattr(lmcache_native, _REG_ATTR, reg)",
        "def _arc_publish_pool_views(kv_caches, bs):")
before2("def _arc_publish_pool_views(kv_caches, bs):",
        "page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))")
before2("page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))",
        "arc r418: the page-view reshape COPIED (data_ptr ")
before2("arc r418: the page-view reshape COPIED (data_ptr ",
        "publish a third buffer to the transfer registry")
before2("publish a third buffer to the transfer registry",
        "reg[int(x.data_ptr())] = page")
before2("reg[int(x.data_ptr())] = page",
        "(r418 correction: that holds ONLY for the")
before2("(r418 correction: that holds ONLY for the",
        "the pointer. r412 correction: this note originally")
before2("the pointer. r412 correction: this note originally",
        "the register-time recovery proved otherwise,")
before2("the register-time recovery proved otherwise,",
        "arc r418: publish the certified views -- the")
before2("arc r418: publish the certified views -- the",
        "strided={not t.is_contiguous()}")
before2("strided={not t.is_contiguous()}",
        'f"form={_form})",')
print("P74T_R418_DET_ORDER_OK the r418 detector ordering chain live:"
      " the import -> the tenth-defect comment -> the connector cite ->"
      " the live-form law -> the registry attr -> the getter -> the"
      " registry read -> the registry create -> the publish def -> the"
      " page-view reshape -> the copy refusal -> the registry write ->"
      " the correction note -> the r412 note rewrap -> the"
      " honest-correction tail -> the publish comment -> the announce")
# the shadow half: the r43 header -> the tenth-defect comment head -> the
# connector cite -> the import -> the from-ptr capture slot -> the
# unregistered flag -> the registry attr -> the getter def -> the registry
# read -> the registry create -> the page-view def -> the unregistered
# global decl -> the registry lookup -> the fallback announce -> the
# fallback return -> the shape guard -> the refusal -> [the r43 body] ->
# the certified-view comment -> the consumption -> the store source view
before3("arc r43 (2026-10-29): TWO_HS interleaved-pool branch for the torch-baseline",
        "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The")
before3("arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The",
        "uint64 pointer tensor at register time (xpu_connectors.py:130) and passes")
before3("uint64 pointer tensor at register time (xpu_connectors.py:130) and passes",
        "import lmcache.lmcache_native as lmcache_native")
before3("import lmcache.lmcache_native as lmcache_native",
        "_TENSOR_FROM_PTR = None")
before3("_TENSOR_FROM_PTR = None",
        "_UNREGISTERED_WARNED = False")
before3("_UNREGISTERED_WARNED = False",
        '_REG_ATTR = "_arc_pool_page_views"')
before3('_REG_ATTR = "_arc_pool_page_views"',
        "def _arc_pool_registry():")
before3("def _arc_pool_registry():",
        "reg = getattr(lmcache_native, _REG_ATTR, None)")
before3("reg = getattr(lmcache_native, _REG_ATTR, None)",
        "setattr(lmcache_native, _REG_ATTR, reg)")
before3("setattr(lmcache_native, _REG_ATTR, reg)",
        "def _arc_page_view(ptr, layer_shape, dtype, device):")
before3("def _arc_page_view(ptr, layer_shape, dtype, device):",
        "global _UNREGISTERED_WARNED")
before3("global _UNREGISTERED_WARNED",
        "page = _arc_pool_registry().get(ptr)")
before3("page = _arc_pool_registry().get(ptr)",
        '"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "')
before3('"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "',
        "return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)")
before3("return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)",
        "if tuple(page.shape) != tuple(layer_shape):")
before3("if tuple(page.shape) != tuple(layer_shape):",
        '"arc r418: the registered page view "')
before3('"arc r418: the registered page view "',
        '"refusing the transfer"')
before3('"refusing the transfer"',
        "paged = key_value_ptrs[layer_id]")
before3("paged = key_value_ptrs[layer_id]",
        "arc r418: the registered stride-true view, never the")
before3("arc r418: the registered stride-true view, never the",
        "paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)")
before3("paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)",
        "src = key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1)")
print("P74T_R418_SHADOW_ORDER_OK the r418 shadow ordering chain live:"
      " the r43 header -> the tenth-defect comment -> the connector cite"
      " -> the import -> the capture slot -> the unregistered flag -> the"
      " registry attr -> the getter -> the registry read -> the registry"
      " create -> the page-view def -> the unregistered decl -> the"
      " registry lookup -> the fallback announce -> the fallback return"
      " -> the shape guard -> the refusal -> the list-form branch -> the"
      " certified-view comment -> the consumption -> the store source")

# 4i) THE R421 HOOK-ORDER CHAIN (the wrong-slot-plan fix's NEW wheel
#     hook, text-offset level: the COMPLETE chain, every structural
#     form in its committed source order, each link anchored on its
#     neighbour -- a reorder that keeps every form but breaks a link
#     refuses the build)
before4("from __future__ import annotations", "import functools")
before4("import functools", 'logger = init_logger("vllm.platforms.arc")')
before4('logger = init_logger("vllm.platforms.arc")',
        'WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"')
before4('WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"',
        '_HOOK_MARKER = "_arc_r421_handoff"')
before4('_HOOK_MARKER = "_arc_r421_handoff"', "def _install(mod) -> None:")
before4("def _install(mod) -> None:",
        'fn = getattr(mod, "generate_scheduler_kv_cache_config", None)')
before4('fn = getattr(mod, "generate_scheduler_kv_cache_config", None)',
        "if fn is None:")
before4("if fn is None:", "raise AttributeError(")
before4("raise AttributeError(", "if getattr(fn, _HOOK_MARKER, False):")
before4("if getattr(fn, _HOOK_MARKER, False):", "orig = fn")
before4("orig = fn", "@functools.wraps(orig)")
before4("@functools.wraps(orig)",
        "def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):")
before4("def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):",
        "cfg = orig(kv_cache_configs, *args, **kwargs)")
before4("cfg = orig(kv_cache_configs, *args, **kwargs)", "if not kv_cache_configs:")
before4("if not kv_cache_configs:", "try:")
before4("try:", "setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])")
before4("setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])",
        "except Exception as e:  # noqa: BLE001")
before4("except Exception as e:  # noqa: BLE001", "raise RuntimeError(")
before4("raise RuntimeError(",
        "setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)")
before4("setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)",
        "mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg")
before4("mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg",
        "logger.info(")
before4("logger.info(",
        '"arc r421: generate_scheduler_kv_cache_config wrapped -- worker "')
before4('"arc r421: generate_scheduler_kv_cache_config wrapped -- worker "',
        '"config handoff attached as %s",')
print("P74T_R421_ORDER_OK the r421 hook ordering chain live (the future"
      " import -> functools -> the logger init -> the handoff literal ->"
      " the idempotence marker -> the install def -> the target read ->"
      " the wheel-drift gate -> the AttributeError raise -> the"
      " idempotence gate -> the orig capture -> the wraps decorator ->"
      " the wrapper def -> the wheel call FIRST (the upstream flatten"
      " stands) -> the empty-list gate -> THE HANDOFF try/setattr -> the"
      " loud seam -> the RuntimeError raise -> the wrapper marked -> THE"
      " INSTALL -> the wrap announce)")

# 5) py_compile the overlay + the hook + the platform + the whole kit tree
py_compile.compile(str(KQA), doraise=True)
py_compile.compile(str(KQD), doraise=True)
py_compile.compile(str(KTS), doraise=True)
py_compile.compile(str(KHK), doraise=True)
py_compile.compile(str(KPF), doraise=True)
kit_py = sorted((SP / "vllm_gaudi/xpu/patches/lmcint").glob("*.py"))
assert len(kit_py) == 5, "lmcint .py count {} != 5".format(len(kit_py))
for p in kit_py:
    py_compile.compile(str(p), doraise=True)
for rel, _ in INHERITED:
    if rel.endswith(".py"):
        py_compile.compile(str(SP / rel), doraise=True)
print("P74T_PYCOMPILE_OK the r410+r412+r418 kit + the NEW r421 hook +"
      " the platform + the whole lmcint tree + the inherited patch"
      " files")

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
print("P74T_ITEMSIZE_OK the dtype itemsize INT attribute probe-proven"
      " on THIS image (uint8=1 bfloat16=2 float16=2 float32=4"
      " fp8_e4m3fn=1 fp8_e5m2=1, none callable)")
# THE LMC ENV BLOCK (the H0a carrier contract): the banked serve env
# chain (the r420 posture: chunk 1024 -> the walk forces 1152;
# save_decode_cache on), DERIVED from the handoff slice's own
# _HO_LMC_ENV dict, set BEFORE any vllm/lmcache import so the lmcache
# config singleton sees the lane's posture -- the slice's H0a check
# refuses a carrier without it
_ARC_LMC_ENV = {
    "LMCACHE_USE_EXPERIMENTAL_API": "True",
    "LMCACHE_MAX_LOCAL_CPU_SIZE": "16",
    "LMCACHE_LOCAL_CPU": "True",
    "LMCACHE_EVICT_POLICY": "lr_u",
    "LMCACHE_CHUNK_SIZE": "1024",
    "LMCACHE_SAVE_DECODE_CACHE": "True",
    "LMCACHE_MIN_RETRIEVE_TOKENS": "1024",
    "LMCACHE_LOG_LEVEL": "INFO",
    "LMCACHE_DISABLE_PINNED_MEMORY": "1",
    "LMCACHE_TRACK_USAGE": "false",
}
for _arc_k, _arc_v in _ARC_LMC_ENV.items():
    os.environ.setdefault(_arc_k, _arc_v)
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74T_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74T_ADAPTER_OK qwen4_moe registered")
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
print("P74T_IMPORT_OK the r410+r412 kit imports through the ENGINE path"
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
assert _dsrc.count("_arc_publish_pool_views(kv_caches, bs)") == 1, (
    "the r418 publish CALL missing from the override source (count {}"
    " -- the def-only class)".format(
        _dsrc.count("_arc_publish_pool_views(kv_caches, bs)")))
assert "arc r418: publish the certified views -- the" in _dsrc, \
    "the r418 publish comment missing from the installed override"
assert "(r418 correction: that holds ONLY for the" in _dsrc, \
    "the r418 correction note missing from the installed override"
assert "t.is_contiguous() and int(t.shape[0])" not in _dsrc, \
    "the p74p-era contiguity gate still present in the override"
assert "int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs" \
    not in _dsrc, \
    "the r410-era dim-1-only triple still present (the ninth-defect" \
    " crash class)"
print("P74T_DETECTOR_OK the r412 detector override installs through"
      " the ENGINE-path wheel hook (VLLM_Detector.discover ->"
      " _arc_discover, the _nh1 flag + the metadata-only permute + the"
      " form= tail live in its source, the p74p-era contiguity gate +"
      " the r410-era dim-1-only triple GONE)")
# THE PUBLISH PROOF (r418): the detector half single-installed, in the
# wheel-hook kit namespace; the shared page-view registry is the ONE
# dict both kit halves resolve from lmcache_native -- created ON
# DEMAND by whichever half lands first (never at import, never in
# _install), so it is proven THROUGH the halves' own resolvers, never
# assumed present (the r418 proof's F2 law: shared + empty until the
# first discover); the class-attr bind intact
import sys  # noqa: E402
import lmcache.lmcache_native as lmcache_native  # noqa: E402
_KITD = "vllm_gaudi.xpu.patches.lmcint.lmc_kvfmt_detector"
_KITS = "vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer"
_dg = _disc.__globals__
assert _dg["__name__"] == _KITD, \
    "the installed discover runs outside the wheel-hook kit namespace: {}".format(
        _dg.get("__name__"))
assert sys.modules[_KITD].__dict__ is _dg, \
    "the registered kit detector module is not the discover's namespace"
assert _dg["_ORIG_DISCOVER"] is not _disc and callable(_dg["_ORIG_DISCOVER"]), \
    "the kit detector module never installed (the single-install law)"
assert vars(dmod.VLLM_Detector)["discover"] is _disc, \
    "the wheel hook bound a different discover than the class carries"
_reg_d = _dg["_arc_pool_registry"]()
assert getattr(lmcache_native, "_arc_pool_page_views", None) is _reg_d \
    and _reg_d == {}, \
    "the detector's resolver did not create the shared registry EMPTY" \
    " (before the first discover)"
print("P74T_PUBLISH_OK the r418 publish machinery live (the registry on"
      " lmcache_native created on demand + shared by both kit halves,"
      " the kit detector single-installed in the wheel-hook kit"
      " namespace, the class bound)")
# THE SHADOW ROUTE PROOF (r418): the transfer override installs through
# the same ENGINE-path wheel hook, the module globals show the
# single-install law + the from-ptr helper capture (the convicted
# stride-blind reconstruction line is GONE from the installed bytes,
# proven form-level above)
tmod = importlib.import_module("lmcache.v1.platform.torch_ops")
_xfer = tmod.multi_layer_kv_transfer
assert getattr(_xfer, "__qualname__", "") == "_arc_multi_layer_kv_transfer", \
    "the r43+r418 shadow override not installed on the ENGINE path"
_xg = _xfer.__globals__
assert _xg["__name__"] == _KITS, \
    "the installed transfer runs outside the wheel-hook kit namespace: {}".format(
        _xg.get("__name__"))
assert sys.modules[_KITS].__dict__ is _xg, \
    "the registered kit shadow module is not the transfer's namespace"
assert _xg is not _dg, \
    "the two kit halves share ONE namespace (the two-namespace law broke)"
assert _xg["_arc_pool_registry"]() is _reg_d, \
    "the shadow's resolver does not return the detector's shared registry"
assert _xg["_ORIG"] is not _xfer and callable(_xg["_ORIG"]), \
    "the kit shadow module never installed (the single-install law)"
assert "torch_ops" in getattr(_xg["_ORIG"], "__module__", ""), \
    "the captured ORIG is not the stock torch_ops transfer"
assert _xg["_TENSOR_FROM_PTR"] is tmod._tensor_from_ptr, \
    "the from-ptr capture slot not bound to the stock helper"
print("P74T_SHADOW_OK the r418 shadow override installs through the"
      " ENGINE-path wheel hook (multi_layer_kv_transfer ->"
      " _arc_multi_layer_kv_transfer, ORIG captured, the from-ptr helper"
      " bound, the stride-blind from-ptr reconstruction GONE from the"
      " installed bytes; the two kit halves run in SEPARATE kit"
      " namespaces over ONE shared registry)")
# THE R418 HANDSHAKE (the tenth-defect fix end-to-end on the
# INSTALLED kit, CPU-only, no device dependency): the REAL stock
# register path (the pointer-tensor hand-off at xpu_connectors.py:130)
# -> the installed detector publishing -> the installed shadow's ptrs
# branch; the registered transfers byte-true vs the engine's own
# addressing law; the stride-blind p74r law reproduced under the LOUD
# fallback as the negative control (the r418_ptrsproof scaled form:
# NB=32 NL=11 BS=16 HS=128 -- the same page-pitch law, ratio NL)
import contextlib  # noqa: E402
import io  # noqa: E402
NB, NL, BS, HS = 32, 11, 16, 128
ROW = 2 * HS
LSPAN = BS * ROW
PPITCH = NL * LSPAN
POOL_BYTES = NB * PPITCH
from lmcache.utils import EngineType  # noqa: E402
from lmcache.v1.gpu_connector import gpu_connectors as gc_mod  # noqa: E402
from lmcache.v1.gpu_connector.utils import (  # noqa: E402
    get_block_size, get_num_blocks, normalize_kv_and_discover_format,
)
# the true-law bytes: the engine's row law at pool offset
# blk*PPITCH + l*LSPAN + tok*ROW + two*HS + hs -- PAT is (NL, NB, BS, 2, HS)
lay_g = ((torch.arange(NL).view(NL, 1, 1, 1, 1) * 251
          + torch.arange(NB).view(1, NB, 1, 1, 1) * 7
          + torch.arange(BS).view(1, 1, BS, 1, 1) * 3) & 0xFF).to(torch.uint8)
tw_g = (torch.arange(2).view(1, 1, 1, 2, 1) * 131
        + torch.arange(HS).view(1, 1, 1, 1, HS))
PAT = ((lay_g ^ tw_g) & 0xFF).to(torch.uint8)
# the pool backing: the (NB, NL, BS, 2, HS) page-pitch law (a reshape
# of PAT -- a fresh contiguous leaf)
pool_flat = PAT.permute(1, 0, 2, 3, 4).reshape(-1)
assert int(pool_flat.numel()) == POOL_BYTES, "the pool law broke"
lay_views = [
    pool_flat[l * LSPAN:].as_strided((NB, BS, 1, 2, HS),
                                     (PPITCH, ROW, LSPAN, HS, 1))
    for l in range(NL)
]
assert all(int(v.data_ptr()) == int(pool_flat.data_ptr()) + l * LSPAN
           for l, v in enumerate(lay_views)), "the per-layer view law broke"
ptrs = torch.empty(NL, dtype=torch.uint64)
ptrs.numpy()[:] = [w.data_ptr() for w in lay_views]
with contextlib.redirect_stdout(io.StringIO()) as reg_out:
    rec = gc_mod.attempt_permute_to_contiguous_view(list(lay_views))
    kvf, canon = normalize_kv_and_discover_format(rec, EngineType.VLLM)
_TWO = int(lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)
assert int(kvf) == _TWO, \
    "the stock register path lost the TWO_HS format: {}".format(kvf)
assert "strided=True" in reg_out.getvalue() and "form=dim1rec" \
    in reg_out.getvalue(), "the announce did not carry the recovered form"
reg = getattr(lmcache_native, "_arc_pool_page_views")
assert reg is _reg_d and len(reg) == NL, \
    "the first register published {} keys != the {} layer views".format(
        len(reg), NL)
assert set(int(v.data_ptr()) for v in lay_views) == set(reg.keys()), \
    "the publish missed layer pointers"
for l in range(NL):
    page = reg[int(lay_views[l].data_ptr())]
    assert tuple(page.shape) == (NB, BS, 2, HS), \
        "the published page shape {} wrong".format(page.shape)
    assert tuple(page.stride()) == (PPITCH, ROW, HS, 1), \
        "the published page strides {} broke the page-pitch law".format(
            page.stride())
    assert int(page.data_ptr()) == int(lay_views[l].data_ptr()), \
        "the published page COPIED (data_ptr moved)"
assert (get_num_blocks(canon, kvf), get_block_size(canon, kvf)) == (NB, BS), \
    "the stock spec read {}/{} != {}/{}".format(
        get_num_blocks(canon, kvf), get_block_size(canon, kvf), NB, BS)
slots = torch.arange(NB * BS, dtype=torch.int64)
blk_i = slots // BS
tok_i = slots % BS
dir_d2h = int(lmcache_native.TransferDirection.D2H)
fx = tmod.multi_layer_kv_transfer
bundle = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
real_tfp = _xg["_TENSOR_FROM_PTR"]
tfp_calls = []
def _counting_tfp(*a, **kw):
    tfp_calls.append(1)
    return real_tfp(*a, **kw)
_xg["_TENSOR_FROM_PTR"] = _counting_tfp
try:
    with contextlib.redirect_stdout(io.StringIO()) as d2h_out:
        fx(bundle, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
           block_size=BS, head_size=HS)
finally:
    _xg["_TENSOR_FROM_PTR"] = real_tfp
assert len(tfp_calls) == 0, \
    "the registered D2H rebuilt a view through _tensor_from_ptr"
assert "UNREGISTERED" not in d2h_out.getvalue(), \
    "the registered D2H fired the loud fallback"
assert "TWO_HS interleaved branch live" in d2h_out.getvalue(), \
    "the transfer announce missing"
# the true law: bundle[two, l, i, :] == PAT[l, blk_i, tok_i, two, :]
exp_true = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
for two in range(2):
    exp_true[two] = PAT[:, blk_i, tok_i, two, :]
assert torch.equal(bundle, exp_true), \
    "the registered D2H bytes differ from the engine's own law"
# the stride-blind p74r law (the tenth defect): the C-contiguous stride
# product over layer_shape reads address' = (l + blk) * LSPAN +
# tok * ROW -- WRONG at every block >= 1 (the page pitch folded)
off_blind = ((torch.arange(NL).view(NL, 1) + blk_i.view(1, -1)) * LSPAN
             + tok_i.view(1, -1) * ROW)
blind_rows = pool_flat[off_blind.unsqueeze(-1)
                       + torch.arange(ROW).view(1, 1, ROW)]
exp_blind = blind_rows.view(NL, NB * BS, 2, HS).permute(2, 0, 1, 3)
assert not torch.equal(bundle, exp_blind), \
    "the registered D2H equals the blind law (the fix is not live)"
# per ROW: the two laws agree on every block-0 row and differ on EVERY
# blk>=1 row (the pattern law is collision-free at this geometry)
_row_neq = (bundle != exp_blind).any(dim=3).any(dim=1).any(dim=0)
assert int(_row_neq.numel()) == NB * BS \
    and not bool(_row_neq[:BS].any()) and bool(_row_neq[BS:].all()), \
    "the two laws must agree on every block-0 row and differ on every" \
    " blk>=1 row (block-0 differing {}, blk>=1 differing {} of {})".format(
        int(_row_neq[:BS].sum()), int(_row_neq[BS:].sum()), NB * BS - BS)
# the geometry guard: a registered page viewed at the WRONG geometry
# refuses loudly, never transfers
try:
    fx(bundle, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
       block_size=BS + 1, head_size=HS)
    raise AssertionError("the geometry mismatch did not refuse")
except ValueError as exc:
    assert "arc r418" in str(exc) and "refusing the transfer" in str(exc), \
        "the refusal is not the loud r418 form: {}".format(exc)
except AssertionError:
    raise
# the registered H2D into a second pool: a PARTIAL slot plan, so the
# residue rows prove no foreign bleed (residue + exactly the
# true-law writes)
RESIDUE = 0x5B
pool2 = torch.full((POOL_BYTES,), RESIDUE, dtype=torch.uint8)
lay_views2 = [
    pool2[l * LSPAN:].as_strided((NB, BS, 1, 2, HS),
                                 (PPITCH, ROW, LSPAN, HS, 1))
    for l in range(NL)
]
ptrs2 = torch.empty(NL, dtype=torch.uint64)
ptrs2.numpy()[:] = [w.data_ptr() for w in lay_views2]
with contextlib.redirect_stdout(io.StringIO()):
    rec2 = gc_mod.attempt_permute_to_contiguous_view(list(lay_views2))
    kvf2, canon2 = normalize_kv_and_discover_format(rec2, EngineType.VLLM)
assert int(kvf2) == _TWO, \
    "the second register lost the TWO_HS format"
h2d_blks = [0, 3, 7, 16, 31]
# the partial block: three tokens of block 11, through an explicit index
# tensor (the proof never leans on nested-tuple subscript semantics)
tok_part = torch.tensor([2, 5, 9], dtype=torch.int64)
slots2 = torch.tensor(
    [b * BS + t for b in h2d_blks for t in range(BS)]
    + [11 * BS + t for t in (2, 5, 9)], dtype=torch.int64)
n2 = int(slots2.numel())
hb = slots2 // BS
ht = slots2 % BS
bundle2 = torch.zeros(2, NL, n2, HS, dtype=torch.uint8)
for two in range(2):
    bundle2[two] = PAT[:, hb, ht, two, :]
dir_h2d = int(lmcache_native.TransferDirection.H2D)
with contextlib.redirect_stdout(io.StringIO()) as h2d_out:
    fx(bundle2, ptrs2, slots2, "cpu", NB * BS, dir_h2d, kvf2,
       block_size=BS, head_size=HS)
assert "UNREGISTERED" not in h2d_out.getvalue(), \
    "the registered H2D fired the loud fallback"
pool_law = PAT.permute(1, 0, 2, 3, 4)
exp_pool2 = torch.full((POOL_BYTES,), RESIDUE, dtype=torch.uint8)
exp2 = exp_pool2.view(NB, NL, BS, 2, HS)
exp2[h2d_blks] = pool_law[h2d_blks]
exp2[11, :, tok_part] = pool_law[11, :, tok_part]
assert torch.equal(pool2, exp_pool2), \
    "the registered H2D is not residue + exactly the true-law writes" \
    " (rows restored, no foreign bleed)"
# THE NEGATIVE CONTROL (the p74r law reproduced under the LOUD
# fallback): with the registry EMPTY the fallback announces ONCE,
# rebuilds every layer through the blind stride product, and the
# bundle equals the blind law -- the exact tenth-defect class the fix
# refuses
reg_save = dict(reg)
reg.clear()
tfp_calls2 = []
def _counting_tfp2(*a, **kw):
    tfp_calls2.append(1)
    return real_tfp(*a, **kw)
_xg["_TENSOR_FROM_PTR"] = _counting_tfp2
bundle3 = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
try:
    with contextlib.redirect_stdout(io.StringIO()) as fb_out:
        fx(bundle3, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
           block_size=BS, head_size=HS)
finally:
    _xg["_TENSOR_FROM_PTR"] = real_tfp
    reg.update(reg_save)
fb_s = fb_out.getvalue()
assert fb_s.count("UNREGISTERED pool ptr -- C-contiguous fallback") == 1, \
    "the fallback announce is not once-only ({} firings)".format(
        fb_s.count("UNREGISTERED"))
assert len(tfp_calls2) == NL, \
    "the fallback from-ptr calls {} != one per layer".format(len(tfp_calls2))
assert torch.equal(bundle3, exp_blind), \
    "the fallback did not reproduce the blind law (the tenth-defect bytes)"
print("P74T_HANDSHAKE_OK the r418 handshake live on the installed kit"
      " (the real stock register path -> the installed detector"
      " publishing -> the installed shadow's ptrs branch: the registered"
      " D2H byte-true vs the engine's own law with ZERO from-ptr"
      " reconstructions and every blk>=1 row discriminated from the"
      " blind law, the geometry mismatch refusing loudly, the registered"
      " H2D == residue + exactly the true-law writes, the unregistered"
      " fallback LOUD once + the blind law reproduced byte for byte)")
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
print("P74T_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
# ---- ASSERT-SLICE-BEGIN ----
# THE R421 HANDOFF PROOFS (r422) -- the wrong-slot-plan fix proven on the
# INSTALLED bytes: the hook registered + importable, BOTH install routes
# (the live boot's finder route in a FRESH process, the in-place route,
# and the unhooked control), the handoff identity + idempotence, the
# installed adapter's scheduler-role walk through the REAL factory (every
# walk = the DERIVED line list; the banked worker-form lines byte-exact +
# source=handoff), the fail-loud on the unhooked flatten, and the other
# lanes' walk identity (the hook attaches on EVERY model). SELF-CONTAINED:
# every name is defined here or already live in BOTH carriers (SP, os, sys,
# importlib, torch) -- this file and the in-image assert the generator
# tools/ar/r422_make_tool_pair.py embeds this region into, VERBATIM
# between the BEGIN/END marker lines. The LMC env block must PRECEDE the
# region in every carrier (H0a refuses a carrier without). CPU-only.
import json  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402

_HO_ATTR = "arc_worker_kv_cache_config"
_HO_HOOK_NAME = "sched_kv_config_handoff"
_HO_HOOK_QUAL = "vllm_gaudi.xpu.patches.sched_kv_config_handoff"
_HO_ENTRY = ("vllm.v1.engine.core", _HO_HOOK_NAME)
_HO_PRESENCE = (
    "arc r421: generate_scheduler_kv_cache_config wrapped -- worker "
    "config handoff attached as arc_worker_kv_cache_config")
_HO_PLAT_OK = "ArcXpuPlatform: wheel hook core <- patches.sched_kv_config_handoff OK"
_HO_PLAT_OK_INPLACE = _HO_PLAT_OK + " (already imported)"
_HO_NB = 301                 # the banked pool (the r420 boot)
_HO_BS = 1152                # the banked block size (sha256@1152)
_HO_FA_GROUP = 5             # the qwen4 wrapper group's index (both configs)
_HO_NUM_SPEC = 3             # MTP k3 (ARC_SPEC=3, the banked args dump)
_HO_MTP_LAYERS = 1
_HO_MAX_TOKENS = 8192        # the banked max_num_batched_tokens
# THE BANKED WALK NUMBERS (the only bank-sourced inputs; every line below
# is the installed adapter's own format string filled with them):
# the qwen4 triple -- the r420 serveC_final.log (worker role x2) ...
_HO_IDX_11 = (
    "LMCache compressed idx layers: 11 (third cache class; block=1152 "
    "head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)")
_HO_CHUNK_FORCE = (
    "Hybrid model: forcing lmcache chunk_size 1024 -> 1152 "
    "(mamba tokens_per_page)")
_HO_HYBRID = (
    "LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 "
    "fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)")
# ... and the r420 EngineCore triple (the defect: idx 22, no fa group)
_HO_IDX_22 = (
    "LMCache compressed idx layers: 22 (third cache class; block=1152 "
    "head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)")
_HO_DEFECT = (
    "LMCache hybrid mode: attn layers=0 mamba layers=31 (fa_gidx=0 "
    "fa_gidxs=[] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)")
# the dense pair -- the r47c serve log's EngineCore (scheduler) walk
_HO_DENSE_PAGE = 851968
_HO_DENSE_TPP = 832
_HO_DENSE_BLOCK = 64         # the args dump's block_size (13 x 64 = 832)
_HO_DENSE_HYBRID = (
    "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 "
    "fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)")
_HO_DENSE_CHUNK = (
    "Hybrid model: forcing lmcache chunk_size 1024 -> 832 "
    "(mamba tokens_per_page)")


def _ho_source(word, fa, groups, idx):
    """the adapter's walk-source line (its one format string)"""
    return "LMCache scheduler walk source={} (fa_gidx={} fa_gidxs={} idx_layers={})".format(
        word, fa, groups, idx)


_HO_SOURCE = _ho_source("handoff", 5, [5], 11)
_HO_SOURCE_CFG = _ho_source("scheduler-config", 5, [5], 11)
_HO_WALK_HOOKED = [_HO_IDX_11, _HO_CHUNK_FORCE, _HO_HYBRID, _HO_SOURCE]
_HO_WALK_WORKER = [_HO_IDX_11, _HO_CHUNK_FORCE, _HO_HYBRID, _HO_SOURCE_CFG]
_HO_DEFECT_TRIPLE = [_HO_IDX_22, _HO_CHUNK_FORCE, _HO_DEFECT]
_HO_DENSE_HOOKED = [
    _HO_DENSE_CHUNK,
    _HO_DENSE_HYBRID,
    _ho_source("handoff", 3, [3], 0),
]
_HO_DENSE_WORKER = [
    _HO_DENSE_CHUNK,
    _HO_DENSE_HYBRID,
    _ho_source("scheduler-config", 3, [3], 0),
]
_HO_PLAIN_MULTI = (
    "LMCache multi-group attention: 6 groups, primary g=0 bs=16 kvh=1 "
    "hs=256 dtype=torch.bfloat16 (4 layers), "
    "extras=[(1, 16), (2, 16), (3, 16), (4, 16), (5, 16)]")
_HO_PLAIN_HOOKED = [_HO_PLAIN_MULTI, _ho_source("handoff", 0, [0, 1, 2, 3, 4, 5], 0)]
_HO_PLAIN_WORKER = [
    _HO_PLAIN_MULTI,
    _ho_source("scheduler-config", 0, [0, 1, 2, 3, 4, 5], 0),
]
# the REVERSED wrapper (attn first, idx second -- synthetic; our lane is
# idx first): the stock flatten turns group 5 into a bare ATTN spec over
# all 22 names, a walk the loud gate cannot see
_HO_REV_22 = (
    "LMCache hybrid mode: attn layers=22 mamba layers=31 (fa_gidx=5 "
    "fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)")
_HO_REVERSED_FLAT = [_HO_CHUNK_FORCE, _HO_REV_22, _ho_source("scheduler-config", 5, [5], 0)]
# the adapter's own walk-time message heads (the walk census)
_HO_LINE_KEYS = (
    "LMCache hybrid mode:",
    "LMCache compressed idx layers:",
    "Hybrid model: forcing",
    "LMCache scheduler walk source=",
    "LMCache multi-group attention:",
    "Hybrid models do not support",
    "Multi-group attention models do not support",
)
_HO_LMC_ENV = {
    "LMCACHE_USE_EXPERIMENTAL_API": "True",
    "LMCACHE_MAX_LOCAL_CPU_SIZE": "16",
    "LMCACHE_LOCAL_CPU": "True",
    "LMCACHE_EVICT_POLICY": "lr_u",
    "LMCACHE_CHUNK_SIZE": "1024",
    "LMCACHE_SAVE_DECODE_CACHE": "True",
    "LMCACHE_MIN_RETRIEVE_TOKENS": "1024",
    "LMCACHE_LOG_LEVEL": "INFO",
    "LMCACHE_DISABLE_PINNED_MEMORY": "1",
    "LMCACHE_TRACK_USAGE": "false",
}
# The UN-WALKED chunk size of the lmcache config singleton (it is built
# from the LMCACHE_* env; this is the "1024" of the banked forcing line).
_HO_CHUNK0 = int(_HO_LMC_ENV["LMCACHE_CHUNK_SIZE"])

_HO_CHECKS = 0
_HO_FAILS = []
_HO_MARKERS = []
_HO_K = 0
_HO_UPTO = int(os.environ.get("ARC_R422_HANDOFF_UPTO") or "99")


def _ho_check(name, ok, detail=""):
    global _HO_CHECKS
    _HO_CHECKS += 1
    if not ok:
        _HO_FAILS.append(name)
    print("[handoff] {} {}{}".format("PASS" if ok else "FAIL", name,
                                     " | " + detail if detail else ""), flush=True)


def _ho_gate(marker, k):
    """assert the group's checks, print the marker, honor the dev --upto."""
    global _HO_K
    _HO_K = k
    assert not _HO_FAILS, marker + " withheld -- failed checks: " + "; ".join(_HO_FAILS)
    _HO_MARKERS.append(marker)
    print(marker, flush=True)
    if k >= _HO_UPTO:
        print("R422_HANDOFFPROOF_UPTO k={} checks={} fails=0".format(k, _HO_CHECKS), flush=True)
        sys.exit(0)


# contextlib reached through the ambient importlib (no new top-level name)
_HO_SUPPRESS = importlib.import_module("contextlib").suppress(Exception)


class _HoCap(logging.Handler):
    """Collect the vllm-tree log lines (the walk logs live under vllm.*)."""

    def __init__(self):
        super().__init__(level=1)
        self.lines = []

    def emit(self, record):
        with _HO_SUPPRESS:  # the capture must never kill the proof
            self.lines.append(record.getMessage())

    def clear(self):
        self.lines.clear()


_HO_CAP = _HoCap()


def _ho_capture(logger_name):
    # THE CAPTURE LAWS (convicted by attempt 1 of this proof: plat_n=0):
    # (1) attach to the EXACT logger name -- lmcache's init_logger(name)
    # clears the handlers of its own logger at each module exec and sets
    # propagate=False, so its records never reach the "vllm" root;
    # (2) attach AFTER vllm is first imported -- vllm.logger applies
    # dictConfig at ITS import, and the config's handler list on the
    # "vllm" logger clears every handler already attached there. Never on
    # both a child and the "vllm" root: a propagating record would be
    # captured twice.
    _lg = logging.getLogger(logger_name)
    _lg.addHandler(_HO_CAP)
    _lg.setLevel(logging.INFO)

# ---- H0: the carrier contract --------------------------------------------
_ho_env_bad = {_ho_k: os.environ.get(_ho_k) for _ho_k, _ho_v in _HO_LMC_ENV.items()
               if os.environ.get(_ho_k) != _ho_v}
_ho_check("H0a the carrier set the banked LMC env before this region (the"
          " walk lines depend on it: chunk 1024 -> the mamba forcing)",
          not _ho_env_bad, f"bad={_ho_env_bad}")

# ---- H1: registration -----------------------------------------------------
import vllm_gaudi.xpu.platform as _ho_plat  # noqa: E402

_ho_capture("vllm.platforms.arc")  # the platform's own logger name (after its exec)
_ho_entries = [tuple(_ho_e) for _ho_e in _ho_plat._WHEEL_HOOKS]
_ho_check("H1a the platform's _WHEEL_HOOKS carries the r421 entry exactly once",
          _ho_entries.count(_HO_ENTRY) == 1,
          f"hooks={len(_ho_entries)}"
          f" named={sum(1 for _ho_e in _ho_entries if _ho_e[1] == _HO_HOOK_NAME)}")
_ho_check("H1b the hook list is the fad813da list (11 entries, the r421 entry LAST)",
          len(_ho_entries) == 11 and _ho_entries[-1] == _HO_ENTRY,
          f"n={len(_ho_entries)} last={_ho_entries[-1] if _ho_entries else None}")
_ho_hook = _ho_plat._load_wheel_patch(_HO_HOOK_NAME)
_ho_check("H1c the platform's own loader resolves the hook INSIDE the package"
          " namespace (the sys.modules identity)",
          _ho_hook.__name__ == _HO_HOOK_QUAL and sys.modules.get(_HO_HOOK_QUAL) is _ho_hook,
          f"module={_ho_hook.__name__}")
_ho_check("H1d the hook module is the INSTALLED file (under site-packages)",
          str(getattr(_ho_hook, "__file__", "")).endswith(
              _HO_HOOK_QUAL.replace(".", "/") + ".py")
          and str(SP) in str(_ho_hook.__file__),
          f"file={getattr(_ho_hook, '__file__', None)}")
_ho_check("H1e the two literals (the adapter reads the same attribute name)",
          _ho_hook.WORKER_CONFIG_ATTR == _HO_ATTR
          and _ho_hook._HOOK_MARKER == "_arc_r421_handoff")
_ho_check("H1f the installed platform is the r421 platform (the loader + the"
          " finder + the installer, the installed file)",
          hasattr(_ho_plat, "_WheelHookFinder") and hasattr(_ho_plat, "_install_wheel_hooks")
          and str(SP) in str(_ho_plat.__file__),
          f"file={_ho_plat.__file__}")
_ho_gate("P74T_HANDOFF_REG_OK", 1)

# ---- H2: the install routes in FRESH processes ----------------------------
# register() returns None without an XPU device (vllm_gaudi/xpu/__init__.py:
# the torch.xpu.is_available() probe precedes the hook install), so a
# CPU-only seat cannot drive register() itself. The children mirror its
# POSITION: the hooks installed, the target imported after (the finder
# route -- the live boot's own), or the target imported first (the
# in-place route), or no install at all (the unhooked control).
_HO_CHILD = r'''
import json
import logging
import sys

MODE = sys.argv[1]
cap = []


class _H(logging.Handler):
    def emit(self, record):
        cap.append(record.getMessage())


import vllm_gaudi.xpu.platform as plat
from vllm_gaudi.xpu.platform import _WheelHookFinder, _install_wheel_hooks

# the capture attaches AFTER the vllm import, to the platform's EXACT
# logger name (vllm.logger's dictConfig clears the handlers attached to
# the "vllm" root before its own import)
lg = logging.getLogger("vllm.platforms.arc")
lg.addHandler(_H())
lg.setLevel(logging.INFO)

pre_any = "vllm.v1.engine.core" in sys.modules
if MODE == "inplace":
    import vllm.v1.engine.core
pre_install = None
if MODE != "control":
    pre_install = "vllm.v1.engine.core" in sys.modules
    _install_wheel_hooks()
finders = [f for f in sys.meta_path if isinstance(f, _WheelHookFinder)]
pending = ["vllm.v1.engine.core" in getattr(f, "_pending", ()) for f in finders]
import vllm.v1.engine.core as ec
import vllm_gaudi.xpu.patches.sched_kv_config_handoff as hook

fn = ec.generate_scheduler_kv_cache_config
finders_after = [f for f in sys.meta_path if isinstance(f, _WheelHookFinder)]
print("CHILD_JSON " + json.dumps({
    "mode": MODE,
    "pre_any": pre_any,
    "pre_install": pre_install,
    "finder_at_install": len(finders),
    "target_pending_at_install": pending,
    "marker": getattr(fn, hook._HOOK_MARKER, False) is True,
    "wraps": getattr(fn, "__wrapped__", None) is not None,
    "finders_after": len(finders_after),
    "hook_lines": [ln for ln in cap if "generate_scheduler_kv_cache_config wrapped" in ln],
    "plat_lines": [ln for ln in cap if "wheel hook" in ln],
    "ok_lines": [ln for ln in cap if "wheel hook" in ln and "sched_kv_config_handoff" in ln],
    "failed": [ln for ln in cap if "wheel hook" in ln and "FAILED" in ln],
}), flush=True)
'''


def _ho_child(mode):
    proc = subprocess.run([sys.executable, "-c", _HO_CHILD, mode], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=2400)
    rows = [ln[len("CHILD_JSON "):] for ln in proc.stdout.splitlines()
            if ln.startswith("CHILD_JSON ")]
    if proc.returncode != 0 or len(rows) != 1:
        tail = (proc.stderr or proc.stdout or "")[-3000:]
        raise AssertionError(
            f"the {mode} child: rc={proc.returncode} json rows={len(rows)}\n{tail}")
    return json.loads(rows[0])


def _ho_brief(row, keys):
    return json.dumps({k: row[k] for k in keys})


_ho_live = _ho_child("live")
_ho_check("H2a the LIVE-ORDER child (hooks installed at register()'s position,"
          " the target imported after): ONE finder installed with the target"
          " pending, and the import fired the hook",
          _ho_live["pre_any"] is False
          and _ho_live["pre_install"] is False
          and _ho_live["finder_at_install"] == 1
          and _ho_live["target_pending_at_install"] == [True]
          and _ho_live["marker"] is True
          and _ho_live["wraps"] is True,
          _ho_brief(_ho_live, ("pre_any", "pre_install", "finder_at_install",
                               "target_pending_at_install", "marker", "wraps",
                               "finders_after")))
_ho_other_hook = sum(1 for _ho_ln in _ho_live["plat_lines"]
                     if "sched_kv_config_handoff" not in _ho_ln)
_ho_check("H2b the live-order child logged the hook's own PRESENCE line exactly"
          " once (the live leg's boot-log needle), ONE finder OK line for the"
          " core target (never the in-place form), and NO failed hook install",
          _ho_live["hook_lines"] == [_HO_PRESENCE]
          and _ho_live["ok_lines"] == [_HO_PLAT_OK]
          and _ho_live["failed"] == [],
          f"hook_lines={_ho_live['hook_lines']}"
          f" ok_lines={_ho_live['ok_lines']} failed={_ho_live['failed']}"
          f" other_hook_lines={_ho_other_hook}")
_ho_inplace = _ho_child("inplace")
_ho_check("H2c the IN-PLACE child (the target imported first, the hooks"
          " installed after): the in-place route wrapped it and said so",
          _ho_inplace["pre_any"] is False
          and _ho_inplace["pre_install"] is True
          and _ho_inplace["marker"] is True
          and _ho_inplace["wraps"] is True
          and _HO_PLAT_OK_INPLACE in _ho_inplace["plat_lines"]
          and _ho_inplace["ok_lines"] == [_HO_PLAT_OK_INPLACE]
          and _ho_inplace["hook_lines"] == [_HO_PRESENCE],
          _ho_brief(_ho_inplace, ("pre_any", "pre_install", "marker", "wraps")))
_ho_control = _ho_child("control")
_ho_check("H2d the CONTROL child (no install): the stock function is NOT"
          " wrapped and no hook line was logged (the unhooked state is"
          " distinguishable)",
          _ho_control["marker"] is False
          and _ho_control["wraps"] is False
          and _ho_control["hook_lines"] == []
          and _ho_control["finder_at_install"] == 0,
          _ho_brief(_ho_control, ("marker", "wraps", "hook_lines", "finder_at_install")))
_ho_gate("P74T_HANDOFF_LIVEORDER_OK", 2)

# ---- H3: the in-process route + the wrap identity ------------------------
from vllm_gaudi.xpu.platform import _WheelHookFinder as _HoFinder  # noqa: E402
from vllm_gaudi.xpu.platform import _install_wheel_hooks as _ho_install  # noqa: E402

# the carrier contract: the hooks are installed in this process before the
# region (the image assert's own seat calls _install_wheel_hooks()). A
# carrier that did not gets register()'s position here -- recorded.
if any(isinstance(_ho_f, _HoFinder) for _ho_f in sys.meta_path):
    _ho_carrier_install = "carrier"
else:
    _ho_install()
    _ho_carrier_install = "slice"
_ho_pre = "vllm.v1.engine.core" in sys.modules
_ho_route = "in-place" if _ho_pre else "finder"
_HO_CAP.clear()
import vllm.v1.engine.core as _ho_ec  # noqa: E402

_ho_fn = _ho_ec.generate_scheduler_kv_cache_config
_ho_gen_lines = [_ho_ln for _ho_ln in _HO_CAP.lines if "generate_scheduler" in _ho_ln]
_ho_check("H3a the in-process route ({}; hooks installed by the {}): the"
          " engine.core NAME is wrapped".format(_ho_route, _ho_carrier_install),
          getattr(_ho_fn, _ho_hook._HOOK_MARKER, False) is True
          and getattr(_ho_fn, "__wrapped__", None) is not None
          and (_HO_PRESENCE in _HO_CAP.lines if _ho_route == "finder" else True),
          f"lines={_ho_gen_lines}")
import vllm.v1.core.kv_cache_utils as _ho_kvu  # noqa: E402

_ho_stock = _ho_kvu.generate_scheduler_kv_cache_config
_ho_check("H3b the wrap identity: the engine.core name wraps the STOCK"
          " kv_cache_utils function and runs in the HOOK MODULE's globals;"
          " the kv_cache_utils name itself stays stock",
          _ho_fn.__wrapped__ is _ho_stock
          and _ho_fn.__globals__ is _ho_hook.__dict__
          and _ho_fn.__name__ == "generate_scheduler_kv_cache_config"
          and _ho_ec.generate_scheduler_kv_cache_config is not _ho_stock
          and getattr(_ho_stock, _ho_hook._HOOK_MARKER, False) is False)
_ho_finders_before = sum(1 for _ho_f in sys.meta_path if isinstance(_ho_f, _HoFinder))
_ho_hook._install(_ho_ec)
_ho_install()
_ho_check("H3c idempotence: a direct re-install and a second"
          " _install_wheel_hooks() change nothing (the same wrapper object,"
          " no second finder)",
          _ho_ec.generate_scheduler_kv_cache_config is _ho_fn
          and sum(1 for _ho_f in sys.meta_path if isinstance(_ho_f, _HoFinder)) == _ho_finders_before)


class _HoDrift:
    """a module WITHOUT the target -- the fail-loud path"""


try:
    _ho_hook._install(_HoDrift())
    _ho_drift_ok = False
except AttributeError:
    _ho_drift_ok = True
_ho_check("H3d the hook is fail-loud on wheel drift (AttributeError on a"
          " target-less module)", _ho_drift_ok)
_ho_gate("P74T_HANDOFF_ROUTE_OK", 3)

# ---- the config builders (lifted from the r421 proof; the stub is the  --
# ---- banked qwen4 serve posture, proven against this adapter's ctor) ----
import vllm.v1.kv_cache_interface as _ho_kv  # noqa: E402


class _HoNode:
    """Minimal attribute carrier for a hand-built config node. FAIL-LOUD:
    a field the wheel reads but the stub lacks raises AttributeError
    naming the field (the run-time census of the read surface)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        raise AttributeError(f"the stub config node carries no {name!r}")


_HO_SPEC_PREDICATES = (
    "use_eagle", "use_eagle_block_drop", "use_multi_module_mtp",
    "max_num_new_slots_for_drafting", "uses_draft_model", "use_dflash",
    "uses_dynamic_speculative_decoding", "uses_draft_kv_cache",
    "uses_extract_hidden_states", "use_ngram_gpu", "use_gemma4_mtp",
    "use_step3p5_mtp",
)


def _ho_spec_config(**fields):
    """The speculative-config carrier: the WHEEL's own predicate bodies
    bound on a plain field carrier (the r421 proof's _make_spec_config)."""
    from vllm.config.speculative import SpeculativeConfig

    carrier = type(
        "_HoSpecCarrier",
        (),
        {
            "__init__": lambda self, **kw: self.__dict__.update(kw),
            "__getattr__": _HoNode.__getattr__,
        },
    )
    for _pred in _HO_SPEC_PREDICATES:
        setattr(carrier, _pred, SpeculativeConfig.__dict__[_pred])
    return carrier(**fields)


def _ho_build_stub(block_size=_HO_BS):
    """The stub VllmConfig the wheel's connector walk drives (the r421
    proof's build_stub_vllm_config, at the banked serve posture). The
    adapter holds no model-type branch, so one stub serves every lane."""
    import types as _types

    from vllm.config.ec_manager_config import EncoderCacheManagerConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.config.scheduler import SchedulerConfig

    cache_config = _HoNode(
        block_size=block_size,
        cache_dtype="fp8_e4m3",
        kv_cache_dtype="fp8_e4m3",
        mamba_ssm_cache_dtype="float16",
        mamba_cache_mode="align",
        enable_prefix_caching=True,
        enable_kv_cache_events=False,
        use_eagle_block_drop=True,
        hash_block_size=block_size,
        num_gpu_blocks=_HO_NB,
        prefix_match_unit=None,
        prefix_caching_hash_algo="sha256",
        enable_mamba_fine_grained_prefix_cache=False,
        prefix_cache_retention_interval=0,
    )

    def _num_layers(parallel_config):
        return 32

    def _num_kv_heads(parallel_config):
        return 2

    def _head_size():
        return 256

    model_config = _HoNode(
        model="Qwen/Qwen4-35B-A3B",
        served_model_name="Qwen/Qwen4-35B-A3B",
        dtype="bfloat16",
        max_model_len=262144,
        use_mla=False,  # mla_enabled() strict form (lmcache_integration.utils)
        is_multimodal_model=False,
        hf_config=_HoNode(model_type="qwen4_moe"),
        is_encoder_decoder=False,
        is_diffusion=False,
        uses_mrope=False,
        enable_return_routed_experts=False,
        return_sampling_mask=False,
        multimodal_config=None,
        runner_type="generate",
        architectures=["Qwen4MoeForCausalLM"],
    )
    model_config.get_num_layers = _num_layers
    model_config.get_num_kv_heads = _num_kv_heads
    model_config.get_head_size = _head_size

    scheduler_config = _HoNode(
        max_num_seqs=64,
        max_num_batched_tokens=_HO_MAX_TOKENS,
        max_num_scheduled_tokens=_HO_MAX_TOKENS,
        max_model_len=262144,
        policy="fcfs",
        scheduler_cls=None,
        async_scheduling=True,
        long_prefill_token_threshold=0,
        scheduler_reserve_full_isl=True,
        watermark=0.0,
        enable_chunked_prefill=True,
        disable_chunked_mm_input=False,
        disable_hybrid_kv_cache_manager=False,
    )
    scheduler_config.get_scheduler_cls = _types.MethodType(
        SchedulerConfig.get_scheduler_cls, scheduler_config)

    parallel_config = _HoNode(
        world_size=2,
        rank=0,
        tensor_parallel_size=2,
        data_parallel_size=1,
        data_parallel_rank_local=0,
        data_parallel_size_local=1,
        data_parallel_index=0,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_elastic_ep=False,
        use_ubatching=False,
    )

    kv_transfer_config = KVTransferConfig(
        kv_connector="LMCacheConnectorV1",
        kv_connector_module_path=None,  # the factory's registry path
        kv_role="kv_both",
        kv_connector_extra_config={
            "use_native": True,
            "lmcache.extra_config": {"mamba_pool_ratio": 2},
        },
        engine_id="arc-p40",
    )

    speculative_config = _ho_spec_config(
        method="mtp",
        num_speculative_tokens=_HO_NUM_SPEC,
        disable_eagle_block_drop=False,
        parallel_drafting=False,
        num_speculative_tokens_per_batch_size=None,
        draft_model_config=_HoNode(
            hf_config=_HoNode(model_type="qwen4_moe",
                              num_nextn_predict_layers=_HO_MTP_LAYERS),
        ),
    )

    observability_config = _HoNode(
        per_request_spec_decode_metrics="none",
        kv_cache_metrics=False,
        kv_cache_metrics_sample=4000.0,
        enable_mfu_metrics=False,
        enable_logging_iteration_details=False,
    )

    return _HoNode(
        cache_config=cache_config,
        model_config=model_config,
        scheduler_config=scheduler_config,
        parallel_config=parallel_config,
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        observability_config=observability_config,
        kv_events_config=None,
        lora_config=None,
        ec_transfer_config=None,
        ec_manager_config=EncoderCacheManagerConfig(),
        max_concurrent_batches=2,
        max_in_flight_tokens=16384,
        num_speculative_tokens=_HO_NUM_SPEC,
        num_lookahead_tokens=_HO_NUM_SPEC,
        use_v2_model_runner=False,
        is_mm_encoder_only=False,
        is_pooling_model=False,
    )


def _ho_kv_cache_config(groups):
    return _ho_kv.KVCacheConfig(
        num_blocks=_HO_NB, kv_cache_tensors=[], kv_cache_groups=groups,
        prefix_cache_retention_interval=0, kv_cache_layout=None,
        hisparse_host_num_blocks=None)


def _ho_build_qwen4(idx_first=True):
    """The hand-built qwen4 worker-form KVCacheConfig (the 6-group NB=301
    geometry of the banked boot lines; the r421 proof's
    build_worker_config). idx_first=False puts the 11 attn specs FIRST in
    the wrapper dict -- a synthetic REVERSED order (our lane is idx
    first): the discriminator for a silently-wrong flattened walk."""
    _gdn = dict(block_size=_HO_BS, shapes=((16, 128, 128), (3072, 4)),
                dtypes=(torch.bfloat16, torch.float32), page_size_padded=589824,
                mamba_cache_mode="align", num_speculative_blocks=3,
                num_prefill_checkpoint_blocks=0, tp_replicated=False)
    groups = []
    for g in range(3):
        names = [f"model.layers.{g * 10 + i}.self_attn.gdn" for i in range(10)]
        groups.append(_ho_kv.KVCacheGroupSpec(
            layer_names=names, kv_cache_spec=_ho_kv.MambaSpec(**_gdn)))
    ple_spec = _ho_kv.MambaSpec(
        block_size=_HO_BS, shapes=((98304,),), dtypes=(torch.bfloat16,),
        page_size_padded=589824, mamba_cache_mode="align",
        num_speculative_blocks=3, num_prefill_checkpoint_blocks=0, tp_replicated=True)
    groups.append(_ho_kv.KVCacheGroupSpec(
        layer_names=["model.layers.0.ple.conv"], kv_cache_spec=ple_spec))
    cb_spec = _ho_kv.CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
    groups.append(_ho_kv.KVCacheGroupSpec(
        layer_names=[f"model.layers.{i}.self_attn.ring" for i in range(11)],
        kv_cache_spec=cb_spec))
    idx = {f"model.layers.{i}.self_attn.idx": _ho_kv.MLAAttentionSpec(
        block_size=_HO_BS, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn,
        tokens_per_state=4, head_size_v=0) for i in range(11)}
    attn = {f"model.layers.{i}.self_attn.kv": _ho_kv.FullAttentionSpec(
        block_size=_HO_BS, num_kv_heads=1, head_size=256,
        dtype=torch.float8_e4m3fn) for i in range(11)}
    per_layer = {}
    for part in ((idx, attn) if idx_first else (attn, idx)):
        per_layer.update(part)
    groups.append(_ho_kv.KVCacheGroupSpec(
        layer_names=list(per_layer.keys()),
        kv_cache_spec=_ho_kv.UniformTypeKVCacheSpecs(
            block_size=_HO_BS, kv_cache_specs=per_layer)))
    return _ho_kv_cache_config(groups)


def _ho_build_dense(form):
    """The hand-built DENSE qwen3.8 GDN-hybrid worker KVCacheConfig: 3
    mamba groups x 16 layers + 17 full-attention layers as group 3. The
    banked numbers: page 851968, tokens-per-page 832, attention block 64
    (the r47c scheduler walk's own lines + the args dump). form="plain":
    a bare FullAttentionSpec group; form="wrapper": a UNIFORM
    UniformTypeKVCacheSpecs wrapper over the same 17 specs (the two
    assembly classes a hybrid attention group can take)."""
    groups = []
    for g in range(3):
        spec = _ho_kv.MambaSpec(
            block_size=_HO_DENSE_TPP, shapes=((16, 128, 128), (3072, 4)),
            dtypes=(torch.bfloat16, torch.float32), page_size_padded=_HO_DENSE_PAGE,
            mamba_cache_mode="align", num_speculative_blocks=3,
            num_prefill_checkpoint_blocks=0, tp_replicated=False)
        names = [f"model.layers.{g * 16 + i}.self_attn.gdn" for i in range(16)]
        groups.append(_ho_kv.KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec))
    anames = [f"model.layers.{i}.self_attn.attn" for i in range(17)]

    def _fa():
        return _ho_kv.FullAttentionSpec(
            block_size=_HO_DENSE_BLOCK, num_kv_heads=2, head_size=256,
            dtype=torch.float8_e4m3fn)

    if form == "plain":
        spec = _fa()
    else:
        spec = _ho_kv.UniformTypeKVCacheSpecs(
            block_size=_HO_DENSE_BLOCK, kv_cache_specs={n: _fa() for n in anames})
    groups.append(_ho_kv.KVCacheGroupSpec(layer_names=anames, kv_cache_spec=spec))
    return _ho_kv_cache_config(groups)


def _ho_build_plain(n_groups):
    """The plain-spec multi-group class (no mamba, no wrapper -- gemma-4's
    six attention groups assemble this way): n plain attention groups."""
    groups = []
    for g in range(n_groups):
        spec = _ho_kv.FullAttentionSpec(
            block_size=16, num_kv_heads=1 + g, head_size=256, dtype=torch.bfloat16)
        groups.append(_ho_kv.KVCacheGroupSpec(
            layer_names=[f"model.layers.{i}.self_attn.attn" for i in range(4 * g, 4 * g + 4)],
            kv_cache_spec=spec))
    return _ho_kv_cache_config(groups)


def _ho_build_single():
    """The single-group dense class (one plain attention group): the
    adapter's _walk_needed is False -- no walk, no walk lines."""
    spec = _ho_kv.FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    return _ho_kv_cache_config([_ho_kv.KVCacheGroupSpec(
        layer_names=[f"model.layers.{i}.self_attn.attn" for i in range(32)],
        kv_cache_spec=spec)])


def _ho_dump(cfg):
    """The content signature of a KVCacheConfig: per group the spec type,
    the layer names, the block size, the heads/head size/dtype."""
    rows = []
    for grp in cfg.kv_cache_groups:
        s = grp.kv_cache_spec
        rows.append((type(s).__name__, tuple(grp.layer_names), s.block_size,
                     getattr(s, "num_kv_heads", None), getattr(s, "head_size", None),
                     str(getattr(s, "dtype", None))))
    return (cfg.num_blocks, len(cfg.kv_cache_groups), tuple(rows))


# ---- H4: the handoff identity ---------------------------------------------
_ho_worker = _ho_build_qwen4()
_ho_sched = _ho_fn([_ho_worker])
_ho_hand = getattr(_ho_sched, _HO_ATTR, None)
_ho_check("H4a the wrapped call attaches the worker config handoff (the"
          " attribute IS the worker config OBJECT)",
          _ho_hand is _ho_worker and _ho_sched is not _ho_worker,
          f"attr={_HO_ATTR} is_worker_cfg={_ho_hand is _ho_worker}")
_ho_check("H4b the flatten STANDS on the returned scheduler config (group 5 a"
          " bare idx spec -- NOT a backport of upstream 43c1db8c) with the"
          " block count + the group count intact",
          _ho_sched.num_blocks == _HO_NB and len(_ho_sched.kv_cache_groups) == 6
          and type(_ho_sched.kv_cache_groups[_HO_FA_GROUP].kv_cache_spec)
          is _ho_kv.MLAAttentionSpec,
          f"groups={len(_ho_sched.kv_cache_groups)}"
          f" g5={type(_ho_sched.kv_cache_groups[_HO_FA_GROUP].kv_cache_spec).__name__}")
_ho_flat = _ho_stock([_ho_worker])
_ho_check("H4c the stock function (reached through __wrapped__) returns the"
          " same flatten with NO handoff attribute",
          getattr(_ho_flat, _HO_ATTR, None) is None
          and _ho_dump(_ho_flat) == _ho_dump(_ho_sched))
_ho_sched_b = _ho_fn([_ho_worker])
_ho_check("H4d every wrapped call returns a FRESH scheduler config, each"
          " carrying the handoff (the worker config object is never the"
          " returned object)",
          _ho_sched_b is not _ho_sched and _ho_sched_b is not _ho_worker
          and getattr(_ho_sched_b, _HO_ATTR, None) is _ho_worker)
_ho_check("H4e the handoff is SCHEDULER-ONLY by construction: the worker"
          " config object itself NEVER carries the attribute after any"
          " number of wrapped calls (the hook attaches to the RETURNED"
          " scheduler config only -- the worker-role walk cannot read a"
          " handoff, and the adapter's walk guard reads it on the SCHEDULER"
          " role alone)",
          not hasattr(_ho_worker, _HO_ATTR)
          and _ho_worker.__dict__.get(_HO_ATTR) is None,
          f"worker_has_attr={hasattr(_ho_worker, _HO_ATTR)}")
_ho_gate("P74T_HANDOFF_IDENTITY_OK", 4)

# ---- H5: the installed adapter's scheduler-role walk ---------------------
# ORDER LAW (the live boot's own): the lmcache_connector hook target
# execs FIRST (it installs the src-override finder), then the integration
# package execs the KIT bytes.
import vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector as _ho_lmc  # noqa: E402,F401

_ho_kit = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration.vllm_v1_adapter")
_ho_capture(_ho_kit.__name__)
from vllm.distributed.kv_transfer.kv_connector.factory import (  # noqa: E402
    KVConnectorFactory as _HoFactory,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole as _HoRole,
)


class _HoFakeLookup:
    """The fake at the LookupClientFactory seam (the r421 proof's form: a
    lookup answers 0, never None -- the real client's empty-store miss)."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    def lookup(self, token_ids, lookup_id=None, request_configs=None):
        self.calls.append((self.name, len(token_ids or ())))
        return 0

    def clear_lookup_status(self, request_id=None):
        self.calls.append((self.name, "clear"))


class _HoFakeFactory:
    def __init__(self):
        self.clients = []
        self.n = 0

    def create_lookup_client(self, config, metadata, mode=None, *a, **k):
        self.n += 1
        cli = _HoFakeLookup(f"client{self.n}")
        self.clients.append(cli)
        return cli


class _HoParent:
    """the wrapper's hand-off to the impl: the scheduler config attribute"""

    def __init__(self, cfg):
        self._kv_cache_config = cfg


def _ho_walk_lines(lines):
    return [ln for ln in lines if any(key in ln for key in _HO_LINE_KEYS)]


def _ho_book(eng):
    """the walk's bookkeeping signature: the impl's own walk fields of
    simple type (ints/strings/lists thereof), by name -- comparable
    across walks; clients, configs and engines are not simple."""
    def simple(v):
        if isinstance(v, (list, tuple)):
            return all(simple(x) for x in v)
        return v is None or isinstance(v, (int, float, bool, str))
    out = {k: repr(list(v) if isinstance(v, tuple) else v)
           for k, v in sorted(vars(eng).items())
           if k.startswith(("_fa_", "_attn_", "_mamba_", "_idx_")) and simple(v)}
    out["_idx_geom"] = repr(getattr(eng, "_idx_geom", None))
    return out


def _ho_reseed_chunk():
    """Re-arm the process-wide lmcache config SINGLETON's chunk_size to
    the UN-WALKED env value before a construction. THE SINGLETON-MUTATION
    LAW (H5g): the adapter's config is lmcache_get_or_create_config() --
    ONE LMCacheEngineConfig per process -- and the walk's chunk forcing
    MUTATES it in place. After any hybrid walk NO later construction in
    the same process logs the forcing line. A live engine constructs
    once per process (the bank: one forcing line in each of Worker_TP0,
    Worker_TP1 and EngineCore); this proof constructs many times, so
    every construction re-arms the singleton to the state a process of
    its own would have started from."""
    _ho_kit.lmcache_get_or_create_config().chunk_size = _HO_CHUNK0


def _ho_make(make_stub, cfg):
    """the REAL factory route (the scheduler's own construction) over a
    FRESH config carrier with the singleton re-armed (see
    _ho_reseed_chunk)"""
    stub = make_stub()
    _ho_reseed_chunk()
    _ho_kit.LookupClientFactory = _HoFakeFactory()
    _HO_CAP.clear()
    conn = _HoFactory.create_connector(config=stub, role=_HoRole.SCHEDULER, kv_cache_config=cfg)
    return conn._lmcache_engine, _ho_walk_lines(_HO_CAP.lines), _ho_kit.LookupClientFactory.n


_ho_check("H5a the installed adapter module is the KIT bytes and names the"
          " handoff attribute (the r421 bytes)",
          hasattr(_ho_kit, "ARC_LMC_MX_INTEROP")
          and _ho_kit._ARC_WORKER_CONFIG_ATTR == _HO_ATTR,
          f"module={_ho_kit.__name__}")
_ho_eng, _ho_lines, _ho_nclients = _ho_make(lambda: _ho_build_stub(), _ho_sched)
_ho_check("H5b the REAL factory route (the scheduler's own construction): the"
          " installed adapter's walk is the DERIVED line list (idx=11, the"
          " chunk forcing, the hybrid line fa_gidx=5, source=handoff)",
          _ho_lines == _HO_WALK_HOOKED,
          f"lines={_ho_lines}")
_ho_check("H5c the live walk object: the INSTALLED impl class, fa_gidx=5,"
          " attn bs=1152, 11 attn names; the ctor reached its lookup-client"
          " seam",
          type(_ho_eng) is _ho_kit.LMCacheConnectorV1Impl
          and _ho_eng._fa_group_idx == _HO_FA_GROUP
          and _ho_eng._attn_block_size == _HO_BS
          and len(_ho_eng._attn_layer_names) == 11
          and _ho_nclients >= 1,
          f"cls={type(_ho_eng).__name__} fa_gidx={_ho_eng._fa_group_idx}"
          f" attn_bs={_ho_eng._attn_block_size} clients={_ho_nclients}")
_ho_check("H5d the defect lines are ABSENT from the hooked walk (no idx=22,"
          " no attn=0/fa_gidx=0 hybrid line)",
          not any(_HO_IDX_22 in _ho_ln or _HO_DEFECT in _ho_ln for _ho_ln in _ho_lines))
_ho_kit.LookupClientFactory = _HoFakeFactory()
_ho_reseed_chunk()
_HO_CAP.clear()
_ho_eng_direct = _ho_kit.LMCacheConnectorV1Impl(
    _ho_build_stub(), _HoRole.SCHEDULER, _HoParent(_ho_sched))
_ho_lines_direct = _ho_walk_lines(_HO_CAP.lines)
_ho_check("H5e the DIRECT construction (the r421 proof's CP4f form): the same"
          " walk lines and the same bookkeeping",
          _ho_lines_direct == _HO_WALK_HOOKED and _ho_book(_ho_eng_direct) == _ho_book(_ho_eng),
          f"lines={_ho_lines_direct}")
_ho_eng_w, _ho_lines_w, _ho_nc = _ho_make(lambda: _ho_build_stub(), _ho_worker)
_ho_check("H5f the walk through the handoff IS the walk over the worker config"
          " (the pre-r421 'worker-form' semantic, the worker role's own): the"
          " same bookkeeping, the same lines but the source word",
          _ho_book(_ho_eng_w) == _ho_book(_ho_eng)
          and _ho_lines_w == _HO_WALK_WORKER,
          f"lines={_ho_lines_w}")
# THE SINGLETON-MUTATION LAW -- measured, never assumed: a construction
# AFTER a walk (the singleton NOT re-armed) must log no forcing line.
_ho_cfg_s = _ho_kit.lmcache_get_or_create_config()
_ho_kit.LookupClientFactory = _HoFakeFactory()
_HO_CAP.clear()
_ho_eng_again = _ho_kit.LMCacheConnectorV1Impl(
    _ho_build_stub(), _HoRole.SCHEDULER, _HoParent(_ho_sched))
_ho_lines_again = _ho_walk_lines(_HO_CAP.lines)
_ho_check("H5g THE SINGLETON-MUTATION LAW: the adapter's config is the"
          " PROCESS-WIDE lmcache singleton (lmcache_get_or_create_config: one"
          " LMCacheEngineConfig per process, built from the LMCACHE_* env) and"
          " the walk's chunk forcing MUTATES it in place -- every impl holds"
          " the SAME object; after a walk it reads the mamba tokens_per_page"
          " ({}); a construction after a walk (the singleton NOT re-armed)"
          " logs NO forcing line while its walk lines and bookkeeping are"
          " otherwise IDENTICAL -- so a hybrid walk forces once per process"
          " (the bank: one forcing line in each of Worker_TP0, Worker_TP1 and"
          " EngineCore)".format(_HO_BS),
          _ho_eng.config is _ho_cfg_s and _ho_eng_w.config is _ho_cfg_s
          and _ho_eng_direct.config is _ho_cfg_s
          and _ho_eng_again.config is _ho_cfg_s
          and _ho_cfg_s.chunk_size == _HO_BS
          and _ho_lines_again == [_ho_ln for _ho_ln in _HO_WALK_HOOKED
                              if _HO_CHUNK_FORCE not in _ho_ln]
          and _ho_book(_ho_eng_again) == _ho_book(_ho_eng),
          f"same_object={_ho_eng.config is _ho_cfg_s and _ho_eng_again.config is _ho_cfg_s}"
          f" chunk_size={_ho_cfg_s.chunk_size} lines={_ho_lines_again}")
_ho_eng_r, _ho_lines_r, _ho_nc = _ho_make(lambda: _ho_build_stub(), _ho_sched)
_ho_check("H5h the re-arm restores the un-walked state: a construction after"
          " it logs the FULL derived list again (the forcing line back) and"
          " forces the singleton once more",
          _ho_lines_r == _HO_WALK_HOOKED and _ho_cfg_s.chunk_size == _HO_BS
          and _ho_book(_ho_eng_r) == _ho_book(_ho_eng),
          f"chunk_size={_ho_cfg_s.chunk_size} lines={_ho_lines_r}")
_ho_gate("P74T_HANDOFF_WALK_OK", 5)

# ---- H6: the fail-loud on the UNHOOKED flatten ---------------------------
_ho_kit.LookupClientFactory = _HoFakeFactory()
_ho_reseed_chunk()
_HO_CAP.clear()
try:
    _ho_kit.LMCacheConnectorV1Impl(_ho_build_stub(), _HoRole.SCHEDULER, _HoParent(_ho_flat))
    _ho_raised = None
except ValueError as _ho_exc:
    _ho_raised = str(_ho_exc)
_ho_loud_lines = _ho_walk_lines(_HO_CAP.lines)
_ho_check("H6a the installed adapter on the UNHOOKED flatten logs the r420"
          " EngineCore triple BYTE-EXACT (idx=22, the chunk forcing, the"
          " attn=0/fa_gidx=0 hybrid line) -- the convicted state reproduced",
          _ho_loud_lines == _HO_DEFECT_TRIPLE,
          f"lines={_ho_loud_lines}")
_ho_check("H6b ... and FAILS LOUD there (the r421 ValueError; the exact"
          " pre-r421 state refuses at boot, before any store)",
          _ho_raised is not None and "arc r421: LMCache scheduler-role walk" in _ho_raised,
          (_ho_raised or "NO RAISE")[:160])
_ho_gate("P74T_HANDOFF_LOUD_OK", 6)

# ---- H7: the other lanes (the hook attaches on EVERY model) --------------
# THE LAW: for every geometry the scheduler-role walk THROUGH THE HANDOFF
# equals the walk over the worker config (what the worker side holds and
# what a correct scheduler plan must mirror). The pre-r421 walk (the stock
# flatten, no handoff) is walked beside it: identical for the plain-spec
# and uniform classes; silently wrong for the reversed wrapper (no missing
# fa group -> the loud gate cannot see it); the loud refuse for the
# idx-first wrapper (H6).
#      label, worker cfg, stub factory (a FRESH carrier per construction),
#      hooked lines, worker lines, the pre-r421 (stock flatten) VERDICT
#      CLASS, the stock flatten's content == worker's
#      "same"   the flat walk IS the worker-form walk (lines + bookkeeping):
#               the hook changes no plan on this geometry
#      "wrong"  SILENTLY WRONG (the reversed wrapper -- no loud gate fires)
#      "refuse" the loud refuse (the r420 triple + the r421 ValueError)
#      The class is an explicit field, never derived from a line-list
#      equality: the flat walk and the hooked walk can never compare equal
#      as lists -- the source word itself differs.
_ho_cases = (
    ("dense-plain", _ho_build_dense("plain"), lambda: _ho_build_stub(_HO_DENSE_BLOCK),
     _HO_DENSE_HOOKED, _HO_DENSE_WORKER, "same", True),
    ("dense-wrapper", _ho_build_dense("wrapper"), lambda: _ho_build_stub(_HO_DENSE_BLOCK),
     _HO_DENSE_HOOKED, _HO_DENSE_WORKER, "same", False),
    ("plain-6", _ho_build_plain(6), lambda: _ho_build_stub(16),
     _HO_PLAIN_HOOKED, _HO_PLAIN_WORKER, "same", True),
    ("qwen4-reversed", _ho_build_qwen4(idx_first=False), lambda: _ho_build_stub(),
     _HO_WALK_HOOKED, _HO_WALK_WORKER, "wrong", False),
    ("qwen4-idx-first", _ho_build_qwen4(), lambda: _ho_build_stub(),
     _HO_WALK_HOOKED, _HO_WALK_WORKER, "refuse", False),
)
_ho_books = {}
_ho_lines_by = {}
for (_ho_label, _ho_w, _ho_mk, _ho_exp_h, _ho_exp_w, _ho_cls,
     _ho_dump_eq) in _ho_cases:
    _ho_s = _ho_fn([_ho_w])
    _ho_f = _ho_stock([_ho_w])
    _ho_dump_got = _ho_dump(_ho_f) == _ho_dump(_ho_w)
    _ho_check(f"H7a [{_ho_label}] the handoff IS the worker config; the stock"
              f" flatten's content {'==' if _ho_dump_eq else '!='} the worker"
              f" config (the wrapper {'stands' if not _ho_dump_eq else 'is not in play'})",
              getattr(_ho_s, _HO_ATTR, None) is _ho_w and _ho_dump_got == _ho_dump_eq,
              f"handoff={getattr(_ho_s, _HO_ATTR, None) is _ho_w} dump_equal={_ho_dump_got}")
    _ho_e_h, _ho_l_h, _ho_nc = _ho_make(_ho_mk, _ho_s)
    _ho_b_h = _ho_book(_ho_e_h)
    _ho_e_w, _ho_l_w, _ho_nc = _ho_make(_ho_mk, _ho_w)
    _ho_b_w = _ho_book(_ho_e_w)
    _ho_books[_ho_label] = (_ho_b_h, _ho_b_w)
    _ho_lines_by[_ho_label] = (_ho_l_h, _ho_l_w)
    _ho_check(f"H7b [{_ho_label}] THE LAW: the walk through the handoff equals"
              f" the walk over the worker config (bookkeeping + lines but the"
              f" source word), and both are the DERIVED lists"
              f" (fa_gidx={_ho_e_h._fa_group_idx})",
              _ho_l_h == _ho_exp_h and _ho_l_w == _ho_exp_w and _ho_b_h == _ho_b_w,
              f"hooked={_ho_l_h} worker={_ho_l_w}")
    if _ho_cls == "refuse":
        _ho_err = None
        _ho_kit.LookupClientFactory = _HoFakeFactory()
        _ho_reseed_chunk()
        _HO_CAP.clear()
        try:
            _HoFactory.create_connector(
                config=_ho_mk(), role=_HoRole.SCHEDULER, kv_cache_config=_ho_f)
        except ValueError as _ho_exc:
            _ho_err = str(_ho_exc)
        _ho_l_f = _ho_walk_lines(_HO_CAP.lines)
        _ho_check(f"H7c [{_ho_label}] the pre-r421 walk (the stock flatten, no"
                  f" handoff) REFUSES LOUD: the r420 triple, then the r421"
                  f" ValueError",
                  _ho_l_f == _HO_DEFECT_TRIPLE and _ho_err is not None
                  and "arc r421: LMCache scheduler-role walk" in _ho_err,
                  f"lines={_ho_l_f} err={(_ho_err or 'none')[:60]}")
    else:
        _ho_e_f, _ho_l_f, _ho_nc = _ho_make(_ho_mk, _ho_f)
        _ho_b_f = _ho_book(_ho_e_f)
        if _ho_cls == "same":
            _ho_check(f"H7c [{_ho_label}] the pre-r421 walk (the stock flatten,"
                      f" no handoff) is UNCHANGED by the hook: the SAME walk"
                      f" lines as the worker-form walk and the SAME bookkeeping"
                      f" as the hooked walk -- the hook changes no plan on this"
                      f" geometry, it only names the walk's source",
                      _ho_l_f == _ho_exp_w and _ho_b_f == _ho_b_h
                      and _ho_b_f == _ho_b_w,
                      f"lines={_ho_l_f} book_eq={_ho_b_f == _ho_b_h}")
        else:
            _ho_check(f"H7d [{_ho_label}] the DISCRIMINATOR: the pre-r421 walk is"
                      f" SILENTLY WRONG (22 'attention' layers, no idx class -- a"
                      f" bare attn spec over all 22 names) where the hooked walk"
                      f" classifies 11 + 11; the loud gate cannot see it",
                      _ho_l_f == _HO_REVERSED_FLAT and _ho_b_f != _ho_b_h
                      and len(_ho_e_f._attn_layer_names) == 22
                      and len(_ho_e_f._idx_layer_names) == 0
                      and len(_ho_e_h._attn_layer_names) == 11
                      and len(_ho_e_h._idx_layer_names) == 11,
                      f"flat={_ho_l_f}")
_ho_check("H7e the ASSEMBLY FORM does not change the dense scheduler plan: the"
          " plain group and the uniform wrapper give the SAME hooked walk"
          " lines and bookkeeping, and those lines carry the banked r47c"
          " pair BYTE-EXACT",
          _ho_lines_by["dense-plain"] == _ho_lines_by["dense-wrapper"]
          and _ho_books["dense-plain"][0] == _ho_books["dense-wrapper"][0]
          and _ho_lines_by["dense-plain"][0][:2] == [_HO_DENSE_CHUNK, _HO_DENSE_HYBRID],
          f"lines={_ho_lines_by['dense-plain'][0]}")
_ho_single = _ho_build_single()
_ho_s1 = _ho_fn([_ho_single])
_ho_f1 = _ho_stock([_ho_single])
_ho_e_s1, _ho_l_s1, _ho_nc = _ho_make(lambda: _ho_build_stub(16), _ho_s1)
_ho_e_f1, _ho_l_f1, _ho_nc = _ho_make(lambda: _ho_build_stub(16), _ho_f1)
_ho_check("H7f [single-group dense] the walk is NOT taken (the adapter's own"
          " _walk_needed gate): no walk line in either form, the walk"
          " bookkeeping left at its initializers, the lmcache singleton's"
          " chunk size UNTOUCHED (no walk -> no forcing), identical through"
          " the handoff and on the stock flatten -- the hook changes nothing"
          " (the handoff still attached, the content untouched)",
          getattr(_ho_s1, _HO_ATTR, None) is _ho_single
          and _ho_dump(_ho_f1) == _ho_dump(_ho_single)
          and _ho_l_s1 == [] and _ho_l_f1 == []
          and _ho_book(_ho_e_s1) == _ho_book(_ho_e_f1)
          and _ho_cfg_s.chunk_size == _HO_CHUNK0
          and _ho_e_s1._fa_group_idx == 0 and _ho_e_s1._attn_block_size is None
          and _ho_e_s1._attn_layer_names == [] and _ho_e_s1._mamba_group_idx is None,
          f"lines={_ho_l_s1} book_eq={_ho_book(_ho_e_s1) == _ho_book(_ho_e_f1)}"
          f" chunk_size={_ho_cfg_s.chunk_size}")
_ho_gate("P74T_HANDOFF_DENSE_OK", 7)
# ---- ASSERT-SLICE-END ----

assert len(_HO_MARKERS) == 7, _HO_MARKERS
print("R422_HANDOFFPROOF_OK (markers=7 checks={} fails=0 cp0=1)".format(_HO_CHECKS), flush=True)
print("P74T_IMAGE_ASSERTS_OK")
ASSERT_EOF

cat > "$CTX/Dockerfile" <<DOCKERFILE_EOF
# SPDX-License-Identifier: Apache-2.0
# Dockerfile.p74t (r422) -- the P7.7 R421-FIX CANDIDATE: p74s + the
# 3-FILE overlay (the r421 adapter + the NEW sched_kv_config_handoff
# wheel hook + the platform _WHEEL_HOOKS entry) of the fad813da
# content commit (PR #408, the r421 wrong-slot-plan fix): upstream
# v0.30.0's generate_scheduler_kv_cache_config deep-copies the worker
# KVCacheConfig and FLATTENS every UniformTypeKVCacheSpecs wrapper
# group to its FIRST per-layer spec -- on qwen4 the group-5 wrapper
# over the 22 per-layer attention specs has the 11 compressed idx
# MLAAttentionSpec members first, so the scheduler config carries
# group 5 as a bare idx spec, the adapter's scheduler-role walk takes
# the plain-idx arm, _fa_group_idx stays at its MAMBA group-0
# initializer and the slot formula reads the WRONG TABLE (the r420
# p2-SALAD + 0-of-1536 MTP acceptance over a byte-true seam -- 174 of
# 368 attention events per rank on the request's GDN rows, 194 on the
# null block 0, NOT ONE on a block the request holds).
# THE FIX: the NEW wheel hook wraps generate_scheduler_kv_cache_config
# on vllm.v1.engine.core, lets the upstream flatten STAND and
# attaches the ORIGINAL unflattened worker config as
# arc_worker_kv_cache_config (NOT a backport of 43c1db8c, first
# released v0.35.0); one _WHEEL_HOOKS entry in platform.py; the
# adapter's scheduler-role walk reads the handoff and FAILS LOUD at
# boot on the unhooked flatten. Convicted on the REAL scheduler
# offline (tools/ar/r421_derive_oracle.py 64/64 + the handoff proof
# tools/ar/r422_handoffproof_p74s.py 47/47; the live re-leg owed by
# the r422 followup). Kit: the adapter 5431 -> 5514 lines (md5
# 1c4ae5e9 -> 49f4d10b); the NEW hook 99 lines (md5 83b4baa1); the
# platform +1 entry (md5 c92d5dc2 -> 6dc9ad4b).
# In-image asserts: the 3-file overlay installed byte-identical; the
# EIGHT inherited kit md5s; the 410 pins at expected counts (THE
# TWO-READER LAW: grep lines vs str.count occurrences, both recorded
# per pin) + the 27 stale forms PROVEN GONE (the stale-image
# refusal); the AST census + the r398/r400/r402/r405/r407/r410/r412/
# r418 ordering laws + THE R421 HOOK-ORDER LAW; py_compile over the
# whole kit; the import smoke + the registration/adapter chain + the
# r372 resolver + THE ITEMSIZE PROBE + THE DETECTOR ROUTE PROOF +
# THE PUBLISH PROOF + THE SHADOW ROUTE PROOF + THE R418 HANDSHAKE +
# THE HANDOFF SLICE (the offline proof's own 47-check slice embedded
# verbatim, CPU-only, --network none safe).
# Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING
# CANDIDATE -- NOT a certificate (law 11).
FROM vllm-arc:v0.30.0-b70-p74s

ARG FORK_SHA=unknown
ARG BUILT=unknown

COPY vllm_gaudi /tmp/p74t_st/vllm_gaudi
COPY overlay.md5 p74t_image_assert.py /tmp/p74t_st/

RUN set -euxo pipefail; \
    SP=/opt/venv/lib/python3.12/site-packages; \
    cp /tmp/p74t_st/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py \
       \$SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py; \
    cp /tmp/p74t_st/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py \
       \$SP/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py; \
    cp /tmp/p74t_st/vllm_gaudi/xpu/platform.py \
       \$SP/vllm_gaudi/xpu/platform.py; \
    find \$SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \
    export LD_LIBRARY_PATH=/opt/venv/lib:\$SP/torch/lib; \
    /opt/venv/bin/python /tmp/p74t_st/p74t_image_assert.py; \
    { cat /etc/vllm-arc/IMAGE_MANIFEST; \
      echo "p74t=P7.7 R421-FIX CANDIDATE -- p74s + the 3-file overlay (the r421 adapter + the NEW sched_kv_config_handoff wheel hook + the platform _WHEEL_HOOKS entry) of the \${FORK_SHA} content commit (PR #408, the r421 wrong-slot-plan fix): upstream v0.30.0's generate_scheduler_kv_cache_config deep-copies the worker KVCacheConfig and FLATTENS every UniformTypeKVCacheSpecs wrapper group to its FIRST per-layer spec -- on qwen4 the group-5 wrapper over the 22 per-layer attention specs has the 11 compressed idx MLAAttentionSpec members first, so the scheduler config carries group 5 as a bare idx spec, the adapter's scheduler-role walk takes the plain-idx arm, _fa_group_idx stays at its MAMBA group-0 initializer and the slot formula reads the WRONG TABLE (the r420 p2-SALAD + 0-of-1536 MTP acceptance over a byte-true seam); the fix: the NEW wheel hook wraps generate_scheduler_kv_cache_config on vllm.v1.engine.core, lets the upstream flatten STAND and attaches the ORIGINAL unflattened worker config as arc_worker_kv_cache_config (NOT a backport of 43c1db8c, first released v0.35.0), one _WHEEL_HOOKS entry in platform.py, the adapter's scheduler-role walk reads the handoff and FAILS LOUD at boot on the unhooked flatten; convicted on the real scheduler offline (the r421 oracle 64/64 + the r422 handoff proof 47/47); kit: the adapter 5431 -> 5514 lines (md5 1c4ae5e9 -> 49f4d10b), the NEW hook 99 lines (md5 83b4baa1), the platform +1 entry (md5 c92d5dc2 -> 6dc9ad4b). In-image asserts: the 3-file overlay installed byte-identical; the EIGHT inherited kit md5s; the 410 pins + the 27 stale forms PROVEN GONE; the AST census + the ordering laws + THE R421 HOOK-ORDER LAW; py_compile over the whole kit; the import smoke + the registration/adapter chain + the r372 resolver + the itemsize probe + the detector route proof + THE PUBLISH PROOF + THE SHADOW ROUTE PROOF + THE R418 HANDSHAKE + THE HANDOFF SLICE. Serve vehicle UNCHANGED (the r386 build c02fa7a2). WORKING CANDIDATE -- NOT a certificate (law 11)."; \
      echo "p74t_fork_sha=\${FORK_SHA}"; \
      echo "p74t_built=\${BUILT}"; \
      echo "p74t_built_by=r422"; \
      echo "p74t_parent=p74s_fork_sha=$P74S_SHA"; \
      echo "p74t_grandparent=p74r_fork_sha=$P74R_SHA"; \
      echo "p74t_greatgrandparent=p74q_fork_sha=$P74Q_SHA"; \
      echo "p74t_greatgreatgrandparent=p74p_fork_sha=$P74P_SHA"; \
    } > /etc/vllm-arc/IMAGE_MANIFEST.p74t; \
    mv /etc/vllm-arc/IMAGE_MANIFEST.p74t /etc/vllm-arc/IMAGE_MANIFEST; \
    rm -rf /tmp/p74t_st; \
    tail -9 /etc/vllm-arc/IMAGE_MANIFEST
DOCKERFILE_EOF

BUILT=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "=== [r422] building $IMG FORK_SHA=$FORK_SHA BUILT=$BUILT (docker build only -- W14 undisturbed) ==="
docker build \
  --build-arg FORK_SHA="$FORK_SHA" \
  --build-arg BUILT="$BUILT" \
  -t "$IMG" \
  "$CTX"
echo "R422_P74T_BUILT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'tail -8 /etc/vllm-arc/IMAGE_MANIFEST'
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74t_fork_sha=$FORK_SHA\$" \
  || { echo "R422_MANIFEST_FORK_SHA_MISMATCH"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py' \
  | grep -q "$NEW_AD_MD5" \
  || { echo "R422_INSTALLED_AD_MD5_MISMATCH (want $NEW_AD_MD5)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py' \
  | grep -q "$NEW_HK_MD5" \
  || { echo "R422_INSTALLED_HK_MD5_MISMATCH (want $NEW_HK_MD5)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py' \
  | grep -q "$NEW_PF_MD5" \
  || { echo "R422_INSTALLED_PF_MD5_MISMATCH (want $NEW_PF_MD5)"; exit 1; }
# the manifest lineage: the parent's fork_sha must be readable in the
# built manifest (the tail -8 print shows the p74t block; this gate
# proves the parent line landed with it)
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'cat /etc/vllm-arc/IMAGE_MANIFEST' | grep -q "^p74t_parent=p74s_fork_sha=$P74S_SHA\$" \
  || { echo "R422_MANIFEST_PARENT_MISMATCH (want p74t_parent=p74s_fork_sha=$P74S_SHA)"; exit 1; }
# the installed kit proven as a SET, name-keyed (no line-order
# dependence; a missing file fails HERE, not silently)
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  "cd /opt/venv/lib/python3.12/site-packages && md5sum $KITF_AD $KITF_HK $KITF_PF $KITF_DE $KITF_TS" \
  > "$CTX/installed_kit.md5"
awk -v ad="$NEW_AD_MD5" -v hk="$NEW_HK_MD5" -v pf="$NEW_PF_MD5" -v de="$NEW_DE_MD5" -v ts="$NEW_TS_MD5" '
  $2 == "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py" { got["ad"]=1; if ($1 != ad) bad=" adapter=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/sched_kv_config_handoff.py" { got["hk"]=1; if ($1 != hk) bad=" hook=" $1 bad }
  $2 == "vllm_gaudi/xpu/platform.py" { got["pf"]=1; if ($1 != pf) bad=" platform=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py" { got["de"]=1; if ($1 != de) bad=" detector=" $1 bad }
  $2 == "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py" { got["ts"]=1; if ($1 != ts) bad=" shadow=" $1 bad }
  END { if (bad != "" || got["ad"] != 1 || got["hk"] != 1 || got["pf"] != 1 ||
            got["de"] != 1 || got["ts"] != 1) { print "R422_INSTALLED_KIT_MISMATCH" bad; exit 1 } }
' "$CTX/installed_kit.md5" \
  || { echo "R422_INSTALLED_KIT_SET_MISMATCH (the name-keyed 5-file verify failed)"; exit 1; }
echo "R422_INSTALLED_KIT_OK (the 5 kit files installed at the expected md5s, name-keyed)"
# THE POST-BUILD INSTALLED-BYTES ASSERT RE-RUN: the same staged assert
# text, this time against the BUILT image's OWN installed bytes in a
# transient --network none container -- NO cp (a pure verification: the
# in-build assert ran after the RUN's cp; this re-run proves the cp
# STUCK, i.e. the image layer itself holds the overlay bytes; the CTX
# dir mounts read-only, the assert only ever reads it)
docker run --rm --network none \
  -v "$CTX:/tmp/p74t_st:ro" \
  --entrypoint /bin/bash "$IMG" -c \
  'export LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib; \
   /opt/venv/bin/python /tmp/p74t_st/p74t_image_assert.py' \
  || { echo "R422_INSTALLED_ASSERT_FAILED (the built image's own bytes failed the staged assert)"; exit 1; }
echo "R422_INSTALLED_ASSERT_OK (the staged assert re-proven against the BUILT" \
     "image's own installed bytes: the 3 overlay + the 8 inherited + the 410" \
     "pins + the routes + the handshake + the handoff slice, --network none)"
echo "R422_IMAGE_OK $IMG p74t_fork_sha=$FORK_SHA (the kit verified installed as a SET: the overlay adapter md5 $NEW_AD_MD5 [the r421 fix] + the NEW hook md5 $NEW_HK_MD5 + the platform md5 $NEW_PF_MD5 [+1 _WHEEL_HOOKS entry] + the inherited detector md5 $NEW_DE_MD5 + the inherited shadow md5 $NEW_TS_MD5 [both = the r418 tenth-defect fix], name-keyed; the parent lineage $P74S_SHA present; the POST-BUILD assert re-run green on the image's OWN bytes -- the 410 pins at expected counts, the 27 stale forms GONE, the 8 inherited kit files byte-identical, the r398/r400/r402/r405/r407/r410/r412/r418 ordering laws + the r421 hook-order law + the itemsize probe + the detector route proof + THE PUBLISH PROOF + the shadow route proof + the r418 handshake + the handoff slice green)"
echo "R422_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) -- P7.7 r421-fix candidate cut; NEXT: the LIVE cell-C re-leg on THIS image (a separate leg -- the PRESENCE gates [arc r421: generate_scheduler_kv_cache_config wrapped + LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11) in the EngineCore process only] + the ABSENCE gates [the r421 fail-loud ValueError, the r418 unregistered-fallback line, any wheel-hook FAILED line] + the FM overlay through the REGISTERED view + no null-block attention label + the score-level identity contract + the MTP acceptance discriminator + the EXTHR pattern), then the LIVE dense-lane walk-line gate, then the per-lane LMC matrix (the MX menu), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg, then the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline), P8 the v0.33.0 base upgrade, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase)"
