#!/usr/bin/env bash
# r391_ship_p74j.sh -- ship the P7.7b r389+r390 kit-repair delta to the
# rig (the staging step BEFORE tools/ar/r391_build_p74j.sh runs there).
#
# WHY THIS IMAGE EXISTS (the improvement-convergence law): the r388 leg
# was the FIRST-EVER qwen4 LMCache boot and it died ~3 min in at the
# kit's own fail-loud p628 gate -- the walk is WRAPPER-BLIND: the 0.30
# hybrid-manager assembly wraps each group's spec in
# UniformTypeKVCacheSpecs, so the kit's raw isinstance chain matched
# NOTHING (attn_names=[], _mamba_group_idx=None, the dense-form
# metadata fallback, the p628 census walking every raw tensor -> the
# five-width raise [128, 140, 512, 196608, 573440]). The r388b survey
# located BOTH root defects: (1) the wrapper-blind classification walk
# (upstream-inherited -- the wheel ships its own fix pattern,
# iter_layer_specs() :1278-1287 + is_full_attention_spec() :1290-1304),
# and (2) the attn+mamba-only store/retrieve set (the compressed QSA
# idx cache NEVER joins -- externally hit tokens are never re-processed
# so idx states cannot be re-derived, and the unloaded external region
# holds unzeroed freed-block residue that can win topk slots = SILENT
# QUALITY CORRUPTION). The r389+r390 repair (the fork kit,
# +619/-2 at the 12c3fd7c content commit, PR #376, bank
# results/2026-12-08-p77-r389-r390-kitrepair/) fixes BOTH:
#   - r389 the per-layer (name, spec) walk: the UniformTypeKVCacheSpecs
#     branch FIRST iterating kv_cache_specs.items() (the wheel's own
#     iter_layer_specs() convention), MLAAttentionSpec-with-tokens_per_state
#     classified BEFORE the Full/Sliding branch (it SUBCLASSES
#     FullAttentionSpec -- the subclass trap), CircularBufferSpec (the
#     ring, prefix_cacheable False) skipped, the plain chains kept
#     VERBATIM below (the dense lane's certified ARC_LMC=0 path
#     byte-preserved);
#   - r390 the third cache class: QSAIdxPageConnector (block-granular,
#     the index-share law -- ONE block-id space), _init_qsa_idx_engine
#     (CPU-only, sync, the floored pool ratio), the register laws +
#     the vacuity guard, the lockstep lag-path "i"-tuple capture + the
#     mamba -> idx -> attn flush replay with the consistency laws, the
#     idx-first immediate store, the retrieve equality check, and THE
#     LOAD-EVENT INSTRUMENT ("LMCache load event: req=%s attn=%d idx=%d
#     tokens" -- the non-vacuity proof: lmcache 0.5.6 logs STORE events
#     but has NO INFO-level retrieval event, and the r388b dense-lane
#     vacuity proved ZERO actual LMC retrievals have EVER fired on ANY
#     lane -- the old 'etriev' gate was pattern-collision-blind).
# The re-leg rides a NEW image (the UNCHANGED-p74i pin is r388's
# record; the kit fix rides the build). The dense-lane preservation
# proof: every new site gates on the idx engine existing; on dense
# _idx_layer_names == [] -> nothing changes (the cert32 lmc boot
# records stay valid).
#
# THE OVERLAY IS ONE FILE: the lmcint/vllm_v1_adapter.py kit ONLY (the
# other EIGHT kit files byte-identical p74i -> p74j -- the delta gate
# below hard-proves it on the committed bytes; the build's in-image
# assert re-proves the inherited set on the INSTALLED bytes). The p74j
# candidate = p74i + this 1-file overlay.
#
# THE SERVE VEHICLE IS UNCHANGED AND IS A RIG-SIDE PIN (the r388
# precedent): the r386 build serve_arc_b70.sh md5
# c02fa7a2ea0b999eb6c74b3316e53ecc (the r372 repo form + the r383
# rig-side delta + the default-identical IEXP_W13B passthrough) lives
# at /root/build/serve_arc_b70.sh on the rig (persisted since the r386
# leg; the r388 preflight last verified it there). It is VERIFIED IN
# PLACE by this ship and NEVER re-shipped: the repo's
# tools/serve_arc_b70.sh is the r372 lineage (e344f6fa -- NO IEXP_W13B
# passthrough, NO r383 spec-flag delta) and shipping it would CLOBBER
# the rig's r386 build. ARC_LMC is the base script's own knob (the
# r388 leg ran with ZERO serve-side edits on this exact file).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 1-file kit delta tarball + .md5 sidecar, cut from the
#     COMMITTED bytes via git archive (content pin, never HEAD);
#   - tools/ar/r391_build_p74j.sh (the rig-side build runner);
#   - tools/ar/r392_lmc_releg_ab.sh (the re-leg A/B runner: cell A the
#     champion+LMC posture with THE CHURN-CELL GATE -- pass 1 a long
#     probe (store), CHURN ~384k unique tokens until the probe's blocks
#     evict from the native GPU prefix cache (the 16 GiB CPU store
#     survives), pass 2 local-hit-0/external-full THE LOAD FIRES -- the
#     first actual LMC retrieval on any lane; cell B the LMC-off
#     control with the REPAIRED KVTC/KVTIB gate forms).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern (a
# CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a certificate
# (law 11). Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r391_ship_p74j.sh
#   ssh rig: nohup setsid bash /root/build/r391_build_p74j.sh \
#     > /root/build/p74j_r391_build.log 2>&1 &
#   ssh rig: (after the build prints R391_DONE) the re-leg launch per
#     the r392_lmc_releg_ab.sh header.
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r391
P74J_SHA=12c3fd7cc6f43d5565e4adedafab7583c038b758
P74I_SHA=62e9c60c0ce5166ebdab8fad7b583169481490fa
KITF=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig-side r386 build pin
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the rig-side r383 backup
LEG_MD5=$(md5sum "$REPO/tools/ar/r392_lmc_releg_ab.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r391_build_p74j.sh" | cut -d' ' -f1)

echo "== r391 P7.7b kit-repair ship (the 1-file lmcint delta + the build runner + the UNCHANGED r386 serve build + the churn-cell re-leg runner)"
# content-pin, never HEAD-pin (the r300 law)
for f in "$KITF" tools/ar/r391_ship_p74j.sh tools/ar/r391_build_p74j.sh \
         tools/ar/r392_lmc_releg_ab.sh; do
  [ -f "$REPO/$f" ] || { echo "R391_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R391_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the overlay file must match the content pin EXACTLY (byte law)
git -C "$REPO" diff --quiet "$P74J_SHA" -- "$KITF" \
  || { echo "R391_SHIP_REFUSED ($KITF differs from the content commit $P74J_SHA)"; exit 1; }
# the 1-file overlay law, hard-gated: the vllm_gaudi delta from the p74i
# content commit to the pin names EXACTLY the kit adapter (the other
# eight kit files byte-unchanged -- the inherited-bytes half the build
# re-proves in-image)
DELTA_N=$(git -C "$REPO" diff --name-only "$P74I_SHA" "$P74J_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "1" ] \
  || { echo "R391_SHIP_REFUSED (the p74i->pin vllm_gaudi delta names $DELTA_N files, expected exactly 1)"; exit 1; }
DELTA_F=$(git -C "$REPO" diff --name-only "$P74I_SHA" "$P74J_SHA" -- vllm_gaudi/)
[ "$DELTA_F" = "$KITF" ] \
  || { echo "R391_SHIP_REFUSED (the delta file is '$DELTA_F', expected exactly $KITF)"; exit 1; }
git -C "$REPO" diff --quiet "$P74I_SHA" "$P74J_SHA" -- \
  vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py \
  vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py \
  vllm_gaudi/xpu/patches/lmcint/__init__.py \
  vllm_gaudi/xpu/patches/lmcint/utils.py \
  vllm_gaudi/xpu/patches/lmcache_hma_connector.py \
  vllm_gaudi/xpu/patches/mamba_lmcache_glue.py \
  vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py \
  vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py \
  || { echo "R391_SHIP_REFUSED (an inherited kit file drifted p74i->pin -- the overlay is 1 file)"; exit 1; }
echo "R391_DELTA_OK (p74i $P74I_SHA -> pin $P74J_SHA: exactly 1 vllm_gaudi file, the kit adapter -- the 8 inherited kit files byte-unchanged)"

# the pinned kit must really carry the r389+r390 repair: every new
# instrument byte-form count=1 + the p74i wrapper-blind walk head PROVEN
# GONE (byte-form keys, the r363b law -- the same set the build's
# in-image assert re-proves on the installed bytes)
PIN_K=$(git -C "$REPO" show "$P74J_SHA:$KITF")
need() {  # need <form> <label>
  local n
  n=$(printf '%s' "$PIN_K" | grep -cF -- "$1" || true)
  [ "$n" = "1" ] || { echo "R391_SHIP_REFUSED (pinned kit form wrong: $2 count=$n -- '$1')"; exit 1; }
}
need '                MLAAttentionSpec,' "the r389 import entry"
need '                UniformTypeKVCacheSpecs,' "the wrapper import entry"
need '                if isinstance(spec, UniformTypeKVCacheSpecs):' "THE R389 WRAPPER BRANCH (walk head)"
need '                        if isinstance(layer_spec, MambaSpec):' "per-layer mamba classification"
need '                            isinstance(layer_spec, MLAAttentionSpec)' "THE IDX THIRD CLASS (before Full/Sliding)"
need '                            and getattr(layer_spec, "tokens_per_state", 1) > 1' "the compressed-cache discriminator"
need '                elif isinstance(spec, MambaSpec):' "the plain mamba chain (dense preserved)"
need '                elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):' "the plain attn chain (dense preserved)"
need 'class QSAIdxPageConnector(GPUConnectorInterface):' "THE R390 CONNECTOR"
need 'def _init_qsa_idx_engine(' "the dedicated idx engine builder"
need '    engine_name = f"{ENGINE_NAME}-qsa_idx"' "the dedicated engine name"
need '                    "LMCache compressed idx layers: %d (third cache class; "' "the walk census line"
need '                        "QSA idx register: %d tensors (blocks=%d, "' "the register census line"
need '                            "QSA idx dtype override: row_bytes %d -> %d "' "the dtype-true override census"
need '            "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, "' "the pool scale-down census"
need '                        "LMCache load event: req=%s attn=%d idx=%d tokens",' "THE LOAD-EVENT INSTRUMENT"
need '                "arc r390: QSA idx engine built but no idx tensors "' "the register-tail vacuity guard"
need '                            f"QSA idx retrieve mismatch for req "' "the retrieve equality raise"
need '                            "i",' "the lag-path lockstep i-tuple capture"
need '                if kind != "i" or rid in failed or rid in idx_failed:' "the flush idx replay filter"
need '            if kind != "a" or rid in failed or rid in idx_failed:' "the attn replay consistency law"
need '                        "Lagged QSA idx store failed for req %s; dropping "' "the flush failure-propagation law"
OLDWALK=$(printf '%s' "$PIN_K" | grep -cE '^                if isinstance\(spec, MambaSpec\):$' || true)
[ "$OLDWALK" = "0" ] \
  || { echo "R391_SHIP_REFUSED (the p74i WRAPPER-BLIND walk head still present (count=$OLDWALK) -- the stale-kit arm fired: not the r389 bytes)"; exit 1; }
echo "R391_PIN_KIT_OK (pinned adapter carries BOTH repairs: the r389 wrapper-first per-layer walk + the r390 third cache class end-to-end [connector/engine/register/store/retrieve/load-event] -- 22 forms count=1, the wrapper-blind walk head GONE)"

# the serve build law, RIG-SIDE (the r388 precedent: the r386 build is
# the rig's persisted file -- verified in place, NEVER re-shipped; the
# repo's tools/serve_arc_b70.sh is the r372 lineage e344f6fa and must
# never overwrite the rig's r386 build)
RSV=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] \
  || { echo "R391_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r386 build $SERVE_MD5 -- restore per the r386 recipe (r386_serve_delta.py off the r383 backup) BEFORE this ship; never ship the repo's r372-lineage copy over it)"; exit 1; }
RBAK=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R391_SERVE_BAK_REFUSED (the rig's .r383bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R391_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r386 build $SERVE_MD5 + the r383 backup restorable @ $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)"

TARBALL="$DST/p74j_delta_r391.tar"
LOCAL_TB=$(mktemp -d)/p74j_delta_r391.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$P74J_SHA" -- "$KITF"
NFILES=$(git -C "$REPO" archive --format=tar "$P74J_SHA" -- "$KITF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R391_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74j_delta_r391.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r391_build_p74j.sh" "$RIG:/root/build/r391_build_p74j.sh"
scp -q "$REPO/tools/ar/r392_lmc_releg_ab.sh" "$RIG:/root/build/r392_lmc_releg_ab.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R391_SHIP_MD5_MISMATCH p74j_delta_r391.tar rig=$R local=$TMD5"; exit 1; }
echo "R391_SHIP_MD5_OK p74j_delta_r391.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74j_delta_r391.tar" ] \
  || { echo "R391_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74j_delta_r391.tar'"; exit 1; }
for pair in "tools/ar/r391_build_p74j.sh /root/build/r391_build_p74j.sh" \
            "tools/ar/r392_lmc_releg_ab.sh /root/build/r392_lmc_releg_ab.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R391_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R391_SHIP_MD5_OK $1 $L"
done
echo "R391_SERVE_MD5 $SERVE_MD5 (the r386 serve build -- UNCHANGED this rung; the leg's SERVE_MD5 pin)"
echo "R391_LEG_MD5 $LEG_MD5 (the churn-cell re-leg runner)"
echo "R391_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"
echo "R391_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R391_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r391_build_p74j.sh \\"
echo "    > /root/build/p74j_r391_build.log 2>&1 &"
echo "  then poll /root/build/p74j_r391_build.log for R391_DONE; then the"
echo "  re-leg launch per the r392_lmc_releg_ab.sh header (SEPARATE ssh call)."
