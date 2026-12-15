#!/bin/bash
# r429 preflight transient -- the four offline proofs on the rig, NO boot, NO
# GPU, the serve build UNTOUCHED (still the r386 build until the delta). The
# four blocks are the r429 runner's OWN preflight bytes (span-extracted from
# tools/ar/r429_kvtag_ladder_p74t.sh md5 217e9b1ca22d8dfdc266e0547e250a4e), run inside subshells so one
# refusal never hides the rest.
R=/root/build
D=/root/build/p77_r429_preflight
IMG=vllm-arc:v0.30.0-b70-p74t
OVERLAY_DET=$R/r429/r429_kvtag_probe_det.py
OVERLAY_DET_MD5=d829388faa762317003287f379d2524a
VEHICLE_DET=$R/r427/r427_mxrt_probe_det.py
VEHICLE_DET_MD5=52cef638be7e194a0e3baacf780c246f
TAGPROOF=$R/r429/r429_tagproof.py
TAGPROOF_MD5=5f51503170439cb8aea0a65d21ea63a9
ADAPTER_PATCH=$R/r429/vllm_v1_adapter.py
ADAPTER_PATCH_MD5=a7b3bbf6ac5d6f5270550bdc09dd444e
R424_DET=$R/r424/r424_rt_probe_det.py
R424_DET_MD5=7efb846eb1563d9e356d0db29e038f2d
MXPROOF=$R/r428/r428_mxproof.py
MXPROOF_MD5=32b40915eda205fce5852e53a59de784
RUNNER_SH=/root/build/r429_kvtag_ladder_p74t.sh
RSMD=$(md5sum "$RUNNER_SH" 2>/dev/null | cut -d' ' -f1)  # the mx block's own computation, hoisted: the subshells isolate it from E4
R416_DET=$R/r424/r416_probe_det.py
R416_DET_MD5=eb7a54157215e5c90bc9b72cd5237bbe
PROOF=$R/r424/r420_probeproof_p74s.py
PROOF_MD5=c79136a8be650be7059fea1a45be73da
RTPROOF=$R/r424/r424_rtproof.py
RTPROOF_MD5=069a8539e39e6b353e17b43b3386c3db
mkdir -p "$D"
PF=0

# ---- E1 (the runner's own bytes, in a subshell so a refusal never hides the rest)
(
PMD=$(md5sum "$PROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$PMD" != "$PROOF_MD5" ]; then
  echo "R429_PROBEPROOF: REFUSED (proof=$PMD want=$PROOF_MD5 -- ship tools/ar/r420_probeproof_p74s.py to $R/r424/ first, md5-verified, in its own ssh call)"; exit 1
fi
docker run --rm --network none \
  -v "$PROOF":/tmp/x.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  -v "$R416_DET":/tmp/r416.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; /opt/venv/bin/python /tmp/x.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5"' --r416 /tmp/r416.py --r416-md5 '"$R416_DET_MD5" \
  > "$D/probeproof.txt" 2>&1 || true
tail -3 "$D/probeproof.txt" 2>/dev/null || true
if grep -q "^R420_PROBEPROOF_OK checks=[0-9]* fails=0$" "$D/probeproof.txt" 2>/dev/null; then
  echo "R429_PROBEPROOF_OK (the offline CPU proof GREEN on this image's own bytes + the shipped overlay + the r416 control -- the wheel-hook route, the registry geometry, the D2H/H2D byte classes, the registered readback, the unregistered loud fallback, the r416 inertness + RED twin, the shape refusal; the full run banked at $D/probeproof.txt)"
else
  echo "R429_PROBEPROOF: REFUSED (the offline proof did not reach R420_PROBEPROOF_OK -- read $D/probeproof.txt; NO live leg on a broken vehicle: a deterministic byte-class FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi
) || PF=$((PF+1))

# ---- E2 (the runner's own bytes, in a subshell so a refusal never hides the rest)
(
RTMD=$(md5sum "$RTPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$RTMD" != "$RTPROOF_MD5" ]; then
  echo "R429_RTPROOF: REFUSED (rt proof=$RTMD want=$RTPROOF_MD5 -- ship tools/ar/r424_rtproof.py to $R/r424/ first, md5-verified, in its own ssh call)"; exit 1
fi
docker run --rm --network none \
  -v "$RTPROOF":/tmp/rt.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; /opt/venv/bin/python /tmp/rt.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5" \
  > "$D/rtproof.txt" 2>&1 || true
tail -3 "$D/rtproof.txt" 2>/dev/null || true
if grep -q "^R424_RTPROOF_OK checks=[0-9]* fails=0$" "$D/rtproof.txt" 2>/dev/null; then
  echo "R424_RTPROOF_OK (the rt registry's offline CPU proof GREEN on this image's own bytes + the shipped overlay -- the store + load line forms in the census form, the HIT arm [stored-object == retrieved-object on the twin], the deliberate-miss control, the first-match law, the skip-prefix + the mixed-lineage arms, the zero-row arm, the armed-window arms [the flag joins / leaves the armed set; p1n names the per-process false-green class], the armed-gate silence, the line-form census; the full run banked at $D/rtproof.txt)"
else
  echo "R429_RTPROOF: REFUSED (the rt proof did not reach R424_RTPROOF_OK -- read $D/rtproof.txt; NO live leg on a registry the census cannot read: a deterministic FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi
) || PF=$((PF+1))

# ---- E3 (the runner's own bytes, in a subshell so a refusal never hides the rest)
(
MXMD=$(md5sum "$MXPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$MXMD" != "$MXPROOF_MD5" ]; then
  echo "R429_MXPROOF: REFUSED (mx proof=$MXMD want=$MXPROOF_MD5 -- ship tools/ar/r428_mxproof.py to $R/r428/ first, md5-verified, in its own ssh call)"; exit 1
fi
R4MD=$(md5sum "$R424_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$R4MD" != "$R424_DET_MD5" ]; then
  echo "R429_MXPROOF: REFUSED (the r424 derivation source=$R4MD want=$R424_DET_MD5 -- ship tools/ar/r424_overlays/r424_rt_probe_det.py to $R/r424/ first, md5-verified; the mx proof mounts it for the prefix law)"; exit 1
fi
VEHMD=$(md5sum "$VEHICLE_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$VEHMD" != "$VEHICLE_DET_MD5" ]; then
  echo "R429_MXPROOF: REFUSED (the r427 vehicle=$VEHMD want=$VEHICLE_DET_MD5 -- ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first, md5-verified; the mx proof's P0c prefix law reads THE r427 vehicle, never the r429 overlay)"; exit 1
fi
ADMD=$(md5sum "$ADAPTER_PATCH" 2>/dev/null | cut -d' ' -f1)
if [ "$ADMD" != "$ADAPTER_PATCH_MD5" ]; then
  echo "R429_MXPROOF: REFUSED (the r429-patched adapter=$ADMD want=$ADAPTER_PATCH_MD5 -- ship vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py to $R/r429/ first, md5-verified; the seat census reads the LIVE bind's own bytes)"; exit 1
fi
RSMD=$(md5sum "$RUNNER_SH" 2>/dev/null | cut -d' ' -f1)
if [ -z "$RSMD" ]; then
  echo "R429_MXPROOF: REFUSED (the launch-path runner $RUNNER_SH unreadable -- the mx + tag proofs' arm T extract THIS leg's census seats from those bytes; ship the runner to its launch path first, md5-verified)"; exit 1
fi
docker run --rm --network none \
  -v "$MXPROOF":/tmp/mx.py:ro \
  -v "$VEHICLE_DET":/tmp/ov.py:ro \
  -v "$R424_DET":/tmp/r424.py:ro \
  -v "$ADAPTER_PATCH":/tmp/adapter.py:ro \
  -v "$RUNNER_SH":/tmp/runner.sh:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib;/opt/venv/bin/python /tmp/mx.py --overlay /tmp/ov.py --overlay-md5 '"$VEHICLE_DET_MD5"' --r424 /tmp/r424.py --r424-md5 '"$R424_DET_MD5"' --adapter /tmp/adapter.py --adapter-md5 '"$ADAPTER_PATCH_MD5"' --runner /tmp/runner.sh --runner-md5 '"$RSMD" \
  > "$D/mxproof.txt" 2>&1 || true
tail -3 "$D/mxproof.txt" 2>/dev/null || true
if grep -q "^R428_MXPROOF_OK checks=[0-9]* fails=0$" "$D/mxproof.txt" 2>/dev/null; then
  echo "R428_MXPROOF_OK (the mx registry's offline CPU proof GREEN on this image's own bytes + the r427 vehicle [the proof's own P0c operand] + its committed r424 source + the r429-patched adapter [the live bind's own bytes] -- the store + load line forms in the census form, the HIT arm [stored-object == retrieved-object at both connector seats], the miss arm, the zero-row law, the batched delegation, the deferred install, the capture-failure law [an RT-FAIL line, never a raised engine]; ARM T = THE PREFIX COUPLING: THIS runner's census seat extracted, the proof's OWN registry lines printed through the image's system_utils._add_prefix [plain + colored + bare] and read back by that census [the r427 column-0 tests run beside as the blind control]; the full run banked at $D/mxproof.txt)"
else
  echo "R429_MXPROOF: REFUSED (the mx proof did not reach R428_MXPROOF_OK -- read $D/mxproof.txt; NO live leg on a registry the census cannot read: a deterministic FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi
) || PF=$((PF+1))

# ---- E4 (the runner's own bytes, in a subshell so a refusal never hides the rest)
(
TAGMD=$(md5sum "$TAGPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$TAGMD" != "$TAGPROOF_MD5" ]; then
  echo "R429_TAGPROOF: REFUSED (tag proof=$TAGMD want=$TAGPROOF_MD5 -- ship tools/ar/r429_tagproof.py to $R/r429/ first, md5-verified, in its own ssh call)"; exit 1
fi
OMD=$(md5sum "$OVERLAY_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$OMD" != "$OVERLAY_DET_MD5" ]; then
  echo "R429_TAGPROOF: REFUSED (the r429 overlay=$OMD want=$OVERLAY_DET_MD5 -- ship tools/ar/r429_overlays/r429_kvtag_probe_det.py to $R/r429/ first, md5-verified; the tag proof mounts it for the overlay's own derivation law)"; exit 1
fi
VEHMD=$(md5sum "$VEHICLE_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$VEHMD" != "$VEHICLE_DET_MD5" ]; then
  echo "R429_TAGPROOF: REFUSED (the r427 vehicle=$VEHMD want=$VEHICLE_DET_MD5 -- ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first, md5-verified; the tag proof mounts it for the overlay's derivation law)"; exit 1
fi
ADMD=$(md5sum "$ADAPTER_PATCH" 2>/dev/null | cut -d' ' -f1)
if [ "$ADMD" != "$ADAPTER_PATCH_MD5" ]; then
  echo "R429_TAGPROOF: REFUSED (the r429-patched adapter=$ADMD want=$ADAPTER_PATCH_MD5 -- ship vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py to $R/r429/ first, md5-verified; the proof extracts the funnel from THESE bytes)"; exit 1
fi
docker run --rm --network none \
  -v "$TAGPROOF":/tmp/tag.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  -v "$VEHICLE_DET":/tmp/veh.py:ro \
  -v "$ADAPTER_PATCH":/tmp/adapter.py:ro \
  -v "$RUNNER_SH":/tmp/runner.sh:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib;/opt/venv/bin/python /tmp/tag.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5"' --vehicle /tmp/veh.py --vehicle-md5 '"$VEHICLE_DET_MD5"' --adapter /tmp/adapter.py --adapter-md5 '"$ADAPTER_PATCH_MD5"' --runner /tmp/runner.sh --runner-md5 '"$RSMD" \
  > "$D/tagproof.txt" 2>&1 || true
tail -3 "$D/tagproof.txt" 2>/dev/null || true
if grep -q "^R429_TAGPROOF_OK checks=[0-9]* fails=0$" "$D/tagproof.txt" 2>/dev/null; then
  echo "R429_TAGPROOF_OK (THE KVTAG LADDER's offline CPU proof GREEN on this image's own bytes + the shipped r429 overlay + its committed r427 vehicle + the r429-patched adapter -- the overlay's own derivation law, the adapter funnel extracted verbatim, the factory contract arm D0, the identity-isolation A/B D1-D6 on a REAL LMCacheEngine [the same-tag hit, the mxfp8 cross-tag and the untagged lookup MISS ALWAYS, the pre-tag counterfactual HITS the untagged space -- the pre-r429 cross-load class live, additive never destructive], the lookup server E1, the CAP ladder R1-R6 on marked stub seats, KEYMAX exact, the line-form census + the stream law; ARM T = THE PREFIX COUPLING: THIS runner's kvtag census seat extracted, the proof's OWN registry lines printed through the image's system_utils._add_prefix and read back by that census; the full run banked at $D/tagproof.txt)"
else
  echo "R429_TAGPROOF: REFUSED (the tag proof did not reach R429_TAGPROOF_OK -- read $D/tagproof.txt; NO live leg on an unproven tag funnel: a deterministic FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi
) || PF=$((PF+1))

echo R429_PREFLIGHT_PF=$PF
