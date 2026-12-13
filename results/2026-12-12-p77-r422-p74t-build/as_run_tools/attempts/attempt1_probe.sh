#!/usr/bin/env bash
# r422_probe_p74t.sh -- THE PRE-BUILD PROBE (the r422 p74t build's front
# gate, run BEFORE r422_build_p74t.sh; the r419 standing law -- the class
# born at r419 after the r413 build validated only inside its own docker
# RUN, so a broken assert or a stale base burned a full image build).
# CPU-only, no engine boot, no GPU, --network none everywhere. The probe
# proves on the BASE image, in a TRANSIENT container, everything the
# build would only have proven mid-RUN:
#   1) the base is the right era (the manifest carries
#      p74s_built_by=r419 and does NOT yet carry p74t_fork_sha);
#   2) the staged tarball matches its sidecar md5;
#   3) the staged delta extracts to exactly the 3 overlay files at the
#      committed md5s (the r421 kit adapter + the NEW
#      sched_kv_config_handoff wheel hook + the platform [+1
#      _WHEEL_HOOKS entry]);
#   4) the assert embedded in the STAGED BUILD RUNNER extracts
#      BYTE-IDENTICAL to the text the generator authored + locally
#      dry-ran (md5-pinned below: the build's docker RUN and its
#      post-build re-run execute THESE bytes -- a dropped or edited
#      line refuses here);
#   5) THE FULL ASSERT (sections 1-6, all 32 markers: the 24 carried +
#      THE R421 HOOK-ORDER CHAIN + the 7 HANDOFF slice markers) runs
#      GREEN on the base image with the 3 overlay files bound
#      read-only at their site-packages paths + the ctx at /tmp/p74t_st
#      (ro) + the assert on its own ro path: the byte law, the EIGHT
#      inherited md5s, the 410-form census + the 27 GONE forms (THE
#      TWO-READER LAW), the AST census, the r398/r400/r402/r405/r407/
#      r410/r412/r418 ordering laws + THE R421 HOOK-ORDER LAW,
#      py_compile over the whole kit, the import smoke, the
#      registration/adapter chain, the itemsize probe, the DETECTOR
#      route proof, THE PUBLISH PROOF, THE SHADOW ROUTE PROOF, THE R418
#      HANDSHAKE, the r372 resolver, THE LMC ENV BLOCK + THE HANDOFF
#      SLICE (the r421 leg's own offline proof region: both install
#      routes in fresh processes, the wrap identity + the fail-loud on
#      the unhooked flatten, the scheduler-role walk through the REAL
#      connector factory, the dense-lane walk identity). The transient
#      mirrors the docker RUN seat for seat (the same __pycache__ wipe,
#      LD_LIBRARY_PATH and python call) -- section 6's first execution
#      is the probe's, never the docker build's.
# The probe writes $STAGE/p74t_probe_ok carrying the tarball md5 + the
# build-runner md5 -- THE PRE-BUILD PROBE GATE the build refuses without
# (R422_NO_PROBE / R422_PROBE_STALE); every ship DELETES the marker, so
# a re-generated assert can never ride an earlier pass.
# WORKING CANDIDATE validation only -- NOT a certificate (law 11: a
# certificate is cut only when EVERY certified model's lanes are ALL
# GREEN).
set -euo pipefail
BASE_TAG=vllm-arc:v0.30.0-b70-p74s
STAGE=/root/build/p74stage_r422
PDIR=/root/build/p74probe_r422
SP=/opt/venv/lib/python3.12/site-packages
TARBALL=$STAGE/p74t_delta_r422.tar
SIDECAR=$STAGE/p74t_delta_r422.tar.md5
KITF_AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
KITF_HK=vllm_gaudi/xpu/patches/sched_kv_config_handoff.py
KITF_PF=vllm_gaudi/xpu/platform.py
NEW_AD_MD5=49f4d10b7920539151493044fbaab328
NEW_HK_MD5=83b4baa183958a4e44618fa0e3c0a062
NEW_PF_MD5=6dc9ad4bab035cc5955ba2454011070e
ASSERT_MD5=a354e09c520a18148a54550ee6bb7859
# the 32 marker names the FULL assert must print (sorted, each once)
EXPECT_MARKERS="\
P74T_ADAPTER_OK \
P74T_AST_OK \
P74T_BYTES_OK \
P74T_DETECTOR_OK \
P74T_HANDOFF_DENSE_OK \
P74T_HANDOFF_IDENTITY_OK \
P74T_HANDOFF_LIVEORDER_OK \
P74T_HANDOFF_LOUD_OK \
P74T_HANDOFF_REG_OK \
P74T_HANDOFF_ROUTE_OK \
P74T_HANDOFF_WALK_OK \
P74T_HANDSHAKE_OK \
P74T_IDXDTYPE_OK \
P74T_IMAGE_ASSERTS_OK \
P74T_IMPORT_OK \
P74T_INHERITED_OK \
P74T_ITEMSIZE_OK \
P74T_KIT_FORM_OK \
P74T_PUBLISH_OK \
P74T_PYCOMPILE_OK \
P74T_R398_ORDER_OK \
P74T_R400_ORDER_OK \
P74T_R402_ORDER_OK \
P74T_R405_ORDER_OK \
P74T_R407_ORDER_OK \
P74T_R410_ORDER_OK \
P74T_R412_ORDER_OK \
P74T_R418_DET_ORDER_OK \
P74T_R418_SHADOW_ORDER_OK \
P74T_R421_ORDER_OK \
P74T_REGISTRATION_OK \
P74T_SHADOW_OK \
"
[ -d "$PDIR/ctx" ] || mkdir -p "$PDIR/ctx"

# 1) the base image present + the right era (built_by=r419, never
#    already-p74t)
docker image inspect "$BASE_TAG" >/dev/null 2>&1 \
  || { echo "R422_BASE_MISSING ($BASE_TAG absent -- restore the base image BEFORE this probe)"; exit 1; }
MBB=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74s_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ "$MBB" = "p74s_built_by=r419" ] \
  || { echo "R422_BASE_NOT_R419_BUILT (the manifest built_by is '$MBB')"; exit 1; }
MFOLD=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74t_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ -z "$MFOLD" ] \
  || { echo "R422_BASE_ALREADY_P74T (the manifest carries '$MFOLD')"; exit 1; }
echo "R422_BASE_ERA_OK (built_by=r419, no p74t fork sha)"

# 2) the staged tarball matches its sidecar
[ -f "$TARBALL" ] || { echo "R422_PROBE_NO_TARBALL ($TARBALL)"; exit 1; }
[ -f "$SIDECAR" ] || { echo "R422_PROBE_NO_SIDECAR ($SIDECAR)"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$SIDECAR")
GOT_MD5=$(md5sum "$TARBALL" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R422_PROBE_TARBALL_MD5_MISMATCH (rig=$GOT_MD5 sidecar=$EXP_MD5)"; exit 1; }
echo "R422_PROBE_TARBALL_OK ($GOT_MD5)"

# 3) the staged delta extracts to exactly the 3 overlay files at the
#    committed md5s; overlay.md5 (3 lines) joins the ctx
tar -xf "$TARBALL" -C "$PDIR/ctx" "$KITF_AD" "$KITF_HK" "$KITF_PF"
[ -f "$PDIR/ctx/$KITF_AD" ] || { echo "R422_PROBE_CTX_AD_MISSING"; exit 1; }
[ -f "$PDIR/ctx/$KITF_HK" ] || { echo "R422_PROBE_CTX_HK_MISSING"; exit 1; }
[ -f "$PDIR/ctx/$KITF_PF" ] || { echo "R422_PROBE_CTX_PF_MISSING"; exit 1; }
( cd "$PDIR/ctx" && md5sum "$KITF_AD" "$KITF_HK" "$KITF_PF" ) > "$PDIR/ctx/overlay.md5"
[ "$(wc -l < "$PDIR/ctx/overlay.md5")" = "3" ] \
  || { echo "R422_PROBE_OVERLAY_LEN ($(wc -l < "$PDIR/ctx/overlay.md5")) != 3"; exit 1; }
PAD=$(awk -v p="$KITF_AD" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
PHK=$(awk -v p="$KITF_HK" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
PPF=$(awk -v p="$KITF_PF" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
[ "$PAD" = "$NEW_AD_MD5" ] \
  || { echo "R422_PROBE_CTX_AD_MD5_MISMATCH ($PAD != $NEW_AD_MD5)"; exit 1; }
[ "$PHK" = "$NEW_HK_MD5" ] \
  || { echo "R422_PROBE_CTX_HK_MD5_MISMATCH ($PHK != $NEW_HK_MD5)"; exit 1; }
[ "$PPF" = "$NEW_PF_MD5" ] \
  || { echo "R422_PROBE_CTX_PF_MD5_MISMATCH ($PPF != $NEW_PF_MD5)"; exit 1; }
echo "R422_PROBE_CTX_OK (the 3 overlay files at the committed md5s)"

# 4) the assert embedded in the STAGED BUILD RUNNER extracts
#    BYTE-IDENTICAL to the generator's bytes (md5-pinned above)
BUILDRUN=/root/build/r422_build_p74t.sh
[ -f "$BUILDRUN" ] \
  || { echo "R422_PROBE_NO_BUILD_RUNNER ($BUILDRUN)"; exit 1; }
BR_MD5=$(md5sum "$BUILDRUN" | cut -d' ' -f1)
awk 'inf && /^ASSERT_EOF$/ { exit }
     inf { print }
     /cat > .\$CTX\/p74t_image_assert\.py. <<.ASSERT_EOF.$/ { inf=1 }' \
  "$BUILDRUN" > "$PDIR/assert_full.py"
[ -s "$PDIR/assert_full.py" ] \
  || { echo "R422_PROBE_EXTRACT_EMPTY (the staged build runner carries no assert fence)"; exit 1; }
GAM=$(md5sum "$PDIR/assert_full.py" | cut -d' ' -f1)
[ "$GAM" = "$ASSERT_MD5" ] \
  || { echo "R422_PROBE_ASSERT_MD5_MISMATCH (the staged build runner's embedded"
         " assert extracts to $GAM != the generator-pinned $ASSERT_MD5 --"
         " re-ship the r422 tool set)"; exit 1; }
echo "R422_PROBE_ASSERT_OK (the embedded assert extracts byte-identical: md5 $GAM)"

# 5) THE FULL ASSERT (sections 1-6, all 32 markers) runs GREEN on the
#    base image -- the SAME __pycache__ wipe + LD_LIBRARY_PATH + python
#    call the build's docker RUN makes: the transient mirrors the RUN
#    seat for seat, with the overlay bound read-only instead of copied.
#    The entrypoint is the build tool's own /bin/bash -- NEVER a venv
#    path (the image carries no /opt/venv/bin/bash: the r419 first
#    probe run died rc=127 before section 6 ever ran; the generator's
#    transient-mirror gate derives the token + the seat lines from the
#    build tool itself)
docker run --rm --network none \
  -v "$PDIR/ctx/$KITF_AD:$SP/$KITF_AD:ro" \
  -v "$PDIR/ctx/$KITF_HK:$SP/$KITF_HK:ro" \
  -v "$PDIR/ctx/$KITF_PF:$SP/$KITF_PF:ro" \
  -v "$PDIR/ctx:/tmp/p74t_st:ro" \
  -v "$PDIR/assert_full.py:/tmp/p74t_assert_full.py:ro" \
  --entrypoint /bin/bash "$BASE_TAG" \
  -c 'SP=/opt/venv/lib/python3.12/site-packages; \
      find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \
      export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; \
      /opt/venv/bin/python /tmp/p74t_assert_full.py' \
  > "$PDIR/probe_assert.log" 2>&1 \
  || { echo "R422_PROBE_FAILED rc=$? (the FULL assert refused on the base image)";
       echo "-- the log tail ($PDIR/probe_assert.log):";
       tail -30 "$PDIR/probe_assert.log"; exit 1; }
# the marker census: 32 P74T_ lines, the EXACT name set, each once
NMR=$(grep -c '^P74T_' "$PDIR/probe_assert.log" || true)
[ "$NMR" = "32" ] \
  || { echo "R422_PROBE_MARKER_CENSUS ($NMR P74T_ lines != 32 -- $PDIR/probe_assert.log)"; exit 1; }
GOTM=$(grep '^P74T_' "$PDIR/probe_assert.log" | cut -d' ' -f1 | sort | tr '\n' ' ')
[ "$GOTM" = "$EXPECT_MARKERS" ] \
  || { echo "R422_PROBE_MARKER_SET (got: $GOTM)"; exit 1; }
echo "R422_PROBE_ASSERT_RUN_OK (the FULL assert green on the base: 32 markers, each once)"

# the probe-ok marker: the build's front gate (the tarball md5 + the
# build-runner md5 -- the build compares BOTH against its own)
echo "$GOT_MD5 $BR_MD5" > "$STAGE/p74t_probe_ok"
echo "R422_PROBE_OK (the FULL assert green on the base, 32 markers -- --network none, no GPU, no engine boot)"
echo "NEXT: the build, in a SEPARATE ssh call --"
echo "  nohup setsid bash /root/build/r422_build_p74t.sh > /root/build/p74t_r422_build.log 2>&1 &"
echo "R422_DONE_PROBE"
