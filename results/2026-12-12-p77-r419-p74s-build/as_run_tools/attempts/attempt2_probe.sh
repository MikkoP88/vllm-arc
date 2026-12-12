#!/usr/bin/env bash
# r419_probe_p74s.sh -- THE PRE-BUILD PROBE (the r419 p74s build's
# front gate, run BEFORE r419_build_p74s.sh; a fresh class at r419 --
# the r413 build validated only inside its own docker RUN, so a broken
# assert or a stale base burned a full image build to find out).
# CPU-only, no engine boot, no GPU, --network none everywhere. The
# probe proves on the BASE image, in a TRANSIENT container, everything
# the build would only have proven mid-RUN:
#   1) the base is the right era (the manifest carries
#      p74r_built_by=r413 and does NOT yet carry p74s_fork_sha);
#   2) the staged tarball matches its sidecar md5;
#   3) the staged delta extracts to exactly the 2 overlay files at the
#      committed md5s;
#   4) the assert embedded in the STAGED BUILD RUNNER extracts
#      BYTE-IDENTICAL to the text the generator authored + locally
#      dry-ran (md5-pinned below: the build's docker RUN and its
#      post-build re-run execute THESE bytes -- a dropped or edited
#      line refuses here);
#   5) THE FULL ASSERT (sections 1-6, all 24 markers) runs GREEN on
#      the base image with the 2 overlay files bound read-only at
#      their site-packages paths + the ctx at /tmp/p74sst (ro) + the
#      assert on its own ro path: the byte law, the SEVEN inherited
#      md5s, the 312-form census + the 26 GONE forms, the AST census,
#      the r398/r400/r402/r405/r407/r410/r412/r418 ordering laws,
#      py_compile over the whole kit, the import smoke, the
#      registration/adapter chain, the itemsize probe, the DETECTOR
#      route proof, THE PUBLISH PROOF, THE SHADOW ROUTE PROOF, THE R418
#      HANDSHAKE, the r372 resolver. The transient mirrors the docker
#      RUN seat for seat (the same __pycache__ wipe, LD_LIBRARY_PATH
#      and python call) -- section 6's first execution is the probe's,
#      never the docker build's (the base ships lmcache 0.5.6+arc1 +
#      torch; the assert is CPU-only and writes nothing but pyc files
#      into the writable __pycache__ dirs, discarded with the
#      transient).
# The probe writes $STAGE/p74s_probe_ok carrying the tarball md5 + the
# build-runner md5 -- THE PRE-BUILD PROBE GATE the build refuses
# without (R419_NO_PROBE / R419_PROBE_STALE); every ship DELETES the
# marker, so a re-generated assert can never ride an earlier pass.
# WORKING CANDIDATE validation only -- NOT a certificate (law 11: a
# certificate is cut only when EVERY certified model's lanes are ALL
# GREEN).
set -euo pipefail
BASE_TAG=vllm-arc:v0.30.0-b70-p74r
STAGE=/root/build/p74stage_r419
PDIR=/root/build/p74probe_r419
SP=/opt/venv/lib/python3.12/site-packages
TARBALL=$STAGE/p74s_delta_r419.tar
SIDECAR=$STAGE/p74s_delta_r419.tar.md5
KITF_DE=vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py
KITF_TS=vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py
NEW_DE_MD5=563832177444610436af5d15639ed46c
NEW_TS_MD5=6c4dd9f4372b895a8bfa7811b3ab9619
ASSERT_MD5=277c32398c34a552ea210b584bf28329
# the 24 marker names the FULL assert must print (sorted, each once)
EXPECT_MARKERS="\
P74S_ADAPTER_OK \
P74S_AST_OK \
P74S_BYTES_OK \
P74S_DETECTOR_OK \
P74S_HANDSHAKE_OK \
P74S_IDXDTYPE_OK \
P74S_IMAGE_ASSERTS_OK \
P74S_IMPORT_OK \
P74S_INHERITED_OK \
P74S_ITEMSIZE_OK \
P74S_KIT_FORM_OK \
P74S_PUBLISH_OK \
P74S_PYCOMPILE_OK \
P74S_R398_ORDER_OK \
P74S_R400_ORDER_OK \
P74S_R402_ORDER_OK \
P74S_R405_ORDER_OK \
P74S_R407_ORDER_OK \
P74S_R410_ORDER_OK \
P74S_R412_ORDER_OK \
P74S_R418_DET_ORDER_OK \
P74S_R418_SHADOW_ORDER_OK \
P74S_REGISTRATION_OK \
P74S_SHADOW_OK \
"
[ -d "$PDIR/ctx" ] || mkdir -p "$PDIR/ctx"

# 1) the base image present + the right era (built_by=r413, never
#    already-p74s)
docker image inspect "$BASE_TAG" >/dev/null 2>&1 \
  || { echo "R419_BASE_MISSING ($BASE_TAG absent -- restore the base image BEFORE this probe)"; exit 1; }
MBB=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74r_built_by=[a-z0-9]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ "$MBB" = "p74r_built_by=r413" ] \
  || { echo "R419_BASE_NOT_R413_BUILT (the manifest built_by is '$MBB')"; exit 1; }
MFOLD=$(docker run --rm --network none --entrypoint /bin/bash "$BASE_TAG" \
  -c 'grep -o "p74s_fork_sha=[0-9a-f]*" /etc/vllm-arc/IMAGE_MANIFEST | head -1' 2>/dev/null) || true
[ -z "$MFOLD" ] \
  || { echo "R419_BASE_ALREADY_P74S (the manifest carries '$MFOLD')"; exit 1; }
echo "R419_BASE_ERA_OK (built_by=r413, no p74s fork sha)"

# 2) the staged tarball matches its sidecar
[ -f "$TARBALL" ] || { echo "R419_PROBE_NO_TARBALL ($TARBALL)"; exit 1; }
[ -f "$SIDECAR" ] || { echo "R419_PROBE_NO_SIDECAR ($SIDECAR)"; exit 1; }
EXP_MD5=$(cut -d' ' -f1 "$SIDECAR")
GOT_MD5=$(md5sum "$TARBALL" | cut -d' ' -f1)
[ "$GOT_MD5" = "$EXP_MD5" ] \
  || { echo "R419_PROBE_TARBALL_MD5_MISMATCH (rig=$GOT_MD5 sidecar=$EXP_MD5)"; exit 1; }
echo "R419_PROBE_TARBALL_OK ($GOT_MD5)"

# 3) the staged delta extracts to exactly the 2 overlay files at the
# committed md5s; overlay.md5 (2 lines) joins the ctx
tar -xf "$TARBALL" -C "$PDIR/ctx" "$KITF_DE" "$KITF_TS"
[ -f "$PDIR/ctx/$KITF_DE" ] || { echo "R419_PROBE_CTX_DE_MISSING"; exit 1; }
[ -f "$PDIR/ctx/$KITF_TS" ] || { echo "R419_PROBE_CTX_TS_MISSING"; exit 1; }
( cd "$PDIR/ctx" && md5sum "$KITF_DE" "$KITF_TS" ) > "$PDIR/ctx/overlay.md5"
[ "$(wc -l < "$PDIR/ctx/overlay.md5")" = "2" ] \
  || { echo "R419_PROBE_OVERLAY_LEN ($(wc -l < "$PDIR/ctx/overlay.md5")) != 2"; exit 1; }
PDE=$(awk -v p="$KITF_DE" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
PTS=$(awk -v p="$KITF_TS" '$2 == p { print $1 }' "$PDIR/ctx/overlay.md5")
[ "$PDE" = "$NEW_DE_MD5" ] \
  || { echo "R419_PROBE_CTX_DE_MD5_MISMATCH ($PDE != $NEW_DE_MD5)"; exit 1; }
[ "$PTS" = "$NEW_TS_MD5" ] \
  || { echo "R419_PROBE_CTX_TS_MD5_MISMATCH ($PTS != $NEW_TS_MD5)"; exit 1; }
echo "R419_PROBE_CTX_OK (the 2 overlay files at the committed md5s)"

# 4) the assert embedded in the STAGED BUILD RUNNER extracts
#    BYTE-IDENTICAL to the generator's bytes (md5-pinned above)
BUILDRUN=/root/build/r419_build_p74s.sh
[ -f "$BUILDRUN" ] \
  || { echo "R419_PROBE_NO_BUILD_RUNNER ($BUILDRUN)"; exit 1; }
BR_MD5=$(md5sum "$BUILDRUN" | cut -d' ' -f1)
awk 'inf && /^ASSERT_EOF$/ { exit }
     inf { print }
     /cat > .\$CTX\/p74s_image_assert\.py. <<.ASSERT_EOF.$/ { inf=1 }' \
  "$BUILDRUN" > "$PDIR/assert_full.py"
[ -s "$PDIR/assert_full.py" ] \
  || { echo "R419_PROBE_EXTRACT_EMPTY (the staged build runner carries no assert fence)"; exit 1; }
GAM=$(md5sum "$PDIR/assert_full.py" | cut -d' ' -f1)
[ "$GAM" = "$ASSERT_MD5" ] \
  || { echo "R419_PROBE_ASSERT_MD5_MISMATCH (the staged build runner's embedded"
         " assert extracts to $GAM != the generator-pinned $ASSERT_MD5 --"
         " re-ship the r419 tool set)"; exit 1; }
echo "R419_PROBE_ASSERT_OK (the embedded assert extracts byte-identical: md5 $GAM)"

# 5) THE FULL ASSERT (sections 1-6, all 24 markers) runs GREEN on the
#    base image -- the SAME __pycache__ wipe + LD_LIBRARY_PATH + python
#    call the build's docker RUN makes: the transient mirrors the RUN
#    seat for seat, with the overlay bound read-only instead of copied.
#    The entrypoint is the build tool's own /bin/bash -- NEVER a venv
#    path (the image carries no /opt/venv/bin/bash: the r419 first
#    probe run died rc=127 before section 6 ever ran; the generator's
#    transient-mirror gate now derives the token + the seat lines from
#    the build tool itself)
docker run --rm --network none \
  -v "$PDIR/ctx/$KITF_DE:$SP/$KITF_DE:ro" \
  -v "$PDIR/ctx/$KITF_TS:$SP/$KITF_TS:ro" \
  -v "$PDIR/ctx:/tmp/p74sst:ro" \
  -v "$PDIR/assert_full.py:/tmp/p74s_assert_full.py:ro" \
  --entrypoint /bin/bash "$BASE_TAG" \
  -c 'SP=/opt/venv/lib/python3.12/site-packages; \
      find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + || true; \
      export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; \
      /opt/venv/bin/python /tmp/p74s_assert_full.py' \
  > "$PDIR/probe_assert.log" 2>&1 \
  || { echo "R419_PROBE_FAILED rc=$? (the FULL assert refused on the base image)";
       echo "-- the log tail ($PDIR/probe_assert.log):";
       tail -30 "$PDIR/probe_assert.log"; exit 1; }
# the marker census: 24 P74S_ lines, the EXACT name set, each once
NMR=$(grep -c '^P74S_' "$PDIR/probe_assert.log" || true)
[ "$NMR" = "24" ] \
  || { echo "R419_PROBE_MARKER_CENSUS ($NMR P74S_ lines != 24 -- $PDIR/probe_assert.log)"; exit 1; }
GOTM=$(grep '^P74S_' "$PDIR/probe_assert.log" | cut -d' ' -f1 | sort | tr '\n' ' ')
[ "$GOTM" = "$EXPECT_MARKERS" ] \
  || { echo "R419_PROBE_MARKER_SET (got: $GOTM)"; exit 1; }
echo "R419_PROBE_ASSERT_RUN_OK (the FULL assert green on the base: 24 markers, each once)"

# the probe-ok marker: the build's front gate (the tarball md5 + the
# build-runner md5 -- the build compares BOTH against its own)
echo "$GOT_MD5 $BR_MD5" > "$STAGE/p74s_probe_ok"
echo "R419_PROBE_OK (the FULL assert green on the base, 24 markers -- --network none, no GPU, no engine boot)"
echo "NEXT: the build, in a SEPARATE ssh call --"
echo "  nohup setsid bash /root/build/r419_build_p74s.sh > /root/build/p74s_r419_build.log 2>&1 &"
echo "R419_DONE_PROBE"
