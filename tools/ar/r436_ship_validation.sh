#!/usr/bin/env bash
# r436_ship_validation.sh -- ship the r436 DENSE qwen3.8 churn-cell load
# proof leg to the rig (the staging step BEFORE the leg launch).
# FOUR files, each byte-pinned by the runner's own preflight:
#   tools/ar/r436_dense_churn_load.sh              -> /root/build/r436/r436_dense_churn_load.sh
#   tools/serve_arc_b70.sh                         -> /root/build/serve_arc_b70.sh
#   tools/ar/r435_overlays/r435_evict_probe_det.py -> /root/build/r436/r435_evict_probe_det.py
#   vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py -> /root/build/r436/vllm_v1_adapter.py
# NO p139 (not in this leg's flow), NO XFER bind (p74t's INSTALLED r418
# shadow is 6c4dd9f4 -- the runner's preflight censuses it in-image; the
# r429 wrap rides the installed kit).
#
# THE VEHICLE IS EXTENDED, NOT RENAMED: the overlay shipped is the SAME
# r435 instrument vehicle d66d4d7d (the per-(pid,tier,backend) pool
# census + the fill sampler -- lane-agnostic by construction; the dense
# 2-engine/worker topology is handled by the (pid,tier,backend) keying)
# and the adapter the same committed patched 3f166045; the serve build
# the same committed bytes 8c538bc5.  The dense lane's posture is the
# r433 ctrl posture VERBATIM (ARC_MODEL=qwen3.8-27b-fp8 ARC_GRAPH=1
# ARC_SPEC=3 ARC_FP8=1, kv fp8_e4m3 + LMC by serve default) -- the env
# composition happens in the r436 runner, never here.
#
# Every remote md5 verified in a SEPARATE ssh call (the ssh-ship-race
# law).  Refuses untracked or dirty local bytes (ships exactly the
# committed file -- ls-files FIRST: git diff --quiet is vacuous for an
# untracked path).  Pre-mkdirs the leg dir BEFORE the launch call's
# redirect (the rig-window-launch-traps law), moving any stale prior-leg
# dir aside (.stale.<ts> -- the STALE-LEGDIR law: the runner itself
# REFUSES a dirty leg dir, never moves one).
#
# THE RIG-STATE GATE IS HOT-CHAIN-AWARE (the owner's ruling): the r435
# close left the arc chain head PARKED and serving (W14 down) -- that
# state is LAUNCHABLE, and this leg's own preflight owns it (the head
# removal + the ARC QUIESCE + the W14 stop gate).  The only refused
# states: a runner process live (never two legs) or a mid-flight r262
# W14 restore (the launched leg's W14 stop would kill the restore boot
# inside the stale-baton window).  WHO owns port 8000 is informational,
# never a ship-time gate.
#
# Then launch the leg in a SEPARATE ssh call (never killed mid-flight):
#   ARC_RIG=root@<rig> tools/ar/r436_ship_validation.sh
#   ssh rig: nohup setsid bash /root/build/r436/r436_dense_churn_load.sh \
#     > /root/build/p77_r436_dense_churn_load/leg.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r436
LEGDIR=/root/build/p77_r436_dense_churn_load
RUNNER=tools/ar/r436_dense_churn_load.sh
SS=tools/serve_arc_b70.sh
DET=tools/ar/r435_overlays/r435_evict_probe_det.py
AD=vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py
SS_MD5=8c538bc534cf94d038a8f337dd16205c
DET_MD5=d66d4d7db4a8b3852cc96baab90d58be
AD_MD5=3f16604588d11a3286b13baedf225c1f

echo "== r435 ship (the eviction+lookup instrument + exthr erratum leg)"
# the four shipped files + this shipper itself: TRACKED-COMMITTED-CLEAN
for f in "$RUNNER" "$SS" "$DET" "$AD" tools/ar/r436_ship_validation.sh; do
  [ -f "$REPO/$f" ] || { echo "R436_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R436_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R436_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
# the local md5s == the pinned constants (a HEAD that drifted from the
# pin refuses -- fail-loud at ship time, never a pointless ship the
# runner's own preflight refuses)
check_md5() {  # check_md5 <path> <want> <label>
  local got
  got=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] \
    || { echo "R436_SHIP_REFUSED ($3 md5 $got != $2 -- re-pin from the measured bytes)"; exit 1; }
  echo "R436_LOCAL_MD5_OK $3 $got"
}
check_md5 "$SS" "$SS_MD5" serve_script
check_md5 "$DET" "$DET_MD5" r435_evict_overlay
check_md5 "$AD" "$AD_MD5" patched_adapter
L_RUN=$(md5sum "$REPO/$RUNNER" | cut -d' ' -f1)

echo "== shipping (md5 verified in a separate ssh call)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$REPO/$RUNNER" "$RIG:$DST/r436_dense_churn_load.sh"
scp -q "$REPO/$SS" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/$DET" "$RIG:$DST/r435_evict_probe_det.py"
scp -q "$REPO/$AD" "$RIG:$DST/vllm_v1_adapter.py"
R_RUN=$(ssh "$RIG" "md5sum $DST/r436_dense_churn_load.sh | cut -d' ' -f1" < /dev/null)
[ "$L_RUN" = "$R_RUN" ] || { echo "R436_SHIP_MD5_MISMATCH runner rig=$R_RUN local=$L_RUN"; exit 1; }
R_SS=$(ssh "$RIG" "md5sum /root/build/serve_arc_b70.sh | cut -d' ' -f1" < /dev/null)
[ "$SS_MD5" = "$R_SS" ] || { echo "R436_SHIP_MD5_MISMATCH serve_script rig=$R_SS local=$SS_MD5"; exit 1; }
R_DET=$(ssh "$RIG" "md5sum $DST/r435_evict_probe_det.py | cut -d' ' -f1" < /dev/null)
[ "$DET_MD5" = "$R_DET" ] || { echo "R436_SHIP_MD5_MISMATCH r435_evict_overlay rig=$R_DET local=$DET_MD5"; exit 1; }
R_AD=$(ssh "$RIG" "md5sum $DST/vllm_v1_adapter.py | cut -d' ' -f1" < /dev/null)
[ "$AD_MD5" = "$R_AD" ] || { echo "R436_SHIP_MD5_MISMATCH patched_adapter rig=$R_AD local=$AD_MD5"; exit 1; }
echo "R436_SHIP_MD5_OK runner=$L_RUN serve_script=$SS_MD5 det=$DET_MD5 adapter=$AD_MD5"

echo "== rig-side dependency verification (everything the runner pre-refuses)"
ssh "$RIG" 'bash -s' <<'EOF'
set -u
R=/root/build
fail=0
chk() {  # $1 desc $2 want $3 got
  if [ "$2" = "$3" ]; then echo "R436_DEP_OK $1 $3"
  else echo "R436_DEP_FAIL $1 want=$2 got=$3"; fail=1; fi
}
m5() { md5sum "$1" 2>/dev/null | cut -d" " -f1; }
IMG=vllm-arc:v0.30.0-b70-p74t
SHA=p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R436_DEP_FAIL image $IMG missing"; fail=1; }
MF=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  "grep -o 'p74t_fork_sha=[0-9a-f]*' /etc/vllm-arc/IMAGE_MANIFEST | head -1" 2>/dev/null) || MF=""
chk manifest "$SHA" "$MF"
chk serve_script 8c538bc534cf94d038a8f337dd16205c "$(m5 $R/serve_arc_b70.sh)"
chk r435_evict_overlay d66d4d7db4a8b3852cc96baab90d58be "$(m5 $R/r435/r435_evict_probe_det.py)"
chk patched_adapter 3f16604588d11a3286b13baedf225c1f "$(m5 $R/r435/vllm_v1_adapter.py)"
if [ -f $R/r262_w14_restore.sh ]; then echo "R436_DEP_OK probe_file $R/r262_w14_restore.sh $(m5 $R/r262_w14_restore.sh)"
else echo "R436_DEP_FAIL probe_file $R/r262_w14_restore.sh missing"; fail=1; fi
# the rig-state gate (hot-chain aware): a live runner or a mid-flight W14
# restore refuses; a parked arc chain head (W14 down) is the expected
# hot-chain close state -- this leg's own preflight removes it
if pgrep -f 'r4[0-9][0-9]_[a-z0-9_]*\.sh' >/dev/null 2>&1; then
  echo "R436_DEP_FAIL runner_process_live ($(pgrep -f 'r4[0-9][0-9]_[a-z0-9_]*\.sh' | tr '\n' ' '))"; fail=1
else echo "R436_DEP_OK no_runner_process_live"; fi
if pgrep -f 'r262_w14_restore' >/dev/null 2>&1; then
  echo "R436_DEP_FAIL w14_restore_in_flight (the launched leg's W14 stop would kill the restore boot -- wait for W14_FINAL)"; fail=1
else echo "R436_DEP_OK no_w14_restore_in_flight"; fi
if curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R436_DEP_INFO port_8000 health-200"
else echo "R436_DEP_INFO port_8000 not-200 (a parked chain head or W14 down -- the leg's preflight owns both states)"; fi
PARKED=$(docker ps -a --format '{{.Names}}' 2>/dev/null | grep '^arc-' | tr '\n' ' ')
[ -z "$PARKED" ] || echo "R436_DEP_INFO parked_arc_containers $PARKED (the leg's preflight removes them)"
[ "$fail" = 0 ] || exit 1
echo "R436_DEPS_OK"
EOF

echo "== the leg dir (the STALE-LEGDIR law: the shipper moves, the runner refuses)"
ssh "$RIG" "bash -s" <<'EOF'
set -u
LEGDIR=/root/build/p77_r436_dense_churn_load
if [ -d "$LEGDIR" ] && [ -n "$(ls -A "$LEGDIR" 2>/dev/null)" ]; then
  TS=$(date -u +%Y%m%dT%H%M%SZ)
  mv "$LEGDIR" "$LEGDIR.stale.$TS"
  echo "R436_STALE_LEGDIR_MOVED $LEGDIR -> $LEGDIR.stale.$TS"
else
  echo "R436_LEGDIR_CLEAN $LEGDIR"
fi
mkdir -p "$LEGDIR"
EOF

echo "R436_SHIPPED $DST (leg dir pre-mkdir'd: $LEGDIR)"
echo "R436_NEXT: launch the leg in a SEPARATE ssh call (never killed mid-flight):"
echo "  ssh rig: nohup setsid bash /root/build/r436/r436_dense_churn_load.sh \\"
echo "    > /root/build/p77_r436_dense_churn_load/leg.log 2>&1 &"
