#!/bin/bash
# r429_serve_delta.sh -- apply the r429 serve-script delta on the rig (the
# LMCache KV-dtype identity tag's two engine-side arm passthroughs) BEFORE
# the r429 ship. DERIVED, NEVER HAND-EDITED: the output of
# tools/ar/r429_make_runner.py -- it ships tools/ar/r429_serve_delta.py
# (md5 b9d909a31755329844576d1a01b6ce8a) to the rig and runs it there on the HOST python3
# (stdlib only). ONE-SHOT (the tool refuses a build that already carries
# the knob), IDEMPOTENT (a rig already on the r429 build passes), ROLLBACK-
# ARMED (the tool backs the r386 build up at .r386bak before the write
# and restores it on any failure; this wrapper restores it if the rig's
# file is left at neither pin).
# THE BUILD LINEAGE (reproduced from tracked bytes by the generator, each
# stage md5 cross-read against the next tool's own pin): the r372 repo
# form (tools/serve_arc_b70.sh) + the r383 delta
# (tools/ar/r383_serve_delta.py) -> the r383 build + the r386 delta
# (results/2026-12-08-p77-r386-specgraph/r386_serve_delta.py) -> the r386
# build (c02fa7a2ea0b999eb6c74b3316e53ecc, the rig's file before this delta) + the r429
# delta (tools/ar/r429_serve_delta.py) -> THE r429 BUILD (24017a9544c43d3b0397e3003bfcdbd3)
# -- the r429 runner's and ship's serve pins. NEVER ship the repo's
# r372-lineage copy over the rig's build (it is verified in place).
# REFUSES unless: W14 radiance-test is healthy at identity
# qwen3.8-flashnext, NO arc container is live, no r429 runner process is
# live, the delta tool is TRACKED-COMMITTED-CLEAN at its pin, and the
# rig's serve script is EITHER the r386 build (the delta applies) OR
# already the r429 build with its .r386bak at the r386 pin (already
# applied); a foreign .r386bak refuses.
#   ARC_RIG=<user>@<rig-host> tools/ar/r429_serve_delta.sh
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r429
TOOL=tools/ar/r429_serve_delta.py
TOOL_MD5=b9d909a31755329844576d1a01b6ce8a
SERVE_MD5=24017a9544c43d3b0397e3003bfcdbd3        # the r429 build (the rig's file AFTER the delta)
SERVE_BAK_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc  # the r386 build (the rig's file BEFORE the delta)
SERVE=/root/build/serve_arc_b70.sh
BAK=/root/build/serve_arc_b70.sh.r386bak

echo "== r429 serve delta (the r386 build + the two r429 passthroughs -> the r429 build $SERVE_MD5)"
[ -f "$REPO/$TOOL" ] || { echo "R429_DELTA_SHIP_NO_FILE $TOOL"; exit 1; }
git -C "$REPO" ls-files --error-unmatch -- "$TOOL" >/dev/null 2>&1 \
  || { echo "R429_DELTA_SHIP_REFUSED ($TOOL untracked -- commit first)"; exit 1; }
git -C "$REPO" diff --quiet HEAD -- "$TOOL" \
  || { echo "R429_DELTA_SHIP_REFUSED ($TOOL differs from HEAD -- commit first)"; exit 1; }
LMD=$(md5sum "$REPO/$TOOL" | cut -d" " -f1)
[ "$LMD" = "$TOOL_MD5" ] \
  || { echo "R429_DELTA_SHIP_REFUSED (the delta tool md5 $LMD != $TOOL_MD5 -- regenerate this wrapper with the generator)"; exit 1; }
echo "R429_DELTA_LOCAL_MD5_OK $LMD"

# ---- the rig-state gates (each its own ssh call, < /dev/null) ----
W=$(ssh "$RIG" "docker exec radiance-test curl -s -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -c qwen3.8-flashnext" < /dev/null || true)
[ "${W:-0}" -ge 1 ] \
  || { echo "R429_DELTA_SHIP_REFUSED (W14 radiance-test not serving qwen3.8-flashnext -- restore per the CLEAN recipe BEFORE this delta)"; exit 1; }
echo "R429_DELTA_W14_OK (identity qwen3.8-flashnext)"
N=$(ssh "$RIG" "docker ps --format '{{.Names}}' | grep -c '^arc-'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R429_DELTA_SHIP_REFUSED ($N arc container(s) live -- never touch the serve build under a live leg)"; exit 1; }
N=$(ssh "$RIG" "pgrep -fc '[r]429_kvtag_ladder_p74t.sh'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R429_DELTA_SHIP_REFUSED (an r429 runner process is live)"; exit 1; }
echo "R429_DELTA_NO_LEG_LIVE"

# ---- the serve build state BEFORE the delta: the r386 build (the delta
# applies) or already the r429 build with its backup at the r386 pin
# (idempotent); anything else refuses ----
RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
RBAK=$(ssh "$RIG" "md5sum $BAK 2>/dev/null | cut -d' ' -f1" < /dev/null)
if [ "$RSV" = "$SERVE_MD5" ] && [ "$RBAK" = "$SERVE_BAK_MD5" ]; then
  echo "R429_SERVE_DELTA_ALREADY (the rig's serve_arc_b70.sh is already the r429 build $SERVE_MD5 + the r386 backup @ $SERVE_BAK_MD5 -- idempotent, nothing to do)"
  exit 0
fi
[ "$RSV" = "$SERVE_BAK_MD5" ] \
  || { echo "R429_SERVE_DELTA_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' is neither the r386 build $SERVE_BAK_MD5 nor the r429 build $SERVE_MD5 -- reconcile the rig's serve build first; never ship the repo's r372-lineage copy over it)"; exit 1; }
if [ -n "$RBAK" ] && [ "$RBAK" != "$SERVE_BAK_MD5" ]; then
  echo "R429_SERVE_DELTA_REFUSED (a foreign .r386bak exists on the rig: md5 '$RBAK' != $SERVE_BAK_MD5 -- the tool's backup path must be free or carry the r386 build)"
  exit 1
fi
echo "R429_SERVE_STATE_OK (the rig's serve_arc_b70.sh is the r386 build $SERVE_BAK_MD5 -- the delta applies; no foreign .r386bak)"

# ---- the ship + the apply (mkdir, scp, the md5 verify in SEPARATE ssh
# calls; then the tool on the rig HOST python3) ----
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$REPO/$TOOL" "$RIG:$DST/r429_serve_delta.py"
R=$(ssh "$RIG" "md5sum $DST/r429_serve_delta.py | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TOOL_MD5" ] \
  || { echo "R429_DELTA_SHIP_MD5_MISMATCH r429_serve_delta.py rig=$R local=$TOOL_MD5"; exit 1; }
echo "R429_DELTA_SHIP_MD5_OK (r429_serve_delta.py $TOOL_MD5)"
OUT=$(ssh "$RIG" "python3 $DST/r429_serve_delta.py" < /dev/null 2>&1) || true
echo "$OUT"
NEWM=$(printf '%s\n' "$OUT" | sed -n 's/^R429_DELTA_OK backup=\S* new_md5=\([0-9a-f]*\) .*/\1/p' | head -1)
if [ "$NEWM" != "$SERVE_MD5" ]; then
  RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
  if [ "$RSV" != "$SERVE_MD5" ] && [ "$RSV" != "$SERVE_BAK_MD5" ]; then
    ssh "$RIG" "cp -p $BAK $SERVE" < /dev/null || true
    RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
    echo "R429_SERVE_DELTA_ROLLBACK (the serve script was left at neither pin; restored from .r386bak -> '$RSV')"
  fi
  echo "R429_SERVE_DELTA_REFUSED (the tool did not report the pinned r429 build: new_md5='${NEWM:-absent}' want=$SERVE_MD5 -- read the tool output above; the rig's serve script is at '$RSV')"
  exit 1
fi
# the post-verify from the rig's OWN bytes: the new build + the backup
RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
RBAK=$(ssh "$RIG" "md5sum $BAK 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] && [ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R429_SERVE_DELTA_REFUSED (post-verify: serve='$RSV' backup='$RBAK' want $SERVE_MD5 / $SERVE_BAK_MD5)"; exit 1; }
echo "R429_SERVE_DELTA_DONE (the rig's serve_arc_b70.sh is the r429 build $SERVE_MD5 + the r386 backup restorable @ $SERVE_BAK_MD5 -- the r429 ship may run now)"
