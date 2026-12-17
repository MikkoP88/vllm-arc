#!/bin/bash
# r431_serve_delta.sh -- apply the r431 serve-script delta on the rig (the
# VLLM_ARC_R431_GEMMA arm's ONE engine-side passthrough) BEFORE the r431
# ship. DERIVED, NEVER HAND-EDITED from the r429 wrapper form: it ships
# tools/ar/r431_serve_delta.py (md5 186bfcfeff5d616450c6c108b957899e) PLUS
# its import dependency tools/ar/r429_serve_delta.py (md5
# b9d909a31755329844576d1a01b6ce8a -- the r429 chain's own pin; the r431
# tool derives its OLD anchors from the r429 tool's NEW regions, imported,
# never retyped) to the rig and runs the r431 tool there on the HOST
# python3 (stdlib only; the script's own dir is on sys.path, so the plain
# import resolves). ONE-SHOT (the tool refuses a build that already
# carries the knob), IDEMPOTENT (a rig already on the r431 build passes),
# ROLLBACK-ARMED (the tool backs the r429 build up at .r429bak before the
# write and restores it on any failure; this wrapper restores it if the
# rig's file is left at neither pin).
# THE BUILD LINEAGE (reproduced from tracked bytes by each stage's own
# md5 cross-read): the r372 repo form (tools/serve_arc_b70.sh) + the r383
# delta (tools/ar/r383_serve_delta.py) -> the r383 build + the r386 delta
# (results/2026-12-08-p77-r386-specgraph/r386_serve_delta.py) -> the r386
# build (c02fa7a2ea0b999eb6c74b3316e53ecc) + the r429 delta
# (tools/ar/r429_serve_delta.py) -> the r429 build
# (24017a9544c43d3b0397e3003bfcdbd3, the rig's file before this delta)
# + THE r431 DELTA (tools/ar/r431_serve_delta.py) -> THE r431 BUILD
# (f7215412cee1576cc0ecf7f37c57b305) -- the r431 runner's and ship's
# serve pin. NEVER ship the repo's r372-lineage copy over the rig's
# build (it is verified in place).
# REFUSES unless: W14 radiance-test is healthy at identity
# qwen3.8-flashnext, NO arc container is live, no r431 runner process is
# live, BOTH tools are TRACKED-COMMITTED-CLEAN at their pins, and the
# rig's serve script is EITHER the r429 build (the delta applies) OR
# already the r431 build with its .r429bak at the r429 pin (already
# applied); a foreign .r429bak refuses.
#   ARC_RIG=<user>@<rig-host> tools/ar/r431_serve_delta.sh
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/r431
TOOL=tools/ar/r431_serve_delta.py
DEP=tools/ar/r429_serve_delta.py
TOOL_MD5=186bfcfeff5d616450c6c108b957899e
DEP_MD5=b9d909a31755329844576d1a01b6ce8a
SERVE_MD5=f7215412cee1576cc0ecf7f37c57b305        # the r431 build (the rig's file AFTER the delta)
SERVE_BAK_MD5=24017a9544c43d3b0397e3003bfcdbd3  # the r429 build (the rig's file BEFORE the delta)
SERVE=/root/build/serve_arc_b70.sh
BAK=/root/build/serve_arc_b70.sh.r429bak

echo "== r431 serve delta (the r429 build + the one r431 passthrough -> the r431 build $SERVE_MD5)"
for f in "$TOOL" "$DEP"; do
  [ -f "$REPO/$f" ] || { echo "R431_DELTA_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" ls-files --error-unmatch -- "$f" >/dev/null 2>&1 \
    || { echo "R431_DELTA_SHIP_REFUSED ($f untracked -- commit first)"; exit 1; }
  git -C "$REPO" diff --quiet HEAD -- "$f" \
    || { echo "R431_DELTA_SHIP_REFUSED ($f differs from HEAD -- commit first)"; exit 1; }
done
want_dep=$DEP_MD5; want_tool=$TOOL_MD5
LMD=$(md5sum "$REPO/$TOOL" | cut -d" " -f1)
[ "$LMD" = "$want_tool" ] \
  || { echo "R431_DELTA_SHIP_REFUSED (the delta tool md5 $LMD != $TOOL_MD5 -- regenerate this wrapper with the generator)"; exit 1; }
LMD=$(md5sum "$REPO/$DEP" | cut -d" " -f1)
[ "$LMD" = "$want_dep" ] \
  || { echo "R431_DELTA_SHIP_REFUSED (the r429 dep tool md5 $LMD != $DEP_MD5 -- the r429 chain's own pin)"; exit 1; }
echo "R431_DELTA_LOCAL_MD5_OK tool=$TOOL_MD5 dep=$DEP_MD5"

# ---- the rig-state gates (each its own ssh call, < /dev/null) ----
W=$(ssh "$RIG" "docker exec radiance-test curl -s -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -c qwen3.8-flashnext" < /dev/null || true)
[ "${W:-0}" -ge 1 ] \
  || { echo "R431_DELTA_SHIP_REFUSED (W14 radiance-test not serving qwen3.8-flashnext -- restore per the CLEAN recipe BEFORE this delta)"; exit 1; }
echo "R431_DELTA_W14_OK (identity qwen3.8-flashnext)"
N=$(ssh "$RIG" "docker ps --format '{{.Names}}' | grep -c '^arc-'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R431_DELTA_SHIP_REFUSED ($N arc container(s) live -- never touch the serve build under a live leg)"; exit 1; }
N=$(ssh "$RIG" "pgrep -fc '[r]43[01]_.*p74t.sh'" < /dev/null || true)
[ "${N:-0}" = "0" ] \
  || { echo "R431_DELTA_SHIP_REFUSED (an r430/r431 runner process is live)"; exit 1; }
echo "R431_DELTA_NO_LEG_LIVE"

# ---- the serve build state BEFORE the delta: the r429 build (the delta
# applies) or already the r431 build with its backup at the r429 pin
# (idempotent); anything else refuses ----
RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
RBAK=$(ssh "$RIG" "md5sum $BAK 2>/dev/null | cut -d' ' -f1" < /dev/null)
if [ "$RSV" = "$SERVE_MD5" ] && [ "$RBAK" = "$SERVE_BAK_MD5" ]; then
  echo "R431_SERVE_DELTA_ALREADY (the rig's serve_arc_b70.sh is already the r431 build $SERVE_MD5 + the r429 backup @ $SERVE_BAK_MD5 -- idempotent, nothing to do)"
  exit 0
fi
[ "$RSV" = "$SERVE_BAK_MD5" ] \
  || { echo "R431_SERVE_DELTA_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' is neither the r429 build $SERVE_BAK_MD5 nor the r431 build $SERVE_MD5 -- reconcile the rig's serve build first; never ship the repo's r372-lineage copy over it)"; exit 1; }
if [ -n "$RBAK" ] && [ "$RBAK" != "$SERVE_BAK_MD5" ]; then
  echo "R431_SERVE_DELTA_REFUSED (a foreign .r429bak exists on the rig: md5 '$RBAK' != $SERVE_BAK_MD5 -- the tool's backup path must be free or carry the r429 build)"
  exit 1
fi
echo "R431_SERVE_STATE_OK (the rig's serve_arc_b70.sh is the r429 build $SERVE_BAK_MD5 -- the delta applies; no foreign .r429bak)"

# ---- the ship + the apply (mkdir, scp x2, the md5 verifies in SEPARATE
# ssh calls; then the tool on the rig HOST python3) ----
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$REPO/$DEP" "$RIG:$DST/r429_serve_delta.py"
scp -q "$REPO/$TOOL" "$RIG:$DST/r431_serve_delta.py"
R=$(ssh "$RIG" "md5sum $DST/r429_serve_delta.py $DST/r431_serve_delta.py | cut -d' ' -f1 | tr '\n' ' '" < /dev/null)
[ "$R" = "$DEP_MD5 $TOOL_MD5 " ] \
  || { echo "R431_DELTA_SHIP_MD5_MISMATCH (want '$DEP_MD5 $TOOL_MD5 ' got '$R')"; exit 1; }
echo "R431_DELTA_SHIP_MD5_OK (dep r429_serve_delta.py $DEP_MD5 + tool r431_serve_delta.py $TOOL_MD5)"
OUT=$(ssh "$RIG" "python3 $DST/r431_serve_delta.py" < /dev/null 2>&1) || true
echo "$OUT"
NEWM=$(printf '%s\n' "$OUT" | sed -n 's/^R431_DELTA_OK backup=\S* new_md5=\([0-9a-f]*\) .*/\1/p' | head -1)
if [ "$NEWM" != "$SERVE_MD5" ]; then
  RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
  if [ "$RSV" != "$SERVE_MD5" ] && [ "$RSV" != "$SERVE_BAK_MD5" ]; then
    ssh "$RIG" "cp -p $BAK $SERVE" < /dev/null || true
    RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
    echo "R431_SERVE_DELTA_ROLLBACK (the serve script was left at neither pin; restored from .r429bak -> '$RSV')"
  fi
  echo "R431_SERVE_DELTA_REFUSED (the tool did not report the pinned r431 build: new_md5='${NEWM:-absent}' want=$SERVE_MD5 -- read the tool output above; the rig's serve script is at '$RSV')"
  exit 1
fi
# the post-verify from the rig's OWN bytes: the new build + the backup
RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d' ' -f1" < /dev/null)
RBAK=$(ssh "$RIG" "md5sum $BAK 2>/dev/null | cut -d' ' -f1" < /dev/null)
[ "$RSV" = "$SERVE_MD5" ] && [ "$RBAK" = "$SERVE_BAK_MD5" ] \
  || { echo "R431_SERVE_DELTA_REFUSED (post-verify: serve='$RSV' backup='$RBAK' want $SERVE_MD5 / $SERVE_BAK_MD5)"; exit 1; }
echo "R431_SERVE_DELTA_DONE (the rig's serve_arc_b70.sh is the r431 build $SERVE_MD5 + the r429 backup restorable @ $SERVE_BAK_MD5 -- the r431 ship may run now)"
