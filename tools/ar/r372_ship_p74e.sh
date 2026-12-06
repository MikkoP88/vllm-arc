#!/usr/bin/env bash
# r372_ship_p74e.sh -- ship the P7.6 IDX-DTYPE image delta to the rig
# (the staging step BEFORE tools/ar/r372_build_p74e.sh runs there).
#
# WHY THIS RUNG (the r371 form probe's decision, landed as an edit):
# the recipe's model-native `indexer_kv_dtype fp8`
# (recipes.vllm.ai/Qwen/Qwen4-35B-A3B -- `--attention-config
# .indexer_kv_dtype fp8`) applies to the COMPRESSED cache only, and the
# r371 probe banked FORM_PICK=implicit with ZERO kernel edits: the
# shipped _store_qsa_rows_kernel writes bf16 rows into fp8 storage
# bit-identically to the torch reference cast (Triton's implicit
# tl.store conversion), the shipped _qsa_mqa_paged_kernel scores the
# fp8 compressed cache bit-identically to the widened-bf16 reference
# (LOGITS_MAXDELTA=0.00000000), the full select chain agrees 64/64, and
# the pinned wheel's own QSAStateBackend menu carries the fp8
# permission. The r372 edit is therefore construction-site + plumbing
# ONLY: indexer_qsa.py resolves the compressed cache's element dtype
# from VLLM_QSA_INDEXER_KV_DTYPE (auto/bfloat16 = the byte-identical
# donor default; fp8/fp8_e4m3 = float8_e4m3fn storage; the raw key ring
# BF16 ALWAYS) + the construction-time record (one logger.info per
# worker process -- the r369 ple_nvme.py layer-voice precedent; TP2
# boots print it x2). The serve vehicle CHANGES this rung:
# serve_arc_b70.sh r372 gains the set-gated ARC_INDEXER_KV_DTYPE knob
# (the ARC_PLE_CACHE_GB pass-through precedent; the export rides the
# exec block; the posture renders on the ARC_SERVE_P7 idxdtype= field;
# the F6 operator-readable census re-told 56 -> 57).
#
# WHAT SHIPS (md5-verified in SEPARATE ssh calls -- the ssh-ship-race
# law):
#   - the 1-file indexer_qsa.py delta tarball + .md5 sidecar, cut from
#     the COMMITTED bytes via git archive;
#   - tools/ar/r372_build_p74e.sh (the rig-side build runner);
#   - tools/serve_arc_b70.sh (CHANGED -- the r372 build: the knob +
#     the exec-block ride + the posture field; its md5 is the leg's
#     SERVE_MD5 pin, computed from the committed bytes);
#   - tools/ar/r372_idxdtype_ab.sh (the two-cell A/B leg runner: cell
#     A the fp8 indexer posture, cell B the unset default-identity
#     cell).
#
# Provenance/laws: the overlay follows the r300 staged-delta pattern
# (a CONTENT pin, never a HEAD pin). WORKING CANDIDATE, not a
# certificate (law 11): the candidate may exist ungated; the
# certificate is the cut.
#
# Then build + launch in SEPARATE ssh calls:
#   ARC_RIG=root@<rig> tools/ar/r372_ship_p74e.sh
#   ssh rig: nohup setsid bash /root/build/r372_build_p74e.sh \
#     > /root/build/p74e_r372_build.log 2>&1 &
#   ssh rig: (after the build prints R372_DONE) the leg launch per the
#     r372_idxdtype_ab.sh header.
# Rig address from the caller's environment (law 8: never in-tree).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=/root/build/p74stage_r372
PINNED_SHA=319252535c2f6f4a91eff7007c81ae550ed03528
P74D_SHA=0bb0040a300f658958c6759bf84365efbce36e87
IDXF=vllm_gaudi/xpu/qwen4/indexer_qsa.py
SERVE_MD5=$(md5sum "$REPO/tools/serve_arc_b70.sh" | cut -d' ' -f1)
LEG_MD5=$(md5sum "$REPO/tools/ar/r372_idxdtype_ab.sh" | cut -d' ' -f1)
BUILD_MD5=$(md5sum "$REPO/tools/ar/r372_build_p74e.sh" | cut -d' ' -f1)

echo "== r372 P7.6 idx-dtype ship (the 1-file indexer_qsa.py delta + the build runner + the CHANGED r372 serve build + the A/B leg runner)"
# content-pin, never HEAD-pin (the r300 law: ships exactly the landed
# bytes whatever later rungs do to the tree tip)
git -C "$REPO" diff --quiet "$PINNED_SHA" -- "$IDXF" \
  || { echo "R372_SHIP_REFUSED ($IDXF differs from the content commit $PINNED_SHA)"; exit 1; }
for f in "$IDXF" tools/ar/r372_ship_p74e.sh tools/ar/r372_build_p74e.sh \
         tools/serve_arc_b70.sh tools/ar/r372_idxdtype_ab.sh; do
  [ -f "$REPO/$f" ] || { echo "R372_SHIP_NO_FILE $f"; exit 1; }
  git -C "$REPO" diff --quiet -- "$f" \
    || { echo "R372_SHIP_REFUSED ($f dirty -- commit first)"; exit 1; }
done
# the 1-file overlay law, hard-gated: the vllm_gaudi delta from the p74d
# content commit to the pin names EXACTLY this one file
DELTA_N=$(git -C "$REPO" diff --name-only "$P74D_SHA" "$PINNED_SHA" -- vllm_gaudi/ | wc -l)
[ "$DELTA_N" = "1" ] \
  || { echo "R372_SHIP_REFUSED (the p74d->pin vllm_gaudi delta names $DELTA_N files, expected exactly $IDXF)"; exit 1; }
git -C "$REPO" diff --name-only "$P74D_SHA" "$PINNED_SHA" -- vllm_gaudi/ \
  | grep -qx "$IDXF" \
  || { echo "R372_SHIP_REFUSED (the delta file is not $IDXF)"; exit 1; }
echo "R372_DELTA_OK (p74d $P74D_SHA -> pin $PINNED_SHA: exactly 1 vllm_gaudi file, $IDXF)"

# the pinned indexer_qsa.py must really carry the r372 edit: the
# resolver + the record + the raw-ring bf16 (byte-form keys, the
# r363b law)
PIN_IDXF=$(git -C "$REPO" show "$PINNED_SHA:$IDXF")
HDR=$(printf '%s' "$PIN_IDXF" | grep -c '^# Rewrites: r372' || true)
RESDEF=$(printf '%s' "$PIN_IDXF" | grep -c '^def resolve_indexer_kv_dtype() -> tuple\[torch.dtype, str\]:$' || true)
LOGIMP=$(printf '%s' "$PIN_IDXF" | grep -c '^from vllm.logger import logger$' || true)
RESCALL=$(printf '%s' "$PIN_IDXF" | grep -c '^        compressed_kv_dtype, compressed_kv_source = resolve_indexer_kv_dtype()$' || true)
CDT=$(printf '%s' "$PIN_IDXF" | grep -c '^            dtype=compressed_kv_dtype,$' || true)
RAWBF=$(printf '%s' "$PIN_IDXF" | grep -c '^            dtype=torch.bfloat16,$' || true)
RECORD=$(printf '%s' "$PIN_IDXF" | grep -c '^            logger.info($' || true)
RMSG=$(printf '%s' "$PIN_IDXF" | grep -c '^                "QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s",$' || true)
[ "$HDR" = "1" ] && [ "$RESDEF" = "1" ] && [ "$LOGIMP" = "1" ] && [ "$RESCALL" = "1" ] \
  && [ "$CDT" = "1" ] && [ "$RAWBF" = "1" ] && [ "$RECORD" = "1" ] && [ "$RMSG" = "1" ] \
  || { echo "R372_SHIP_REFUSED (pinned indexer_qsa.py FORM wrong: hdr=$HDR resolver=$RESDEF import=$LOGIMP call=$RESCALL cdtype=$CDT raw=$RAWBF record=$RECORD msg=$RMSG -- not the r372 idx-dtype bytes)"; exit 1; }
echo "R372_PIN_OK (pinned indexer_qsa.py carries the r372 env-derived dtype + the construction record)"

# the committed serve_arc_b70.sh must carry the r372 knob (byte-form
# keys -- the set-gated pass-through + the exec-block ride + the
# posture field)
SV=$(cat "$REPO/tools/serve_arc_b70.sh")
KSET=$(printf '%s' "$SV" | grep -c '^IDX_DTYPE_EXPORT=""$' || true)
KGATE=$(printf '%s' "$SV" | grep -c '^if \[ -n "${ARC_INDEXER_KV_DTYPE:-}" \]; then$' || true)
KEXP=$(printf '%s' "$SV" | grep -c '^  IDX_DTYPE_EXPORT="export VLLM_QSA_INDEXER_KV_DTYPE=${ARC_INDEXER_KV_DTYPE};"$' || true)
KPOST=$(printf '%s' "$SV" | grep -c '^  P7_IDXD="${ARC_INDEXER_KV_DTYPE}"$' || true)
KRIDE=$(printf '%s' "$SV" | grep -c '^\$IDX_DTYPE_EXPORT$' || true)
KFIELD=$(printf '%s' "$SV" | grep -c 'idxdtype=\$P7_IDXD' || true)
[ "$KSET" = "1" ] && [ "$KGATE" = "1" ] && [ "$KEXP" = "1" ] && [ "$KPOST" = "1" ] \
  && [ "$KRIDE" = "1" ] && [ "$KFIELD" = "1" ] \
  || { echo "R372_SHIP_REFUSED (serve_arc_b70.sh FORM wrong: set=$KSET gate=$KGATE export=$KEXP posture=$KPOST ride=$KRIDE field=$KFIELD -- not the r372 knob bytes)"; exit 1; }
echo "R372_SERVE_FORM_OK (the r372 serve build carries the set-gated knob + the exec ride + the posture field)"

TARBALL="$DST/p74e_delta_r372.tar"
LOCAL_TB=$(mktemp -d)/p74e_delta_r372.tar
# -o BEFORE the -- pathspec separator (the r357 archive-order law)
git -C "$REPO" archive --format=tar -o "$LOCAL_TB" "$PINNED_SHA" -- "$IDXF"
NFILES=$(git -C "$REPO" archive --format=tar "$PINNED_SHA" -- "$IDXF" | tar -tf - | grep -vc '/$')
[ "$NFILES" = "1" ] \
  || { echo "R372_SHIP_REFUSED (archive carries $NFILES files, expected 1)"; exit 1; }
TMD5=$(md5sum "$LOCAL_TB" | cut -d' ' -f1)

echo "== shipping (md5 verified in separate ssh calls)"
ssh "$RIG" "mkdir -p $DST" < /dev/null
scp -q "$LOCAL_TB" "$RIG:$TARBALL"
echo "$TMD5  p74e_delta_r372.tar" > "$LOCAL_TB.md5"
scp -q "$LOCAL_TB.md5" "$RIG:$TARBALL.md5"
scp -q "$REPO/tools/ar/r372_build_p74e.sh" "$RIG:/root/build/r372_build_p74e.sh"
scp -q "$REPO/tools/serve_arc_b70.sh" "$RIG:/root/build/serve_arc_b70.sh"
scp -q "$REPO/tools/ar/r372_idxdtype_ab.sh" "$RIG:/root/build/r372_idxdtype_ab.sh"

R=$(ssh "$RIG" "md5sum $TARBALL | cut -d' ' -f1" < /dev/null)
[ "$R" = "$TMD5" ] \
  || { echo "R372_SHIP_MD5_MISMATCH p74e_delta_r372.tar rig=$R local=$TMD5"; exit 1; }
echo "R372_SHIP_MD5_OK p74e_delta_r372.tar $TMD5"
R=$(ssh "$RIG" "cat $TARBALL.md5" < /dev/null)
[ "$R" = "$TMD5  p74e_delta_r372.tar" ] \
  || { echo "R372_SHIP_MD5_MISMATCH sidecar rig='$R' local='$TMD5  p74e_delta_r372.tar'"; exit 1; }
for pair in "tools/ar/r372_build_p74e.sh /root/build/r372_build_p74e.sh" \
            "tools/serve_arc_b70.sh /root/build/serve_arc_b70.sh" \
            "tools/ar/r372_idxdtype_ab.sh /root/build/r372_idxdtype_ab.sh"; do
  set -- $pair
  L=$(md5sum "$REPO/$1" | cut -d' ' -f1)
  R=$(ssh "$RIG" "md5sum $2 | cut -d' ' -f1" < /dev/null)
  [ "$L" = "$R" ] \
    || { echo "R372_SHIP_MD5_MISMATCH $1 rig=$R local=$L"; exit 1; }
  echo "R372_SHIP_MD5_OK $1 $L"
done
echo "R372_SERVE_MD5 $SERVE_MD5 (the r372 serve build -- the leg SERVE_MD5 pin, the CHANGED vehicle)"
echo "R372_LEG_MD5 $LEG_MD5 (the idx-dtype A/B leg runner)"
echo "R372_BUILD_MD5 $BUILD_MD5 (the rig-side build runner)"
echo "R372_SHIPPED $DST (1 file, tar md5 $TMD5)"
echo "R372_NEXT: build in a SEPARATE ssh call:"
echo "  ssh rig: nohup setsid bash /root/build/r372_build_p74e.sh \\"
echo "    > /root/build/p74e_r372_build.log 2>&1 &"
