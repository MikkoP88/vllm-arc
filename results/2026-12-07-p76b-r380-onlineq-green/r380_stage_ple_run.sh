#!/bin/bash
# r380_stage_ple_run.sh -- the D2 PLE-store staging wrapper (the P7.6b
# online-mxfp4 leg's table vehicle, the r358b staging class): stage
# /pleoffload_q4a3b-bf16 from the BF16 BASE checkpoint's own native
# n-gram table, then size-verify byte-exact.
#
# WHY (the r380_stage_ple_bf16.py header records the full derivation):
# the champion's /pleoffload_q4a3b store is staged from the FP8
# CHECKPOINT's F8_E4M3 table (r358b) — a DIFFERENT value set from the
# BF16 base's raw bf16 natives. The D2 cell A serves the BF16 base
# with the online mxfp4 experts; its PLE table must come from its OWN
# native values or the A/B axis (the online experts quant) is
# confounded by a silent fp8-table substitution. The row count is
# identical (the same model), so the store sizes land byte-exact the
# champion's: int6 15,360,344,064 B + scales 1,280,028,672 B.
#
# The dense path cannot serve the table either way (the r358
# first-serve finding: the core's PLEVocabParallelEmbedding has no
# home for the fp8 scale, and 41 GB dense is impossible on 2x32 GB
# B70s) — the staged store IS the port's table vehicle.
#
# CPU-ONLY, W14 UNDISTURBED (the r358b pattern: a throwaway container
# from the p74i image, no GPU, no port, no radiance-test interaction —
# no W14 stop, no restore trap needed; the serve leg owns those).
#
# Gates (all loud, all abort; the leg runner's own preflight re-pins
# the store sizes before anything boots):
#   R380_PLE_WRAPPER_OK   the preflight (image + model + disk + tool)
#   R380_PLE_TEST_OK      shard-0 dry run, NO file written
#   R380_PLE_CENSUS_OK    128 BF16 shards + weight_scale ABSENT
#                         (in-container, from the stager)
#   R380_PLE_SIZES_OK     byte-exact store sizes (in-container)
#   R380_PLE_REREAD_OK    random-2000 re-read cos >= 0.999 (in-container)
#   R380_PLE_SHA_OK       the post-write sha256s recorded (the bank's
#                         provenance rows)
#   R380_PLE_STAGE_ALL_DONE
#
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   ssh rig: md5sum /root/build/r380_stage_ple_bf16.py   # verify the ship
#   ssh rig: md5sum /root/build/r380_stage_ple_run.sh    # verify the ship
#   ssh rig: nohup setsid bash /root/build/r380_stage_ple_run.sh \
#     > /root/build/p76b_r380_onlineq/stage_ple.log 2>&1 &
set -uo pipefail

R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74i
MODEL=/models/qwen4-35b-a3b-bf16
OUT=/pleoffload_q4a3b-bf16
D=$R/p76b_r380_onlineq
TOOL=$R/r380_stage_ple_bf16.py
INT6_BYTES=15360344064
SCALES_BYTES=1280028672

mkdir -p "$D"
echo "R380_PLE_WRAPPER_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL out=$OUT bank=$D"

# ---- preflight ----
docker image inspect "$IMG" >/dev/null 2>&1 \
  || { echo "R380_PLE_WRAPPER_ABORT (image $IMG absent)"; exit 1; }
[ -f "$MODEL/model.safetensors.index.json" ] \
  || { echo "R380_PLE_WRAPPER_ABORT (the staged BF16 base absent at $MODEL — run the r379 staging first)"; exit 1; }
[ -f "$TOOL" ] \
  || { echo "R380_PLE_WRAPPER_ABORT (the stager absent at $TOOL — ship it first)"; exit 1; }
mkdir -p "$OUT"
FREE_KB=$(df -k /pleoffload 2>/dev/null | awk 'NR==2 {print $4}')
[ -n "${FREE_KB:-}" ] && [ "$FREE_KB" -lt 20971520 ] \
  && { echo "R380_PLE_WRAPPER_ABORT (only ${FREE_KB} KiB free on /pleoffload — need >= 20 GiB for the 16.6 GiB store)"; exit 1; }
echo "R380_PLE_WRAPPER_OK (image + the staged BF16 base + ${FREE_KB:-?} KiB free; the champion store /pleoffload_q4a3b is PRESERVED, never overwritten)"

# ---- the shard-0 dry run (NO file written) ----
docker run --rm --entrypoint /bin/bash \
  -v "$MODEL":/models/target:ro \
  -v "$OUT":/out \
  -v "$TOOL":/stage.py:ro \
  "$IMG" -c '/opt/venv/bin/python3 /stage.py test' \
  || { echo "R380_PLE_TEST_ABORT (the shard-0 dry run failed — read the log above)"; exit 1; }

# ---- the full staging ----
docker run --rm --entrypoint /bin/bash \
  -v "$MODEL":/models/target:ro \
  -v "$OUT":/out \
  -v "$TOOL":/stage.py:ro \
  "$IMG" -c '/opt/venv/bin/python3 /stage.py' \
  || { echo "R380_PLE_STAGE_ABORT (the full staging failed — read the log above)"; exit 1; }

# ---- the wrapper's own size verification (never trust the child alone) ----
T=$(stat -c %s "$OUT/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$T" = "$INT6_BYTES" ] \
  || { echo "R380_PLE_SIZE_ABORT (int6 '${T:-absent}' != $INT6_BYTES)"; exit 1; }
S=$(stat -c %s "$OUT/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$S" = "$SCALES_BYTES" ] \
  || { echo "R380_PLE_SIZE_ABORT (scales '${S:-absent}' != $SCALES_BYTES)"; exit 1; }
echo "R380_PLE_SIZE_OK int6=$T scales=$S (byte-exact the champion store's sizes)"

# ---- the provenance rows (banked; the leg's A/B record cites them) ----
sha256sum "$OUT/ple_ngram.int6" "$OUT/ple_ngram.scales.f16" > "$D/ple_store_bf16.sha256" 2>/dev/null
cat "$D/ple_store_bf16.sha256"
du -sb "$OUT" > "$D/ple_store_bf16.du" 2>/dev/null
cat "$D/ple_store_bf16.du"
ls -la "$OUT" > "$D/ple_store_bf16.listing" 2>/dev/null
cat "$D/ple_store_bf16.listing"
echo "R380_PLE_SHA_OK (the store sha256s + du + listing banked at $D/ple_store_bf16.*)"

echo "R380_PLE_STAGE_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) store=$OUT int6=$T scales=$S model=$MODEL"
