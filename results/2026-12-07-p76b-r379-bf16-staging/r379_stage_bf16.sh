#!/bin/bash
# r379_stage_bf16.sh — D1 (the P7.6b BF16-base staging leg): stage the
# BF16 base Qwen/Qwen4-35B-A3B (main branch, commit e45bb952) to
# /models/qwen4-35b-a3b-bf16 on the rig, verify every byte against the
# HF API manifest (54/54 sizes, 35/35 LFS sha256), and census the
# lane-(b) decisive properties: config quantization_config ABSENT (the
# deferred-shorthand trigger), expert tensors BF16 with zero scale
# tensors, the shard-1 plain-weights dtype census, and the index census
# (shard count, total_size, the n-gram table tensors).
#
# Download is resumable (wget -c with an explicit -O per the wget -P
# basename-placement trap); a killed run restarts clean and skips
# complete files by exact size. Read-only toward W14 and every foreign
# container: touches only the new /models dir and /root/build/p76b_r379.
set -uo pipefail

DEST=/models/qwen4-35b-a3b-bf16
LOGDIR=/root/build/p76b_r379
MAN="$LOGDIR/r379_bf16_manifest.txt"
BASE=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main
IMG=vllm-arc:v0.30.0-b70-p74i

mkdir -p "$DEST" "$DEST/tokenizer-compat" "$LOGDIR"

NLINES=$(grep -c '' "$MAN")
echo "R379_STAGE_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R379_DEST=$DEST"
echo "R379_MANIFEST_LINES=$NLINES"
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R379_IMG_MISSING $IMG"; exit 1; }
echo "R379_IMG_OK $IMG"

# 1) download pass (resumable; every file retried to exact size)
nfail=0
while IFS=$'\t' read -r path want sha; do
  [ -z "$path" ] && continue
  out="$DEST/$path"
  have=0
  [ -f "$out" ] && have=$(stat -c%s "$out")
  if [ "$have" = "$want" ]; then
    echo "R379_SKIP $path"
    continue
  fi
  ok=0
  for attempt in 1 2 3 4 5; do
    wget -c -q --timeout=90 --tries=2 -O "$out" "$BASE/$path"
    have=0
    [ -f "$out" ] && have=$(stat -c%s "$out")
    if [ "$have" = "$want" ]; then
      echo "R379_DL_OK $path $have"
      ok=1
      break
    fi
    echo "R379_DL_RETRY $attempt $path have=$have want=$want"
    sleep 10
  done
  if [ "$ok" != 1 ]; then
    echo "R379_DL_FAIL $path"
    nfail=$((nfail+1))
  fi
done < "$MAN"
echo "R379_DOWNLOAD_DONE nfail=$nfail"
if [ "$nfail" != 0 ]; then
  echo "R379_STAGE_INCOMPLETE"
  exit 1
fi

# 2) size verify (all files) + sha256 verify (the 35 LFS files)
nsize=0
while IFS=$'\t' read -r path want sha; do
  [ -z "$path" ] && continue
  out="$DEST/$path"
  have=$(stat -c%s "$out" 2>/dev/null || echo -1)
  if [ "$have" = "$want" ]; then
    nsize=$((nsize+1))
  else
    echo "R379_SIZE_MISMATCH $path have=$have want=$want"
  fi
done < "$MAN"
echo "R379_SIZE_OK_COUNT $nsize / $NLINES"

nsha=0
nshaok=0
while IFS=$'\t' read -r path want sha; do
  [ -z "$path" ] && continue
  [ "$sha" = "-" ] && continue
  nsha=$((nsha+1))
  got=$(sha256sum "$DEST/$path" | cut -d' ' -f1)
  if [ "$got" = "$sha" ]; then
    nshaok=$((nshaok+1))
  else
    echo "R379_SHA_MISMATCH $path got=$got want=$sha"
  fi
done < "$MAN"
echo "R379_SHA_OK_COUNT $nshaok / $nsha"
if [ "$nsize" != "$NLINES" ] || [ "$nshaok" != "$nsha" ]; then
  echo "R379_STAGE_INCOMPLETE"
  exit 1
fi
echo "R379_VERIFY_OK sizes=$nsize/$NLINES sha256=$nshaok/$nsha"

# 3) census: the lane-(b) decisive properties, from the staged bytes
cat > "$LOGDIR/r379_census.py" <<'PYEOF'
import json, struct
from collections import Counter

D = "/m"

# 3a) config quantization_config ABSENT (the deferred-shorthand trigger)
cfg = json.load(open(D + "/config.json"))
assert "quantization_config" not in cfg, "quantization_config PRESENT"
print("R379_CFG_QUANT_ABSENT_OK")

def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)

qk = [k for k in walk(cfg) if "quant" in str(k).lower()]
print("R379_CFG_QUANT_KEYS", qk)
assert qk == [], "quant-named keys in config: %r" % qk
print("R379_CFG_CLEAN_OK")

# 3b) shard 11 (the routed-experts shard): BF16, zero scale tensors
f = open(D + "/model-00011-of-00033.safetensors", "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
c = Counter(v["dtype"] for k, v in hdr.items() if k != "__metadata__")
print("R379_SHARD11_DTYPES", dict(c))
assert set(c) == {"BF16"}, "shard11 non-BF16 dtypes: %r" % dict(c)
scales = [k for k in hdr if "scale" in k.lower()]
print("R379_SHARD11_SCALES", len(scales))
assert scales == [], "scale tensors on the BF16 base: %r" % scales
gu = [(k, v["dtype"], v["shape"]) for k, v in hdr.items()
      if ".experts.gate_up_proj" in k]
print("R379_SHARD11_EXPERT_SAMPLE", gu[0] if gu else None)
assert gu and gu[0][1] == "BF16", "expert gate_up not BF16: %r" % gu[:1]
print("R379_EXPERTS_BF16_OK")

# 3c) shard 1 (the n-gram-table shard): plain dtype census
f = open(D + "/model-00001-of-00033.safetensors", "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr1 = json.loads(f.read(n))
c1 = Counter(v["dtype"] for k, v in hdr1.items() if k != "__metadata__")
print("R379_SHARD1_DTYPES", dict(c1))
ng = [k for k in hdr1 if "ngram_embedding" in k]
print("R379_SHARD1_NGRAM_TENSORS", len(ng))
print("R379_SHARD1_OK")

# 3d) index census
idx = json.load(open(D + "/model.safetensors.index.json"))
wm = idx["weight_map"]
print("R379_INDEX_SHARDS", len(set(wm.values())))
print("R379_INDEX_TOTAL", idx["metadata"]["total_size"])
ngm = [k for k in wm if "ngram_embedding" in k]
print("R379_INDEX_NGRAM_TENSORS", len(ngm))
assert len(set(wm.values())) == 33, "shard count"
print("R379_INDEX_OK")
print("R379_CENSUS_ALL_OK")
PYEOF

docker run --rm -v "$DEST":/m:ro -v "$LOGDIR":/w:ro "$IMG" \
  python3 /w/r379_census.py
rc=$?
if [ "$rc" != 0 ]; then
  echo "R379_CENSUS_FAIL rc=$rc"
  echo "R379_STAGE_INCOMPLETE"
  exit 1
fi

qcount=$(grep -c 'quantization_config' "$DEST/config.json" || true)
if [ "$qcount" = 0 ]; then
  echo "R379_QUANT_ABSENT_GREP_OK"
else
  echo "R379_QUANT_ABSENT_GREP_FAIL count=$qcount"
  echo "R379_STAGE_INCOMPLETE"
  exit 1
fi

DUB=$(du -sb "$DEST" | cut -f1)
echo "R379_DU_BYTES $DUB"
echo "R379_STAGE_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
