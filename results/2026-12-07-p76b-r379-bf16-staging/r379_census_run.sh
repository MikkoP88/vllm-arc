#!/bin/bash
# r379_census_run.sh — the D1 census close-out leg (post-download):
# the download+verify half of r379_stage_bf16.sh already went green in
# stage.log (54/54 sizes, 35/35 LFS sha256); the in-image census probe
# died on the arc image's site-packages .pth auto-import of torch (the
# sycl-loader ImportError — the probe needs only stdlib). This runner
# regenerates the census script (root dir from argv) and runs it under
# the HOST python3 (3.12.3, stdlib only), then the remaining gates:
# the quant-absent grep, du, and the R379_STAGE_COMPLETE gate line.
set -uo pipefail

DEST=/models/qwen4-35b-a3b-bf16
LOGDIR=/root/build/p76b_r379

echo "R379_CENSUS_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"

cat > "$LOGDIR/r379_census.py" <<'PYEOF'
import json, struct, sys
from collections import Counter

D = sys.argv[1]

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

python3 "$LOGDIR/r379_census.py" "$DEST"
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
