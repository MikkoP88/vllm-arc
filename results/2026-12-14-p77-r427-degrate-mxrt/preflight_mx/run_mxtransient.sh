#!/bin/bash
# r427 mx proof -- the in-image preflight transient (the r418 recipe: a
# docker run --rm --network none over the image's OWN bytes; NO engine
# boot, NO GPU, W14 untouched). The runner derives its own block from the
# r424 proof preflight's bytes; this one-off validates the proof itself
# before the generator wires it.
P=/root/build/r427_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
docker image inspect "$IMG" --format '{{.Id}} {{.Architecture}}' > "$P/image.txt" 2>&1 || true
docker run --rm --network none \
  -v "$P/r427_mxproof.py":/tmp/mx.py:ro \
  -v "$P/r427_mxrt_probe_det.py":/tmp/ov.py:ro \
  -v /root/build/r424/r424_rt_probe_det.py:/tmp/r424.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; /opt/venv/bin/python /tmp/mx.py --overlay /tmp/ov.py --overlay-md5 52cef638be7e194a0e3baacf780c246f --r424 /tmp/r424.py --r424-md5 7efb846eb1563d9e356d0db29e038f2d --adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 49f4d10b7920539151493044fbaab328' \
  > "$P/mxproof.txt" 2>&1 || true
echo "MXTRANSIENT_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat "$P/image.txt"
cat "$P/mxproof.txt"
