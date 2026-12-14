#!/bin/bash
# r427 -- the PRIOR proofs over the r427 overlay (the P0c prefix law says
# the r420 + r424 proofs stay GREEN over the longer vehicle; their arms
# exec the FULL overlay, so the mx block's boot runs inside them -- proven
# here, in the same transient class, before the generator wires the swap).
P=/root/build/r427_preflight
R=/root/build/r424
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
OVM=52cef638be7e194a0e3baacf780c246f
PRE='SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib;'
# ---- the r420 probe proof over the r427 overlay
md5sum "$R/r420_probeproof_p74s.py" "$R/r416_probe_det.py" > "$P/prior_inputs.md5"
docker run --rm --network none \
  -v "$R/r420_probeproof_p74s.py":/tmp/x.py:ro \
  -v "$P/r427_mxrt_probe_det.py":/tmp/ov.py:ro \
  -v "$R/r416_probe_det.py":/tmp/r416.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  "$PRE /opt/venv/bin/python /tmp/x.py --overlay /tmp/ov.py --overlay-md5 $OVM --r416 /tmp/r416.py --r416-md5 eb7a54157215e5c90bc9b72cd5237bbe" \
  > "$P/probeproof.txt" 2>&1 || true
echo "R420_OVER_R427: $(grep -c '^R420_PROBEPROOF_OK' "$P/probeproof.txt") ok-lines; $(grep -E '^R420_(CHECK )?FAIL|FAIL ' "$P/probeproof.txt" | head -5)"
tail -2 "$P/probeproof.txt"
# ---- the r424 rt proof over the r427 overlay
docker run --rm --network none \
  -v "$R/r424_rtproof.py":/tmp/rt.py:ro \
  -v "$P/r427_mxrt_probe_det.py":/tmp/ov.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  "$PRE /opt/venv/bin/python /tmp/rt.py --overlay /tmp/ov.py --overlay-md5 $OVM" \
  > "$P/rtproof.txt" 2>&1 || true
echo "R424_OVER_R427: $(grep -c '^R424_RTPROOF_OK' "$P/rtproof.txt") ok-lines; $(grep -E '^R424_(CHECK )?FAIL|FAIL ' "$P/rtproof.txt" | head -5)"
tail -2 "$P/rtproof.txt"
echo "PRIOR_TRANSIENT_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
