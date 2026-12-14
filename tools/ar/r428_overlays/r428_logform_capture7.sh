#!/bin/bash
# r428 -- THE IN-TRANSIENT PREFIXER PROOF OF PRINCIPLE, take 7: the image's
# OWN vllm.utils.system_utils imported inside the same transient recipe the
# offline proofs use (docker run --rm --network none; NO engine boot, NO
# GPU, W14 untouched) -- the mx proof's ARM T depends on this import. This
# take pins: the import itself (wall time, the module path + md5), the
# _add_prefix signature by inspect, the envs attributes (NO_COLOR /
# VLLM_LOGGING_COLOR) and their defaults, and the THREE print-through forms
# on a REAL file object (plain / colored / bare) read back as bytes -- the
# exact forms the census's PFX rule has to strip.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib
echo "t0=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/opt/venv/bin/python - <<'"'"'PYEOF'"'"'
import hashlib
import inspect
import os
import tempfile
import time

t0 = time.time()
import vllm.utils.system_utils as su

src = open(su.__file__, "rb").read()
print("IMPORT_OK secs=%.1f file=%s md5=%s lines=%d" % (
    time.time() - t0, su.__file__, hashlib.md5(src).hexdigest(), src.count(b"\n")))
print("ENV", type(su.envs).__name__, repr(getattr(su.envs, "NO_COLOR", "<<ABSENT>>")),
      repr(getattr(su.envs, "VLLM_LOGGING_COLOR", "<<ABSENT>>")))
print("SIG", inspect.signature(su._add_prefix))
print("PREFIX_BYTES", repr(su.CYAN), repr(su.RESET))
d = tempfile.mkdtemp()
lines = ["[r427mx] store tier=idx si=0 start=1152 bytes=64 zero=0 p1=0 pid=%d" % os.getpid(),
         "[r427mx] load tier=mam li=0 start=11520 bytes=17399808 hit=1 miss=0 zero=0 zhit=0 "
         "pos=0 p1n=1 src_si=2 src_start=0 nstarts=1 pid=%d" % os.getpid()]


def emit(path, colored):
    old = (su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR)
    if colored:
        su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR = False, "1"
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            su._add_prefix(fh, "Worker_TP0", 4242)
            for ln in lines:
                print(ln, file=fh)
            print(file=fh)
    finally:
        su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR = old
    data = open(path, "rb").read()
    print("FILE %s colored=%s bytes=%d has_cyan=%s has_cr=%s" % (
        os.path.basename(path), colored, len(data), b"\x1b[0;36m" in data, b"\r" in data))
    print(repr(data))


emit(os.path.join(d, "plain.log"), False)
emit(os.path.join(d, "color.log"), True)
with open(os.path.join(d, "bare.log"), "w", encoding="utf-8", newline="\n") as fh:
    for ln in lines:
        print(ln, file=fh)
print("BARE", repr(open(os.path.join(d, "bare.log"), "rb").read()))
print("ENV_AFTER", repr(su.envs.NO_COLOR), repr(su.envs.VLLM_LOGGING_COLOR))
PYEOF
echo "IMPORT_RC=$?"
' > "$P/logform7.txt" 2>&1 || true
echo "LOGFORM7_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/logform7.txt"
md5sum "$P/logform7.txt"
