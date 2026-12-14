#!/bin/bash
# r428 -- THE LOG-FORM PRE-SOURCE CAPTURE, take 6: the PREFIX CONSTANTS +
# THE IMPORT SEAT. Take 5 printed the _add_prefix / decorate_logs bodies
# (system_utils.py 201-234); the colored branch reads CYAN / RESET and the
# plain branch reads envs.NO_COLOR / envs.VLLM_LOGGING_COLOR. This pins
# where those names come from and their image values, so the tracked
# fixture (the extracted function) is stubbed with the image's OWN values
# and never a guess. In-image transient: docker run --rm --network none over
# the image OWN bytes; NO engine boot, NO GPU, W14 untouched.
P=/root/build/r428_preflight
IMG=${1:-vllm-arc:v0.30.0-b70-p74t}
mkdir -p "$P"
docker run --rm --network none --entrypoint /bin/bash "$IMG" -c '
SP=/opt/venv/lib/python3.12/site-packages
echo "FILE vllm/utils/system_utils.py md5=$(md5sum $SP/vllm/utils/system_utils.py | cut -d" " -f1) lines=$(wc -l < $SP/vllm/utils/system_utils.py)"
echo "=== vllm/utils/system_utils.py 1-40 (the import seat)"
sed -n "1,40p" $SP/vllm/utils/system_utils.py | cat -n
echo "=== the CYAN / RESET construction sites (vllm/utils)"
grep -rnE "^(CYAN|RESET|GREEN|RED|YELLOW|BLUE|MAGENTA) *=" $SP/vllm/utils/ | cut -c1-170
echo "=== the envs fields the branch reads (vllm/envs.py)"
grep -nE "\"(NO_COLOR|VLLM_LOGGING_COLOR|VLLM_CONFIGURE_LOGGING)\"" $SP/vllm/envs.py | cut -c1-200
echo "=== live values through the image OWN interpreter"
/opt/venv/bin/python - <<'"'"'PYEOF'"'"'
from vllm.envs import envs
from vllm.utils import system_utils as su
print("NO_COLOR=" + repr(envs.NO_COLOR))
print("VLLM_LOGGING_COLOR=" + repr(envs.VLLM_LOGGING_COLOR))
print("VLLM_CONFIGURE_LOGGING=" + repr(envs.VLLM_CONFIGURE_LOGGING))
print("CYAN=" + repr(su.CYAN))
print("RESET=" + repr(su.RESET))
print("decorate_logs_module=" + su.decorate_logs.__module__)
print("add_prefix_module=" + su._add_prefix.__module__)
PYEOF
' > "$P/logform6.txt" 2>&1 || true
echo "LOGFORM6_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
wc -l "$P/logform6.txt"
