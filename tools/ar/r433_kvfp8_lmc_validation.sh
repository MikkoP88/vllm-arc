#!/usr/bin/env bash
# r433_kvfp8_lmc_validation.sh -- THE qwen3.8 kv-fp8 x LMC validation leg
# (the 2026-12-18 FP8-BOTH LMC RE-PLAN directive, law 12; the r432 census's
# named leg #1).
#
# THE CELL (the r432 census, byte-derived): qwen3.8 kv-fp8 x LMC is the
# ONE remaining qwen3.8 cell of the fp8-both matrix -- the r301 ctrl+fpc
# legs already prove the BOOT posture at this exact combination
# (ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=
# fp8_e4m3, connector initialized, lmcache_lines=7, tracebacks=0,
# battery green) but the LOAD-PATH validation face never ran at
# fp8_e4m3. This leg closes that: ONE boot of the cert32 image at the
# ctrl posture VERBATIM (the certified default chain -- ARC_LMC defaults
# ON for a non-MX lane, KVD defaults fp8_e4m3), then the lmc lane's own
# battery at full depth: the boot census (markers + the adapter kvshape
# oracle at the ctrl-proven geometry), the text battery (Paris + the
# logprob nan gates), the r113 decode battery, the p139 clean face, THE
# WARM/COLD RETRIEVAL FACE (the r301 lmc lane's byte-exact A/A re-hit:
# same ~30K prompt both passes, t1/t2/retrieve_before/retrieve_after,
# byte-equal texts + a real retrieve delta or a >=2x wall speedup), the
# r240b death sequence (c32768: n1 -> rehit -> n2 -> n4), and the clean
# transfers census -- every face the lmc lane rode at mxfp4, now at
# fp8_e4m3.
#
# Expected GREEN: fp8 is not an MX lane -- no ARC_LMC_MX_REFUSED class,
# no auto-off NOTE (LMC rides its default-ON certified posture), the
# gate=on form (never interop-live, the P-H4 packed-row form is
# mxfp4-only), mx_backend_lines=0, and the kvshape at the ctrl-proven
# standard geometry (17, 2, 832, 2, 256).
#
# Rig laws carried: the W14 stop is a GATE (radiance-test owns host port
# 8000; stopped, never killed, and the port must be verified unbound --
# never boot beside the port owner); the identity gate is a HARD STOP
# (the responder on host port 8000 must be this leg's own live
# EngineCore at the served identity, else every face would measure the
# wrong engine); the EXIT trap restores W14 CLEAN (the r262 recipe;
# never stop a restore boot inside its first ~3 min); ship + launch in
# SEPARATE ssh calls with md5 verify; never kill the leg mid-flight.
#
# Boot posture (the r301 ctrl leg_env byte-exact, the certified
# defaults): ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8
# ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1 -- NO ARC_KVDTYPE (serve default
# fp8_e4m3), NO ARC_LMC (default ON), NO ARC_MXKV_NATIVE.
#
# Bank: /root/build/p77_r433_kvfp8_lmc/ (leg log: leg.log via launch
# redirect). Verdict: R433_KVFP8_LMC_VERDICT GREEN|RED GATE_FAIL=<n>.
set -uo pipefail
R=${R:-/root/build}
D=$R/p77_r433_kvfp8_lmc
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert32}
CNAME=arc-r433
SERVED=qwen3.8-27b-fp8
# the cert32 content commit (the r300 build, PR #260) the image manifest
# must still carry
FORK_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
# the CURRENT committed serve build (shipped + md5-verified by
# r433_ship_validation.sh; the improvement-convergence law: the battery
# runs on the image it certifies with the CURRENT committed harness --
# the posture boot-line gates below verify the certified lane semantics
# on every boot)
SS_MD5=e344f6fa95a20a626416155eab87a0bf
# the p139 probe (the repo's committed bytes, shipped by the shipper)
P139_MD5=da39fb155d4bf691911a5697e3094aa5
GATE_FAIL=0
mkdir -p "$D"

# ---- kernel health (r264): every dmesg line at/after the leg's kernel
# mark matching the fault patterns is banked and MUST number zero ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {  # $1 = bank dir $2 = kernel mark $3 = label
  local T0=$2 N=""
  dmesg 2>/dev/null | awk -v t0="$T0" \
    '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
    | grep -E 'Engine reset|exec queue reset|devcoredump|GPU HANG|[Dd]evice lost' \
    > "$1/kernel_faults.txt" || true
  N=$(wc -l < "$1/kernel_faults.txt")
  echo "kernel_fault_lines=$N" >> "$1/markers.txt" 2>/dev/null || true
  echo "KERNEL_HEALTH[$3]: $([ "$N" = "0" ] && echo OK || echo FAIL) fault_lines=$N (dmesg since uptime ${T0}s)"
  if [ "$N" != "0" ]; then
    GATE_FAIL=$((GATE_FAIL+1))
    head -6 "$1/kernel_faults.txt" | cut -c1-160
  fi
}

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  # the clean recipe (r262, the stale-baton law): restart, delete the
  # lock-only JIT build dirs, GPU-free wait, serve, health + ONE REAL
  # generation. The script blocks until healthy or FAIL; never stop a
  # restore boot inside its first ~3 min.
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r433.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|ATTEMPT|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r433.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r433.log"
  if [ "$rc" = "0" ]; then
    echo "W14_FINAL rc=0 GEN_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  else
    echo "W14_FINAL FAIL rc=$rc (read $R/logs/w14_restore_r433.log)"
  fi
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "GATE_FAIL_STALE_CONTAINER $CNAME"; return 1
}

gcount() {
  local c
  c=$(docker exec $CNAME grep -c "$1" /root/serve_full.log 2>/dev/null)
  echo "${c:-0}" | head -1
}

boot_wait() {
  local i=0 ok="" SEEN=0 ABSENT=0
  while [ $i -lt 210 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && { ok=1; break; }
    if ! docker inspect $CNAME >/dev/null 2>&1; then
      ABSENT=$((ABSENT+1)); [ "$ABSENT" -gt 5 ] && { echo "[$1] CONTAINER_ABSENT poll=$i"; break; }
    else ABSENT=0; fi
    if docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then SEEN=1; else
      local tb; tb=$(gcount "Traceback (most recent call last)")
      [ "${tb:-0}" -gt 0 ] && { echo "[$1] TRACEBACK poll=$i"; break; }
      [ "$SEEN" = 1 ] && [ $i -gt 12 ] && { echo "[$1] ENGINE_DEAD poll=$i"; break; }
    fi
    i=$((i + 1)); sleep 10
  done
  [ "$ok" = "1" ]
}

text_battery() {  # $1 = bank dir $2 = served model -- the r301
  # completions/abs branch byte-exact: the 3-prompt temp-0 battery
  # (p1 MUST contain Paris), every request riding logprobs, the nan + the
  # vacuity gates.
  local CD=$1 mdl=$2
  : > "$CD/probe.out"
  for q in "What is the capital of France? Answer with just the city name." \
           "Write a Python function that returns the n-th Fibonacci number using iteration." \
           "Name three chemical elements that are gases at room temperature."; do
    curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
      -d "{\"model\":\"$mdl\",\"prompt\":\"$q\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
      | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)' >> "$CD/probe.out" 2>&1
  done
  cat "$CD/probe.out"
  grep -q "PROMPT_OK" "$CD/probe.out" || { echo "TEXT_BATTERY: FAIL (no PROMPT_OK) $CD"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  [ "$(grep -c PROMPT_OK "$CD/probe.out" || true)" = "3" ] || { echo "TEXT_BATTERY: FAIL (missing answers) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  local LPNAN LPN0
  LPNAN=$(grep -cE "LP_NAN [1-9]" "$CD/probe.out" || true)
  LPN0=$(grep -cE "LP_N 0 " "$CD/probe.out" || true)
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs -- vacuous logprob gate) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
}

GATE_K0=$(kmark)
echo "R433_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG fork_sha=$FORK_SHA bank=$D served=$SERVED (the qwen3.8 kv-fp8 x LMC validation leg -- the fp8-both matrix cell the r432 census named)"

# ---- preflight: no second arc leg, byte-pinned harness, probes ----
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R433_BUSY (arc leg in flight)"; exit 2
fi
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
case "$GOTSS" in
  "$SS_MD5") ;;
  *) echo "R433_SERVESCRIPT_REFUSED ($GOTSS != the committed build $SS_MD5 -- run tools/ar/r433_ship_validation.sh first)"; exit 1 ;;
esac
GOTP=$(md5sum $R/p139_conc.py 2>/dev/null | cut -d" " -f1)
[ "$GOTP" = "$P139_MD5" ] \
  || { echo "R433_P139_STALE ($GOTP != $P139_MD5 -- run tools/ar/r433_ship_validation.sh first)"; exit 1; }
for f in $R/r113_battery.py $R/r262_w14_restore.sh; do
  [ -f "$f" ] || { echo "R433_NO_PROBE $f (ship it first)"; exit 1; }
done
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R433_NO_IMAGE $IMG"; exit 1; }
MF_SHA=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert32_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null) || MF_SHA=""
echo "$MF_SHA" | grep -q "cert32_fork_sha=$FORK_SHA" \
  || { echo "R433_FORK_SHA_MISMATCH ($MF_SHA vs cert32_fork_sha=$FORK_SHA)"; exit 1; }
echo "R433_PREFLIGHT_OK (serve script $SS_MD5, p139 $P139_MD5, image $IMG @ $FORK_SHA)"

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
# VERIFIED r427 (the attempt-1 record): a stop whose host lines a
# quoting defect swallowed left W14 serving port 8000 -- the arc server
# died on "Address already in use" and every face measured W14's
# engine. The stop is a GATE: the leg STOPS unless radiance-test is
# gone AND host port 8000 has no listener (the EXIT trap restores W14).
docker stop radiance-test >/dev/null 2>&1
if docker ps --format '{{.Names}}' | grep -qx radiance-test; then
  echo "R433_W14_STOP: FAIL (radiance-test still running after docker stop -- never boot the arc server beside the port owner; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
command -v ss >/dev/null 2>&1 \
  || { echo "R433_W14_STOP: FAIL (ss absent -- the host port gate cannot read; never boot blind; the leg STOPS HERE, the trap restores W14)"; exit 1; }
if ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]'; then
  echo "R433_W14_STOP: FAIL (host port 8000 still has a listener after the W14 stop -- an unknown server owns the port; never boot beside it; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
echo "R433_W14_STOPPED $(date -u +%H:%M:%SZ) (verified: no radiance-test process, host port 8000 unbound)"

# ---- boot: the ctrl posture VERBATIM (the certified defaults) ----
{ echo "leg=r433 image=$IMG served=$SERVED cell=qwen3.8-kvfp8-x-lmc"; \
  echo "env=[ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=$SERVED ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1] (NO ARC_KVDTYPE -- serve default fp8_e4m3; NO ARC_LMC -- default ON; NO ARC_MXKV_NATIVE)"; } > "$D/leg_env.txt"
echo "=== [r433] boot $(date +%H:%M:%S) (the ctrl posture: fp8 KV + LMC default-ON) ==="
nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME \
  ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=$SERVED ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1 \
  bash $R/serve_arc_b70.sh > "$D/boot.txt" 2>&1 &
if ! boot_wait r433; then
  echo "R433_BOOT: FAIL (no health -- read $D/boot.txt; the boot census below banks the tail)"
  docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || true
  docker exec $CNAME tail -40 /root/serve_full.log 2>/dev/null
  GATE_FAIL=$((GATE_FAIL+1)); khealth "$D" "$GATE_K0" r433
  echo "R433_KVFP8_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL boot=FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 1
fi
echo "R433_BOOT_OK (health-200) $(date -u +%H:%M:%SZ)"
# the posture boot-line gates (the r301 ctrl banked forms): the serve
# build's own census must show the certified qwen fp8 lane semantics --
# quant=fp8 + fp8=1 on the launch line, kvdtype=fp8_e4m3 on the knobs
# line, family=qwen on the skin line.
grep -q "ARC_SERVE_LAUNCHED .*served=$SERVED .*quant=fp8 .*fp8=1" "$D/boot.txt" \
  || { echo "R433_LAUNCHLINE: FAIL (no ARC_SERVE_LAUNCHED quant=fp8 fp8=1 line -- read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS .*kvdtype=fp8_e4m3" "$D/boot.txt" \
  || { echo "R433_KVDTYPE_KNOB: FAIL (the knobs line lacks kvdtype=fp8_e4m3 -- read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen" "$D/boot.txt" \
  || { echo "R433_SKIN: FAIL (the skin law: family=qwen REQUIRED on every qwen boot)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "NOTE: ARC_LMC" "$D/boot.txt" \
  && { echo "R433_LMC_NOTE: FAIL (an LMC NOTE line on a NON-MX lane -- the default-ON posture prints no note; read $D/boot.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
# r427: THE IDENTITY GATE IS A HARD STOP -- the responder on host port
# 8000 must be THIS leg's identity AND this leg's own live EngineCore;
# anything else stops the leg (the EXIT trap restores W14).
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED" \
   && docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
  echo "R433_IDENTITY_OK (the responder on host port 8000 is $CNAME's own live EngineCore at the identity $SERVED)"
else
  echo "R433_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's own live EngineCore at the identity $SERVED -- ANOTHER SERVER OWNS THE PORT or the engine died; every face would measure the wrong engine; the leg STOPS HERE, the trap restores W14; read $D/boot.txt)"; exit 1
fi

# ---- the boot census (the r301 marker set, the fp8-KV forms) ----
sleep 5
{
  echo "lmcache_lines=$(gcount 'LMCacheConnector')"
  echo "gate_on_lines=$(gcount 'ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3')"
  echo "interop_live_lines=$(gcount 'gate=interop-live')"
  echo "mx_backend_lines=$(gcount 'Using MX KV attention backend')"
  echo "native_lines=$(gcount 'MXKV native call')"
  echo "tracebacks=$(gcount 'Traceback (most recent call last)')"
  docker exec $CNAME grep -E "GPU KV cache size|Maximum concurrency" /root/serve_full.log 2>/dev/null | head -4
} > "$D/markers.txt"
cat "$D/markers.txt"
grep -Eq "lmcache_lines=[1-9][0-9]*" "$D/markers.txt" \
  || { echo "R433_POSTURE: FAIL (LMCacheConnector not engaged -- the LMC seat is dead at boot)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -Eq "gate_on_lines=[1-9][0-9]*" "$D/markers.txt" \
  || { echo "R433_POSTURE: FAIL (no ARC_LMC_MX_POSTURE gate=on kv_dtype=fp8_e4m3 line -- the boot-posture census reds; the ctrl leg banked this exact form)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "mx_backend_lines=0" "$D/markers.txt" \
  || { echo "R433_MX_BACKEND: FAIL (the MX backend engaged on a NON-MX lane -- wrong posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "tracebacks=0" "$D/markers.txt" \
  || { echo "R433_BOOT_TRACEBACKS: FAIL (tracebacks at boot)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the kvshape oracle (the ctrl-proven standard geometry) ----
docker exec $CNAME grep -im1 "kv shape" /root/serve_full.log > "$D/kvshape_line.txt" 2>/dev/null || true
cat "$D/kvshape_line.txt" 2>/dev/null
if grep -q "(17, 2, 832, 2, 256)" "$D/kvshape_line.txt" 2>/dev/null; then
  echo "R433_KVSHAPE_OK (the ctrl-proven standard geometry at fp8_e4m3)"
elif grep -q "(17, 2, 1600, 1, 272)" "$D/kvshape_line.txt" 2>/dev/null; then
  echo "R433_KVSHAPE: FAIL (the mxfp4 PACKED-ROW geometry on the fp8_e4m3 lane -- wrong posture; the ctrl leg banked (17, 2, 832, 2, 256))"; GATE_FAIL=$((GATE_FAIL+1))
elif [ -s "$D/kvshape_line.txt" ]; then
  echo "R433_KVSHAPE: FAIL (unexpected form -- read $D/kvshape_line.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R433_KVSHAPE: FAIL (no adapter kv shape line -- the LMC adapter never initialized)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- warmup + the text battery + the decode battery ----
curl -s -m 120 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED\",\"prompt\":\"warmup\",\"max_tokens\":16,\"temperature\":0}" > /dev/null
sleep 3
text_battery "$D" "$SERVED"
python3 $R/r113_battery.py decode "$SERVED" > "$D/battery.txt" 2>&1 || echo "BATTERY_NONZERO_EXIT r433"
tail -6 "$D/battery.txt"
grep -q "DECODE_BATTERY_DONE" "$D/battery.txt" \
  || { echo "R433_DECODE_BATTERY: FAIL (no DECODE_BATTERY_DONE -- read $D/battery.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- G2: the p139 clean face through the LMC lane ----
docker cp $R/p139_conc.py $CNAME:/root/p139_conc.py >/dev/null 2>&1
docker exec $CNAME rm -f /root/p139_conc_r433.json
docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py 8192 64 1 r433 "$SERVED" 0.0
i=0
while [ $i -lt 90 ]; do
  docker exec $CNAME test -f /root/p139_conc_r433.json 2>/dev/null && break
  if ! docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then echo "R433_G2_ENGINE_DEAD"; break; fi
  sleep 5; i=$((i+1))
done
docker cp $CNAME:/root/p139_conc_r433.json "$D/" >/dev/null 2>&1 || true
NA=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_ok'])" "$D/p139_conc_r433.json" 2>/dev/null || echo 0)
if [ "${NA:-0}" -ge 1 ]; then
  echo "R433_G2_CLEAN_FACE_OK n_ok=$NA"
else
  echo "R433_G2_FAIL n_ok=${NA:-?} (see $D/p139_conc_r433.json)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- G3: THE WARM/COLD RETRIEVAL FACE (the r301 lmc lane's byte-exact
# A/A re-hit -- the face the ctrl leg never ran; THE cell this leg
# exists to validate) ----
PROMPT_JSON="$D/aaprompt.json"
python3 - "$PROMPT_JSON" << 'PYEOF'
import json, sys
# a long deterministic prompt (~30K chars / several 1600-token chunks):
# the store path banks full chunks, the re-hit retrieves them above
# min_retrieve_tokens=1024; same bytes both passes, greedy temp 0.
# (identical bytes to the r249 aaprompt -- the G1 chunk-count geometry
# 17 depends on them.)
words = ["alpha","beta","gamma","delta","epsilon","zeta","eta","theta"]
prompt = " ".join(f"({i}) the {words[i % len(words)]} sequence continues {i} * {i+1};" for i in range(700))
json.dump({"model": "qwen3.8-27b-fp8", "prompt": prompt,
           "max_tokens": 64, "temperature": 0, "ignore_eos": True}, open(sys.argv[1], "w"))
PYEOF
docker cp $PROMPT_JSON $CNAME:/root/aaprompt.json >/dev/null 2>&1
T1=$(curl -s -m 600 -o "$D/aa1.json" -w '%{time_total}' http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' -d @"$PROMPT_JSON")
# RET_BASE: retrieval-line count AFTER pass 1 (stores only) -- the
# delta vs post-pass-2 is the hit
RET_BASE=$(gcount "etriev")
sleep 10
T2=$(curl -s -m 600 -o "$D/aa2.json" -w '%{time_total}' http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' -d @"$PROMPT_JSON")
sleep 2
RET2=$(gcount "etriev")
X1=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['choices'][0]['text'])" "$D/aa1.json" 2>/dev/null || echo AA1_EMPTY)
X2=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['choices'][0]['text'])" "$D/aa2.json" 2>/dev/null || echo AA2_EMPTY)
echo "$X1" > "$D/aa1.text"; echo "$X2" > "$D/aa2.text"
echo "t1=$T1 t2=$T2 retrieve_before=$RET_BASE retrieve_after=$RET2" | tee "$D/aa_times.txt"
DELTA=$(( ${RET2:-0} - ${RET_BASE:-0} ))
SPEEDUP=$(python3 -c "print(1 if float('${T2:-999}') < 0.5 * float('${T1:-1}') else 0)" 2>/dev/null || echo 0)
if [ "$X1" = "$X2" ] && [ "$X1" != "AA1_EMPTY" ]; then
  if [ "$DELTA" -gt 0 ]; then
    echo "R433_G3_REHIT_AA_OK retrieve_delta=$DELTA texts_byte_equal=yes t1=$T1 t2=$T2"
  elif [ "$SPEEDUP" = "1" ]; then
    echo "R433_G3_REHIT_AA_OK_QUIETLOG (texts equal + wall ${T2}s < 50% of ${T1}s = functional hit)"
  else
    echo "R433_G3_FAIL_NO_HIT_PROOF retrieve_delta=$DELTA t1=$T1 t2=$T2 (the warm/cold face never fired a hit -- THE seat this leg validates)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
elif [ "$DELTA" -gt 0 ]; then
  echo "R433_G3_FAIL_TEXT_DRIFT (retrieved but generations differ -- corrupt restore)"
  GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R433_G3_FAIL texts_differ_no_retrieve (t1=$T1 t2=$T2 delta=$DELTA)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- G4: the r240b death sequence (c32768: n1 -> rehit -> n2 -> n4) ----
G4="G4_OK"
RUN=0
for spec in "1 r433_n1" "1 r433_n1" "2 r433_n2" "4 r433_n4"; do
  set -- $spec; NN=$1; TAG=$2; RUN=$((RUN+1))
  docker exec $CNAME rm -f /root/p139_conc_$TAG.json
  docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py 32768 600 $NN $TAG "$SERVED" 0.0
  i=0; DONE=0
  while [ $i -lt 170 ]; do
    if docker exec $CNAME test -f /root/p139_conc_$TAG.json 2>/dev/null; then DONE=1; break; fi
    if ! docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
      echo "R433_G4_ENGINE_DEAD tag=$TAG poll=$i"; DONE=0; break
    fi
    sleep 5; i=$((i+1))
  done
  docker cp $CNAME:/root/p139_conc_$TAG.json "$D/p139_conc_${TAG}_run${RUN}.json" >/dev/null 2>&1 || true
  if [ "$DONE" = "1" ]; then
    NOK=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_ok'])" "$D/p139_conc_${TAG}_run${RUN}.json" 2>/dev/null || echo 0)
    if [ "${NOK:-0}" -ge "$NN" ]; then
      echo "G4 cell $TAG run$RUN n_ok=$NOK OK"
    else
      echo "G4 cell $TAG run$RUN PARTIAL n_ok=${NOK:-?}/$NN"
      G4="G4_FAIL_partial"
    fi
  else
    echo "G4 cell $TAG run$RUN HUNG (no JSON in $((170*5))s)"
    G4="G4_FAIL_hung_${TAG}_run${RUN}"
    break
  fi
done
TO=$(gcount "TimeoutError")
DL=$(gcount "UR_RESULT_ERROR_DEVICE_LOST")
if [ "$G4" = "G4_OK" ] && [ "${TO:-0}" = "0" ] && [ "${DL:-0}" = "0" ]; then
  echo "R433_G4_DEATH_SEQUENCE_CLEAN (no wedge, no device-lost, no watchdog)"
else
  echo "R433_G4_FAIL ($G4 timeouts=$TO device_lost=$DL)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- G5: clean transfers + the POST census + posture.txt ----
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || echo "serve.log MISSING r433"
TB=$(gcount "Traceback (most recent call last)")
LE=$(gcount "LMCache ERROR")
if [ "${TB:-0}" = "0" ] && [ "${LE:-0}" = "0" ]; then
  echo "R433_G5_CLEAN_TRANSFERS_OK (zero tracebacks, zero LMCache ERROR lines)"
else
  echo "R433_G5_FAIL tracebacks=$TB lmc_error_lines=$LE (transfer-path exceptions -- see $D/serve.log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
{
  echo "store_lines=$(gcount 'Stored')"
  echo "retrieve_lines=$(gcount 'etriev')"
  echo "lmc_error_lines=$(gcount 'LMCache ERROR')"
  echo "gate_on_lines_post=$(gcount 'ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3')"
  echo "interop_live_lines_post=$(gcount 'gate=interop-live')"
  echo "tracebacks_post=$(gcount 'Traceback (most recent call last)')"
  echo "mx_backend_lines_post=$(gcount 'Using MX KV attention backend')"
} > "$D/posture.txt"
cat "$D/posture.txt"
# the POST census laws (the gate census re-counted AFTER the suite --
# the boot-time snapshot predates every ride): the gate=on form must
# hold at BOTH workers (the ctrl banked 3 lines: 2 workers + EngineCore)
# and the interop-live form (mxfp4-only) must NEVER fire on this lane.
grep -Eq "gate_on_lines_post=([2-9]|1[0-9]+)" "$D/posture.txt" \
  || { echo "R433_POST_GATE_ON: FAIL (fewer than 2 gate=on lines post-suite -- the posture did not hold through the faces)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "interop_live_lines_post=0" "$D/posture.txt" \
  || { echo "R433_POST_INTEROP_LIVE: FAIL (the mxfp4 packed-row interop-live form fired on the fp8_e4m3 lane -- wrong posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "tracebacks_post=0" "$D/posture.txt" \
  || { echo "R433_POST_TRACEBACKS: FAIL (tracebacks in the post-suite log)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "store_lines=[1-9][0-9]*" "$D/posture.txt" 2>/dev/null \
  || { echo "R433_STORES: FAIL (zero Stored lines -- the LMC store path never fired; the G3 face stores chunks)"; GATE_FAIL=$((GATE_FAIL+1)); }
curl -s -m 10 http://127.0.0.1:8000/metrics > "$D/metrics.txt" || true

# ---- teardown + the kernel census + the verdict ----
docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
sleep 8
docker rm -f $CNAME >/dev/null 2>&1
verify_removed || { GATE_FAIL=$((GATE_FAIL+1)); echo "R433_TEARDOWN: FAIL (stale container $CNAME)"; }
sleep 22
khealth "$D" "$GATE_K0" r433
echo "=== [r433] faces complete $(date -u +%Y-%m-%dT%H:%M:%SZ) -- the EXIT trap restores W14 ==="
if [ "$GATE_FAIL" = "0" ]; then
  echo "R433_KVFP8_LMC_VERDICT GREEN GATE_FAIL=0 lmcache=$(grep -o 'lmcache_lines=[0-9]*' "$D/markers.txt" | head -1) gate_on_post=$(grep -o 'gate_on_lines_post=[0-9]*' "$D/posture.txt") stores=$(grep -o 'store_lines=[0-9]*' "$D/posture.txt" | head -1) retrieves=$(grep -o 'retrieve_lines=[0-9]*' "$D/posture.txt" | head -1) $(cat "$D/aa_times.txt") kvshape=17_2_832_2_256 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R433_NEXT: the W14 CLEAN restore (the EXIT trap), then the bank tarball + md5 both sides in SEPARATE ssh calls, then r434 (the gemma fp8-both x LMC leg)"
else
  echo "R433_KVFP8_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL (read the R433_* FAIL lines above + $D/markers.txt + $D/posture.txt + $D/serve.log) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi
