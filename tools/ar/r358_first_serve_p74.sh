#!/bin/bash
# r358_first_serve_p74.sh -- the P7.4 FIRST SERVE of Qwen4-35B-A3B on the
# p74 candidate image (vllm-arc:v0.30.0-b70-p74, the r357 build on the
# r356 content commit 361c810c). The P7 phase set: P7.0 analysis (r353)
# -> P7.1 reference extraction (r354) -> P7.2 radiance port (r355) ->
# P7.3 qwen4_moe wiring (r356) -> P7.4 build (r357, DONE) + THIS leg.
#
# WHAT THIS LEG PROVES (the r356 VERDICT's designed boundary): the lazy
# registration paths resolve against OUR REAL INSTALL (not the harness
# importlib forms) and resolve_model_cls runs against a real ModelConfig:
# the boot itself is the gate -- a broken lazy path, a broken config
# adapter, or a weights-load failure all die boot-loud. Then the first
# real generations on the raw completions face (template-less, the r358
# skin-law symmetry: UNSET template = checkpoint-native, UNSET parsers =
# both flags omitted -- the chat/template surface is its own later
# increment; the checkpoint ships its own template at
# tokenizer-compat/chat_template.jinja).
#
# R358B (the PLE-pager enablement, 2026-12-05): the FIRST dense boot died
# boot-loud at the weights loader -- ValueError 'no module or parameter
# named ngram_embedding.weight_scale' -- because the checkpoint ships
# the 20.5 GB n-gram table as 128 fp8 shards + a BF16 per-tensor scale
# and the core's dense PLEVocabParallelEmbedding allocates `weight`
# only (the dense path could never hold the table on 32 GB B70s anyway:
# the port's own design serves it from the staged int6 store). The
# re-leg runs the PAGED posture: ARC_PLE_NVME=/pleoffload_q4a3b (staged
# by tools/ar/r358b_stage_ple_qwen4.py, R358B_STAGE_OK + the
# random-2000 re-read content gate; sizes 15,360,344,064 B int6 +
# 1,280,028,672 B scales, exact) -> mounted read-only at the fixed
# in-container /pleoffload + VLLM_PLE_NVME_DIR exported (the
# ple_layer.py pager + PleScalesFile; cache_gb 8 default). The boot's
# ngram_embedding.* tensors are consumed without allocation (paged
# mode); the pager serves lookups through the host LRU tier.
#
# POSTURE (the uniform boot interface, defaults = certified posture
# unless a leg needs otherwise):
#   ARC_TEXTONLY=1  --language-model-only, the pinned core's NATIVE
#                  text-only mode (the recipe's own "enable Text only
#                  to skip the vision encoder"): the vision tower builds
#                  as StageMissingLayer and no ViT weights load. The
#                  unused-weights warning listing the vision weights is
#                  the POSITIVE evidence of the skip (banked, no gate).
#   ARC_PLE_NVME=/pleoffload_q4a3b  the staged int6 PLE store (the
#                  r358b paged posture -- see the R358B block above;
#                  the leg PREFLIGHT gates the store's existence and
#                  exact sizes before anything boots).
#   ARC_SPEC=0    MTP off -- MTP is P7.7 (the mtp block ships in the
#                  checkpoint: hybrid full_attention, 1 layer).
#   ARC_GRAPH=0   eager first, the radiance first-serve precedent
#                  (RADIANCE_PORT.md v13f) -- graphs later.
#   ARC_LMC=0     the LMCache lane is NOT part of the first serve (the
#                  connector interop with the qwen4 MoE KV geometry is
#                  unmeasured; explicit 0 because the script default
#                  is 1).
#   ARC_KVDTYPE unset -> fp8_e4m3 (the fp8-first r353/GB10 precedent;
#                  nvfp4-by-measurement is P7.6).
#   ARC_QUANT default fp8 == the checkpoint's own quantization_config
#                  (quant_method fp8, per-tensor; verified on the rig
#                  2026-12-05: config md5 e60c338b9d205870348ee0a3f09a2c6d,
#                  byte-identical to the released config.json the r357
#                  in-image assert parsed).
#   IEXP_* unset -- the qwen4 tree's own defaults: IEXP_EXPERT_OFFLOAD
#                  OFF (experts resident at TP2), IEXP_W8I_PLE_PREFETCH
#                  ON (the W8j step-start PLE staging; rig RAM 379G/279G
#                  available vs the 20.5G n-gram table posture).
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000 -- W14-owns-port-8000 law: gate health on /v1/models
# IDENTITY, never /health alone); the EXIT trap restores W14 via the
# CLEAN recipe (r262_w14_restore.sh: restart -> lock-only dir cleanup ->
# GPU-free wait -> serve -> health + ONE REAL generation; never stop a
# restore boot inside its first ~3 min -- stale-baton law). Foreign
# containers (radiance-test, vxk-arc3-builder, litellm-proxy) are
# never killed -- radiance-test is STOPPED (docker stop, graceful) and
# RESTORED by the trap.
#
# Gates (GATE_FAIL is a count; LEG_VERDICT GREEN = zero):
#   R358_MANIFEST_OK     p74_fork_sha=361c810c + built_by=r357
#   R358_SERVESCRIPT_OK  the rig's serve_arc_b70.sh = the r358b build
#                        1524d5557243472a9d34fe468b56da2e (the skin-law
#                        symmetry + ARC_TEXTONLY + ARC_PLE_NVME knobs)
#   R358_PLE_STORE_OK    the staged int6 store exists at exact sizes
#                        (preflight refuse -- run the r358b staging first)
#   R358_PLE_MOUNT/ENV   the container created WITH the /pleoffload
#                        mount + VLLM_PLE_NVME_DIR=/pleoffload exported
#   R358_SKIN_OK         boot.txt shows family=qwen4 tmpl=<native>
#                        rp=<none> tp=<none> + ARC_SERVE_P7 textonly=1
#   R358_BOOT_OK         health-200 + EngineCore alive + tracebacks=0
#   R358_IDENTITY_OK     /v1/models carries the served name (the
#                        port-8000 corpse law)
#   R358_TEXT_OK         3x PROMPT_OK + LP_NAN 0 + LP_N>=1 + no
#                        traceback (the r149/r271 battery form, abs mode)
#   R358_PARIS_OK        the temp-0 capital probe answers Paris (the
#                        qwen absolute form; a raw-face miss is banked
#                        RED and steers the chat/template increment)
#   R358_KHEALTH_OK      zero kernel-fault dmesg lines at/after the
#                        leg mark (the r264 form)
#   R358_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK or
#                        ALREADY_HEALTHY
# Banked evidence (no gate, the record): the arch string in serve.log,
# the unused-vision-weights warning (the text-only skip proof), the
# IEXP_* env census (expect ZERO lines = defaults), RAM before/after,
# the full serve.log docker-cp'd to the bank dir.
#
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   scp tools/ar/r358_first_serve_p74.sh rig:/root/build/
#   ssh rig: md5sum /root/build/r358_first_serve_p74.sh   # verify
#   ssh rig: mkdir -p /root/build/p74_r358_firstserve
#   ssh rig: nohup setsid bash /root/build/r358_first_serve_p74.sh \
#     > /root/build/p74_r358_firstserve/leg.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74
CNAME=arc-p74
MODEL=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
D=$R/p74_r358_firstserve
GATE_FAIL=0
SERVE_MD5=1524d5557243472a9d34fe468b56da2e   # the r358b PLE-pager build
PLE_DIR=/pleoffload_q4a3b
mkdir -p "$D"

# ---- the r301 canonical forms (kernel health, W14 restore, boot wait,
# the text battery) ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {  # $1 = bank dir $2 = kernel mark $3 = label
  local T0=$2 N=""
  dmesg 2>/dev/null | awk -v t0="$T0" \
    '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
    | grep -E 'Engine reset|exec queue reset|devcoredump|GPU HANG|[Dd]evice lost' \
    > "$1/kernel_faults.txt" || true
  N=$(wc -l < "$1/kernel_faults.txt")
  echo "kernel_fault_lines=$N" >> "$1/markers.txt" 2>/dev/null || true
  echo "KHEALTH: $3 kernel_fault_lines=$N (label $3)"
  [ "$N" = "0" ]
}

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  # the clean recipe (r264/r262): restart, delete the lock-only JIT dirs,
  # GPU-free wait, serve, health + ONE REAL generation. r262 blocks until
  # healthy or FAIL -- never stop it inside its first ~3 min.
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $D/w14_restore.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $D/w14_restore.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$D/w14_restore.log"
}
trap w14_restore EXIT

gcount() {
  local c
  c=$(docker exec $CNAME grep -c "$1" /root/serve_full.log 2>/dev/null)
  echo "${c:-0}" | head -1
}

boot_wait() {  # $1 = label; 210 polls x 10s = 35 min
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

text_battery() {  # $1 = leg dir $2 = served model -- the r149 3-prompt
  # temp-0 battery, completions face, abs mode: every request rides
  # logprobs=1 (the r271 law) and the battery gates LP_NAN==0 + LP_N>=1
  # per prompt + 3x PROMPT_OK + no traceback + P1 Paris.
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
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs -- the r268c corruption class) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs -- vacuous logprob gate) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Traceback" "$CD/probe.out" && { echo "TEXT_BATTERY: FAIL (traceback) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  sha256sum "$CD/probe.out" > "$CD/probe.sha256"
}

# ---- preflight ----
echo "R358_FIRSTSERVE_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG model=$MODEL served=$SERVED bank=$D"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74_fork_sha=361c810c" \
  || { echo "R358_MANIFEST_STALE (no p74_fork_sha=361c810c)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74_built_by=r357" \
  || { echo "R358_NOT_THE_R357_BUILD"; exit 1; }
echo "R358_MANIFEST_OK (p74 @ 361c810c, r357 build)"

RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R358_SERVESCRIPT_REFUSED (rig=$RM want=$SERVE_MD5 -- the r358b skin-law + TEXTONLY + PLE-pager build)"; exit 1; }
echo "R358_SERVESCRIPT_OK ($SERVE_MD5)"

# ---- the staged PLE store (the r358b paged posture): refuse a missing
# or wrong-sized store BEFORE anything boots -- a truncated table would
# surface as short-page reads mid-serve, boot-loud is cheaper here. ----
PT=$(stat -c %s "$PLE_DIR/ple_ngram.int6" 2>/dev/null || echo -n)
[ "$PT" = "15360344064" ] \
  || { echo "R358_PLE_STORE_REFUSED (int6 size '${PT:-absent}' != 15360344064 -- run the r358b staging first)"; exit 1; }
PS=$(stat -c %s "$PLE_DIR/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$PS" = "1280028672" ] \
  || { echo "R358_PLE_STORE_REFUSED (scales size '${PS:-absent}' != 1280028672)"; exit 1; }
echo "R358_PLE_STORE_OK ($PLE_DIR: int6 $PT B + scales $PS B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R358_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R358_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ---- the serve launch (the uniform boot interface; the launch echoes
# land in boot.txt -- the SKIN + P7 lines are GATES, the posture record) ----
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODEL ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=0 ARC_GRAPH=0 ARC_LMC=0 \
    ARC_PLE_NVME=$PLE_DIR \
    bash $R/serve_arc_b70.sh > "$D/boot.txt" 2>&1
grep -q "ARC_CONTAINER_FRESH .*ple=$PLE_DIR" "$D/boot.txt" \
  || { echo "R358_PLE_MOUNT: FAIL (the container was not created with the $PLE_DIR mount)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=qwen4 tmpl=<native> rp=<none> tp=<none>" "$D/boot.txt" \
  || { echo "R358_SKIN: FAIL (the resolved skin is not the qwen4 checkpoint-native posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1" "$D/boot.txt" \
  || { echo "R358_SKIN: FAIL (ARC_SERVE_P7 textonly=1 missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/boot.txt" \
  || { echo "R358_LAUNCH: FAIL (no launch echo -- serve script died pre-launch)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/boot.txt" \
  && { echo "R358_SKIN: FAIL (a skin guard fired on the lawful posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_SKIN family=qwen4" "$D/boot.txt"; then echo "R358_SKIN_OK"; else echo "R358_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); fi

# ---- boot wait ----
if boot_wait "firstserve"; then
  echo "R358_BOOT_OK (health-200) $(date -u +%H:%M:%SZ)"
else
  echo "R358_BOOT: FAIL $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- identity (the port-8000 corpse law: /v1/models, not /health) ----
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R358_IDENTITY_OK ($SERVED)"
else
  echo "R358_IDENTITY: FAIL (no served name on /v1/models)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- the IEXP_* census (expect ZERO lines: the tree's own defaults)
# + the VLLM_PLE_* census (expect EXACTLY 1: VLLM_PLE_NVME_DIR=/pleoffload,
# the r358b paged posture; the pager's other knobs ride the port defaults) ----
docker exec $CNAME bash -c 'env | grep -c "^IEXP_"' > "$D/iexp_env_count.txt" 2>/dev/null || true
echo "IEXP_ENV_LINES=$(cat "$D/iexp_env_count.txt" 2>/dev/null || echo NA) (expect 0 -- defaults apply)"
docker exec $CNAME bash -c 'env | grep "^VLLM_PLE_"' > "$D/ple_env.txt" 2>/dev/null || true
PLEN=$(grep -c "VLLM_PLE_NVME_DIR=/pleoffload" "$D/ple_env.txt" 2>/dev/null || true)
[ "${PLEN:-0}" = "1" ] \
  || { echo "R358_PLE_ENV: FAIL (the pager env is not the single expected VLLM_PLE_NVME_DIR line)"; GATE_FAIL=$((GATE_FAIL+1)); }
cat "$D/ple_env.txt"

# ---- the first real generations ----
text_battery "$D" "$SERVED"

# ---- banked wiring evidence (no gate -- boot-loud is the wiring gate) ----
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== wiring evidence greps (bank, no gate) ==" | tee -a "$D/wiring_evidence.txt"
grep -m3 -n "Qwen4MoeForConditionalGeneration" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "arch_string_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n "language_model_only" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "language_model_only_line_absent" >> "$D/wiring_evidence.txt"
grep -m4 -n -i "vision_tower" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "vision_tower_lines_absent" >> "$D/wiring_evidence.txt"
grep -m2 -n -i "not used\|unused" "$D/serve.log" >> "$D/wiring_evidence.txt" 2>/dev/null || echo "unused_weights_warning_absent" >> "$D/wiring_evidence.txt"
cat "$D/wiring_evidence.txt"
free -g > "$D/ram_after.txt" 2>/dev/null || true

TB=$(gcount "Traceback (most recent call last)")
[ "${TB:-0}" = "0" ] || { echo "R358_TRACEBACK: FAIL ($TB in serve.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- kernel health ----
if khealth "$D" "$KM" "firstserve"; then
  echo "R358_KHEALTH_OK"
else
  echo "R358_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R358_FIRSTSERVE_VERDICT GREEN GATE_FAIL=0 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R358_NEXT: the close-out (pull, redaction pass, bank, freeze chain, PR) -- then P7.5 (the PLE host-offload leg)"
else
  echo "R358_FIRSTSERVE_VERDICT RED GATE_FAIL=$GATE_FAIL $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R358_NEXT: read $D/serve.log + $D/boot.txt, fix boot-loud, re-leg"
fi
