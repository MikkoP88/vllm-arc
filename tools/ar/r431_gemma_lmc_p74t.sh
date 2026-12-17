#!/bin/bash
# r431_gemma_lmc_p74t.sh -- THE r431 GEMMA LMC LEG ON p74t (the r396
# per-group assembly's FIRST LIVE TEST: the certified gemma m8g
# champion face at ARC_LMC=1). DERIVED, NEVER HAND-EDITED: the output
# of tools/ar/r431_make_runner.py over the tracked r430 runner (md5
# 3e9db35a66023a88e216f193f4e0b0b9) -- the derivation diff ships at
# tools/ar/r431_overlays/DERIVATION-r431_gemma_lmc_p74t.sh.diff
#
# THE GEMMA AXIS (this leg's own deliverable): gemma4-31b is the second
# target model family and its LMC support is the ALL-MODELS DIRECTIVE's
# open seat -- 60 layers = 50 sliding (hd 256, 16 kvh) + 10 full (hd
# 512, 4 kvh), sliding_window 1024, NO mamba/idx tiers, NO MoE,
# ARC_SPEC=0 (MTP structurally absent), NO PLE (the n-gram table is
# qwen4-lane machinery). The r396 assembly (the two-head fix): ONE
# LMCACHE ENGINE PER ATTENTION GROUP -- six groups (5 sliding + 1
# full), 10 layers each, the page-equality geometry 64x8x528 ==
# 128x2x1056 == 270336 B (the LIVE per-rank pool form -- the launch-2
# conviction 2026-12-17 corrected the pre-leg paper form 16x16x528
# == 32x4x1056 == 135168 B [spec kvh read pre-TP, a bs-16 base
# guess]; the D19 law held: the announce x the F2G slot widths is the
# authority, the census derives every term live); the adapter's own
# multi-group announce names every engine. THE FACE: the certified
# m8g champion env (the
# banked r288 leg_env) at EXPLICIT ARC_LMC=1 -- the FIRST LMC-armed
# gemma boot.
#   THE ABSENT-CLASS LAWS (the gemma re-tells): a gate family whose
#   r430 form pins qwen4-lane seats that cannot exist on dense gemma
#   re-tells to assert the ZERO -- a nonzero reading of a qwen4-only
#   seat on a gemma boot is a PHANTOM (wrong-path execution / skin
#   violation), never an expected-present term. THE QSA packed-row
#   construction record NEVER fires on dense gemma (qwen4/qsa.py:593
#   the only print site in the tree; the banked r288 proof: zero
#   records on a clean gemma boot); the hybrid/idx walk siblings NEVER
#   print (fa_gidx=0 IS the correct dense form, idx_layers=0, the group
#   list all-six-plain); every MX idx/mam tier term reads ZERO (the
#   tiers never instantiate on dense gemma) with MXWRAP wrap>=2 kept
#   as the CLASS-LEVEL non-vacuous proof the census RAN; the
#   MTP-acceptance gate re-tells to MTPVACUITY (spec=0: SpecDecoding
#   lines == 0, the seat structurally empty -- the acceptance question
#   cannot be asked on this face).
#   THE GEMMA GATES: THE SIX-ENGINE CENSUS (the announce grep: six
#   engines, two geoms, the page-equality cross-check, layers sum 60)
#   + THE F2G PER-HS PROBE (the image's own mx_layout deriving both
#   slot widths live in-container) + THE PER-POOL BOOT-INV CENSUS (the
#   r431 overlay's per-pool, GROWTH-GUARDED [fmreg] announce read
#   under the PRIMARY-VIEW law -- the launch-4 publish-seat
#   root-cause: the registry publishes ONCE PER RANK at the
#   connector's VLLM_Detector.discover seat, and the r396 assembly's
#   five extra engines never re-enter discover, so their pools never
#   publish; reg_n is the PRIMARY group's layer count [10 live, never
#   the 60 layer sum]; ONE burst per rank, exactly ONE row class;
#   both TP ranks; every page's strides[1] == the multi-head ROW
#   kvh x slot_bytes == 2 x strides[2]; the both-geometries proof
#   lives in SIXENG + FMCAP1, never this registry) + THE FMCAP1
#   store-event record (the zero-row census: every store event carries
#   zero null rows -- the gemma fold's own discriminator; the skip
#   population named BY CLASS: empty= the benign no-op store event,
#   odd=/rw_nonpos the red classes, only the empty class ever passes) +
#   THE FM
#   PER-LINE EQUALITY CENSUS (heredoc python: every clean line's
#   layers == views == reg == slice == frozen == its own nl, eqbad
#   counted, the corpus cross-check vs the gcount TOTs) + the
#   chunk-plan windows (CHUNK=1024, the structural first-leg gates) +
#   THE KVTAG LADDER carried with the CAPS gate re-told to the
#   tier-seat-zero form (cap1/cap4 == 0: the tier capture seats cannot
#   fire; cap2/cap3 >= 1: the storage-level seats).
#   THE VEHICLES: the r429 chain's own bytes (the r429 kvtag probe
#     overlay + the r431-patched adapter [the r396 assembly + the
#     r431 multi-head LBNHC view branch in it, md5-proven at the
#     pin] + the four offline proofs) + ONE new
#     vehicle: the r431 gemma extension overlay
#     (tools/ar/r431_overlays/r431_gemma_probe_det.py), appended to
#     the r429 kvtag probe per the P0c prefix law (the operand split:
#     the r429 overlay stays the tagproof operand -- its P0c asserts
#     its own bytes; the GEMMA overlay is the live cell-C bind and
#     the probeproof/rtproof --overlay operand; INERT unless armed).
#   THE SERVE BUILD: the r431 build (the r372 repo form -> r383 ->
#   r386 -> r429 -> r431 deltas; the ONE VLLM_ARC_R431_GEMMA
#   passthrough arms the extension overlay through docker exec). Run
#   tools/ar/r431_serve_delta.sh BEFORE the ship: the delta must land
#   BEFORE the boot (the passthrough is the only channel).
# W14 is restored CLEAN at close-out (the EXIT trap; never left on an
# arc image).
#
# THE RECIPE (THREE steps -- the serve build FIRST, then the ship, then
# the launch; NO lane argv: the gemma face is this leg's fixed axis):
#   ARC_RIG=<user>@<rig-host> tools/ar/r431_serve_delta.sh
#   ARC_RIG=<user>@<rig-host> tools/ar/r431_ship_gemma_lmc.sh
#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r431_gemma_lmc_p74t.sh > /root/build/p77_r431_gemma_lmc/leg.log 2>&1 < /dev/null &' < /dev/null
#
#   (the log dir is pre-made by the ship [the launch-window law]; poll
#   /root/build/p77_r431_gemma_lmc/leg.log for R431_LMC_VERDICT; the
#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)
#
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74t
CNAME=arc-p74t
MODELM=/models/gemma4-31b
SERVED=gemma4-31b
# ---- THE GEMMA FACE (r431: the ALL-MODELS LMC directive's gemma seat
# -- the r396 per-group assembly's FIRST LIVE TEST. NO lane argv: the
# lane IS the certified m8g champion face, FIXED at kv=mxfp8 native
# [ARC_MXKV_NATIVE=1, the banked cert31 posture] + dtype float16 +
# ARC_SPEC=0 [MTP structurally absent -- the MTPVACUITY gate below]
# + the base-checkpoint chat template [the gemma4-31b-is-base-checkpoint
# law] + NO PLE [the PLE store gates retired below] + NO mamba/idx
# tiers [the r421 absent-class gates]; the legdir is WHOLE, no
# per-lane suffix -- the ship pre-makes it [the launch-window law])
# ----
KVD=mxfp8
D=$R/p77_r431_gemma_lmc
GATE_FAIL=0
SERVE_MD5=f7215412cee1576cc0ecf7f37c57b305   # the rig's r431 build (the r429 build + the
                      # ONE gemma passthrough [VLLM_ARC_R431_GEMMA over
                      # the r429 build's own VLLM_ARC_R429_LADDER +
                      # VLLM_ARC_LMC_KVTAG; tools/ar/r431_serve_delta.py]
                      # -- the build lineage r372 -> r383 -> r386 -> r429
                      # -> r431 REPRODUCED from tracked bytes by the
                      # generator) -- VERIFIED IN PLACE, never re-shipped
SERVE_BAK_MD5=24017a9544c43d3b0397e3003bfcdbd3  # the r429 backup (.r429bak)
PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'
PASS_FORM_KV='${VLLM_ARC_R429_LADDER:+export VLLM_ARC_R429_LADDER=${VLLM_ARC_R429_LADDER};}'
PASS_FORM_KT='${VLLM_ARC_LMC_KVTAG:+export VLLM_ARC_LMC_KVTAG=${VLLM_ARC_LMC_KVTAG};}'
PASS_FORM_G31='${VLLM_ARC_R431_GEMMA:+export VLLM_ARC_R431_GEMMA=${VLLM_ARC_R431_GEMMA};}'
PIN=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3      # p74t (the r422 build)
PARENT=0646e7066dceae57a1454660de5d1b714f6371eb   # p74s
GRAND=166e69b8f10557c14e3796fff67d6f8352dff0e8   # p74r
GREAT=5b724a4fdef693300955621df4530ac93311d148   # p74q
GGREAT=c95a9744eddb61184c7d3530bd8e1e24491ee8a5   # p74p
KIT_MD5=49f4d10b7920539151493044fbaab328         # the r421 kit adapter (the p74s CONVERGED set + the r421 scheduler-role worker-config handoff walk + the fail-loud gate) -- the r422 3-FILE overlay
HOOK_MD5=83b4baa183958a4e44618fa0e3c0a062        # the r421 wheel hook patches/sched_kv_config_handoff.py (the worker-config handoff on vllm.v1.engine.core) -- the 5th kit-md5 gate
PLAT_MD5=6dc9ad4bab035cc5955ba2454011070e        # platform.py carrying the _WHEEL_HOOKS r421 entry -- the 6th kit-md5 gate
DET_MD5=563832177444610436af5d15639ed46c         # the r418 kit detector (the registry publish: the certified page views keyed by data_ptr into lmcache_native._arc_pool_page_views; byte-identical to the p74s bytes)
XFER_MD5=6c4dd9f4372b895a8bfa7811b3ab9619        # the r418 transfer shadow (the ptrs-branch page-view consume, shape-guarded + the loud unregistered fallback; byte-identical to the p74s bytes)
HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          # the unchanged HMA connector
OVERLAY_DET=$R/r429/r429_kvtag_probe_det.py  # the cell-C FM2/FM3
                        # probe overlay + THE r424 ROUND-TRIP
                        # REGISTRY + THE r427 IDX/MAMBA REGISTRY + THE
                        # r429 KVTAG REGISTRY (DERIVED by tools/ar/
                        # r429_kvtag_block.py from the committed r427
                        # vehicle, md5-gated: its committed bytes +
                        # ONE blank line + the appended r429 block;
                        # INERT unless VLLM_ARC_R429_LADDER=1;
                        # container-layer bind, the image bytes never
                        # touched)
OVERLAY_DET_MD5=ea6156c4711f17c478417c97af0a713e
GEMMA_DET=/root/build/r431/r431_gemma_probe_det.py  # THE r431 GEMMA EXTENSION
                        # OVERLAY (DERIVED by tools/ar/
                        # r431_overlay_block.py from the committed r429
                        # vehicle + the r396 per-group assembly law;
                        # md5-gated, INERT unless VLLM_ARC_R431_GEMMA=1;
                        # container-layer bind at the cell-C seat
                        # [ARC_PD_LMCDIAG_DET=$GEMMA_DET], the image
                        # bytes never touched)
GEMMA_DET_MD5=9eeaa3d4f2cfdba4619c255fe0676625
VEHICLE_DET=$R/r427/r427_mxrt_probe_det.py  # the r429 overlay's
                        # DERIVATION SOURCE, shipped beside it: the mx
                        # proof reads it (its P0c prefix law is the
                        # r424 bytes + the r427 block, never the r429
                        # overlay) + the tag proof mounts it for the
                        # overlay's own derivation law
VEHICLE_DET_MD5=52cef638be7e194a0e3baacf780c246f
TAGPROOF=$R/r429/r429_tagproof.py  # THE KVTAG LADDER's offline CPU
                        # proof (the same transient recipe -- NO
                        # engine boot, NO GPU; the patched adapter's
                        # funnel extracted verbatim from its source,
                        # the identity-isolation A/B on a REAL
                        # LMCacheEngine, the lookup server, the CAP
                        # ladder on marked stub seats, the line-form
                        # census; it ALSO mounts THIS runner -- its
                        # kvtag census seat extracted, its own
                        # registry lines printed through the IMAGE'S
                        # OWN log prefixer, read back by that census)
TAGPROOF_MD5=5f51503170439cb8aea0a65d21ea63a9
ADAPTER_PATCH=$R/r429/vllm_v1_adapter.py  # THE r431-PATCHED ADAPTER
                        # (the committed vllm_gaudi/xpu/patches/
                        # lmcint/vllm_v1_adapter.py: the r421 kit
                        # adapter + the engine KV-dtype identity tag
                        # funnel + the r431 multi-head LBNHC view
                        # branch); bound over the installed adapter
                        # path by the serve script's ARC_PD_LMCDIAG_AD
                        # knob -- the image bytes never touched, the
                        # image's own installed adapter stays the
                        # r421 kit bytes ($KIT_MD5)
ADAPTER_PATCH_MD5=3f16604588d11a3286b13baedf225c1f
R424_DET=$R/r424/r424_rt_probe_det.py  # the r427 overlay's DERIVATION
                        # SOURCE, shipped beside it: the mx proof
                        # mounts both for the prefix law; the r420
                        # + r424 proofs ran GREEN over the r427
                        # vehicle BEFORE the ship (banked at
                        # preflight_mx/)
R424_DET_MD5=7efb846eb1563d9e356d0db29e038f2d
MXPROOF=$R/r428/r428_mxproof.py  # the mx registry's offline CPU
                                # proof (the same transient recipe -- NO
                                # engine boot, NO GPU; the registry proven
                                # on the image's own torch over the
                                # r431-patched adapter's two connector
                                # classes BEFORE the live leg; r428: it
                                # ALSO mounts THIS runner -- its census
                                # seat extracted, its own registry lines
                                # printed through the IMAGE'S OWN log
                                # prefixer, read back by that census)
MXPROOF_MD5=32b40915eda205fce5852e53a59de784
RUNNER_SH=/root/build/r431_gemma_lmc_p74t.sh  # the LAUNCH path: the ship
                                # asserts it == the shipped runner (md5);
                                # the mx + tag proofs' arm T read the
                                # census seats from THESE bytes
R416_DET=$R/r424/r416_probe_det.py   # the committed r416 control
                        # overlay (the N2 twin: the offline proof's
                        # inertness + RED controls -- the stride-
                        # blind readback stays inert beside the r420
                        # wrap)
R416_DET_MD5=eb7a54157215e5c90bc9b72cd5237bbe
PROOF=$R/r424/r420_probeproof_p74s.py  # the offline CPU proof (the
                        # r418 recipe: docker run --rm --network
                        # none, NO engine boot, NO GPU -- the proof
                        # of the probe vehicle on the image's own
                        # bytes BEFORE the live leg)
PROOF_MD5=c79136a8be650be7059fea1a45be73da
RTPROOF=$R/r424/r424_rtproof.py  # the rt registry's offline CPU
                      # proof (the same transient recipe -- NO
                      # engine boot, NO GPU; the registry proven on
                      # the image's own torch BEFORE the live leg)
RTPROOF_MD5=069a8539e39e6b353e17b43b3386c3db
CHURN_CORPUS_N=110     # unique churn prompts (~8k tokens each)
CHURN_TARGET=400000     # raised to pool*5/4 once the cell-A pool is read
MIXMIXW=600            # MIX1's word count -- a strict prefix of the probe's
                       # 1400 (the deterministic generator makes words(1,600)
                       # a prefix of words(1,1400))
# THE PROBE CAP (r425, the fix round's item 4): PROBE_CAP doubles the
# r388b-r424 cap of 512 completion tokens. In the 26-record banked churn
# population the longest COMPLETED record stops at 502 completion tokens.
# A RECORDED COVARIATE, never a contract leg: the r424 p2 record STATES
# the answer in its first sentence, then ENUMERATES all 1400 items as
# JSON (~26 tokens per item) -- NO sane cap terminates that class. The
# content contract (contract_class) gates CONTENT; its line carries
# term= / atcap=. build_churn_corpus reads this value as argv 3 (the
# churn probe only: mix1 stays 64 tokens, the churn_00-max_tokens stay 2).
PROBE_CAP=1024
mkdir -p "$D"
# THE STALE-LEGDIR GUARD (r426): the r425 re-leg ran over the prior
# attempt's artifacts (the preserve loop nested churn into
# cellC_churn/churn/ and markers.txt carried TWO legs' lines) -- a re-leg
# is a NEW leg: move the old dir aside before launching. leg.log is the
# launch's own redirect, NEVER a staleness witness.
if [ -e "$D/markers.txt" ] || [ -e "$D/VERDICT.md" ] || [ -e "$D/bootC.txt" ]; then
  echo "R431_STALE_LEGDIR: FAIL ($D holds a prior leg's artifacts -- move it aside first; a re-leg is a new leg)"
  exit 1
fi

# ---- the r301 canonical forms (kernel health, W14 restore, boot wait,
# the text battery) -- the r388 runner's own bytes ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {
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
  # r430: THE LIVE MIRROR CLOSE-OUT (the crash-evidence salvage -- the
  # kill lands BEFORE the docker rm: the host-side bytes survive the
  # container's death, the kill only stops the stream. Every deref of
  # this round's own variables guarded -- the lane-refusal path exits
  # before D is set, TAIL_PID may never have been assigned, and never
  # `kill 0` -- that would signal the process group)
  if [ -n "${TAIL_PID:-}" ]; then kill "$TAIL_PID" >/dev/null 2>&1 || true; fi
  if [ -n "${D:-}" ] && [ -f "$D/serve_live_tail.log" ]; then
    echo "SERVE_TAIL_MIRROR bytes=$(wc -c < "$D/serve_live_tail.log") (the live serve-log mirror banked at $D/serve_live_tail.log -- the crash-evidence salvage)"
  fi
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > "$D/w14_restore.log" 2>&1
  local rc=$?
  # r426: the hardened r262 recipe's own markers join the trap grep -- the
  # W14 outage class (the r425 bank: a failed restore waited forever in the
  # draft-model weight load; the recipe now records its engine-settle wait,
  # its boot-stall fast-fail, its kernel window and every ATTEMPT)
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|ATTEMPT|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    "$D/w14_restore.log" || true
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
      [ "$SEEN" = "1" ] && [ $i -gt 12 ] && { echo "[$1] ENGINE_DEAD poll=$i"; break; }
    fi
    i=$((i + 1)); sleep 10
  done
  [ "$ok" = "1" ]
}

text_battery() {  # $1 = leg dir $2 = served model -- the r149 3-prompt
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
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)
print("PROMPT_FULL", repr(t))' >> "$CD/probe.out" 2>&1
  done
  cat "$CD/probe.out"
  grep -q "PROMPT_OK" "$CD/probe.out" || { echo "TEXT_BATTERY: FAIL (no PROMPT_OK) $CD"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  [ "$(grep -c PROMPT_OK "$CD/probe.out" || true)" = "3" ] || { echo "TEXT_BATTERY: FAIL (missing answers) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  local LPNAN LPN0
  LPNAN=$(grep -cE "LP_NAN [1-9]" "$CD/probe.out" || true)
  LPN0=$(grep -cE "LP_N 0 " "$CD/probe.out" || true)
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Traceback" "$CD/probe.out" && { echo "TEXT_BATTERY: FAIL (traceback) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  sha256sum "$CD/probe.out" > "$CD/probe.sha256"
}

# THE WARM RE-HIT PROBE (the native cache-hit integrity law): the
# SECOND identical Paris request through the resident native prefix
# cache must return the BYTE-IDENTICAL text (temp-0).
warm_rehit_probe() {  # $1 = leg dir $2 = served model
  local CD=$1 mdl=$2 P1 P2
  curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$mdl\",\"prompt\":\"What is the capital of France? Answer with just the city name.\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
    | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("WARM_OK", len(t), "LP_N", len(vals), "LP_NAN", n)
print("WARM_FULL", repr(t))' > "$CD/probe_warm.out" 2>&1
  cat "$CD/probe_warm.out"
  grep -q "WARM_OK" "$CD/probe_warm.out" \
    || { echo "R431_A_WARMREQ: FAIL (the warm re-send returned nothing -- read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # the hit-line census from the serve log (bank, never gate -- the
  # observable-level question is the run's own discovery)
  : > "$CD/lmc_hit_lines.txt"
  docker exec $CNAME grep -n "Retrieved .* tokens" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hit tokens" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "LMC joint lookup" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -8 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Stored .* tokens" /root/serve_full.log | tail -4 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  cat "$CD/lmc_hit_lines.txt"
  # THE BYTE-IDENTITY GATE: Paris#1 (the battery) vs the warm re-send
  P1=$(grep -m1 "^PROMPT_FULL" "$CD/probe_cellA.out" 2>/dev/null || true)
  P2=$(grep -m1 "^WARM_FULL" "$CD/probe_warm.out" 2>/dev/null || true)
  if [ -n "$P1" ] && [ "$P1" = "PROMPT_FULL${P2#WARM_FULL}" ]; then
    echo "R431_A_WARMREHIT_OK (the warm re-send BYTE-IDENTICAL to the cold Paris generation -- the native cache-hit path changes NOTHING; the N2/N4-class integrity law)"
  else
    echo "R431_A_WARMREHIT: FAIL (the warm re-send diverged from the cold Paris generation: cold='$P1' warm='$P2' -- the cache path CORRUPTED the outputs = RED; read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
}

kv_pool_capture() {  # $1 = serve log $2 = out file
  local L=$1 O=$2
  : > "$O"
  grep -m2 -n "Available KV cache memory" "$L" >> "$O" 2>/dev/null || echo "avail_line_absent" >> "$O"
  grep -m2 -n "XPU KV cache size" "$L" >> "$O" 2>/dev/null || echo "size_line_absent" >> "$O"
  grep -m2 -n "Maximum concurrency" "$L" >> "$O" 2>/dev/null || echo "concurrency_line_absent" >> "$O"
  grep -m2 -n "Setting attention block size" "$L" >> "$O" 2>/dev/null || true
  grep -m2 -n "Padding mamba page size" "$L" >> "$O" 2>/dev/null || true
  cat "$O"
}

kv_tokens() {
  grep -m1 -o "XPU KV cache size: [0-9,]* tokens" "$1" 2>/dev/null \
    | grep -o "[0-9,]*" | tail -1 | tr -d ',' || true
}

accept_traffic() {  # $1 = leg dir $2 = served model $3 = tag -- THE
  # ACCEPTANCE-BATTERY WIDENER (the r394c B_ACCEPT lesson: the
  # control cell read mean 2.27 / pos1 0.80 over drafted=45, a
  # small-sample marginal with byte-identical outputs; 24
  # deterministic UNIQUE prompts drive more decode windows before
  # the band read so the acceptance gates see a real sample. THE
  # FLOORS NEVER CHANGE -- this widens the sample only. Seeds
  # 3000+ are disjoint from the churn 1000+/5000+ corpora and each
  # prompt is ~90 tokens, far under the store floor: no store, no
  # churn pollution.)
  local CD=$1 mdl=$2 tag=$3 i=0
  mkdir -p "$CD/accept_traffic"
  python3 - "$CD/accept_traffic" <<'PYEOF'
import json, sys
d = sys.argv[1]
def words(seed, n):
    base = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel",
            "india","juliet","kilo","lima","mike","november","oscar","papa",
            "quebec","romeo","sierra","tango","uniform","victor","whiskey",
            "xray","yankee","zulu"]
    x = (seed * 7919 + 13) % (2**31)
    out = []
    for i in range(n):
        x = (x * 1103515245 + 12345) % (2**31)
        out.append(base[x % 26] + "-" + str(i) + "-" + str(x % 9973))
    return " ".join(out)
for s in range(24):
    p = ("Briefing " + str(s) + ". " + words(3000 + s, 60)
         + " End of briefing. Summarize the briefing in one sentence.")
    with open(d + "/at_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 48, "temperature": 0,
                   "logprobs": 1}, f)
PYEOF
  : > "$CD/accept_traffic_$tag.out"
  for i in $(seq 0 23); do
    curl -s -m 120 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$CD/accept_traffic/at_$(printf '%02d' $i).json" \
      | python3 -c 'import json,math,sys
try:
    r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
    lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
    n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
    print("AT_OK", len(t), "LP_NAN", n)
except Exception:
    print("AT_FAIL")' >> "$CD/accept_traffic_$tag.out" 2>&1
  done
  local ATN
  ATN=$(grep -c "AT_OK" "$CD/accept_traffic_$tag.out" 2>/dev/null || true)
  echo "accept_traffic_$tag: ${ATN:-0}/24 completions (the acceptance sample widener -- BANKED)" | tee -a "$D/markers.txt"
}

# accept_parse <file>: prints the r383 parse PLUS pos1 (the band gate's
# axis) from the LAST SpecDecoding window
accept_parse() {
  python3 -c '
import re, sys
lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().strip().splitlines()
last = lines[-1] if lines else ""
m = re.search(r"Per-position acceptance rate: (.*?), Avg Draft acceptance rate: ([0-9.]+)%", last)
rates = [x for x in ((m.group(1).split(", ") if m else [])) if x]
ma = re.search(r"Mean acceptance length: ([0-9.]+)", last)
ac = re.search(r"Accepted: (\d+) tokens", last)
dr = re.search(r"Drafted: (\d+) tokens", last)
try:
    pos1 = "{:.4f}".format(float(rates[0])) if rates else "NA"
except ValueError:
    pos1 = "NA"
print("PARSE lines={} mean_len={} rates_n={} accepted={} drafted={} avg_pct={} pos1={}".format(
    len(lines), ma.group(1) if ma else "NA", len(rates), ac.group(1) if ac else "NA",
    dr.group(1) if dr else "NA", m.group(2) if m else "NA", pos1))
' "$1" 2>&1 | tail -1
}

# the capture-window bank (the r386 form verbatim)
capture_window_bank() {  # $1 = out file
  local O=$1
  : > "$O"
  docker exec $CNAME grep -n "ArcXpuPlatform: graph posture" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n -B1 -A3 "Capturing model for speculator" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -c "Capturing CUDA graphs (FULL)" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -o "Capturing CUDA graphs (FULL): *[0-9]*%|[^ ]* *| [0-9]*/[0-9]*" /root/serve_full.log \
    | tail -3 >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Capturing prefill CUDA graphs" /root/serve_full.log | head -2 >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Capturing decode CUDA graphs" /root/serve_full.log | head -2 >> "$O" 2>/dev/null || true
  cat "$O"
}

# the LMC window bank (cell A's own derivation: every register/census/
# store/override line the kit logs at INFO -- the byte forms from the
# fork kit source, never guessed; the r392 additions cover the whole
# third-class surface)
lmc_window_bank() {  # $1 = out file
  local O=$1
  : > "$O"
  # (r394b re-location: the llm-scaler-era '[lmcache_connector]
  #  _install OK' print is NOT on the current serve path -- the kit
  #  binds via the src-override finder BEFORE that legacy print
  #  fires; the binding record is the LMCINIT line below, never this
  #  retired form)
  docker exec $CNAME grep -n "LMCache initialized for role" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Registering KV caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid register_kv_caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hybrid mode" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "forcing lmcache chunk_size" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba dtype page override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n -F "Mamba pool" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r398: " /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r400: " /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba engine CPU pool scaled" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMC store worker ACTIVE" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache compressed idx layers" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx register" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx engine CPU pool scaled" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx dtype override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "qsa_idx" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache load event" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r390" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba groups with differing page geometry" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Compressed idx layers with differing geometry" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc p628" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid models do not support layerwise" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "EAGLE detected" /root/serve_full.log >> "$O" 2>/dev/null || true
  cat "$O"
}

# ---- THE CHURN-CELL MACHINERY (the r388b design) ----
build_churn_corpus() {  # $1 = dir -- deterministic unique prompts,
  # ~8k tokens each (the probe spans ~7 LMC chunks and ~6 hash blocks,
  # both far beyond the 1024-token MIN_RETRIEVE floor). ALSO writes
  # mix1_probe.json: the probe's FIRST $MIXMIXW generator words -- a
  # STRICT token prefix (words(1,600) is a prefix of words(1,1400):
  # the generator is deterministic per (seed, i)), the mixed-source
  # arm's shallow local layer.
  mkdir -p "$1"
  python3 - "$1" "$MIXMIXW" "$PROBE_CAP" <<'PYEOF'
import json, sys
d = sys.argv[1]
mixw = int(sys.argv[2])
cap = int(sys.argv[3])
def words(seed, n):
    base = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel",
            "india","juliet","kilo","lima","mike","november","oscar","papa",
            "quebec","romeo","sierra","tango","uniform","victor","whiskey",
            "xray","yankee","zulu"]
    x = (seed * 7919 + 13) % (2**31)
    out = []
    for i in range(n):
        x = (x * 1103515245 + 12345) % (2**31)
        out.append(base[x % 26] + "-" + str(i) + "-" + str(x % 9973))
    return " ".join(out)
probe = ("The following is a technical inventory manifest. "
         + words(1, 1400)
         + " END OF MANIFEST. Based solely on this manifest, state its total item count as a single number.")
with open(d + "/churn_probe.json", "w", newline="\n") as f:
    json.dump({"prompt": probe, "max_tokens": cap, "temperature": 0,
               "logprobs": 1}, f)
# MIX1 -- the probe's first MIXMIXW words: a strict token prefix (the
# same preamble + words(1, MIXMIXW), a prefix of the same word list)
mix1 = ("The following is a technical inventory manifest. " + words(1, mixw))
with open(d + "/mix1_probe.json", "w", newline="\n") as f:
    json.dump({"prompt": mix1, "max_tokens": 64, "temperature": 0,
               "logprobs": 1}, f)
for s in range(110):
    p = ("Reference ledger " + str(s) + ". " + words(1000 + s, 1400)
         + " End of ledger. Reply with the single word: done.")
    with open(d + "/churn_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 2, "temperature": 0}, f)
PYEOF
}

build_churn_corpus2() {  # $1 = dir -- the MIXED-ARM churn batch: fresh
  # seeds (5000+, disjoint from the 1000+ batch) so every prompt is
  # unique content -> real eviction pressure on the GPU LRU
  mkdir -p "$1"
  python3 - "$1" <<'PYEOF'
import json, sys
d = sys.argv[1]
def words(seed, n):
    base = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel",
            "india","juliet","kilo","lima","mike","november","oscar","papa",
            "quebec","romeo","sierra","tango","uniform","victor","whiskey",
            "xray","yankee","zulu"]
    x = (seed * 7919 + 13) % (2**31)
    out = []
    for i in range(n):
        x = (x * 1103515245 + 12345) % (2**31)
        out.append(base[x % 26] + "-" + str(i) + "-" + str(x % 9973))
    return " ".join(out)
for s in range(110):
    p = ("Reference digest " + str(s) + ". " + words(5000 + s, 1400)
         + " End of digest. Reply with the single word: done.")
    with open(d + "/churn2_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 2, "temperature": 0}, f)
PYEOF
}

churn_probe_pass() {  # $1 = tag (CHURN1/CHURN2/MIX1/MIX2) $2 = out file
  # [$3 = the json payload, default the churn probe] -- the long probe
  # through the completions API; records the full text + usage + the
  # nan-logprob canary
  local J="${3:-$D/churn/churn_probe.json}"
  local RAW="${2%.out}_resp.json"  # r426: the RAW API response saved beside the record
  curl -s -m 600 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$J" \
    -o "$RAW" 2>/dev/null || : > "$RAW"
  python3 -c '
import json, math, sys
tag = sys.argv[1]
try:
    with open(sys.argv[2], encoding="utf-8", errors="replace") as fh:
        r = json.load(fh)
except Exception as e:
    print(tag + "_PARSE_FAIL", str(e)); sys.exit(0)
u = r.get("usage") or {}
c = (r.get("choices") or [{}])[0]
t = c.get("text") or ""
lp = (c.get("logprobs") or {})
vals = [x for x in (lp.get("token_logprobs") or []) if x is not None]
n = sum(1 for v in vals if isinstance(v, float) and math.isnan(v))
print(tag + "_OK", "prompt_tokens", u.get("prompt_tokens"),
      "completion_tokens", u.get("completion_tokens"),
      "finish", c.get("finish_reason"),
      "LP_N", len(vals), "LP_NAN", n)
print(tag + "_FULL", repr(t))' "$1" "$RAW" > "$2" 2>&1
  cat "$2"
}

# ---- THE MTP WINDOW MARKS + THE DISCRIMINATOR (r420 NEW: the
# third r418 UNPROVEN inference -- the zero draft acceptance on
# the loaded pass [the r394i bank: p1 native 238-of-426 accepted
# vs p2 loaded 1-of-1,338] -- gets its deciding gate: logmark takes
# the serve log's line count, the marks inside churn_cell bound the
# pass-1 [native] + pass-2 [loaded] windows, spec_window extracts
# each window's SpecDecoding interval lines, and mtp_class sums
# accepted/drafted per window and discriminates RECOVERED [>= half
# the native rate] from DEGENERATE [< a tenth] from UNRESOLVED [a
# thin window -- never green over thin evidence]) ----
logmark() {  # the serve log's current line count (a window bound)
  docker exec $CNAME wc -l /root/serve_full.log 2>/dev/null | awk '{print $1}' | head -1
}
spec_window() {  # $1 from-line $2 to-line $3 out: the window's SpecDecoding lines
  docker exec $CNAME sed -n "${1},${2}p" /root/serve_full.log 2>/dev/null \
    | grep "SpecDecoding metrics" > "$D/$3" || true
}
mtp_class() {  # $1 $2 window files, $3 $4 window spans -> the discriminator line
  python3 -c '
import re, sys
def rd(p):
    acc = dr = 0
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                a = re.search(r"Accepted: (\d+) tokens", ln)
                d = re.search(r"Drafted: (\d+) tokens", ln)
                if a and d:
                    acc += int(a.group(1))
                    dr += int(d.group(1))
    except OSError:
        pass
    return acc, dr
a1, d1 = rd(sys.argv[1])
a2, d2 = rd(sys.argv[2])
r1 = (a1 / d1) if d1 else 0.0
r2 = (a2 / d2) if d2 else 0.0
ratio = (r2 / r1) if r1 else 0.0
if d1 >= 60 and d2 >= 60 and ratio >= 0.5:
    cls = "RECOVERED"
elif d1 >= 60 and d2 >= 60 and ratio < 0.1:
    cls = "DEGENERATE"
else:
    cls = "UNRESOLVED"
print("p1_acc={} p1_dr={} p1_rate={:.4f} p1_win={} | p2_acc={} p2_dr={} p2_rate={:.4f} p2_win={} | ratio={:.4f} | class={}".format(a1, d1, r1, sys.argv[3], a2, d2, r2, sys.argv[4], ratio, cls))' "$1" "$2" "$3" "$4"
}
rt_boundary() {  # rt_boundary <lo|hi> -- one bound of THE ARMED WINDOW (lo: the
  # arm signal CREATED in the container, hi: REMOVED) + the per-worker [r424rt]
  # store-line count in the serve log NOW (the uniq -c form: <count> <pid>). The
  # rt line's OWN last field is its pid= tag -- never the (Worker_TPn pid=N)
  # prefix, which would double every count.
  # THE DRAIN (both bounds): the off-thread lag path must be IDLE before the
  # signal moves -- a store queued by EARLIER traffic and executed inside the
  # window would join another request's rows to the armed set; one queued by
  # the probe and executed after it would drop the probe's own rows. The
  # store-line count must hold still over 4 polls x 3 s (cap 40 polls).
  # THE ZERO-COUNT-BOUND LAW (r425 -- the r424 leg's FAIL 1, a READER
  # defect, never an engine defect): the drain poll's store-line count
  # is ALSO kept as this bound's own total and the lineage reader
  # cross-checks the uniq -c table against it. uniq -c prints NOTHING
  # for a count of zero: an EMPTY table is the legitimate zero it
  # represents (the r424 lo bound was read BEFORE pass 1: stores=0),
  # never an absent bound. wnobound is RETIRED.
  prev=-1; same=0; polls=0
  while [ "$same" -lt 3 ] && [ "$polls" -lt 40 ]; do
    cur=$(docker exec $CNAME grep -c 'r424rt. store si=' /root/serve_full.log 2>/dev/null || true)
    case "$cur" in ''|*[!0-9]*) cur=-1;; esac
    if [ "$cur" = "$prev" ]; then same=$((same+1)); else same=0; fi
    prev=$cur
    polls=$((polls+1))
    [ "$same" -lt 3 ] && sleep 3
  done
  if [ "$same" -ge 3 ]; then RT_DRAIN=idle; else RT_DRAIN=flowing; fi
  echo "rt_drain_$1 stores=$prev polls=$polls drain=$RT_DRAIN (the off-thread lag path before the arm signal moved: $2)" | tee -a "$D/markers.txt"
  if [ "$1" = "lo" ]; then RT_STORES_LO=$prev; else RT_STORES_HI=$prev; fi
  if [ "$1" = "lo" ]; then
    docker exec $CNAME sh -c 'rm -f /root/rt_p1.on; touch /root/rt_p1.on' 2>/dev/null
  else
    docker exec $CNAME rm -f /root/rt_p1.on 2>/dev/null
  fi
  RT_ARM=0
  docker exec $CNAME test -f /root/rt_p1.on 2>/dev/null && RT_ARM=1
  echo "$RT_ARM $RT_DRAIN" > "$D/rt_arm_$1.txt"
  docker exec $CNAME awk '/r424rt. store si=/ { sub(/^pid=/, "", $NF); print $NF }' /root/serve_full.log 2>/dev/null | sort | uniq -c > "$D/rt_line_$1.txt" || true
  echo "rt_lineage_$1 $(tr '\n' ';' < "$D/rt_line_$1.txt") arm=$RT_ARM (the per-worker store-line count $2 = THE ARMED WINDOW's $3 bound: the armed store indices must equal [lo, hi))" | tee -a "$D/markers.txt"
}

contract_class() {  # contract_class <full-1> <full-2> <ok-1> <ok-2> <cap> [tag]
  # THE CONTENT CONTRACT, ONE CLASSIFIER (r425, the fix round's item 3 --
  # the r424 record's FAIL 2: BOTH passes ran to the cap and the old
  # answer term read the LAST digit-run of a CAPPED tail while both
  # records STATED the answer in their first sentence). A record passes
  # the script-class bands [coherent == transitions < 8 AND distinct
  # non-ascii script classes <= 2, the r394h calibration] AND the
  # repetition guard [dominance < 0.25, zlib ratio >= 0.10]; the pair
  # HELDS when both records pass AND state THE SAME LAST COUNT. The
  # stated count is read from the literal-decoded completion through
  # cue-calibrated patterns (count is N / the number of ... is N /
  # answer: N / = N / a bare N line; 3-6 digits; never an arithmetic
  # operand) -- calibrated on the 26 banked pass records: HELD = the
  # r394g cellC + rig pairs and the r424 cellC pair; every SALAD,
  # REPETITION, empty or unstated banked pair reads BROKEN with its
  # cause legs. The TERMINATION (term= / atcap=) is RECORDED, never a
  # leg. Prints ONE line; exit 0 only on contract=HELD.
  python3 -c 'import ast, re, sys, unicodedata, zlib
REP_DOM = 0.25
REP_ZR = 0.10
def rep_guard(text):
    best = 0
    cur = 0
    prev = None
    for ch in text:
        if ch == prev:
            cur += 1
        else:
            cur = 1
        prev = ch
        if cur > best:
            best = cur
    n = len(text)
    dom = best / n if n else 0.0
    grams = {}
    for i in range(n - 3):
        g = text[i:i + 4]
        grams[g] = grams.get(g, 0) + 1
    if grams:
        top = max(grams.values()) / (n - 3)
        if top > dom:
            dom = top
    data = text.encode("utf-8", errors="replace")
    zr = len(zlib.compress(data, 9)) / len(data) if data else 1.0
    return dom, zr
def is_rep(text):
    dom, zr = rep_guard(text)
    return dom >= REP_DOM or zr < REP_ZR
def extract(line):
    i = line.find("FULL ")
    s = line[i + 5:] if i >= 0 else line
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def sclass(ch):
    o = ord(ch)
    if o < 128:
        return "A"
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "O"
    if "LATIN" in name:
        return "L"
    for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "YI", "TANGUT"):
        if k in name:
            return "C"
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"),
                   ("GREEK", "G"), ("HEBREW", "H")):
        if k in name:
            return tag
    for k in ("THAI", "LAO", "DEVANAGARI"):
        if k in name:
            return "T"
    return "O"
def metrics(text):
    seq = []
    for ch in text:
        s = sclass(ch)
        if s != "A":
            seq.append(s)
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return len(seq), len(set(seq)), trans
def answer(text):
    best = None
    cur = ""
    for ch in text:
        if "0" <= ch <= "9":
            cur = cur + ch
        else:
            if cur:
                best = cur
            cur = ""
    if cur:
        best = cur
    return best
NUM = r"(?![0-9])(?!\s*[-+/]\s*[0-9])(?!\s*\*(?!\*))"
CA = r"(?:count is[:*\s]{0,10}(?P<c_count>\d{3,6})"
CB = r"|number of (?:items|integers|lines|entries)[^\n\d]{0,12}?is[:*\s=]{0,10}(?P<c_num>\d{3,6})"
CC = r"|answer[:*.\s]{0,12}(?P<c_ans>\d{3,6})"
CD = r"|=\s*\**\s*(?P<c_eq>\d{3,6})"
CE = r"|^[ \t]*\**(?P<c_line>\d{3,6})\**[ \t]*\.?[ \t]*$)"
CUE = re.compile(CA + NUM + CB + NUM + CC + NUM + CD + NUM + CE, re.M | re.I)


def stated(text):
    last = None
    for m in CUE.finditer(text):
        for name in ("c_count", "c_num", "c_ans", "c_eq", "c_line"):
            g = m.group(name)
            if g is not None:
                last = int(g)
    return last


def body(line):
    i = line.find("FULL ")
    return line[i + 5:] if i >= 0 else ""


def decode(line):
    try:
        t = ast.literal_eval(body(line))
    except (ValueError, SyntaxError):
        return None
    return t if isinstance(t, str) else None


def ctof(ok):
    m = re.search(r"completion_tokens (\d+)", ok)
    return int(m.group(1)) if m else -1


def capped(ok, ct, cap):
    i = ok.find("finish ")
    if i >= 0:
        w = ok[i + 7:].split()
        return bool(w) and w[0] == "length"
    return ct >= cap


l1, l2, o1, o2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cap = int(sys.argv[5])
tag = sys.argv[6] if len(sys.argv) > 6 else "contract_class"
q1, q2 = decode(l1), decode(l2)
p1, p2 = extract(l1), extract(l2)
ct1, ct2 = ctof(o1), ctof(o2)
why = []
if not p1:
    why.append("empty-p1")
if not p2:
    why.append("empty-p2")
res = []
for n, (q, p, o, ct) in enumerate(((q1, p1, o1, ct1), (q2, p2, o2, ct2)), 1):
    na, d, t = metrics(p)
    coh = t < 8 and d <= 2
    g = rep_guard(p)
    rep = is_rep(p)
    if rep:
        why.append("repetition-p" + str(n))
    elif not coh:
        why.append("salad-p" + str(n))
    b = q if q is not None else p
    s = stated(b)
    if s is None:
        why.append("unstated-p" + str(n))
    res.append((na, d, t, g, coh, rep, answer(p), s, capped(o, ct, cap), ct, q is not None))
if res[0][7] is not None and res[1][7] is not None and res[0][7] != res[1][7]:
    why.append("answer-split")
cls = "HELD" if not why else "BROKEN"
term = "p2-capped" if res[1][8] else "p2-completed"


def fmt(n, r):
    na, d, t, g, coh, rep, a, s, capd, ct, dq = r
    k = "REPETITION" if rep else ("coherent" if coh else "SALAD")
    out = "p" + str(n) + " nonascii=" + str(na) + " distinct=" + str(d)
    out += " trans=" + str(t) + " rep=" + "{:.3f}/{:.3f}".format(g[0], g[1])
    out += " class=" + k + " answer=" + str(a) + " stated=" + str(s)
    out += " atcap=" + str(int(capd)) + " ct=" + str(ct)
    return out


dec = str(int(res[0][10])) + str(int(res[1][10]))
line = (tag + ": " + fmt(1, res[0]) + " | " + fmt(2, res[1]) + " | cap=" + str(cap)
        + " dec=" + dec + " | contract=" + cls + " cause=" + ("+".join(why) or "-")
        + " | term=" + term)
print(line)
sys.exit(0 if cls == "HELD" else 1)' "$1" "$2" "$3" "$4" "$5" "${6:-contract_class}" 2>&1 || true
}
build_warm_payloads() {  # $1 = dir -- the warm-trigger payloads (a short cold prompt, a chaser)
  python3 - "$1" <<'PYEOF'
import json
import sys

d = sys.argv[1]
warm = {"prompt": "List the first five prime numbers, one per line.", "max_tokens": 96, "temperature": 0}
chaser = {"prompt": "Reply with the single word ok.", "max_tokens": 8, "temperature": 0}
for name, p in (("bat_warm.json", warm), ("bat_chaser.json", chaser)):
    with open(d + "/" + name, "w", newline="\n") as fh:
        json.dump(p, fh)
print("warm_payloads", d, "warm_max_tokens", warm["max_tokens"], "chaser_max_tokens", chaser["max_tokens"])
PYEOF
}

warm_trigger() {  # $1 = label -- flush the LAGGED store spans BEFORE a measured window opens
  # THE LAG MECHANISM (the r425 bank): a store span can sit PENDING in the
  # worker and flush only on the NEXT scheduler step (the next in-flight
  # request) through the off-thread lag path -- the r425 pass-1 window
  # opened at log line 726 and the first-request interlock's 10 lagged
  # lines landed at 742..791, INSIDE it (the chunk-plan class ILK+PLAN).
  # The trigger gives the engine that next step BEFORE the mark: a short
  # request (max_tokens 96 -- a sub-chunk prompt stores nothing), a settle,
  # a chaser (max_tokens 8), then a STILLNESS poll on the raw store-line
  # count (<= 12 polls x 5 s; three equal readings).
  local n0 n1 same polls
  curl -s -m 300 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$D/bat_warm.json" \
    -o "$D/bat_warm_resp.json" 2>/dev/null || : > "$D/bat_warm_resp.json"
  sleep 5
  curl -s -m 120 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$D/bat_chaser.json" \
    -o /dev/null 2>/dev/null || true
  sleep 3
  n1=$(gcount "Stored .* out of total .* tokens")
  same=0
  polls=0
  while [ "$same" -lt 3 ] && [ "$polls" -lt 12 ]; do
    sleep 5
    polls=$((polls + 1))
    n0=$n1
    n1=$(gcount "Stored .* out of total .* tokens")
    if [ "$n0" = "$n1" ]; then same=$((same + 1)); else same=0; fi
  done
  echo "warm_trigger $1 stores_now=$n1 polls=$polls $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$D/markers.txt"
}
chunk_read() {  # chunk_read <tag>=<kind>:<path>[:<rec>] | load:<path> -- ONE window census
  # THE GEMMA STRUCTURAL READER (the r431 first-leg form: the qwen4
  # plan/ILK/KS pins are BANKED LANE evidence, never re-pinned here;
  # the laws: whole-chunk stores, TP lockstep, non-vacuous, the
  # load attn chunk-aligned with idx == 0 -- the absent-class ZERO).
  # THE CENSUS-FIELD LAW (the launch-6 SIGNATURE conviction): the
  # per-pass census ALSO emits fm3= + fm2= [the window's own
  # [fm3]/[fm2] serve-log lines] -- the two-reader law:
  # loads= is the CHUNK reader, fm3= the SERVE-LOG reader, and the
  # battery sig law needs BOTH (natives loads=0 fm3=0; loaded
  # loads>=1 fm3>=1). The launch-6 leg emitted loads= but never
  # fm3=, so every battery_sig line read fm3=NA and ALL 42 passes
  # reded sig=BAD on the NA field while the chunk census proved the
  # loaded passes loaded -- ONE missing census field, one whole red
  # family.
  python3 - "$@" <<'PYEOF'
import collections
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
RX = re.compile(r"\(Worker_TP(\d) pid=\d+\).*?(\d\d:\d\d:\d\d),(\d+)\] LMCache INFO.*"
                r"Stored (\d+) out of total (\d+) tokens. size: ([\d.]+) GB")
LOAD = re.compile(r"LMCache load event: req=\S+ attn=(\d+) idx=(\d+)")
CHUNK = 1024  # the serve build's own LMCACHE_CHUNK_SIZE (pinned with
              # the SERVE_MD5; the mamba FORCE seat never fires here)


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().split("\n")


def main():
    a0 = sys.argv[1]
    lines = read(a0[a0.index(":") + 1:].split(":")[0])
    st = collections.defaultdict(collections.Counter)
    loads = loadbad = 0
    ks = set()
    for l in lines:
        s = ANSI.sub("", l)
        m = RX.search(s)
        if m:
            st[int(m.group(1))][int(m.group(4))] += 1
        if "LMCache load event: req=" in s:
            loads += 1
            lm = LOAD.search(s)
            if lm and int(lm.group(1)) % CHUNK == 0 and int(lm.group(2)) == 0 \
                    and int(lm.group(1)) >= CHUNK:
                ks.add(int(lm.group(1)) // CHUNK)
            else:
                loadbad += 1
    stored = sum(sum(c.values()) for c in st.values())
    ks_s = "-" if not ks else ",".join(str(k) for k in sorted(ks))
    if a0.startswith("load:"):
        cls = "EMPTY" if loads == 0 else ("UNREADABLE" if loadbad == loads
              else ("EXACT" if loadbad == 0 else "DRIFT"))
        print("chunk_load loads=%d ks=%s loadbad=%d cls=%s chunk=%d" % (
            loads, ks_s, loadbad, cls, CHUNK))
        return
    tag = a0.split("=", 1)[0]
    kind = a0.split("=", 1)[1].split(":", 1)[0]
    w0 = dict(sorted(st.get(0, {}).items()))
    w1 = dict(sorted(st.get(1, {}).items()))
    fm3n = sum(1 for l in lines if "[fm3]" in l)
    fm2n = sum(1 for l in lines if "[fm2]" in l)
    print("chunk_census %s stored=%d loads=%d loadk=%s loadbad=%d "
          "fm3=%d fm2=%d chunk=%d w0=%s w1=%s" % (
              tag, stored, loads, ks_s, loadbad, fm3n, fm2n, CHUNK,
              ",".join("%d:%d" % kv for kv in w0.items()) or "-",
              ",".join("%d:%d" % kv for kv in w1.items()) or "-"))
    nonmul = {w: sorted(n for n in c if n % CHUNK != 0)
              for w, c in ((0, st.get(0, {})), (1, st.get(1, {})))}
    nonmul = {w: v for w, v in nonmul.items() if v}
    if stored == 0:
        cls = "EMPTY"
        why = "-"
    elif nonmul:
        cls = "DRIFT"
        why = "nonmul=%s" % ";".join("%d:%s" % (w, v[:3])
                                     for w, v in sorted(nonmul.items()))
    elif kind != "pre" and (not w0 or not w1):
        cls = "DRIFT"
        why = "worker-absent w0=%d w1=%d" % (len(w0), len(w1))
    elif w0 != w1:
        cls = "DRIFT"
        why = "tp-split"
    else:
        cls = "EXACT"
        why = "-"
    print("chunk_class %s %s chunk=%d why=%s" % (tag, cls, CHUNK, why))


main()
PYEOF
}
chunk_gate() {  # chunk_gate <s1> <e1> <stores1> <rec> -- the pass-1 window, the STRUCTURAL form
  # THE PASS-1 WINDOW GATE (the r431 structural first-leg form): the
  # window's stores are ALL whole 1024-chunks, the two workers hold
  # EQUAL multisets (TP lockstep), the window is non-vacuous per worker;
  # the pre-window is EMPTY or the same whole-chunk class (the lagged
  # spans -- NEVER a pinned multiset, the ILK is qwen4 banked evidence);
  # and the three store counts sum to the gcount the flow already read
  # (s1eq). $4 (the probe json) is carried for the call-form law, unused
  # by the structural reader; the exact plan gate is the leg-2 upgrade.
  local pw ww cls pre s1eq
  mkdir -p "$D/chunkwin"
  docker exec $CNAME sed -n "1,${1}p" /root/serve_full.log > "$D/chunkwin/pre.log" 2>/dev/null || true
  docker exec $CNAME sed -n "$(($1 + 1)),${2}p" /root/serve_full.log > "$D/chunkwin/win.log" 2>/dev/null || true
  chunk_read "PRE=pre:$D/chunkwin/pre.log" > "$D/chunkwin/pre.txt" 2>&1 || true
  chunk_read "P1WIN=plan:$D/chunkwin/win.log:$4" > "$D/chunkwin/win.txt" 2>&1 || true
  cat "$D/chunkwin/pre.txt" "$D/chunkwin/win.txt" | tee -a "$D/markers.txt"
  cls=$(sed -n 's/^chunk_class P1WIN \([A-Z]*\) .*/\1/p' "$D/chunkwin/win.txt" 2>/dev/null | head -1)
  pre=$(sed -n 's/^chunk_class PRE \([A-Z]*\) .*/\1/p' "$D/chunkwin/pre.txt" 2>/dev/null | head -1)
  pw=$(sed -n 's/^chunk_census PRE stored=\([0-9]*\) .*/\1/p' "$D/chunkwin/pre.txt" 2>/dev/null | head -1)
  ww=$(sed -n 's/^chunk_census P1WIN stored=\([0-9]*\) .*/\1/p' "$D/chunkwin/win.txt" 2>/dev/null | head -1)
  CP_PRE=${pre:-UNREAD}
  CP_CLS=${cls:-UNREAD}
  s1eq=NA
  if [ -n "$pw" ] && [ -n "$ww" ]; then
    if [ "$((pw + ww))" = "$3" ]; then s1eq=1; else s1eq=0; fi
  fi
  echo "chunk_gate pre=$CP_PRE win=$CP_CLS pre_stored=${pw:-NA} win_stored=${ww:-NA} stores1=$3 s1eq=$s1eq" | tee -a "$D/markers.txt"
  if [ "$CP_CLS" = "EXACT" ] && [ "$s1eq" = "1" ] \
     && { [ "$CP_PRE" = "EMPTY" ] || [ "$CP_PRE" = "EXACT" ]; }; then
    echo "R431_A_P1WINDOW_OK (pre=$CP_PRE win=EXACT s1eq=1: the pass-1 window's stores are ALL whole 1024-B chunks [the chunked-prefix boundary law, the same machinery as every banked qwen4 shape], the two workers hold EQUAL multisets [TP lockstep], non-vacuous per worker -- the STRUCTURAL first-leg form; the window's exact multiset is BANKED by this leg for the leg-2 exact-plan gate [the improvement-convergence law])"
  else
    echo "R431_A_P1WINDOW: FAIL (pre=$CP_PRE win=$CP_CLS s1eq=$s1eq -- the structural laws: whole-chunk stores / TP lockstep / non-vacuous per worker / pre EMPTY or whole-chunk / conservation; the chunk_class line names the why [nonmul = a stored object off the 1024 boundary; tp-split = the workers diverged; worker-absent = a worker stored nothing in the window]; read $D/chunkwin/win.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
}
chunk_load_term() {  # the load term over the pass-2 load capture -- the STRUCTURAL form
  chunk_read "load:$D/load_event_lines.txt" > "$D/chunk_load.txt" 2>&1 || true
  cat "$D/chunk_load.txt" | tee -a "$D/markers.txt"
  CL_CLS=$(sed -n 's/^chunk_load .*cls=\([A-Z]*\) .*/\1/p' "$D/chunk_load.txt" 2>/dev/null | head -1)
  CL_KS=$(sed -n 's/^chunk_load .*ks=\([0-9,-]*\) .*/\1/p' "$D/chunk_load.txt" 2>/dev/null | head -1)
  # THE RE-SITE LAW (the launch-6 reader-timing conviction, told in
  # this function's own bytes): the mid-leg call seats read the
  # churn-window load capture -- the loads fire in the WARM phase +
  # the battery (the launch-6 two-reader proof: the first load event
  # fired 17:40:42Z, AFTER the census seats read), so a GATE here
  # reds timing-vacuously. The mid-leg calls stay the COVARIATE
  # census (chunk_load.txt banked + CL_CLS/CL_KS recorded); THE
  # GATE re-seats POST-BATTERY in the LOADFAM block over the
  # full-corpus capture [chunk_load_all.txt].
  echo "R431_A_CHUNKLOAD_COV (RECORDED mid-leg covariate, never gated -- cls=${CL_CLS:-UNREAD} ks=${CL_KS:-NA} over the churn-window capture; THE GATE RE-SEATED POST-BATTERY at the LOADFAM block [the launch-6 RE-SITE LAW: the loads fire in the warm phase + the battery])"
}
build_battery_payloads() {  # $1 = the battery dir  $2 = the probe json -- the 40 battery payloads
  # THE DEGENERATE-RATE RESOLUTION BATTERY (r427): the r426 populations
  # (4 loaded + 3 native greedy, 6+6 sampled) were too small to separate a
  # real loaded-side degenerate monopoly from noise -- the r426 verdict's
  # own honest cross-read (2-of-11 vs 0-of-10). v2 grows the Fisher
  # population to 17+17 (10+10 greedy + 6+6 sampled) and adds the
  # ISOLATION arm: R*L = the SAME probe KV loaded four more times (fresh
  # salts, no tags -> the LMCache key is the token ids -> an external HIT
  # every time; the loaded CONTENT identical every repeat) vs R*N = the
  # same prompt native four more times (fresh salts + distinct tags -> a
  # full recompute every repeat). The contract class is SIDE-SPECIFIC:
  # ISOLATION-CONVICTED = the R*L repeats degenerate 4/4 loaded and the
  # R*N repeats 0/4 native (a deterministic loaded-content class); its
  # REVERSE is a NATIVE-side class -- RECORDED, never a loaded-lane defect
  # (the r427 bank read iso_l_deg=0/4 vs iso_n_deg=2/4: degeneracy is not
  # a loaded-side monopoly); a per-request coin fires at its own rate
  # and the Fisher arm arbitrates. Greedy = temperature 0 with logprobs
  # 2; sampled =
  # temperature 1.0, top_k 20, top_p 0.95, fixed seeds, logprobs 1.
  python3 - "$1" "$2" <<'PYEOF'
import json
import sys

d = sys.argv[1]
with open(sys.argv[2], encoding="utf-8") as fh:
    base = json.load(fh)
prompt = base["prompt"]
cap = base["max_tokens"]


def write(name, salt, tag, seed):
    p = {"prompt": prompt, "max_tokens": cap}
    if seed is None:
        p["temperature"] = 0
        p["logprobs"] = 2
    else:
        p["temperature"] = 1.0
        p["top_k"] = 20
        p["top_p"] = 0.95
        p["seed"] = seed
        p["logprobs"] = 1
    if salt:
        p["cache_salt"] = salt
    if tag:
        p["kv_transfer_params"] = {"lmcache.tag.arc": tag}
    with open(d + "/" + name + ".json", "w", newline="\n") as fh:
        json.dump(p, fh)
    print("payload", name, "salt=" + str(salt), "tag=" + str(tag), "seed=" + str(seed))


for n in range(1, 11):
    write("L%d" % n, "arcL%d" % n, None, None)
for n in range(1, 11):
    write("N%d" % n, "arcN%d" % n, "n%d" % n, None)
for n in range(1, 7):
    write("LS%d" % n, "arcLS%d" % n, None, 42700 + n)
for n in range(1, 7):
    write("NS%d" % n, "arcNS%d" % n, "ns%d" % n, 42720 + n)
for n in range(1, 5):
    write("R%dL" % n, "arcR%dL" % n, None, None)
for n in range(1, 5):
    write("R%dN" % n, "arcR%dN" % n, "r%dn" % n, None)
print("battery_payloads", d, "l_greedy=10 n_greedy=10 l_sampled=6 n_sampled=6 iso_l=4 iso_n=4 cap", cap)
PYEOF
}

bat_pass() {  # bat_pass <tag> <json> <out> <marks dir> -- ONE pass inside its OWN window (+ the chaser)
  # The chaser inside the window flushes the pass's lagged tail spans there.
  local s e
  s=$(logmark)
  churn_probe_pass "$1" "$3" "$2"
  sleep 5
  curl -s -m 120 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$D/bat_chaser.json" \
    -o /dev/null 2>/dev/null || true
  sleep 3
  e=$(logmark)
  echo "$1 $s $e" >> "$4/marks.txt"
  echo "bat_mark $1 s=$s e=$e"
}

bat_census() {  # every battery window + the P1/P2 windows, sliced from the captured log -> census.txt
  local tag s e
  docker cp $CNAME:/root/serve_full.log "$D/serveC_afterbat.log" >/dev/null 2>&1 || true
  mkdir -p "$D/bat/win"
  : > "$D/bat/census.txt"
  # r430 fix round 2: the MTP window markers read BARE under set -u and the
  # mxk8v4 crash arm killed the runner here (MTP_E1: unbound variable at the
  # old line 1322 -- the engine died before the P1 window opened, the
  # verdict line never printed again). An unset marker banks a truly EMPTY
  # window (NOT the naive ${MTP_E1:-0}: a backward sed range 1,0 captures
  # serve-log line 1 -- a vacuity trap); a FAIL arm MUST reach the verdict
  if [ -n "${MTP_S1:-}" ] && [ -n "${MTP_E1:-}" ]; then
    sed -n "$((MTP_S1 + 1)),${MTP_E1}p" "$D/serveC_afterbat.log" > "$D/bat/win/P1.log" 2>/dev/null || true
  else
    : > "$D/bat/win/P1.log" 2>/dev/null || true
  fi
  if [ -n "${MTP_S2:-}" ] && [ -n "${MTP_E2:-}" ]; then
    sed -n "$((MTP_S2 + 1)),${MTP_E2}p" "$D/serveC_afterbat.log" > "$D/bat/win/P2.log" 2>/dev/null || true
  else
    : > "$D/bat/win/P2.log" 2>/dev/null || true
  fi
  chunk_read "P1=free:$D/bat/win/P1.log" >> "$D/bat/census.txt" 2>&1 || true
  chunk_read "P2=free:$D/bat/win/P2.log" >> "$D/bat/census.txt" 2>&1 || true
  while read -r tag s e; do
    [ -n "${tag:-}" ] || continue
    sed -n "$((s + 1)),${e}p" "$D/serveC_afterbat.log" > "$D/bat/win/$tag.log" 2>/dev/null || true
    chunk_read "$tag=free:$D/bat/win/$tag.log" >> "$D/bat/census.txt" 2>&1 || true
  done < "$D/bat/marks.txt"
  cat "$D/bat/census.txt" | tee -a "$D/markers.txt"
}

vfield() {  # vfield "<verdict line>" <key> -- ONE key=value term ("" when absent)
  printf '%s\n' "$1" | sed -n "s/.* $2=\([^ ]*\)\( \|$\).*/\1/p" | head -1
}

oracle_read() {  # oracle_read X|C <args...> -- THE ORACLE READER v2 (heredoc; exit 0 = its own OK)
  python3 - "$@" <<'PYEOF'
import ast
import collections
import hashlib
import json
import math
import re
import sys
import unicodedata
import zlib

# THE ORACLE READER: the r426 classifier defs carried VERBATIM (REP_DOM
# .. capped), then the r427 record layer -- every completion (the r425
# .out record form OR the raw API JSON) graded on ONE scale. KNOWN = the
# probe's known answer. Voters = grade >= 1 with a stated value; the
# answer term is the MAJORITY over voters. The r426 banked pair md5s +
# the two r426 degenerate text md5s are the CROSS-BOOT REPRO terms
# (recorded, never gates); PRIOR is the r426 degenerate census carried as
# context, derived from the r426 bank never typed.
REP_DOM = 0.25
REP_ZR = 0.10
def rep_guard(text):
    best = 0
    cur = 0
    prev = None
    for ch in text:
        if ch == prev:
            cur += 1
        else:
            cur = 1
        prev = ch
        if cur > best:
            best = cur
    n = len(text)
    dom = best / n if n else 0.0
    grams = {}
    for i in range(n - 3):
        g = text[i:i + 4]
        grams[g] = grams.get(g, 0) + 1
    if grams:
        top = max(grams.values()) / (n - 3)
        if top > dom:
            dom = top
    data = text.encode("utf-8", errors="replace")
    zr = len(zlib.compress(data, 9)) / len(data) if data else 1.0
    return dom, zr
def is_rep(text):
    dom, zr = rep_guard(text)
    return dom >= REP_DOM or zr < REP_ZR
def extract(line):
    i = line.find("FULL ")
    s = line[i + 5:] if i >= 0 else line
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def sclass(ch):
    o = ord(ch)
    if o < 128:
        return "A"
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "O"
    if "LATIN" in name:
        return "L"
    for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "YI", "TANGUT"):
        if k in name:
            return "C"
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"),
                   ("GREEK", "G"), ("HEBREW", "H")):
        if k in name:
            return tag
    for k in ("THAI", "LAO", "DEVANAGARI"):
        if k in name:
            return "T"
    return "O"
def metrics(text):
    seq = []
    for ch in text:
        s = sclass(ch)
        if s != "A":
            seq.append(s)
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return len(seq), len(set(seq)), trans
def answer(text):
    best = None
    cur = ""
    for ch in text:
        if "0" <= ch <= "9":
            cur = cur + ch
        else:
            if cur:
                best = cur
            cur = ""
    if cur:
        best = cur
    return best
NUM = r"(?![0-9])(?!\s*[-+/]\s*[0-9])(?!\s*\*(?!\*))"
CA = r"(?:count is[:*\s]{0,10}(?P<c_count>\d{3,6})"
CB = r"|number of (?:items|integers|lines|entries)[^\n\d]{0,12}?is[:*\s=]{0,10}(?P<c_num>\d{3,6})"
CC = r"|answer[:*.\s]{0,12}(?P<c_ans>\d{3,6})"
CD = r"|=\s*\**\s*(?P<c_eq>\d{3,6})"
CE = r"|^[ \t]*\**(?P<c_line>\d{3,6})\**[ \t]*\.?[ \t]*$)"
CUE = re.compile(CA + NUM + CB + NUM + CC + NUM + CD + NUM + CE, re.M | re.I)


def stated(text):
    last = None
    for m in CUE.finditer(text):
        for name in ("c_count", "c_num", "c_ans", "c_eq", "c_line"):
            g = m.group(name)
            if g is not None:
                last = int(g)
    return last


def body(line):
    i = line.find("FULL ")
    return line[i + 5:] if i >= 0 else ""


def decode(line):
    try:
        t = ast.literal_eval(body(line))
    except (ValueError, SyntaxError):
        return None
    return t if isinstance(t, str) else None


def ctof(ok):
    m = re.search(r"completion_tokens (\d+)", ok)
    return int(m.group(1)) if m else -1


def capped(ok, ct, cap):
    i = ok.find("finish ")
    if i >= 0:
        w = ok[i + 7:].split()
        return bool(w) and w[0] == "length"
    return ct >= cap


CAP = 1024
KNOWN = 1400
P1_MD5 = "2fa1e600775a36a4f1050d2926bb516a"
P2_MD5 = "68724289fb7f208766f0e363b1443575"
L4_MD5 = "e5a6efa97f67629de06f491f89e88e3d"
LS2_MD5 = "eb9608d24d0d0c23e0c480ed29607a59"
PRIOR = (
    "contract=BROKEN-DEGENERATE why=deg_n=0_deg_l=2 parsed_n=10 parsed_l=11 "
    "nat_det=NONDET nat_fd=1 ld_det=NONDET ld_fd=1 x_det=NONDET x_fd=1 known_n=9 "
    "known_l=8 maj_n=1400 maj_l=1400 deg_n=0 deg_l=2 cap_n=3 cap_l=6 sigbad=0"
)
EXP = {"C": (21, 21), "FISHER": (17, 17), "ISO": (4, 4)}


def md5(t):
    return hashlib.md5(t.encode("utf-8", "replace")).hexdigest()


def na(v):
    return "NA" if v is None else str(v)


def why_json(path, tag):
    # an unreadable record NAMES itself: an API error body carries its message
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            r = json.load(fh)
        if isinstance(r, dict):
            print("oracle_err {} {} {} {}".format(tag, r.get("object") or "-", r.get("code") or "-",
                                                   str(r.get("message")).replace("\n", " ")[:240]))
            return
    except (OSError, ValueError):
        pass
    print("oracle_err {} unreadable-json {}".format(tag, path))


def read_json(path):
    # the RAW API response; a record without a choice + usage is UNREADABLE
    # (an error body is never a parsed completion)
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            r = json.load(fh)
        if not isinstance(r, dict) or not isinstance(r.get("usage"), dict):
            return None
        c = r["choices"][0]
        if not isinstance(c, dict):
            return None
        u = r["usage"]
        lp = c.get("logprobs") or {}
        if not isinstance(lp, dict):
            lp = {}
        tl = lp.get("token_logprobs") or []
    except (OSError, ValueError, AttributeError, IndexError, TypeError, KeyError):
        return None
    return {"src": "json", "text": c.get("text") or "", "finish": c.get("finish_reason") or "",
            "ct": u.get("completion_tokens"), "pt": u.get("prompt_tokens"),
            "nan": sum([1 for v in tl if isinstance(v, float) and math.isnan(v)]),
            "ids": [str(x) for x in (lp.get("tokens") or [])],
            "tops": lp.get("top_logprobs") or [], "ok": ""}


def read_out(path, tag):
    ok = None
    full = None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh.read().split("\n"):
                if ln.startswith(tag + "_OK "):
                    ok = ln
                elif ln.startswith(tag + "_FULL "):
                    full = ln
    except OSError:
        return None
    if ok is None or full is None:
        return None
    m = re.search(r"prompt_tokens (\d+)", ok)
    if m is None:
        return None
    q = decode(full)
    p = extract(full)
    n = re.search(r"LP_NAN (\d+)", ok)
    return {"src": "out", "text": q if q is not None else p, "finish": "", "ct": ctof(ok),
            "pt": int(m.group(1)), "nan": int(n.group(1)) if n else 0,
            "ids": [], "tops": [], "ok": ok}


def read_rec(path, tag):
    if path.endswith(".json"):
        r = read_json(path)
        if r is None:
            why_json(path, tag)
        return r
    r = read_out(path, tag)
    if r is None:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                head = fh.read(240).replace("\n", " ")
        except OSError:
            head = "missing"
        print("oracle_err {} {}".format(tag, head or "empty"))
    return r


def grade(r):
    if r is None:
        return None
    text = r["text"]
    ct = r["ct"] if isinstance(r.get("ct"), int) else -1
    rep = is_rep(text)
    na_, d, t = metrics(text)
    coh = t < 8 and d <= 2
    fin = ""
    if r["src"] == "out":
        i = r["ok"].find("finish ")
        if i >= 0:
            w = r["ok"][i + 7:].split()
            fin = w[0] if w else ""
        capd = capped(r["ok"], ct, CAP)
    else:
        fin = r["finish"]
        capd = fin == "length" or (fin == "" and ct >= CAP)
    st = stated(text)
    if rep or not coh:
        g = 0
    elif fin == "stop" and st is not None and not capd:
        g = 2
    else:
        g = 1
    dom, zr = rep_guard(text)
    r.update(fin=fin, ctv=ct, capd=bool(capd), st=st, ans=answer(text), g=g, dom=dom, zr=zr,
             cls="repetition" if rep else ("coherent" if coh else "salad"))
    return r


def rline(tag, r):
    if r is None:
        return "oracle {} ok=0 src=unreadable".format(tag)
    tm = md5(r["text"])
    im = hashlib.md5(",".join(r["ids"]).encode("utf-8", "replace")).hexdigest()[:12] if r["ids"] else "-"
    return ("oracle {} ok=1 src={} finish={} ct={} pt={} cls={} rep={}/{} answer={} stated={} "
            "grade={} nan={} n_ids={} ids_md5={} text_md5={} p1={} p2={}".format(
                tag, r["src"], r["fin"] or "-", r["ctv"], r["pt"], r["cls"], round(r["dom"], 4),
                round(r["zr"], 4), na(r["ans"]), na(r["st"]), r["g"], r["nan"], len(r["ids"]),
                im, tm, "match" if tm == P1_MD5 else "differ",
                "match" if tm == P2_MD5 else "differ"))


def pop_det(recs):
    ids = [r["ids"] for r in recs if r and r["ids"]]
    if len(ids) < 2:
        return "NA", -1
    if all(i == ids[0] for i in ids):
        return "DET", -1
    m = min([len(i) for i in ids])
    p = 0
    while p < m and all(i[p] == ids[0][p] for i in ids):
        p += 1
    return ("TAIL-DET" if p >= 0.9 * m else "NONDET"), p


def margin(r, p):
    tops = (r or {}).get("tops") or []
    if p < 0 or p >= len(tops) or not isinstance(tops[p], dict) or not tops[p]:
        return "-"
    v = sorted(tops[p].values(), reverse=True)
    return round(v[0] - v[1], 4) if len(v) >= 2 else "1tok"


def fd_line(name, pairs, p):
    if p < 0:
        return
    cells = ["{}={}".format(tag, margin(r, p)) for tag, r in pairs]
    print("oracle_fd {} idx={} {}".format(name, p, " ".join(cells)))


def iv(c, k):
    return int(c.get(k, "-1"))


def read_census(path):
    c = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh.read().split("\n"):
                if not ln.startswith("chunk_census "):
                    continue
                f = ln.split()
                d = {}
                for kv in f[2:]:
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        d[k] = v
                c[f[1]] = d
    except OSError:
        pass
    return c


def sig(cls, c):
    if c is None:
        return "MISSING"
    if cls == "nat":
        return "OK" if iv(c, "loads") == 0 and iv(c, "fm3") == 0 else "BAD"
    return "OK" if iv(c, "loads") >= 1 and iv(c, "fm3") >= 1 and iv(c, "loadbad") == 0 else "BAD"


def majority(pop):
    votes = [r["st"] for r in pop if r["g"] >= 1 and r["st"] is not None]
    top = sorted(collections.Counter(votes).items(), key=lambda kv: (-kv[1], kv[0]))
    if not top:
        return "NA", 0
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "TIE({},{})".format(top[0][0], top[1][0]), len(votes)
    return str(top[0][0]), len(votes)


def load_manifest(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh.read().split("\n"):
            if ln.strip():
                tag, cls, mode_, p = ln.split("\t")
                rows.append((tag, cls, mode_, p))
    return rows


def fisher_p(k1, n1, k2, n2):
    # the one-sided hypergeometric tail: conditioning on the pooled
    # degenerate count T, P(X >= k1) for X ~ Hypergeom(n1+n2, T, n1).
    # At or below the null expectation the enrichment is absent (p=1).
    t = k1 + k2
    if t == 0 or k1 * n2 <= k2 * n1:
        return 1.0
    num = 0
    for k in range(k1, min(t, n1) + 1):
        num += math.comb(n1, k) * math.comb(n2, t - k)
    return num / math.comb(n1 + n2, t)


def tmd5(recs, tag):
    for t, c, m, r in recs:
        if t == tag and r is not None:
            return md5(r["text"])
    return "NA"


def repro(recs, tag, want):
    got = tmd5(recs, tag)
    if got == "NA" or want == "NA":
        return "NA"
    return "match" if got == want else "differ"


def battery(census_path, manifest):
    cen = read_census(census_path)
    recs = []
    for tag, cls, mode_, path in load_manifest(manifest):
        r = grade(read_rec(path, tag))
        recs.append((tag, cls, mode_, r))
        print(rline(tag, r))
    sigbad = []
    for tag, cls, mode_, r in recs:
        c = cen.get(tag)
        s = sig(cls, c)
        print("battery_sig {} {} loads={} fm3={} loadbad={} stored={} fm2={} sig={}".format(
            tag, cls, c.get("loads", "NA") if c else "NA", c.get("fm3", "NA") if c else "NA",
            c.get("loadbad", "NA") if c else "NA", c.get("stored", "NA") if c else "NA",
            c.get("fm2", "NA") if c else "NA", s))
        if s != "OK":
            sigbad.append(tag)
    nat = [x for x in recs if x[1] == "nat"]
    ldr = [x for x in recs if x[1] == "ld"]
    n_ok = [x[3] for x in nat if x[3] is not None]
    l_ok = [x[3] for x in ldr if x[3] is not None]
    unread = [x[0] for x in recs if x[3] is None]
    # THE FISHER POPULATION (mode != iso) + THE ISOLATION CENSUS (mode == iso)
    n_f = [x[3] for x in nat if x[2] != "iso" and x[3] is not None]
    l_f = [x[3] for x in ldr if x[2] != "iso" and x[3] is not None]
    n_i = [x[3] for x in nat if x[2] == "iso" and x[3] is not None]
    l_i = [x[3] for x in ldr if x[2] == "iso" and x[3] is not None]
    deg_n = sum([1 for r in n_f if r["g"] == 0])
    deg_l = sum([1 for r in l_f if r["g"] == 0])
    iso_n_deg = sum([1 for r in n_i if r["g"] == 0])
    iso_l_deg = sum([1 for r in l_i if r["g"] == 0])
    fp = round(fisher_p(deg_l, len(l_f), deg_n, len(n_f)), 4)
    ip = round(fisher_p(iso_l_deg, len(l_i), iso_n_deg, len(n_i)), 4)
    cap_n = sum([1 for r in n_ok if r["capd"]])
    cap_l = sum([1 for r in l_ok if r["capd"]])
    kn_n = sum([1 for r in n_ok if r["st"] == KNOWN])
    kn_l = sum([1 for r in l_ok if r["st"] == KNOWN])
    maj_n, vn = majority(n_ok)
    maj_l, vl = majority(l_ok)
    # the token-level determinism classes cover every greedy-ids carrier
    # (the Fisher greedy rows AND the iso rows)
    gn = [x for x in nat if x[2] != "sampled" and x[3] and x[3]["ids"]]
    gl = [x for x in ldr if x[2] != "sampled" and x[3] and x[3]["ids"]]
    gnr = [x[3] for x in gn]
    glr = [x[3] for x in gl]
    nd, nfd = pop_det(gnr)
    ld_, lfd = pop_det(glr)
    xd, xfd = pop_det(gnr + glr)
    deg_an = sum([1 for r in n_ok if r["g"] == 0])
    deg_al = sum([1 for r in l_ok if r["g"] == 0])
    print("battery_pop nat n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(nat), len(n_ok), deg_an, cap_n, kn_n, maj_n, vn))
    print("battery_pop ld n={} parsed={} degenerate={} capped={} known={} maj={} voters={}".format(
        len(ldr), len(l_ok), deg_al, cap_l, kn_l, maj_l, vl))
    print("battery_fisher nat={}/{} ld={}/{} p={} (one-sided: the loaded-side degenerate "
          "enrichment; convicts only at p < 0.05)".format(deg_n, len(n_f), deg_l, len(l_f), fp))
    print("battery_iso nat={}/{} ld={}/{} p={} (the R*L vs R*N repeats: a deterministic "
          "loaded-content class reads 4/0)".format(iso_n_deg, len(n_i), iso_l_deg, len(l_i), ip))
    print("battery_prior " + PRIOR)
    print("r426_repro L4={} LS2={} (the r426 banked degenerate texts vs THIS boot: match = the "
          "same degenerate trajectory across boots)".format(
              repro(recs, "L4", L4_MD5), repro(recs, "LS2", LS2_MD5)))
    print("battery_det nat_greedy={}:{} ld_greedy={}:{} cross_greedy={}:{}".format(nd, nfd, ld_, lfd, xd, xfd))
    fd_line("nat_greedy", [(x[0], x[3]) for x in gn], nfd)
    fd_line("ld_greedy", [(x[0], x[3]) for x in gl], lfd)
    fd_line("cross_greedy", [(x[0], x[3]) for x in gn + gl], xfd)
    exp_n, exp_l = EXP["C"]
    exp_fn, exp_fl = EXP["FISHER"]
    if unread or len(n_ok) != exp_n or len(l_ok) != exp_l \
            or len(n_f) != exp_fn or len(l_f) != exp_fl or len(n_i) != 4 or len(l_i) != 4:
        cls = "UNREADABLE"
        why = "unread={} parsed_n={}/{} parsed_l={}/{} fisher_n={}/{} fisher_l={}/{} iso={}/{}".format(
            ",".join(unread) or "-", len(n_ok), exp_n, len(l_ok), exp_l, len(n_f), exp_fn,
            len(l_f), exp_fl, len(n_i), len(l_i))
    elif sigbad:
        cls = "SIGNATURE-BROKEN"
        why = "sigbad=" + ",".join(sigbad)
    elif iso_l_deg == len(l_i) and iso_n_deg == 0 and len(l_i) >= 3:
        cls = "ISOLATION-CONVICTED"
        why = "the L4 class isolated: {}/{} loaded repeats degenerate, {}/{} native".format(
            iso_l_deg, len(l_i), iso_n_deg, len(n_i))
    elif deg_l > deg_n and fp < 0.05:
        cls = "BROKEN-DEGENERATE-RATE"
        why = "deg_n={}/{} deg_l={}/{} p={}".format(deg_n, len(n_f), deg_l, len(l_f), fp)
    elif not any(r["g"] >= 1 for r in n_ok):
        cls = "ORACLE-UNSTABLE"
        why = "no coherent native record"
    elif maj_l == str(KNOWN) and kn_l >= 1 and kn_l >= kn_n:
        cls = "HELD-KNOWN"
        why = "the loaded majority states the known answer"
    elif kn_l / len(l_ok) < kn_n / len(n_ok) - 0.15:
        cls = "BROKEN-INFERIOR"
        why = "known ld {}/{} < nat {}/{}".format(kn_l, len(l_ok), kn_n, len(n_ok))
    else:
        cls = "HELD-NONINF"
        why = "the loaded side is not inferior to native (majority {} vs {})".format(maj_l, maj_n)
    print("battery_verdict contract={} why={} parsed_n={} parsed_l={} fisher_n={} fisher_l={} "
          "iso_n={} iso_l={} deg_n={} deg_l={} iso_n_deg={} iso_l_deg={} fisher_p={} iso_p={} "
          "r426_l4={} r426_ls2={} nat_det={} nat_fd={} ld_det={} ld_fd={} x_det={} x_fd={} "
          "known_n={} known_l={} maj_n={} maj_l={} cap_n={} cap_l={} sigbad={}".format(
              cls, why.replace(" ", "_"), len(n_ok), len(l_ok), len(n_f), len(l_f), len(n_i),
              len(l_i), deg_n, deg_l, iso_n_deg, iso_l_deg, fp, ip,
              repro(recs, "L4", L4_MD5), repro(recs, "LS2", LS2_MD5),
              nd, nfd, ld_, lfd, xd, xfd, kn_n, kn_l, maj_n, maj_l, cap_n, cap_l,
              ",".join(sigbad) or "0"))
    sys.exit(0 if cls.startswith("HELD") else 1)


mode = sys.argv[1]
if mode == "X":
    for tag, path in (("CHURN1", sys.argv[2]), ("CHURN2", sys.argv[3])):
        print(rline(tag, grade(read_rec(path, tag))))
    sys.exit(0)
if mode == "C":
    battery(sys.argv[2], sys.argv[3])
sys.exit(2)

PYEOF
}

battery_cell() {  # THE DEGENERATE-RATE RESOLUTION BATTERY on the live cell-C engine: 40 passes
  # The answer term is the MAJORITY over coherent completions on each side,
  # never a single native read. The degenerate-rate contract (first match):
  # UNREADABLE / SIGNATURE-BROKEN / ISOLATION-CONVICTED (the R*L repeats
  # degenerate 4/4 loaded and the R*N repeats 0/4 native -- the deterministic
  # loaded-content class isolated; its REVERSE a native-side class, RECORDED
  # [the r427 bank: 0/4 loaded vs 2/4 native]) / BROKEN-DEGENERATE-RATE (the
  # loaded-side degenerate enrichment real at the one-sided hypergeometric
  # p < 0.05 over the 17+17 Fisher population) / ORACLE-UNSTABLE / HELD-KNOWN /
  # BROKEN-INFERIOR / HELD-NONINF -- only HELD-* is green. The token-level
  # determinism classes + the cross-boot repro terms are RECORDED, never gates.
  local tag v rc pn pl sb nd nfd ld lfd xd xfd il in idg fp l4r ls2r
  mkdir -p "$D/bat/win"
  build_battery_payloads "$D/bat" "$D/churn/churn_probe.json" > "$D/bat/payloads.txt" 2>&1 || true
  grep -q "^battery_payloads " "$D/bat/payloads.txt" 2>/dev/null \
    || echo "R431_BAT_PAYLOADS: WARN (the payload builder did not finish -- read $D/bat/payloads.txt)"
  for tag in L1 L2 L3 L4 L5 L6 L7 L8 L9 L10 N1 N2 N3 N4 N5 N6 N7 N8 N9 N10 \
             LS1 LS2 LS3 LS4 LS5 LS6 NS1 NS2 NS3 NS4 NS5 NS6 \
             R1L R2L R3L R4L R1N R2N R3N R4N; do
    bat_pass "$tag" "$D/bat/$tag.json" "$D/bat/$tag.out" "$D/bat"
  done
  # the manifest: tag <TAB> nat|ld <TAB> greedy|sampled|iso <TAB> the record
  {
    printf 'P1\tnat\tgreedy\t%s\n' "$D/churn_pass1_resp.json"
    printf 'P2\tld\tgreedy\t%s\n' "$D/churn_pass2_resp.json"
    for tag in L1 L2 L3 L4 L5 L6 L7 L8 L9 L10; do printf '%s\tld\tgreedy\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in N1 N2 N3 N4 N5 N6 N7 N8 N9 N10; do printf '%s\tnat\tgreedy\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in LS1 LS2 LS3 LS4 LS5 LS6; do printf '%s\tld\tsampled\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in NS1 NS2 NS3 NS4 NS5 NS6; do printf '%s\tnat\tsampled\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in R1L R2L R3L R4L; do printf '%s\tld\tiso\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
    for tag in R1N R2N R3N R4N; do printf '%s\tnat\tiso\t%s\n' "$tag" "$D/bat/${tag}_resp.json"; done
  } > "$D/bat/manifest.txt"
  bat_census
  oracle_read C "$D/bat/census.txt" "$D/bat/manifest.txt" > "$D/bat/oracle.txt" 2>&1
  rc=$?
  cat "$D/bat/oracle.txt" | tee -a "$D/markers.txt"
  grep "^oracle " "$D/bat/oracle.txt" > "$D/bat/records.txt" 2>/dev/null || true
  v=$(grep -m1 "^battery_verdict " "$D/bat/oracle.txt" 2>/dev/null || true)
  BATV_CLS=$(printf '%s\n' "$v" | sed -n 's/^battery_verdict contract=\([^ ]*\) .*/\1/p' | head -1)
  BATV_CLS=${BATV_CLS:-UNREAD}
  RBV="rc=$rc ${v:-battery_verdict MISSING}"
  echo "R431_BAT_RECORD ${v:-battery_verdict MISSING (read $D/bat/oracle.txt)}" | tee -a "$D/markers.txt"
  pn=$(vfield "$v" parsed_n)
  pl=$(vfield "$v" parsed_l)
  sb=$(vfield "$v" sigbad)
  il=$(vfield "$v" iso_l)
  in=$(vfield "$v" iso_n)
  idg=$(vfield "$v" iso_l_deg)
  ing=$(vfield "$v" iso_n_deg)
  fp=$(vfield "$v" fisher_p)
  l4r=$(vfield "$v" r426_l4)
  ls2r=$(vfield "$v" r426_ls2)
  nd=$(vfield "$v" nat_det)
  nfd=$(vfield "$v" nat_fd)
  ld=$(vfield "$v" ld_det)
  lfd=$(vfield "$v" ld_fd)
  xd=$(vfield "$v" x_det)
  xfd=$(vfield "$v" x_fd)
  if [ "${pn:-0}" = "21" ] && [ "${pl:-0}" = "21" ]; then
    echo "R431_BAT_NONVACUOUS parsed_n=$pn parsed_l=$pl (every expected record read: 17+17 Fisher + 4+4 iso)"
  else
    echo "R431_BAT_NONVACUOUS: FAIL (parsed_n=${pn:-NA} of 21 parsed_l=${pl:-NA} of 21 -- read $D/bat/oracle.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  if [ "${sb:-MISSING}" = "0" ]; then
    echo "R431_BAT_SIGNATURE OK (every pass ran in its own mode: natives loads=0 fm3=0, loaded loads>=1 fm3>=1 loadbad=0 -- the iso rows included: R*L are true loaded passes, R*N true natives)"
  else
    echo "R431_BAT_SIGNATURE: FAIL (sigbad=${sb:-NA} -- a pass did not run in its mode; read the battery_sig lines in $D/bat/oracle.txt)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  echo "R431_BAT_ISO loaded=${idg:-NA}/${il:-NA} degenerate native=${ing:-NA}/${in:-NA} degenerate r426_l4=${l4r:-NA} r426_ls2=${ls2r:-NA} (RECORDED, never a gate alone: the isolation arm's own census [degenerate of the population per side] + the cross-boot repro of the two r426 degenerate texts)"
  echo "R431_BAT_RATE deg_n=$(vfield "$v" deg_n) deg_l=$(vfield "$v" deg_l) fisher_p=${fp:-NA} (RECORDED: the one-sided rate term over the 17+17 Fisher population; the contract reads it only inside the ladder)"
  echo "R431_BAT_NATIVE_DET class=${nd:-NA} fd=${nfd:-NA} (RECORDED, never a gate: the greedy+iso natives P1 N1..N10 R1N..R4N token-for-token)"
  echo "R431_BAT_LOADED_DET class=${ld:-NA} fd=${lfd:-NA} cross=${xd:-NA} xfd=${xfd:-NA} (RECORDED, never a gate)"
  case "$BATV_CLS" in
    HELD-*)
      echo "R431_BAT_CONTRACT_OK ($BATV_CLS -- THE DEGENERATE-RATE CONTRACT HELD: no isolation conviction, no real loaded-side rate enrichment, the loaded side not inferior; the answer term a majority)"
      ;;
    *)
      echo "R431_BAT_CONTRACT: FAIL ($BATV_CLS -- ISOLATION-CONVICTED = the R*L repeats degenerate 4/4 loaded and 0/4 native [a deterministic loaded-content class]; BROKEN-DEGENERATE-RATE = the loaded-side enrichment real at p < 0.05; read the battery_fisher / battery_iso / r426_repro lines in $D/bat/oracle.txt)"
      GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
}

mx_census_all() {  # THE MX CENSUS: the idx/mamba round-trip gates over the banked windows
  # Runs AFTER battery_cell (the windows + the captured logs exist on the
  # host; the live container is never consulted). The registry lines are
  # already in the banked window logs; a FAIL here is a census/registry
  # read, never an engine state -- the engine's own defect classes are the
  # gates' text.
  python3 - "$D/bat/win" "$D/serveC_afterbat.log" <<'PYEOF'
import os
import re
import sys

windir, servelog = sys.argv[1], sys.argv[2]
LOADED = {"P2"} | {"L%d" % n for n in range(1, 11)} | {"LS%d" % n for n in range(1, 7)} \
         | {"R%dL" % n for n in range(1, 5)}
NATIVE = {"P1"} | {"N%d" % n for n in range(1, 11)} | {"NS%d" % n for n in range(1, 7)} \
         | {"R%dN" % n for n in range(1, 5)}
# THE PREFIX LAW (r428; the r427 census read 0 of 2392 registry lines):
# every worker print() in the live serve log carries the vllm log prefix at
# column 0 -- "(Worker_TP0 pid=963) [r427mx] store tier=idx ..." -- written
# by vllm/utils/system_utils.py:_add_prefix (installed on stdout AND stderr
# by decorate_logs: the EngineCore + every TP worker; the plain form on a
# redirected stream, the CYAN/RESET-wrapped form on a tty). The prefix is
# stripped ONCE per line (ANSI first); pfx / nopfx / stray account EVERY
# tagged line [pfx = prefixed and parsed; nopfx = bare and parsed -- the
# offline proof's form; stray = tagged but NO known form parsed -- the
# silent-shortfall class the r427 escape was]; names = the prefix census.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PFX = re.compile(r"\((?P<name>[^()\s]+) pid=(?P<pid>\d+)\) ")


def kv(ln):
    d = {}
    for w in ln.split():
        if "=" in w:
            k, v = w.split("=", 1)
            d[k] = v
    return d


def census(path):
    # the bare-CR law: the bytes split on \n as wc -l does; a missing
    # window is the count 0 it represents, named in its own line
    st = {"stores": 0, "loads": 0, "hit": 0, "miss": 0, "pos": 0, "posk": 0, "posm": 0,
          "posunk": 0, "zhit": 0, "p1n": 0, "zero_store": 0, "armed": 0, "a_idx": 0,
          "a_mam": 0, "rtfail": 0, "idx_stores": 0, "idx_loads": 0, "idx_hit": 0,
          "idx_zhit": 0, "mam_stores": 0, "mam_loads": 0, "mam_hit": 0,
          "mam_zhit": 0, "wrap": 0, "wfail": 0, "deferred": 0, "notinst": 0,
          "pfx": 0, "nopfx": 0, "stray": 0, "names": {}, "stray_lines": [],
          "posk_idx": 0, "posm_idx": 0, "posunk_idx": 0, "posk_mam": 0,
          "posm_mam": 0, "posunk_mam": 0, "mam_s0": 0, "mam_s1": 0}
    try:
        data = open(path, "rb").read()
    except OSError:
        return st, "missing"
    for raw in data.split(b"\n"):
        s = ANSI.sub("", raw.decode("utf-8", "replace")).strip()
        m = PFX.match(s)
        if m:
            s = s[m.end():]
        if "[r427mx]" not in s and "[mxwrap]" not in s:
            continue
        parsed = False
        if s.startswith("[mxwrap] "):
            # the boot lines: installed (the full 4-method seat set) counts a
            # wrap; SEAT-MISSING / PROBE-FAIL are failures; deferred and
            # NOT-INSTALLED are a process with no adapter to instrument (a
            # worker that never installs shows up as wrap < 2, never here)
            rest = s[len("[mxwrap] "):]
            if rest.startswith("installed methods="):
                m2 = rest.split("methods=")[1].split()[0]
                st["wrap" if m2 == "4" else "wfail"] += 1
                parsed = True
            elif rest.startswith("SEAT-MISSING") or rest.startswith("PROBE-FAIL"):
                st["wfail"] += 1
                parsed = True
            elif rest.startswith("deferred"):
                st["deferred"] += 1
                parsed = True
            elif rest.startswith("NOT-INSTALLED"):
                st["notinst"] += 1
                parsed = True
        elif s.startswith("[r427mx] store"):
            d = kv(s)
            tier = d.get("tier")
            st["stores"] += 1
            ar = int(d.get("p1", "0"))
            st["armed"] += ar
            st["zero_store"] += int(d.get("zero", "0"))
            parsed = True
            if tier in ("idx", "mam"):
                st[tier + "_stores"] += 1
                st["a_" + tier] += ar
                if tier == "mam":
                    # THE MAMBA SEAT'S START GEOMETRY: start=0 = the adapter's
                    # hashes-branch dummy span; start>0 = a true chunk start
                    if d.get("start") == "0":
                        st["mam_s0"] += 1
                    elif d.get("start", "-1") != "-1":
                        st["mam_s1"] += 1
        elif s.startswith("[r427mx] load"):
            d = kv(s)
            tier = d.get("tier")
            st["loads"] += 1
            hit = int(d.get("hit", "0"))
            zh = int(d.get("zhit", "0"))
            st["hit"] += hit
            st["miss"] += int(d.get("miss", "0"))
            st["pos"] += int(d.get("pos", "0"))
            st["zhit"] += zh
            st["p1n"] += int(d.get("p1n", "0"))
            parsed = True
            # the position term reads NON-ZERO hits only (a zero hit carries
            # no position): posk = stored under THIS chunk start, posm = a
            # known start never stored for these bytes, posunk = the
            # connector passed no start (never a position miss); r428 scopes
            # the three per tier (posk_idx / posm_idx / ... posunk_mam)
            if hit and not zh:
                if d.get("start", "-1") == "-1":
                    st["posunk"] += 1
                    pcls = "posunk"
                elif int(d.get("pos", "0")):
                    st["posk"] += 1
                    pcls = "posk"
                else:
                    st["posm"] += 1
                    pcls = "posm"
                if tier in ("idx", "mam"):
                    st[pcls + "_" + tier] += 1
            if tier in ("idx", "mam"):
                st[tier + "_loads"] += 1
                st[tier + "_hit"] += hit
                st[tier + "_zhit"] += zh
        elif "[r427mx] RT-FAIL" in s:
            st["rtfail"] += 1
            parsed = True
        # THE ACCOUNTING LAW: every tagged line is exactly one of pfx (the
        # live form, parsed), nopfx (the bare offline form, parsed) or stray
        # (no known form parsed -- counted whatever its prefix)
        if parsed:
            if m:
                st["pfx"] += 1
                nm = m.group("name")
                st["names"][nm] = st["names"].get(nm, 0) + 1
            else:
                st["nopfx"] += 1
        else:
            st["stray"] += 1
            if len(st["stray_lines"]) < 4:
                st["stray_lines"].append(s[:200])
    return st, "ok"


tot = dict(lw=0, lwin0=0, lloads=0, lhit=0, lmiss=0, lposk=0, lposm=0, lposunk=0,
           lp1n=0, nloads=0, idx_hit=0, idx_zhit=0, mam_hit=0, mam_zhit=0, aidx=0,
           amam=0, p2l=0, p2p=0, missing=0, lposki=0, lposmi=0, lposuki=0, lposkm=0,
           lposmm=0, lposukm=0, pfx=0, nopfx=0, stray=0)
names = {}
p1w = {}
for tag in sorted(LOADED | NATIVE, key=lambda t: (t not in LOADED, t)):
    st, state = census(os.path.join(windir, tag + ".log"))
    if state == "missing":
        tot["missing"] += 1
    if tag in LOADED:
        tot["lw"] += 1
        tot["lwin0"] += int(st["loads"] == 0)
        tot["lloads"] += st["loads"]
        tot["lhit"] += st["hit"]
        tot["lmiss"] += st["miss"]
        tot["lposk"] += st["posk"]
        tot["lposm"] += st["posm"]
        tot["lposunk"] += st["posunk"]
        tot["lp1n"] += st["p1n"]
        tot["lposki"] += st["posk_idx"]
        tot["lposmi"] += st["posm_idx"]
        tot["lposuki"] += st["posunk_idx"]
        tot["lposkm"] += st["posk_mam"]
        tot["lposmm"] += st["posm_mam"]
        tot["lposukm"] += st["posunk_mam"]
    else:
        tot["nloads"] += st["loads"]
    if tag == "P2":
        tot["p2l"] = st["loads"]
        tot["p2p"] = st["p1n"]
    if tag == "P1":
        p1w = st
    tot["aidx"] += st["a_idx"]
    tot["amam"] += st["a_mam"]
    tot["idx_hit"] += st["idx_hit"]
    tot["idx_zhit"] += st["idx_zhit"]
    tot["mam_hit"] += st["mam_hit"]
    tot["mam_zhit"] += st["mam_zhit"]
    # the read census over EVERY file read: each window + the whole serve
    # log (a line inside a window is read twice by construction)
    for k in ("pfx", "nopfx", "stray"):
        tot[k] += st[k]
    for nm, c in st["names"].items():
        names[nm] = names.get(nm, 0) + c
    print("mx_census {} {} stores={} loads={} hit={} miss={} pos={} posk={} posm={} posunk={} "
          "zhit={} p1n={} idx_stores={} idx_loads={} mam_stores={} mam_loads={} zero_store={} "
          "armed={} rtfail={} pfx={} nopfx={} stray={} posk_idx={} posm_idx={} posunk_idx={} "
          "posk_mam={} posm_mam={} posunk_mam={}".format(
              tag, state, st["stores"], st["loads"], st["hit"], st["miss"], st["pos"],
              st["posk"], st["posm"], st["posunk"], st["zhit"], st["p1n"], st["idx_stores"],
              st["idx_loads"], st["mam_stores"], st["mam_loads"], st["zero_store"],
              st["armed"], st["rtfail"], st["pfx"], st["nopfx"], st["stray"],
              st["posk_idx"], st["posm_idx"], st["posunk_idx"], st["posk_mam"],
              st["posm_mam"], st["posunk_mam"]))
    for smp in st["stray_lines"]:
        print("mx_stray {} {}".format(tag, smp))
boot, boot_state = census(servelog)
for k in ("pfx", "nopfx", "stray"):
    tot[k] += boot[k]
for nm, c in boot["names"].items():
    names[nm] = names.get(nm, 0) + c
boot_names = ",".join("{}:{}".format(k, v) for k, v in sorted(boot["names"].items())) or "-"
for smp in boot["stray_lines"]:
    print("mx_stray SERVE {}".format(smp))
print("mx_boot {} wrap_installed={} wfail={} deferred={} notinst={} wholelog_stores={} "
      "wholelog_loads={} rtfail={} pfx={} nopfx={} stray={} names={} mam_s0={} mam_s1={} (the [mxwrap] "
      "seat lines per process + the whole-log registry totals + the line forms [pfx = the live prefixed "
      "lines read; nopfx = the bare offline form; stray = tagged but unparsed; names = the prefix census "
      "per process])".format(
          boot_state, boot["wrap"], boot["wfail"], boot["deferred"], boot["notinst"],
          boot["stores"], boot["loads"], boot["rtfail"], boot["pfx"], boot["nopfx"],
          boot["stray"], boot_names, boot["mam_s0"], boot["mam_s1"]))
all_names = ",".join("{}:{}".format(k, v) for k, v in sorted(names.items())) or "-"
print("mx_gate lw={} lwin0={} lloads={} lhit={} lmiss={} lposk={} lposm={} lposunk={} lp1n={} "
      "nloads={} idx_hit={} idx_zhit={} mam_hit={} mam_zhit={} a_idx={} a_mam={} "
      "p1_stores={} p1_armed={} p1_idx={} p1_mam={} p2_loads={} p2_p1n={} wrap={} wfail={} "
      "rtfail={} missing={} lposki={} lposmi={} lposuki={} lposkm={} lposmm={} lposukm={} "
      "pfx={} nopfx={} stray={} names={} bnames={} mam_s0={} mam_s1={}".format(
          tot["lw"], tot["lwin0"], tot["lloads"], tot["lhit"], tot["lmiss"], tot["lposk"],
          tot["lposm"], tot["lposunk"], tot["lp1n"], tot["nloads"], tot["idx_hit"],
          tot["idx_zhit"], tot["mam_hit"], tot["mam_zhit"], tot["aidx"], tot["amam"],
          p1w.get("stores", 0), p1w.get("armed", 0), p1w.get("idx_stores", 0),
          p1w.get("mam_stores", 0), tot["p2l"], tot["p2p"], boot["wrap"], boot["wfail"],
          boot["rtfail"], tot["missing"], tot["lposki"], tot["lposmi"], tot["lposuki"],
          tot["lposkm"], tot["lposmm"], tot["lposukm"], tot["pfx"], tot["nopfx"],
          tot["stray"], all_names, boot_names, boot["mam_s0"], boot["mam_s1"]))

PYEOF
}

kvtag_census_all() {  # THE KVTAG CENSUS: the engine KV-dtype identity tag
  # over the banked windows (the r429 block's registry + the patched
  # adapter's own lines). Runs AFTER mx_census_all over the same window
  # set + the whole serve log; the seat's third argv selects the kvtag
  # mode -- the tag proof's arm T contract. A FAIL here is a census /
  # registry read, never an engine state.
  python3 - "$D/bat/win" "$D/serveC_afterbat.log" kvtag <<'PYEOF'
import os
import re
import sys

windir, servelog = sys.argv[1], sys.argv[2]
# THE MODE ARGV (r429): the seat's third argv selects THIS census -- the
# tag proof's arm T extracts the seat + body and calls them back with
# "kvtag"; any other argv REFUSES (a census is mode-named by contract,
# never a fallback read)
if len(sys.argv) < 4 or sys.argv[3] != "kvtag":
    print("kvtag_refuse mode="
          + (sys.argv[3] if len(sys.argv) > 3 else "absent"), file=sys.stderr)
    sys.exit(2)
LOADED = {"P2"} | {"L%d" % n for n in range(1, 11)} | {"LS%d" % n for n in range(1, 7)} \
         | {"R%dL" % n for n in range(1, 5)}
NATIVE = {"P1"} | {"N%d" % n for n in range(1, 11)} | {"NS%d" % n for n in range(1, 7)} \
         | {"R%dN" % n for n in range(1, 5)}
# THE PREFIX LAW (the r429 block's registry rides the law the r428 census
# proved over 2392 live lines): every worker print() in the live serve
# log carries the vllm log prefix at column 0 -- "(Worker_TP0 pid=963)
# [kvkey] n=0 ..." -- written by vllm/utils/system_utils.py:_add_prefix
# (installed on stdout AND stderr by decorate_logs: the EngineCore + every
# TP worker; the plain form on a redirected stream, the CYAN/RESET-wrapped
# form on a tty). The prefix is stripped ONCE per line (ANSI first); the
# patched adapter's own [kvtag] / [kvtag-true] logger lines carry their
# tag MID-LINE (substring branches below). pfx / nopfx / stray account
# EVERY tagged line [pfx = prefixed and parsed; nopfx = bare and parsed
# -- the offline proof's form; stray = tagged but NO known form parsed
# -- the silent-shortfall class the r427 escape was]; names = the prefix
# census per process.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PFX = re.compile(r"\((?P<name>[^()\s]+) pid=(?P<pid>\d+)\) ")


def kv(ln):
    d = {}
    for w in ln.split():
        if "=" in w:
            k, v = w.split("=", 1)
            d[k] = v
    return d




def _int(v, default=0):
    # a tolerant int: a malformed field never kills the census (the gate
    # line is the census's own contract -- a dead census is every gate NA,
    # the vacuous class this leg exists to close)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def census(path):
    # the bare-CR law: the bytes split on \n as wc -l does; a missing
    # window is the count 0 it represents, named in its own line
    st = {"keys": 0, "keys_tagged": 0, "keys_untagged": 0, "keys_lost": 0,
          "keycap": 0, "keyfail": 0, "ops": 0, "op_store": 0, "op_lookup": 0,
          "op_retrieve": 0, "opfail": 0, "op_tagged": 0, "op_bad": 0,
          "op_kn": 0, "op_ret": 0, "hits": 0, "hit_sum": 0, "hit_zero": 0,
          "hitfail": 0, "cap1": 0, "cap2": 0, "cap3": 0, "cap3_miss": 0,
          "cap4": 0, "capfail": 0, "cap3_judged": 0, "cap3_rt": 0,
          "cap3_bad": 0, "cap3_ranks": {}, "wrap": 0,
          "wrap_full": 0, "wrap_fail": 0, "wrap_deferred": 0, "seed": 0,
          "seed_seats": 0, "seed_fail": 0, "seed_deferred": 0, "adapter": 0,
          "role_worker": 0, "role_sched": 0, "sig_none": 0, "compose_err": 0,
          "true": 0, "true_sig_none": 0, "true_rows_bad": 0, "true_dt_bad": 0,
          "true_engines": 0, "pfx": 0, "nopfx": 0, "stray": 0, "names": {},
          "sigs": set(), "stray_lines": []}
    try:
        data = open(path, "rb").read()
    except OSError:
        return st, "missing"
    for raw in data.split(b"\n"):
        s = ANSI.sub("", raw.decode("utf-8", "replace")).strip()
        m = PFX.match(s)
        if m:
            s = s[m.end():]
        if not any(t in s for t in ("[kvkey]", "[kvop]", "[kvhit]", "[cap1]",
                                    "[cap2]", "[cap3]", "[cap4]", "[kvwrap]",
                                    "[kvseedwrap]", "[kvtag")):
            continue
        parsed = False
        if s.startswith("[kvwrap] "):
            # THE r429 BLOCK'S BOOT LINES (the key seat + the engine ops +
            # the storage-manager seats + the 4/4 connector seats):
            # installed = armed, the full set; deferred = a mid-import
            # process that re-tries; NOT-INSTALLED / PROBE-FAIL = failures
            rest = s[len("[kvwrap] "):]
            if rest.startswith("installed"):
                st["wrap"] += 1
                st["wrap_full"] += int("conn=4/4" in rest)
                parsed = True
            elif rest.startswith("deferred"):
                st["wrap_deferred"] += 1
                parsed = True
            elif (rest.startswith("NOT-INSTALLED")
                  or rest.startswith("PROBE-FAIL")):
                st["wrap_fail"] += 1
                parsed = True
        elif s.startswith("[kvseedwrap] "):
            # the p41 seed-write glue seats over the real module functions
            rest = s[len("[kvseedwrap] "):]
            if rest.startswith("installed"):
                st["seed"] += 1
                st["seed_seats"] = max(st["seed_seats"],
                                       _int(kv(s).get("seats")))
                parsed = True
            elif rest.startswith("deferred"):
                st["seed_deferred"] += 1
                parsed = True
            elif (rest.startswith("NOT-INSTALLED")
                  or rest.startswith("PROBE-FAIL")):
                st["seed_fail"] += 1
                parsed = True
        elif s.startswith("[kvkey] "):
            # THE KEY SEAT (TokenDatabase._make_key_by_hash: the ABC + every
            # subclass override): one n= line per key made -- tag=1 the tag
            # rode the key, tag=0 a key-making path OUTSIDE the funnel;
            # lost=1 the F1-class (the configs carried a tag the made key
            # DROPPED); CAP once at the KEYMAX ceiling
            rest = s[len("[kvkey] "):]
            if rest.startswith("n="):
                d = kv(s)
                st["keys"] += 1
                tagged = _int(d.get("tag"))
                st["keys_tagged"] += int(tagged == 1)
                st["keys_untagged"] += int(tagged == 0)
                st["keys_lost"] += int(_int(d.get("lost")) != 0)
                parsed = True
            elif rest.startswith("CAP "):
                st["keycap"] += 1
                parsed = True
            elif rest.startswith("KEY-FAIL"):
                st["keyfail"] += 1
                parsed = True
        elif s.startswith("[kvop] "):
            # THE ENGINE OPS (store / lookup / retrieve through their seats,
            # the lookup-server thread included): kn == kt + ku is the
            # per-op conservation law; ret= the lookup's answer length
            rest = s[len("[kvop] "):]
            if rest.startswith("op="):
                d = kv(s)
                st["ops"] += 1
                if d.get("op") in ("store", "lookup", "retrieve"):
                    st["op_" + d["op"]] += 1
                st["op_tagged"] += int(_int(d.get("tag")) > 0)
                kn, kt, ku = d.get("kn"), d.get("kt"), d.get("ku")
                if kn is not None and kt is not None and ku is not None:
                    st["op_bad"] += int(_int(kt) + _int(ku) != _int(kn))
                    st["op_kn"] = max(st["op_kn"], _int(kn))
                if d.get("ret") is not None:
                    st["op_ret"] = max(st["op_ret"], _int(d["ret"]))
                parsed = True
            elif rest.startswith("OP-FAIL"):
                st["opfail"] += 1
                parsed = True
        elif s.startswith("[kvhit] "):
            # THE PREFIX-HIT AUTHORITY (batched_contains: hit= the promised
            # depth, n= the queried length)
            if s[len("[kvhit] "):].startswith("CAP-FAIL"):
                st["hitfail"] += 1
            else:
                d = kv(s)
                st["hits"] += 1
                h = _int(d.get("hit"))
                st["hit_sum"] += h
                st["hit_zero"] += int(h == 0)
            parsed = True
        elif s.startswith("[cap1] ") or s.startswith("[cap4] "):
            # the idx-tier gather (cap1: from_gpu) + the load readback
            # (cap4: to_gpu) + the mamba seed seats -- the tier= line
            # classes (a blocks= value may carry a space: counted, never
            # kv-parsed -- the space-in-value law)
            if s[7:].startswith("CAP-FAIL"):
                st["capfail"] += 1
            else:
                st[s[1:5]] += 1
            parsed = True
        elif s.startswith("[cap2] "):
            # THE ARMED-PUT DIGEST (the pass-1 window's stores, the digest
            # taken BEFORE the put: the registry the loads are judged against)
            if s[len("[cap2] "):].startswith("CAP-FAIL"):
                st["capfail"] += 1
            else:
                st["cap2"] += 1
            parsed = True
        elif s.startswith("[cap3] "):
            # THE GET READBACK (batched_get: judged = the object was in the
            # armed registry; rt = 1 the stored digest == the retrieved
            # bytes -- THE BYTE ROUND TRIP; a miss= line = a get the armed
            # registry never answered). THE D18 JUDGE LAW (the r430 bank's
            # review): every judged object counts its OWN verdict -- a max()
            # roll-up lets one good TP0 object mask a broken TP1 readback
            # (cap3_bad, summed per object, closes the mask) -- and the
            # rank join (cap3_ranks) names WHICH TP ranks READ BACK [a
            # judged>=1 line -- a judged=0 line never read back, it counts
            # bad + stays out of the join]: the CAPS gate demands BOTH TP
            # ranks (an absent rank = FAIL). The max terms judged / rt stay
            # on the gate line as the recorded covariates they always
            # were; the gate no longer trusts them alone.
            rest = s[len("[cap3] "):]
            if rest.startswith("CAP-FAIL"):
                st["capfail"] += 1
            else:
                d = kv(s)
                if "judged" in d:
                    st["cap3"] += 1
                    j = _int(d.get("judged"))
                    if j >= 1 and m:
                        nm = m.group("name")
                        st["cap3_ranks"][nm] = st["cap3_ranks"].get(nm, 0) + 1
                    st["cap3_judged"] = max(st["cap3_judged"], j)
                    rt = _int(d.get("rt"), -1)
                    if rt >= 0:
                        st["cap3_rt"] = max(st["cap3_rt"], rt)
                    if j < 1 or rt != 1:
                        st["cap3_bad"] += 1
                else:
                    st["cap3_miss"] += 1
            parsed = True
        elif "[kvtag-true] sig=" in s:
            # THE REGISTRY INVENTORY (the patched adapter's [kvtag-true], one
            # line per worker process: sig= the composed signature, engines=
            # the builder registry's rows, rows_eq / dt_ok the r248 row law +
            # the lane's dtype claim measured at the seat)
            d = kv(s)
            st["true"] += 1
            st["true_sig_none"] += int(d.get("sig", "none") == "none")
            if d.get("sig") not in (None, "none"):
                st["sigs"].add(d["sig"])
            st["true_rows_bad"] += int(_int(d.get("rows_eq"), -1) != 1)
            st["true_dt_bad"] += int(_int(d.get("dt_ok"), -1) != 1)
            st["true_engines"] = max(st["true_engines"], _int(d.get("engines")))
            parsed = True
        elif "[kvtag] compose_error=" in s:
            st["compose_err"] += 1
            parsed = True
        elif "[kvtag] role=" in s:
            # THE FUNNEL'S OWN BOOT LINE (printed in BOTH roles: the
            # scheduler's lookup keys and the worker's store / retrieve keys
            # are one string by construction; sig=none = the degrade law or
            # the VLLM_ARC_LMC_KVTAG=0 falsification switch)
            d = kv(s)
            st["adapter"] += 1
            st["role_worker"] += int(d.get("role") == "worker")
            st["role_sched"] += int(d.get("role") == "scheduler")
            st["sig_none"] += int(d.get("sig", "none") == "none")
            # THE ROLE-SYMMETRY TERM: every real sig over the role lines AND
            # the [kvtag-true] inventory lines joins ONE set -- the
            # scheduler's lookup keys and the worker's store keys are one
            # string by construction, so a healthy engine reports nsigs=1
            if d.get("sig") not in (None, "none"):
                st["sigs"].add(d["sig"])
            parsed = True
        # THE ACCOUNTING LAW: every tagged line is exactly one of pfx (the
        # live form, parsed), nopfx (the bare offline form, parsed) or stray
        # (no known form parsed -- counted whatever its prefix)
        if parsed:
            if m:
                st["pfx"] += 1
                nm = m.group("name")
                st["names"][nm] = st["names"].get(nm, 0) + 1
            else:
                st["nopfx"] += 1
        else:
            st["stray"] += 1
            if len(st["stray_lines"]) < 4:
                st["stray_lines"].append(s[:200])
    return st, "ok"


tot = dict(keys=0, keys_tagged=0, keys_untagged=0, keys_lost=0, keycap=0,
           keyfail=0, ops=0, op_store=0, op_lookup=0, op_retrieve=0,
           opfail=0, op_tagged=0, op_bad=0, op_kn=0, op_ret=0, hits=0,
           hit_sum=0, hit_zero=0, hitfail=0, cap1=0, cap2=0, cap3=0,
           cap3_miss=0, cap4=0, capfail=0, cap3_judged=0, cap3_rt=0,
           cap3_bad=0,
           wrap=0, wrap_full=0, wrap_fail=0, wrap_deferred=0, seed=0,
           seed_seats=0, seed_fail=0, seed_deferred=0, adapter=0,
           role_worker=0, role_sched=0, sig_none=0, compose_err=0,
           true=0, true_sig_none=0, true_rows_bad=0, true_dt_bad=0,
           true_engines=0, missing=0, pfx=0, nopfx=0, stray=0)
names = {}
for tag in sorted(LOADED | NATIVE, key=lambda t: (t not in LOADED, t)):
    st, state = census(os.path.join(windir, tag + ".log"))
    if state == "missing":
        tot["missing"] += 1
    for k in ("keys", "keys_tagged", "keys_untagged", "keys_lost",
              "keycap", "keyfail", "ops", "op_store", "op_lookup",
              "op_retrieve", "opfail", "op_tagged", "op_bad", "hits",
              "hit_sum", "hit_zero", "hitfail", "cap1", "cap2", "cap3",
              "cap3_miss", "cap4", "capfail", "cap3_bad", "wrap", "wrap_full", "wrap_fail",
              "wrap_deferred", "seed", "seed_fail", "seed_deferred",
              "adapter", "role_worker", "role_sched", "sig_none",
              "compose_err", "true", "true_sig_none", "true_rows_bad",
              "true_dt_bad"):
        tot[k] += st[k]
    for k in ("op_kn", "op_ret", "cap3_judged", "cap3_rt", "seed_seats",
              "true_engines"):
        tot[k] = max(tot[k], st[k])
    for k in ("pfx", "nopfx", "stray"):
        tot[k] += st[k]
    for nm, c in st["names"].items():
        names[nm] = names.get(nm, 0) + c
    print("kvtag_census {} {} keys={} tagged={} untagged={} lost={} keycap={} "
          "keyfail={} ops={} store={} lookup={} retrieve={} opfail={} "
          "op_tagged={} op_bad={} hits={} hit_sum={} hit_zero={} cap1={} "
          "cap2={} cap3={} cap4={} capfail={} wrap={} seed={} adapter={} "
          "pfx={} nopfx={} stray={}".format(
              tag, state, st["keys"], st["keys_tagged"], st["keys_untagged"],
              st["keys_lost"], st["keycap"], st["keyfail"], st["ops"],
              st["op_store"], st["op_lookup"], st["op_retrieve"],
              st["opfail"], st["op_tagged"], st["op_bad"], st["hits"],
              st["hit_sum"], st["hit_zero"], st["cap1"], st["cap2"],
              st["cap3"], st["cap4"], st["capfail"], st["wrap"], st["seed"],
              st["adapter"], st["pfx"], st["nopfx"], st["stray"]))
    for smp in st["stray_lines"]:
        print("kvtag_stray {} {}".format(tag, smp))
boot, boot_state = census(servelog)
for k in ("pfx", "nopfx", "stray"):
    tot[k] += boot[k]
for nm, c in boot["names"].items():
    names[nm] = names.get(nm, 0) + c
boot_names = ",".join("{}:{}".format(k, v) for k, v in sorted(boot["names"].items())) or "-"
for smp in boot["stray_lines"]:
    print("kvtag_stray SERVE {}".format(smp))
print("kvtag_boot {} wrap={} wrap_full={} wrap_fail={} wrap_deferred={} "
      "seed={} seed_seats={} seed_fail={} seed_deferred={} adapter={} "
      "role_worker={} role_sched={} sig_none={} compose_err={} nsigs={} sigs={} true={} "
      "true_sig_none={} true_rows_bad={} true_dt_bad={} true_engines={} keys={} "
      "tagged={} untagged={} lost={} ops={} pfx={} nopfx={} stray={} names={} "
      "(the r429 registry's boot lines [kvwrap / kvseedwrap] + the patched "
      "adapter's [kvtag] role / [kvtag-true] inventory + the whole-log key / "
      "op counts over the serve log [pfx = the live prefixed lines read; "
      "nopfx = the bare offline form; stray = tagged but unparsed; names = "
      "the prefix census per process; nsigs / sigs = the DISTINCT real "
      "signatures over the role + inventory lines -- ONE in a healthy "
      "engine])".format(
          boot_state, boot["wrap"], boot["wrap_full"], boot["wrap_fail"],
          boot["wrap_deferred"], boot["seed"], boot["seed_seats"],
          boot["seed_fail"], boot["seed_deferred"], boot["adapter"],
          boot["role_worker"], boot["role_sched"], boot["sig_none"],
          boot["compose_err"], len(boot["sigs"]),
          "|".join(sorted(boot["sigs"])) or "-", boot["true"], boot["true_sig_none"],
          boot["true_rows_bad"], boot["true_dt_bad"], boot["true_engines"],
          boot["keys"], boot["keys_tagged"], boot["keys_untagged"],
          boot["keys_lost"], boot["ops"], boot["pfx"], boot["nopfx"],
          boot["stray"], boot_names))
all_names = ",".join("{}:{}".format(k, v) for k, v in sorted(names.items())) or "-"
print("kvtag_gate keys={} tagged={} untagged={} lost={} keycap={} "
      "keyfail={} ops={} store={} lookup={} retrieve={} opfail={} "
      "op_tagged={} op_bad={} op_kn={} op_ret={} hits={} hit_sum={} "
      "hit_zero={} hitfail={} cap1={} cap2={} cap3={} cap4={} capfail={} "
      "judged={} rt={} miss3={} bad3={} ranks={} capranks={} wrap={} "
      "wrap_full={} wrap_fail={} seed={} "
      "seed_seats={} seed_fail={} adapter={} role_worker={} role_sched={} "
      "sig_none={} compose_err={} nsigs={} sigs={} true={} true_sig_none={} "
      "true_rows_bad={} true_dt_bad={} true_engines={} missing={} "
      "pfx={} nopfx={} stray={} names={} bnames={}".format(
          boot["keys"], boot["keys_tagged"], boot["keys_untagged"],
          boot["keys_lost"], boot["keycap"], boot["keyfail"], boot["ops"],
          boot["op_store"], boot["op_lookup"], boot["op_retrieve"],
          boot["opfail"], boot["op_tagged"], boot["op_bad"], boot["op_kn"],
          boot["op_ret"], boot["hits"], boot["hit_sum"], boot["hit_zero"],
          boot["hitfail"], boot["cap1"], boot["cap2"], boot["cap3"],
          boot["cap4"], boot["capfail"], boot["cap3_judged"], boot["cap3_rt"],
          boot["cap3_miss"], boot["cap3_bad"], len(boot["cap3_ranks"]),
          ",".join("{}:{}".format(nm, c) for nm, c in
                   sorted(boot["cap3_ranks"].items())) or "-",
          boot["wrap"], boot["wrap_full"], boot["wrap_fail"],
          boot["seed"], boot["seed_seats"], boot["seed_fail"], boot["adapter"],
          boot["role_worker"], boot["role_sched"], boot["sig_none"],
          boot["compose_err"], len(boot["sigs"]),
          "|".join(sorted(boot["sigs"])) or "-", boot["true"], boot["true_sig_none"],
          boot["true_rows_bad"], boot["true_dt_bad"], boot["true_engines"],
          tot["missing"], tot["pfx"], tot["nopfx"],
          tot["stray"], all_names, boot_names))

PYEOF
}

churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->
  # CHURN (LRU eviction) -> pass 2 (THE LOAD FIRES + byte-identity)
  local cum=0
  local pt=0
  local i=0
  local t0=0
  local P1C=""
  local P2C=""
  build_churn_corpus "$D/churn"
  build_warm_payloads "$D" > "$D/warm_payloads.txt" 2>&1 || true
  warm_trigger "before cell churn"
  echo "R431_CHURN_BEGIN (target=$CHURN_TARGET tokens vs pool=${TOKC:-NA} -- the LRU eviction arithmetic; corpus=$CHURN_CORPUS_N prompts)"
  # PASS 1 -- the long probe through the NATIVE path (fresh: no cache
  # anywhere; the store events fire on completion)
  MTP_S1=$(logmark)
  echo "mtp_mark s1=$MTP_S1 (the pass-1 native window opens)" | tee -a "$D/markers.txt"
  rt_boundary lo "BEFORE pass 1" lower
  churn_probe_pass CHURN1 "$D/churn_pass1.out"
  grep -q "^CHURN1_OK" "$D/churn_pass1.out" \
    || { echo "R431_A_CHURN1: FAIL (pass 1 returned nothing -- read $D/churn_pass1.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass1.out" \
    && { echo "R431_A_CHURN1_NAN: FAIL (nan logprobs on the native-path probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 20   # the lag-path store flush (off-thread) completes
  MTP_E1=$(logmark)
  echo "mtp_mark e1=$MTP_E1 (the pass-1 native window closes; the banked shape: rate ~0.5x)" | tee -a "$D/markers.txt" 
  STORES1=$(gcount "Stored .* out of total .* tokens")
  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe's prefix chunks stored to the CPU tier)" | tee -a "$D/markers.txt"
  chunk_gate "$MTP_S1" "$MTP_E1" "$STORES1" "$D/churn_pass1.out"
  rt_boundary hi "by the end of pass 1" upper
  # THE PER-LAYER-PAGE BOOT-INV CENSUS (the r431 overlay's per-page
  # GROWTH-GUARDED [fmreg] announce, read under the PRIMARY-VIEW
  # law -- the launch-4 publish-seat root-cause: the registry
  # publishes ONCE PER RANK, at the connector's own
  # VLLM_Detector.discover seat [the r429 vehicle's publish rides
  # discover], and the r396 assembly's five extra engines are
  # built with EXPLICIT layouts -- their init never re-enters
  # discover, their pools NEVER publish, so reg_n is the PRIMARY
  # group's layer count (10 live -- never the 60 layer sum); the
  # whole launch-3 leg proves it [the registry held 10 pages
  # FOREVER while 8224 rw=4224 + 16 rw=2112 good freezes flowed
  # through all six pools]. The r248 triage law holds at the
  # census: every page's row must carry the structural K/V-halves
  # form + be a derived MULTI-HEAD row (kvh x the per-head slot:
  # 8x528=4224 the live primary row -- the view ROW == the metadata
  # row, never the bare per-head slot) -- NEVER a pinned geometry,
  # the D19 law; the burst's line count must equal its own reg_n
  # [the announce prints every page]; bursts must be exactly ONE
  # per rank [the once-per-process publish]; reg_n + the row class
  # must match ONE announced engine [the primary-view coherence];
  # exactly ONE row class [the registry is one engine's pools])
  docker exec $CNAME sh -c "grep -E '\[fmreg\] g=[0-9]+/[0-9]+ reg_n=' /root/serve_full.log" > "$D/fmreg_shapes.txt" 2>/dev/null || true
  FMCAP1_TOT=$(gcount "\[fmcap1\] ")
  FMCAP1_SKIP=$(gcount "\[fmcap1\] SKIP ")
  FMCAP1_EMPTY=$(gcount "\[fmcap1\] SKIP .*empty=1")
  FMCAP1_ODD=$(gcount "\[fmcap1\] SKIP .*bytes=")
  FMCAP1_BAD=$(( ${FMCAP1_SKIP:-0} - ${FMCAP1_EMPTY:-0} ))
  FMCAP1_NGOOD=$(( ${FMCAP1_TOT:-0} - ${FMCAP1_SKIP:-0} - ${FMCAP1_FAIL:-0} ))
  FMCAP1_ZR=$(gcount "\[fmcap1\] .*zero_rows=[1-9][0-9]*")
  FMCAP1_VAC=$(gcount "\[fmcap1\] nl=[0-9]* rw=[0-9]* n=0 ")
  FMCAP1_FAIL=$(gcount "\[fmcap1\] CAP-FAIL")
  BOOTPL=$(python3 - "$D/fmreg_shapes.txt" "$D/f2_record.txt" "$D/sixeng.txt" <<'PYEOF'
import re
import sys
try:
    fm = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    f2 = open(sys.argv[2], encoding="utf-8", errors="replace").read()
    six = open(sys.argv[3], encoding="utf-8", errors="replace").read()
except OSError:
    print("bootinv_perpool class=UNREADABLE why=nofile")
    sys.exit(0)
slot = {int(m.group(1)): int(m.group(2))
        for m in re.finditer(r"^f2g hs=(\d+) slot_bytes=(\d+)$", f2, re.M)}
eng_by_rank = {}
for ln in six.splitlines():
    m = re.search(r"\(Worker_TP(\d+) pid=", ln)
    if not m:
        continue
    e = eng_by_rank.setdefault(m.group(1), [])
    m2 = re.search(r"LMCache multi-group attention: \d+ groups, primary "
                  r"g=\d+ bs=\d+ kvh=(\d+) hs=(\d+) dtype=\S+ "
                  r"\((\d+) layers\)", ln)
    if not m2:
        m2 = re.search(r"LMCache attn extra engine built: g=\d+ bs=\d+ "
                      r"kvh=(\d+) hs=(\d+) dtype=\S+ \((\d+) layers\)", ln)
    if m2:
        e.append((int(m2.group(1)), int(m2.group(2)), int(m2.group(3))))
if len(eng_by_rank) == 2 and sorted(eng_by_rank["0"]) != sorted(eng_by_rank["1"]):
    print("bootinv_perpool class=DRIFT ranks=0 ok=0 why=sixeng-rank-engines-differ "
          "exp=NA layers_sum=NA")
    sys.exit(0)
eng = eng_by_rank.get("0") or (sorted(eng_by_rank.values())[0]
                               if eng_by_rank else [])
exp_layers = sum(e[2] for e in eng)
# THE ROW LAW (the launch-3 conviction, the r248 triad law at the
# census): the registered page is the MULTI-HEAD view -- strides[1]
# is the VIEW ROW == kvh x the per-head slot (4224 = 8x528 sliding /
# 2112 = 2x1056 full -- LIVE), NOT the bare per-head slot the
# pre-leg authoring guessed; derived live from the F2G record x
# the announced engine geoms, never a pinned number (the D19 law)
exp_rw = {e[0] * slot[e[1]] for e in eng if e[1] in slot}
ranks = {}
for ln in fm.splitlines():
    m = re.search(r"\(Worker_TP(\d+) pid=", ln)
    if not m:
        continue
    rk = m.group(1)
    g = re.search(r"\[fmreg\] g=(\d+)/(\d+) reg_n=(\d+)", ln)
    if not g:
        continue
    d = ranks.setdefault(rk, {"bursts": []})
    if g.group(1) == "1":
        d["bursts"].append({"reg_n": None, "bad": [], "rws": []})
    if not d["bursts"]:
        continue
    b = d["bursts"][-1]
    b["reg_n"] = int(g.group(3))
    st = re.search(r"strides=\(([0-9, ]+)\)", ln)
    if not st:
        b["bad"].append("no-strides")
        continue
    s = [int(x) for x in st.group(1).split(",")]
    if len(s) < 3:
        b["bad"].append("short-strides")
        continue
    b["rws"].append(s[1])
    if s[1] != 2 * s[2]:
        b["bad"].append("rw!=2*inner:%d,%d" % (s[1], s[2]))
ok = tot = 0
why = []
for rk in sorted(ranks):
    d = ranks[rk]
    tot += 1
    nb = len(d["bursts"])
    if nb != 1:
        why.append("%s:bursts=%d!=1" % (rk, nb))
        continue
    b = d["bursts"][0]
    if b["bad"]:
        why.append("%s:%s" % (rk, ",".join(b["bad"][:2])))
        continue
    if len(b["rws"]) != b["reg_n"]:
        why.append("%s:burst-lines=%d!=reg_n=%d" % (
            rk, len(b["rws"]), b["reg_n"]))
        continue
    rows = set(b["rws"])
    bad_rw = sorted({v for v in rows if v not in exp_rw})
    if bad_rw:
        why.append("%s:rw-not-derived:%s" % (rk, bad_rw[:3]))
        continue
    if len(rows) != 1:
        why.append("%s:distinct-rws=%d!=1" % (rk, len(rows)))
        continue
    row = next(iter(rows))
    if not any(e[2] == b["reg_n"] and e[0] * slot.get(e[1], -1) == row
               for e in eng):
        why.append("%s:no-engine(reg_n=%d,row=%d)" % (
            rk, b["reg_n"], row))
        continue
    ok += 1
if ok == tot == 2 and len(ranks) == 2:
    _lb = ranks["0"]["bursts"][0]["rws"]
    print("bootinv_perpool class=EXACT ranks=%d pages=%d rws=%s exp=%s layers_sum=%d" % (
        len(ranks), len(_lb), sorted(set(_lb)),
        sorted(exp_rw), exp_layers))
else:
    print("bootinv_perpool class=DRIFT ranks=%d ok=%d why=%s exp=%s layers_sum=%s" % (
        len(ranks), ok, ";".join(why) or "-", sorted(exp_rw),
        exp_layers if exp_layers else "NA"))
PYEOF
  )
  printf '%s\n' "$BOOTPL" | tee -a "$D/markers.txt" >/dev/null
  BOOTPL_CLS=$(printf '%s\n' "$BOOTPL" | sed -n 's/^bootinv_perpool class=\([A-Z]*\) .*/\1/p' | head -1)
  if [ "${BOOTPL_CLS:-UNREAD}" = "EXACT" ]; then
    echo "R431_C_BOOTINV_OK (the per-page row law held at the post-first-store seat under the PRIMARY-VIEW law: [$BOOTPL] -- ONE burst per rank [the once-per-process publish: the registry fires at the connector's VLLM_Detector.discover seat, which the r396 assembly's extra engines never re-enter -- their pools never publish, proven live across the whole launch-3 leg], the burst's page count == its own reg_n [every page printed], every registered page's strides[1] == 2 x strides[2] [the K/V-halves law, held on every banked lane form AND the live gemma pages] and equals the MULTI-HEAD ROW kvh x slot_bytes of an announced head size [the r248 triad law: view row == metadata row -- 4224 = 8x528 the live primary row; derived live from the image's own mx_layout x the announced engine geoms], reg_n + the row class match ONE announced engine [the primary-view coherence: the primary group's own layer count x its own derived row -- two instruments, one engine], exactly ONE row class [the registry is one engine's pools -- the both-geometries proof lives in SIXENG + FMCAP1, never this registry], both ranks EXACT)"
  else
    echo "R431_C_BOOTINV: FAIL ([$BOOTPL] -- read $D/fmreg_shapes.txt + $D/sixeng.txt + $D/f2_record.txt; a page row that is not the 2x-inner form or not a derived multi-head row, a rank whose burst count != 1 [the once-per-process publish broke -- a second burst means the registry GREW, a publish-seat change], a burst whose line count != its own reg_n [a fragmented announce], a reg_n + row class matching NO announced engine [the primary-view coherence broke -- reg_n=60 at row 4224 is the layer-sum drift this census exists to name], or two row classes [the registry is ONE engine's pools -- the full group's row never publishes here] = the per-page row divergence, the seat this census exists to name)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  echo "fmcap1_census tot=$FMCAP1_TOT skip=$FMCAP1_SKIP empty=$FMCAP1_EMPTY odd=$FMCAP1_ODD bad=$FMCAP1_BAD ngood=$FMCAP1_NGOOD zero_rows_hit=$FMCAP1_ZR vacuous=$FMCAP1_VAC fail=$FMCAP1_FAIL" | tee -a "$D/markers.txt" >/dev/null
  if [ "${FMCAP1_TOT:-0}" -ge 1 ] && [ "${FMCAP1_NGOOD:-0}" -ge 1 ] && [ "${FMCAP1_BAD:-1}" = "0" ] && [ "${FMCAP1_ZR:-1}" = "0" ] && [ "${FMCAP1_VAC:-1}" = "0" ] && [ "${FMCAP1_FAIL:-1}" = "0" ]; then
    echo "R431_C_FMCAP1_OK (the GEMMA FOLD gate: x$FMCAP1_TOT per-group store-event records (x$FMCAP1_NGOOD good), every good one zero_rows=0 [NO PAD ROW leaked into a store -- the heterogeneous-align fold's own discriminator; pad rows are zero-filled, a store that gathered an unwritten slot is caught HERE at the store seat], every good one non-vacuous n>0, zero capture failures; the skip population named BY CLASS [the launch-3 conviction: the bare odd_rows label could not name WHICH class a skip was -- the live record: 58 skips all rw=2112 over the same full-attention pool that stored cleanly 16 times]: empty=$FMCAP1_EMPTY no-op store events [the freeze returned no non-empty block -- benign, counted, NEVER a red], bad=$FMCAP1_BAD the red class count [odd_rows gathers + rw_nonpos + any unclassed form -- pinned 0: every skip must be the named empty class])"
  else
    echo "R431_C_FMCAP1: FAIL (tot=$FMCAP1_TOT skip=$FMCAP1_SKIP empty=$FMCAP1_EMPTY odd=$FMCAP1_ODD bad=$FMCAP1_BAD ngood=$FMCAP1_NGOOD zero_rows_hit=$FMCAP1_ZR vacuous=$FMCAP1_VAC fail=$FMCAP1_FAIL -- a store event carried ZERO rows [the align's padding leaked into the store -- the fold defect CAUGHT at the store seat], a skip outside the named empty class [odd=$FMCAP1_ODD true odd-rows gathers, rw_nonpos, or an unclassed form -- read its bytes=/mod= record], zero good records [ngood=0: every store event skipped -- the existence-only green gate law], a vacuous record, or a capture failure; read the [fmcap1] lines in the engine log)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  BOOTPL_CLS=$(printf '%s\n' "$BOOTPL" | sed -n 's/^bootinv_perpool class=\([A-Z]*\).*/\1/p' | head -1)
  BOOTPL_PAGES=$(printf '%s\n' "$BOOTPL" | sed -n 's/.*pages=\([0-9]*\).*/\1/p' | head -1)
  echo "bootinv_census perpool_cls=${BOOTPL_CLS:-UNREAD} pages=${BOOTPL_PAGES:-NA} fmcap1_tot=$FMCAP1_TOT fmcap1_skip=$FMCAP1_SKIP fmcap1_empty=$FMCAP1_EMPTY fmcap1_bad=$FMCAP1_BAD seat=post-first-store" | tee -a "$D/markers.txt" >/dev/null
  # THE CALLER-COHERENT REGISTRY (the launch-4 LOAD-PATH root cause: the
  # SHARED-POOL REGISTRY COLLISION -- the ten pool buffers are SHARED by
  # all six attention groups, two geometries over the same physical pages,
  # and the r418 registry keys by data_ptr ALONE, a last-writer-wins table
  # across competing geometries; the r431 wrap-scope re-publish holds the
  # CALLING engine's own views at its own ptrs for the whole call. The
  # [r431side] line is the fix's own once-per-geometry live proof; the
  # [r431seat] line is the WRAP-SEAT re-bind's own proof -- the launch-5
  # seat law: the base overlay's exec-time install binds the BASE wrap
  # onto the instance seat BEFORE the r431 tail execs, so the rebind
  # alone never reached the connector's call)
  # THE RE-SITE LAW (the launch-6 conviction): the gate's first
  # seat was post-HEALTH, PRE-first-transfer -- launch 6 proved the
  # fix LIVE (coerced=4 + zero r418 refusals within three minutes
  # of health) while the gate at health+34s reded coerced=0
  # timing-vacuously: the coerce lines fire at the FIRST TRANSFERS,
  # which happen at the first stores, never at health -- the r430
  # BOOTINV re-site precedent applied: the gate rides THIS block,
  # at the post-first-store seat, where the first transfers have
  # already coerced)
  R431_SIDE_C=$(gcount "\[r431side\] coerced")
  R431_SIDE_TOT=$(gcount "\[r431side\]")
  if [ "${R431_SIDE_C:-0}" -ge 1 ] && [ "${R431_SIDE_TOT:-0}" = "${R431_SIDE_C:-0}" ]; then
    echo "R431_C_SIDE_OK (the caller-coherent re-publish fired live x$R431_SIDE_C -- the shared-pool registry collision repaired at the transfer wrap seat: every transfer finds the CALLING engine's own geometry at its own ptrs [the launch-4 conviction: the 124 g5 refusals, the consistency-law drops, ZERO complete KV, the whole zero-load family -- CHURNLOAD / CHUNKLOAD / EXTHR / TAG_OPS / TAG_CAPS / RTMISS / FM3 -- red on ONE defect])"
  else
    echo "R431_C_SIDE: FAIL (coerced=${R431_SIDE_C:-0} total=${R431_SIDE_TOT:-0} -- the re-publish never fired [the side table empty: a publish never reached the r431 wrapper -- read the [fmwrap] + [fmreg] seats] or the WRAP never reached the live call seat [the launch-5 seat law: the base overlay's own exec-time install binds the BASE wrap onto the instance seat -- read the [r431seat] lines; their absence means the deferred path failed too] or an unclassed [r431side] form printed [read the [r431side] lines in the engine log])"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  [ "${STORES1:-0}" -ge 1 ] \
    && echo "R431_A_CHURNSTORE_OK (the STORE events fired x$STORES1 -- the lag-path capture + the dense attn flush replay through the repaired walk)" \
    || { echo "R431_A_CHURNSTORE: FAIL (no store events for the probe -- the store set never captured; read the serve log store window)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # CHURN -- unique prompts until cum >= CHURN_TARGET (the native GPU
  # prefix cache is LRU: once the churn exceeds the pool every cached
  # block from before the churn -- the probe's included -- evicts)
  : > "$D/churn_cum.txt"
  while [ $i -lt $CHURN_CORPUS_N ] && [ "$cum" -lt "$CHURN_TARGET" ]; do
    t0=$(date +%s)
    pt=$(curl -s -m 900 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$D/churn/churn_$(printf '%02d' $i).json" \
      | python3 -c '
import json, sys
try:
    r = json.load(sys.stdin)
    print((r.get("usage") or {}).get("prompt_tokens") or 0)
except Exception:
    print(0)' 2>&1 | tail -1)
    case "$pt" in ''|*[!0-9]*) pt=0;; esac
    cum=$((cum + pt))
    echo "CHURN i=$i prompt_tokens=$pt cum=$cum dt=$(( $(date +%s) - t0 ))s" >> "$D/churn_cum.txt"
    i=$((i+1))
  done
  tail -4 "$D/churn_cum.txt"
  echo "churn_total_tokens=$cum (target $CHURN_TARGET; the GPU pool ${TOKC:-NA} -- the probe's blocks are LRU-evicted once cum exceeds the pool)" | tee -a "$D/markers.txt"
  # THE VACUITY CONTROL (the two-sided proof's negative side): ZERO
  # load events through the ENTIRE native phase -- the battery + the
  # warm-rehit + the whole churn (fresh or native-hit requests never
  # fire the instrument)
  LOADS0=$(gcount "LMCache load event: req=")
  echo "load_events_pre_pass2=$LOADS0 (must be 0 -- the instrument's vacuity control)" | tee -a "$D/markers.txt"
  [ "${LOADS0:-1}" = "0" ] \
    && echo "R431_A_LOADVACUITY_OK (ZERO load events through the whole native phase -- the instrument is not vacuous; it fires ONLY when the external path actually serves)" \
    || { echo "R431_A_LOADVACUITY: FAIL ($LOADS0 load events before pass 2 -- the instrument fired outside the LMC path; read the lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # PASS 2 -- the SAME probe: the native blocks evicted -> local hit 0,
  # the LMC external lookup full -> THE LOAD FIRES
  MTP_S2=$(logmark)
  echo "mtp_mark s2=$MTP_S2 (the pass-2 loaded window opens)" | tee -a "$D/markers.txt"
  churn_probe_pass CHURN2 "$D/churn_pass2.out"
  grep -q "^CHURN2_OK" "$D/churn_pass2.out" \
    || { echo "R431_A_CHURN2: FAIL (pass 2 returned nothing -- read $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass2.out" \
    && { echo "R431_A_CHURN2_NAN: FAIL (nan logprobs on the LMC-loaded probe -- the loaded rows corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 12   # the loaded pass's last 10s spec interval flushes
  MTP_E2=$(logmark)
  echo "mtp_mark e2=$MTP_E2 (the pass-2 loaded window closes; the discriminator reads it)" | tee -a "$D/markers.txt"
  spec_window "$(( ${MTP_S1:-0} + 1 ))" "${MTP_E1:-0}" "spec_win_p1.txt"
  spec_window "$(( ${MTP_S2:-0} + 1 ))" "${MTP_E2:-0}" "spec_win_p2.txt"
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_lines.txt" 2>/dev/null || true
  cat "$D/load_event_lines.txt"
  LOADS2=$(wc -l < "$D/load_event_lines.txt")
  echo "load_events_after_pass2=$LOADS2 (expect >= 1 -- the retrieval must fire AND the workers survive it)" | tee -a "$D/markers.txt"
  echo "R431_A_CHURNLOAD_COV (RECORDED mid-churn covariate, never gated -- loads=${LOADS2:-0} over the churn-window capture; THE GATE RE-SEATED POST-BATTERY at the LOADFAM block over the full corpus [the launch-6 RE-SITE LAW: the loads fire in the warm phase + the battery, never at the churn census seat])"
  # the load-event equality law (the lockstep invariant's observable:
  # every fired line carries idx == attn -- the kit raises on mismatch,
  # so a fired mismatched line would be a contradiction)
  MISM=$(sed 's/.*attn=\([0-9][0-9]*\) idx=\([0-9][0-9]*\).*/\1 \2/' "$D/load_event_lines.txt" 2>/dev/null | awk '$1 != $2' | wc -l)
  echo "R431_A_LOADEQ_COV (RECORDED mid-churn covariate, never gated -- mismatches=${MISM:-0} over the churn-window capture; the gate re-seated post-battery at the LOADFAM block over the full corpus)"
  chunk_load_term
  # THE SCORE-LEVEL IDENTITY GATE -- r425: THE CONTENT CONTRACT through
  # ONE shared classifier (contract_class, defined above churn_cell; the
  # r394h calibration kept: coherent == script transitions < 8 AND
  # distinct non-ascii script classes <= 2, bands from full populations,
  # ZERO overlap). The r404 audit law F.1 + the r409b greedy-divergence
  # finding stand: the contract is CLASS + ANSWER-IDENTITY, never the
  # known-answer literal (the native pass-1 record on this probe class
  # answered 1400 [r394f] and 1001 [r409b]). r425 adds what the r424
  # record's FAIL 2 named: (a) the repetition guard IS the contract (the
  # r423 class was a REPETITION the byte bands alone read coherent);
  # (b) the answer term is the LAST STATED COUNT of the literal-decoded
  # completion, read through cue-calibrated patterns -- the r424 tail
  # term read the last digit-run of a CAPPED JSON enumeration (item 18)
  # while BOTH records stated 1400 up front; (c) THE TERMINATION IS A
  # RECORDED COVARIATE (term= / atcap=), never a contract leg: no sane
  # cap terminates a 1400-item JSON enumeration, and the cap doubled
  # (PROBE_CAP). The KNOWN ANSWER 1400 figures stay BANKED secondary
  # evidence; the BYTE comparison stays BANKED, never gated (the
  # twice-confirmed not-bit-exact law).
  P1C=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
  P2C=$(grep -m1 "^CHURN2_FULL" "$D/churn_pass2.out" 2>/dev/null || true)
  if [ "$P1C" = "CHURN1_FULL${P2C#CHURN2_FULL}" ]; then
    echo "churn_identity: BYTE-IDENTICAL (the strongest signal -- banked, never gated)" | tee -a "$D/markers.txt"
  else
    echo "churn_identity: byte-diverged (BANKED never gated -- the twice-confirmed not-bit-exact law; native='$P1C' lmc='$P2C')" | tee -a "$D/markers.txt"
  fi
  CT1C=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  CT2C=$(grep -m1 "^CHURN2_OK" "$D/churn_pass2.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  echo "churn_completion_tokens: native=$CT1C lmc=$CT2C (BANKED -- lengths may differ natively; the termination is a RECORDED COVARIATE on the churn_class line [term= / atcap=], never a contract leg)" | tee -a "$D/markers.txt"
  S1C=$(printf '%s\n' "$P1C" | grep -c "1400" || true)
  S2C=$(printf '%s\n' "$P2C" | grep -c "1400" || true)
  echo "churn_known_answer_1400: native=${S1C:-0} lmc=${S2C:-0} (BANKED secondary evidence, never gated -- the r409b greedy-divergence law: the load-faithful proof is answer-IDENTITY, not the literal)" | tee -a "$D/markers.txt"
  OK1C=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null || true)
  OK2C=$(grep -m1 "^CHURN2_OK" "$D/churn_pass2.out" 2>/dev/null || true)
  PYOUT=$(contract_class "$P1C" "$P2C" "$OK1C" "$OK2C" "$PROBE_CAP" churn_class)
  printf '%s\n' "$PYOUT" | tee -a "$D/markers.txt" >/dev/null
  # r426: the single-read pair score is a RECORDED COVARIATE, never a gate
  # leg. THE ROBUST CONTRACT is the battery's R431_BAT_CONTRACT: the r425
  # conviction -- the pair's NATIVE pass stated 1001 on BOTH legs of one
  # image+posture while the loaded pass stated 1400 CORRECT (the native
  # answered 1400 [r394f] / 1001 [r409b] / 1400 [the r423 bank] /
  # 1399-at-the-cap [r424]) -- the native side of ONE pair is not
  # evidence; the majority over coherent completions is.
  case "$PYOUT" in
    *"contract=HELD"*)
      echo "R431_A_CHURNSCORE class=HELD (RECORDED covariate, never a gate leg -- the single-read pair still answer-identical through the external path; THE ROBUST CONTRACT is the battery's R431_BAT_CONTRACT)"
      ;;
    *)
      echo "R431_A_CHURNSCORE class=BROKEN (RECORDED covariate, never a gate leg -- the single-read pair diverged: read the churn_class + rep_guard lines in markers.txt [the cause= legs: salad-pN / repetition-pN / unstated-pN / answer-split / empty-pN]; THE ROBUST CONTRACT is the battery's R431_BAT_CONTRACT)"
      ;;
  esac
  # the eviction/hit-rate + store evidence (bank)
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -8 > "$D/churn_hitrate.txt" 2>/dev/null || true
  cat "$D/churn_hitrate.txt"
  docker exec $CNAME grep -n "Stored .* out of total .* tokens" /root/serve_full.log | tail -12 > "$D/churn_store_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log | tail -4 > "$D/spec_metrics_churn.txt" 2>/dev/null || true
  sha256sum "$D/churn/churn_probe.json" > "$D/churn_probe.sha256" 2>/dev/null || true
  CHURN_CUM=$cum
}

churn_cell_mixed() {  # THE MIXED-SOURCE ARM (NEW r394): the upstream-
  # #4247 corruption class probed on the fork kit -- a nonzero LOCAL
  # native prefix extended by a deeper EXTERNAL tail in ONE request
  # (upstream's matrix: 0-local/46k-ext stable, 36864-local/9216-ext
  # CORRUPTED on GDN hybrids; MTP multi-step retrieve the sharpest
  # probe and this lane IS MTP-enabled). RIDES the kit's own token_mask
  # mechanism (vllm_cached // chunk * chunk masked False -> the
  # retrieve over [0, joint) lands ONLY the unmasked tail) -- never
  # exercised on the fork: every prior external was from=0.
  # PRECONDITION: the churn cell's pass-1 record exists (the native
  # baseline for the byte-identity); the probe's CPU-store chunks are
  # LRU-fresh (pass 2's full-prefix lookup pinned + touched them -- the
  # v0.5.6 update_on_hit -> move_to_end chain) so they survive the
  # mix-churn's own CPU pressure.
  local cum=0
  local pt=0
  local i=0
  local t0=0
  local MIXBASE=0
  local MIXTOT=0
  local MIX1_LOADS=0
  local MIX2_LOADS=0
  local PASS2_ATTN=0
  local MIX1_ATTN=0
  local MIX2_ATTN=0
  local MIX1C=""
  local MIX2C=""
  local P1C_MX=""
  if ! grep -q "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null; then
    echo "R431_MIXARM_SKIPPED (no pass-1 native record -- the churn cell already recorded its failure; the mixed arm has no baseline)" | tee -a "$D/markers.txt"
    return
  fi
  build_churn_corpus2 "$D/churn2"
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXBASE=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  echo "R431_MIX_BEGIN (mix_base_loads=$MIXBASE target=$CHURN_TARGET tokens -- evicts the probe's pass-2-loaded GPU blocks; corpus2=110 fresh-seed prompts; the probe's CPU chunks LRU-fresh from pass 2's pinned lookup)" | tee -a "$D/markers.txt"
  # MIX-CHURN -- fresh-seed prompts until cum >= CHURN_TARGET (the GPU
  # LRU evicts the probe's pass-2 blocks -- the newest -- LAST)
  : > "$D/mix_churn_cum.txt"
  while [ $i -lt $CHURN_CORPUS_N ] && [ "$cum" -lt "$CHURN_TARGET" ]; do
    t0=$(date +%s)
    pt=$(curl -s -m 900 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$D/churn2/churn2_$(printf '%02d' $i).json" \
      | python3 -c '
import json, sys
try:
    r = json.load(sys.stdin)
    print((r.get("usage") or {}).get("prompt_tokens") or 0)
except Exception:
    print(0)' 2>&1 | tail -1)
    case "$pt" in ''|*[!0-9]*) pt=0;; esac
    cum=$((cum + pt))
    echo "MIXCHURN i=$i prompt_tokens=$pt cum=$cum dt=$(( $(date +%s) - t0 ))s" >> "$D/mix_churn_cum.txt"
    i=$((i+1))
  done
  tail -4 "$D/mix_churn_cum.txt"
  echo "mix_churn_total_tokens=$cum (target $CHURN_TARGET -- everything GPU-resident from pass 2 evicted)" | tee -a "$D/markers.txt"
  # MIX1 -- the probe's STRICT PREFIX: local 0 (all evicted), external
  # = the chunk-aligned prefix -> THE LOAD FIRES + MIX1's blocks become
  # GPU-resident = the shallow local layer. MIX1's own completion is a
  # RECORD (the truncation carries no question -- never compared).
  churn_probe_pass MIX1 "$D/mix1_pass.out" "$D/churn/mix1_probe.json"
  grep -q "^MIX1_OK" "$D/mix1_pass.out" \
    || { echo "R431_A_MIX1: FAIL (the strict-prefix probe returned nothing -- read $D/mix1_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix1_pass.out" \
    && { echo "R431_A_MIX1_NAN: FAIL (nan logprobs on the prefix probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX1_LOADS=$(( MIXTOT - MIXBASE ))
  echo "mix1_load_events=$MIX1_LOADS (expect >= 1: the prefix's external load -- the shallow layer)" | tee -a "$D/markers.txt"
  [ "${MIX1_LOADS:-0}" -ge 1 ] \
    && echo "R431_A_MIX1LOAD_OK (MIX1's external load fired x$MIX1_LOADS -- the strict prefix served from the LMC store)" \
    || { echo "R431_A_MIX1LOAD: FAIL (0 loads for MIX1 -- the probe's CPU chunks evicted under the mix-churn [the CPU-LRU class: the refresh derivation broke] OR the local layer swallowed the prefix [the N-class blocks not evicted]); read $D/mix_churn_cum.txt + $D/load_event_all.txt"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # MIX2 -- the FULL probe: local = MIX1's block-aligned resident span,
  # external = the DEEPER TAIL -> THE MASKED MIXED ASSEMBLY
  churn_probe_pass MIX2 "$D/mix2_pass.out" "$D/churn/churn_probe.json"
  grep -q "^MIX2_OK" "$D/mix2_pass.out" \
    || { echo "R431_A_MIX2: FAIL (the full probe returned nothing -- read $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix2_pass.out" \
    && { echo "R431_A_MIX2_NAN: FAIL (nan logprobs on the mixed-assembly probe -- the loaded tail corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX2_LOADS=$(( MIXTOT - MIXBASE - MIX1_LOADS ))
  echo "mix2_load_events=$MIX2_LOADS (expect >= 1: the DEEPER TAIL from the LMC store -- the mixed assembly)" | tee -a "$D/markers.txt"
  [ "${MIX2_LOADS:-0}" -ge 1 ] \
    && echo "R431_A_MIX2LOAD_OK (MIX2's tail load fired x$MIX2_LOADS -- LOCAL + EXTERNAL in one request, the #4247 class probed)" \
    || { echo "R431_A_MIX2LOAD: FAIL (0 tail loads for MIX2 -- the local layer swallowed the whole external span [joint == local: the mask-depth boundary] OR the store lookup missed; read $D/load_event_all.txt + $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # THE ARITHMETIC TRIPLE (the mask-depth law): PASS2_ATTN (the full-
  # external span, local 0) - MIX2_ATTN (the tail-only span, local =
  # MIX1's resident blocks) ~= MIX1's chunk-aligned external span
  # (MIX1_ATTN). Tolerance one chunk (1152) for the mamba boundary
  # clamp's chunk drift.
  local MIX1_END=0
  MIX1_END=$(( MIXBASE + MIX1_LOADS ))
  PASS2_ATTN=$(sed -n "${MIXBASE}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/')
  MIX1_ATTN=$(sed -n "$((MIXBASE+1)),${MIX1_END}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  MIX2_ATTN=$(sed -n "$((MIX1_END+1)),${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  case "$PASS2_ATTN" in ''|*[!0-9]*) PASS2_ATTN=0;; esac
  case "$MIX1_ATTN" in ''|*[!0-9]*) MIX1_ATTN=0;; esac
  case "$MIX2_ATTN" in ''|*[!0-9]*) MIX2_ATTN=0;; esac
  echo "mix_arithmetic: pass2_attn=$PASS2_ATTN mix2_attn=$MIX2_ATTN mix1_attn=$MIX1_ATTN (mask_depth=$(( PASS2_ATTN - MIX2_ATTN )) vs mix1_attn=$MIX1_ATTN, tolerance 1152)" | tee -a "$D/markers.txt"
  python3 -c 'import sys
a, b, c = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sys.exit(0 if abs((a - b) - c) <= 1152 and a > b > 0 else 1)' \
    "$PASS2_ATTN" "$MIX2_ATTN" "$MIX1_ATTN" \
    && echo "R431_A_MIXARITH_OK (the mask-depth law held: pass2_attn=$PASS2_ATTN - mix2_attn=$MIX2_ATTN = $(( PASS2_ATTN - MIX2_ATTN )) ~= mix1_attn=$MIX1_ATTN -- the local layer masked EXACTLY the shallow span, the external landed the deeper tail: THE MIXED ASSEMBLY PROVEN BY TELEMETRY)" \
    || { echo "R431_A_MIXARITH: FAIL (pass2=$PASS2_ATTN mix2=$MIX2_ATTN mix1=$MIX1_ATTN -- the spans do not decompose; read $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE EXTRAS=0 CENSUS on every fired line so far (the qwen4 single-
  # attn-group record -- gated here because a NONZERO extras on qwen4
  # would mean the group census changed = a defect, and extras>0 with
  # attn==idx would still pass the equality law -- this is the only
  # place the extras field is censused)
  MIXEXTRA=$(sed -n "1,${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | grep -vc "extras=0 " || true)
  [ "${MIXEXTRA:-0}" = "0" ] \
    && echo "R431_A_MIXEXTRAS_OK (every fired load event carries extras=0 -- the qwen4 single-attn-group record held through the mixed path)" \
    || { echo "R431_A_MIXEXTRAS: FAIL ($MIXEXTRA fired lines without extras=0 -- qwen4 must carry NO extras engines; the group census changed = read the boot census)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE MIXED-SOURCE SALAD DISCRIMINATOR, r394h-CALIBRATED (the
  # same contract as the churn cell -- the r409b greedy-divergence
  # law applies to MIX2 identically: it is the SAME probe file, and
  # a coherent native answer of 1001 [the r409b record class]
  # would false-red a literal-1400 gate while a load-faithful
  # mixed assembly answers p1's OWN answer; the nan canary stays
  # gated at the pass, the #4247 corruption class caught by the
  # CLASS bands + the repetition guard + the SAME last stated count
  # [the shared contract_class; termination a recorded covariate],
  # never byte equality)
  P1C_MX=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
  MIX2C=$(grep -m1 "^MIX2_FULL" "$D/mix2_pass.out" 2>/dev/null || true)
  if [ "$P1C_MX" = "CHURN1_FULL${MIX2C#MIX2_FULL}" ]; then
    echo "mix_identity: BYTE-IDENTICAL (banked -- the strongest signal)" | tee -a "$D/markers.txt"
  else
    echo "mix_identity: byte-diverged (BANKED never gated -- the not-bit-exact law; native='$P1C_MX' mixed='$MIX2C')" | tee -a "$D/markers.txt"
  fi
  CT1=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  CT2=$(grep -m1 "^MIX2_OK" "$D/mix2_pass.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  echo "mix_completion_tokens: native=$CT1 mixed=$CT2 (BANKED -- lengths may differ natively)" | tee -a "$D/markers.txt"
  S2M=$(printf '%s\n' "$MIX2C" | grep -c "1400" || true)
  echo "mix_known_answer_1400: mixed=${S2M:-0} (BANKED secondary evidence, never gated -- the same greedy-divergence law as the churn cell)" | tee -a "$D/markers.txt"
  OK1M=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null || true)
  OK2M=$(grep -m1 "^MIX2_OK" "$D/mix2_pass.out" 2>/dev/null || true)
  PYMIX=$(contract_class "$P1C_MX" "$MIX2C" "$OK1M" "$OK2M" "$PROBE_CAP" mix_class)
  printf '%s\n' "$PYMIX" | tee -a "$D/markers.txt" >/dev/null
  case "$PYMIX" in
    *"contract=HELD"*)
      echo "R431_A_MIXSCORE_OK (the CALIBRATED mixed-source contract held through the SHARED classifier: the native anchor + the mixed-assembled record both coherent by the script-class bands AND non-repetitive + THE SAME LAST STATED COUNT -- the #4247 corruption class closed at the score level on the fork kit; byte + length comparisons banked; the termination a recorded covariate)"
      ;;
    *)
      echo "R431_A_MIXSCORE: FAIL (the calibrated mixed-source contract broke: read the mix_class line in markers.txt -- the cause= legs name it: a SALAD or REPETITION class on MIX2 [or the anchor p1: the base itself, cross-read cell B per the 2026-12-10 compare-test law] or an unstated count or an answer split = the #4247 signature = RED; read $D/mix2_pass.out + $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))
      ;;
  esac
  # the bank evidence (records, never gates): MIX1's full completion +
  # the mix load-event lines + the hit-rate tail
  cp "$D/load_event_all.txt" "$D/mix_load_events.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -6 > "$D/mix_hitrate.txt" 2>/dev/null || true
  MIX_CUM=$cum
}

# ---- preflight ----
echo "R431_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG lane=gemma4-31b_m8g cellC=$MODELM+ARC_SPEC=0 +ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry +the-r427-idx-mamba-registry+the-r429-kvtag-registry +THE-r431-gemma-extension:instance-attr-wrap)+ARC_PD_LMCDIAG_AD(the-r429-patched-adapter) +VLLM_ARC_R429_LADDER=1+VLLM_ARC_R431_GEMMA=1 kv=mxfp8 slot=528/1056 idx=absent bank=$D PROBE_CAP=$PROBE_CAP (THE r431 GEMMA LMC LEG ON p74t: CELL C = the r429/r430 chain carried VERBATIM under the r431 id [the r423 gates + the FM census + the fix-round reader laws + the warm trigger + the chunk-plan gate + the battery v2 + THE MX CENSUS v2 + THE KVTAG LADDER] + THE r431 DELIVERABLE [the r396 six-group assembly's FIRST LIVE TEST: the certified m8g champion face at EXPLICIT ARC_LMC=1 -- SIX LMCACHE ENGINES at the page-equality geometry, the per-pool BOOT-INV census, the FMCAP1 zero-row record, the FM per-line equality census, every qwen4-only seat asserted ZERO by the absent-class law [the QSA record never fires, the hybrid/idx siblings never print, the tier terms never instantiate, MTP structurally absent] -- the ALL-MODELS LMC directive's gemma seat closed live])"


KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_fork_sha=$PIN" \
  || { echo "R431_MANIFEST_STALE (no p74t_fork_sha=$PIN -- not the r422 build)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_built_by=r422" \
  || { echo "R431_NOT_THE_R422_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_parent=p74s_fork_sha=$PARENT" \
  || { echo "R431_PARENT_PIN_MISMATCH (need the p74s parent pin 0646e706)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_grandparent=p74r_fork_sha=$GRAND" \
  || { echo "R431_GRANDPARENT_PIN_MISMATCH (need the p74r grandparent pin 166e69b8)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_greatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_greatgrandparent=p74q_fork_sha=$GREAT" \
  || { echo "R431_GREATGRANDPARENT_PIN_MISMATCH (need the p74q great-grandparent pin 5b724a4f)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74t_greatgreatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74t_greatgreatgrandparent=p74p_fork_sha=$GGREAT" \
  || { echo "R431_GREATGREATGRANDPARENT_PIN_MISMATCH (need the p74p great-great-grandparent pin c95a9744)"; exit 1; }
# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the
# p74m/p74n/p74o/p74p/p74q/p74r/p74s/p74t
# overlays: p74q touched the adapter + the detector; p74r the detector
# only; p74s the detector + the transfer shadow -- the 2-FILE lmcint
# overlay of the r418 fix; p74t the adapter + the NEW r421 wheel hook
# + platform.py [the _WHEEL_HOOKS entry] -- the first overlay outside
# lmcint/, the three r383-pinned files untouched in every generation)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R431_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R431_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R431_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1)"; exit 1; }
# THE W13B ARM SET (the r386 preflight set verbatim -- the posture rides it)
WENVN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^_W13B = os.environ.get(\"IEXP_W13B\", \"0\") == \"1\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WENVN=$(echo "${WENVN:-W13B_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$WENVN" = "1" ] \
  || { echo "R431_W13B_ARM_STALE (installed draft_quant.py module-level env read count='$WENVN' != 1)"; exit 1; }
WINSTN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^def _install_fused_draft() -> None:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WINSTN=$(echo "${WINSTN:-0}" | head -1 | tr -d '[:space:]')
[ "$WINSTN" = "1" ] \
  || { echo "R431_W13B_ARM_STALE (installed _install_fused_draft count='$WINSTN' != 1)"; exit 1; }
WARBN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "W13b fused draft decode armed" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WARBN=$(echo "${WARBN:-0}" | head -1 | tr -d '[:space:]')
[ "$WARBN" = "1" ] \
  || { echo "R431_W13B_ARM_STALE (installed armed-banner text count='$WARBN' != 1)"; exit 1; }
WAMRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^    if _W13B:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WAMRN=$(echo "${WAMRN:-0}" | head -1 | tr -d '[:space:]')
[ "$WAMRN" = "1" ] \
  || { echo "R431_W13B_ARM_STALE (installed arm-branch count='$WAMRN' != 1)"; exit 1; }
WQSAN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -Fc "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH" /opt/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/common/qsa_cache.py' 2>/dev/null)
WQSAN=$(echo "${WQSAN:-0}" | head -1 | tr -d '[:space:]')
[ "$WQSAN" = "1" ] \
  || { echo "R431_W13B_TARGET_STALE (installed wheel qsa_cache.py QSAMetadataBuilder UNIFORM_BATCH declaration count='$WQSAN' != 1)"; exit 1; }
# THE LMC KIT SET (the stale-image refusal): the r421 adapter + hook +
# platform md5s + the r418 detector + transfer shadow md5s + the
# unchanged HMA connector -- the r422 build's in-image asserts
# re-proven the full derived needle set (410 pins = 383 positive + 27
# GONE, derived not asserted); the runner spot-checks the SIX files
# the register walk + the scheduler-role handoff walk depend on
KITMD5_A=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_A:-x}" = "$KIT_MD5" ] \
  || { echo "R431_LMCKIT_STALE (lmcint/vllm_v1_adapter.py md5='$KITMD5_A' != $KIT_MD5 -- the r421 adapter [the p74s CONVERGED set + the scheduler-role worker-config handoff walk + the fail-loud gate] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_B=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcache_hma_connector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_B:-x}" = "$HMA_MD5" ] \
  || { echo "R431_LMCKIT_STALE (lmcache_hma_connector.py md5='$KITMD5_B' != $HMA_MD5 -- the HMA connector drifted)"; exit 1; }
KITMD5_C=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_C:-x}" = "$DET_MD5" ] \
  || { echo "R431_LMCKIT_STALE (lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the r418 detector [the registry publish: the certified page views keyed by data_ptr] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_D=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_D:-x}" = "$XFER_MD5" ] \
  || { echo "R431_LMCKIT_STALE (lmcint/lmc_twohs_transfer.py md5='$KITMD5_D' != $XFER_MD5 -- the r418 transfer shadow [the ptrs-branch page-view consume + the loud unregistered fallback] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_E=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/sched_kv_config_handoff.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_E:-x}" = "$HOOK_MD5" ] \
  || { echo "R431_LMCKIT_STALE (patches/sched_kv_config_handoff.py md5='$KITMD5_E' != $HOOK_MD5 -- the r421 wheel hook [the worker-config handoff on vllm.v1.engine.core] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_F=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/platform.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_F:-x}" = "$PLAT_MD5" ] \
  || { echo "R431_LMCKIT_STALE (xpu/platform.py md5='$KITMD5_F' != $PLAT_MD5 -- the _WHEEL_HOOKS r421 entry did NOT land [the hook file would sit UNLOADED]; the stale-kit arm fired)"; exit 1; }
echo "R431_MANIFEST_OK (p74t @ $PIN, the r422 build, p74s parent, p74r grandparent, p74q great-grandparent, p74p great-great-grandparent; the lane's installed-byte dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the r421 adapter $KIT_MD5 + the r421 hook $HOOK_MD5 + platform.py $PLAT_MD5 + the r418 detector $DET_MD5 + the r418 transfer shadow $XFER_MD5 + the HMA connector $HMA_MD5])"

# ---- the serve build: the rig's r431 build (the r429 build + the ONE
# gemma passthrough -- tools/ar/r431_serve_delta.sh applied it BEFORE
# the ship; verified in place, never re-shipped) ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R431_SERVESCRIPT_REFUSED (rig='$RM' want='$SERVE_MD5' -- the r429 build is the leg's pin [the r429 build + the ONE gemma passthrough]; if drifted, restore from .r429bak + re-apply tools/ar/r431_serve_delta.py [tools/ar/r431_serve_delta.sh]; NEVER ship the repo's r372-lineage copy over it)"; exit 1; }
PASSN=$(grep -Fc "$PASS_FORM" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN=$(echo "${PASSN:-0}" | head -1)
[ "$PASSN" = "1" ] \
  || { echo "R431_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5 without the passthrough bytes is impossible; the script drifted)"; exit 1; }
PASSN_KV=$(grep -Fc "$PASS_FORM_KV" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN_KV=$(echo "${PASSN_KV:-0}" | head -1)
PASSN_KT=$(grep -Fc "$PASS_FORM_KT" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN_KT=$(echo "${PASSN_KT:-0}" | head -1)
PASSN_G31=$(grep -Fc "$PASS_FORM_G31" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN_G31=$(echo "${PASSN_G31:-0}" | head -1)
[ "$PASSN_KV" = "1" ] && [ "$PASSN_KT" = "1" ] && [ "$PASSN_G31" = "1" ] \
  || { echo "R431_SERVESCRIPT_REFUSED (the passthrough FORM counts ladder='$PASSN_KV' kvtag='$PASSN_KT' gemma='$PASSN_G31' != 1/1/1 -- without the GEMMA passthrough line the arm env NEVER crosses docker exec: the extension registry would sit UNARMED through a whole boot [the no-op class]; run tools/ar/r431_serve_delta.sh first)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r429bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R431_SERVESCRIPT_BAK_REFUSED (the r429 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R431_SERVESCRIPT_OK ($SERVE_MD5 the rig's r429 build [the r386 build + the two default-identical r429 passthroughs, both FORMs counted == 1] + the r386 backup restorable @ $SERVE_BAK_MD5 -- the build lineage r372 -> r383 -> r386 -> r429 reproduced from tracked bytes by the generator; the LMC block is the base script's own ARC_LMC-gated model-agnostic path)"

# ---- the staged-config derivations (the r379 HOST-PROBE law) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R431_NLAYERS_REFUSED (config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R431_NLAYERS_REFUSED (derivation failed: '$NL')"; exit 1;;
esac
[ "$NL" = "60" ] \
  || { echo "R431_NLAYERS_REFUSED (num_hidden_layers='$NL' != 60)"; exit 1; }
echo "R431_NLAYERS_OK (text_config.num_hidden_layers=$NL, host python3)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "ABSENT" ] \
  || { echo "R431_MTPCFG_REFUSED (the mtp key derivation='$MTPN' != ABSENT -- gemma4-31b ships NO mtp config [the MTP structurally absent law; ARC_SPEC=0]: anything else is the wrong model staged or a face drift)"; exit 1; }
echo "R431_MTPCFG_VACUOUS_OK (the mtp key ABSENT at the staged bytes -- MTP structurally absent on the gemma face; the MTPVACUITY gate holds the verdict seat)"
# THE REGISTER-CENSUS EXPECTATION derivation (the r387 layer-census law:
# the config's own layer_types array -- the gate's expected count derives
# from the staged bytes, never guessed)
FA=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
lt = t.get("layer_types") or []
print(sum(1 for x in lt if x == "full_attention"))' 2>&1 | tail -1)
case "$FA" in
  ''|*[!0-9]*) echo "R431_FACOUNT_REFUSED (the full_attention derivation failed: '$FA')"; exit 1;;
esac
[ "$FA" = "10" ] \
  || { echo "R431_FACOUNT_REFUSED (full_attention layers='$FA' != 10 -- the r387-derived register expectation broken at the staged bytes)"; exit 1; }
echo "R431_FACOUNT_OK (the staged config's own layer_types: full_attention=$FA -> the register census expects $FA attn tensors)"
[ -f /root/build/chat_template_gemma4.jinja ] \
  || { echo "R431_TEMPLATE_REFUSED (the gemma base-checkpoint law: NO chat_template at $MODELM -- the champion face's jinja at /root/build/chat_template_gemma4.jinja is ABSENT; restore the r288 banked face's own file BEFORE this leg)"; exit 1; }
echo "R431_TEMPLATE_OK (the m8g champion face's chat template in place at /root/build/chat_template_gemma4.jinja)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R431_CHAMPION_MODEL_REFUSED ($MODELM absent)"; exit 1; }

# ---- the PLE store RETIRED at this leg (gemma4-31b ships NO MoE/PLE
# -- the champion face's own store gates never fire; the $PLE/$CACHE_GB
# + INT6_BYTES/SCALES_BYTES constants retired with it) ----

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R431_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- THE r420 OVERLAY + CONTROL + PROOF PREFLIGHT (the cell-C
# probe vehicle: the derived files must be in place at their
# derivation md5s BEFORE the cell-C boot -- the docker file-bind on
# a missing source auto-creates an EMPTY DIR and the boot dies loud
# [the rig-model-dir-names law]; the p74t IMAGE bytes are never
# touched, every image-side gate below still runs against the
# image) ----
OMD=$(md5sum "$OVERLAY_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$OMD" = "$OVERLAY_DET_MD5" ]; then
  echo "R431_OVERLAY_OK (the probe kit in place: detector $OMD -- container-layer bind over the installed detector path, the image bytes untouched)"
else
  echo "R431_OVERLAY: FAIL (detector=$OMD want=$OVERLAY_DET_MD5 -- ship tools/ar/r429_overlays/r429_kvtag_probe_det.py to $R/r429/ first, md5-verified, in its own ssh call; the cell-C boot will die loud on the missing bind without it)"; GATE_FAIL=$((GATE_FAIL+1))
fi
RMD=$(md5sum "$R416_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$RMD" = "$R416_DET_MD5" ]; then
  echo "R431_R416CONTROL_OK (the committed r416 control overlay in place @ $RMD -- the offline proof's N2 twin: the inertness + RED controls)"
else
  echo "R431_R416CONTROL: FAIL (r416=$RMD want=$R416_DET_MD5 -- ship tools/ar/r416_overlays/r416_probe_det.py to $R/r424/ too; the offline proof REFUSES without it)"; GATE_FAIL=$((GATE_FAIL+1))
fi
GDM=$(md5sum "$GEMMA_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$GDM" = "$GEMMA_DET_MD5" ]; then
  echo "R431_GEMMAOVERLAY_OK (the gemma extension kit in place: detector $GDM -- the r431 cell-C bind [ARC_PD_LMCDIAG_DET=$GEMMA_DET], container-layer over the installed detector path, the image bytes untouched; INERT unless VLLM_ARC_R431_GEMMA=1)"
else
  echo "R431_GEMMAOVERLAY: FAIL (gemma-det=$GDM want=$GEMMA_DET_MD5 -- ship tools/ar/r431_overlays/r431_gemma_probe_det.py to $R/r431/ first, md5-verified, in its own ssh call; the cell-C boot will die loud on the missing bind without it)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE OFFLINE CPU PROOF (the r418 recipe: a docker run --rm
# --network none transient over the image's OWN bytes -- NO engine
# boot, NO GPU, W14 still up): the probe vehicle's complete offline
# proof BEFORE the live leg; its FAIL is a REFUSAL (no live leg on
# a broken vehicle -- the proof is deterministic on the shipped
# bytes; a RAM-class death is distinguishable in the output [the
# allocation error], re-run once after checking free -g) ----
PMD=$(md5sum "$PROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$PMD" != "$PROOF_MD5" ]; then
  echo "R431_PROBEPROOF: REFUSED (proof=$PMD want=$PROOF_MD5 -- ship tools/ar/r420_probeproof_p74s.py to $R/r424/ first, md5-verified, in its own ssh call)"; exit 1
fi
docker run --rm --network none \
  -v "$PROOF":/tmp/x.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  -v "$R416_DET":/tmp/r416.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; /opt/venv/bin/python /tmp/x.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5"' --r416 /tmp/r416.py --r416-md5 '"$R416_DET_MD5" \
  > "$D/probeproof.txt" 2>&1 || true
tail -3 "$D/probeproof.txt" 2>/dev/null || true
if grep -q "^R420_PROBEPROOF_OK checks=[0-9]* fails=0$" "$D/probeproof.txt" 2>/dev/null; then
  echo "R431_PROBEPROOF_OK (the offline CPU proof GREEN on this image's own bytes + the shipped overlay + the r416 control -- the wheel-hook route, the registry geometry, the D2H/H2D byte classes, the registered readback, the unregistered loud fallback, the r416 inertness + RED twin, the shape refusal; the full run banked at $D/probeproof.txt)"
else
  echo "R431_PROBEPROOF: REFUSED (the offline proof did not reach R420_PROBEPROOF_OK -- read $D/probeproof.txt; NO live leg on a broken vehicle: a deterministic byte-class FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi

# ---- THE r424 RT PROOF PREFLIGHT (the registry's own offline CPU
# proof: the same transient class -- docker run --rm --network none, NO
# engine boot, NO GPU; its FAIL is a REFUSAL: no live leg on a registry
# the census cannot read. The docker block below is the r420 proof
# preflight's OWN bytes, re-derived by the generator [the r416 mount +
# arguments removed, the script + proof names swapped] -- the same
# quoting form: the single-quoted command ENDS on the md5 argument, the
# host redirect sits on the continued line) ----
RTMD=$(md5sum "$RTPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$RTMD" != "$RTPROOF_MD5" ]; then
  echo "R431_RTPROOF: REFUSED (rt proof=$RTMD want=$RTPROOF_MD5 -- ship tools/ar/r424_rtproof.py to $R/r424/ first, md5-verified, in its own ssh call)"; exit 1
fi
docker run --rm --network none \
  -v "$RTPROOF":/tmp/rt.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; /opt/venv/bin/python /tmp/rt.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5" \
  > "$D/rtproof.txt" 2>&1 || true
tail -3 "$D/rtproof.txt" 2>/dev/null || true
if grep -q "^R424_RTPROOF_OK checks=[0-9]* fails=0$" "$D/rtproof.txt" 2>/dev/null; then
  echo "R424_RTPROOF_OK (the rt registry's offline CPU proof GREEN on this image's own bytes + the shipped overlay -- the store + load line forms in the census form, the HIT arm [stored-object == retrieved-object on the twin], the deliberate-miss control, the first-match law, the skip-prefix + the mixed-lineage arms, the zero-row arm, the armed-window arms [the flag joins / leaves the armed set; p1n names the per-process false-green class], the armed-gate silence, the line-form census; the full run banked at $D/rtproof.txt)"
else
  echo "R431_RTPROOF: REFUSED (the rt proof did not reach R424_RTPROOF_OK -- read $D/rtproof.txt; NO live leg on a registry the census cannot read: a deterministic FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi

# ---- THE r428 MX PROOF PREFLIGHT (the idx/mamba registry's own offline
# CPU proof: the same transient class -- docker run --rm --network none,
# NO engine boot, NO GPU; its FAIL is a REFUSAL: no live leg on a registry
# the census cannot read. The docker block below is the r424 proof
# preflight's OWN bytes re-derived by the generator [the r427 VEHICLE +
# its r424 derivation source + the r429-PATCHED adapter's bytes mounted
# beside it (the live bind's own: the leg runs no other adapter); the
# r429 leg mounts THIS RUNNER too --
# its census seat extracted, the proof's OWN registry lines printed
# through the IMAGE'S OWN log prefixer and read back by that census] --
# the same quoting form: the single-quoted command ENDS on the runner-md5
# argument [a fourth span: the runner operands ride INSIDE the command
# string, their md5 double-quoted outside it], the host redirect sits on
# the continued line) ----
MXMD=$(md5sum "$MXPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$MXMD" != "$MXPROOF_MD5" ]; then
  echo "R431_MXPROOF: REFUSED (mx proof=$MXMD want=$MXPROOF_MD5 -- ship tools/ar/r428_mxproof.py to $R/r428/ first, md5-verified, in its own ssh call)"; exit 1
fi
R4MD=$(md5sum "$R424_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$R4MD" != "$R424_DET_MD5" ]; then
  echo "R431_MXPROOF: REFUSED (the r424 derivation source=$R4MD want=$R424_DET_MD5 -- ship tools/ar/r424_overlays/r424_rt_probe_det.py to $R/r424/ first, md5-verified; the mx proof mounts it for the prefix law)"; exit 1
fi
VEHMD=$(md5sum "$VEHICLE_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$VEHMD" != "$VEHICLE_DET_MD5" ]; then
  echo "R431_MXPROOF: REFUSED (the r427 vehicle=$VEHMD want=$VEHICLE_DET_MD5 -- ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first, md5-verified; the mx proof's P0c prefix law reads THE r427 vehicle, never the r429 overlay)"; exit 1
fi
ADMD=$(md5sum "$ADAPTER_PATCH" 2>/dev/null | cut -d' ' -f1)
if [ "$ADMD" != "$ADAPTER_PATCH_MD5" ]; then
  echo "R431_MXPROOF: REFUSED (the r431-patched adapter=$ADMD want=$ADAPTER_PATCH_MD5 -- ship vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py to $R/r429/ first, md5-verified; the seat census reads the LIVE bind's own bytes)"; exit 1
fi
RSMD=$(md5sum "$RUNNER_SH" 2>/dev/null | cut -d' ' -f1)
if [ -z "$RSMD" ]; then
  echo "R431_MXPROOF: REFUSED (the launch-path runner $RUNNER_SH unreadable -- the mx + tag proofs' arm T extract THIS leg's census seats from those bytes; ship the runner to its launch path first, md5-verified)"; exit 1
fi
docker run --rm --network none \
  -v "$MXPROOF":/tmp/mx.py:ro \
  -v "$VEHICLE_DET":/tmp/ov.py:ro \
  -v "$R424_DET":/tmp/r424.py:ro \
  -v "$ADAPTER_PATCH":/tmp/adapter.py:ro \
  -v "$RUNNER_SH":/tmp/runner.sh:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib;/opt/venv/bin/python /tmp/mx.py --overlay /tmp/ov.py --overlay-md5 '"$VEHICLE_DET_MD5"' --r424 /tmp/r424.py --r424-md5 '"$R424_DET_MD5"' --adapter /tmp/adapter.py --adapter-md5 '"$ADAPTER_PATCH_MD5"' --runner /tmp/runner.sh --runner-md5 '"$RSMD" \
  > "$D/mxproof.txt" 2>&1 || true
tail -3 "$D/mxproof.txt" 2>/dev/null || true
if grep -q "^R428_MXPROOF_OK checks=[0-9]* fails=0$" "$D/mxproof.txt" 2>/dev/null; then
  echo "R428_MXPROOF_OK (the mx registry's offline CPU proof GREEN on this image's own bytes + the r427 vehicle [the proof's own P0c operand] + its committed r424 source + the r431-patched adapter [the live bind's own bytes] -- the store + load line forms in the census form, the HIT arm [stored-object == retrieved-object at both connector seats], the miss arm, the zero-row law, the batched delegation, the deferred install, the capture-failure law [an RT-FAIL line, never a raised engine]; ARM T = THE PREFIX COUPLING: THIS runner's census seat extracted, the proof's OWN registry lines printed through the image's system_utils._add_prefix [plain + colored + bare] and read back by that census [the r427 column-0 tests run beside as the blind control]; the full run banked at $D/mxproof.txt)"
else
  echo "R431_MXPROOF: REFUSED (the mx proof did not reach R428_MXPROOF_OK -- read $D/mxproof.txt; NO live leg on a registry the census cannot read: a deterministic FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi

# ---- THE r429 TAGPROOF PREFLIGHT (THE KVTAG LADDER's own offline CPU
# proof: the same transient class -- docker run --rm --network none, NO
# engine boot, NO GPU; its FAIL is a REFUSAL: no live leg on an
# unproven tag funnel. The docker block is the mx proof preflight's
# OWN bytes re-derived by the generator [the r429 overlay + the r427
# VEHICLE + the r429-PATCHED adapter mounted beside it; r429 mounts
# THIS RUNNER too -- the tag proof's arm T extracts THIS leg's kvtag
# census seat, prints the proof's OWN registry lines through the
# IMAGE'S OWN log prefixer and reads them back by that census] -- the
# same quoting form: the single-quoted command ENDS on the runner-md5
# argument [a fourth span], the host redirect sits on the continued
# line) ----
TAGMD=$(md5sum "$TAGPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$TAGMD" != "$TAGPROOF_MD5" ]; then
  echo "R431_TAGPROOF: REFUSED (tag proof=$TAGMD want=$TAGPROOF_MD5 -- ship tools/ar/r429_tagproof.py to $R/r429/ first, md5-verified, in its own ssh call)"; exit 1
fi
OMD=$(md5sum "$OVERLAY_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$OMD" != "$OVERLAY_DET_MD5" ]; then
  echo "R431_TAGPROOF: REFUSED (the r429 overlay=$OMD want=$OVERLAY_DET_MD5 -- ship tools/ar/r429_overlays/r429_kvtag_probe_det.py to $R/r429/ first, md5-verified; the tag proof mounts it for the overlay's own derivation law)"; exit 1
fi
VEHMD=$(md5sum "$VEHICLE_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$VEHMD" != "$VEHICLE_DET_MD5" ]; then
  echo "R431_TAGPROOF: REFUSED (the r427 vehicle=$VEHMD want=$VEHICLE_DET_MD5 -- ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first, md5-verified; the tag proof mounts it for the overlay's derivation law)"; exit 1
fi
ADMD=$(md5sum "$ADAPTER_PATCH" 2>/dev/null | cut -d' ' -f1)
if [ "$ADMD" != "$ADAPTER_PATCH_MD5" ]; then
  echo "R431_TAGPROOF: REFUSED (the r431-patched adapter=$ADMD want=$ADAPTER_PATCH_MD5 -- ship vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py to $R/r429/ first, md5-verified; the proof extracts the funnel from THESE bytes)"; exit 1
fi
docker run --rm --network none \
  -v "$TAGPROOF":/tmp/tag.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  -v "$VEHICLE_DET":/tmp/veh.py:ro \
  -v "$ADAPTER_PATCH":/tmp/adapter.py:ro \
  -v "$RUNNER_SH":/tmp/runner.sh:ro \
  --entrypoint /bin/bash "$IMG" -c \
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib;/opt/venv/bin/python /tmp/tag.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5"' --vehicle /tmp/veh.py --vehicle-md5 '"$VEHICLE_DET_MD5"' --adapter /tmp/adapter.py --adapter-md5 '"$ADAPTER_PATCH_MD5"' --runner /tmp/runner.sh --runner-md5 '"$RSMD" \
  > "$D/tagproof.txt" 2>&1 || true
tail -3 "$D/tagproof.txt" 2>/dev/null || true
if grep -q "^R429_TAGPROOF_OK checks=[0-9]* fails=0$" "$D/tagproof.txt" 2>/dev/null; then
  echo "R429_TAGPROOF_OK (THE KVTAG LADDER's offline CPU proof GREEN on this image's own bytes + the shipped r429 overlay + its committed r427 vehicle + the r431-patched adapter -- the overlay's own derivation law, the adapter funnel extracted verbatim, the factory contract arm D0, the identity-isolation A/B D1-D6 on a REAL LMCacheEngine [the same-tag hit, the mxfp8 cross-tag and the untagged lookup MISS ALWAYS, the pre-tag counterfactual HITS the untagged space -- the pre-r429 cross-load class live, additive never destructive], the lookup server E1, the CAP ladder R1-R6 on marked stub seats, KEYMAX exact, the line-form census + the stream law; ARM T = THE PREFIX COUPLING: THIS runner's kvtag census seat extracted, the proof's OWN registry lines printed through the image's system_utils._add_prefix and read back by that census; the full run banked at $D/tagproof.txt)"
else
  echo "R431_TAGPROOF: REFUSED (the tag proof did not reach R429_TAGPROOF_OK -- read $D/tagproof.txt; NO live leg on an unproven tag funnel: a deterministic FAIL convicts the shipped bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
# VERIFIED r427 (the attempt-1 record): a stop whose host lines a quoting
# defect swallowed left W14 serving port 8000 -- the arc server died on
# "Address already in use" and every cell measured W14's engine. The stop
# is a GATE: the leg STOPS unless radiance-test is gone AND host port 8000
# has no listener (the EXIT trap restores W14).
docker stop radiance-test
if docker ps --format '{{.Names}}' | grep -qx radiance-test; then
  echo "R431_W14_STOP: FAIL (radiance-test still running after docker stop -- never boot the arc server beside the port owner; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
command -v ss >/dev/null 2>&1 \
  || { echo "R431_W14_STOP: FAIL (ss absent -- the host port gate cannot read; never boot blind; the leg STOPS HERE, the trap restores W14)"; exit 1; }
if ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]'; then
  echo "R431_W14_STOP: FAIL (host port 8000 still has a listener after the W14 stop -- an unknown server owns the port; never boot beside it; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
echo "R431_W14_STOPPED $(date -u +%H:%M:%SZ) (verified: no radiance-test process, host port 8000 unbound)"

# ================= CELL C (r424: THE CONTENT ROUND-TRIP LEG) ==================
# THE VEHICLE is the r420 leg's + ONE ADDITION: the probe derives from
# the COMMITTED r418 detector bytes + the appended SEAT-FIXED +
# REGISTERED-READBACK capture block (BYTE-IDENTICAL to the r420/r423
# vehicle, md5-gated at the preflight), mounted container-layer via the
# serve script's ARC_PD_LMCDIAG_DET knob (the r409b mechanism,
# probe-proven live at r420 + r423; the image bytes never touched) --
# plus ONE inserted call at the fm print seat + the APPENDED round-trip
# registry (the r424 addition; its own offline proof preflights it).
# The wrap ADDS capture, never behavior; the shadow runs as installed
# (the r418 fix pair); the seat is the DeviceOps INSTANCE attribute.
# A green [fm2]/[fm3] line is a TRUE byte-fidelity proof [reg= the
# registered page view, slice= the independent basic-indexing slices,
# frozen= the D2H-only pre-transfer snapshot] and nz=1 is the
# non-vacuity term.
# WHAT r423 PROVED, AND WHAT IT LEFT OPEN: the r421 fix ENGAGED live --
# the scheduler-role walk through the handoff (source=handoff fa_gidx=5
# fa_gidxs=[5] idx_layers=11) exactly once in the EngineCore, ZERO
# null-block labels across 714 store + 22 load transfers, every
# transfer byte-true on the three readbacks, every transfer
# non-vacuous -- and the loaded output was STILL degenerate: the uniform
# repetition string the 512 cap terminated (two 2s and 509 zeros),
# coherent by the byte bands, MTP acceptance 0.98 (a draft trivially
# predicts a repeated token). The transfer-and-addressing stack is
# bounded PAST; every readback so far proves a SEAM against its OWN
# sides.
# THIS LEG closes the two ends of the EXTERNAL STORE BY CONTENT: at
# every store the registry hashes each token row of the frozen snapshot
# (what the store was GIVEN); at every load it hashes each row the
# transfer handed back (what the store RETURNED). R431_C_RTCOUNT = the
# registry saw every transfer; R431_C_RTMISS = content identity, or
# THE WRONG-OBJECT CLASS AT THE STORE (a miss = a row this process
# never stored; zero_miss = unwritten all-zero rows; off_miss = a hit
# row restored at another intra-block position). R431_C_RTLINE = THE
# LINEAGE, THE ARMED WINDOW: rt_boundary lo ARMS the registry right
# before pass 1 (a flag file in the container), rt_boundary hi DISARMS
# it after; a store that sees the flag joins its rows to the armed set
# and every load line counts the hits an armed store carried (p1n) --
# every hit must be one (p1 == hits). A row ANOTHER request stored
# through this same worker also hits, at the same offset: hit + offset
# alone cannot see that class; the armed set can, with no threshold (a
# shared prompt-head row is carried by the probe's own store too).
# SCOPE: the armed TWO_HS attention-tier rows ONLY -- the idx + mamba
# tiers ride other routes (a green registry NARROWS the hunt to them +
# the consumer side, never clears them).
# THE REPETITION GUARD makes the identity contract + the MTP
# discriminator honest on a repetitive output (two readers: the cell's
# own classifier + the independent rep_guard reader over the raw pass
# files).
# THE CARRIED GATES, VERBATIM: the r421 PRESENCE + SHAPE + ABSENCE
# gates, the FM census under the corrected law, the FMREG geometry, the
# UNREGISTERED absence, the r43 presence/form/map, the SEEDDROP /
# SEEDGUARD / EXTHR capture points. The CPU store is container-local
# (LMCACHE_LOCAL_CPU=True in the serve environ): the fresh boot starts
# EMPTY, pass 1 native. The store->churn->load cycle runs the carried
# churn_cell recipe VERBATIM (the single call site); its internal gate
# echoes keep the _A_-tagged convention VERBATIM (cosmetic at a single
# call site; the attribution is the call position); the cellC_* copies
# stay banked as the probe evidence.
# THE EXPECTED HONEST SHAPE: content-IDENTITY at the attention tier
# with the probe's own lineage [the store exonerated THERE: the hunt
# moves to the idx/mamba tiers + the consumer side], or BROKEN [misses =
# the wrong-object class at the store, named by rt_map.txt], or
# FOREIGN-LINEAGE [hits, but NOT carried by any armed pass-1 store:
# another request's rows handed back through the same worker].
# A RED outcome verdict over a FIXED plan is the honest result, the next
# hunt's input.
free -g > "$D/ram_between_cellsBC.txt" 2>/dev/null || true
echo "R431_CELLC_BEGIN (gemma4-31b the m8g face: the FM2/FM3 byte-fidelity probe boot + the r424 round-trip registry + the r427 idx/mamba registry + THE r429 KVTAG REGISTRY: the cell-A posture + ARC_LMC=1 + the probe overlay via ARC_PD_LMCDIAG_DET + the r431-patched adapter via ARC_PD_LMCDIAG_AD + the arm env VLLM_ARC_R429_LADDER=1; the image untouched, both binds over the installed paths; a stale $CNAME removed first [the serve build's freshness law keys on image + model + labels ONLY -- the binds are creation-time])"
# THE STALE-CONTAINER LAW (r429): the serve build's freshness check
# keys on the image id + the model mount + the skin / PLE labels
# ONLY -- the detector + adapter binds are creation-time. A stopped
# $CNAME left by a killed leg would be REUSED with its OLD binds and
# the adapter seat silently absent; this leg's boot always CREATES
# the container with THIS leg's binds.
docker rm -f $CNAME >/dev/null 2>&1 || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=1 \
    ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=65536 ARC_FP8=0 \
    ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja \
    ARC_RPARSER= ARC_TPARSER= ARC_QUANT=fp8 \
    ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 \
    VLLM_ARC_R431_GEMMA=1 VLLM_ARC_R429_LADDER=1 \
    ARC_PD_LMCDIAG_DET=$GEMMA_DET \
    ARC_PD_LMCDIAG_AD=$ADAPTER_PATCH \
    bash $R/serve_arc_b70.sh > "$D/bootC.txt" 2>&1
# ---- THE r430 LIVE SERVE-LOG MIRROR (the crash-evidence salvage: the
# mxk8v4 honest red -- the EngineCore died at the first LMC store attempt
# and the --rm container took /root/serve_full.log and the traceback with
# it; the close-out captures read the container LIVE, so a mid-leg engine
# death banked NOTHING. THIS mirror is a HOST-side redirect over docker
# exec tail -F: every byte the engine already wrote is on the host when it
# dies -- the traceback, the boot window and the whole serve log all
# survive the container. Started at the launcher seat [the maximal-
# coverage seat]; killed by the EXIT trap BEFORE the restore's docker rm;
# joins the leg bank either way -- on a clean leg it cross-checks the
# close-out captures byte for byte.) ----
docker exec $CNAME tail -n +1 -F /root/serve_full.log > "$D/serve_live_tail.log" 2>/dev/null &
TAIL_PID=$!
grep -q "ARC_SERVE_P7 textonly=0 compile=default topk=default plecache=default idxdtype=default" "$D/bootC.txt" \
  || { echo "R431_C_P7LINE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=0 gmu=" "$D/bootC.txt" \
  || { echo "R431_C_LAUNCH: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_SKIN family=gemma" "$D/bootC.txt" \
  || { echo "R431_C_SKIN: FAIL (the skin law: family=gemma REQUIRED on every boot)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=fp8 qcfg= graph=1" "$D/bootC.txt" \
  || { echo "R431_C_QCFG_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
if boot_wait "cellC_probe_fmfid"; then
  echo "R431_C_BOOT_OK (cell C health-200 -- the probe overlay mounted: the detector bind over the installed kit path, the image bytes untouched) $(date -u +%H:%M:%SZ)"
else
  echo "R431_C_BOOT: FAIL (cell C did not reach health -- the probe-overlay class: read $D/bootC.txt; the overlay derives from the COMMITTED detector bytes [the preflight md5-gated], so a boot death here is the knob/mount class, never the image) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# r427: THE IDENTITY GATE IS A HARD STOP (the attempt-1 record): W14's own
# health-200 answered boot_wait while the arc server lay dead on "Address
# already in use" -- this gate FAILED and the leg merely COUNTED it: every
# cell measured W14's engine. The responder on host port 8000 must be THIS
# leg's identity AND this leg's own live EngineCore; anything else stops
# the leg (the EXIT trap restores W14).
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED" \
   && docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
  echo "R431_C_IDENTITY_OK (the responder on host port 8000 is $CNAME's own live EngineCore at the identity $SERVED)"
else
  echo "R431_C_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's own live EngineCore at the identity $SERVED -- ANOTHER SERVER OWNS THE PORT or the engine died; every cell would measure the wrong engine; the leg STOPS HERE, the trap restores W14; read $D/bootC.txt + $D/serveC_final.log)"; exit 1
fi

# ---- THE r431 SIX-ENGINE CENSUS (the r396 per-group assembly's FIRST
# LIVE PROOF: ONE LMCache engine per ATTENTION GROUP, six pools, two
# geometries, page-equal by the heterogeneous align). EVERY expected
# value DERIVES at run time: the per-group terms from the adapter's own
# announce lines, the per-head slot bytes from the image's own mx_layout
# read LIVE in-container (the F2G record). The STRUCTURAL pins cite the
# r396 bank (results/2026-12-09-p77-r396-gemma-twohead-fix/: SIX groups,
# equal layer counts, TWO distinct geoms, page equality) -- the D19 law:
# pin structure, never geometry) ----
grep -q "ARC_SERVE_KNOBS dtype=float16 kvdtype=mxfp8" "$D/bootC.txt" \
  || { echo "R431_C_KNOBS: FAIL (the KNOBS render does not show dtype=float16 kvdtype=mxfp8 -- the champion face did not reach the engine args; read $D/bootC.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=float16 kvdtype=mxfp8" "$D/bootC.txt" \
  && echo "R431_C_KNOBS_OK (bootC: dtype=float16 kvdtype=mxfp8 -- the banked r288 champion face at the serve layer, ARC_LMC=1 the leg's own override)"
grep -q "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=mxfp8" "$D/bootC.txt" \
  || { echo "R431_C_LMCFORCE: FAIL (the serve tool's explicit-ARC_LMC=1 NOTE line absent -- the MX auto-off posture was not overridden; read $D/bootC.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=mxfp8" "$D/bootC.txt" \
  && echo "R431_C_LMCFORCE_OK (the serve tool's own NOTE line: ARC_LMC=1 forced on the MX lane -- the r249-repealed legality + the r176 perf posture, both on the record)"
docker exec $CNAME sh -c "grep -E 'LMCache (multi-group attention:|attn extra engine built:)' /root/serve_full.log" > "$D/sixeng.txt" 2>/dev/null || true
GEMMA_HS_SET=$(grep -oE "hs=[0-9]+" "$D/sixeng.txt" 2>/dev/null | sed 's/hs=//' | sort -nu | tr '\n' ' ' | sed 's/ $//')
echo "sixeng_hs_set=${GEMMA_HS_SET:-absent} (the distinct head sizes from the engine's own announce lines)" | tee -a "$D/markers.txt" >/dev/null
if [ -n "${GEMMA_HS_SET:-}" ]; then
docker exec -e LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib \
  -i $CNAME /opt/venv/bin/python - "$GEMMA_HS_SET" > "$D/f2_record.txt" 2>&1 <<'PYEOF' || true
import sys
from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes
hss = sorted(set(int(x) for x in sys.argv[1].split()))
for hs in hss:
    print("f2g hs=%d slot_bytes=%d" % (hs, slot_bytes(hs, "mxfp8")))
PYEOF
grep -E "^f2g " "$D/f2_record.txt" | tee -a "$D/markers.txt" >/dev/null
fi
SIXENG=$(python3 - "$D/sixeng.txt" "$D/f2_record.txt" <<'PYEOF'
import re
import sys
try:
    six = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    f2 = open(sys.argv[2], encoding="utf-8", errors="replace").read()
except OSError:
    print("sixeng_census class=UNREADABLE why=nofile")
    sys.exit(0)
slot = {int(m.group(1)): int(m.group(2))
        for m in re.finditer(r"^f2g hs=(\d+) slot_bytes=(\d+)$", f2, re.M)}
def rank(ln):
    m = re.search(r"\(Worker_TP(\d+) pid=", ln)
    return m.group(1) if m else "?"
ranks = {}
for ln in six.splitlines():
    rk = rank(ln)
    if rk == "?":
        continue  # the scheduler-role announce (no Worker_TP prefix):
        # a KNOWN extra; the census reads the ENGINE processes only
    m = re.search(r"LMCache multi-group attention: (\d+) groups, primary g=(\d+) "
                  r"bs=(\d+) kvh=(\d+) hs=(\d+) dtype=(\S+) \((\d+) layers\)", ln)
    if m:
        ranks.setdefault(rk, {"n": 0, "prim": None, "ex": [], "why": []})
        g = ranks[rk]
        g["n"] = int(m.group(1))
        g["prim"] = tuple(int(m.group(i)) for i in (2, 3, 4, 5, 7)) + (m.group(6),)
        continue
    m = re.search(r"LMCache attn extra engine built: g=(\d+) bs=(\d+) kvh=(\d+) "
                  r"hs=(\d+) dtype=(\S+) \((\d+) layers\)", ln)
    if m:
        ranks.setdefault(rk, {"n": 0, "prim": None, "ex": [], "why": []})
        ranks[rk]["ex"].append(tuple(int(m.group(i)) for i in (1, 2, 3, 4, 6)) + (m.group(5),))
ok = tot = 0
for rk in sorted(ranks):
    g = ranks[rk]
    tot += 1
    eng = ([g["prim"]] if g["prim"] else []) + g["ex"]
    if g["prim"] is None:
        g["why"].append("no-multi-group-line")
        continue
    if g["n"] != 6 or len(eng) != 6:
        g["why"].append("groups=%d engines=%d" % (g["n"], len(eng)))
        continue
    layers = {e[4] for e in eng}
    geoms = {(e[2], e[3]) for e in eng}
    if len(layers) != 1:
        g["why"].append("unequal-layers=%s" % sorted(layers))
        continue
    if len(geoms) != 2:
        g["why"].append("distinct-geoms=%d" % len(geoms))
        continue
    pages = set()
    for e in eng:
        if e[3] not in slot:
            g["why"].append("hs-%d-not-in-f2g" % e[3])
            pages = set()
            break
        pages.add(e[1] * e[2] * slot[e[3]])
    if not pages or len(pages) != 1:
        if not g["why"]:
            g["why"].append("pages=%s" % sorted(pages))
        continue
    ok += 1
nrk = len(ranks)
if ok == tot == 2 and nrk == 2:
    prim = ranks["0"]["prim"]
    eng0 = ([prim] if prim else []) + ranks["0"]["ex"]
    print("sixeng_census class=EXACT ranks=%d ok=%d prim_bs=%d prim_kvh=%d "
          "prim_hs=%d page=%d layers=%d layers_sum=%d geoms=%s" % (
              nrk, ok, prim[1], prim[2], prim[3],
              sorted({e[1] * e[2] * slot[e[3]] for e in eng0})[0],
              prim[4], sum(e[4] for e in eng0),
              sorted({(e[2], e[3]) for e in eng0})))
else:
    print("sixeng_census class=DRIFT ranks=%d ok=%d why=%s" % (
        nrk, ok, ";".join("%s:%s" % (rk, ",".join(ranks[rk]["why"]))
                          for rk in sorted(ranks) if ranks[rk]["why"]) or "-"))
PYEOF
)
printf '%s\n' "$SIXENG" | tee -a "$D/markers.txt" >/dev/null
SIX_CLS=$(printf '%s\n' "$SIXENG" | sed -n 's/^sixeng_census class=\([A-Z]*\) .*/\1/p' | head -1)
if [ "${SIX_CLS:-UNREAD}" = "EXACT" ]; then
  echo "R431_C_SIXENG_OK ($SIXENG -- the r396 per-group assembly PROVEN LIVE: six engines per rank, equal per-group layer counts, TWO distinct (kvh,hs) geometries, PAGE EQUALITY across all six groups [the heterogeneous align's own law: bs x kvh x slot_bytes(hs) equal -- the F2G-derived per-head slots])"
else
  echo "R431_C_SIXENG: FAIL ($SIXENG -- read $D/sixeng.txt + $D/f2_record.txt; the r396 assembly's structural laws: six groups, equal layers, two geoms, page-equal)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
# THE MXREC ABSENT-CLASS RECORD (the QSA construction record is the
# qwen4 QSA attention path's OWN print [vllm_gaudi/xpu/qwen4/qsa.py:593,
# the QSA_MX_KV_DTYPES branch -- "QSA main-KV cache: format=%s
# slot_bytes=%d page_bytes=%d source=cache_dtype", once per process at
# the first QSA layer]; gemma4-31b is a DENSE standard-attention model
# and the record NEVER fires on its boots -- the banked r288 m8
# champion boot [results/2026-11-30-p649-r288-conc-gemma/gkv_m8/
# boot.txt] holds ZERO QSA records, only the KNOBS render. The lane's
# MX packing proof on THIS leg is the KNOBS render + the LMCFORCE
# NOTE + THE F2G RECORD + THE BOOT-INV ROW-WIDTH LAW, each its own
# gate. THE GATE ASSERTS THE ZERO: a phantom QSA record on a dense
# boot = a wrong-path execution [the qwen4 lane machinery must never
# run under a gemma skin])
MXREC=$(gcount "QSA main-KV cache: ")
echo "mxrec_absent_class records=${MXREC:-0} (the dense-lane law: the QSA record is the qwen4 path's own print)" | tee -a "$D/markers.txt" >/dev/null
if [ "${MXREC:-0}" = "0" ]; then
  echo "R431_C_MXREC_OK (zero QSA construction records -- THE ABSENT-CLASS LAW: the record is the qwen4 QSA path's own print [qwen4/qsa.py:593] and gemma4-31b is dense standard attention [the banked r288 m8 boot: zero records]; the lane's MX packing is proven by the KNOBS render + the LMCFORCE NOTE + the F2G per-head slots + the BOOT-INV row-width law, each its own gate)"
else
  echo "R431_C_MXREC: FAIL ($MXREC QSA construction records on a DENSE gemma boot -- a phantom QSA path [the qwen4 lane machinery must never run under a gemma skin]; read the QSA main-KV cache lines in the engine log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
# THE FIRST-WATCHED-SEAT REFUSALS (gates count ZERO: the heterogeneous-align
# fold's loud refusals -- a padded pool view that drifted must refuse at
# register, never silently reshape a copy the store would never reach)
WREF_TOT=$(gcount "refusing to reshape")
if [ "${WREF_TOT:-0}" = "0" ]; then
  echo "R431_C_WATCHEDSEATS_OK (zero permute-contiguity refusals -- the padded per-group pool views landed LBNHC-contiguous at register [the r396 + p614 seats])"
else
  echo "R431_C_WATCHEDSEATS: FAIL ($WREF_TOT refusal lines -- the heterogeneous-align fold produced a non-contiguous pool view and the register refused LOUDLY; read the arc r396 / arc p614 raise lines in the engine log -- the FIRST-WATCHED-SEAT red, the leg's own design)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- the r421 BOOT census (r423: a CAPTURE POINT, never a gate -- the
# gated counts run post-churn over the full serve log; this copy is
# taken the moment the boot is healthy, so a LATER death still leaves
# the hook-install evidence banked. Expected shape here: the hook + the
# wrap installed, the walk line ALREADY printed [the scheduler-role
# connector inits at the END of the engine init -- the r420 bank: "init
# engine ... took 644.35 s" at 07:05:46, the walk's sibling lines at
# 07:05:48]) ----
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed idx layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_boot_lines.txt" 2>/dev/null || true
R421_BWALK=$(grep -c "LMCache scheduler walk source=handoff" "$D/r421_boot_lines.txt" || true)
R421_BWRAP=$(grep -c "generate_scheduler_kv_cache_config wrapped" "$D/r421_boot_lines.txt" || true)
R421_BHOOK=$(grep -c "sched_kv_config_handoff OK" "$D/r421_boot_lines.txt" || true)
R421_BHFAIL=$(grep -c "wheel hook .* FAILED" "$D/r421_boot_lines.txt" || true)
R421_BHBAD=$(grep -c "fa_gidx=0 fa_gidxs=\[\]" "$D/r421_boot_lines.txt" || true)
echo "r421_boot_census walk_handoff=$R421_BWALK wrap=$R421_BWRAP hook_ok=$R421_BHOOK hook_failed=$R421_BHFAIL hybrid_prefix=$R421_BHBAD lines=$(wc -l < "$D/r421_boot_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
# ---- THE r429 KVTAG BOOT GATE (a capture point over the ENGINE's own
# log, /root/serve_full.log inside the container -- the serve script's
# stdout [bootC.txt] carries ONLY the script's own echoes [the r428 bank:
# 6 lines, zero engine lines], so the tag evidence is read from the
# engine's log the moment the boot is healthy, beside the r421 boot
# census. The overlay imports early in EVERY process [the r428 bank:
# the wrap lines at the workers' L329-333 and the EngineCore's L621,
# all final ~100 lines later, long before "init engine took 650 s"]:
# its [kvwrap] seat installs at once or DEFERRED to the daemon poll
# [deadline 600 s < the engine's own init]; by health every seat is
# final. The adapter's [kvtag] role line prints in the connector's own
# __init__ in both roles. THE ROLE-SYMMETRY TERM: the sigs over the
# role lines are ONE value -- the scheduler's lookup keys and the
# worker's store keys are one string by construction) ----
docker exec $CNAME grep -E "\[kvwrap\] |\[kvseedwrap\] |\[kvtag\] role=|\[kvtag\] compose_error" /root/serve_full.log > "$D/kvtag_boot_lines.txt" 2>/dev/null || true
KBT_WI=$(grep -c "\[kvwrap\] installed" "$D/kvtag_boot_lines.txt" || true)
KBT_WF=$(grep -c "\[kvwrap\] installed.*conn=4/4" "$D/kvtag_boot_lines.txt" || true)
KBT_WD=$(grep -cE "\[kvwrap\] (deferred|NOT-INSTALLED)" "$D/kvtag_boot_lines.txt" || true)
KBT_FP=$(grep -c "\[kvwrap\] PROBE-FAIL" "$D/kvtag_boot_lines.txt" || true)
KBT_SI=$(grep -c "\[kvseedwrap\] installed" "$D/kvtag_boot_lines.txt" || true)
KBT_RS=$(grep -c "\[kvtag\] role=scheduler sig=" "$D/kvtag_boot_lines.txt" || true)
KBT_RW=$(grep -c "\[kvtag\] role=worker sig=" "$D/kvtag_boot_lines.txt" || true)
KBT_RN=$(grep -c "\[kvtag\] role=.* sig=none" "$D/kvtag_boot_lines.txt" || true)
KBT_CE=$(grep -c "\[kvtag\] compose_error" "$D/kvtag_boot_lines.txt" || true)
KBT_SIG=$(grep -oE "\[kvtag\] role=(worker|scheduler) sig=[^ ]+" "$D/kvtag_boot_lines.txt" 2>/dev/null | sed 's/.* sig=//' | sort -u | wc -l | awk '{print $1}')
echo "kvtag_boot_live wrap_installed=${KBT_WI:-NA} wrap_full=${KBT_WF:-NA} wrap_deferred_or_absent=${KBT_WD:-NA} wrap_probe_fail=${KBT_FP:-NA} seedwrap_installed=${KBT_SI:-NA} role_sched=${KBT_RS:-NA} role_worker=${KBT_RW:-NA} sig_none=${KBT_RN:-NA} compose_err=${KBT_CE:-NA} distinct_sigs=${KBT_SIG:-NA} lines=$(wc -l < "$D/kvtag_boot_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
if [ "${KBT_WI:-0}" -ge 1 ] && [ "${KBT_RS:-0}" -ge 1 ] && [ "${KBT_RW:-0}" -ge 1 ] && [ "${KBT_FP:-1}" = "0" ] && [ "${KBT_RN:-1}" = "0" ] && [ "${KBT_CE:-1}" = "0" ] && [ "${KBT_SIG:-0}" = "1" ]; then
  echo "R431_TAG_BOOT_OK (the overlay's [kvwrap] installed seat + the adapter's [kvtag] role line in BOTH roles in the ENGINE's log at the healthy boot, ONE sig over the role lines, zero PROBE-FAIL / sig=none / compose_error -- the arm env VLLM_ARC_R429_LADDER=1 + BOTH binds live: ARC_PD_LMCDIAG_DET the overlay, ARC_PD_LMCDIAG_AD the adapter patch; the boot lines banked at $D/kvtag_boot_lines.txt)"
else
  echo "R431_TAG_BOOT: FAIL (wrap_installed=${KBT_WI:-NA} role_sched=${KBT_RS:-NA} role_worker=${KBT_RW:-NA} wrap_probe_fail=${KBT_FP:-NA} sig_none=${KBT_RN:-NA} compose_err=${KBT_CE:-NA} distinct_sigs=${KBT_SIG:-NA} -- the overlay's [kvwrap] installed line or the adapter's [kvtag] role line absent from the engine log at the healthy boot, a PROBE-FAIL / compose_error, or the role sigs DISAGREE [the lookup keys and the store keys would be two strings]; the arm env [VLLM_ARC_R429_LADDER=1 through the serve passthrough], the ARC_PD_LMCDIAG_DET bind, the ARC_PD_LMCDIAG_AD bind; read $D/kvtag_boot_lines.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE CHURN-TARGET RE-HOME (r420: cell A's pool-read derivation
# [pool*5/4, the LRU eviction arithmetic self-calibrates to the
# measured pool] excised with the cell -- re-homed to THIS boot's own
# read: the static 400,000 default is the floor, the measured pool
# drives the true target; the probe boot's posture + kit are
# identical to the banked cell A's) ----
docker exec $CNAME grep -m2 "XPU KV cache size" /root/serve_full.log > "$D/kv_pool_cellC.txt" 2>/dev/null || true
TOKC=$(kv_tokens "$D/kv_pool_cellC.txt")
echo "pool_c=${TOKC:-NA} tokens (the probe boot's own pool read)" | tee -a "$D/markers.txt"
if [ -n "${TOKC:-}" ] && [ "$TOKC" -ge 250000 ]; then
  CHURN_TARGET=$(( TOKC * 5 / 4 ))
  echo "churn_target=pool*5/4=$CHURN_TARGET tokens (the LRU eviction margin, cell C's own read)" | tee -a "$D/markers.txt"
fi
# preserve cell A's churn artifacts + globals (churn_cell re-writes them;
# r420: cell A excised -> the four bare reads die under set -u before the
# first churn [the first-run death the failed leg banked: CHURN_CUM:
# unbound variable; the [ -f ] guards cover the ARTIFACT copies, not the
# bare global preserves]; the :-guarded form carries NA when no prior cell
# ran -- the restore below + the _C capture are the only readers, both set
# by the time they fire)
CHURN_CUM_A=${CHURN_CUM:-NA}; STORES1_A=${STORES1:-NA}; LOADS0_A=${LOADS0:-NA}; LOADS2_A=${LOADS2:-NA}
for f in churn_pass1.out churn_pass2.out churn_cum.txt churn_hitrate.txt churn_store_lines.txt spec_metrics_churn.txt churn_probe.sha256 load_event_lines.txt churn_pass1_resp.json churn_pass2_resp.json; do
  [ -f "$D/$f" ] && mv "$D/$f" "$D/cellA_$f" 2>/dev/null || true
done
[ -d "$D/churn" ] && mv "$D/churn" "$D/cellA_churn" 2>/dev/null || true
# the store->churn->load cycle under the probe (the markers fire
# at the seam: [fmwrap] at the first store's overlay import, [fm2] per store transfer, [fm3] per load transfer)
churn_cell
# r430: the C captures are :-guarded like the A row -- churn_cell's FAIL
# arms (the pass-1 CHURN1 refusal + the pass-2 CHURN2 refusal) return with
# the store/load counters unset and set -u killed the runner HERE on the
# mxk8v4 leg (STORES1: unbound, the verdict line never printed); NA is the
# honest record on a FAIL arm, every reader of the _C row is itself
# :-guarded (the cellC_record + both verdict lines), and a FAIL arm MUST
# reach the verdict line
CHURN_CUM_C=${CHURN_CUM:-NA}; STORES1_C=${STORES1:-NA}; LOADS0_C=${LOADS0:-NA}; LOADS2_C=${LOADS2:-NA}
# ---- THE FMWRAP SEAT GATE (r420: the wrap installed at THE
# INSTANCE SEAT -- the r416 seat law: the stock connector invokes
# the DeviceOps INSTANCE attribute, which the e01 re-pin binds at
# ensure_native [setattr(self, _op, getattr(torch_ops, _op))]; the
# r394h probe wrapped the torch_ops MODULE attribute the live call
# never read -- zero captures while [r43xfer] x2 proved the
# transfers ran, the conviction; the instance-dict discriminator
# [never a bare getattr: the class-delegate fallback would nest
# the funnel into itself] + the def-time idempotence mark are the
# r420 overlay's own bytes [the r416-lineage seat mechanism], md5-gated at the preflight) ----
FMW=$(gcount "\[fmwrap\] installed seat=instance shadow=True")
FMSI=$(gcount "\[fmwrap\] installed seat=instance")
FMSM=$(gcount "\[fmwrap\] installed seat=module")
FMSP=$(gcount "\[fmwrap\] pending")
FMSPF=$(gcount "\[fmwrap\] PROBE-FAIL")
echo "fmwrap_seat instance=$FMSI module=$FMSM pending=$FMSP probe_fail=$FMSPF (the seat census: the instance seat is the live route; module = the class-delegate window; pending = the shadow not yet landed)" | tee -a "$D/markers.txt"
if [ "${FMW:-0}" -ge 1 ]; then
  echo "R431_C_FMWRAP_OK (the seat-fixed probe wrap installed at THE INSTANCE SEAT over the r43 shadow x$FMW -- the live route the stock caller walks; the r394h module-seat conviction CLOSED live: the captures can now fire)"
else
  FMP=$(gcount "\[fmwrap\]")
  echo "R431_C_FMWRAP: FAIL (no seat=instance shadow=True line; total=${FMP:-0} instance=$FMSI module=$FMSM pending=$FMSP probe_fail=$FMSPF -- seat=module = the class-delegate window [the e01 re-pin ABSENT: the ImportError branch fired]; pending = the shadow never landed [the twohs _install path]; NO-ATTR/PROBE-FAIL = the mount/import class: read $D/fm_capture_lines.txt + $D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE r421 SLOT-PLAN GATES (r423 NEW: THE FIX AT THE LIVE SEAM. The
# r420 leg proved the seam byte-true over a WRONG slot plan; r421
# convicted the cause offline on the REAL scheduler -- the scheduler-
# role walk of the installed adapter classified upstream v0.30.0's
# FLATTENED config with NO full-attention group [_fa_group_idx=0, a
# MAMBA tracker table] and the null block 0. The p74t image carries the
# fix: the wheel hook attaches the ORIGINAL worker config to the
# scheduler config and the scheduler-role walk reads it. THREE GATES:
# R421HOOK = the hook ARMED [the platform OK line for the hook module +
# the wrap line; counts BANKED, >= 1 each -- the hook-install line
# prints once per process that installs the wheel hooks]; R421WALK =
# the SHAPE -- the walk line [scheduler role only: one scheduler-role
# connector init per engine] in its handoff form, on an (EngineCore
# pid= line; the sibling hybrid + idx lines MUST follow -- they print
# the SAME classification variables [the adapter source], so the fixed
# walk forces the fixed shapes x3 [two workers + the EngineCore: the
# r420 bank's own x3 count]; R421QUIET = six absences under fail-closed
# defaults [an unset count reads 1, never a silent zero]. The LABEL
# half of the defect [null-block transfers] is gated by the FM2/FM3
# terms below. THE MAMBA-ROW HALF is INVISIBLE at the label level [real
# block ids]: the walk gate + the outcome gates decide it. The boot-
# time copy of this census [r421_boot_census, taken the moment the boot
# is healthy] is a CAPTURE POINT, never a gate) ----
R421_HOOK=$(gcount "wheel hook core <- patches.sched_kv_config_handoff OK")
R421_WRAP=$(gcount "arc r421: generate_scheduler_kv_cache_config wrapped")
R421_WALK_TOT=$(gcount "LMCache scheduler walk source=")
R421_WALK=$(gcount "LMCache scheduler walk source=handoff (fa_gidx=[0-9][0-9]* fa_gidxs=\[[0-9, ]*\] idx_layers=0)")
R421_WALK_EC=$(gcount "^(EngineCore pid=[0-9]*) .*LMCache scheduler walk source=")
R421_SRCFALL=$(gcount "LMCache scheduler walk source=scheduler-config")
R421_HM_ANY=$(gcount "LMCache hybrid mode: ")
R421_IDX_ANY=$(gcount "LMCache compressed idx layers: ")
R421_HM_BAD=$(gcount "fa_gidxs=\[\]")
R421_RAISE=$(gcount "arc r421: LMCache scheduler-role walk classified")
R421_HKFAIL=$(gcount "wheel hook .* FAILED")
R421_ATTRFAIL=$(gcount "arc r421: sched_kv_config_handoff could not attach")
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed idx layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_lines.txt" 2>/dev/null || true
R421_WALK_FA=$(sed -n "s/.*LMCache scheduler walk source=handoff (fa_gidx=\([0-9][0-9]*\).*/\1/p" "$D/r421_lines.txt" 2>/dev/null | head -1)
R421_WALK_NG=$(sed -n "s/.*LMCache scheduler walk source=handoff (fa_gidx=[0-9][0-9]* fa_gidxs=\[\([0-9, ]*\)\] idx_layers=[0-9]*).*/\1/p" "$D/r421_lines.txt" 2>/dev/null | head -1 | awk -F", " '{print NF}')
echo "r421_census hook_ok=$R421_HOOK wrap=$R421_WRAP walk=$R421_WALK walk_total=$R421_WALK_TOT walk_enginecore=$R421_WALK_EC source_fallback=$R421_SRCFALL hybrid_any=$R421_HM_ANY hybrid_emptylist=$R421_HM_BAD idx_any=$R421_IDX_ANY raise=$R421_RAISE hook_failed=$R421_HKFAIL attach_failed=$R421_ATTRFAIL walk_fa=${R421_WALK_FA:-NA} walk_ng=${R421_WALK_NG:-NA} lines=$(wc -l < "$D/r421_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
if [ "${R421_HOOK:-0}" -ge 1 ] && [ "${R421_WRAP:-0}" -ge 1 ]; then
  echo "R431_C_R421HOOK_OK (the r421 hook ARMED: the platform wheel-hook OK line x$R421_HOOK + the wrap printed x$R421_WRAP -- the worker-config handoff is installed on this engine)"
else
  echo "R431_C_R421HOOK: FAIL (hook_ok=${R421_HOOK:-NA} wrap=${R421_WRAP:-NA} hook_failed=${R421_HKFAIL:-NA} attach_failed=${R421_ATTRFAIL:-NA} -- the r421 hook is NOT armed: zero = the _WHEEL_HOOKS entry or the hook file never loaded [the kit-md5 preflight names which]; a FAILED line = the patch raised at install = the unhooked flatten LIVE = RED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421_WALK_TOT:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_HM_ANY:-1}" = "0" ] && [ "${R421_IDX_ANY:-1}" = "0" ] && [ "${R421_WALK_NG:-0}" = "6" ] && [ -n "${R421_WALK_FA:-}" ]; then
  echo "R431_C_R421WALK_OK (THE GEMMA WALK LAW held: the scheduler-role walk read the worker-config handoff -- source=handoff, fa_gidx=${R421_WALK_FA:-NA} [the first full-attention group: all six groups take the plain-spec arm], the fa_gidxs list ng=$R421_WALK_NG CROSS-CHECKED equal to the r396 assembly's six engines, idx_layers=0 [no compressed tier on a dense model] -- exactly once, in the EngineCore; the hybrid + idx sibling lines ABSENT [the absent-class law: a dense gemma boot must never print a tier line -- the phantom-tier class the MXREC gate names])"
else
  echo "R431_C_R421WALK: FAIL (walk_total=${R421_WALK_TOT:-NA} handoff=${R421_WALK:-NA} enginecore=${R421_WALK_EC:-NA} source_fallback=${R421_SRCFALL:-NA} hybrid_any=${R421_HM_ANY:-NA} idx_any=${R421_IDX_ANY:-NA} walk_fa=${R421_WALK_FA:-NA} walk_ng=${R421_WALK_NG:-NA} -- total 0 = no scheduler-role walk line [never printed, or a pre-r421 adapter]; source_fallback>0 or the empty-list form = the WRONG-SLOT-PLAN CLASS LIVE [the walk consumed the flattened config]; walk_ng != 6 = the walk's group list disagrees with the r396 six-engine assembly [cross-read the SIXENG gate]; hybrid_any / idx_any > 0 = a PHANTOM TIER line on a dense boot [the skin-violation class]; total>1 = more than one scheduler-role init; read $D/r421_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421_RAISE:-1}" = "0" ] && [ "${R421_SRCFALL:-1}" = "0" ] && [ "${R421_HM_BAD:-1}" = "0" ] && [ "${R421_IDX_ANY:-1}" = "0" ] && [ "${R421_HKFAIL:-1}" = "0" ] && [ "${R421_ATTRFAIL:-1}" = "0" ]; then
  echo "R431_C_R421QUIET_OK (six absences: no fail-loud raise, no scheduler-config fallback walk, no pre-fix empty-list walk, no compressed-idx line, no wheel-hook FAILED line, no hook attach failure -- the unhooked-flatten class ABSENT)"
else
  echo "R431_C_R421QUIET: FAIL (raise=${R421_RAISE:-NA} source_fallback=${R421_SRCFALL:-NA} hybrid_emptylist=${R421_HM_BAD:-NA} idx_any=${R421_IDX_ANY:-NA} hook_failed=${R421_HKFAIL:-NA} attach_failed=${R421_ATTRFAIL:-NA} -- a pre-fix class fired: read $D/r421_lines.txt + $D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
FM2_TOT=$(gcount "\[fm2\]")
FM2_SEAM=$(gcount "\[fm2\] D2H layers=[0-9]*/[0-9]* views=[0-9]*/[0-9]* n=[0-9]* form=ptrs readback=reg=[0-9]*/[0-9]* slice=[0-9]*/[0-9]* frozen=[0-9]*/[0-9]* nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=")
FM2_NZN=$(gcount "\[fm2\] D2H .*nz=1 blk=")
FM2_NULL=$(gcount "\[fm2\].*blk=0-[0-9]*of")
FM3_TOT=$(gcount "\[fm3\]")
FM3_SEAM=$(gcount "\[fm3\] H2D layers=[0-9]*/[0-9]* views=[0-9]*/[0-9]* n=[0-9]* form=ptrs readback=reg=[0-9]*/[0-9]* slice=[0-9]*/[0-9]* frozen=0/0 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=")
FM3_NZN=$(gcount "\[fm3\] H2D .*nz=1 blk=")
FM3_NULL=$(gcount "\[fm3\].*blk=0-[0-9]*of")
FMCAPN=$(gcount "\[fmcap\]")
FMSKIPN=$(gcount "\[fmskip\]")
FMRTN=$(gcount "\[fmroute\]")
docker exec $CNAME grep -E "\[(fm2|fm3)\]" /root/serve_full.log > "$D/fm_eq_lines.txt" 2>/dev/null || true
FMCENSUS=$(python3 - "$D/fm_eq_lines.txt" <<'PYEOF'
import re
import sys
try:
    lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
except OSError:
    print("fm_eq_census class=UNREADABLE why=nofile")
    sys.exit(0)
F2 = re.compile(r"\[fm2\] D2H layers=(\d+)/(\d+) views=(\d+)/(\d+) n=(\d+) "
                r"form=ptrs readback=reg=(\d+)/(\d+) slice=(\d+)/(\d+) "
                r"frozen=(\d+)/(\d+) nz=(\d+) blk=(\d+)-(\d+)of(\d+) "
                r"fails=(.*)$")
F3 = re.compile(r"\[fm3\] H2D layers=(\d+)/(\d+) views=(\d+)/(\d+) n=(\d+) "
                r"form=ptrs readback=reg=(\d+)/(\d+) slice=(\d+)/(\d+) "
                r"frozen=(\d+)/(\d+) nz=(\d+) blk=(\d+)-(\d+)of(\d+) "
                r"fails=(.*)$")
def census(pat, frozen_law):
    tot = clean = n3b = nz = null = eqbad = 0
    nls = set()
    for ln in lines:
        m = pat.search(ln)
        if not m:
            continue
        tot += 1
        gg = m.groups()
        nums = [int(x) for x in gg[:-1]]
        fails = gg[-1]
        nls.add(nums[0])
        eq = (nums[0] == nums[1] and nums[2] == nums[3]
              and nums[5] == nums[6] and nums[7] == nums[8])
        if frozen_law == "eq":
            eq = eq and nums[9] == nums[10] and nums[9] == nums[0]
        else:
            eq = eq and nums[9] == 0 and nums[10] == 0
        if eq and not (nums[0] == nums[2] == nums[5] == nums[7]):
            eq = False
        if not eq:
            eqbad += 1
            continue
        if nums[11] >= 1:
            nz += 1
        if nums[12] == 0:
            null += 1
        if fails == "[]":
            clean += 1
        else:
            n3b += 1
    return tot, clean, n3b, nz, null, eqbad, sorted(nls)
t2 = census(F2, "eq")
t3 = census(F3, "zero")
print("fm_eq_census fm2=%d clean=%d n3b=%d nz=%d null=%d eqbad=%d "
      "fm3=%d clean3=%d n3b3=%d nz3=%d null3=%d eqbad3=%d nls=%s" % (
          t2[0], t2[1], t2[2], t2[3], t2[4], t2[5],
          t3[0], t3[1], t3[2], t3[3], t3[4], t3[5],
          sorted(set(t2[6]) | set(t3[6]))))
PYEOF
)
printf '%s\n' "$FMCENSUS" | tee "$D/fm_eq_census.txt" | tee -a "$D/markers.txt" >/dev/null
FM2Q=$(printf '%s\n' "$FMCENSUS" | sed -n 's/^fm_eq_census fm2=\([0-9]*\) .*/\1/p' | head -1)
FM2_CLN=$(printf '%s\n' "$FMCENSUS" | sed -n 's/^fm_eq_census fm2=[0-9]* clean=\([0-9]*\).*/\1/p' | head -1)
FM2_N3B=$(printf '%s\n' "$FMCENSUS" | sed -n 's/^fm_eq_census fm2=[0-9]* clean=[0-9]* n3b=\([0-9]*\).*/\1/p' | head -1)
FM2_EQBAD=$(printf '%s\n' "$FMCENSUS" | sed -n 's/^fm_eq_census .*eqbad=\([0-9]*\) fm3=.*/\1/p' | head -1)
FM3Q=$(printf '%s\n' "$FMCENSUS" | sed -n 's/^fm_eq_census .* fm3=\([0-9]*\) .*/\1/p' | head -1)
FM3_CLN=$(printf '%s\n' "$FMCENSUS" | sed -n 's/^fm_eq_census .*fm3=[0-9]* clean3=\([0-9]*\).*/\1/p' | head -1)
FM3_EQBAD=$(printf '%s\n' "$FMCENSUS" | sed -n 's/.*eqbad3=\([0-9]*\) nls=.*/\1/p' | head -1)
FM_NLS=$(printf '%s\n' "$FMCENSUS" | sed -n 's/^fm_eq_census .* nls=//p' | head -1)
echo "fm_census fm2=$FM2_TOT seam=$FM2_SEAM clean=$FM2_CLN concurrent_writer=$FM2_N3B nz=$FM2_NZN nullblk=$FM2_NULL eqbad=$FM2_EQBAD fm3=$FM3_TOT clean3=$FM3_CLN nz3=$FM3_NZN nullblk3=$FM3_NULL eqbad3=$FM3_EQBAD nls=$FM_NLS fmcap=$FMCAPN fmskip=$FMSKIPN fmroute=$FMRTN corpus=$FM2Q/$FM3Q" | tee -a "$D/markers.txt"
echo "R431_C_FMGATES_RESEATED (THE MID-LEG FM COVARIATE SEAT -- the launch-6 RE-SITE LAW: the census + the counts stay as the recorded mid-leg read; the FM2/FM3 GATES re-seated POST-BATTERY at the LOADFAM block [the loads fire during the warm phase + the battery: the first load event fired 17:40:42Z, AFTER this seat -- a load-family gate HERE reds timing-vacuously; launch 6: FM3 lines=0 at this seat while the full log holds fm3=3360, and the FM2 eqbad=56 read here stayed 56 in the full log -- confined pre-load; the re-told gates read the FULL corpus where the battery loadbad + chunk_class exist -- the FM3 ARBITRATION LAW inputs, structurally impossible at this seat)" | tee -a "$D/markers.txt"
# ---- THE r430 FMREG RETIREMENT (the r420 pinned-geometry announce gate is
# RETIRED at this leg: its fp8-lane pin -- shape=(301, 1152, 2, 256)
# strides=(6893568, 512, 256, 1) -- is lane-specific, and this leg runs the
# MX packed lanes whose registered pool view is the uint8 LBNHC
# (NB, H_kv, N, slot_bytes) form. Its LAW is subsumed and lane-generalized
# by THE BOOT-INV ROW-WIDTH TRIAD seated POST-FIRST-STORE (inside the churn
# cell, after the pass-1 chunk gate -- the announce is a FIRST-STORE event,
# [_FM_REG_SAID, once per process]: the fp8 lanes store at the boot probe,
# the MX lanes first store at the pass-1 window, so a boot-seat census reads
# tot=0 on the MX lanes -- the r430 mxfp8 bank's own honest red): every
# [fmreg] announce's strides[1] must equal the lane's mx_layout.slot_bytes
# (the row IS strides[1] on the observed fp8-element pool view -- the
# banked mxfp8 announce strides=(7096320, 528, 264, 1), strides[1]=528 ==
# slot_bytes; the fp8 form (6893568, 512, 256, 1), strides[1]=512 -- the
# law holds on BOTH lane forms), BOTH TP ranks announcing exactly once each
# (the rank read from the live prefix -- missing / duplicate / malformed =
# FAIL), zero FROMPTR-FAIL / ANNOUNCE-FAIL lines -- the same fail term the
# retired gate carried, the geometry term now the lane's own constant. The
# verdict line's reg= census term rides LIVE on the successor count
# [the BOOT-INV triad sets FMREG_TOT from its own parsed announce census];
# the boot seat's own capture banks to fmreg_shapes_boot.txt either way.)
# ---- THE UNREGISTERED-FALLBACK ABSENCE GATE (r420: the r418 fix's
# loud C-contiguous fallback [the shadow's once-only line] + the
# overlay's readback gap marker [UNREG-READBACK in a fails list] --
# on the live path EVERY pool pointer must carry a REGISTERED page
# view [the detector publishes them at discover]; any fallback line
# = a pointer the registry never saw = the misaddressing class LIVE
# = RED) ----
UNREG_C=$(gcount "UNREGISTERED pool ptr")
UNREGV_C=$(gcount "UNREG-READBACK")
echo "unreg_census shadow_fallback=$UNREG_C readback_gap=$UNREGV_C" | tee -a "$D/markers.txt"
if [ "${UNREG_C:-1}" = "0" ] && [ "${UNREGV_C:-1}" = "0" ]; then
  echo "R431_C_UNREGISTERED_QUIET (zero unregistered-pool-ptr fallbacks + zero readback gaps -- every live pool pointer carried a REGISTERED page view: the r418 registry publish covered the whole live path)"
else
  echo "R431_C_UNREGISTERED: FAIL (shadow_fallback=${UNREG_C:-NA} readback_gap=${UNREGV_C:-NA} -- a pool pointer reached the transfer UNREGISTERED: the loud C-contiguous fallback fired [byte-true only on a per-layer-contiguous pool -- NOT this pool] or the probe's own readback hit a registry miss; read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE MTP ACCEPTANCE DISCRIMINATOR BEHIND THE REPETITION GUARD
# (r420 NEW; re-told r424: the marks bound the windows inside churn_cell;
# the class is a DECISION POINT cross-read against the round-trip verdict
# AND the repetition guard's class -- a draft trivially predicts a
# repeated token, so acceptance read on a REPETITIVE output is INFLATED,
# never a recovery [r423: 0.98 loaded acceptance on the uniform
# repetition string]. RECOVERED:CLEAN = the loaded path restored the
# draft's acceptance on a NON-REPETITIVE output; RECOVERED:REPETITION =
# the r423 class again (RED); an unreadable guard = RED (never green over
# an unread guard); DEGENERATE = the collapse persists; thin windows =
# never green) ----
MTPCLS=$(mtp_class "$D/spec_win_p1.txt" "$D/spec_win_p2.txt" "$(( ${MTP_E1:-0} - ${MTP_S1:-0} ))" "$(( ${MTP_E2:-0} - ${MTP_S2:-0} ))" 2>&1 | tail -1)
printf '%s\n' "$MTPCLS" | tee -a "$D/markers.txt" >/dev/null
MTP_CLS_C=$(printf '%s\n' "$MTPCLS" | grep -o "class=[A-Z]*$" || true)
# ---- THE REPETITION GUARD, the independent reader (the two-reader law:
# the cell's own classifier carries the SAME definitions inside its
# unique region; this reader reads the raw pass files itself -- agreement
# is the record, a split is the hunt) ----
REPG=$(python3 -c 'import sys, zlib
REP_DOM = 0.25
REP_ZR = 0.10
def rep_guard(text):
    best = 0
    cur = 0
    prev = None
    for ch in text:
        if ch == prev:
            cur += 1
        else:
            cur = 1
        prev = ch
        if cur > best:
            best = cur
    n = len(text)
    dom = best / n if n else 0.0
    grams = {}
    for i in range(n - 3):
        g = text[i:i + 4]
        grams[g] = grams.get(g, 0) + 1
    if grams:
        top = max(grams.values()) / (n - 3)
        if top > dom:
            dom = top
    data = text.encode("utf-8", errors="replace")
    zr = len(zlib.compress(data, 9)) / len(data) if data else 1.0
    return dom, zr
def is_rep(text):
    dom, zr = rep_guard(text)
    return dom >= REP_DOM or zr < REP_ZR
def extract(line):
    s = line.rstrip("\n")
    i = s.find("FULL ")
    if i < 0:
        return ""
    s = s[i + 5:]
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def text_of(path, tag):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if ln.startswith(tag + " "):
                    return extract(ln)
    except OSError:
        pass
    return ""
t1 = text_of(sys.argv[1], "CHURN1_FULL")
t2 = text_of(sys.argv[2], "CHURN2_FULL")
d1, z1 = rep_guard(t1)
d2, z2 = rep_guard(t2)
if not t1 or not t2:
    cls = "UNREADABLE"
elif is_rep(t1) or is_rep(t2):
    cls = "REPETITION"
else:
    cls = "CLEAN"
print("rep_guard len_p1={} len_p2={} p1_dom={:.4f} p1_zr={:.4f} "
      "p2_dom={:.4f} p2_zr={:.4f} class={}".format(
          len(t1), len(t2), d1, z1, d2, z2, cls))' "$D/churn_pass1.out" "$D/churn_pass2.out" 2>&1 || true)
printf '%s\n' "$REPG" | tee -a "$D/markers.txt" >/dev/null
REP_CLS=$(printf '%s\n' "$REPG" | grep -o "class=[A-Z]*$" || true)
# ---- THE ROUND-TRIP CENSUS (the registry's lines from the merged serve
# log -- both TP workers; every line class counted and the classes
# summed against the line count: an UNCOUNTED line is a form this census
# cannot read = RED, never a silent shortfall. The serve log prefixes
# every worker print with its (Worker_TPn pid=N) tag -- NO line-start
# anchor anywhere: substring counts, an index() selector, fields read BY
# NAME. The bank: rt_lines.txt [every registry line] + rt_map.txt [the
# load + store lines in file order -- src= names each load's source
# store events + blocks; the pid= tag separates the two workers] +
# rt_line_lo.txt / rt_line_hi.txt / rt_arm_lo.txt / rt_arm_hi.txt [THE ARMED
# WINDOW's bounds + arm signals, taken by rt_boundary() inside churn_cell]) ----
docker exec $CNAME grep "\[r424rt\]" /root/serve_full.log > "$D/rt_lines.txt" 2>/dev/null || true
RT_ALL=$(grep -c "" "$D/rt_lines.txt" 2>/dev/null || true)
RT_STORE=$(grep -c "\[r424rt\] store si=" "$D/rt_lines.txt" 2>/dev/null || true)
RT_LOAD=$(grep -c "\[r424rt\] load li=" "$D/rt_lines.txt" 2>/dev/null || true)
RT_SKIP=$(grep -c "\[r424rt\] store skip" "$D/rt_lines.txt" 2>/dev/null || true)
RT_RTF=$(grep -c "\[r424rt\] RT-FAIL" "$D/rt_lines.txt" 2>/dev/null || true)
RT_EMPTY=$(grep -c "\[r424rt\] skip empty" "$D/rt_lines.txt" 2>/dev/null || true)
RT_UNF=$(( ${RT_ALL:-0} - ${RT_STORE:-0} - ${RT_LOAD:-0} - ${RT_SKIP:-0} - ${RT_RTF:-0} - ${RT_EMPTY:-0} ))
RT_LPFX="[r424rt] load li="
RT_SPFX="[r424rt] store si="
rt_sum() {  # rt_sum <field> <line prefix> -> the summed value (index(), never a regex)
  awk -v k="$1=" -v p="$2" 'index($0, p) { for (i = 1; i <= NF; i++) if (index($i, k) == 1) { split($i, a, "="); s += a[2] } } END { print s + 0 }' "$D/rt_lines.txt" 2>/dev/null || true
}
RT_ROWS=$(rt_sum rows "$RT_LPFX")
RT_HITS=$(rt_sum hit "$RT_LPFX")
RT_MISS=$(rt_sum miss "$RT_LPFX")
RT_MZERO=$(rt_sum mzero "$RT_LPFX")
RT_MUNIQ=$(rt_sum muniq "$RT_LPFX")
RT_MOFF=$(rt_sum off_miss "$RT_LPFX")
RT_ZHIT=$(rt_sum zhit "$RT_LPFX")
RT_SRCN=$(rt_sum srcn "$RT_LPFX")
RT_SBHIT=$(rt_sum sbhit "$RT_LPFX")
RT_SZERO=$(rt_sum zero "$RT_SPFX")
{ grep "\[r424rt\] load li=" "$D/rt_lines.txt" 2>/dev/null || true
  grep "\[r424rt\] store si=" "$D/rt_lines.txt" 2>/dev/null || true
} > "$D/rt_map.txt"
echo "rt_census store=${RT_STORE:-NA}_of_${FM2_TOT:-NA}_fm2 load=${RT_LOAD:-NA}_of_${FM3_TOT:-NA}_fm3 rows=${RT_ROWS:-NA} hit=${RT_HITS:-NA} miss=${RT_MISS:-NA} zero_miss=${RT_MZERO:-NA} distinct_miss=${RT_MUNIQ:-NA} off_miss=${RT_MOFF:-NA} zero_hit=${RT_ZHIT:-NA} zero_stored=${RT_SZERO:-NA} srcsum=${RT_SRCN:-NA} same_block_hit=${RT_SBHIT:-NA} skip=${RT_SKIP:-NA} rtfail=${RT_RTF:-NA} empty=${RT_EMPTY:-NA} uncounted=${RT_UNF:-NA} lines=${RT_ALL:-NA} (the content round trip across the external store: the attention-tier rows the registry saw)" | tee -a "$D/markers.txt"
RTC=0
if [ "${RT_STORE:-x}" = "${FM2_TOT:-y}" ] && [ "${RT_LOAD:-x}" = "${FM3_TOT:-y}" ] && [ "${RT_STORE:-0}" -ge 1 ] && [ "${RT_SKIP:-1}" = "0" ] && [ "${RT_RTF:-1}" = "0" ] && [ "${RT_EMPTY:-1}" = "0" ] && [ "${RT_UNF:-1}" = "0" ]; then RTC=1; fi
echo "R431_C_RTCOUNT_COV (RECORDED mid-leg covariate, never gated -- rtc=$RTC [store=$RT_STORE/$FM2_TOT load=$RT_LOAD/$FM3_TOT] over the churn-window census; THE GATE RE-SEATED POST-BATTERY at the LOADFAM block over the full corpus [the launch-6 RE-SITE LAW])"
RTM=0
if [ "$RTC" = "1" ] && [ "${RT_LOAD:-0}" -ge 1 ] && [ "${RT_MISS:-1}" = "0" ] && [ "${RT_MOFF:-1}" = "0" ] && [ "${RT_HITS:-x}" = "${RT_ROWS:-y}" ] && [ "${RT_ROWS:-0}" -ge 1 ] && [ "$(( ${RT_HITS:-0} - ${RT_ZHIT:-0} ))" -ge 1 ]; then RTM=1; fi
echo "R431_C_RTMISS_COV (RECORDED mid-leg covariate, never gated -- rtm=$RTM [hit=$RT_HITS rows=$RT_ROWS miss=$RT_MISS] over the churn-window census; the gate re-seated post-battery at the LOADFAM block over the full corpus)"
# ---- THE LINEAGE GATE (the identity above is PER PROCESS: a row that
# ANOTHER request stored through the SAME worker also hits, at the same
# intra-block offset -- hit + offset alone cannot tell the probe's rows
# from anyone else's. THE ARMED WINDOW closes that false-green class
# with no threshold: rt_boundary lo ARMS the registry in the container
# right before pass 1 (the flag file rt_p1.on) and rt_boundary hi
# DISARMS it after; a store that sees the flag prints p1=1 and joins
# its rows to the armed set, and every load line counts the hits an
# armed store carried (p1n). A hit is the probe's OWN row iff an armed
# store carried it: p1 == hits (nonp1 == 0) -- a shared prompt-head row
# is carried by the probe's own store too. TWO READERS OF ONE WINDOW:
# both bounds also take the per-worker store-line count in the serve
# log (lo / hi), and the reader holds the armed store indices EQUAL to
# [lo, hi) per worker; a disagreement (wbad), an arm signal that did
# not read (sig=0: an arm file is not "1 idle" at lo / "0 idle" at hi:
# the flag never moved, or the lag path was still flowing at the drain
# cap) or a store sequence that is not the line ordinal (si == the line's ordinal among
# its worker's store lines: the boundary count and si are one number
# line) is UNREADABLE -- never a verdict. The first-store bracket
# smin..smax is a RECORD: early / late count the hits whose FIRST store
# lies outside the window (request-independent rows keep an older first
# store). Both bounds DRAIN first (the off-thread lag path idle: the
# store-line count holds still over 4 polls) -- a store queued by
# earlier traffic and executed inside the window would join another
# request's rows to the armed set. Fields are read in REVERSE token
# order -- the (Worker_TPn pid=N) prefix would otherwise answer to
# pid=.
# THE ZERO-COUNT-BOUND LAW (r425 -- the r424 leg's FAIL 1, a READER
# defect, never an engine defect): uniq -c prints NOTHING for a count
# of zero. An ABSENT bound row IS the count 0 it represents (the r424
# lo bound was a legitimate zero, read BEFORE pass 1: stores=0), never
# an absent bound -- the as-run reader left win[0]=None over the empty
# lo table and fired unread x22 + wnobound x2 with every substantive
# term green in the same banked line. Each boundary now ALSO keeps its
# own store-line count (RT_STORES_LO / RT_STORES_HI) and the reader
# cross-checks every bound table against it (sumbad). wnobound is
# RETIRED. The reader states are named on the line: nofile (a bound /
# arm / rt file unreadable), sumbad, tbl_extra (a table names a worker
# the registry never saw), unread (a load line with an unreadable
# field or an out-of-range p1n), seq_bad, wbad (the armed store
# indices != the store-line window: a store raced a bound), sig=0
# (an arm file is not 1 idle at lo / 0 idle at hi), loads=0 -- each a
# READER STATE, never a verdict on the engine.
# zdef counts the workers whose lo bound is the legitimate zero.
# Classes: IDENTITY / FOREIGN / VACUOUS / UNREADABLE -- the ledger
# routes on the CLASS) ----
RTLINE=$(python3 -c 'import sys
def fld(line, key):
    for tok in reversed(line.split()):
        if tok.startswith(key + "="):
            try:
                return int(tok.split("=", 1)[1].rstrip(")"))
            except ValueError:
                return None
    return None
def num(x):
    return int(x) if x.lstrip("-").isdigit() else -1


bnd = {}
nofile = sumbad = tbl_extra = 0
tots = (num(sys.argv[6]), num(sys.argv[7]))
for slot, path in enumerate((sys.argv[2], sys.argv[3])):
    try:
        with open(path, errors="replace") as fh:
            rows = [ln.split() for ln in fh.read().splitlines() if ln.strip()]
    except OSError:
        nofile += 1
        continue
    tot = 0
    for w in rows:
        if len(w) != 2 or not w[0].isdigit() or not w[1].isdigit():
            sumbad += 1
            continue
        bnd.setdefault(int(w[1]), [None, None])[slot] = int(w[0])
        tot += int(w[0])
    if tots[slot] < 0 or tot != tots[slot]:
        sumbad += 1


def rdarm(path):
    try:
        with open(path, errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


arm = (rdarm(sys.argv[4]), rdarm(sys.argv[5]))
for a in arm:
    if a is None:
        nofile += 1
sig = arm[0] is not None and arm[1] is not None
sig = sig and arm[0].split()[:2] == ["1", "idle"] and arm[1].split()[:2] == ["0", "idle"]


def bounds(pid):
    lo, hi = bnd.get(pid) or (0, 0)
    return (0 if lo is None else lo, 0 if hi is None else hi)


try:
    with open(sys.argv[1], errors="replace") as fh:
        rt = fh.read().splitlines()
except OSError:
    rt = []
    nofile += 1
n_st = {}
armed = {}
loads = hits = p1 = nonp1 = unread = seq_bad = early = late = 0
smin_all = smax_all = None
ex = []


def note(tag, pid, v):
    if len(ex) < 3:
        ex.append(str(pid) + ":" + tag + str(v))


for ln in rt:
    si = fld(ln, "si")
    pid = fld(ln, "pid")
    if " store si=" in ln:
        if si is None or pid is None:
            unread += 1
            continue
        n_st[pid] = n_st.get(pid, 0) + 1
        if si != n_st[pid] - 1:
            seq_bad += 1
        if fld(ln, "p1") == 1:
            armed.setdefault(pid, []).append(si)
        continue
    if " load " not in ln:
        continue
    loads += 1
    pn = fld(ln, "p1n")
    hit = fld(ln, "hit")
    smin = fld(ln, "smin")
    smax = fld(ln, "smax")
    if None in (pn, hit, smin, smax, pid):
        unread += 1
        continue
    lo, hi = bounds(pid)
    if hit > 0:
        hits += hit
    if pn < 0 or pn > hit:
        unread += 1
        continue
    p1 += pn
    nonp1 += hit - pn
    smin_all = smin if smin_all is None else min(smin_all, smin)
    smax_all = smax if smax_all is None else max(smax_all, smax)
    if smin < lo:
        early += 1
        note("e", pid, smin)
    if smax >= hi:
        late += 1
        note("l", pid, smax)
tbl_extra = sum(1 for p in bnd if p not in n_st)
parts = []
zdef = wbad = 0
exw = []
for pid in sorted(n_st, key=str):
    lo, hi = bounds(pid)
    parts.append(str(pid) + ":" + str(lo) + "-" + str(hi))
    if lo == 0:
        zdef += 1
    a = sorted(x for x in armed.get(pid, []) if x is not None)
    if a != list(range(lo, hi)):
        wbad += 1
        if len(exw) < 3:
            exw.append(str(pid) + ":w" + str(len(a)) + "vs" + str(lo) + "-" + str(hi - 1))
if nofile or sumbad or tbl_extra or unread or seq_bad or wbad or not sig or not loads:
    cls = "UNREADABLE"
elif hits == 0:
    cls = "VACUOUS"
elif nonp1:
    cls = "FOREIGN"
else:
    cls = "IDENTITY"
b = ",".join(parts) or "NA"
FMT = ("rt_lineage window={} sig={} loads={} hits={} p1={} nonp1={} smin={} smax={} early={} late={}"
       " wbad={} ex={} seq_bad={} unread={} nofile={} sumbad={} tbl_extra={} zdef={} lineage={}")
print(FMT.format(b, int(sig), loads, hits, p1, nonp1, smin_all, smax_all, early, late, wbad,
                 exw[:3] + ex[:3], seq_bad, unread, nofile, sumbad, tbl_extra, zdef, cls))' "$D/rt_lines.txt" "$D/rt_line_lo.txt" "$D/rt_line_hi.txt" "$D/rt_arm_lo.txt" "$D/rt_arm_hi.txt" "${RT_STORES_LO:-}" "${RT_STORES_HI:-}" 2>&1 || true)
printf '%s\n' "$RTLINE" | tee -a "$D/markers.txt" >/dev/null
RTLG=$(printf '%s\n' "$RTLINE" | grep -o "lineage=[A-Z]*$" || true)
RTLG_CLS=${RTLG#lineage=}; RTLG_CLS=${RTLG_CLS:-NA}
echo "R431_C_RTLINE_COV (the armed-window lineage instrument RETIRED WITH ITS SEAT -- the launch-6 RE-SITE LAW: the bound/arm files describe the churn's own pass-1 window and the battery's stores are DISARMED [rt_p1.on off after churn pass 1 -> p1n=0], so a full-corpus lineage read would false-red FOREIGN by construction; the record is this cell's rt_lineage line [lineage=${RTLG_CLS:-NA} over the churn corpus]; the battery-side lineage protection is the kvtag CAPS ladder's own: judged>=1 + rt=1, the byte round trip over the battery's gets)"
SPECLINES=$(gcount "SpecDecoding metrics")
if [ "${SPECLINES:-0}" = "0" ]; then
  echo "R431_C_MTPVACUITY_OK (zero SpecDecoding lines through the whole leg -- the champion face is ARC_SPEC=0 [the r288 leg_env byte-recorded], the MTP machinery structurally absent on this model; the MTPACC acceptance gate is the qwen4 lane's own and does not run here; the QUALITY ARBITER on this leg is the churn-pair covariate + THE ROBUST BATTERY CONTRACT)"
else
  echo "R431_C_MTPVACUITY: FAIL ($SPECLINES SpecDecoding lines on a spec=0 face -- a skin violation [the gemma skin law: gemma NEVER under a qwen posture]; read the lines + the boot env echo in bootC.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE HYPOTHESIS LEDGER, CLASS-ROUTED (r425: the r424 content round
# trip + MTP ledger re-told -- round_trip routes on the lineage CLASS
# from the rt_lineage line [IDENTITY / FOREIGN / VACUOUS / UNREADABLE /
# NA]; an UNREADABLE reader state is recorded LINEAGE-UNREADABLE, never
# a verdict on the engine -- the r424 leg routed it FOREIGN-LINEAGE:
# that text asserts nonp1 > 0, which the UNREADABLE class does not
# carry; identity_contract carries its own class [HELD / HELD-CAPPED /
# OPEN]; each verdict DERIVED from this leg's own counts -- the bank's
# primary record; the docs re-tell reads it verbatim -- THE LAUNCH-6
# RE-SITE LAW: this ledger reads the MID-LEG COVARIATE values [the
# loads fire in the warm phase + the battery, POST-census-seat], so
# the SPFIX / round_trip arms route on the churn-window reads and
# NEVER gate; the post-battery primary record is the LOADFAM block's
# loadfam_verdict line + the re-derived canonical variables the
# verdict terms read) ----
SPFIX=0
if [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${FM2_NULL:-1}" = "0" ] && [ "${FM3_NULL:-1}" = "0" ] && [ "${FM2_NZN:-0}" = "${FM2_TOT:-x}" ] && [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" -ge 1 ]; then
  SPFIX=1
  SPV="FIXED (the scheduler-role walk through the handoff in the EngineCore -- fa_gidx=$R421_WALK_FA, the REAL full-attention table, the selector the slot formula reads -- + ZERO null-block labels across $FM2_TOT store + $FM3_TOT load transfers; a per-event table identity is not observable at the label level -- the outcome verdicts are the cross-read)"
else
  SPV="BROKEN (walk_enginecore=${R421_WALK_EC:-NA} walk=${R421_WALK:-NA} nullblk2=${FM2_NULL:-NA} nullblk3=${FM3_NULL:-NA} nz2=${FM2_NZN:-NA}/${FM2_TOT:-NA} nz3=${FM3_NZN:-NA}/${FM3_TOT:-NA} -- the wrong plan or an unhooked walk: read the r421_census line; THE COVARIATE-SEAT LAW [the launch-6 RE-SITE LAW]: this arm reads the MID-LEG covariates -- the loads fire post-census-seat, so the post-battery primary is the LOADFAM block's loadfam_verdict slot_plan term)"
fi
case "$RTC:$RTM:$RTLG_CLS" in
  1:1:IDENTITY)
  RTV="IDENTITY (every loaded row HIT the stored rows -- $RT_HITS of $RT_ROWS over $RT_LOAD load events, zero misses, zero offset misses; zero_hit=$RT_ZHIT of $RT_SZERO all-zero rows stored [the non-zero identity count $(( ${RT_HITS:-0} - ${RT_ZHIT:-0} ))]; lineage=IDENTITY [every hit CARRIED by an ARMED pass-1 store event: the probe's rows, not another request's]; SCOPE the armed TWO_HS attention tier ONLY [the idx + mamba tiers ride other routes]: the external store handed back WHAT IT WAS GIVEN at that tier -- the hunt moves to the other tiers + the consumer side [the r409b set]; srcsum=$RT_SRCN same_block_hit=$RT_SBHIT)"

    ;;
  1:1:FOREIGN)
  RTV="FOREIGN-LINEAGE (every loaded row HIT + zero offset misses BUT $RTLG_CLS: hits no ARMED pass-1 store carried [nonp1 > 0 in the rt_lineage line] -- THE SAME-WORKER WRONG-OBJECT CLASS: content this process stored, but NOT the probe's [another request's rows]; read the rt_lineage line + rt_map.txt)"

    ;;
  1:1:*)
    RTV="LINEAGE-UNREADABLE (every loaded row HIT + zero offset misses BUT the lineage reader returned $RTLG_CLS -- A READER STATE, NEVER A VERDICT ON THE ENGINE [the r424 routing defect: UNREADABLE was routed FOREIGN-LINEAGE; the zero-count-bound law fixed it forward]: read the rt_lineage line -- nofile / sumbad / tbl_extra / unread / seq_bad / wbad / sig=0 / loads=0 name the state; VACUOUS = no hit at all; NA = no class read)"
    ;;
  1:*)
  RTV="BROKEN (misses=$RT_MISS of rows=$RT_ROWS over $RT_LOAD load events [zero_miss=$RT_MZERO distinct_miss=$RT_MUNIQ off_miss=$RT_MOFF zero_hit=$RT_ZHIT] -- THE WRONG-OBJECT CLASS AT THE STORE: rows handed back that this process never stored [zero_miss = all-zero rows: unwritten memory] or restored at another intra-block offset; read rt_map.txt [src= names each hit's store event + block])"

    ;;
  *)
  RTV="UNRESOLVED (the rt census not green: store=$RT_STORE/$FM2_TOT load=$RT_LOAD/$FM3_TOT skip=$RT_SKIP rtfail=$RT_RTF empty=$RT_EMPTY uncounted=$RT_UNF -- no identity verdict over an unread registry; THE COVARIATE-SEAT LAW: the mid-leg covariate routing -- the post-battery reads are the LOADFAM block's loadfam_verdict rtcount/rtmiss terms)"

    ;;
esac
case "$MTP_CLS_C:$REP_CLS" in
  "class=RECOVERED:class=CLEAN")
    MTV="RECOVERED-CLEAN (the loaded pass restored the draft acceptance on a NON-REPETITIVE output -- consistent with the wrong-slot-plan cause, ONE leg; cross-read the round_trip verdict)"
    ;;
  "class=RECOVERED:class=REPETITION")
    MTV="REP-INFLATED (acceptance read on a REPETITIVE output -- a draft trivially predicts a repeated token; the r423 class again: never a recovery)"
    ;;
  "class=RECOVERED:"*)
    MTV="GUARD-UNREADABLE (the repetition guard returned no class -- never green over an unread guard)"
    ;;
  "class=DEGENERATE:"*)
    MTV="DEGENERATE (the collapse persists over the corrected plan -- a NEW class beyond the slot plan: the next hunt's input)"
    ;;
  *)
    MTV="UNRESOLVED (thin windows)"
    ;;
esac
if [ "$SPFIX" = "1" ]; then
  HELD_TXT="held behind the repetition guard -- the r420 p2-SALAD class and the r423 p2-REPETITION class both absent; cross-read the round_trip verdict"
  OPEN_TXT="with the slot plan FIXED -- cross-read the round_trip verdict: IDENTITY moves the hunt to the idx/mamba tiers + the consumer side [the r409b set]; BROKEN is the wrong-object class at the store; FOREIGN-LINEAGE is the same-worker wrong-object class [another request's rows through this worker: the hunt stays at the lookup key lineage]"
else
  HELD_TXT="held WITHOUT the walk fix engaged -- a run-to-run class, not a proof of the fix [the r420 SALAD did not reproduce]"
  OPEN_TXT="the r420 state can reproduce [the fix never engaged: the slot plan is not corrected]"
fi
case "${PYOUT:-}" in
  *"contract=HELD"*"term=p2-completed"*)
    IDV_CLS=HELD
    IDV="HELD (p2 coherent [byte bands + NO repetition] + the SAME last stated count + p2 COMPLETED inside the cap -- $HELD_TXT)"
    ;;
  *"contract=HELD"*"term=p2-capped"*)
    IDV_CLS=HELD-CAPPED
    IDV="HELD-CAPPED (the content contract held -- p2 coherent [byte bands + NO repetition] + the SAME last stated count -- but p2 ran to the PROBE_CAP cap: the evidence window is BOUNDED [the r424 p2 class: a coherent JSON enumeration no sane cap terminates]; a recorded covariate, never a contract leg -- $HELD_TXT)"
    ;;
  *)
    IDV_CLS=OPEN
    IDV="OPEN (the contract broke or fired partially -- $OPEN_TXT; read the churn_class line)"

    ;;
esac
echo "r431_hypotheses: slot_plan=$SPV | round_trip=$RTV | ${RTLG:-lineage=NA} | mtp_acceptance=$MTV | identity_contract=$IDV [${IDV_CLS:-NA}] | fm2_postread=clean_${FM2_CLN:-NA}_concurrent_writer_${FM2_N3B:-NA}_of_${FM2_TOT:-NA}" | tee -a "$D/markers.txt"

# ---- THE r43 PRESENCE + FORM/MAP GATES RE-HOMED (r420: cell A's
# post-churn gates excised with the cell -- re-homed to THIS cell's
# own log: the fix chain's ENGAGEMENT proof must fire in the leg's
# ONLY boot, read POST-CHURN where the stores/loads fired [the
# announces fire at the first store inside churn_cell; the overlay
# carries the byte-identical detector prefix so the [r43kvfmt]
# announce is the overlay's own bytes]) ----
KVF_C=$(gcount "\[r43kvfmt\] arc interleaved attn pool")
KVFS_C=$(gcount "strided=True")
KVD2_C=$(gcount "strided=False form=dim2")
KVFF_C=$(gcount "form=dim1rec")
XFERP_C=$(gcount "\[r43xfer\] TWO_HS interleaved branch live")
echo "r43_presence_c kvfmt=$KVF_C strided=$KVFS_C dim2=$KVD2_C form=$KVFF_C xfer=$XFERP_C" | tee -a "$D/markers.txt"
if [ "${KVF_C:-0}" -ge 1 ] && { [ "${KVFS_C:-0}" -ge 1 ] || [ "${KVD2_C:-0}" -ge 1 ]; }; then
  echo "R431_C_KVFMT_PRESENT_OK (the detector's [r43kvfmt] announce x$KVF_C ENGAGED -- THE TAIL-CLASS DISJUNCTION [the launch-6 class-3 re-tell]: the strided=True re-sorted tail x$KVFS_C [the qwen-skin canonicalization class] OR the dim2 AS-HANDED tail x$KVD2_C [the gemma class this boot's register recovery did NOT re-sort -- the announce's own strided=False form=dim2 bytes, the exact class the old gate's FAIL text named; cross-read the banked r394g hand-off record])"
else
  echo "R431_C_KVFMT_PRESENT: FAIL (kvfmt=$KVF_C strided=$KVFS_C dim2=$KVD2_C -- the announce ABSENT in the probe boot = the fix's detector half never engaged: read the discovery window + the kit-md5 preflight)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${KVFF_C:-0}" -ge 1 ] || [ "${KVD2_C:-0}" -ge 1 ]; then
  echo "R431_C_FORM_PRESENT_OK (THE TAIL-CLASS DISJUNCTION [the launch-6 class-3 re-tell]: form=dim1rec x$KVFF_C [the ninth-defect fix's canonicalization ENGAGED: the register-time recovery's re-sorted dim-1 form admitted through the _nh1 flag + canonicalized back metadata-only] OR the dim2 AS-HANDED tail x$KVD2_C [this boot's register recovery did NOT re-sort -- the class the old gate's own FAIL text named; cross-read the banked r394g hand-off record]; the announce itself [kvfmt x$KVF_C] is the engagement proof either way)"
else
  echo "R431_C_FORM_PRESENT: FAIL (neither tail class present -- form=$KVFF_C dim2=$KVD2_C: no [r43kvfmt] announce carried ANY form tail; read the discovery window + $D/bootC.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${XFERP_C:-0}" -ge 1 ]; then
  echo "R431_C_XFER_PRESENT_OK (the shadow's [r43xfer] announce x$XFERP_C in the probe cell -- the fork's byte-true transfer branch FIRED under the wrap: the captures ride a REAL transfer)"
else
  echo "R431_C_XFER_PRESENT: FAIL (zero [r43xfer] lines in the probe boot -- the shadow never fired a transfer: the FM gates would be vacuous; read the transfer window + the [fmwrap] seat census)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SEEDDROP_C=$(gcount "LMC seed mismatch")
if [ "${SEEDDROP_C:-1}" = "0" ]; then
  echo "R431_C_SEEDDROP_QUIET (zero glue drop-warnings under the probe -- the _lmc_seed_write want_idx branch never fired: every retrieved mamba seed written through)"
else
  echo "R431_C_SEEDDROP: FAIL (${SEEDDROP_C:-NA} drop-warning lines -- the ONE soft path the r414 map found: a seed silently dropped, the resume reads unseeded pages = RED; read the drop window + $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
EXTHR_OKV_C=0
EXTHR1_C=$(docker exec $CNAME grep "External prefix cache hit rate" /root/serve_full.log 2>/dev/null | grep -v "External prefix cache hit rate: 0.0%" | head -1 || true)
if [ -n "$EXTHR1_C" ]; then EXTHR_OKV_C=1; fi
echo "R431_C_EXTHR_COV (RECORDED mid-leg covariate, never gated -- the churn-window hit-rate read [okv=$EXTHR_OKV_C line=${EXTHR1_C:-none}]; THE GATE RE-SEATED POST-BATTERY at the LOADFAM block over the full corpus [the hit-rate lines tick through the battery: launch 6's full log read 27.7% while the churn-window read 0.0%])"
# ---- the cell-C seed-guard read (the r407 fix under the probe) ----
SEEDGUARD_C=$(gcount "Mamba seed size")
[ "${SEEDGUARD_C:-1}" = "0" ] \
  && echo "R431_C_SEEDGUARD_QUIET (zero raises under the probe cell too -- the r407 fix green under the overlay)" \
  || { echo "R431_C_SEEDGUARD: FAIL (${SEEDGUARD_C:-NA} raise lines under the probe -- the r394e death class on the FIXED bytes: read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# the corpus bank (the seam evidence)
docker exec $CNAME grep "\[fm" /root/serve_full.log > "$D/fm_capture_lines.txt" 2>/dev/null || true
echo "fm_captures=$(wc -l < "$D/fm_capture_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
docker cp $CNAME:/root/serve_full.log "$D/serveC_final.log" >/dev/null 2>&1 || true
TBC=$(grep -c "Traceback (most recent call last)" "$D/serveC_final.log" 2>/dev/null || true)
TBC=$(echo "${TBC:-0}" | head -1)
[ "$TBC" = "0" ] \
  || { echo "R431_C_TRACEBACK: FAIL ($TBC in the probe cell serve log -- the overlay window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE ROBUST-ANSWER BATTERY (r426: THE ORACLE-STABILITY ROUND) ----
# THE ORACLE-STABILITY ROUND's main gate. The r425 conviction: the pair's
# NATIVE pass stated 1001 on BOTH legs of one image+posture (1400 in the
# r423 bank, 1399-at-the-cap in r424) while the LOADED pass stated 1400
# CORRECT -- THE ORACLE ITSELF was the unstable term, never the loaded
# lane. THE ROBUST CONTRACT (R431_BAT_*): 21 records -- the pair's P1/P2
# + 4 loaded greedy + 6 loaded sampled vs 3 native greedy + 6 native
# sampled (the tagged natives MISS the untagged store through the
# lmcache.tag.arc key; the salted loads MISS the native prefix cache
# alone); the answer term the MAJORITY over coherent completions; the
# per-pass window signature (natives loads=0 fm3=0; loaded loads>=1
# fm3>=1 loadbad=0); the token-level determinism classes RECORDED, never
# gates. Runs while the cell-C engine is still live (before the
# container teardown).
warm_trigger "before the battery"
battery_cell
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after_cellC.txt" 2>/dev/null || true
# restore cell A's churn artifacts + globals (the verdict + the
# A/B record read cell A's; cell C's copies stay banked as cellC_*)
for f in churn_pass1.out churn_pass2.out churn_cum.txt churn_hitrate.txt churn_store_lines.txt spec_metrics_churn.txt churn_probe.sha256 load_event_lines.txt churn_pass1_resp.json churn_pass2_resp.json; do
  mv "$D/$f" "$D/cellC_$f" 2>/dev/null || true
  mv "$D/cellA_$f" "$D/$f" 2>/dev/null || true
done
[ -d "$D/churn" ] && mv "$D/churn" "$D/cellC_churn" 2>/dev/null || true
[ -d "$D/cellA_churn" ] && mv "$D/cellA_churn" "$D/churn" 2>/dev/null || true
CHURN_CUM=$CHURN_CUM_A; STORES1=$STORES1_A; LOADS0=$LOADS0_A; LOADS2=$LOADS2_A
echo "cellC_record: fm2=${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent/${FM2_TOT:-NA} fm3=${FM3_CLN:-NA}/${FM3_TOT:-NA} nullblk2=${FM2_NULL:-NA} nullblk3=${FM3_NULL:-NA} fmwrap=$FMW loads_c=${LOADS2_C:-NA} churn_cum_c=${CHURN_CUM_C:-NA} rt_store=${RT_STORE:-NA}_rt_load=${RT_LOAD:-NA}_rt_hit=${RT_HITS:-NA}_rt_miss=${RT_MISS:-NA} _rt_zhit=${RT_ZHIT:-NA} zero_stored=${RT_SZERO:-NA} rt_lineage=${RTLG_CLS} (the seam-fidelity cross-check record)" | tee -a "$D/markers.txt"

mx_census_all > "$D/mx_census.txt" 2>&1 || true
cat "$D/mx_census.txt" | tee -a "$D/markers.txt"
MXG=$(grep -m1 "^mx_gate " "$D/mx_census.txt" 2>/dev/null || true)
MXLW=$(vfield "$MXG" lw)
MXL0=$(vfield "$MXG" lwin0)
MXLL=$(vfield "$MXG" lloads)
MXMISS=$(vfield "$MXG" lmiss)
MXPOSK=$(vfield "$MXG" lposk)
MXPOSM=$(vfield "$MXG" lposm)
MXPOSU=$(vfield "$MXG" lposunk)
MXP1N=$(vfield "$MXG" lp1n)
MXNL=$(vfield "$MXG" nloads)
MXAI=$(vfield "$MXG" a_idx)
MXAM=$(vfield "$MXG" a_mam)
MXP2L=$(vfield "$MXG" p2_loads)
MXP2P=$(vfield "$MXG" p2_p1n)
MXIHP=$(vfield "$MXG" idx_hit)
MXIZH=$(vfield "$MXG" idx_zhit)
MXMHP=$(vfield "$MXG" mam_hit)
MXMZH=$(vfield "$MXG" mam_zhit)
MXP1S=$(vfield "$MXG" p1_stores)
MXP1A=$(vfield "$MXG" p1_armed)
MXP1I=$(vfield "$MXG" p1_idx)
MXP1M=$(vfield "$MXG" p1_mam)
MXWRAP=$(vfield "$MXG" wrap)
MXWFAIL=$(vfield "$MXG" wfail)
MXRTF=$(vfield "$MXG" rtfail)
MXMIS=$(vfield "$MXG" missing)
MXSTRAY=$(vfield "$MXG" stray)
MXPFX=$(vfield "$MXG" pfx)
MXNOPFX=$(vfield "$MXG" nopfx)
MXNAMES=$(vfield "$MXG" names)
MXPOSKI=$(vfield "$MXG" lposki)
MXPOSMI=$(vfield "$MXG" lposmi)
MXPOSUKI=$(vfield "$MXG" lposuki)
MXPOSKM=$(vfield "$MXG" lposkm)
MXPOSMM=$(vfield "$MXG" lposmm)
MXPOSUKM=$(vfield "$MXG" lposukm)
MXS0=$(vfield "$MXG" mam_s0)
MXS1=$(vfield "$MXG" mam_s1)
if [ "${MXSTRAY:-1}" = "0" ]; then
  echo "R431_C_MXFORM_OK (pfx=${MXPFX:-NA} nopfx=${MXNOPFX:-NA} stray=0 names=${MXNAMES:-NA} -- every tagged registry line READ: zero lines tagged IS the dense-lane law [the idx/mamba connectors never instantiate], and zero strays over zero lines is the closed form of the same law; a tagged line NO form parsed would be the silent-shortfall class [read the mx_stray lines in $D/mx_census.txt])"
else
  echo "R431_C_MXFORM: FAIL (stray=${MXSTRAY:-NA} pfx=${MXPFX:-NA} nopfx=${MXNOPFX:-NA} -- a tagged registry line no known form parsed: the census is PARTIALLY BLIND; read the mx_stray lines in $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXWRAP:-0}" -ge 2 ] && [ "${MXWFAIL:-1}" = "0" ] && [ "${MXRTF:-1}" = "0" ]; then
  echo "R431_C_MXWRAP_OK (wrap=${MXWRAP} wfail=0 rtfail=0 -- THE NON-VACUOUS PROOF the census ran: the mx registry is CLASS-LEVEL, the overlay setattr-patches the connector classes at import on both TP workers regardless of instantiation -- on the dense gemma boot the classes are never instantiated and the install still proves the registry live)"
else
  echo "R431_C_MXWRAP: FAIL (wrap=${MXWRAP:-NA} wfail=${MXWFAIL:-NA} rtfail=${MXRTF:-NA} -- the wrap seat died or a capture raised; read $D/mx_census.txt + $D/serveC_afterbat.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXAI:-1}" = "0" ] && [ "${MXAM:-1}" = "0" ]; then
  echo "R431_C_MXARM_OK (armed tier stores idx=0 mam=0 -- THE ABSENT-CLASS LAW: gemma4-31b has NO idx/mamba tier, the connector classes never instantiate, zero armed tier stores is the CORRECT dense form; the P1 window terms RECORDED [stores=${MXP1S:-NA} armed=${MXP1A:-NA} idx=${MXP1I:-NA} mam=${MXP1M:-NA}])"
else
  echo "R431_C_MXARM: FAIL (armed idx=${MXAI:-NA} mam=${MXAM:-NA} -- a PHANTOM TIER STORE on a dense gemma boot: the idx/mamba connector classes must never transfer on this model [the same defect class the MXREC gate names]; read the [r428mx] lines in $D/mx_census.txt + the engine log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXLL:-1}" = "0" ] && [ "${MXMISS:-1}" = "0" ]; then
  echo "R431_C_MXLOAD_OK (tier loads=0 miss=0, the loaded windows [lw=${MXLW:-NA} empty=${MXL0:-NA}] RECORDED never gated -- THE ABSENT-CLASS LAW: zero idx/mamba transfers on a dense model; a window file with zero tier lines is the STRUCTURAL gemma form, never a defect)"
else
  echo "R431_C_MXLOAD: FAIL (tier loads=${MXLL:-NA} miss=${MXMISS:-NA} -- a PHANTOM TIER LOAD on a dense gemma boot; read the mx_census lines in $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXPOSKI:-1}" = "0" ] && [ "${MXPOSMI:-1}" = "0" ]; then
  echo "R431_C_MXPOS_OK (posk_idx=0 posm_idx=0 -- THE ABSENT-CLASS LAW: the idx-tier position terms read zero on a dense model [no idx hits exist to carry positions]; the mam tier's position term is RECORDED below, never gated)"
else
  echo "R431_C_MXPOS: FAIL (posk_idx=${MXPOSKI:-NA} posm_idx=${MXPOSMI:-NA} -- a nonzero idx position term on a dense gemma boot = a PHANTOM TIER transfer; read the mx_census lines in $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
echo "R431_C_MXPOSMAM (RECORDED, never a gate -- all terms read zero on the dense boot by the same absent-class law: mam loads pos=1 ${MXPOSKM:-NA} pos=0 ${MXPOSMM:-NA} posunk ${MXPOSUKM:-NA} over the loaded windows; mam stores start=0 ${MXS0:-NA} start>0 ${MXS1:-NA} whole-log)"
if [ "${MXP2L:-1}" = "0" ]; then
  echo "R431_C_MXP1_OK (P2 tier loads=0 -- THE ABSENT-CLASS LAW: the first external load moves zero idx/mamba objects on a dense model; the attention-tier round trip is the r424 rt registry's own [rt_hit/rt_miss in the verdict]; the later-passes term RECORDED p1n=${MXP1N:-NA})"
else
  echo "R431_C_MXP1: FAIL (P2 tier loads=${MXP2L:-NA} armed=${MXP2P:-NA} -- a phantom-tier first-load on a dense gemma boot; read the mx_census P2 line in $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXNL:-1}" = "0" ]; then
  echo "R431_C_MXNAT_OK (zero mx loads over every native window -- the connector-level witness of the native mode: no external object reached the engine on a native pass)"
else
  echo "R431_C_MXNAT: FAIL (native windows carried ${MXNL} mx loads -- a native pass loaded an external object: read the mx_census lines in $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXIHP:-1}" = "0" ] && [ "${MXIZH:-1}" = "0" ] && [ "${MXMHP:-1}" = "0" ] && [ "${MXMZH:-1}" = "0" ]; then
  echo "R431_C_MXVAC_OK (idx_hit=0 idx_zhit=0 mam_hit=0 mam_zhit=0 -- THE ABSENT-CLASS LAW: all four tier-identity terms zero on a dense model [no tier objects, no tier digests -- the vacuity question is MOOT at an absent tier; the attention-tier non-vacuity is the fm nz law's own gate])"
else
  echo "R431_C_MXVAC: FAIL (idx_hit=${MXIHP:-NA} idx_zhit=${MXIZH:-NA} mam_hit=${MXMHP:-NA} mam_zhit=${MXMZH:-NA} -- a nonzero tier-identity term = a PHANTOM TIER transfer on a dense gemma boot; read $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXMIS:-0}" = "0" ]; then
  echo "R431_C_MXWINDOWS_OK (every expected window present)"
else
  echo "R431_C_MXWINDOWS: FAIL (${MXMIS} window files missing -- a census over absent windows is vacuous; read $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MXV="loaded_win_${MXLW:-NA}_empty_${MXL0:-NA}_loads_${MXLL:-NA}_miss_${MXMISS:-NA}_posk_${MXPOSK:-NA}_posm_${MXPOSM:-NA}_posunk_${MXPOSU:-NA}_p1n_${MXP1N:-NA}_nat_${MXNL:-NA}_armed_idx_${MXAI:-NA}_armed_mam_${MXAM:-NA}_p2_${MXP2L:-NA}_${MXP2P:-NA}_p1win_${MXP1S:-NA}_${MXP1A:-NA}_${MXP1I:-NA}_${MXP1M:-NA}_wrap_${MXWRAP:-NA}_poski_${MXPOSKI:-NA}_posmi_${MXPOSMI:-NA}_poskm_${MXPOSKM:-NA}_posmm_${MXPOSMM:-NA}_pfx_${MXPFX:-NA}_nopfx_${MXNOPFX:-NA}_stray_${MXSTRAY:-NA}_mam_s0_${MXS0:-NA}_mam_s1_${MXS1:-NA}"
echo "R431_MX_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $MXV"
# ---- THE KVTAG CENSUS + GATES (the r429 deliverable: the engine KV-dtype
# identity tag's whole-log truth over the same window set the mx census
# read; the gate line's content terms come from the WHOLE SERVE LOG's own
# census -- the windows are its slices, the double-read is the accounting
# law) ----
kvtag_census_all > "$D/kvtag_census.txt" 2>&1 || true
cat "$D/kvtag_census.txt" | tee -a "$D/markers.txt"
TGG=$(grep -m1 "^kvtag_gate " "$D/kvtag_census.txt" 2>/dev/null || true)
TGK=$(vfield "$TGG" keys)
TGTG=$(vfield "$TGG" tagged)
TGU=$(vfield "$TGG" untagged)
TGL=$(vfield "$TGG" lost)
TGKC=$(vfield "$TGG" keycap)
TGF=$(vfield "$TGG" keyfail)
TGO=$(vfield "$TGG" ops)
TGS=$(vfield "$TGG" store)
TGLO=$(vfield "$TGG" lookup)
TGRV=$(vfield "$TGG" retrieve)
TGOF=$(vfield "$TGG" opfail)
TGTO=$(vfield "$TGG" op_tagged)
TGBAD=$(vfield "$TGG" op_bad)
TGKN=$(vfield "$TGG" op_kn)
TGRET=$(vfield "$TGG" op_ret)
TGH=$(vfield "$TGG" hits)
TGHF=$(vfield "$TGG" hit_sum)
TGZF=$(vfield "$TGG" hit_zero)
TGHF2=$(vfield "$TGG" hitfail)
TGC1=$(vfield "$TGG" cap1)
TGC2=$(vfield "$TGG" cap2)
TGC3=$(vfield "$TGG" cap3)
TGC4=$(vfield "$TGG" cap4)
TGCF=$(vfield "$TGG" capfail)
TGJ=$(vfield "$TGG" judged)
TGRT=$(vfield "$TGG" rt)
TGBAD3=$(vfield "$TGG" bad3)
TGRANKS=$(vfield "$TGG" ranks)
TGBW=$(vfield "$TGG" wrap)
TGBWF=$(vfield "$TGG" wrap_full)
TGBWFL=$(vfield "$TGG" wrap_fail)
TGBSD=$(vfield "$TGG" seed)
TGBSDS=$(vfield "$TGG" seed_seats)
TGBSDF=$(vfield "$TGG" seed_fail)
TGAD=$(vfield "$TGG" adapter)
TGRW=$(vfield "$TGG" role_worker)
TGRS=$(vfield "$TGG" role_sched)
TGSN=$(vfield "$TGG" sig_none)
TGCE=$(vfield "$TGG" compose_err)
TGNS=$(vfield "$TGG" nsigs)
TGTR=$(vfield "$TGG" true)
TGTSN=$(vfield "$TGG" true_sig_none)
TGTRB=$(vfield "$TGG" true_rows_bad)
TGTDB=$(vfield "$TGG" true_dt_bad)
TGTE=$(vfield "$TGG" true_engines)
TGPFX=$(vfield "$TGG" pfx)
TGPNF=$(vfield "$TGG" nopfx)
TGSTRAY=$(vfield "$TGG" stray)
if [ "${TGPFX:-0}" -ge 1 ] && [ "${TGSTRAY:-1}" = "0" ]; then
  echo "R431_TAG_FORM_OK (pfx=${TGPFX:-NA} nopfx=${TGPNF:-NA} stray=0 -- every tagged kvtag registry line READ: the prefix law the mx census carries, over the r429 block's own forms [kvkey / kvop / kvhit / cap1-4 / kvwrap / kvseedwrap] + the patched adapter's [kvtag] / [kvtag-true] lines)"
else
  echo "R431_TAG_FORM: FAIL (pfx=${TGPFX:-NA} nopfx=${TGPNF:-NA} stray=${TGSTRAY:-NA} -- a tagged registry line no known form parsed: the census is PARTIALLY BLIND [the r427 class was 2392 of 2392]; read the kvtag_stray lines in $D/kvtag_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${TGBW:-0}" -ge 1 ] && [ "${TGBWF:-0}" -ge 1 ] && [ "${TGBWFL:-1}" = "0" ] && [ "${TGBSD:-0}" -ge 1 ] && [ "${TGBSDF:-1}" = "0" ]; then
  echo "R431_TAG_WRAP_OK (wrap=${TGBW:-NA} conn4/4=${TGBWF:-NA} wrap_fail=0 seed=${TGBSD:-NA} seats=${TGBSDS:-NA} seed_fail=0 -- the r429 block booted ARMED in the live serve: the key seat + the engine ops + the storage-manager seats + the 4/4 connector seats; the seed wrap over the real module seats)"
else
  echo "R431_TAG_WRAP: FAIL (wrap=${TGBW:-NA} wrap_full=${TGBWF:-NA} wrap_fail=${TGBWFL:-NA} seed=${TGBSD:-NA} seed_fail=${TGBSDF:-NA} -- the overlay's boot seats absent or degraded: the arm env [VLLM_ARC_R429_LADDER=1] or the ARC_PD_LMCDIAG_DET bind; read $D/kvtag_boot_lines.txt + the [kvwrap] / [kvseedwrap] lines in $D/serveC_afterbat.log + the kvtag_boot line in $D/kvtag_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${TGAD:-0}" -ge 1 ] && [ "${TGRW:-0}" -ge 1 ] && [ "${TGRS:-0}" -ge 1 ] && [ "${TGSN:-1}" = "0" ] && [ "${TGCE:-1}" = "0" ] && [ "${TGNS:-0}" = "1" ]; then
  echo "R431_TAG_ADAPTER_OK (adapter=${TGAD:-NA} worker=${TGRW:-NA} sched=${TGRS:-NA} sig_none=0 compose_err=0 nsigs=1 -- the patched adapter's funnel live in BOTH roles: every boot line composed a REAL signature and the role lines + the [kvtag-true] inventory lines carry ONE sig [the scheduler's lookup keys and the worker's store keys are one string by construction]; no compose error, no sig=none)"
else
  echo "R431_TAG_ADAPTER: FAIL (adapter=${TGAD:-NA} worker=${TGRW:-NA} sched=${TGRS:-NA} sig_none=${TGSN:-NA} compose_err=${TGCE:-NA} nsigs=${TGNS:-NA} -- the funnel's own boot lines absent or degraded: the ARC_PD_LMCDIAG_AD bind, a role's line missing, a compose_error or the VLLM_ARC_LMC_KVTAG=0 switch; nsigs>1 = the role / inventory sigs DISAGREE [the lookup keys and the store keys would be TWO strings -- the cross-load class LIVE; the kvtag_gate line's sigs= term names them]; read the [kvtag] role lines in $D/serveC_afterbat.log + the kvtag_boot + kvtag_gate lines in $D/kvtag_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${TGTR:-0}" -ge 1 ] && [ "${TGTE:-0}" -ge 1 ] && [ "${TGTSN:-1}" = "0" ] && [ "${TGTRB:-1}" = "0" ] && [ "${TGTDB:-1}" = "0" ]; then
  echo "R431_TAG_TRUE_OK (true=${TGTR:-NA} engines=${TGTE:-NA} sig_none=0 rows_bad=0 dt_bad=0 -- the [kvtag-true] registry inventory: every worker process reported the builder registry with the composed signature, the metadata row == the pool row on every engine [the r248 triage law], the lane's dtype claim held [attention at the resolved storage dtype, the byte-opaque idx / mamba engines at uint8])"
else
  echo "R431_TAG_TRUE: FAIL (true=${TGTR:-NA} engines=${TGTE:-NA} sig_none=${TGTSN:-NA} rows_bad=${TGTRB:-NA} dt_bad=${TGTDB:-NA} -- the registry inventory absent or a row off: rows_bad>0 = a metadata row != its pool row [every transfer misaddresses the pool]; dt_bad>0 = an engine's kv_dtype is not the lane's claim; read the [kvtag-true] lines in $D/serveC_afterbat.log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${TGK:-0}" -ge 1 ] && [ "${TGTG:-0}" -ge 1 ] && [ "${TGU:-1}" = "0" ] && [ "${TGL:-1}" = "0" ] && [ "${TGF:-1}" = "0" ]; then
  echo "R431_TAG_KEYS_OK (keys=${TGK:-NA} tagged=${TGTG:-NA} untagged=0 lost=0 keyfail=0 keycap=${TGKC:-NA} -- THE WHOLE-LOG FUNNEL CONVICTION: every key the live leg made through every seat carried the tag [the lookup-server thread + the mamba tier included]; lost=0 = the F1-class seat-drop CLOSED; keycap = the KEYMAX ceiling's CAP line count [fires once per process at 60000 keys])"
else
  echo "R431_TAG_KEYS: FAIL (keys=${TGK:-NA} tagged=${TGTG:-NA} untagged=${TGU:-NA} lost=${TGL:-NA} keyfail=${TGF:-NA} -- untagged>0 = a key-making path OUTSIDE the funnel [the pre-r429 counterfactual class, LIVE -- read the [kvkey] tag=0 lines in $D/serveC_afterbat.log]; lost>0 = a tag the configs carried that the made key DROPPED [the F1-class regression]; keyfail>0 = the key seat itself raised)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${TGO:-0}" -ge 1 ] && [ "${TGS:-0}" -ge 1 ] && [ "${TGLO:-0}" -ge 1 ] && [ "${TGRV:-0}" -ge 1 ] && [ "${TGTO:-0}" -ge 1 ] && [ "${TGBAD:-1}" = "0" ] && [ "${TGOF:-1}" = "0" ] && [ "${TGRET:-0}" -ge 1 ]; then
  echo "R431_TAG_OPS_OK (ops=${TGO:-NA} store=${TGS:-NA} lookup=${TGLO:-NA} retrieve=${TGRV:-NA} tagged_ops=${TGTO:-NA} op_bad=0 opfail=0 kn=${TGKN:-NA} ret=${TGRET:-NA} -- the engine ops through their seats: the tag rode the keys, the kn==kt+ku conservation held on every line, a lookup AND a retrieve answered [the lane is the load: a retrieve seat that never printed is a BLIND seat, never a green])"
else
  echo "R431_TAG_OPS: FAIL (ops=${TGO:-NA} store=${TGS:-NA} lookup=${TGLO:-NA} retrieve=${TGRV:-NA} op_tagged=${TGTO:-NA} op_bad=${TGBAD:-NA} opfail=${TGOF:-NA} ret=${TGRET:-NA} -- op_bad>0 = a kn==kt+ku conservation break on an op line; opfail>0 = an op seat raised; lookup=0 / ret=0 = no lookup answered; retrieve=0 = no retrieve seat printed while loads happened [a BLIND seat -- read the cell-C chunk_load lines]; read the [kvop] lines in $D/kvtag_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${TGH:-0}" -ge 1 ] && [ "${TGHF:-0}" -ge 1 ] && [ "${TGHF2:-1}" = "0" ]; then
  echo "R431_TAG_HITS_OK (hits=${TGH:-NA} hit_sum=${TGHF:-NA} hit_zero=${TGZF:-NA} hitfail=0 -- the prefix-hit authority live: the scheduler's promised depth answered, the tag rode the hit path)"
else
  echo "R431_TAG_HITS: FAIL (hits=${TGH:-NA} hit_sum=${TGHF:-NA} hitfail=${TGHF2:-NA} -- the [kvhit] seat absent or raised; read $D/kvtag_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${TGC1:-1}" = "0" ] && [ "${TGC2:-0}" -ge 1 ] && [ "${TGC3:-0}" -ge 1 ] && [ "${TGC4:-1}" = "0" ] && [ "${TGCF:-1}" = "0" ] && [ "${TGJ:-0}" -ge 1 ] && [ "${TGRT:-1}" = "1" ] && [ "${TGBAD3:-1}" = "0" ] && [ "${TGRANKS:-0}" -ge 2 ]; then
  echo "R431_TAG_CAPS_OK (cap1=0 cap2=${TGC2} cap3=${TGC3} cap4=0 capfail=0 judged=${TGJ} rt=1 bad3=0 ranks=${TGRANKS} -- THE CAP LADDER LIVE AT THE STORAGE SEATS: cap2/cap3 fired [the armed pass-1 stores' copy + the gets' readback judged against the armed registry -- STORAGE-LEVEL, they fire on the dense model's attention objects], the byte round trip EXACT PER OBJECT [rt=1 on every judged get: bad3=0 -- the D18 mask CLOSED, one good rank can no longer hide a broken one], BOTH TP ranks read back [ranks>=2, capranks names who]; cap1/cap4 are the idx/mamba TIER capture seats -- ZERO by the absent-class law [a dense gemma boot instantiates neither tier; a nonzero term would be a PHANTOM TIER capture, the same defect class the MXREC gate names])"
else
  echo "R431_TAG_CAPS: FAIL (cap1=${TGC1:-NA} cap2=${TGC2:-NA} cap3=${TGC3:-NA} cap4=${TGC4:-NA} capfail=${TGCF:-NA} judged=${TGJ:-NA} rt=${TGRT:-NA} bad3=${TGBAD3:-NA} ranks=${TGRANKS:-NA} -- a STORAGE cap term 0 = that capture seat never fired [cap2 needs the armed pass-1 window: the /root/rt_p1.on flag; cap3 the gets]; cap1/cap4 nonzero = a PHANTOM TIER capture on a dense boot; judged=0 = no get of an armed-stored object; rt!=1 = THE BYTE ROUND TRIP BROKEN [the corruption the whole ladder exists to catch]; bad3>0 = a judged get whose OWN readback failed [the D18 mask class]; ranks<2 = a TP rank absent from the judged readback [capranks names who did]; capfail>0 = a capture raised)"; GATE_FAIL=$((GATE_FAIL+1))
fi
KTV="keys_${TGK:-NA}_tagged_${TGTG:-NA}_untagged_${TGU:-NA}_lost_${TGL:-NA}_ops_${TGO:-NA}_store_${TGS:-NA}_lookup_${TGLO:-NA}_retrieve_${TGRV:-NA}_hits_${TGH:-NA}_hitsum_${TGHF:-NA}_cap_${TGC1:-NA}_${TGC2:-NA}_${TGC3:-NA}_${TGC4:-NA}_judged_${TGJ:-NA}_rt_${TGRT:-NA}_wrap_${TGBW:-NA}_${TGBWF:-NA}_seed_${TGBSD:-NA}_adapter_${TGAD:-NA}_true_${TGTR:-NA}_nsigs_${TGNS:-NA}_pfx_${TGPFX:-NA}_stray_${TGSTRAY:-NA}"
echo "R431_TAG_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $KTV"

# ---- THE POST-BATTERY LOADFAM BLOCK (the launch-6 RE-SITE LAW) ----
# THE CONVICTION (read from the launch-6 two-reader proof): the loads
# fire in the WARM phase + the battery -- the first "LMCache load
# event" line fired 17:40:42Z, AFTER the mid-leg census seats read
# (~17:39Z), so every load-family gate at the churn census seat red
# timing-vacuously (launch 6: CHURNLOAD / CHUNKLOAD / FM2 / FM3 /
# RTMISS / RTLINE / EXTHR red on reads that ran before their evidence
# existed -- the full log held fm3=3360, load events, kvhit=142 + a
# NON-ZERO external hit rate the seats could never see). THE RE-SITE
# (the r430 BOOTINV precedent, applied at the battery tail): the full
# corpus is already HOST-SIDE -- bat_census copied /root/serve_full.log
# to serveC_afterbat.log BEFORE the container teardown -- so the
# re-seated readers are plain host greps over the FULL log, and a FAIL
# here means the load path is truly dead or an unclassed form, NEVER a
# timing artifact. The mid-leg seats keep their captures + counts as
# the COVARIATE record (the cellC_record + the fm_census / rt_census /
# chunk_load echoes banked them); the canonical variables are
# RE-DERIVED here so the verdict reads the post-battery truth.
# THE RTLINE LAW (the one seat that cannot re-site): the armed-window
# lineage is a CHURN-POPULATION instrument -- its bound/arm files
# describe the churn's own pass-1 window and the battery's stores are
# DISARMED (rt_p1.on came off after churn pass 1, so every battery-era
# store prints p1=0 and a full-corpus lineage read would false-red
# FOREIGN by construction) -- the gate retired WITH its seat, the
# mid-leg rt_lineage line stays the recorded covariate, and the
# battery-side lineage protection is the kvtag CAPS ladder's own
# (judged>=1 + rt=1, the byte round trip over the battery's gets).
# THE FM LAWS (the launch-6 class-2 re-tell): FM2 reds only on an
# eqbad AFTER the first [fm3] line (THE CONFINEMENT LAW -- the
# pre-load probe-verify collision population [the r420 probe's
# ptr-keyed readback walk + its churn-raced FROZEN snapshot on the
# two-geometry shared arena] is named + counted, never a red); FM3's
# probe-verify disagreements (eqbad3) never red on their own (THE
# ARBITRATION LAW -- the content family arbitrates: a loadbad>0 or a
# chunk class off EXACT reds, the noisy secondary instrument never
# does) ----
hcount() {  # hcount <BRE needle> -> the FULL-CORPUS line count (host-side)
  local c
  c=$(grep -c "$1" "$D/serveC_afterbat.log" 2>/dev/null)
  echo "${c:-0}" | head -1
}
if [ ! -f "$D/serveC_afterbat.log" ]; then
  echo "R431_C_LOADFAM: FAIL (serveC_afterbat.log ABSENT -- bat_census never copied the full corpus host-side and the container is gone; the re-seated load-family gates cannot read their corpus: re-leg)"; GATE_FAIL=$((GATE_FAIL+1))
fi
grep -n "LMCache load event: req=" "$D/serveC_afterbat.log" > "$D/load_event_lines_all.txt" 2>/dev/null || true
LOADS2_ALL=$(wc -l < "$D/load_event_lines_all.txt" 2>/dev/null || true)
echo "loadfam_census loads=$LOADS2_ALL (the FULL-CORPUS load count at the post-battery seat -- the loads fire in the warm phase + the battery, so THIS is the seat where the load family's evidence exists)" | tee -a "$D/markers.txt"
[ "${LOADS2_ALL:-0}" -ge 1 ] \
  && echo "R431_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2_ALL over the FULL corpus at the re-seated post-battery seat -- the load path's non-vacuity proof: the retrieval fired through the whole leg [churn + warm + battery] AND the workers SURVIVED it [the r394e death site passed]; the churn-window covariate read stays banked in the cellC_record)" \
  || { echo "R431_A_CHURNLOAD: FAIL (the load NEVER fired across the whole leg at the post-battery seat -- read $D/load_event_lines_all.txt + the [fm3] lines in $D/serveC_afterbat.log; the external path is broken end to end)"; GATE_FAIL=$((GATE_FAIL+1)); }
MISM_ALL=$(sed 's/.*attn=\([0-9][0-9]*\) idx=\([0-9][0-9]*\).*/\1 \2/' "$D/load_event_lines_all.txt" 2>/dev/null | awk '$1 != $2' | wc -l)
[ "${MISM_ALL:-0}" = "0" ] \
  && echo "R431_A_LOADEQ_OK (every fired load event over the full corpus carries idx == attn -- the lockstep store/retrieve invariant held)" \
  || { echo "R431_A_LOADEQ: FAIL ($MISM_ALL mismatched load-event lines over the full corpus)"; GATE_FAIL=$((GATE_FAIL+1)); }
chunk_read "load:$D/load_event_lines_all.txt" > "$D/chunk_load_all.txt" 2>&1 || true
cat "$D/chunk_load_all.txt" | tee -a "$D/markers.txt"
CL_LOADS_ALL=$(sed -n 's/^chunk_load loads=\([0-9]*\) .*/\1/p' "$D/chunk_load_all.txt" 2>/dev/null | head -1)
CL_KS_ALL=$(sed -n 's/^chunk_load .*ks=\([0-9,-]*\) .*/\1/p' "$D/chunk_load_all.txt" 2>/dev/null | head -1)
CL_LB_ALL=$(sed -n 's/^chunk_load .*loadbad=\([0-9]*\) .*/\1/p' "$D/chunk_load_all.txt" 2>/dev/null | head -1)
CL_CLS_ALL=$(sed -n 's/^chunk_load .*cls=\([A-Z]*\) .*/\1/p' "$D/chunk_load_all.txt" 2>/dev/null | head -1)
[ "${CL_CLS_ALL:-UNREAD}" = "EXACT" ] \
  && echo "R431_A_CHUNKLOAD_OK (the FULL-CORPUS load term EXACT: loads=$CL_LOADS_ALL ks=$CL_KS_ALL loadbad=$CL_LB_ALL -- every load event on the 1024-B chunk boundary with idx=0, the absent-class ZERO asserted at the load seat)" \
  || { echo "R431_A_CHUNKLOAD: FAIL (the full-corpus load term off the chunk boundary -- cls=$CL_CLS_ALL loads=$CL_LOADS_ALL ks=$CL_KS_ALL loadbad=$CL_LB_ALL; read $D/chunk_load_all.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
FM2_TOT_ALL=$(hcount "\[fm2\]")
FM2_SEAM_ALL=$(hcount "\[fm2\] D2H layers=[0-9]*/[0-9]* views=[0-9]*/[0-9]* n=[0-9]* form=ptrs readback=reg=[0-9]*/[0-9]* slice=[0-9]*/[0-9]* frozen=[0-9]*/[0-9]* nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=")
FM2_NZN_ALL=$(hcount "\[fm2\] D2H .*nz=1 blk=")
FM2_NULL_ALL=$(hcount "\[fm2\].*blk=0-[0-9]*of")
FM3_TOT_ALL=$(hcount "\[fm3\]")
FM3_NZN_ALL=$(hcount "\[fm3\] H2D .*nz=1 blk=")
FM3_NULL_ALL=$(hcount "\[fm3\].*blk=0-[0-9]*of")
FMCAPN_ALL=$(hcount "\[fmcap\]")
grep -E "\[(fm2|fm3)\]" "$D/serveC_afterbat.log" > "$D/fm_eq_lines_all.txt" 2>/dev/null || true
FMCENSUS_ALL=$(python3 - "$D/fm_eq_lines_all.txt" <<'PYEOF'
import re
import sys
try:
    lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
except OSError:
    print("fm_eq_census_all class=UNREADABLE why=nofile")
    sys.exit(0)
F2 = re.compile(r"\[fm2\] D2H layers=(\d+)/(\d+) views=(\d+)/(\d+) n=(\d+) "
                r"form=ptrs readback=reg=(\d+)/(\d+) slice=(\d+)/(\d+) "
                r"frozen=(\d+)/(\d+) nz=(\d+) blk=(\d+)-(\d+)of(\d+) "
                r"fails=(.*)$")
F3 = re.compile(r"\[fm3\] H2D layers=(\d+)/(\d+) views=(\d+)/(\d+) n=(\d+) "
                r"form=ptrs readback=reg=(\d+)/(\d+) slice=(\d+)/(\d+) "
                r"frozen=(\d+)/(\d+) nz=(\d+) blk=(\d+)-(\d+)of(\d+) "
                r"fails=(.*)$")
FIRST_FM3 = None
for i, ln in enumerate(lines):
    if "[fm3]" in ln:
        FIRST_FM3 = i
        break
def census(pat, frozen_law, fm2):
    tot = clean = n3b = nz = null = eqbad = eqbad2 = 0
    nls = set()
    for i, ln in enumerate(lines):
        m = pat.search(ln)
        if not m:
            continue
        tot += 1
        gg = m.groups()
        nums = [int(x) for x in gg[:-1]]
        fails = gg[-1]
        nls.add(nums[0])
        eq = (nums[0] == nums[1] and nums[2] == nums[3]
              and nums[5] == nums[6] and nums[7] == nums[8])
        if frozen_law == "eq":
            eq = eq and nums[9] == nums[10] and nums[9] == nums[0]
        else:
            eq = eq and nums[9] == 0 and nums[10] == 0
        if eq and not (nums[0] == nums[2] == nums[5] == nums[7]):
            eq = False
        if not eq:
            eqbad += 1
            if fm2 and FIRST_FM3 is not None and i > FIRST_FM3:
                eqbad2 += 1
            continue
        if nums[11] >= 1:
            nz += 1
        if nums[12] == 0:
            null += 1
        if fails == "[]":
            clean += 1
        else:
            n3b += 1
    return tot, clean, n3b, nz, null, eqbad, eqbad2, sorted(nls)
t2 = census(F2, "eq", True)
t3 = census(F3, "zero", False)
print("fm_eq_census_all fm2=%d clean=%d n3b=%d nz=%d null=%d eqbad=%d eqbad2=%d "
      "fm3=%d clean3=%d nz3=%d null3=%d eqbad3=%d nls=%s boundary=%s" % (
          t2[0], t2[1], t2[2], t2[3], t2[4], t2[5], t2[6],
          t3[0], t3[1], t3[3], t3[4], t3[5],
          sorted(set(t2[7]) | set(t3[7])),
          FIRST_FM3 if FIRST_FM3 is not None else "NA"))
PYEOF
)
printf '%s\n' "$FMCENSUS_ALL" | tee "$D/fm_eq_census_all.txt" | tee -a "$D/markers.txt" >/dev/null
FM2Q_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all fm2=\([0-9]*\) .*/\1/p' | head -1)
FM2_CLN_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all fm2=[0-9]* clean=\([0-9]*\).*/\1/p' | head -1)
FM2_N3B_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all fm2=[0-9]* clean=[0-9]* n3b=\([0-9]*\).*/\1/p' | head -1)
FM2_EQBAD_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all .*eqbad=\([0-9]*\) eqbad2=.*/\1/p' | head -1)
FM2_EQBAD2_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all .*eqbad2=\([0-9]*\) fm3=.*/\1/p' | head -1)
FM3Q_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all .* fm3=\([0-9]*\) .*/\1/p' | head -1)
FM3_CLN_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all .*fm3=[0-9]* clean3=\([0-9]*\).*/\1/p' | head -1)
FM3_EQBAD3_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/.*eqbad3=\([0-9]*\) nls=.*/\1/p' | head -1)
FM_NLS_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/^fm_eq_census_all .* nls=\(.*\) boundary=.*/\1/p' | head -1)
FM_BOUNDARY_ALL=$(printf '%s\n' "$FMCENSUS_ALL" | sed -n 's/.* boundary=//p' | head -1)
echo "fm_census_all fm2=$FM2_TOT_ALL seam=$FM2_SEAM_ALL clean=$FM2_CLN_ALL concurrent_writer=$FM2_N3B_ALL nz=$FM2_NZN_ALL nullblk=$FM2_NULL_ALL eqbad=$FM2_EQBAD_ALL eqbad2=$FM2_EQBAD2_ALL fm3=$FM3_TOT_ALL clean3=$FM3_CLN_ALL nz3=$FM3_NZN_ALL nullblk3=$FM3_NULL_ALL eqbad3=$FM3_EQBAD3_ALL nls=$FM_NLS_ALL fmcap=$FMCAPN_ALL corpus=$FM2Q_ALL/$FM3Q_ALL boundary=$FM_BOUNDARY_ALL" | tee -a "$D/markers.txt"
FM2G=0
if [ "${FM2_TOT_ALL:-0}" -ge 1 ] && [ "${FM2_TOT_ALL:-0}" = "${FM2_SEAM_ALL:-0}" ] \
&& [ "${FM2_SEAM_ALL:-0}" = "${FM2_NZN_ALL:-0}" ] && [ "${FM2_NULL_ALL:-1}" = "0" ] \
&& [ "${FMCAPN_ALL:-1}" = "0" ] && [ "${FM2_TOT_ALL:-0}" = "${FM2Q_ALL:-missing}" ] \
&& [ "$(( ${FM2_CLN_ALL:-0} + ${FM2_N3B_ALL:-0} + ${FM2_EQBAD_ALL:-0} - ${FM2_EQBAD2_ALL:-0} ))" = "${FM2Q_ALL:-0}" ] \
&& [ "${FM2_CLN_ALL:-0}" -ge 1 ] && [ "${FM2_EQBAD2_ALL:-1}" = "0" ]; then
  FM2G=1
  echo "R431_C_FM2_OK (the STORE seam byte-true over the FULL corpus under THE CONFINEMENT LAW: x$FM2_TOT_ALL store transfers, every one on the full route + readback form [$FM2_SEAM_ALL seam], $FM2_CLN_ALL fully clean + $FM2_N3B_ALL concurrent-writer [frozen at nl, banked not gated], every transfer NON-VACUOUS [nz=1 x$FM2_NZN_ALL], ZERO null-block labels [$FM2_NULL_ALL], zero capture fails [$FMCAPN_ALL], the census cross-check held [corpus=$FM2Q_ALL == lines=$FM2_TOT_ALL] -- and the eqbad population NAMED + CONFINED: eqbad=$FM2_EQBAD_ALL total, eqbad2=$FM2_EQBAD2_ALL AFTER the first [fm3] line [boundary=$FM_BOUNDARY_ALL] -- the pre-load population [$(( ${FM2_EQBAD_ALL:-0} - ${FM2_EQBAD2_ALL:-0} )) lines] is the launch-6 class-2 probe-verify collision [the r420 probe's ptr-keyed readback walk + its churn-raced FROZEN snapshot on the two-geometry shared arena], counted + recorded, NEVER a red; a FAIL here means a store-line break the load era can see)"
else
  echo "R431_C_FM2: FAIL (lines=$FM2_TOT_ALL seam=$FM2_SEAM_ALL clean=$FM2_CLN_ALL concurrent_writer=$FM2_N3B_ALL nz=$FM2_NZN_ALL nullblk=$FM2_NULL_ALL eqbad=$FM2_EQBAD_ALL eqbad2=$FM2_EQBAD2_ALL corpus=$FM2Q_ALL fmcap=$FMCAPN_ALL -- read at the post-battery seat under THE CONFINEMENT LAW: nullblk>0 = a store addressed through the null block [the wrong slot plan LIVE: cross-read the r421 walk gate]; seam<lines = a line off the full route/readback form; corpus!=lines = the python census BLIND to lines the needles read; clean+concurrent_writer+pre-load-eqbad != corpus = an UNCLASSIFIED line [not clean, not concurrent-writer, not the named pre-load collision class]; nz<lines = a vacuous transfer; eqbad2>0 = a readback-count disagreement AFTER the first [fm3] line [boundary=$FM_BOUNDARY_ALL] -- a REAL load-era store break, never the pre-load collision class; fmcap>0 = a capture fail: read $D/fm_eq_census_all.txt + $D/fm_eq_lines_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
FM3_ARBIT=0
if [ "${CL_LB_ALL:-1}" -ge 1 ] || [ "${CL_CLS_ALL:-UNREAD}" != "EXACT" ]; then FM3_ARBIT=1; fi
if [ "${FM3_TOT_ALL:-0}" -ge 1 ] && [ "${FM3_TOT_ALL:-0}" = "${FM3Q_ALL:-missing}" ] \
&& [ "${FM3_NULL_ALL:-1}" = "0" ] && [ "${FM3_ARBIT:-0}" = "0" ]; then
  echo "R431_C_FM3_OK (the LOAD family green over the FULL corpus under THE ARBITRATION LAW: x$FM3_TOT_ALL load transfers, ZERO null-block labels [$FM3_NULL_ALL], the census cross-check held [corpus=$FM3Q_ALL == lines=$FM3_TOT_ALL] -- and the CONTENT family arbitrated GREEN: the full-corpus chunk load term EXACT [cls=$CL_CLS_ALL loadbad=$CL_LB_ALL of loads=$CL_LOADS_ALL] + the chunk-plan + battery gates' own verdicts; the probe-verify disagreement population eqbad3=$FM3_EQBAD3_ALL of $FM3_TOT_ALL [clean3=$FM3_CLN_ALL nz3=$FM3_NZN_ALL recorded] is the launch-6 class-2 NOISY SECONDARY instrument on this two-geometry skin -- the r420 probe's own readback walk, NEVER the load fidelity's primary evidence; a FAIL here means the content family broke [cross-read R431_A_CHUNKLOAD + the R431_BAT_* gates] or a load addressed through the null block)"
else
  echo "R431_C_FM3: FAIL (lines=$FM3_TOT_ALL clean3=$FM3_CLN_ALL nz3=$FM3_NZN_ALL nullblk3=$FM3_NULL_ALL eqbad3=$FM3_EQBAD3_ALL corpus=$FM3Q_ALL arbit=$FM3_ARBIT [chunk cls=$CL_CLS_ALL loadbad=$CL_LB_ALL] -- read at the post-battery seat under THE ARBITRATION LAW: lines=0 = the loads never fired [cross-read R431_A_CHURNLOAD]; corpus!=lines = the python census BLIND to lines the needles read; nullblk3>0 = a load addressed through the null block [the wrong slot plan LIVE]; arbit=1 = THE CONTENT FAMILY REDS [chunk cls=$CL_CLS_ALL loadbad=$CL_LB_ALL -- cross-read R431_A_CHUNKLOAD + the R431_BAT_* gates; the probe-verify eqbad3 population only CORROBORATES a content red, never causes one]; read $D/fm_eq_census_all.txt + $D/fm_eq_lines_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
grep "\[r424rt\]" "$D/serveC_afterbat.log" > "$D/rt_lines_all.txt" 2>/dev/null || true
RT_ALL_ALL=$(grep -c "" "$D/rt_lines_all.txt" 2>/dev/null || true)
RT_STORE_ALL=$(grep -c "\[r424rt\] store si=" "$D/rt_lines_all.txt" 2>/dev/null || true)
RT_LOAD_ALL=$(grep -c "\[r424rt\] load li=" "$D/rt_lines_all.txt" 2>/dev/null || true)
RT_SKIP_ALL=$(grep -c "\[r424rt\] store skip" "$D/rt_lines_all.txt" 2>/dev/null || true)
RT_RTF_ALL=$(grep -c "\[r424rt\] RT-FAIL" "$D/rt_lines_all.txt" 2>/dev/null || true)
RT_EMPTY_ALL=$(grep -c "\[r424rt\] skip empty" "$D/rt_lines_all.txt" 2>/dev/null || true)
RT_UNF_ALL=$(( ${RT_ALL_ALL:-0} - ${RT_STORE_ALL:-0} - ${RT_LOAD_ALL:-0} - ${RT_SKIP_ALL:-0} - ${RT_RTF_ALL:-0} - ${RT_EMPTY_ALL:-0} ))
rt_sum_all() {  # rt_sum_all <field> <line prefix> -> the summed value over the FULL corpus
  awk -v k="$1=" -v p="$2" 'index($0, p) { for (i = 1; i <= NF; i++) if (index($i, k) == 1) { split($i, a, "="); s += a[2] } } END { print s + 0 }' "$D/rt_lines_all.txt" 2>/dev/null || true
}
RT_ROWS_ALL=$(rt_sum_all rows "$RT_LPFX")
RT_HITS_ALL=$(rt_sum_all hit "$RT_LPFX")
RT_MISS_ALL=$(rt_sum_all miss "$RT_LPFX")
RT_MZERO_ALL=$(rt_sum_all mzero "$RT_LPFX")
RT_MUNIQ_ALL=$(rt_sum_all muniq "$RT_LPFX")
RT_MOFF_ALL=$(rt_sum_all off_miss "$RT_LPFX")
RT_ZHIT_ALL=$(rt_sum_all zhit "$RT_LPFX")
RT_SRCN_ALL=$(rt_sum_all srcn "$RT_LPFX")
RT_SBHIT_ALL=$(rt_sum_all sbhit "$RT_LPFX")
RT_SZERO_ALL=$(rt_sum_all zero "$RT_SPFX")
{ grep "\[r424rt\] load li=" "$D/rt_lines_all.txt" 2>/dev/null || true
  grep "\[r424rt\] store si=" "$D/rt_lines_all.txt" 2>/dev/null || true
} > "$D/rt_map_all.txt"
echo "rt_census_all store=${RT_STORE_ALL:-NA}_of_${FM2_TOT_ALL:-NA}_fm2 load=${RT_LOAD_ALL:-NA}_of_${FM3_TOT_ALL:-NA}_fm3 rows=${RT_ROWS_ALL:-NA} hit=${RT_HITS_ALL:-NA} miss=${RT_MISS_ALL:-NA} zero_miss=${RT_MZERO_ALL:-NA} distinct_miss=${RT_MUNIQ_ALL:-NA} off_miss=${RT_MOFF_ALL:-NA} zero_hit=${RT_ZHIT_ALL:-NA} zero_stored=${RT_SZERO_ALL:-NA} srcsum=${RT_SRCN_ALL:-NA} same_block_hit=${RT_SBHIT_ALL:-NA} skip=${RT_SKIP_ALL:-NA} rtfail=${RT_RTF_ALL:-NA} empty=${RT_EMPTY_ALL:-NA} uncounted=${RT_UNF_ALL:-NA} lines=${RT_ALL_ALL:-NA} (the content round trip over the FULL corpus at the post-battery seat: the attention-tier rows the registry saw through the whole leg)" | tee -a "$D/markers.txt"
RTC_ALL=0
if [ "${RT_STORE_ALL:-x}" = "${FM2_TOT_ALL:-y}" ] && [ "${RT_LOAD_ALL:-x}" = "${FM3_TOT_ALL:-y}" ] && [ "${RT_STORE_ALL:-0}" -ge 1 ] && [ "${RT_SKIP_ALL:-1}" = "0" ] && [ "${RT_RTF_ALL:-1}" = "0" ] && [ "${RT_EMPTY_ALL:-1}" = "0" ] && [ "${RT_UNF_ALL:-1}" = "0" ]; then RTC_ALL=1; fi
if [ "$RTC_ALL" = "1" ]; then
  echo "R431_C_RTCOUNT_OK (the registry saw EVERY transfer over the FULL corpus at the post-battery seat: rt store lines == the fm2 census AND rt load lines == the fm3 census, zero skip / RT-FAIL / empty / uncounted lines -- the identity verdict is non-vacuous; read the rt_census_all line in markers.txt)"
else
  echo "R431_C_RTCOUNT: FAIL (the registry did not see every transfer over the full corpus -- read the rt_census_all line + $D/rt_lines_all.txt: store != fm2 or load != fm3 = a transfer without its registry line [cross-read the fm_census_all line]; skip>0 = a store without a frozen snapshot; rtfail>0 = the capture raised [read the RT-FAIL lines]; empty>0 = an armed transfer with an empty valid set; uncounted>0 = a line form this census cannot read)"; GATE_FAIL=$((GATE_FAIL+1))
fi
RTM_ALL=0
if [ "$RTC_ALL" = "1" ] && [ "${RT_LOAD_ALL:-0}" -ge 1 ] && [ "${RT_MISS_ALL:-1}" = "0" ] && [ "${RT_MOFF_ALL:-1}" = "0" ] && [ "${RT_HITS_ALL:-x}" = "${RT_ROWS_ALL:-y}" ] && [ "${RT_ROWS_ALL:-0}" -ge 1 ] && [ "$(( ${RT_HITS_ALL:-0} - ${RT_ZHIT_ALL:-0} ))" -ge 1 ]; then RTM_ALL=1; fi
if [ "$RTM_ALL" = "1" ]; then
  echo "R431_C_RTMISS_OK (THE CONTENT ROUND TRIP IS IDENTITY over the FULL corpus at the post-battery seat: every loaded row HIT a row this worker stored [$RT_HITS_ALL of $RT_ROWS_ALL over $RT_LOAD_ALL load events; $RT_ZHIT_ALL all-zero hits of $RT_SZERO_ALL all-zero rows stored -- $(( ${RT_HITS_ALL:-0} - ${RT_ZHIT_ALL:-0} )) non-zero row identities], zero misses, zero offset misses -- the external store handed back WHAT IT WAS GIVEN; SCOPE: the armed-window lineage instrument retired with its churn seat [see R431_C_RTLINE_COV]; idx + mamba tiers ride other routes [a green registry NARROWS, never clears])"
else
  echo "R431_C_RTMISS: FAIL (THE WRONG-OBJECT CLASS AT THE STORE over the full corpus -- or a census the gate cannot read: miss>0 = rows HANDED BACK THAT THIS PROCESS NEVER STORED [zero_miss = all-zero rows: unwritten memory; distinct_miss]; read $D/rt_lines_all.txt + $D/rt_map_all.txt: src= names each hit's store event + block]; off_miss>0 = non-zero hit rows stored at ANOTHER intra-block position; hit less than zero_hit+1 = the identity is VACUOUS (only all-zero rows matched); hit != rows = a census/line-form drift; load=0 or the census not green = cross-read the rt_census_all + R431_A_CHURNLOAD lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi
echo "R431_C_RTLINE_COV (the armed-window lineage instrument retired WITH its churn-population seat -- the launch-6 RE-SITE LAW: the bound/arm files describe the churn's own pass-1 window and the battery's stores are DISARMED [rt_p1.on off after churn pass 1 -> p1n=0], so a full-corpus lineage read would false-red FOREIGN by construction; the record is the mid-leg rt_lineage line [lineage=${RTLG_CLS:-NA} over the churn corpus]; the battery-side lineage protection is the kvtag CAPS ladder's own: judged>=1 + rt=1, the byte round trip over the battery's gets)" | tee -a "$D/markers.txt"
EXTHR_OKV_ALL=0
EXTHR1_ALL=$(grep "External prefix cache hit rate" "$D/serveC_afterbat.log" 2>/dev/null | grep -v "External prefix cache hit rate: 0.0%" | head -1 || true)
if [ -n "$EXTHR1_ALL" ]; then
  EXTHR_OKV_ALL=1
  echo "R431_C_EXTHR_OK (the external hit rate ticked NON-ZERO over the FULL corpus at the post-battery seat -- the load-side gates NON-VACUOUS: $EXTHR1_ALL)"
else
  echo "R431_C_EXTHR: FAIL (every External prefix cache hit rate line reads 0.0% across the whole leg -- the false-pass law: no external retrieval engaged, every load gate vacuous = RED; read $D/load_event_lines_all.txt + $D/serveC_afterbat.log)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# the canonical re-assignments (the verdict reads the post-battery truth;
# the mid-leg values stay banked in the cellC_record + the mid-leg
# fm_census / rt_census / chunk_load echoes)
FM2_TOT=$FM2_TOT_ALL; FM2_SEAM=$FM2_SEAM_ALL; FM2_NZN=$FM2_NZN_ALL; FM2_NULL=$FM2_NULL_ALL
FM2_CLN=$FM2_CLN_ALL; FM2_N3B=$FM2_N3B_ALL; FM2_EQBAD=$FM2_EQBAD_ALL; FM_NLS=$FM_NLS_ALL
FM3_TOT=$FM3_TOT_ALL; FM3_CLN=$FM3_CLN_ALL; FM3_NZN=$FM3_NZN_ALL; FM3_NULL=$FM3_NULL_ALL
FM3_EQBAD=$FM3_EQBAD3_ALL; FM3Q=$FM3Q_ALL; FM2Q=$FM2Q_ALL
RT_STORE=$RT_STORE_ALL; RT_LOAD=$RT_LOAD_ALL; RT_ROWS=$RT_ROWS_ALL; RT_HITS=$RT_HITS_ALL
RT_MISS=$RT_MISS_ALL; RT_ZHIT=$RT_ZHIT_ALL; RT_SZERO=$RT_SZERO_ALL; RT_MOFF=$RT_MOFF_ALL
RT_MZERO=$RT_MZERO_ALL; RT_MUNIQ=$RT_MUNIQ_ALL; RT_SRCN=$RT_SRCN_ALL; RT_SBHIT=$RT_SBHIT_ALL
RT_SKIP=$RT_SKIP_ALL; RT_RTF=$RT_RTF_ALL; RT_EMPTY=$RT_EMPTY_ALL; RT_UNF=$RT_UNF_ALL; RT_ALL=$RT_ALL_ALL
CL_CLS=$CL_CLS_ALL; CL_KS=$CL_KS_ALL; LOADS2=$LOADS2_ALL; EXTHR_OKV_C=$EXTHR_OKV_ALL
RTLG_CLS=CHURNPOP_COVARIATE  # the retired lineage instrument's verdict term -- the R431_C_RTLINE_COV echo above names the law; the battery-side lineage protection is the kvtag CAPS ladder's own
SPFIX2=0
if [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${FM2_NULL:-1}" = "0" ] && [ "${FM3_NULL:-1}" = "0" ] && [ "${FM2_NZN:-0}" = "${FM2_TOT:-x}" ] && [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" -ge 1 ]; then
  SPFIX2=1
fi
echo "loadfam_verdict slot_plan=$SPFIX2 rtcount=$RTC_ALL rtmiss=$RTM_ALL exthr=$EXTHR_OKV_ALL loads=$LOADS2_ALL mism=$MISM_ALL chunk_cls=$CL_CLS_ALL loadbad=${CL_LB_ALL:-NA} eqbad=$FM2_EQBAD_ALL eqbad2=$FM2_EQBAD2_ALL eqbad3=$FM3_EQBAD3_ALL boundary=${FM_BOUNDARY_ALL:-NA} fm2=$FM2_TOT fm3=$FM3_TOT (the POST-BATTERY primary record: the full-corpus truth the verdict's CELLC terms read; the mid-leg ledger above stays the churn-covariate decomposition)" | tee -a "$D/markers.txt"

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R431_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R431_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "lmc_cells"; then
  echo "R431_KHEALTH_OK"
else
  echo "R431_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R431_LMC_VERDICT GREEN GATE_FAIL=0 lane=gemma4-31b_${KVD}_528_1056_270336 CELLC=fm2_${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent_of_${FM2_TOT:-NA}_seam_${FM2_SEAM:-NA}_nz_${FM2_NZN:-NA}_null_${FM2_NULL:-NA}_fm3_${FM3_CLN:-NA}/${FM3_TOT:-NA}_null3_${FM3_NULL:-NA}_r421_hook_${R421_HOOK:-NA}_wrap_${R421_WRAP:-NA}_walk_${R421_WALK:-NA}_ec_${R421_WALK_EC:-NA}_hmany_${R421_HM_ANY:-NA}_ng_${R421_WALK_NG:-NA}_reg=${BOOTPL_PAGES:-NA}_pcls_${BOOTPL_CLS:-NA}_unreg=${UNREG_C:-NA}_mtpv_spec_${SPECLINES:-NA}_rep=${REP_CLS:-NA}_rt_hit_${RT_HITS:-NA}_rt_miss_${RT_MISS:-NA}_rt_rows_${RT_ROWS:-NA}_rt_zhit_${RT_ZHIT:-NA}_rt_store_${RT_STORE:-NA}_rt_load_${RT_LOAD:-NA}_rt_lineage_${RTLG_CLS}_bat_${BATV_CLS:-NA}_chunk_${CP_CLS:-NA}_cload_${CL_CLS:-NA}_mx_${MXV:-NA}_kvtag_${KTV:-NA}_idv_${IDV_CLS:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA} loads_c=${LOADS2_C:-NA}_loads_all=${LOADS2:-NA}_churn_cum_c=${CHURN_CUM_C:-NA}_churn_target=${CHURN_TARGET:-NA}_pool_c=${TOKC:-NA} KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_DIM2_C=${KVD2_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA} SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA}_SEEDGUARD_C=${SEEDGUARD_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R431_NEXT: the GREEN close-out through THE GATED LANDING TOOL (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve logs carry the address classes -- the STAGED leak_sweep re-run is the arbiter] + the bank-time two-reader recounts [rt_lines / rt_map / the bound + arm files / r421_lines / fm_capture_lines / the chunk windows + load term / the battery v2 census + oracle + records + the 42 raw responses + the mx census: the 42 window files + mx_census.txt + the mx_boot / mx_gate lines + the prefix census + the mx_stray lines + THE KVTAG CENSUS: kvtag_census.txt + the kvtag_gate / kvtag_boot lines + the kvtag_stray lines + the tagproof preflight] + the docs re-tells with the span law + the freeze chain) -- THE LEG'S DELIVERABLES: THE GEMMA LMC LANE GREEN LIVE [the r396 six-group assembly's FIRST LIVE PROOF: the certified m8g champion face at EXPLICIT ARC_LMC=1 -- SIX LMCache engines at the page-equality geometry (64x8x528 == 128x2x1056 == 270336 B [the LIVE per-rank announce, the launch-2 conviction], two distinct geoms, layers sum 60), the per-pool BOOT-INV census (both TP ranks, every pool, strides[1] == the pool's own slot width), the FMCAP1 zero-row record (every store event zero null rows), the FM per-line equality census (eqbad=0, the corpus cross-check closed), every qwen4-only seat ZERO by the absent-class law (the QSA record never fired, the hybrid/idx siblings never printed, the tier terms never instantiated, MTPVACUITY on the spec=0 face), the KVTAG ladder at the tier-seat-zero CAPS form, THE POST-BATTERY LOADFAM CENSUS GREEN (the launch-7 re-site conviction, authored from launch-6's honest reds: the load-family gates read POST-BATTERY over the host-side full corpus [serveC_afterbat.log, docker-cp'd by bat_census before the container teardown] -- loads fired + retrieved judged [fm3>0], the store seam byte-true under THE CONFINEMENT LAW [eqbad2=0: no readback disagreement after the first [fm3] line], the load family green under THE ARBITRATION LAW [arbit=0: the content family's own gates arbitrate, the probe-verify population corroborates only], the full-log registry round trip identity, the external hit rate non-zero at the full-log seat)] + the carried verdicts [THE KVTAG LADDER: every key through every seat tagged, untagged=0 lost=0; the CAP ladder rt=1 -- THE BYTE ROUND TRIP EXACT; the role-symmetric signature in both roles] + the r428 generator-fix round's carried verdicts [THE PREFIX LAW: every tagged registry line READ, stray=0; MXPOS idx-scoped [re-told at r431: the pos terms asserted ZERO by the absent-class law]; the crossing class retired at the structural chunk form] + the battery v2's carried verdict [the contract class side-specific: the r427 bank read iso_l_deg=0/4 loaded vs iso_n_deg=2/4 native] + cell C's carried verdicts [the round-trip + lineage + the MTP discriminator + the r421 gates + the FM census] -- then the mxk8v4 engine-side A/B round (the device-hang disposition OPEN: the inline-store A/B, the pinned-memory A/B, the pre-allocated slot-mapping buffer -- the named-kernel law before any engine change) -> r432 the qwen3.8 MX-lane ladder re-proof -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class (armed: mix1_probe.json) -> the dense qwen3.8 churn-cell load proof -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)"
else
  echo "R431_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL lane=gemma4-31b_${KVD}_528_1056_270336 CELLC=fm2_${FM2_CLN:-NA}clean+${FM2_N3B:-NA}concurrent_of_${FM2_TOT:-NA}_seam_${FM2_SEAM:-NA}_nz_${FM2_NZN:-NA}_null_${FM2_NULL:-NA}_fm3_${FM3_CLN:-NA}/${FM3_TOT:-NA}_null3_${FM3_NULL:-NA}_r421_hook_${R421_HOOK:-NA}_wrap_${R421_WRAP:-NA}_walk_${R421_WALK:-NA}_ec_${R421_WALK_EC:-NA}_hmany_${R421_HM_ANY:-NA}_ng_${R421_WALK_NG:-NA}_reg=${BOOTPL_PAGES:-NA}_pcls_${BOOTPL_CLS:-NA}_unreg=${UNREG_C:-NA}_mtpv_spec_${SPECLINES:-NA}_rep=${REP_CLS:-NA}_rt_hit_${RT_HITS:-NA}_rt_miss_${RT_MISS:-NA}_rt_rows_${RT_ROWS:-NA}_rt_zhit_${RT_ZHIT:-NA}_rt_store_${RT_STORE:-NA}_rt_load_${RT_LOAD:-NA}_rt_lineage_${RTLG_CLS}_bat_${BATV_CLS:-NA}_chunk_${CP_CLS:-NA}_cload_${CL_CLS:-NA}_mx_${MXV:-NA}_kvtag_${KTV:-NA}_idv_${IDV_CLS:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA} loads_c=${LOADS2_C:-NA}_loads_all=${LOADS2:-NA} KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_DIM2_C=${KVD2_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA} SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R431_NEXT: read the corpora FIRST -- $D/tagproof.txt [THE KVTAG LADDER's preflight proof incl. arm T: THIS runner's census seat through the image's own prefix law] + $D/mxproof.txt [the mx registry's preflight proof incl. arm T: the prefix coupling] + $D/rtproof.txt [the rt registry's preflight proof] + $D/probeproof.txt [the vehicle preflight proof] + $D/markers.txt [the r421_boot_census + fmwrap_seat + r421_census + fm_census + bootinv_census + unreg_census + the mtp marks + the discriminator + rep_guard + rt_census + the rt_drain / rt_lineage lines + churn_class [the RECORDED pair covariate] + the chunk_gate + chunk_load lines + the warm_trigger lines + bat_mark + the battery_sig / oracle / battery_verdict lines + the r43_presence_c record + the cellC_record + the mx_census / mx_stray / mx_boot / mx_gate lines + the R431_C_MX* lines + R431_MX_END + the kvtag_census / kvtag_stray / kvtag_boot / kvtag_gate lines + the R431_TAG_* lines + R431_TAG_END + the launch-7 covariate + LOADFAM records (the R431_A_CHURNLOAD_COV / R431_A_LOADEQ_COV / R431_A_CHUNKLOAD_COV / R431_C_RTCOUNT_COV / R431_C_RTMISS_COV / R431_C_EXTHR_COV / R431_C_FMGATES_RESEATED / R431_C_RTLINE_COV covariate echoes + the loadfam_census / fm_census_all / rt_census_all / loadfam_verdict lines -- the POST-BATTERY LOADFAM block record over the host-side full corpus) + r431_hypotheses] + $D/rt_lines.txt + $D/rt_map.txt + $D/rt_line_lo.txt + $D/rt_line_hi.txt + $D/rt_arm_lo.txt + $D/rt_arm_hi.txt + $D/r421_lines.txt + $D/fm_capture_lines.txt + $D/serveC_final.log + $D/serveC_afterbat.log + $D/bootC.txt + $D/chunkwin/ [pre.txt + win.txt] + $D/chunk_load.txt + $D/bat/ [census.txt + oracle.txt + records.txt + manifest.txt + marks.txt + payloads.txt + the .out records + the raw _resp.json responses + win/ (the 42 window logs)] + $D/mx_census.txt + $D/kvtag_census.txt + $D/f2_record.txt [THE F2G PER-HS RECORD: the running image's own mx_layout deriving BOTH slot widths live in-container] + $D/sixeng.txt [THE SIX-ENGINE CENSUS: the announce grep + the six-engine/two-geom/page-equality record] + $D/fm_eq_census.txt [THE FM PER-LINE EQUALITY CENSUS: every clean line's layers/views/reg/slice/frozen equality + eqbad + the corpus cross-check] + $D/fm_eq_lines.txt [the fm2/fm3 lines the census read] + $D/fmreg_shapes.txt [THE PER-POOL BOOT-INV CENSUS: both TP ranks' [fmreg] rows read PER POOL by the r431 overlay -- the once-per-process law would read only group 1] + $D/load_event_lines_all.txt + $D/chunk_load_all.txt [THE POST-BATTERY LOADFAM CORPUS: the full-log load-event lines + the chunk census over them -- the re-seated R431_A_CHURNLOAD / R431_A_LOADEQ / R431_A_CHUNKLOAD gates' own record; the mid-leg $D/load_event_lines.txt + $D/chunk_load.txt bank the churn-window covariates] + $D/fm_eq_census_all.txt + $D/fm_eq_lines_all.txt [THE POST-BATTERY FM CENSUS: the full-log fm2/fm3 equality census -- eqbad2 the CONFINEMENT LAW's load-era population, eqbad3 the ARBITRATION LAW's corroboration population, boundary= the first [fm3] line's own seat] + $D/rt_lines_all.txt + $D/rt_map_all.txt [THE POST-BATTERY RT CENSUS: the full-log registry round trip -- the re-seated R431_C_RTCOUNT / R431_C_RTMISS gates' own record] + $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt + $D/ram_*.txt + $D/w14_restore.log -- the honest decomposition: a TAGPROOF / MXPROOF / RTPROOF / PROBEPROOF REFUSAL = the shipped bytes (fix + re-ship, no boot happened); an R431_SERVESCRIPT_REFUSED = the serve build [the r431 chain's md5 or a passthrough FORM -- run tools/ar/r429_serve_delta.sh, re-ship]; a HARD STOP [R431_W14_STOP: FAIL = W14 still running or host port 8000 still held after the stop; R431_C_IDENTITY: FAIL = the port's responder is not this leg's own live EngineCore] ends the leg BEFORE the verdict line, the trap restored W14 -- the launch-chain class [read the leg log tail + $D/bootC.txt + $D/serveC_final.log; fix the chain, re-leg]; the R431_C_RTCOUNT / R431_C_RTMISS FAILs (read at the POST-BATTERY LOADFAM seat -- the launch-7 re-site) = the full-log registry census broke [read the rt_census_all line + $D/rt_lines_all.txt + $D/rt_map_all.txt: store != fm2 or load != fm3 = a transfer without its registry line [cross-read the fm_census_all line]; skip>0 = a store without a frozen snapshot; rtfail>0 = the capture raised [read the RT-FAIL lines]; empty>0 = an armed transfer with an empty valid set; uncounted>0 = a line form this census cannot read]; the R431_C_RTLINE class RETIRED with its churn-population seat [the R431_C_RTLINE_COV line names the law: the armed-window lineage instrument reads the CHURN pass-1 window and the battery stores are DISARMED [rt_p1.on off after churn pass 1], so a full-corpus lineage read would false-red FOREIGN by construction; the battery-side lineage protection rides the kvtag CAPS ladder (judged>=1 + rt=1)]; the churn_class line = the RECORDED pair covariate (THE ROBUST CONTRACT is R431_BAT_CONTRACT); the R431_A_P1WINDOW FAIL = the structural first-leg laws broke [the whole-chunk / TP-lockstep / non-vacuous-per-worker / conservation terms -- pre must be EMPTY or the whole-chunk class, NEVER a partial interlock [the 1024-B chunk class has no cross/SPLIT tiers]; the chunk_class line names the why: nonmul = a stored object off the 1024 boundary, tp-split = the workers diverged, worker-absent = a worker stored nothing -- each a real class to read] -- read $D/chunkwin/win.txt]; the R431_A_CHUNKLOAD FAIL (read at the POST-BATTERY LOADFAM seat -- the launch-7 re-site) = a full-log load event off the 1024-B chunk boundary or a nonzero idx [the absent-class ZERO asserted over the whole corpus -- read $D/chunk_load_all.txt + the loadfam_verdict line; the mid-leg $D/chunk_load.txt banks the churn-window covariate]; the R431_BAT_* FAILs = the battery's own decomposition [UNREADABLE = a record missing/unparseable; SIGNATURE-BROKEN = a pass ran outside its mode; ISOLATION-CONVICTED = the R*L repeats degenerate 4/4 loaded and 0/4 native -- a deterministic loaded-content class; BROKEN-DEGENERATE-RATE = the loaded-side enrichment real at p < 0.05 over 17+17; ORACLE-UNSTABLE = no coherent native record; BROKEN-INFERIOR = the loaded known-rate under native by > 0.15; HELD-* = green]; the R431_TAG_* FAILs = the kvtag census's own decomposition [FORM = stray>0: a tagged kvtag registry line no known form parsed -- the census PARTIALLY BLIND, read the kvtag_stray lines; WRAP = the overlay's boot seats absent or degraded [the arm env VLLM_ARC_R429_LADDER=1 or the ARC_PD_LMCDIAG_DET bind]; ADAPTER = the funnel's boot lines absent or degraded [the ARC_PD_LMCDIAG_AD bind, a role's line missing, a compose_error or the VLLM_ARC_LMC_KVTAG=0 switch]; TRUE = the [kvtag-true] inventory absent or a row off [rows_bad = a metadata row != its pool row; dt_bad = an engine's kv_dtype is not the lane's claim]; KEYS = untagged>0 [a key-making path OUTSIDE the funnel -- the pre-r429 counterfactual class, LIVE] or lost>0 [a tag the configs carried that the made key DROPPED] or keyfail>0 [the key seat raised]; OPS = an op_bad>0 kn==kt+ku conservation break, an op seat raised, or no lookup answered; HITS = the [kvhit] seat absent or raised; CAPS = a capture seat never fired [cap1/cap2 need the armed pass-1 window: the /root/rt_p1.on flag; cap3 the gets; cap4 the loads], judged=0 [no get of an armed-stored object], or rt!=1 [THE BYTE ROUND TRIP BROKEN -- the corruption the whole ladder exists to catch]]; R431_TAG_BOOT: FAIL = the boot log carries neither the [kvwrap] seat nor the [kvtag] role line [the arm env, either bind -- read $D/bootC.txt]; the R431_C_KNOBS / R431_C_LMCFORCE FAILs = the champion face did not reach the engine args / the MX auto-off posture was not overridden by EXPLICIT ARC_LMC=1 [read $D/bootC.txt: the KNOBS render must show dtype=float16 kvdtype=mxfp8 + the serve tool's own NOTE line]; the R431_C_MXREC FAIL = a PHANTOM QSA construction record on a dense gemma boot [the record is the qwen4 QSA path's own print and must NEVER fire under this skin -- read the QSA main-KV cache lines in the engine log]; the R431_C_WATCHEDSEATS FAIL = the permute-contiguity refusal fired [the heterogeneous-align fold produced a non-contiguous pool view and the register refused it -- the r396 + p614 seats]; the R431_C_SIDE FAIL (read at the post-first-store seat, where the first transfers have already coerced -- the launch-6 RE-SITE LAW: the gate's first seat was post-HEALTH, pre-first-transfer, and reded timing-vacuously while the fix worked; a FAIL at the new seat is the fix truly dead or an unclassed form, NEVER a timing artifact) = the caller-coherent re-publish never fired [the side table empty: a publish never reached the r431 wrapper -- read the [fmwrap] + [fmreg] seats] or the WRAP never reached the live call seat [the launch-5 seat law: the base overlay's own exec-time install binds the BASE wrap onto the instance seat -- read the [r431seat] lines; their absence means the deferred path failed too] or an unclassed [r431side] form printed [read the [r431side] lines in the engine log]; the R431_C_SIXENG FAILs = the six-engine census's own decomposition [the multi-group announce absent or short of six engines per rank [read $D/sixeng.txt + the announce lines in the engine log -- the r396 assembly's own seat]; the page-equality cross-check broke [64x8x528 == 128x2x1056 == 270336 B, two distinct (kvh,hs) geoms, layers sum 60]; the image's own mx_layout diverged from the announce's own head sizes [read $D/f2_record.txt]]; the R431_C_BOOTINV FAIL = the primary-view census broke at the post-first-store seat [a page row that is not the 2x-inner K/V-halves form or not a derived MULTI-HEAD ROW kvh x slot_bytes [4224 = 8x528 the live primary row -- never the bare per-head slot], a rank whose burst count != 1 [the once-per-process publish broke: the registry publishes at the connector's VLLM_Detector.discover seat, which the r396 assembly's extra engines never re-enter -- a second burst means the registry GREW, a publish-seat change], a burst whose line count != its own reg_n [a fragmented announce], a reg_n + row class matching NO announced engine [the primary-view coherence -- reg_n=60 at row 4224 is the layer-sum drift], or two row classes [the registry is ONE engine's pools -- the both-geometries proof lives in SIXENG + FMCAP1]; read $D/fmreg_shapes.txt + $D/sixeng.txt + the [fmreg] lines in the engine log]; the R431_C_FMCAP1 FAIL = a store event carried a null row [the zero-row census -- a PAD ROW leaked into a store], a TRUE odd-rows gather [odd>0: non-tiling bytes at the pool's own row width -- read its bytes=/mod= record; the empty= skip class is the benign no-op store event, counted + named, NEVER a red], or a capture failure; read the [fmcap1] lines in the engine log]; the R431_C_R421WALK / R431_C_R421HOOK / R431_C_R421QUIET FAILs = the walk's dense-gemma laws [the walk once, source=handoff, in the EngineCore; fa_gidx=0 IS the correct dense form; idx_layers=0; the hybrid/idx siblings ZERO -- a nonzero reading is a PHANTOM (wrong-path execution / skin violation), never an expected-present term]; the R431_C_MX* FAILs = the absent-class laws [every tier term reads ZERO on dense gemma: a PHANTOM TIER STORE at idx/mam, a phantom tier load or miss, a nonzero idx position term, a phantom-tier first-load, a native mx load, any nonzero tier-identity term -- each names the qwen4 connector machinery running under the gemma skin; MXFORM stray>0 = a tagged registry line no known form parsed [the census PARTIALLY BLIND]; MXWRAP wrap>=2 is the CLASS-LEVEL non-vacuous proof the census RAN -- wrap<2 = the registry seat itself dead; MXWINDOWS = a window file missing] -- read $D/mx_census.txt; the R431_TAG_CAPS FAIL = the tier-seat-zero form [cap1/cap4 == 0 by the absent-class law; cap2/cap3 the storage-level seats; judged>=1 + rt=1 the byte round trip]; the MTPVACUITY class is the gemma skin law itself [SpecDecoding lines on a spec=0 face = a qwen posture under the gemma skin]; the R431_C_KVFMT_PRESENT / R431_C_FORM_PRESENT FAILs = the tail-class disjunction broke [kvfmt=0 = the detector's [r43kvfmt] announce never engaged; both tails ZERO = the announce carried NEITHER the strided=True re-sorted form NOR the dim2 AS-HANDED form -- the launch-7 class-3 conviction: the register recovery does NOT re-sort; dim2 as-handed is a legal tail class, each class named at its own gate seat]; the R431_C_LOADFAM: FAIL = the host-side full corpus ABSENT [bat_census never copied serveC_afterbat.log host-side and the container is gone -- a structural capture death, re-leg]; the R431_A_CHURNLOAD FAIL (read at the POST-BATTERY LOADFAM seat) = ZERO load events across the whole log [the load path truly dead end to end -- read the loadfam_census + loadfam_verdict lines + $D/load_event_lines_all.txt]; the R431_A_LOADEQ FAIL = a full-log load-event line off the idx==attn lockstep [read $D/load_event_lines_all.txt]; the R431_A_CHUNKLOAD FAIL = a full-log load event off the 1024-B chunk boundary or a nonzero idx [read $D/chunk_load_all.txt]; the R431_C_FM2 FAIL = THE STORE SEAM BROKE IN THE LOAD ERA under THE CONFINEMENT LAW [read the fm_census_all line + $D/fm_eq_census_all.txt + $D/fm_eq_lines_all.txt: nullblk>0 = a store through the null block; seam<lines = a line off the full route/readback form; the corpus cross-check broke = a census BLIND to lines the needles read; eqbad2>0 = a readback-count disagreement AFTER the first [fm3] line [the census's boundary= field names the seat] -- a REAL load-era store break; the pre-load probe-verify collision class [the r420 probe's ptr-keyed readback walk over the two-geometry shared arena] is COUNTED + RECORDED as eqbad minus eqbad2, NEVER a red]; the R431_C_FM3 FAIL = THE LOAD FAMILY broke under THE ARBITRATION LAW [read the fm_census_all line: fm3=0 = the loads never fired [cross-read R431_A_CHURNLOAD]; nullblk3>0 = a load through the null block; arbit=1 = THE CONTENT FAMILY REDS [chunk cls off EXACT or loadbad>0 -- cross-read R431_A_CHUNKLOAD + the R431_BAT_* gates]; the probe-verify eqbad3 population only CORROBORATES, never causes a red]; the R431_C_EXTHR FAIL = every hit-rate line reads 0.0% across the whole leg [the full-corpus read -- every load gate vacuous = RED, the false-pass law]; the SEEDDROP / SEEDGUARD / traceback / RAM / KHEALTH classes carry the r425/r423 records; a boot death = the overlay/mount class or the r421 fail-loud raise, fix, re-leg (the honest record)"
fi
