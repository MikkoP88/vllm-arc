"""r426 -- the narrative constants for the ORACLE-STABILITY leg (the runner
header + banner + NEXT lines, the battery seat text, the stale-legdir guard,
the hardened W14 trap grep, the RECORDED score case, and the ship's own
header texts). Every long shell line rides the column-0 ``+`` continuation
idiom through ``J`` (the plus_law); every byte here is r426-authored, never
a retype of carried r425 prose -- the r425 history citations that appear are
deliberate and stay lowercase.
"""

import r425_make_runner as prev

J = prev.J

HEAD_A = '''# r426_oracle_stab_p74t.sh -- THE r426 ORACLE-STABILITY LEG ON p74t (cell C
# + the robust-answer battery + cell F), ONE verdict. DERIVED, NEVER
# HAND-EDITED: the output of tools/ar/r426_make_runner.py over the tracked
# r425 runner (md5 @@SRC_MD5@@) -- the derivation diff ships at
# tools/ar/r426_overlays/DERIVATION-r426_oracle_stab_p74t.sh.diff
#
# CELL C -- the r425 cell-C leg carried VERBATIM (the r423 gates + the FM
# census + the fix-round reader laws) with the r426 additions:
#   1. THE WARM TRIGGER: a store span can sit PENDING in the worker and
#      flush only on the NEXT scheduler step (the r425 pass-1 window
#      carried the interlock's 10 lagged lines inside it); the trigger
#      sends a short cold request + a chaser and polls the store-line
#      count to stillness BEFORE a measured window opens, and every
#      battery pass runs its own chaser inside its OWN window.
#   2. THE CHUNK-PLAN GATE (the adapter chunk-accounting answer): the
#      pass-1 window must hold EXACTLY plan(14,931, 558) per worker --
#      idx {8064, 4608, 1152, 1152} + attn the same + mamba {1152, 1152}:
#      N Stored = the CHUNK SIZE, never a cumulative offset; the 11
#      slabs-per-tier = 4 full-prefill batch boundaries + the last-chunk
#      prefix cut + the decode tail pages (P=1152, B=8192).
#   3. THE ROBUST-ANSWER BATTERY: the answer term is the MAJORITY over
#      coherent completions (10 native records vs 11 loaded), never a
#      single native read -- the r425 conviction: the pair's native pass
#      stated 1001 on BOTH legs of one image+posture (1400 [the r423
#      bank] / 1399-at-the-cap [r424]); the tagged natives MISS the
#      untagged store through the lmcache.tag.arc key, the salted loads
#      MISS the native prefix cache through cache_salt alone.
#   4. THE PAIR SCORE, RECORDED: the r425 single-read churn_class gate
#      stays in the markers as a RECORDED COVARIATE -- the gate is the
#      battery's R426_BAT_CONTRACT.
# CELL F -- the qwen4 LMC-off native control: the same posture with
#   ARC_LMC=0 (NO probe overlay), nine native reads + the cross-boot
#   token comparison (RECORDED, never a gate) + the hook-transparent
#   gate. The r425 cells D + E are RETIRED (both GREEN in the r425
#   bank: the dense walk line + the gemma LMC-off cell).
# The r423 gates ride cell C VERBATIM. W14 is restored CLEAN at
# close-out (the EXIT trap; never left on an arc image).
#
# THE RECIPE:
#   ARC_RIG=<user>@<rig-host> tools/ar/r426_ship_oracle.sh
#   ssh <user>@<rig-host> '@@LAUNCH@@' < /dev/null
'''

HEAD_B = '''#   (poll /root/build/p77_r426_oracle_stab/leg.log for R426_ORACLE_VERDICT)
#
'''

BEGIN = J(r'''echo "R426_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG
+ cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1
+ +IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry:instance-attr-wrap)
+ kv=fp8_e4m3 idx=fp8 bank=$D PROBE_CAP=$PROBE_CAP (THE r426 ORACLE-STABILITY LEG ON p74t: CELL C = the r425 cell-C
+ leg carried VERBATIM [the r423 gates + the FM census + the fix-round reader laws] + the r426 additions [THE
+ WARM TRIGGER + THE CHUNK-PLAN GATE + THE ROBUST-ANSWER BATTERY + the pair score a RECORDED covariate] +
+ CELL F the qwen4 LMC-off native control -- the r425 cells D + E retired, both GREEN in the r425 bank; ONE
+ verdict; the offline proof preflights gate both vehicles BEFORE the boot)"''')

NEXT_GREEN = J(r'''  echo "R426_NEXT: the GREEN close-out through THE GATED LANDING TOOL (pull, bank, VERDICT +
+ SHA256SUMS + born-redaction [the serve logs carry the address classes -- the STAGED leak_sweep re-run is
+ the arbiter] + the bank-time two-reader recounts [rt_lines / rt_map / the bound + arm files / r421_lines /
+ r421_lines_F / fm_capture_lines / the chunk windows + load term / the battery census + oracle + records +
+ the 21 raw responses / the cellF corpus] + the docs re-tells with the span law + the freeze chain) -- THE
+ LEG'S DELIVERABLES: THE ORACLE-STABILITY ROUND PROVEN [the warm trigger flushes the lagged spans; the
+ chunk-plan gate ANSWERS the 11-slabs question -- N Stored = the CHUNK SIZE, 4 batch boundaries + the
+ prefix cut + the decode tail pages; the robust-answer battery -- the answer term a MAJORITY over coherent
+ completions, 10 native vs 11 loaded records, the r425 single-read pair retained as a RECORDED covariate] +
+ cell C's carried verdicts [the round-trip + lineage + the MTP discriminator + the r421 gates + the FM
+ census] + CELL F [the qwen4 LMC-off native control: the hook transparent, no store, no load, the
+ cross-boot classes RECORDED] -- then r427: the frozen-snapshot compare -> the EXTHR window-accounting
+ capture point + the MIX1 CPU-LRU class (armed: mix1_probe.json) -> the per-lane LMC matrix (fp8 / mxfp8 /
+ mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal +
+ compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base
+ upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE
+ UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)"''')

NEXT_RED = J(r'''  echo "R426_NEXT: read the corpora FIRST -- $D/rtproof.txt [the rt registry's preflight proof] +
+ $D/probeproof.txt [the vehicle preflight proof] + $D/markers.txt [the r421_boot_census + fmwrap_seat +
+ r421_census + fm_census + fmreg_census + unreg_census + the mtp marks + the discriminator + rep_guard +
+ rt_census + the rt_drain / rt_lineage lines + churn_class [the RECORDED pair covariate] + the
+ chunk_gate + chunk_load lines + the warm_trigger lines + bat_mark + the battery_sig / oracle /
+ battery_verdict lines + the r43_presence_c record + the cellC_record + r421_census_F + the cellF oracle +
+ f_verdict + the R426_F_* lines + r426_hypotheses] + $D/rt_lines.txt + $D/rt_map.txt + $D/rt_line_lo.txt
+ + $D/rt_line_hi.txt + $D/rt_arm_lo.txt + $D/rt_arm_hi.txt + $D/r421_lines.txt + $D/r421_lines_F.txt +
+ $D/fm_capture_lines.txt + $D/serveC_final.log + $D/serveC_afterbat.log + $D/serveF_final.log +
+ $D/bootC.txt + $D/bootF.txt + $D/bootF_tail.txt + $D/chunkwin/ [pre.txt + win.txt] + $D/chunk_load.txt +
+ $D/bat/ [census.txt + oracle.txt + records.txt + manifest.txt + marks.txt + the .out records + the raw
+ _resp.json responses] + $D/cellF/ [the same forms] + $D/churn_pass1.out + $D/churn_pass2.out +
+ $D/load_event_lines.txt + $D/ram_*.txt + $D/w14_restore.log -- the honest decomposition: an RTPROOF
+ REFUSAL = the shipped bytes (fix + re-ship, no boot happened); the RTCOUNT / RTMISS / RTLINE FAILs = the
+ r425 record [read rt_census + rt_map + the lineage states]; the churn_class line = the RECORDED pair
+ covariate (THE ROBUST CONTRACT is R426_BAT_CONTRACT); the R426_A_P1WINDOW FAIL = the warm trigger did
+ not flush [pre=EXACT at the interlock census: the accounting still closes; win DRIFT = a plan violation --
+ read $D/chunkwin/win.txt]; the R426_A_CHUNKLOAD FAIL = a load event off the k-set (read $D/chunk_load.txt);
+ the R426_BAT_* FAILs = the battery's own decomposition [UNREADABLE = a record missing/unparseable;
+ SIGNATURE-BROKEN = a pass ran outside its mode; BROKEN-DEGENERATE = the loaded side degenerate where the
+ native side is not; ORACLE-UNSTABLE = no coherent native record -- the r425 class on the bigger battery;
+ BROKEN-INFERIOR = the loaded known-rate under native by > 0.15; HELD-* = green]; a CELL F FAIL = the
+ LMC-off control [R426_F_BOOT / R426_F_POSTURE / R426_F_SKIN / R426_F_HOOK / R426_F_QUIET / R426_F_LMCOFF
+ / R426_F_NATIVE -- read the cellF oracle]; the MTPACC / FM2 / FM3 / SEEDDROP / SEEDGUARD / EXTHR /
+ traceback / RAM / KHEALTH classes carry the r425/r423 records; a boot death = the overlay/mount class or
+ the r421 fail-loud raise, fix, re-leg (the honest record)"''')

# spliced between the cell-C traceback gate and the container teardown: the
# engine is still live, the probe's CPU-store chunks are LRU-fresh (pass 2
# pinned + touched them), and the mix cell is armed-never-run (no LRU hazard)
BATTERY_BLOCK = '''# ---- THE ROBUST-ANSWER BATTERY (r426: THE ORACLE-STABILITY ROUND) ----
# THE ORACLE-STABILITY ROUND's main gate. The r425 conviction: the pair's
# NATIVE pass stated 1001 on BOTH legs of one image+posture (1400 in the
# r423 bank, 1399-at-the-cap in r424) while the LOADED pass stated 1400
# CORRECT -- THE ORACLE ITSELF was the unstable term, never the loaded
# lane. THE ROBUST CONTRACT (R426_BAT_*): 21 records -- the pair's P1/P2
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
'''

STALE_GUARD = '''# THE STALE-LEGDIR GUARD (r426): the r425 re-leg ran over the prior
# attempt's artifacts (the preserve loop nested churn into
# cellC_churn/churn/ and markers.txt carried TWO legs' lines) -- a re-leg
# is a NEW leg: move the old dir aside before launching. leg.log is the
# launch's own redirect, NEVER a staleness witness.
if [ -e "$D/markers.txt" ] || [ -e "$D/VERDICT.md" ] || [ -e "$D/bootC.txt" ]; then
  echo "R426_STALE_LEGDIR: FAIL ($D holds a prior leg's artifacts -- move it aside first; a re-leg is a new leg)"
  exit 1
fi
'''

# the rep1 needle over the r425 source bytes -- implicit concat keeps the
# authored lines short while the VALUE stays byte-exact (the source's own
# trap line, matched not retyped)
TRAP_OLD = ('  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|'
            'GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \\\n'
            '    "$D/w14_restore.log" || true\n')

TRAP_NEW = J(r'''  # r426: the hardened r262 recipe's own markers join the trap grep -- the
  # W14 outage class (the r425 bank: a failed restore waited forever in the
  # draft-model weight load; the recipe now records its engine-settle wait,
  # its boot-stall fast-fail, its kernel window and every ATTEMPT)
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|ENGINE_SETTLE|BOOT_STALL|GPU_MEM_BEFORE_BOOT|KERNEL_EVENTS|
+ATTEMPT|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    "$D/w14_restore.log" || true
''')

# the r425 S6 case (lines 877-884 of the source): the single-read pair score
# becomes a RECORDED covariate -- the gate is the battery's contract
CHURNSCORE_NEW = J(r'''  # r426: the single-read pair score is a RECORDED COVARIATE, never a gate
  # leg. THE ROBUST CONTRACT is the battery's R426_BAT_CONTRACT: the r425
  # conviction -- the pair's NATIVE pass stated 1001 on BOTH legs of one
  # image+posture while the loaded pass stated 1400 CORRECT (the native
  # answered 1400 [r394f] / 1001 [r409b] / 1400 [the r423 bank] /
  # 1399-at-the-cap [r424]) -- the native side of ONE pair is not
  # evidence; the majority over coherent completions is.
  case "$PYOUT" in
    *"contract=HELD"*)
      echo "R426_A_CHURNSCORE class=HELD (RECORDED covariate, never a gate leg -- the single-read pair still
+ answer-identical through the external path; THE ROBUST CONTRACT is the battery's R426_BAT_CONTRACT)"
      ;;
    *)
      echo "R426_A_CHURNSCORE class=BROKEN (RECORDED covariate, never a gate leg -- the single-read pair
+ diverged: read the churn_class + rep_guard lines in markers.txt [the cause= legs: salad-pN / repetition-pN
+ / unstated-pN / answer-split / empty-pN]; THE ROBUST CONTRACT is the battery's R426_BAT_CONTRACT)"
      ;;
  esac
''')

SHIP_INTRO = '''#!/bin/bash
# r426_ship_oracle.sh -- ship the r426 ORACLE-STABILITY leg tool set to
# the rig. NO image, NO engine bytes: the p74t image is BUILT and in
# place (r422, PR #409); this ship moves only the leg's own instruments:
'''

SHIP_RUNNER_BULLET = '''#   - the derived runner (r426_oracle_stab_p74t.sh, the r425 derivation:
#     the r425 cell-C leg VERBATIM [the churn cell + the r421 slot-plan
#     gates + the FM census + the round-trip census and its three gates
#     under the fix-round reader laws] + THE WARM TRIGGER [the lagged
#     spans flush before a measured window] + THE CHUNK-PLAN GATE [the
#     adapter chunk-accounting answer: N Stored = the CHUNK SIZE] +
#     THE ROBUST-ANSWER BATTERY [the answer term a MAJORITY over
#     coherent completions, 10 native vs 11 loaded records] + CELL F the
#     qwen4 LMC-off native control -- the r425 cells D + E retired, both
#     GREEN in the r425 bank; ONE verdict)
'''

SHIP_DERIVED = '''# DERIVED, NEVER HAND-EDITED: this file too is the output of
# tools/ar/r426_make_runner.py (over the tracked r425 ship tool, md5
# @@SHIP_SRC_MD5@@) -- the runner md5 pin below is computed from the
# EMITTED runner bytes, never typed; the derivation diff ships at
# tools/ar/r426_overlays/DERIVATION-r426_ship_oracle.sh.diff
'''

SHIP_BANNER = J(r'''echo "== r426 oracle-stability ship (the r424 vehicle VERBATIM [the r420 probe + the r424
+ round-trip registry + the r416 control + the two offline proofs] + the r425 cell-C leg carried + THE WARM
+ TRIGGER + THE CHUNK-PLAN GATE + THE ROBUST-ANSWER BATTERY + CELL F the qwen4 LMC-off native control --
+ the r425 cells D + E retired, both GREEN in the r425 bank)"''')
