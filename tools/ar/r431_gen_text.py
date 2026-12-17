#!/usr/bin/env python3
"""r431 -- the r431 runner's text constants (THE GEMMA LMC LEG).

The header re-tells the gemma leg: the r429/r430 chain (cell C + the
battery v2 + THE MX CENSUS v2 + THE KVTAG CENSUS) rides VERBATIM under
the r431 id, and this leg's own axis rides ON TOP of it -- the r396
per-group assembly's FIRST LIVE TEST: the certified gemma m8g champion
face at EXPLICIT ARC_LMC=1, the ALL-MODELS LMC directive's gemma seat
closed live. The gemma re-tell blocks (THE SIX-ENGINE CENSUS + the
per-pool BOOT-INV + THE FM PER-LINE EQUALITY CENSUS + the MX
absent-class gates + the CAPS tier-seat re-tell + MTPVACUITY) are
authored in r431_shell_blocks; the anchors + the banner + the launch +
the ship texts live here.

THE ANCHOR DERIVATION LAW (the never-retype chain): the r430 runner's
own bytes ARE r430_gen_text's NEW constants -- so the r431 OLD anchors
import them, never retype them. The NEXT_GREEN_DELIV / NEXT_GREEN_TAIL
/ NEXT_RED_CORPORA OLDs are gt30's NEWs byte-identical; the
NEXT_RED_DECOMP OLD is gt30's NEW under the id swap the splice itself
performs (R430_ -> R431_). rep1 proves every anchor against the source
at emit time regardless -- a drifted anchor kills the emit.
"""

import r430_gen_text as gt30  # noqa: E402,F401  (the r430 header's derivation source)

# ---- the leg's own ids -------------------------------------------------------
LEG = "r431"
RUNNER_REL = "tools/ar/r431_gemma_lmc_p74t.sh"
LEGDIR_BASE = "/root/build/p77_r431_gemma_lmc"
VERDICT = "R431_LMC_VERDICT"

# ---- THE HEADER (the runner's own docstring; SRC_MD5 + LAUNCH filled) -------
HEAD_A = """# r431_gemma_lmc_p74t.sh -- THE r431 GEMMA LMC LEG ON p74t (the r396
# per-group assembly's FIRST LIVE TEST: the certified gemma m8g
# champion face at ARC_LMC=1). DERIVED, NEVER HAND-EDITED: the output
# of tools/ar/r431_make_runner.py over the tracked r430 runner (md5
# @@SRC_MD5@@) -- the derivation diff ships at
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
#   ssh <user>@<rig-host> '@@LAUNCH@@' < /dev/null
#
"""
HEAD_B = """#   (the log dir is pre-made by the ship [the launch-window law]; poll
#   /root/build/p77_r431_gemma_lmc/leg.log for R431_LMC_VERDICT; the
#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)
#
"""

# the launch line (ONE command, NO lane argv -- the gemma face is this
# leg's fixed axis; stdin from /dev/null; the & binds to nohup setsid
# alone; the ship pre-makes the legdir [the launch-window law])
LAUNCH = ("nohup setsid bash /root/build/r431_gemma_lmc_p74t.sh > "
          + LEGDIR_BASE + "/leg.log 2>&1 < /dev/null &")

# ---- the leg banner (the r430 banner line re-told whole, POST-SWAP: the
# lrep anchor is the swapped R431_ prefix; the arm envs keep their own
# identities [sentinel-protected]; the gemma face seat + the r396
# narrative are this leg's own) ---------------------------------------------
BEGIN = ('echo "R431_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG'
         ' lane=gemma4-31b_m8g cellC=$MODELM+ARC_SPEC=0'
         ' +ARC_GRAPH=1+ARC_LMC=1'
         '+ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry'
         ' +the-r427-idx-mamba-registry+the-r429-kvtag-registry'
         ' +THE-r431-gemma-extension:instance-attr-wrap)'
         '+ARC_PD_LMCDIAG_AD(the-r429-patched-adapter)'
         ' +VLLM_ARC_R429_LADDER=1+VLLM_ARC_R431_GEMMA=1 kv=mxfp8'
         ' slot=528/1056 idx=absent bank=$D PROBE_CAP=$PROBE_CAP (THE r431'
         ' GEMMA LMC LEG ON p74t: CELL C = the r429/r430 chain carried'
         ' VERBATIM under the r431 id [the r423 gates + the FM census + the'
         ' fix-round reader laws + the warm trigger + the chunk-plan gate +'
         ' the battery v2 + THE MX CENSUS v2 + THE KVTAG LADDER] + THE r431'
         " DELIVERABLE [the r396 six-group assembly's FIRST LIVE TEST: the"
         ' certified m8g champion face at EXPLICIT ARC_LMC=1 -- SIX'
         ' LMCACHE ENGINES at the page-equality geometry, the per-pool'
         ' BOOT-INV census, the FMCAP1 zero-row record, the FM per-line'
         ' equality census, every qwen4-only seat asserted ZERO by the'
         ' absent-class law [the QSA record never fires, the hybrid/idx'
         ' siblings never print, the tier terms never instantiate, MTP'
         " structurally absent] -- the ALL-MODELS LMC directive's gemma"
         ' seat closed live])"\n')
BEGIN_OLD_PREFIX = 'echo "R431_LMC_BEGIN '   # the post-swap anchor

# ---- the begin-echo face term (pre-swap seat: the r430 cell-C begin echo
# carries the lane argv seat; the gemma face is fixed, no argv) ---------------
CELLC_BEGIN_LANE_OLD = ("R430_CELLC_BEGIN lane=$KVD (the FM2/FM3 byte-fidelity")
CELLC_BEGIN_LANE_NEW = ("R430_CELLC_BEGIN (gemma4-31b the m8g face: the FM2/FM3"
                        " byte-fidelity")

# ---- the verdict lane terms (pre-swap seats, x2 GREEN + RED: the gemma face
# is fixed -- the page-equality record names the lane, no per-lane argv
# constants exist on this leg) ----------------------------------------------
V_LANE_OLD = "lane=${KVD}_${EXP_SLOT}_${EXP_PAGE}"
V_LANE_NEW = "lane=gemma4-31b_${KVD}_528_1056_270336"

# ---- the verdict census-term re-tells (pre-swap seats, x2 GREEN + RED each;
# every OLD anchor verified x2 against the r430 runner bytes): the per-pool
# BOOT-INV census's own class/pages replace the retired fmreg row count; the
# r421 gemma readers replace the hybrid/idx11 pair; the MTPVACUITY spec-lines
# term replaces the spec-0-unreadable MTP class -------------------------------
V_REG_OLD = "reg=${FMREG_TOT:-NA}"
V_REG_NEW = "reg=${BOOTPL_PAGES:-NA}_pcls_${BOOTPL_CLS:-NA}"
V_HM_OLD = "_hmok_${R421_HM_OK:-NA}_idx11_${R421_IDX11:-NA}_"
V_HM_NEW = "_hmany_${R421_HM_ANY:-NA}_ng_${R421_WALK_NG:-NA}_"
V_MTP_OLD = "_mtp=${MTP_CLS_C:-NA}_"
V_MTP_NEW = "_mtpv_spec_${SPECLINES:-NA}_"

# ---- the NEXT lines (POST-SWAP surgical seats: the r430 runner's own NEXT
# bytes ARE r430_gen_text's NEW constants -- imported, never retyped; every
# anchor asserted unique by rep1 at emit time) -------------------------------

# the OLD anchors: the r430 emit's own output, byte-identical
NEXT_GREEN_DELIV_OLD = gt30.NEXT_GREEN_DELIV_NEW
NEXT_GREEN_TAIL_OLD = gt30.NEXT_GREEN_TAIL_NEW
NEXT_RED_CORPORA_OLD = gt30.NEXT_RED_CORPORA_NEW
# the r430 decomposition insert carries the R430_ ids; the splice's own
# blanket swap rewrites them to R431_ before this seat is read
NEXT_RED_DECOMP_OLD = gt30.NEXT_RED_DECOMP_NEW.replace("R430_", "R431_")

# the GREEN close-out line's deliverable clause re-told to the gemma
# deliverable (the r396 assembly's live proof + the absent-class record)
NEXT_GREEN_DELIV_NEW = (
    "-- THE LEG'S DELIVERABLES: THE GEMMA LMC LANE GREEN LIVE [the r396"
    " six-group assembly's FIRST LIVE PROOF: the certified m8g champion"
    " face at EXPLICIT ARC_LMC=1 -- SIX LMCache engines at the page-equality"
    " geometry (64x8x528 == 128x2x1056 == 270336 B [the LIVE per-rank"
    " announce, the launch-2 conviction], two distinct geoms,"
    " layers sum 60), the per-pool BOOT-INV census (both TP ranks, every"
    " pool, strides[1] == the pool's own slot width), the FMCAP1 zero-row"
    " record (every store event zero null rows), the FM per-line equality"
    " census (eqbad=0, the corpus cross-check closed), every qwen4-only"
    " seat ZERO by the absent-class law (the QSA record never fired, the"
    " hybrid/idx siblings never printed, the tier terms never instantiated,"
    " MTPVACUITY on the spec=0 face), the KVTAG ladder at the"
    " tier-seat-zero CAPS form, THE POST-BATTERY LOADFAM CENSUS GREEN (the"
    " launch-7 re-site conviction, authored from launch-6's honest reds: the"
    " load-family gates read POST-BATTERY over the host-side full corpus"
    " [serveC_afterbat.log, docker-cp'd by bat_census before the container"
    " teardown] -- loads fired + retrieved judged [fm3>0], the store seam"
    " byte-true under THE CONFINEMENT LAW [eqbad2=0: no readback"
    " disagreement after the first [fm3] line], the load family green"
    " under THE ARBITRATION LAW [arbit=0: the content family's own gates"
    " arbitrate, the probe-verify population corroborates only], the"
    " full-log registry round trip identity, the external hit rate"
    " non-zero at the full-log seat)] + the carried verdicts [THE KVTAG"
    " LADDER:"
    " every key through every seat tagged, untagged=0 lost=0; the CAP"
    " ladder rt=1 -- THE BYTE ROUND TRIP EXACT; the role-symmetric"
    " signature in both roles]")

# the GREEN close-out line's ladder tail re-told (r431 is THIS leg now; the
# mxk8v4 device-hang disposition is the next rung). THE BOUNDARY LAW: the
# r430 GREEN line's own continuation PAST this fragment supplies
# '-> r432 the qwen3.8 MX-lane ladder re-proof -> ... -> P7.10 the
# docs-currency final phase (the LAST phase)' -- so this fragment ENDS at
# the A/B round; a trailing r432 here would DUPLICATE the rung.
NEXT_GREEN_TAIL_NEW = (
    "-- then the mxk8v4 engine-side A/B round (the device-hang"
    " disposition OPEN: the inline-store A/B, the pinned-memory A/B, the"
    " pre-allocated slot-mapping buffer -- the named-kernel law before any"
    " engine change)")

# the RED read line's corpora list re-told to the gemma evidence files
NEXT_RED_CORPORA_NEW = (
    " + $D/mx_census.txt + $D/kvtag_census.txt + $D/f2_record.txt [THE F2G"
    " PER-HS RECORD: the running image's own mx_layout deriving BOTH slot"
    " widths live in-container] + $D/sixeng.txt [THE SIX-ENGINE CENSUS:"
    " the announce grep + the six-engine/two-geom/page-equality record] +"
    " $D/fm_eq_census.txt [THE FM PER-LINE EQUALITY CENSUS: every clean"
    " line's layers/views/reg/slice/frozen equality + eqbad + the corpus"
    " cross-check] + $D/fm_eq_lines.txt [the fm2/fm3 lines the census"
    " read] + $D/fmreg_shapes.txt [THE PER-POOL BOOT-INV CENSUS: both TP"
    " ranks' [fmreg] rows read PER POOL by the r431 overlay -- the"
    " once-per-process law would read only group 1] +"
    " $D/load_event_lines_all.txt + $D/chunk_load_all.txt [THE"
    " POST-BATTERY LOADFAM CORPUS: the full-log load-event lines + the"
    " chunk census over them -- the re-seated R431_A_CHURNLOAD /"
    " R431_A_LOADEQ / R431_A_CHUNKLOAD gates' own record; the mid-leg"
    " $D/load_event_lines.txt + $D/chunk_load.txt bank the churn-window"
    " covariates] + $D/fm_eq_census_all.txt + $D/fm_eq_lines_all.txt"
    " [THE POST-BATTERY FM CENSUS: the full-log fm2/fm3 equality census"
    " -- eqbad2 the CONFINEMENT LAW's load-era population, eqbad3 the"
    " ARBITRATION LAW's corroboration population, boundary= the first"
    " [fm3] line's own seat] + $D/rt_lines_all.txt + $D/rt_map_all.txt"
    " [THE POST-BATTERY RT CENSUS: the full-log registry round trip --"
    " the re-seated R431_C_RTCOUNT / R431_C_RTMISS gates' own record]"
    " +")

# the RED read line's decomposition insert re-told to the gemma gate
# classes (the six-engine census + the per-pool boot-inv + FMCAP1 + the
# r421 dense-gemma laws + the MX absent-class laws + the CAPS tier-seat
# form + MTPVACUITY). THE EXTENDED-SPAN LAW: the r430 fragment's OLD is
# only the HEAD of the replaced span -- the r430 RED line CONTINUES past
# it with the stale R430_C_MX* decomposition prose + the
# 'the MTPACC / FM2 / FM3 / ... classes carry the r425/r423 records;'
# clause, and a plain fragment replacement would leave that continuation
# alive post-swap (R431_C_MX* naming gates this leg redefines, MTPACC
# naming a gate that no longer exists). The splice therefore consumes an
# EXTENDED index-slice: HEAD = NEXT_RED_DECOMP_OLD, TAIL =
# NEXT_RED_DECOMP_OLD_TAIL (measured unique at emit), and this NEW covers
# EVERY clause the swallowed span carried: the four gate-class clauses the
# r430 fragment owns (TAG_BOOT carries; LANE_REFUSED dropped [no lane argv
# on this leg]; KNOBS/LMCFORCE + MXREC re-told; F2REC subsumed into the
# SIXENG bracket) + the six r431-only gate classes + the MX absent-class
# re-tell + the CAPS re-tell + the classes clause's HEAD re-told (MTPACC
# dropped, re-told as the MTPVACUITY gemma-skin class in the body) with
# its TAIL carried verbatim from the span's own continuation -- the tail
# anchor supplies the 'classes carry the r425/r423 records;' bytes itself,
# so the NEW must never end with them (the duplicated-tail defect the
# first measure caught). THE LAUNCH-7 RE-TELL: the classes clause's FM2 /
# FM3 / EXTHR members move OUT of the carried-tail lump -- they are this
# leg's own re-seated LOADFAM gates now (each with its named law), told
# as their own clauses ahead of the tail; the tail's own class list
# re-tells to the still-carried classes (SEEDDROP / SEEDGUARD /
# traceback / RAM / KHEALTH) so the anchor still completes them
# byte-naturally.
NEXT_RED_DECOMP_NEW = (
    " R431_TAG_BOOT: FAIL = the boot log carries neither the [kvwrap] seat"
    " nor the [kvtag] role line [the arm env, either bind -- read"
    " $D/bootC.txt]; the R431_C_KNOBS / R431_C_LMCFORCE FAILs = the"
    " champion face did not reach the engine args / the MX auto-off posture"
    " was not overridden by EXPLICIT ARC_LMC=1 [read $D/bootC.txt: the"
    " KNOBS render must show dtype=float16 kvdtype=mxfp8 + the serve tool's"
    " own NOTE line]; the R431_C_MXREC FAIL = a PHANTOM QSA construction"
    " record on a dense gemma boot [the record is the qwen4 QSA path's own"
    " print and must NEVER fire under this skin -- read the QSA main-KV"
    " cache lines in the engine log]; the R431_C_WATCHEDSEATS FAIL = the"
    " permute-contiguity refusal fired [the heterogeneous-align fold"
    " produced a non-contiguous pool view and the register refused it --"
    " the r396 + p614 seats]; the R431_C_SIDE FAIL (read at the"
    " post-first-store seat, where the first transfers have already"
    " coerced -- the launch-6 RE-SITE LAW: the gate's first seat was"
    " post-HEALTH, pre-first-transfer, and reded timing-vacuously while"
    " the fix worked; a FAIL at the new seat is the fix truly dead or"
    " an unclassed form, NEVER a timing artifact) = the caller-coherent"
    " re-publish never fired [the side table empty: a publish never"
    " reached the r431 wrapper -- read the [fmwrap] + [fmreg] seats] or"
    " the WRAP never reached the live call seat [the launch-5 seat law:"
    " the base overlay's own exec-time install binds the BASE wrap onto"
    " the instance seat -- read the [r431seat] lines; their absence"
    " means the deferred path failed too] or an unclassed [r431side]"
    " form printed [read the [r431side] lines"
    " in the engine log]; the R431_C_SIXENG FAILs = the six-engine"
    " census's own decomposition [the multi-group announce absent or short"
    " of six engines per rank [read $D/sixeng.txt + the announce lines in"
    " the engine log -- the r396 assembly's own seat]; the page-equality"
    " cross-check broke [64x8x528 == 128x2x1056 == 270336 B, two distinct"
    " (kvh,hs) geoms, layers sum 60]; the image's own mx_layout diverged"
    " from the announce's own head sizes [read $D/f2_record.txt]]; the"
    " R431_C_BOOTINV FAIL = the primary-view census broke at the"
    " post-first-store seat [a page row that is not the 2x-inner K/V-halves"
    " form or not a derived MULTI-HEAD ROW kvh x slot_bytes [4224 = 8x528"
    " the live primary row -- never the bare per-head slot], a rank whose"
    " burst count != 1 [the once-per-process publish broke: the registry"
    " publishes at the connector's VLLM_Detector.discover seat, which the"
    " r396 assembly's extra engines never re-enter -- a second burst means"
    " the registry GREW, a publish-seat change], a burst whose line count"
    " != its own reg_n [a fragmented announce], a reg_n + row class"
    " matching NO announced engine [the primary-view coherence -- reg_n=60"
    " at row 4224 is the layer-sum drift], or two row classes [the registry"
    " is ONE engine's pools -- the both-geometries proof lives in SIXENG +"
    " FMCAP1]; read $D/fmreg_shapes.txt + $D/sixeng.txt + the [fmreg]"
    " lines in the engine log]; the R431_C_FMCAP1 FAIL = a store event carried a"
    " null row [the zero-row census -- a PAD ROW leaked into a store], a"
    " TRUE odd-rows gather [odd>0: non-tiling bytes at the pool's own row"
    " width -- read its bytes=/mod= record; the empty= skip class is the"
    " benign no-op store event, counted + named, NEVER a red], or a capture"
    " failure; read the [fmcap1] lines in the engine log]; the"
    " R431_C_R421WALK / R431_C_R421HOOK /"
    " R431_C_R421QUIET FAILs = the walk's dense-gemma laws [the walk once,"
    " source=handoff, in the EngineCore; fa_gidx=0 IS the correct dense"
    " form; idx_layers=0; the hybrid/idx siblings ZERO -- a nonzero reading"
    " is a PHANTOM (wrong-path execution / skin violation), never an"
    " expected-present term]; the R431_C_MX* FAILs = the absent-class laws"
    " [every tier term reads ZERO on dense gemma: a PHANTOM TIER STORE at"
    " idx/mam, a phantom tier load or miss, a nonzero idx position term, a"
    " phantom-tier first-load, a native mx load, any nonzero tier-identity"
    " term -- each names the qwen4 connector machinery running under the"
    " gemma skin; MXFORM stray>0 = a tagged registry line no known form"
    " parsed [the census PARTIALLY BLIND]; MXWRAP wrap>=2 is the"
    " CLASS-LEVEL non-vacuous proof the census RAN -- wrap<2 = the registry"
    " seat itself dead; MXWINDOWS = a window file missing] -- read"
    " $D/mx_census.txt; the R431_TAG_CAPS FAIL = the tier-seat-zero form"
    " [cap1/cap4 == 0 by the absent-class law; cap2/cap3 the storage-level"
    " seats; judged>=1 + rt=1 the byte round trip]; the MTPVACUITY class is"
    " the gemma skin law itself [SpecDecoding lines on a spec=0 face = a"
    " qwen posture under the gemma skin]; the R431_C_KVFMT_PRESENT /"
    " R431_C_FORM_PRESENT FAILs = the tail-class disjunction broke"
    " [kvfmt=0 = the detector's [r43kvfmt] announce never engaged;"
    " both tails ZERO = the announce carried NEITHER the strided=True"
    " re-sorted form NOR the dim2 AS-HANDED form -- the launch-7 class-3"
    " conviction: the register recovery does NOT re-sort; dim2 as-handed"
    " is a legal tail class, each class named at its own gate seat];"
    " the R431_C_LOADFAM: FAIL = the host-side full corpus ABSENT"
    " [bat_census never copied serveC_afterbat.log host-side and the"
    " container is gone -- a structural capture death, re-leg]; the"
    " R431_A_CHURNLOAD FAIL (read at the POST-BATTERY LOADFAM seat)"
    " = ZERO load events across the whole log [the load path truly"
    " dead end to end -- read the loadfam_census + loadfam_verdict"
    " lines + $D/load_event_lines_all.txt]; the R431_A_LOADEQ FAIL ="
    " a full-log load-event line off the idx==attn lockstep [read"
    " $D/load_event_lines_all.txt]; the R431_A_CHUNKLOAD FAIL = a"
    " full-log load event off the 1024-B chunk boundary or a nonzero"
    " idx [read $D/chunk_load_all.txt]; the R431_C_FM2 FAIL = THE"
    " STORE SEAM BROKE IN THE LOAD ERA under THE CONFINEMENT LAW"
    " [read the fm_census_all line + $D/fm_eq_census_all.txt +"
    " $D/fm_eq_lines_all.txt: nullblk>0 = a store through the null"
    " block; seam<lines = a line off the full route/readback form;"
    " the corpus cross-check broke = a census BLIND to lines the"
    " needles read; eqbad2>0 = a readback-count disagreement AFTER"
    " the first [fm3] line [the census's boundary= field names the"
    " seat] -- a REAL load-era store break; the pre-load probe-verify"
    " collision class [the r420 probe's ptr-keyed readback walk over"
    " the two-geometry shared arena] is COUNTED + RECORDED as eqbad"
    " minus eqbad2, NEVER a red]; the R431_C_FM3 FAIL = THE LOAD"
    " FAMILY broke under THE ARBITRATION LAW [read the fm_census_all"
    " line: fm3=0 = the loads never fired [cross-read"
    " R431_A_CHURNLOAD]; nullblk3>0 = a load through the null block;"
    " arbit=1 = THE CONTENT FAMILY REDS [chunk cls off EXACT or"
    " loadbad>0 -- cross-read R431_A_CHUNKLOAD + the R431_BAT_*"
    " gates]; the probe-verify eqbad3 population only CORROBORATES,"
    " never causes a red]; the R431_C_EXTHR FAIL = every hit-rate"
    " line reads 0.0% across the whole leg [the full-corpus read --"
    " every load gate vacuous = RED, the false-pass law]; the"
    " SEEDDROP / SEEDGUARD / traceback / RAM / KHEALTH ")

# the EXTENDED span's tail anchor: the swallowed r430 continuation ENDS at
# this clause (the span end), after which the r430 line's own
# 'a boot death = the overlay/mount class or the r421 fail-loud raise,
# fix, re-leg (the honest record)' continuation CARRIES -- id-free,
# measured unique on the POST-SWAP body at emit
NEXT_RED_DECOMP_OLD_TAIL = "classes carry the r425/r423 records;"

# ---- the RED read line's chunk stretch (POST-SWAP index-slice seat: the
# r430 chunk-plan decomposition prose [the pre=EXACT interlock + the
# cross=LAND/SKIP/SPLIT crossing classes] re-told to the r431 STRUCTURAL
# chunk form -- the stretch spans the R431_A_P1WINDOW + R431_A_CHUNKLOAD
# gate clauses; both anchors measured unique at emit; the head anchor is
# the post-swap form, the tail anchor id-free; the NEW ends at the '(' --
# the tail anchor's own bytes ['read $D/chunk_load.txt);'] carry from the
# span's own continuation, never duplicated at the NEW's end [the
# duplicated-tail defect the first measure caught]) ------------------------
NEXT_RED_CHUNK_OLD_HEAD = "the R431_A_P1WINDOW FAIL = the warm trigger did not flush"
# the span EXTENDED at the launch-7 round: the tail moved PAST the whole
# chunk clause to the battery clause's own head -- the CHUNKLOAD clause
# re-tells as a re-seated LOADFAM gate (its corpus file is
# chunk_load_all.txt; the mid-leg chunk_load.txt banks the churn-window
# covariate), so the swallow must cover the r430 clause's closing bytes
# too; the battery clause's own bytes carry from the tail (post-swap
# form, measured unique -- the DECOMP insert's own 'R431_BAT_* gates'
# cross-reference never matches the needle's 'FAILs' tail)
NEXT_RED_CHUNK_OLD_TAIL = "the R431_BAT_* FAILs"
NEXT_RED_CHUNK_NEW = (
    "the R431_A_P1WINDOW FAIL = the structural first-leg laws broke [the"
    " whole-chunk / TP-lockstep / non-vacuous-per-worker / conservation"
    " terms -- pre must be EMPTY or the whole-chunk class, NEVER a partial"
    " interlock [the 1024-B chunk class has no cross/SPLIT tiers]; the"
    " chunk_class line names the why: nonmul = a stored object off the"
    " 1024 boundary, tp-split = the workers diverged, worker-absent = a"
    " worker stored nothing -- each a real class to read] -- read"
    " $D/chunkwin/win.txt]; the R431_A_CHUNKLOAD FAIL (read at the"
    " POST-BATTERY LOADFAM seat -- the launch-7 re-site) = a full-log"
    " load event off the 1024-B chunk boundary or a nonzero idx [the"
    " absent-class ZERO asserted over the whole corpus -- read"
    " $D/chunk_load_all.txt + the loadfam_verdict line; the mid-leg"
    " $D/chunk_load.txt banks the churn-window covariate]; ")

# the GREEN close-out line's r428 carried-verdict bracket: the MXPOS +
# crossing-class clause re-told (the r431 MXPOS gate asserts the pos terms
# ZERO by the absent-class law; the chunk crossing class is retired at the
# structural form) -- a rep1 seat, measured unique in the file
GREEN_MXPOS_CLAUSE_OLD = "MXPOS idx-scoped; the crossing class named (cross=SKIP or LAND)"
GREEN_MXPOS_CLAUSE_NEW = (
    "MXPOS idx-scoped [re-told at r431: the pos terms asserted ZERO by the"
    " absent-class law]; the crossing class retired at the structural"
    " chunk form")

# ---- the ship texts ----------------------------------------------------------
# The r431 ship: the r430 ship's own bytes under the id swap + the runner
# pin re-emit + the gemma launch (no lane argv) + THE ONE NEW VEHICLE
# (the r431 gemma extension overlay ships to /root/build/r431/). The
# header bullets (the carried vehicles) ride VERBATIM -- those bytes
# are the same; only the derived-runner bullet + the launch block +
# the intro + the serve-build law re-tell.
SHIP_INTRO = """#!/bin/bash
# r431_ship_gemma_lmc.sh -- THE SHIP GATE for the r431 gemma LMC leg
# (the r396 six-group assembly's first live test: the certified m8g
# champion face at ARC_LMC=1 under the r429 tag + the ladder + THE r431
# GEMMA EXTENSION OVERLAY). DERIVED, NEVER HAND-EDITED: the output of
# tools/ar/r431_make_runner.py over the tracked r430 ship (md5
# @@SHIP_SRC_MD5@@) -- every carried vehicle byte-identical to r429's,
# the ONE new r431 overlay shipped to /root/build/r431/, the runner
# re-emitted, the launch re-told with NO lane argv. The ships are
# idempotent; the rig-side verify re-reads every md5 after the scp.
# THE SERVE BUILD MUST BE THE r431 BUILD FIRST: run
# tools/ar/r431_serve_delta.sh BEFORE this ship (the VLLM_ARC_R431_GEMMA
# passthrough is the extension overlay's only channel through docker
# exec; the ship's own serve-form gate refuses the pre-delta build).
"""
