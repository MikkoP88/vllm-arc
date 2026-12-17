#!/usr/bin/env python3
"""r431 -- the runner's r431 shell blocks (THE NEW GEMMA LMC LEG).

The r431 leg is the r396 per-group assembly's FIRST LIVE TEST (the
runtime proof the r396 bank itself owed: "NO GPU, NO serve... the
runtime proof is owed at the legs"). The lane is the CERTIFIED gemma
champion face (the m8g lane, the r288 leg_env's own chain) with
ARC_LMC=1 -- the all-models LMC directive's gemma seat. The new bytes
this module authors:

  R431_OVERLAY_BLOCK
               the overlay block -- authored for this leg, then MOVED
               byte-exact to tools/ar/r431_overlay_block.py (its own
               module + ITS MAKER, the r429_kvtag_block.py form; the
               never-retype law held the move: the literal was read and
               rewritten verbatim, no human retype). APPENDED to the
               tracked r429 kvtag
               overlay (the P0c prefix law: base bytes + ONE blank
               line + the block; the DERIVATION diff banked by the
               emit tool). FOUR exec-time rebinds, all gated by the
               arm env VLLM_ARC_R431_GEMMA=1 (the r429 arm law verbatim:
               INERT -- no installs, no boot lines, no rebinds -- unless
               the env names it, so the pinned preflight proofs
               [r420/r424/r428, exact-slice assertions authored against
               the r427/r429 vehicle] stay green over the extended
               overlay byte-unchanged):
                 1. _fm_reg_announce -> the PER-POOL, GROWTH-GUARDED
                    form. The r430 law announced ONCE PER PROCESS (the
                    first registry pool) -- correct for the
                    single-geometry lanes, but the r396 assembly
                    builds SIX engines (one per attention group) and
                    the launch-3 census expected the registry to hold
                    all sixty pages. THE LAUNCH-4 PUBLISH-SEAT
                    ROOT-CAUSE (the complete-leg evidence): the
                    registry publishes ONCE PER RANK, at the
                    connector's own VLLM_Detector.discover seat (the
                    r429 vehicle's publish rides discover), and the
                    assembly's five extra engines are built with
                    EXPLICIT layouts -- their init never re-enters
                    discover, so their pools NEVER publish (the
                    registry held the primary group's 10 pages for
                    the WHOLE launch-3 leg while all six pools flowed
                    8224 rw=4224 + 16 rw=2112 good freezes). The
                    registry is a PRIMARY-VIEW instrument: reg_n is
                    the primary group's OWN layer count, never the
                    layer sum. The growth guard announces only when
                    the registry GREW since the last announce -- the
                    correct form IF the registry ever grows (one
                    burst per registration, the LAST burst carrying
                    the full registry); on this face it fires exactly
                    once per rank, and the census's primary-view law
                    reads exactly that one burst. The per-pool form
                    prints one [fmreg] g=i/n line per pool -- the
                    six-engine BOOT-INV triad's own record (each
                    line carries its pool's OWN
                    shape/strides/pitch0_ratio; the from-ptr probe
                    rides the FIRST burst's g=1 line, the original
                    first-pool law under its own once-guard).
                 2. _fm_freeze -> the CAP-1 wrapper. The plan's
                    localization design for THE GEMMA FOLD: the
                    heterogeneous-align pads per-group block sizes until
                    page bytes equalize, and a pad-row leak into a store
                    would pass EVERY existing equality gate ([fm2]
                    compares the snapshot to the SAME gathered bundle
                    -- pad rows inside both sides read clean; the
                    round-trip identity returns them faithfully). The
                    DISCRIMINATOR is the ZERO-ROW CENSUS: pad rows are
                    zero-filled, so a store carrying them is named at
                    the store seat by its zero_rows term. One
                    [fmcap1] line per store event (the r429 block owns
                    the [cap1] tag -- the idx/mamba tier forms; the
                    banked kvtag census counts by the exact tag, so
                    this attention-side record is a DISTINCT tag):
                    nl, rw (the row width = 2 x
                    the bundle's size(3) -- the LIVE launch-3 record:
                    4224 B per sliding-group token [8 heads x 528],
                    2112 B per full-group token [2 heads x 1056] at
                    mxfp8 -- the multi-head ROW, the r248 triad law,
                    never the bare per-head slot the pre-leg paper
                    form guessed), n
                    (rows per layer), sha (the snapshot digest), zero
                    rows. A SKIP names its CLASS (the launch-3
                    conviction: the bare odd_rows label could not name
                    which defect class a skip was): empty=1 (the freeze
                    returned no non-empty block -- a no-op store event
                    for this pool, no rows, no pad risk), bytes=+mod=
                    (a TRUE odd-rows gather -- non-tiling bytes at the
                    pool's own row width, the defect candidate to
                    read), rw_nonpos (a degenerate width, never
                    expected). Read AFTER the original freeze returns, over
                    CPU-side bytes only -- capture only, the worst case
                    a *-FAIL line, never a raised engine (the r429
                    block's own law). The nan term is deliberately
                    ABSENT: the fm seam stays byte-opaque (nan is a
                    property of the DECODED values; the r424 machinery
                    never decodes).
                 3. _arc_publish_pool_views -> the SIDE-TABLE wrapper
                    (the launch-4 LOAD-PATH root cause: THE SHARED-POOL
                    REGISTRY COLLISION). The gemma face's pool arena is
                    TEN buffers SHARED by all six attention groups (60
                    layers over 10 buffers -- the budget exact: 5.64
                    GiB == 10 x 605,282,304 B) and the page equality is
                    IDENTITY, never padding: both geometries view the
                    SAME physical pages (64x8x528 == 128x2x1056 ==
                    270,336 B/page, NB=2239 both). The r418 registry
                    keys a page by data_ptr ALONE -- last-writer-wins
                    over ten shared keys with TWO competing geometries:
                    g5's first-store publish won its own 16 rw=2112
                    stores, then g4's discover overwrote all ten keys
                    back to the primary shape, and every later g5
                    transfer found a foreign-shaped page at its own ptr
                    and REFUSED -- the 124 refusals, the consistency-law
                    drops, ZERO complete KV, and the whole zero-load
                    family downstream (CHURNLOAD / CHUNKLOAD / EXTHR /
                    TAG_OPS / TAG_CAPS / RTMISS / FM3 all red on ONE
                    defect). The wrapper saves EVERY connector's
                    published pages keyed by the connector's OWN
                    (block_size, hidden_size) -- both geometries
                    coexist -- reading back the very pages the base
                    publish JUST validated (never a retype of the
                    reshape: the registry is the byte source).
                 4. _fm_wrap -> the WRAP-SCOPE COHERENCE wrapper: the
                    caller-coherent re-publish (_r431_coerce) fires
                    INSIDE the wrapped call, before the D2H freeze and
                    before the shadow's own registry lookup -- overwrite
                    and lookup share one call stack with no yield point,
                    so the registry is caller-coherent for the whole
                    call by construction (the freeze reads the caller's
                    views, the lookup returns the caller's page, the
                    verify re-reads the caller's bytes; the load path --
                    the seat that never fired at launch 4 -- is covered
                    by the same wrap on H2D). The side key mirrors the
                    shadow transfer's own derivation (hidden_size =
                    key_value.size(3), the common path, both
                    directions). The side MISS stays SILENT -- the
                    baked fail-loud shape refusal remains the fallback
                    for a geometry that never published (an unknown
                    caller still refuses loudly, never a silent wrong
                    transfer). Writes only on true mismatch (the
                    single-geometry lanes never churn); the overwrite
                    never GROWS the registry, so the growth-guarded
                    [fmreg] announce and the primary-view census laws
                    hold byte-exact. One [r431side] coerced line per
                    geometry: the fix's own live proof, counted by the
                    R431_C_SIDE gate -- WHICH RIDES THE POST-FIRST-STORE
                    SEAT, inside BOOTINV_PERPOOL (the launch-6 RE-SITE
                    LAW: the gate's first seat was post-HEALTH,
                    pre-first-transfer, and launch 6 reded it
                    timing-vacuously -- coerced=0 at health+34s while
                    the container held coerced=4 + zero r418 refusals
                    within three minutes, THE FIX WORKING -- because the
                    coerce lines fire at the FIRST TRANSFERS, which
                    happen at the first stores, never at health; the
                    r430 BOOTINV re-site precedent applied, so a FAIL
                    at the new seat means the fix is truly dead or an
                    unclassed form, never a timing artifact). THE SEAT
                    LAW (the launch-5
                    conviction, told here because the wrap is the
                    seat's own vehicle): the base overlay's exec-time
                    probe install binds the BASE _fm_wrap OBJECT onto
                    the DeviceOps INSTANCE dict BEFORE this tail
                    block execs -- the module-global rebind alone
                    never reaches the connector's call -- so
                    _r431_reseat (called at arm time, right after the
                    rebinds) re-binds every live seat to the r431
                    wrap BY IDENTITY, never the _arc_fm_wrap_mark
                    (the base wrap carries it too); one [r431seat]
                    reseat line per process, a RESEAT-FAIL an
                    unclassed [r431side] form the gate reds on; the
                    deferred seats (the pending _install hook, a late
                    ensure_native) self-heal through the module
                    global read at their own fire time.
  GEMMA_NAT     the gemma serve face, byte-derived from the r288 bank's
               own leg_env.txt (the certified m8g champion chain) with
               exactly TWO deltas: ARC_LMC=0 -> ARC_LMC=1 (the LMC
               matrix override -- the r176 auto-off overridden, the
               r430 lanes' own LMCFORCE law) and the r431 arm env
               appended. NEVER a qwen env face on a gemma boot (the
               gemma skin law).
  SIXENG_NEEDLES
               the six-engine announce census needles -- STRUCTURAL
               only (the D19 law: pin structure, never geometry): the
               announce form (byte-derived from the adapter's own
               format string), the six-engine count, the two-distinct-
               (kvh,hs)-pair multiset, the layers-sum-60 term, and
               PAGE EQUALITY across the groups (the align's own law:
               bs x kvh x hs x slot_bytes(hs) equal for all six --
               computed live from each line's own printed terms).
  WATCHED_SEAT_NEEDLES
               the first-watched-seat refusal texts, byte-derived from
               the adapter's own raise sites (the r396 permute-
               contiguity refusal -- the heterogeneous-align fold's
               loud refusal -- and the p614 TQ variant it extends).
               GATES COUNT ZERO (a refusal means the padded pool view
               drifted and the register refused loudly: an honest
               engine-side red naming its seat, never silently
               swallowed).

The mamba/idx tier gates and the MTP seats DO NOT RUN on this leg:
gemma4-31b has NO mamba layers and the champion face is ARC_SPEC=0
(the r288 leg_env byte-recorded), so the r430 chunk plan's mam terms
and the MTPACC gate are structurally absent -- the kvtag [cap] ladder's
mam/idx seats read zero by construction and the census asserts the
ZERO form (the absent-class law, never a vacuous pass).
"""

# The gemma serve face -- byte-derived from the r288 bank's own
# leg_env.txt (results/2026-11-30-p649-r288-conc-gemma/gkv_m8/leg_env.txt,
# the certified m8g champion chain) with exactly TWO deltas: ARC_LMC=0
# -> ARC_LMC=1 (the LMC matrix override, the r430 lanes' own LMCFORCE
# law) and the r431 arm env (the block above). NEVER a qwen face on a
# gemma boot (the gemma skin law -- the family case in the serve tool
# resolves the skin; the face below is the FAMILY= argument record the
# runner asserts at the launch seat).
GEMMA_NAT = (
    "ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 "
    "ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=1 ARC_RPC_TIMEOUT=1200 "
    "ARC_MAXLEN=65536 ARC_FP8=0 "
    "ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja ARC_RPARSER= "
    "ARC_TPARSER= ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 "
    "VLLM_ARC_R431_GEMMA=1 VLLM_ARC_R429_LADDER=1"
)

# The six-engine announce census needles -- STRUCTURAL only (the D19
# law: pin structure, never geometry; the bs values are the align's own
# bump outcome and are NEVER pinned, only cross-checked). The announce
# form is byte-derived from the adapter's own format string
# (vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py, the r396 extra-
# engine assembly loop): "LMCache attn extra engine built: g=%d bs=%d
# kvh=%d hs=%d dtype=%s (%d layers)". The PRIMARY engine's own announce
# (the bare ENGINE_NAME seat) is the r429 form the census reads
# separately. The census asserts per TP rank: SIX engines total (the
# primary + five extras), the (kvh, hs) pairs take exactly TWO distinct
# values, the per-engine layer counts SUM to 60, and PAGE EQUALITY
# holds across all six (bs x kvh x hs x slot_bytes(hs, kv) equal --
# slot_bytes derived live per the mx_layout formula, the align's own
# law: the per-group block-size bump exists to make exactly this term
# equal).
SIXENG_ANNOUNCE_NEEDLE = "LMCache attn extra engine built: g="
SIXENG_EXPECT_ENGINES = 6
SIXENG_EXPECT_LAYERS_SUM = 60
SIXENG_EXPECT_DISTINCT_GEOMS = 2

# The first-watched-seat refusal texts -- byte-derived from the
# adapter's own raise sites. GATES COUNT ZERO: a refusal means the
# padded pool view drifted and the register refused loudly (an honest
# engine-side red naming its seat -- the silent-copy class the r396
# law exists to prevent). The p614 TQ variant is carried because the
# mxfp8 native path enters the TQ branch FIRST (ARC_MXKV_NATIVE=1 on
# the gemma face) and both refusals name the same fold.
R4396_PERMUTE_REFUSAL = (
    "arc r396: attn pool view permute is not contiguous"
)
P614_TQ_REFUSAL = (
    "arc p614: TurboQuant pool is not LBNHC-contiguous"
)

# ==========================================================================
# THE GEMMA GATE BLOCKS -- every expectation DERIVED at run time from the
# engine's own announce lines + the image's own mx_layout (the D19 law:
# pin structure, never geometry; the gemma pool-view row form is NOT
# banked yet -- the FIRST leg banks it, the exact multiset gate is the
# leg-2 upgrade per the improvement-convergence law)
# ==========================================================================

# The fixed gemma lane constants (NO lane argv on this leg: the lane IS
# the certified m8g champion face; the legdir is fixed).
GEMMA_LEGDIR = "/root/build/p77_r431_gemma_lmc"
GEMMA_RUNNER_SH = "/root/build/r431_gemma_lmc_p74t.sh"

# ---- THE SIX-ENGINE CENSUS + THE F2G RECORD + THE MXREC RECORD ----
# Inserted at the lane-gates seat (after the identity gate, before the
# r421 boot census; the same seat the r430 LANE_GATES block rides).
# EVERY expected value derives at run time: the per-group (kvh, hs, bs,
# layers) from the adapter's OWN announce lines (byte-forms pinned from
# vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py: the multi-group
# print at :2520 + the extra-engine print at :2765-era), the per-head
# slot bytes from the running image's OWN mx_layout read live
# in-container, the QSA record's slot/page from the SAME derived terms.
# The STRUCTURAL pins (the r396 bank's own derivation, cited): SIX
# groups, EQUAL per-group layer counts, exactly TWO distinct
# (kvh, hs) geoms, PAGE EQUALITY across all six (the align's own law --
# bs x kvh x slot_bytes(hs) equal; the per-group block-size bump exists
# to make exactly this term equal).
SIXENG_CENSUS = (
    '# ---- THE r431 SIX-ENGINE CENSUS (the r396 per-group assembly\'s FIRST\n'
    '# LIVE PROOF: ONE LMCache engine per ATTENTION GROUP, six pools, two\n'
    '# geometries, page-equal by the heterogeneous align). EVERY expected\n'
    '# value DERIVES at run time: the per-group terms from the adapter\'s own\n'
    '# announce lines, the per-head slot bytes from the image\'s own mx_layout\n'
    '# read LIVE in-container (the F2G record). The STRUCTURAL pins cite the\n'
    '# r396 bank (results/2026-12-09-p77-r396-gemma-twohead-fix/: SIX groups,\n'
    '# equal layer counts, TWO distinct geoms, page equality) -- the D19 law:\n'
    '# pin structure, never geometry) ----\n'
    'grep -q "ARC_SERVE_KNOBS dtype=float16 kvdtype=mxfp8" "$D/bootC.txt" \\\n'
    '  || { echo "R431_C_KNOBS: FAIL (the KNOBS render does not show dtype=float16'
    ' kvdtype=mxfp8 -- the champion face did not reach the engine args; read'
    ' $D/bootC.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }\n'
    'grep -q "ARC_SERVE_KNOBS dtype=float16 kvdtype=mxfp8" "$D/bootC.txt" \\\n'
    '  && echo "R431_C_KNOBS_OK (bootC: dtype=float16 kvdtype=mxfp8 -- the banked'
    ' r288 champion face at the serve layer, ARC_LMC=1 the leg\'s own override)"\n'
    'grep -q "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=mxfp8" "$D/bootC.txt" \\\n'
    '  || { echo "R431_C_LMCFORCE: FAIL (the serve tool\'s explicit-ARC_LMC=1 NOTE'
    ' line absent -- the MX auto-off posture was not overridden; read'
    ' $D/bootC.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }\n'
    'grep -q "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=mxfp8" "$D/bootC.txt" \\\n'
    '  && echo "R431_C_LMCFORCE_OK (the serve tool\'s own NOTE line: ARC_LMC=1'
    ' forced on the MX lane -- the r249-repealed legality + the r176 perf'
    ' posture, both on the record)"\n'
    'docker exec $CNAME sh -c "grep -E \'LMCache (multi-group attention:|attn extra engine built:)\''
    ' /root/serve_full.log" > "$D/sixeng.txt" 2>/dev/null || true\n'
    'GEMMA_HS_SET=$(grep -oE "hs=[0-9]+" "$D/sixeng.txt" 2>/dev/null | sed \'s/hs=//\' | sort -nu '
    '| tr \'\\n\' \' \' | sed \'s/ $//\')\n'
    'echo "sixeng_hs_set=${GEMMA_HS_SET:-absent} (the distinct head sizes from the engine\'s own announce lines)" '
    '| tee -a "$D/markers.txt" >/dev/null\n'
    'if [ -n "${GEMMA_HS_SET:-}" ]; then\n'
    'docker exec -e LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib \\\n'
    '  -i $CNAME /opt/venv/bin/python - "$GEMMA_HS_SET" > "$D/f2_record.txt" 2>&1 <<\'PYEOF\' || true\n'
    'import sys\n'
    'from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes\n'
    'hss = sorted(set(int(x) for x in sys.argv[1].split()))\n'
    'for hs in hss:\n'
    '    print("f2g hs=%d slot_bytes=%d" % (hs, slot_bytes(hs, "mxfp8")))\n'
    'PYEOF\n'
    'grep -E "^f2g " "$D/f2_record.txt" | tee -a "$D/markers.txt" >/dev/null\n'
    'fi\n'
    'SIXENG=$(python3 - "$D/sixeng.txt" "$D/f2_record.txt" <<\'PYEOF\'\n'
    'import re\n'
    'import sys\n'
    'try:\n'
    '    six = open(sys.argv[1], encoding="utf-8", errors="replace").read()\n'
    '    f2 = open(sys.argv[2], encoding="utf-8", errors="replace").read()\n'
    'except OSError:\n'
    '    print("sixeng_census class=UNREADABLE why=nofile")\n'
    '    sys.exit(0)\n'
    'slot = {int(m.group(1)): int(m.group(2))\n'
    '        for m in re.finditer(r"^f2g hs=(\\d+) slot_bytes=(\\d+)$", f2, re.M)}\n'
    'def rank(ln):\n'
    '    m = re.search(r"\\(Worker_TP(\\d+) pid=", ln)\n'
    '    return m.group(1) if m else "?"\n'
    'ranks = {}\n'
    'for ln in six.splitlines():\n'
    '    rk = rank(ln)\n'
    '    if rk == "?":\n'
    '        continue  # the scheduler-role announce (no Worker_TP prefix):\n'
    '        # a KNOWN extra; the census reads the ENGINE processes only\n'
    '    m = re.search(r"LMCache multi-group attention: (\\d+) groups, primary g=(\\d+) "\n'
    '                  r"bs=(\\d+) kvh=(\\d+) hs=(\\d+) dtype=(\\S+) \\((\\d+) layers\\)", ln)\n'
    '    if m:\n'
    '        ranks.setdefault(rk, {"n": 0, "prim": None, "ex": [], "why": []})\n'
    '        g = ranks[rk]\n'
    '        g["n"] = int(m.group(1))\n'
    '        g["prim"] = tuple(int(m.group(i)) for i in (2, 3, 4, 5, 7)) + (m.group(6),)\n'
    '        continue\n'
    '    m = re.search(r"LMCache attn extra engine built: g=(\\d+) bs=(\\d+) kvh=(\\d+) "\n'
    '                  r"hs=(\\d+) dtype=(\\S+) \\((\\d+) layers\\)", ln)\n'
    '    if m:\n'
    '        ranks.setdefault(rk, {"n": 0, "prim": None, "ex": [], "why": []})\n'
    '        ranks[rk]["ex"].append(tuple(int(m.group(i)) for i in (1, 2, 3, 4, 6)) + (m.group(5),))\n'
    'ok = tot = 0\n'
    'for rk in sorted(ranks):\n'
    '    g = ranks[rk]\n'
    '    tot += 1\n'
    '    eng = ([g["prim"]] if g["prim"] else []) + g["ex"]\n'
    '    if g["prim"] is None:\n'
    '        g["why"].append("no-multi-group-line")\n'
    '        continue\n'
    '    if g["n"] != 6 or len(eng) != 6:\n'
    '        g["why"].append("groups=%d engines=%d" % (g["n"], len(eng)))\n'
    '        continue\n'
    '    layers = {e[4] for e in eng}\n'
    '    geoms = {(e[2], e[3]) for e in eng}\n'
    '    if len(layers) != 1:\n'
    '        g["why"].append("unequal-layers=%s" % sorted(layers))\n'
    '        continue\n'
    '    if len(geoms) != 2:\n'
    '        g["why"].append("distinct-geoms=%d" % len(geoms))\n'
    '        continue\n'
    '    pages = set()\n'
    '    for e in eng:\n'
    '        if e[3] not in slot:\n'
    '            g["why"].append("hs-%d-not-in-f2g" % e[3])\n'
    '            pages = set()\n'
    '            break\n'
    '        pages.add(e[1] * e[2] * slot[e[3]])\n'
    '    if not pages or len(pages) != 1:\n'
    '        if not g["why"]:\n'
    '            g["why"].append("pages=%s" % sorted(pages))\n'
    '        continue\n'
    '    ok += 1\n'
    'nrk = len(ranks)\n'
    'if ok == tot == 2 and nrk == 2:\n'
    '    prim = ranks["0"]["prim"]\n'
    '    eng0 = ([prim] if prim else []) + ranks["0"]["ex"]\n'
    '    print("sixeng_census class=EXACT ranks=%d ok=%d prim_bs=%d prim_kvh=%d "\n'
    '          "prim_hs=%d page=%d layers=%d layers_sum=%d geoms=%s" % (\n'
    '              nrk, ok, prim[1], prim[2], prim[3],\n'
    '              sorted({e[1] * e[2] * slot[e[3]] for e in eng0})[0],\n'
    '              prim[4], sum(e[4] for e in eng0),\n'
    '              sorted({(e[2], e[3]) for e in eng0})))\n'
    'else:\n'
    '    print("sixeng_census class=DRIFT ranks=%d ok=%d why=%s" % (\n'
    '        nrk, ok, ";".join("%s:%s" % (rk, ",".join(ranks[rk]["why"]))\n'
    '                          for rk in sorted(ranks) if ranks[rk]["why"]) or "-"))\n'
    'PYEOF\n'
    ')\n'
    'printf \'%s\\n\' "$SIXENG" | tee -a "$D/markers.txt" >/dev/null\n'
    'SIX_CLS=$(printf \'%s\\n\' "$SIXENG" | sed -n \'s/^sixeng_census class=\\([A-Z]*\\) .*/\\1/p\' | head -1)\n'
    'if [ "${SIX_CLS:-UNREAD}" = "EXACT" ]; then\n'
    '  echo "R431_C_SIXENG_OK ($SIXENG -- the r396 per-group assembly PROVEN LIVE: six engines per rank, '
    'equal per-group layer counts, TWO distinct (kvh,hs) geometries, PAGE EQUALITY across all six groups '
    '[the heterogeneous align\'s own law: bs x kvh x slot_bytes(hs) equal -- the F2G-derived per-head slots])"\n'
    'else\n'
    '  echo "R431_C_SIXENG: FAIL ($SIXENG -- read $D/sixeng.txt + $D/f2_record.txt; the r396 assembly\'s '
    'structural laws: six groups, equal layers, two geoms, page-equal)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    '# THE MXREC ABSENT-CLASS RECORD (the QSA construction record is the\n'
    '# qwen4 QSA attention path\'s OWN print [vllm_gaudi/xpu/qwen4/qsa.py:593,\n'
    '# the QSA_MX_KV_DTYPES branch -- "QSA main-KV cache: format=%s\n'
    '# slot_bytes=%d page_bytes=%d source=cache_dtype", once per process at\n'
    '# the first QSA layer]; gemma4-31b is a DENSE standard-attention model\n'
    '# and the record NEVER fires on its boots -- the banked r288 m8\n'
    '# champion boot [results/2026-11-30-p649-r288-conc-gemma/gkv_m8/\n'
    '# boot.txt] holds ZERO QSA records, only the KNOBS render. The lane\'s\n'
    '# MX packing proof on THIS leg is the KNOBS render + the LMCFORCE\n'
    '# NOTE + THE F2G RECORD + THE BOOT-INV ROW-WIDTH LAW, each its own\n'
    '# gate. THE GATE ASSERTS THE ZERO: a phantom QSA record on a dense\n'
    '# boot = a wrong-path execution [the qwen4 lane machinery must never\n'
    '# run under a gemma skin])\n'
    'MXREC=$(gcount "QSA main-KV cache: ")\n'
    'echo "mxrec_absent_class records=${MXREC:-0} (the dense-lane law: the QSA record is the qwen4 path\'s own print)" '
    '| tee -a "$D/markers.txt" >/dev/null\n'
    'if [ "${MXREC:-0}" = "0" ]; then\n'
    '  echo "R431_C_MXREC_OK (zero QSA construction records -- THE ABSENT-CLASS LAW: the record is the qwen4 QSA '
    'path\'s own print [qwen4/qsa.py:593] and gemma4-31b is dense standard attention [the banked r288 m8 boot: zero '
    'records]; the lane\'s MX packing is proven by the KNOBS render + the LMCFORCE NOTE + the F2G per-head slots + '
    'the BOOT-INV row-width law, each its own gate)"\n'
    'else\n'
    '  echo "R431_C_MXREC: FAIL ($MXREC QSA construction records on a DENSE gemma boot -- a phantom QSA path [the '
    'qwen4 lane machinery must never run under a gemma skin]; read the QSA main-KV cache lines in the engine log)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    '# THE FIRST-WATCHED-SEAT REFUSALS (gates count ZERO: the heterogeneous-align\n'
    '# fold\'s loud refusals -- a padded pool view that drifted must refuse at\n'
    '# register, never silently reshape a copy the store would never reach)\n'
    'WREF_TOT=$(gcount "refusing to reshape")\n'
    'if [ "${WREF_TOT:-0}" = "0" ]; then\n'
    '  echo "R431_C_WATCHEDSEATS_OK (zero permute-contiguity refusals -- the padded per-group pool views '
    'landed LBNHC-contiguous at register [the r396 + p614 seats])"\n'
    'else\n'
    '  echo "R431_C_WATCHEDSEATS: FAIL ($WREF_TOT refusal lines -- the heterogeneous-align fold produced a '
    'non-contiguous pool view and the register refused LOUDLY; read the arc r396 / arc p614 raise lines in '
    'the engine log -- the FIRST-WATCHED-SEAT red, the leg\'s own design)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
)

# ---- THE PER-LAYER-PAGE BOOT-INV CENSUS + THE [fmcap1] ZERO-ROW CENSUS
# ----
# Spliced INSIDE the churn cell at the post-first-store seat (replacing
# the r430 single-row BOOT-INV triad). THE RE-SITE LAW (launch 6): this
# block ALSO carries the R431_C_SIDE gate, moved here from its first
# post-HEALTH seat -- the [r431side] coerce proof lines fire at the
# FIRST TRANSFERS (the first stores), never at health, so a pre-transfer
# gate reds timing-vacuously. THE REGISTRY LAW (the launch-4
# publish-seat root-cause, the complete-leg evidence): the fmreg
# registry is a PRIMARY-VIEW instrument -- it publishes ONCE PER RANK,
# at the connector's own VLLM_Detector.discover seat (the r429
# vehicle's publish rides discover), and the r396 assembly's five
# extra engines are built with EXPLICIT layouts, so their init never
# re-enters discover and their pools NEVER publish (the registry held
# the primary group's 10 pages for the WHOLE launch-3 leg while all
# six pools flowed 8224 rw=4224 + 16 rw=2112 good freezes). reg_n is
# therefore the PRIMARY group's layer count (10 on gemma; 11 on the
# qwen4 single-engine lanes), NEVER the layer sum (60), and the
# observed rows are exactly ONE derived multi-head row class (the
# primary's) -- the both-geometries proof lives in SIXENG (the
# announce: two geoms, page equality, layers sum 60) + FMCAP1 (the
# store population at both rw), never this registry. The census laws:
#   (1) the STRUCTURAL K/V-halves form strides[1] == 2 x strides[2]
#       (held on EVERY banked lane form -- the r430 mxfp8 announce
#       (7096320, 528, 264, 1), the r429 fp8 (6893568, 512, 256, 1);
#       the LIVE gemma pages: (270336, 4224, 2112, 1) sliding /
#       (270336, 2112, 1056, 1) full -- the law holds at BOTH geoms);
#   (2) the DERIVED ROW law (the launch-3 conviction, the r248 triad
#       law at the census): the registered page is the MULTI-HEAD view
#       -- every strides[1] == kvh x the slot_bytes of an announced
#       head size (the LIVE primary row: 8x528=4224 sliding, the full
#       group's 2x1056=2112 -- the view ROW == the metadata row, NEVER
#       the bare per-head slot the pre-leg authoring guessed; the set
#       derives live from the F2G record x the announced engine geoms
#       -- NEVER a pinned geometry, the D19 law);
#   (3) THE PRIMARY-VIEW COHERENCE law: ONE burst per rank [the
#       once-per-process publish -- a second burst means the registry
#       GREW, a publish-seat change this census names], the burst's
#       line count == its own reg_n [the announce prints every page --
#       a fragmented burst is a red], and reg_n + the observed row
#       class match ONE announced engine (its layer count AND its
#       derived row -- the adapter's announce and the overlay's
#       registry read are TWO instruments over ONE primary engine);
#   (4) THE ONE-ROW law: the distinct observed rows == exactly ONE
#       class (the registry is ONE engine's pools -- the full group's
#       row NEVER appears here; it lives in SIXENG + FMCAP1);
#   (5) both TP ranks must hold EXACT (Worker_TP-prefixed engine
#       processes only -- the scheduler-role announce is a known
#       extra, skipped).
# THE [fmcap1] CENSUS gates the GEMMA FOLD itself: pad rows are
# zero-filled, so a store carrying them is named at the store seat
# (zero_rows > 0 = the pad-fold defect CAUGHT; every good line must
# also be non-vacuous n > 0; the SKIP lines name their class -- the
# TRUE odd-rows class [bytes=+mod=, non-tiling gather bytes at the
# pool's own row width] stays a red, the empty=1 no-op store class
# counted + named, never a red [the launch-3 evidence: 58 skips all
# at the full group's rw=2112 while the SAME pool carried 16 clean
# n=1024 records -- and the record could not name which class it
# was, the instrument defect fixed in the overlay this round]; the
# GATE reds on BAD = skip - empty [the odd-rows class + rw_nonpos +
# ANY unclassed form -- a bare-form skip of the old overlay reds too,
# the census never partially blind over the skip population] and
# requires NGOOD >= 1 [TOT - skip - fail, the existence-only green
# gate law]; the exact multiset gate is the leg-2 upgrade over the
# banked first-leg census).
BOOTINV_PERPOOL = (
    '  # THE PER-LAYER-PAGE BOOT-INV CENSUS (the r431 overlay\'s per-page\n'
    '  # GROWTH-GUARDED [fmreg] announce, read under the PRIMARY-VIEW\n'
    '  # law -- the launch-4 publish-seat root-cause: the registry\n'
    '  # publishes ONCE PER RANK, at the connector\'s own\n'
    '  # VLLM_Detector.discover seat [the r429 vehicle\'s publish rides\n'
    '  # discover], and the r396 assembly\'s five extra engines are\n'
    '  # built with EXPLICIT layouts -- their init never re-enters\n'
    '  # discover, their pools NEVER publish, so reg_n is the PRIMARY\n'
    '  # group\'s layer count (10 live -- never the 60 layer sum); the\n'
    '  # whole launch-3 leg proves it [the registry held 10 pages\n'
    '  # FOREVER while 8224 rw=4224 + 16 rw=2112 good freezes flowed\n'
    '  # through all six pools]. The r248 triage law holds at the\n'
    '  # census: every page\'s row must carry the structural K/V-halves\n'
    '  # form + be a derived MULTI-HEAD row (kvh x the per-head slot:\n'
    '  # 8x528=4224 the live primary row -- the view ROW == the metadata\n'
    '  # row, never the bare per-head slot) -- NEVER a pinned geometry,\n'
    '  # the D19 law; the burst\'s line count must equal its own reg_n\n'
    '  # [the announce prints every page]; bursts must be exactly ONE\n'
    '  # per rank [the once-per-process publish]; reg_n + the row class\n'
    '  # must match ONE announced engine [the primary-view coherence];\n'
    '  # exactly ONE row class [the registry is one engine\'s pools])\n'
    '  docker exec $CNAME sh -c "grep -E \'\\[fmreg\\] g=[0-9]+/[0-9]+ reg_n=\' /root/serve_full.log" '
    '> "$D/fmreg_shapes.txt" 2>/dev/null || true\n'
    '  FMCAP1_TOT=$(gcount "\\[fmcap1\\] ")\n'
    '  FMCAP1_SKIP=$(gcount "\\[fmcap1\\] SKIP ")\n'
    '  FMCAP1_EMPTY=$(gcount "\\[fmcap1\\] SKIP .*empty=1")\n'
    '  FMCAP1_ODD=$(gcount "\\[fmcap1\\] SKIP .*bytes=")\n'
    '  FMCAP1_BAD=$(( ${FMCAP1_SKIP:-0} - ${FMCAP1_EMPTY:-0} ))\n'
    '  FMCAP1_NGOOD=$(( ${FMCAP1_TOT:-0} - ${FMCAP1_SKIP:-0} - ${FMCAP1_FAIL:-0} ))\n'
    '  FMCAP1_ZR=$(gcount "\\[fmcap1\\] .*zero_rows=[1-9][0-9]*")\n'
    '  FMCAP1_VAC=$(gcount "\\[fmcap1\\] nl=[0-9]* rw=[0-9]* n=0 ")\n'
    '  FMCAP1_FAIL=$(gcount "\\[fmcap1\\] CAP-FAIL")\n'
    '  BOOTPL=$(python3 - "$D/fmreg_shapes.txt" "$D/f2_record.txt" "$D/sixeng.txt" <<\'PYEOF\'\n'
    'import re\n'
    'import sys\n'
    'try:\n'
    '    fm = open(sys.argv[1], encoding="utf-8", errors="replace").read()\n'
    '    f2 = open(sys.argv[2], encoding="utf-8", errors="replace").read()\n'
    '    six = open(sys.argv[3], encoding="utf-8", errors="replace").read()\n'
    'except OSError:\n'
    '    print("bootinv_perpool class=UNREADABLE why=nofile")\n'
    '    sys.exit(0)\n'
    'slot = {int(m.group(1)): int(m.group(2))\n'
    '        for m in re.finditer(r"^f2g hs=(\\d+) slot_bytes=(\\d+)$", f2, re.M)}\n'
    'eng_by_rank = {}\n'
    'for ln in six.splitlines():\n'
    '    m = re.search(r"\\(Worker_TP(\\d+) pid=", ln)\n'
    '    if not m:\n'
    '        continue\n'
    '    e = eng_by_rank.setdefault(m.group(1), [])\n'
    '    m2 = re.search(r"LMCache multi-group attention: \\d+ groups, primary "\n'
    '                  r"g=\\d+ bs=\\d+ kvh=(\\d+) hs=(\\d+) dtype=\\S+ "\n'
    '                  r"\\((\\d+) layers\\)", ln)\n'
    '    if not m2:\n'
    '        m2 = re.search(r"LMCache attn extra engine built: g=\\d+ bs=\\d+ "\n'
    '                      r"kvh=(\\d+) hs=(\\d+) dtype=\\S+ \\((\\d+) layers\\)", ln)\n'
    '    if m2:\n'
    '        e.append((int(m2.group(1)), int(m2.group(2)), int(m2.group(3))))\n'
    'if len(eng_by_rank) == 2 and sorted(eng_by_rank["0"]) != sorted(eng_by_rank["1"]):\n'
    '    print("bootinv_perpool class=DRIFT ranks=0 ok=0 why=sixeng-rank-engines-differ "\n'
    '          "exp=NA layers_sum=NA")\n'
    '    sys.exit(0)\n'
    'eng = eng_by_rank.get("0") or (sorted(eng_by_rank.values())[0]\n'
    '                               if eng_by_rank else [])\n'
    'exp_layers = sum(e[2] for e in eng)\n'
    '# THE ROW LAW (the launch-3 conviction, the r248 triad law at the\n'
    '# census): the registered page is the MULTI-HEAD view -- strides[1]\n'
    '# is the VIEW ROW == kvh x the per-head slot (4224 = 8x528 sliding /\n'
    '# 2112 = 2x1056 full -- LIVE), NOT the bare per-head slot the\n'
    '# pre-leg authoring guessed; derived live from the F2G record x\n'
    '# the announced engine geoms, never a pinned number (the D19 law)\n'
    'exp_rw = {e[0] * slot[e[1]] for e in eng if e[1] in slot}\n'
    'ranks = {}\n'
    'for ln in fm.splitlines():\n'
    '    m = re.search(r"\\(Worker_TP(\\d+) pid=", ln)\n'
    '    if not m:\n'
    '        continue\n'
    '    rk = m.group(1)\n'
    '    g = re.search(r"\\[fmreg\\] g=(\\d+)/(\\d+) reg_n=(\\d+)", ln)\n'
    '    if not g:\n'
    '        continue\n'
    '    d = ranks.setdefault(rk, {"bursts": []})\n'
    '    if g.group(1) == "1":\n'
    '        d["bursts"].append({"reg_n": None, "bad": [], "rws": []})\n'
    '    if not d["bursts"]:\n'
    '        continue\n'
    '    b = d["bursts"][-1]\n'
    '    b["reg_n"] = int(g.group(3))\n'
    '    st = re.search(r"strides=\\(([0-9, ]+)\\)", ln)\n'
    '    if not st:\n'
    '        b["bad"].append("no-strides")\n'
    '        continue\n'
    '    s = [int(x) for x in st.group(1).split(",")]\n'
    '    if len(s) < 3:\n'
    '        b["bad"].append("short-strides")\n'
    '        continue\n'
    '    b["rws"].append(s[1])\n'
    '    if s[1] != 2 * s[2]:\n'
    '        b["bad"].append("rw!=2*inner:%d,%d" % (s[1], s[2]))\n'
    'ok = tot = 0\n'
    'why = []\n'
    'for rk in sorted(ranks):\n'
    '    d = ranks[rk]\n'
    '    tot += 1\n'
    '    nb = len(d["bursts"])\n'
    '    if nb != 1:\n'
    '        why.append("%s:bursts=%d!=1" % (rk, nb))\n'
    '        continue\n'
    '    b = d["bursts"][0]\n'
    '    if b["bad"]:\n'
    '        why.append("%s:%s" % (rk, ",".join(b["bad"][:2])))\n'
    '        continue\n'
    '    if len(b["rws"]) != b["reg_n"]:\n'
    '        why.append("%s:burst-lines=%d!=reg_n=%d" % (\n'
    '            rk, len(b["rws"]), b["reg_n"]))\n'
    '        continue\n'
    '    rows = set(b["rws"])\n'
    '    bad_rw = sorted({v for v in rows if v not in exp_rw})\n'
    '    if bad_rw:\n'
    '        why.append("%s:rw-not-derived:%s" % (rk, bad_rw[:3]))\n'
    '        continue\n'
    '    if len(rows) != 1:\n'
    '        why.append("%s:distinct-rws=%d!=1" % (rk, len(rows)))\n'
    '        continue\n'
    '    row = next(iter(rows))\n'
    '    if not any(e[2] == b["reg_n"] and e[0] * slot.get(e[1], -1) == row\n'
    '               for e in eng):\n'
    '        why.append("%s:no-engine(reg_n=%d,row=%d)" % (\n'
    '            rk, b["reg_n"], row))\n'
    '        continue\n'
    '    ok += 1\n'
    'if ok == tot == 2 and len(ranks) == 2:\n'
    '    _lb = ranks["0"]["bursts"][0]["rws"]\n'
    '    print("bootinv_perpool class=EXACT ranks=%d pages=%d rws=%s exp=%s layers_sum=%d" % (\n'
    '        len(ranks), len(_lb), sorted(set(_lb)),\n'
    '        sorted(exp_rw), exp_layers))\n'
    'else:\n'
    '    print("bootinv_perpool class=DRIFT ranks=%d ok=%d why=%s exp=%s layers_sum=%s" % (\n'
    '        len(ranks), ok, ";".join(why) or "-", sorted(exp_rw),\n'
    '        exp_layers if exp_layers else "NA"))\n'
    'PYEOF\n'
    '  )\n'
    '  printf \'%s\\n\' "$BOOTPL" | tee -a "$D/markers.txt" >/dev/null\n'
    '  BOOTPL_CLS=$(printf \'%s\\n\' "$BOOTPL" | sed -n \'s/^bootinv_perpool class=\\([A-Z]*\\) .*/\\1/p\' | head -1)\n'
    '  if [ "${BOOTPL_CLS:-UNREAD}" = "EXACT" ]; then\n'
    '    echo "R431_C_BOOTINV_OK (the per-page row law held at the post-first-store seat under '
    'the PRIMARY-VIEW law: [$BOOTPL] -- ONE burst per rank [the once-per-process publish: the '
    'registry fires at the connector\'s VLLM_Detector.discover seat, which the r396 assembly\'s '
    'extra engines never re-enter -- their pools never publish, proven live across the whole '
    'launch-3 leg], the burst\'s page count == its own reg_n [every page printed], every '
    'registered page\'s strides[1] == 2 x strides[2] [the K/V-halves law, held on every banked '
    'lane form AND the live gemma pages] and equals the MULTI-HEAD ROW kvh x slot_bytes of an '
    'announced head size [the r248 triad law: view row == metadata row -- 4224 = 8x528 the live '
    'primary row; derived live from the image\'s own mx_layout x the announced engine geoms], '
    'reg_n + the row class match ONE announced engine [the primary-view coherence: the primary '
    'group\'s own layer count x its own derived row -- two instruments, one engine], exactly ONE '
    'row class [the registry is one engine\'s pools -- the both-geometries proof lives in SIXENG '
    '+ FMCAP1, never this registry], both ranks EXACT)"\n'
    '  else\n'
    '    echo "R431_C_BOOTINV: FAIL ([$BOOTPL] -- read $D/fmreg_shapes.txt + $D/sixeng.txt + '
    '$D/f2_record.txt; a page row that is not the 2x-inner form or not a derived multi-head row, '
    'a rank whose burst count != 1 [the once-per-process publish broke -- a second burst means '
    'the registry GREW, a publish-seat change], a burst whose line count != its own reg_n [a '
    'fragmented announce], a reg_n + row class matching NO announced engine [the primary-view '
    'coherence broke -- reg_n=60 at row 4224 is the layer-sum drift this census exists to '
    'name], or two row classes [the registry is ONE engine\'s pools -- the full group\'s row '
    'never publishes here] = the per-page row divergence, the seat this census exists to name)"\n'
    '    GATE_FAIL=$((GATE_FAIL+1))\n'
    '  fi\n'
    '  echo "fmcap1_census tot=$FMCAP1_TOT skip=$FMCAP1_SKIP empty=$FMCAP1_EMPTY '
    'odd=$FMCAP1_ODD bad=$FMCAP1_BAD ngood=$FMCAP1_NGOOD zero_rows_hit=$FMCAP1_ZR '
    'vacuous=$FMCAP1_VAC fail=$FMCAP1_FAIL" | tee -a "$D/markers.txt" >/dev/null\n'
    '  if [ "${FMCAP1_TOT:-0}" -ge 1 ] && [ "${FMCAP1_NGOOD:-0}" -ge 1 ] && [ "${FMCAP1_BAD:-1}" = "0" ] '
    '&& [ "${FMCAP1_ZR:-1}" = "0" ] && [ "${FMCAP1_VAC:-1}" = "0" ] && [ "${FMCAP1_FAIL:-1}" = "0" ]; then\n'
    '    echo "R431_C_FMCAP1_OK (the GEMMA FOLD gate: x$FMCAP1_TOT per-group store-event records '
    '(x$FMCAP1_NGOOD good), every good one zero_rows=0 [NO PAD ROW leaked into a store -- the '
    'heterogeneous-align fold\'s own discriminator; pad rows are zero-filled, a store that gathered an '
    'unwritten slot is caught HERE at the store seat], every good one non-vacuous n>0, zero capture '
    'failures; the skip population named BY CLASS [the launch-3 conviction: the bare odd_rows label '
    'could not name WHICH class a skip was -- the live record: 58 skips all rw=2112 over the same '
    'full-attention pool that stored cleanly 16 times]: empty=$FMCAP1_EMPTY no-op store events [the '
    'freeze returned no non-empty block -- benign, counted, NEVER a red], bad=$FMCAP1_BAD the red '
    'class count [odd_rows gathers + rw_nonpos + any unclassed form -- pinned 0: every skip must be '
    'the named empty class])"\n'
    '  else\n'
    '    echo "R431_C_FMCAP1: FAIL (tot=$FMCAP1_TOT skip=$FMCAP1_SKIP empty=$FMCAP1_EMPTY '
    'odd=$FMCAP1_ODD bad=$FMCAP1_BAD ngood=$FMCAP1_NGOOD zero_rows_hit=$FMCAP1_ZR '
    'vacuous=$FMCAP1_VAC fail=$FMCAP1_FAIL -- a store event carried ZERO rows [the align\'s padding '
    'leaked into the store -- the fold defect CAUGHT at the store seat], a skip outside the named '
    'empty class [odd=$FMCAP1_ODD true odd-rows gathers, rw_nonpos, or an unclassed form -- read its '
    'bytes=/mod= record], zero good records [ngood=0: every store event skipped -- the '
    'existence-only green gate law], a vacuous record, or a capture failure; read the [fmcap1] lines '
    'in the engine log)"\n'
    '    GATE_FAIL=$((GATE_FAIL+1))\n'
    '  fi\n'
    '  BOOTPL_CLS=$(printf \'%s\\n\' "$BOOTPL" | sed -n \'s/^bootinv_perpool class=\\([A-Z]*\\).*/\\1/p\' | head -1)\n'
    '  BOOTPL_PAGES=$(printf \'%s\\n\' "$BOOTPL" | sed -n \'s/.*pages=\\([0-9]*\\).*/\\1/p\' | head -1)\n'
    '  echo "bootinv_census perpool_cls=${BOOTPL_CLS:-UNREAD} pages=${BOOTPL_PAGES:-NA}'
    ' fmcap1_tot=$FMCAP1_TOT fmcap1_skip=$FMCAP1_SKIP fmcap1_empty=$FMCAP1_EMPTY '
    'fmcap1_bad=$FMCAP1_BAD seat=post-first-store" | tee -a "$D/markers.txt" >/dev/null\n'
    '  # THE CALLER-COHERENT REGISTRY (the launch-4 LOAD-PATH root cause: the\n'
    '  # SHARED-POOL REGISTRY COLLISION -- the ten pool buffers are SHARED by\n'
    '  # all six attention groups, two geometries over the same physical pages,\n'
    '  # and the r418 registry keys by data_ptr ALONE, a last-writer-wins table\n'
    '  # across competing geometries; the r431 wrap-scope re-publish holds the\n'
    '  # CALLING engine\'s own views at its own ptrs for the whole call. The\n'
    '  # [r431side] line is the fix\'s own once-per-geometry live proof; the\n'
    '  # [r431seat] line is the WRAP-SEAT re-bind\'s own proof -- the launch-5\n'
    '  # seat law: the base overlay\'s exec-time install binds the BASE wrap\n'
    '  # onto the instance seat BEFORE the r431 tail execs, so the rebind\n'
    '  # alone never reached the connector\'s call)\n'
    '  # THE RE-SITE LAW (the launch-6 conviction): the gate\'s first\n'
    '  # seat was post-HEALTH, PRE-first-transfer -- launch 6 proved the\n'
    '  # fix LIVE (coerced=4 + zero r418 refusals within three minutes\n'
    '  # of health) while the gate at health+34s reded coerced=0\n'
    '  # timing-vacuously: the coerce lines fire at the FIRST TRANSFERS,\n'
    '  # which happen at the first stores, never at health -- the r430\n'
    '  # BOOTINV re-site precedent applied: the gate rides THIS block,\n'
    '  # at the post-first-store seat, where the first transfers have\n'
    '  # already coerced)\n'
    '  R431_SIDE_C=$(gcount "\\[r431side\\] coerced")\n'
    '  R431_SIDE_TOT=$(gcount "\\[r431side\\]")\n'
    '  if [ "${R431_SIDE_C:-0}" -ge 1 ] && [ "${R431_SIDE_TOT:-0}" = "${R431_SIDE_C:-0}" ]; then\n'
    '    echo "R431_C_SIDE_OK (the caller-coherent re-publish fired live x$R431_SIDE_C -- the shared-pool '
    'registry collision repaired at the transfer wrap seat: every transfer finds the CALLING engine\'s '
    'own geometry at its own ptrs [the '
    'launch-4 conviction: the 124 g5 refusals, the consistency-law drops, ZERO complete KV, the whole zero-load family '
    '-- CHURNLOAD / CHUNKLOAD / EXTHR / TAG_OPS / TAG_CAPS / RTMISS / FM3 -- red on ONE defect])"\n'
    '  else\n'
    '    echo "R431_C_SIDE: FAIL (coerced=${R431_SIDE_C:-0} total=${R431_SIDE_TOT:-0} -- the re-publish never fired '
    '[the side table empty: a publish never reached the r431 wrapper -- read the [fmwrap] + [fmreg] seats] or the '
    'WRAP never reached the live call seat [the launch-5 seat law: the base overlay\'s own exec-time install binds '
    'the BASE wrap onto the instance seat -- read the [r431seat] lines; their absence means the deferred path '
    'failed too] or an unclassed [r431side] form printed [read the [r431side] lines in the engine log])"\n'
    '    GATE_FAIL=$((GATE_FAIL+1))\n'
    '  fi\n'
)

# ---- THE GEMMA CHUNK BLOCKS (the structural first-leg form) ----
# The r430 chunk machinery is BANKED-QWEN4 evidence end to end: plan()
# with P=1152 (the mamba tokens-per-page -- the adapter's hybrid chunk
# FORCE, :2458, a mamba-tier seat that NEVER FIRES on gemma: the model
# has no idx/mamba tier), the ILK interlock census, the KS load k-set,
# the B=8192 span, the idx/attn/mam bytes-per-token tier thresholds
# (gemma's per-token magnitude ~465 KB lands every store in the mam
# band). The D19 law + the improvement-convergence law: the FIRST gemma
# leg gates STRUCTURALLY (the laws that hold on ANY lane), banks the
# actual shapes, and the exact plan gate is the leg-2 upgrade.
# CHUNK=1024: the serve build's own LMCACHE_CHUNK_SIZE (pinned with the
# SERVE_MD5 of the delta's output build; the r429 chain). The r396
# chunk LCM law holds by construction: 1024 % 64 == 0 and 1024 % 128
# == 0 -- every block size the heterogeneous align can produce from
# the base 64 (the sliding page 64x8x528 = 270,336 B -- the LIVE
# per-rank announce, corrected by the launch-2 conviction 2026-12-17:
# the pre-leg paper form 16x16x528 = 135,168 B read spec kvh pre-TP
# with a bs-16 base guess; the full group bumps to bs 128 at kvh 2
# for the same page -- the bump outcome derives at boot, the announce
# lines carry it, the census above cross-checks it).
# THE STRUCTURAL LAWS:
#   (1) every stored object is a WHOLE CHUNK (N % CHUNK == 0 -- the
#       chunked-prefix design stores only at chunk boundaries; every
#       banked qwen4 shape is all-1152-multiples, the same machinery);
#   (2) TP LOCKSTEP (the two workers' stored multisets are EQUAL);
#   (3) NON-VACUOUS (the pass-1 window holds >= 1 store per worker);
#   (4) the pre-window is EMPTY or all-chunk-multiples (the lagged-span
#       class; NEVER a pinned multiset -- the ILK is qwen4 evidence);
#   (5) conservation: pre_stored + win_stored == the gcount (s1eq);
#   (6) the load events: attn a whole number of chunks, idx == 0 (the
#       absent-class asserted as the ZERO it must be -- a nonzero idx
#       on a model with no compressed tier is a defect), the k-set
#       DERIVED and banked (the leg-2 pin).
CHUNK_READ_GEMMA = (
    'chunk_read() {  # chunk_read <tag>=<kind>:<path>[:<rec>] | load:<path> -- ONE window census\n'
    '  # THE GEMMA STRUCTURAL READER (the r431 first-leg form: the qwen4\n'
    '  # plan/ILK/KS pins are BANKED LANE evidence, never re-pinned here;\n'
    '  # the laws: whole-chunk stores, TP lockstep, non-vacuous, the\n'
    '  # load attn chunk-aligned with idx == 0 -- the absent-class ZERO).\n'
    '  # THE CENSUS-FIELD LAW (the launch-6 SIGNATURE conviction): the\n'
    '  # per-pass census ALSO emits fm3= + fm2= [the window\'s own\n'
    '  # [fm3]/[fm2] serve-log lines] -- the two-reader law:\n'
    '  # loads= is the CHUNK reader, fm3= the SERVE-LOG reader, and the\n'
    '  # battery sig law needs BOTH (natives loads=0 fm3=0; loaded\n'
    '  # loads>=1 fm3>=1). The launch-6 leg emitted loads= but never\n'
    '  # fm3=, so every battery_sig line read fm3=NA and ALL 42 passes\n'
    '  # reded sig=BAD on the NA field while the chunk census proved the\n'
    '  # loaded passes loaded -- ONE missing census field, one whole red\n'
    '  # family.\n'
    '  python3 - "$@" <<\'PYEOF\'\n'
    'import collections\n'
    'import re\n'
    'import sys\n'
    '\n'
    'ANSI = re.compile(r"\\x1b\\[[0-9;]*m")\n'
    'RX = re.compile(r"\\(Worker_TP(\\d) pid=\\d+\\).*?(\\d\\d:\\d\\d:\\d\\d),(\\d+)\\] LMCache INFO.*"\n'
    '                r"Stored (\\d+) out of total (\\d+) tokens. size: ([\\d.]+) GB")\n'
    'LOAD = re.compile(r"LMCache load event: req=\\S+ attn=(\\d+) idx=(\\d+)")\n'
    'CHUNK = 1024  # the serve build\'s own LMCACHE_CHUNK_SIZE (pinned with\n'
    '              # the SERVE_MD5; the mamba FORCE seat never fires here)\n'
    '\n'
    '\n'
    'def read(path):\n'
    '    with open(path, encoding="utf-8", errors="replace") as fh:\n'
    '        return fh.read().split("\\n")\n'
    '\n'
    '\n'
    'def main():\n'
    '    a0 = sys.argv[1]\n'
    '    lines = read(a0[a0.index(":") + 1:].split(":")[0])\n'
    '    st = collections.defaultdict(collections.Counter)\n'
    '    loads = loadbad = 0\n'
    '    ks = set()\n'
    '    for l in lines:\n'
    '        s = ANSI.sub("", l)\n'
    '        m = RX.search(s)\n'
    '        if m:\n'
    '            st[int(m.group(1))][int(m.group(4))] += 1\n'
    '        if "LMCache load event: req=" in s:\n'
    '            loads += 1\n'
    '            lm = LOAD.search(s)\n'
    '            if lm and int(lm.group(1)) % CHUNK == 0 and int(lm.group(2)) == 0 \\\n'
    '                    and int(lm.group(1)) >= CHUNK:\n'
    '                ks.add(int(lm.group(1)) // CHUNK)\n'
    '            else:\n'
    '                loadbad += 1\n'
    '    stored = sum(sum(c.values()) for c in st.values())\n'
    '    ks_s = "-" if not ks else ",".join(str(k) for k in sorted(ks))\n'
    '    if a0.startswith("load:"):\n'
    '        cls = "EMPTY" if loads == 0 else ("UNREADABLE" if loadbad == loads\n'
    '              else ("EXACT" if loadbad == 0 else "DRIFT"))\n'
    '        print("chunk_load loads=%d ks=%s loadbad=%d cls=%s chunk=%d" % (\n'
    '            loads, ks_s, loadbad, cls, CHUNK))\n'
    '        return\n'
    '    tag = a0.split("=", 1)[0]\n'
    '    kind = a0.split("=", 1)[1].split(":", 1)[0]\n'
    '    w0 = dict(sorted(st.get(0, {}).items()))\n'
    '    w1 = dict(sorted(st.get(1, {}).items()))\n'
    '    fm3n = sum(1 for l in lines if "[fm3]" in l)\n'
    '    fm2n = sum(1 for l in lines if "[fm2]" in l)\n'
    '    print("chunk_census %s stored=%d loads=%d loadk=%s loadbad=%d "\n'
    '          "fm3=%d fm2=%d chunk=%d w0=%s w1=%s" % (\n'
    '              tag, stored, loads, ks_s, loadbad, fm3n, fm2n, CHUNK,\n'
    '              ",".join("%d:%d" % kv for kv in w0.items()) or "-",\n'
    '              ",".join("%d:%d" % kv for kv in w1.items()) or "-"))\n'
    '    nonmul = {w: sorted(n for n in c if n % CHUNK != 0)\n'
    '              for w, c in ((0, st.get(0, {})), (1, st.get(1, {})))}\n'
    '    nonmul = {w: v for w, v in nonmul.items() if v}\n'
    '    if stored == 0:\n'
    '        cls = "EMPTY"\n'
    '        why = "-"\n'
    '    elif nonmul:\n'
    '        cls = "DRIFT"\n'
    '        why = "nonmul=%s" % ";".join("%d:%s" % (w, v[:3])\n'
    '                                     for w, v in sorted(nonmul.items()))\n'
    '    elif kind != "pre" and (not w0 or not w1):\n'
    '        cls = "DRIFT"\n'
    '        why = "worker-absent w0=%d w1=%d" % (len(w0), len(w1))\n'
    '    elif w0 != w1:\n'
    '        cls = "DRIFT"\n'
    '        why = "tp-split"\n'
    '    else:\n'
    '        cls = "EXACT"\n'
    '        why = "-"\n'
    '    print("chunk_class %s %s chunk=%d why=%s" % (tag, cls, CHUNK, why))\n'
    '\n'
    '\n'
    'main()\n'
    'PYEOF\n'
    '}\n'
)

CHUNK_GATE_GEMMA = (
    'chunk_gate() {  # chunk_gate <s1> <e1> <stores1> <rec> -- the pass-1 window, the STRUCTURAL form\n'
    '  # THE PASS-1 WINDOW GATE (the r431 structural first-leg form): the\n'
    '  # window\'s stores are ALL whole 1024-chunks, the two workers hold\n'
    '  # EQUAL multisets (TP lockstep), the window is non-vacuous per worker;\n'
    '  # the pre-window is EMPTY or the same whole-chunk class (the lagged\n'
    '  # spans -- NEVER a pinned multiset, the ILK is qwen4 banked evidence);\n'
    '  # and the three store counts sum to the gcount the flow already read\n'
    '  # (s1eq). $4 (the probe json) is carried for the call-form law, unused\n'
    '  # by the structural reader; the exact plan gate is the leg-2 upgrade.\n'
    '  local pw ww cls pre s1eq\n'
    '  mkdir -p "$D/chunkwin"\n'
    '  docker exec $CNAME sed -n "1,${1}p" /root/serve_full.log > "$D/chunkwin/pre.log" 2>/dev/null || true\n'
    '  docker exec $CNAME sed -n "$(($1 + 1)),${2}p" /root/serve_full.log > "$D/chunkwin/win.log" 2>/dev/null || true\n'
    '  chunk_read "PRE=pre:$D/chunkwin/pre.log" > "$D/chunkwin/pre.txt" 2>&1 || true\n'
    '  chunk_read "P1WIN=plan:$D/chunkwin/win.log:$4" > "$D/chunkwin/win.txt" 2>&1 || true\n'
    '  cat "$D/chunkwin/pre.txt" "$D/chunkwin/win.txt" | tee -a "$D/markers.txt"\n'
    '  cls=$(sed -n \'s/^chunk_class P1WIN \\([A-Z]*\\) .*/\\1/p\' "$D/chunkwin/win.txt" 2>/dev/null | head -1)\n'
    '  pre=$(sed -n \'s/^chunk_class PRE \\([A-Z]*\\) .*/\\1/p\' "$D/chunkwin/pre.txt" 2>/dev/null | head -1)\n'
    '  pw=$(sed -n \'s/^chunk_census PRE stored=\\([0-9]*\\) .*/\\1/p\' "$D/chunkwin/pre.txt" 2>/dev/null | head -1)\n'
    '  ww=$(sed -n \'s/^chunk_census P1WIN stored=\\([0-9]*\\) .*/\\1/p\' "$D/chunkwin/win.txt" 2>/dev/null '
    '| head -1)\n'
    '  CP_PRE=${pre:-UNREAD}\n'
    '  CP_CLS=${cls:-UNREAD}\n'
    '  s1eq=NA\n'
    '  if [ -n "$pw" ] && [ -n "$ww" ]; then\n'
    '    if [ "$((pw + ww))" = "$3" ]; then s1eq=1; else s1eq=0; fi\n'
    '  fi\n'
    '  echo "chunk_gate pre=$CP_PRE win=$CP_CLS pre_stored=${pw:-NA} win_stored=${ww:-NA} stores1=$3 s1eq=$s1eq" '
    '| tee -a "$D/markers.txt"\n'
    '  if [ "$CP_CLS" = "EXACT" ] && [ "$s1eq" = "1" ] \\\n'
    '     && { [ "$CP_PRE" = "EMPTY" ] || [ "$CP_PRE" = "EXACT" ]; }; then\n'
    '    echo "R431_A_P1WINDOW_OK (pre=$CP_PRE win=EXACT s1eq=1: the pass-1 window\'s stores are ALL whole 1024-B '
    'chunks [the chunked-prefix boundary law, the same machinery as every banked qwen4 shape], the two workers hold '
    'EQUAL multisets [TP lockstep], non-vacuous per worker -- the STRUCTURAL first-leg form; the window\'s exact '
    'multiset is BANKED by this leg for the leg-2 exact-plan gate [the improvement-convergence law])"\n'
    '  else\n'
    '    echo "R431_A_P1WINDOW: FAIL (pre=$CP_PRE win=$CP_CLS s1eq=$s1eq -- the structural laws: whole-chunk '
    'stores / TP lockstep / non-vacuous per worker / pre EMPTY or whole-chunk / conservation; the chunk_class line '
    'names the why [nonmul = a stored object off the 1024 boundary; tp-split = the workers diverged; worker-absent = '
    'a worker stored nothing in the window]; read $D/chunkwin/win.txt)"\n'
    '    GATE_FAIL=$((GATE_FAIL+1))\n'
    '  fi\n'
    '}\n'
)

CHUNK_LOAD_GEMMA = (
    'chunk_load_term() {  # the load term over the pass-2 load capture -- the STRUCTURAL form\n'
    '  chunk_read "load:$D/load_event_lines.txt" > "$D/chunk_load.txt" 2>&1 || true\n'
    '  cat "$D/chunk_load.txt" | tee -a "$D/markers.txt"\n'
    '  CL_CLS=$(sed -n \'s/^chunk_load .*cls=\\([A-Z]*\\) .*/\\1/p\' "$D/chunk_load.txt" 2>/dev/null | head -1)\n'
    '  CL_KS=$(sed -n \'s/^chunk_load .*ks=\\([0-9,-]*\\) .*/\\1/p\' "$D/chunk_load.txt" 2>/dev/null | head -1)\n'
    '  # THE RE-SITE LAW (the launch-6 reader-timing conviction, told in\n'
    '  # this function\'s own bytes): the mid-leg call seats read the\n'
    '  # churn-window load capture -- the loads fire in the WARM phase +\n'
    '  # the battery (the launch-6 two-reader proof: the first load event\n'
    '  # fired 17:40:42Z, AFTER the census seats read), so a GATE here\n'
    '  # reds timing-vacuously. The mid-leg calls stay the COVARIATE\n'
    '  # census (chunk_load.txt banked + CL_CLS/CL_KS recorded); THE\n'
    '  # GATE re-seats POST-BATTERY in the LOADFAM block over the\n'
    '  # full-corpus capture [chunk_load_all.txt].\n'
    '  echo "R431_A_CHUNKLOAD_COV (RECORDED mid-leg covariate, never gated -- cls=${CL_CLS:-UNREAD} ks=${CL_KS:-NA}'
    ' over the churn-window capture; THE GATE RE-SEATED POST-BATTERY at the LOADFAM block [the launch-6 RE-SITE LAW:'
    ' the loads fire in the warm phase + the battery])"\n'
    '}\n'
)


# ---- THE POST-BATTERY LOADFAM BLOCK (the launch-6 RE-SITE round: the
# load-family gates CUT from the pre-battery census seats + RE-SEATED
# POST-BATTERY, over the HOST-SIDE full corpus [serveC_afterbat.log,
# docker-cp'd by bat_census BEFORE the container teardown] -- the r430
# BOOTINV re-site precedent applied at the battery tail; the mid-leg
# seats keep their captures as the covariate record; the canonical
# variables are re-derived here so the verdict reads the post-battery
# truth; the block splices into the runner at the TAG_END seat through
# gen_splice's _rep1 insertion) ----
LOADFAM_GEMMA = (
    '# ---- THE POST-BATTERY LOADFAM BLOCK (the launch-6 RE-SITE LAW) ----\n'
    '# THE CONVICTION (read from the launch-6 two-reader proof): the loads\n'
    '# fire in the WARM phase + the battery -- the first "LMCache load\n'
    '# event" line fired 17:40:42Z, AFTER the mid-leg census seats read\n'
    '# (~17:39Z), so every load-family gate at the churn census seat red\n'
    '# timing-vacuously (launch 6: CHURNLOAD / CHUNKLOAD / FM2 / FM3 /\n'
    '# RTMISS / RTLINE / EXTHR red on reads that ran before their evidence\n'
    '# existed -- the full log held fm3=3360, load events, kvhit=142 + a\n'
    '# NON-ZERO external hit rate the seats could never see). THE RE-SITE\n'
    '# (the r430 BOOTINV precedent, applied at the battery tail): the full\n'
    '# corpus is already HOST-SIDE -- bat_census copied /root/serve_full.log\n'
    '# to serveC_afterbat.log BEFORE the container teardown -- so the\n'
    '# re-seated readers are plain host greps over the FULL log, and a FAIL\n'
    '# here means the load path is truly dead or an unclassed form, NEVER a\n'
    '# timing artifact. The mid-leg seats keep their captures + counts as\n'
    '# the COVARIATE record (the cellC_record + the fm_census / rt_census /\n'
    '# chunk_load echoes banked them); the canonical variables are\n'
    '# RE-DERIVED here so the verdict reads the post-battery truth.\n'
    '# THE RTLINE LAW (the one seat that cannot re-site): the armed-window\n'
    '# lineage is a CHURN-POPULATION instrument -- its bound/arm files\n'
    "# describe the churn's own pass-1 window and the battery's stores are\n"
    '# DISARMED (rt_p1.on came off after churn pass 1, so every battery-era\n'
    '# store prints p1=0 and a full-corpus lineage read would false-red\n'
    '# FOREIGN by construction) -- the gate retired WITH its seat, the\n'
    '# mid-leg rt_lineage line stays the recorded covariate, and the\n'
    "# battery-side lineage protection is the kvtag CAPS ladder's own\n"
    "# (judged>=1 + rt=1, the byte round trip over the battery's gets).\n"
    '# THE FM LAWS (the launch-6 class-2 re-tell): FM2 reds only on an\n'
    '# eqbad AFTER the first [fm3] line (THE CONFINEMENT LAW -- the\n'
    "# pre-load probe-verify collision population [the r420 probe's\n"
    '# ptr-keyed readback walk + its churn-raced FROZEN snapshot on the\n'
    "# two-geometry shared arena] is named + counted, never a red); FM3's\n"
    '# probe-verify disagreements (eqbad3) never red on their own (THE\n'
    '# ARBITRATION LAW -- the content family arbitrates: a loadbad>0 or a\n'
    '# chunk class off EXACT reds, the noisy secondary instrument never\n'
    '# does) ----\n'
    'hcount() {  # hcount <BRE needle> -> the FULL-CORPUS line count (host-side)\n'
    '  local c\n'
    '  c=$(grep -c "$1" "$D/serveC_afterbat.log" 2>/dev/null)\n'
    '  echo "${c:-0}" | head -1\n'
    '}\n'
    'if [ ! -f "$D/serveC_afterbat.log" ]; then\n'
    '  echo "R431_C_LOADFAM: FAIL (serveC_afterbat.log ABSENT -- bat_census never copied the full corpus host-side and'
    ' the container is gone; the re-seated load-family gates cannot read their corpus: re-leg)";'
    ' GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'grep -n "LMCache load event: req=" "$D/serveC_afterbat.log" > "$D/load_event_lines_all.txt" 2>/dev/null || true\n'
    'LOADS2_ALL=$(wc -l < "$D/load_event_lines_all.txt" 2>/dev/null || true)\n'
    'echo "loadfam_census loads=$LOADS2_ALL (the FULL-CORPUS load count at the post-battery seat -- the loads fire in'
    ' the warm phase + the battery, so THIS is the seat where the load family\'s evidence exists)" | tee -a'
    ' "$D/markers.txt"\n'
    '[ "${LOADS2_ALL:-0}" -ge 1 ] \\\n'
    '  && echo "R431_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2_ALL over the FULL corpus at the re-seated post-battery'
    ' seat -- the load path\'s non-vacuity proof: the retrieval fired through the whole leg [churn + warm + battery]'
    ' AND the workers SURVIVED it [the r394e death site passed]; the churn-window covariate read stays banked in the'
    ' cellC_record)" \\\n'
    '  || { echo "R431_A_CHURNLOAD: FAIL (the load NEVER fired across the whole leg at the post-battery seat -- read'
    ' $D/load_event_lines_all.txt + the [fm3] lines in $D/serveC_afterbat.log; the external path is broken end to'
    ' end)"; GATE_FAIL=$((GATE_FAIL+1)); }\n'
    'MISM_ALL=$(sed \'s/.*attn=\\([0-9][0-9]*\\) idx=\\([0-9][0-9]*\\).*/\\1 \\2/\' "$D/load_event_lines_all.txt"'
    ' 2>/dev/null | awk \'$1 != $2\' | wc -l)\n'
    '[ "${MISM_ALL:-0}" = "0" ] \\\n'
    '  && echo "R431_A_LOADEQ_OK (every fired load event over the full corpus'
    ' carries idx == attn -- the lockstep store/retrieve invariant held)" \\\n'
    '  || { echo "R431_A_LOADEQ: FAIL ($MISM_ALL mismatched load-event lines'
    ' over the full corpus)"; GATE_FAIL=$((GATE_FAIL+1)); }\n'
    'chunk_read "load:$D/load_event_lines_all.txt" > "$D/chunk_load_all.txt" 2>&1 || true\n'
    'cat "$D/chunk_load_all.txt" | tee -a "$D/markers.txt"\n'
    'CL_LOADS_ALL=$(sed -n \'s/^chunk_load loads=\\([0-9]*\\) .*/\\1/p\''
    ' "$D/chunk_load_all.txt" 2>/dev/null | head -1)\n'
    'CL_KS_ALL=$(sed -n \'s/^chunk_load .*ks=\\([0-9,-]*\\) .*/\\1/p\' "$D/chunk_load_all.txt" 2>/dev/null | head -1)\n'
    'CL_LB_ALL=$(sed -n \'s/^chunk_load .*loadbad=\\([0-9]*\\) .*/\\1/p\' "$D/chunk_load_all.txt" 2>/dev/null | head'
    ' -1)\n'
    'CL_CLS_ALL=$(sed -n \'s/^chunk_load .*cls=\\([A-Z]*\\) .*/\\1/p\' "$D/chunk_load_all.txt" 2>/dev/null | head -1)\n'
    '[ "${CL_CLS_ALL:-UNREAD}" = "EXACT" ] \\\n'
    '  && echo "R431_A_CHUNKLOAD_OK (the FULL-CORPUS load term EXACT: loads=$CL_LOADS_ALL ks=$CL_KS_ALL'
    ' loadbad=$CL_LB_ALL -- every load event on the 1024-B chunk boundary with idx=0, the absent-class ZERO asserted at'
    ' the load seat)" \\\n'
    '  || { echo "R431_A_CHUNKLOAD: FAIL (the full-corpus load term off the chunk boundary -- cls=$CL_CLS_ALL'
    ' loads=$CL_LOADS_ALL ks=$CL_KS_ALL loadbad=$CL_LB_ALL; read $D/chunk_load_all.txt)"; GATE_FAIL=$((GATE_FAIL+1));'
    ' }\n'
    'FM2_TOT_ALL=$(hcount "\\[fm2\\]")\n'
    'FM2_SEAM_ALL=$(hcount "\\[fm2\\] D2H layers=[0-9]*/[0-9]* views=[0-9]*/[0-9]* n=[0-9]* form=ptrs'
    ' readback=reg=[0-9]*/[0-9]* slice=[0-9]*/[0-9]* frozen=[0-9]*/[0-9]* nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]* fails=")\n'
    'FM2_NZN_ALL=$(hcount "\\[fm2\\] D2H .*nz=1 blk=")\n'
    'FM2_NULL_ALL=$(hcount "\\[fm2\\].*blk=0-[0-9]*of")\n'
    'FM3_TOT_ALL=$(hcount "\\[fm3\\]")\n'
    'FM3_NZN_ALL=$(hcount "\\[fm3\\] H2D .*nz=1 blk=")\n'
    'FM3_NULL_ALL=$(hcount "\\[fm3\\].*blk=0-[0-9]*of")\n'
    'FMCAPN_ALL=$(hcount "\\[fmcap\\]")\n'
    'grep -E "\\[(fm2|fm3)\\]" "$D/serveC_afterbat.log" > "$D/fm_eq_lines_all.txt" 2>/dev/null || true\n'
    'FMCENSUS_ALL=$(python3 - "$D/fm_eq_lines_all.txt" <<\'PYEOF\'\n'
    'import re\n'
    'import sys\n'
    'try:\n'
    '    lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()\n'
    'except OSError:\n'
    '    print("fm_eq_census_all class=UNREADABLE why=nofile")\n'
    '    sys.exit(0)\n'
    'F2 = re.compile(r"\\[fm2\\] D2H layers=(\\d+)/(\\d+) views=(\\d+)/(\\d+) n=(\\d+) "\n'
    '                r"form=ptrs readback=reg=(\\d+)/(\\d+) slice=(\\d+)/(\\d+) "\n'
    '                r"frozen=(\\d+)/(\\d+) nz=(\\d+) blk=(\\d+)-(\\d+)of(\\d+) "\n'
    '                r"fails=(.*)$")\n'
    'F3 = re.compile(r"\\[fm3\\] H2D layers=(\\d+)/(\\d+) views=(\\d+)/(\\d+) n=(\\d+) "\n'
    '                r"form=ptrs readback=reg=(\\d+)/(\\d+) slice=(\\d+)/(\\d+) "\n'
    '                r"frozen=(\\d+)/(\\d+) nz=(\\d+) blk=(\\d+)-(\\d+)of(\\d+) "\n'
    '                r"fails=(.*)$")\n'
    'FIRST_FM3 = None\n'
    'for i, ln in enumerate(lines):\n'
    '    if "[fm3]" in ln:\n'
    '        FIRST_FM3 = i\n'
    '        break\n'
    'def census(pat, frozen_law, fm2):\n'
    '    tot = clean = n3b = nz = null = eqbad = eqbad2 = 0\n'
    '    nls = set()\n'
    '    for i, ln in enumerate(lines):\n'
    '        m = pat.search(ln)\n'
    '        if not m:\n'
    '            continue\n'
    '        tot += 1\n'
    '        gg = m.groups()\n'
    '        nums = [int(x) for x in gg[:-1]]\n'
    '        fails = gg[-1]\n'
    '        nls.add(nums[0])\n'
    '        eq = (nums[0] == nums[1] and nums[2] == nums[3]\n'
    '              and nums[5] == nums[6] and nums[7] == nums[8])\n'
    '        if frozen_law == "eq":\n'
    '            eq = eq and nums[9] == nums[10] and nums[9] == nums[0]\n'
    '        else:\n'
    '            eq = eq and nums[9] == 0 and nums[10] == 0\n'
    '        if eq and not (nums[0] == nums[2] == nums[5] == nums[7]):\n'
    '            eq = False\n'
    '        if not eq:\n'
    '            eqbad += 1\n'
    '            if fm2 and FIRST_FM3 is not None and i > FIRST_FM3:\n'
    '                eqbad2 += 1\n'
    '            continue\n'
    '        if nums[11] >= 1:\n'
    '            nz += 1\n'
    '        if nums[12] == 0:\n'
    '            null += 1\n'
    '        if fails == "[]":\n'
    '            clean += 1\n'
    '        else:\n'
    '            n3b += 1\n'
    '    return tot, clean, n3b, nz, null, eqbad, eqbad2, sorted(nls)\n'
    't2 = census(F2, "eq", True)\n'
    't3 = census(F3, "zero", False)\n'
    'print("fm_eq_census_all fm2=%d clean=%d n3b=%d nz=%d null=%d eqbad=%d eqbad2=%d "\n'
    '      "fm3=%d clean3=%d nz3=%d null3=%d eqbad3=%d nls=%s boundary=%s" % (\n'
    '          t2[0], t2[1], t2[2], t2[3], t2[4], t2[5], t2[6],\n'
    '          t3[0], t3[1], t3[3], t3[4], t3[5],\n'
    '          sorted(set(t2[7]) | set(t3[7])),\n'
    '          FIRST_FM3 if FIRST_FM3 is not None else "NA"))\n'
    'PYEOF\n'
    ')\n'
    'printf \'%s\\n\' "$FMCENSUS_ALL" | tee "$D/fm_eq_census_all.txt" | tee -a "$D/markers.txt" >/dev/null\n'
    'FM2Q_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/^fm_eq_census_all fm2=\\([0-9]*\\) .*/\\1/p\' | head'
    ' -1)\n'
    'FM2_CLN_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/^fm_eq_census_all fm2=[0-9]*'
    ' clean=\\([0-9]*\\).*/\\1/p\' | head -1)\n'
    'FM2_N3B_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/^fm_eq_census_all fm2=[0-9]* clean=[0-9]*'
    ' n3b=\\([0-9]*\\).*/\\1/p\' | head -1)\n'
    'FM2_EQBAD_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/^fm_eq_census_all .*eqbad=\\([0-9]*\\)'
    ' eqbad2=.*/\\1/p\' | head -1)\n'
    'FM2_EQBAD2_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/^fm_eq_census_all .*eqbad2=\\([0-9]*\\)'
    ' fm3=.*/\\1/p\' | head -1)\n'
    'FM3Q_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/^fm_eq_census_all .* fm3=\\([0-9]*\\) .*/\\1/p\' | head'
    ' -1)\n'
    'FM3_CLN_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/^fm_eq_census_all .*fm3=[0-9]*'
    ' clean3=\\([0-9]*\\).*/\\1/p\' | head -1)\n'
    'FM3_EQBAD3_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/.*eqbad3=\\([0-9]*\\) nls=.*/\\1/p\' | head -1)\n'
    'FM_NLS_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n'
    ' \'s/^fm_eq_census_all .* nls=\\(.*\\) boundary=.*/\\1/p\' | head -1)\n'
    'FM_BOUNDARY_ALL=$(printf \'%s\\n\' "$FMCENSUS_ALL" | sed -n \'s/.* boundary=//p\' | head -1)\n'
    'echo "fm_census_all fm2=$FM2_TOT_ALL seam=$FM2_SEAM_ALL clean=$FM2_CLN_ALL concurrent_writer=$FM2_N3B_ALL'
    ' nz=$FM2_NZN_ALL nullblk=$FM2_NULL_ALL eqbad=$FM2_EQBAD_ALL eqbad2=$FM2_EQBAD2_ALL fm3=$FM3_TOT_ALL'
    ' clean3=$FM3_CLN_ALL nz3=$FM3_NZN_ALL nullblk3=$FM3_NULL_ALL eqbad3=$FM3_EQBAD3_ALL nls=$FM_NLS_ALL'
    ' fmcap=$FMCAPN_ALL corpus=$FM2Q_ALL/$FM3Q_ALL boundary=$FM_BOUNDARY_ALL" | tee -a "$D/markers.txt"\n'
    'FM2G=0\n'
    'if [ "${FM2_TOT_ALL:-0}" -ge 1 ] && [ "${FM2_TOT_ALL:-0}" = "${FM2_SEAM_ALL:-0}" ] \\\n'
    '&& [ "${FM2_SEAM_ALL:-0}" = "${FM2_NZN_ALL:-0}" ] && [ "${FM2_NULL_ALL:-1}" = "0" ] \\\n'
    '&& [ "${FMCAPN_ALL:-1}" = "0" ] && [ "${FM2_TOT_ALL:-0}" = "${FM2Q_ALL:-missing}" ] \\\n'
    '&& [ "$(( ${FM2_CLN_ALL:-0} + ${FM2_N3B_ALL:-0} + ${FM2_EQBAD_ALL:-0}'
    ' - ${FM2_EQBAD2_ALL:-0} ))" = "${FM2Q_ALL:-0}" ] \\\n'
    '&& [ "${FM2_CLN_ALL:-0}" -ge 1 ] && [ "${FM2_EQBAD2_ALL:-1}" = "0" ]; then\n'
    '  FM2G=1\n'
    '  echo "R431_C_FM2_OK (the STORE seam byte-true over the FULL corpus under THE CONFINEMENT LAW: x$FM2_TOT_ALL'
    ' store transfers, every one on the full route + readback form [$FM2_SEAM_ALL seam], $FM2_CLN_ALL fully clean +'
    ' $FM2_N3B_ALL concurrent-writer [frozen at nl, banked not gated], every transfer NON-VACUOUS [nz=1 x$FM2_NZN_ALL],'
    ' ZERO null-block labels [$FM2_NULL_ALL], zero capture fails [$FMCAPN_ALL], the census cross-check held'
    ' [corpus=$FM2Q_ALL == lines=$FM2_TOT_ALL] -- and the eqbad population NAMED + CONFINED: eqbad=$FM2_EQBAD_ALL'
    ' total, eqbad2=$FM2_EQBAD2_ALL AFTER the first [fm3] line [boundary=$FM_BOUNDARY_ALL] -- the pre-load population'
    ' [$(( ${FM2_EQBAD_ALL:-0} - ${FM2_EQBAD2_ALL:-0} )) lines] is the launch-6 class-2 probe-verify collision [the'
    ' r420 probe\'s ptr-keyed readback walk + its churn-raced FROZEN snapshot on the two-geometry shared arena],'
    ' counted + recorded, NEVER a red; a FAIL here means a store-line break the load era can see)"\n'
    'else\n'
    '  echo "R431_C_FM2: FAIL (lines=$FM2_TOT_ALL seam=$FM2_SEAM_ALL clean=$FM2_CLN_ALL concurrent_writer=$FM2_N3B_ALL'
    ' nz=$FM2_NZN_ALL nullblk=$FM2_NULL_ALL eqbad=$FM2_EQBAD_ALL eqbad2=$FM2_EQBAD2_ALL corpus=$FM2Q_ALL'
    ' fmcap=$FMCAPN_ALL -- read at the post-battery seat under THE CONFINEMENT LAW: nullblk>0 = a store addressed'
    ' through the null block [the wrong slot plan LIVE: cross-read the r421 walk gate]; seam<lines = a line off the'
    ' full route/readback form; corpus!=lines = the python census BLIND to lines the needles read;'
    ' clean+concurrent_writer+pre-load-eqbad != corpus = an UNCLASSIFIED line [not clean, not concurrent-writer, not'
    ' the named pre-load collision class]; nz<lines = a vacuous transfer; eqbad2>0 = a readback-count disagreement'
    ' AFTER the first [fm3] line [boundary=$FM_BOUNDARY_ALL] -- a REAL load-era store break, never the pre-load'
    ' collision class; fmcap>0 = a capture fail: read $D/fm_eq_census_all.txt + $D/fm_eq_lines_all.txt)";'
    ' GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'FM3_ARBIT=0\n'
    'if [ "${CL_LB_ALL:-1}" -ge 1 ] || [ "${CL_CLS_ALL:-UNREAD}" != "EXACT" ]; then FM3_ARBIT=1; fi\n'
    'if [ "${FM3_TOT_ALL:-0}" -ge 1 ] && [ "${FM3_TOT_ALL:-0}" = "${FM3Q_ALL:-missing}" ] \\\n'
    '&& [ "${FM3_NULL_ALL:-1}" = "0" ] && [ "${FM3_ARBIT:-0}" = "0" ]; then\n'
    '  echo "R431_C_FM3_OK (the LOAD family green over the FULL corpus under THE ARBITRATION LAW: x$FM3_TOT_ALL load'
    ' transfers, ZERO null-block labels [$FM3_NULL_ALL], the census cross-check held [corpus=$FM3Q_ALL =='
    ' lines=$FM3_TOT_ALL] -- and the CONTENT family arbitrated GREEN: the full-corpus chunk load term EXACT'
    ' [cls=$CL_CLS_ALL loadbad=$CL_LB_ALL of loads=$CL_LOADS_ALL] + the chunk-plan + battery gates\' own verdicts; the'
    ' probe-verify disagreement population eqbad3=$FM3_EQBAD3_ALL of $FM3_TOT_ALL [clean3=$FM3_CLN_ALL nz3=$FM3_NZN_ALL'
    ' recorded] is the launch-6 class-2 NOISY SECONDARY instrument on this two-geometry skin -- the r420 probe\'s own'
    ' readback walk, NEVER the load fidelity\'s primary evidence; a FAIL here means the content family broke'
    ' [cross-read R431_A_CHUNKLOAD + the R431_BAT_* gates] or a load addressed through the null block)"\n'
    'else\n'
    '  echo "R431_C_FM3: FAIL (lines=$FM3_TOT_ALL clean3=$FM3_CLN_ALL nz3=$FM3_NZN_ALL nullblk3=$FM3_NULL_ALL'
    ' eqbad3=$FM3_EQBAD3_ALL corpus=$FM3Q_ALL arbit=$FM3_ARBIT [chunk cls=$CL_CLS_ALL loadbad=$CL_LB_ALL] -- read at'
    ' the post-battery seat under THE ARBITRATION LAW: lines=0 = the loads never fired [cross-read R431_A_CHURNLOAD];'
    ' corpus!=lines = the python census BLIND to lines the needles read; nullblk3>0 = a load addressed through the null'
    ' block [the wrong slot plan LIVE]; arbit=1 = THE CONTENT FAMILY REDS [chunk cls=$CL_CLS_ALL loadbad=$CL_LB_ALL --'
    ' cross-read R431_A_CHUNKLOAD + the R431_BAT_* gates; the probe-verify eqbad3 population only CORROBORATES a'
    ' content red, never causes one]; read $D/fm_eq_census_all.txt + $D/fm_eq_lines_all.txt)";'
    ' GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'grep "\\[r424rt\\]" "$D/serveC_afterbat.log" > "$D/rt_lines_all.txt" 2>/dev/null || true\n'
    'RT_ALL_ALL=$(grep -c "" "$D/rt_lines_all.txt" 2>/dev/null || true)\n'
    'RT_STORE_ALL=$(grep -c "\\[r424rt\\] store si=" "$D/rt_lines_all.txt" 2>/dev/null || true)\n'
    'RT_LOAD_ALL=$(grep -c "\\[r424rt\\] load li=" "$D/rt_lines_all.txt" 2>/dev/null || true)\n'
    'RT_SKIP_ALL=$(grep -c "\\[r424rt\\] store skip" "$D/rt_lines_all.txt" 2>/dev/null || true)\n'
    'RT_RTF_ALL=$(grep -c "\\[r424rt\\] RT-FAIL" "$D/rt_lines_all.txt" 2>/dev/null || true)\n'
    'RT_EMPTY_ALL=$(grep -c "\\[r424rt\\] skip empty" "$D/rt_lines_all.txt" 2>/dev/null || true)\n'
    'RT_UNF_ALL=$(( ${RT_ALL_ALL:-0} - ${RT_STORE_ALL:-0} - ${RT_LOAD_ALL:-0} - ${RT_SKIP_ALL:-0} - ${RT_RTF_ALL:-0} -'
    ' ${RT_EMPTY_ALL:-0} ))\n'
    'rt_sum_all() {  # rt_sum_all <field> <line prefix> -> the summed value over the FULL corpus\n'
    '  awk -v k="$1=" -v p="$2" \'index($0, p) { for (i = 1; i <= NF; i++) if (index($i, k) == 1) {'
    ' split($i, a, "="); s += a[2] } } END { print s + 0 }\' "$D/rt_lines_all.txt" 2>/dev/null || true\n'
    '}\n'
    'RT_ROWS_ALL=$(rt_sum_all rows "$RT_LPFX")\n'
    'RT_HITS_ALL=$(rt_sum_all hit "$RT_LPFX")\n'
    'RT_MISS_ALL=$(rt_sum_all miss "$RT_LPFX")\n'
    'RT_MZERO_ALL=$(rt_sum_all mzero "$RT_LPFX")\n'
    'RT_MUNIQ_ALL=$(rt_sum_all muniq "$RT_LPFX")\n'
    'RT_MOFF_ALL=$(rt_sum_all off_miss "$RT_LPFX")\n'
    'RT_ZHIT_ALL=$(rt_sum_all zhit "$RT_LPFX")\n'
    'RT_SRCN_ALL=$(rt_sum_all srcn "$RT_LPFX")\n'
    'RT_SBHIT_ALL=$(rt_sum_all sbhit "$RT_LPFX")\n'
    'RT_SZERO_ALL=$(rt_sum_all zero "$RT_SPFX")\n'
    '{ grep "\\[r424rt\\] load li=" "$D/rt_lines_all.txt" 2>/dev/null || true\n'
    '  grep "\\[r424rt\\] store si=" "$D/rt_lines_all.txt" 2>/dev/null || true\n'
    '} > "$D/rt_map_all.txt"\n'
    'echo "rt_census_all store=${RT_STORE_ALL:-NA}_of_${FM2_TOT_ALL:-NA}_fm2'
    ' load=${RT_LOAD_ALL:-NA}_of_${FM3_TOT_ALL:-NA}_fm3 rows=${RT_ROWS_ALL:-NA} hit=${RT_HITS_ALL:-NA}'
    ' miss=${RT_MISS_ALL:-NA} zero_miss=${RT_MZERO_ALL:-NA} distinct_miss=${RT_MUNIQ_ALL:-NA}'
    ' off_miss=${RT_MOFF_ALL:-NA} zero_hit=${RT_ZHIT_ALL:-NA} zero_stored=${RT_SZERO_ALL:-NA} srcsum=${RT_SRCN_ALL:-NA}'
    ' same_block_hit=${RT_SBHIT_ALL:-NA} skip=${RT_SKIP_ALL:-NA} rtfail=${RT_RTF_ALL:-NA} empty=${RT_EMPTY_ALL:-NA}'
    ' uncounted=${RT_UNF_ALL:-NA} lines=${RT_ALL_ALL:-NA} (the content round trip over the FULL corpus at the'
    ' post-battery seat: the attention-tier rows the registry saw through the whole leg)" | tee -a "$D/markers.txt"\n'
    'RTC_ALL=0\n'
    'if [ "${RT_STORE_ALL:-x}" = "${FM2_TOT_ALL:-y}" ] && [ "${RT_LOAD_ALL:-x}" = "${FM3_TOT_ALL:-y}" ] && ['
    ' "${RT_STORE_ALL:-0}" -ge 1 ] && [ "${RT_SKIP_ALL:-1}" = "0" ] && [ "${RT_RTF_ALL:-1}" = "0" ] && ['
    ' "${RT_EMPTY_ALL:-1}" = "0" ] && [ "${RT_UNF_ALL:-1}" = "0" ]; then RTC_ALL=1; fi\n'
    'if [ "$RTC_ALL" = "1" ]; then\n'
    '  echo "R431_C_RTCOUNT_OK (the registry saw EVERY transfer over the FULL corpus at the post-battery seat: rt store'
    ' lines == the fm2 census AND rt load lines == the fm3 census, zero skip / RT-FAIL / empty / uncounted lines -- the'
    ' identity verdict is non-vacuous; read the rt_census_all line in markers.txt)"\n'
    'else\n'
    '  echo "R431_C_RTCOUNT: FAIL (the registry did not see every transfer over the full corpus -- read the'
    ' rt_census_all line + $D/rt_lines_all.txt: store != fm2 or load != fm3 = a transfer without its registry line'
    ' [cross-read the fm_census_all line]; skip>0 = a store without a frozen snapshot; rtfail>0 = the capture raised'
    ' [read the RT-FAIL lines]; empty>0 = an armed transfer with an empty valid set; uncounted>0 = a line form this'
    ' census cannot read)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'RTM_ALL=0\n'
    'if [ "$RTC_ALL" = "1" ] && [ "${RT_LOAD_ALL:-0}" -ge 1 ] && [ "${RT_MISS_ALL:-1}" = "0" ] && [ "${RT_MOFF_ALL:-1}"'
    ' = "0" ] && [ "${RT_HITS_ALL:-x}" = "${RT_ROWS_ALL:-y}" ] && [ "${RT_ROWS_ALL:-0}" -ge 1 ] && [ "$(('
    ' ${RT_HITS_ALL:-0} - ${RT_ZHIT_ALL:-0} ))" -ge 1 ]; then RTM_ALL=1; fi\n'
    'if [ "$RTM_ALL" = "1" ]; then\n'
    '  echo "R431_C_RTMISS_OK (THE CONTENT ROUND TRIP IS IDENTITY over the FULL corpus at the post-battery seat: every'
    ' loaded row HIT a row this worker stored [$RT_HITS_ALL of $RT_ROWS_ALL over $RT_LOAD_ALL load events; $RT_ZHIT_ALL'
    ' all-zero hits of $RT_SZERO_ALL all-zero rows stored -- $(( ${RT_HITS_ALL:-0} - ${RT_ZHIT_ALL:-0} )) non-zero row'
    ' identities], zero misses, zero offset misses -- the external store handed back WHAT IT WAS GIVEN; SCOPE: the'
    ' armed-window lineage instrument retired with its churn seat [see R431_C_RTLINE_COV]; idx + mamba tiers ride other'
    ' routes [a green registry NARROWS, never clears])"\n'
    'else\n'
    '  echo "R431_C_RTMISS: FAIL (THE WRONG-OBJECT CLASS AT THE STORE over the full corpus -- or a census the gate'
    ' cannot read: miss>0 = rows HANDED BACK THAT THIS PROCESS NEVER STORED [zero_miss = all-zero rows: unwritten'
    ' memory; distinct_miss]; read $D/rt_lines_all.txt + $D/rt_map_all.txt: src= names each hit\'s store event +'
    ' block]; off_miss>0 = non-zero hit rows stored at ANOTHER intra-block position; hit less than zero_hit+1 = the'
    ' identity is VACUOUS (only all-zero rows matched); hit != rows = a census/line-form drift; load=0 or the census'
    ' not green = cross-read the rt_census_all + R431_A_CHURNLOAD lines)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'echo "R431_C_RTLINE_COV (the armed-window lineage instrument retired WITH its churn-population seat -- the'
    ' launch-6 RE-SITE LAW: the bound/arm files describe the churn\'s own pass-1 window and the battery\'s stores are'
    ' DISARMED [rt_p1.on off after churn pass 1 -> p1n=0], so a full-corpus lineage read would false-red FOREIGN by'
    ' construction; the record is the mid-leg rt_lineage line [lineage=${RTLG_CLS:-NA} over the churn corpus]; the'
    ' battery-side lineage protection is the kvtag CAPS ladder\'s own: judged>=1 + rt=1, the byte round trip over the'
    ' battery\'s gets)" | tee -a "$D/markers.txt"\n'
    'EXTHR_OKV_ALL=0\n'
    'EXTHR1_ALL=$(grep "External prefix cache hit rate" "$D/serveC_afterbat.log" 2>/dev/null | grep -v "External prefix'
    ' cache hit rate: 0.0%" | head -1 || true)\n'
    'if [ -n "$EXTHR1_ALL" ]; then\n'
    '  EXTHR_OKV_ALL=1\n'
    '  echo "R431_C_EXTHR_OK (the external hit rate ticked NON-ZERO over the FULL corpus at the post-battery seat --'
    ' the load-side gates NON-VACUOUS: $EXTHR1_ALL)"\n'
    'else\n'
    '  echo "R431_C_EXTHR: FAIL (every External prefix cache hit rate line reads 0.0% across the whole leg -- the'
    ' false-pass law: no external retrieval engaged, every load gate vacuous = RED; read $D/load_event_lines_all.txt +'
    ' $D/serveC_afterbat.log)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    '# the canonical re-assignments (the verdict reads the post-battery truth;\n'
    '# the mid-leg values stay banked in the cellC_record + the mid-leg\n'
    '# fm_census / rt_census / chunk_load echoes)\n'
    'FM2_TOT=$FM2_TOT_ALL; FM2_SEAM=$FM2_SEAM_ALL; FM2_NZN=$FM2_NZN_ALL; FM2_NULL=$FM2_NULL_ALL\n'
    'FM2_CLN=$FM2_CLN_ALL; FM2_N3B=$FM2_N3B_ALL; FM2_EQBAD=$FM2_EQBAD_ALL; FM_NLS=$FM_NLS_ALL\n'
    'FM3_TOT=$FM3_TOT_ALL; FM3_CLN=$FM3_CLN_ALL; FM3_NZN=$FM3_NZN_ALL; FM3_NULL=$FM3_NULL_ALL\n'
    'FM3_EQBAD=$FM3_EQBAD3_ALL; FM3Q=$FM3Q_ALL; FM2Q=$FM2Q_ALL\n'
    'RT_STORE=$RT_STORE_ALL; RT_LOAD=$RT_LOAD_ALL; RT_ROWS=$RT_ROWS_ALL; RT_HITS=$RT_HITS_ALL\n'
    'RT_MISS=$RT_MISS_ALL; RT_ZHIT=$RT_ZHIT_ALL; RT_SZERO=$RT_SZERO_ALL; RT_MOFF=$RT_MOFF_ALL\n'
    'RT_MZERO=$RT_MZERO_ALL; RT_MUNIQ=$RT_MUNIQ_ALL; RT_SRCN=$RT_SRCN_ALL; RT_SBHIT=$RT_SBHIT_ALL\n'
    'RT_SKIP=$RT_SKIP_ALL; RT_RTF=$RT_RTF_ALL; RT_EMPTY=$RT_EMPTY_ALL; RT_UNF=$RT_UNF_ALL; RT_ALL=$RT_ALL_ALL\n'
    'CL_CLS=$CL_CLS_ALL; CL_KS=$CL_KS_ALL; LOADS2=$LOADS2_ALL; EXTHR_OKV_C=$EXTHR_OKV_ALL\n'
    "RTLG_CLS=CHURNPOP_COVARIATE  # the retired lineage instrument's verdict term -- the R431_C_RTLINE_COV echo above"
    " names the law; the battery-side lineage protection is the kvtag CAPS ladder's own\n"
    'SPFIX2=0\n'
    'if [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${FM2_NULL:-1}" = "0" ] && ['
    ' "${FM3_NULL:-1}" = "0" ] && [ "${FM2_NZN:-0}" = "${FM2_TOT:-x}" ] && [ "${FM2_TOT:-0}" -ge 1 ] && ['
    ' "${FM3_TOT:-0}" -ge 1 ]; then\n'
    '  SPFIX2=1\n'
    'fi\n'
    'echo "loadfam_verdict slot_plan=$SPFIX2 rtcount=$RTC_ALL rtmiss=$RTM_ALL exthr=$EXTHR_OKV_ALL loads=$LOADS2_ALL'
    ' mism=$MISM_ALL chunk_cls=$CL_CLS_ALL loadbad=${CL_LB_ALL:-NA} eqbad=$FM2_EQBAD_ALL eqbad2=$FM2_EQBAD2_ALL'
    ' eqbad3=$FM3_EQBAD3_ALL boundary=${FM_BOUNDARY_ALL:-NA} fm2=$FM2_TOT fm3=$FM3_TOT (the POST-BATTERY primary'
    ' record: the full-corpus truth the verdict\'s CELLC terms read; the mid-leg ledger above stays the churn-covariate'
    ' decomposition)" | tee -a "$D/markers.txt"\n'
)


# ---- THE MTPVACUITY GATE (replaces the r430 MTPACC case at the verdict
# assembly: the gemma champion face is ARC_SPEC=0 [the r288 leg_env
# byte-recorded] -- the model has NO MTP machinery on this lane, so the
# acceptance gate is STRUCTURALLY ABSENT; the honest form asserts the
# ZERO: any SpecDecoding line on a spec=0 face is a SKIN VIOLATION, the
# gemma skin law [gemma NEVER under a qwen posture]. The block's TAIL
# re-supplies the HYPOTHESIS LEDGER comment head byte-exact -- the slice's
# tail anchor consumes that whole line, and the ledger's own continuation
# lines carry from the source verbatim: the seam is invisible) ----
MTPVACUITY = (
    'SPECLINES=$(gcount "SpecDecoding metrics")\n'
    'if [ "${SPECLINES:-0}" = "0" ]; then\n'
    '  echo "R431_C_MTPVACUITY_OK (zero SpecDecoding lines through the whole leg -- the champion face is '
    'ARC_SPEC=0 [the r288 leg_env byte-recorded], the MTP machinery structurally absent on this model; '
    'the MTPACC acceptance gate is the qwen4 lane\'s own and does not run here; the QUALITY ARBITER on '
    'this leg is the churn-pair covariate + THE ROBUST BATTERY CONTRACT)"\n'
    'else\n'
    '  echo "R431_C_MTPVACUITY: FAIL ($SPECLINES SpecDecoding lines on a spec=0 face -- a skin violation '
    '[the gemma skin law: gemma NEVER under a qwen posture]; read the lines + the boot env echo in '
    'bootC.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    '# ---- THE HYPOTHESIS LEDGER, CLASS-ROUTED (r425: the r424 content round\n'
)

# ==========================================================================
# THE ABSENT-CLASS RE-TELL BLOCKS (the four gate families whose r430 forms
# pin qwen4-lane geometry or tier seats that DO NOT EXIST on the dense
# gemma model; each re-told to the gemma structural law -- a tier/QSA term
# that can never fire is asserted ZERO, never expected present) + the
# serve-form / boot-needle constants (every pin byte-derived: the serve
# tool's own defaults + the banked boots)
# ==========================================================================

# ---- the serve-form pins (the r431 build = the r429 build + the ONE
# VLLM_ARC_R431_GEMMA passthrough [tools/ar/r431_serve_delta.py -- the
# build lineage r372 -> r383 -> r386 -> r429 -> r431 reproduced from
# tracked bytes by each stage's own md5 cross-read]; the backup is the
# r429 build at .r429bak) ----
SERVE_MD5_GEMMA = "f7215412cee1576cc0ecf7f37c57b305"
SERVE_BAK_MD5_GEMMA = "24017a9544c43d3b0397e3003bfcdbd3"
SERVE_BAK_NAME_GEMMA = ".r429bak"
PASS_FORM_G31 = (
    "${VLLM_ARC_R431_GEMMA:+"
    "export VLLM_ARC_R431_GEMMA=${VLLM_ARC_R431_GEMMA};}"
)

# ---- the gemma boot-gate needles (every term byte-derived: the serve
# tool's own default seats -- ARC_DTYPE:-float16 at :299 [the gemma
# family case never clears it; the qwen4-unset case at :403 does], the
# P7_* all-default resolution [:567/:598/:620/:643] -- plus the BANKED
# boots: the r288 m8 champion [gkv_m8/boot.txt: dtype=float16
# kvdtype=mxfp8] and the r417 fork_control boot [the all-default P7
# line byte-exact]) ----
P7_NEEDLE_GEMMA = (
    "ARC_SERVE_P7 textonly=0 compile=default topk=default "
    "plecache=default idxdtype=default"
)
LAUNCHED_NEEDLE_GEMMA = "ARC_SERVE_LAUNCHED .*graph=1 spec=0 gmu="
SKIN_NEEDLE_GEMMA = "ARC_SERVE_SKIN family=gemma"
QCFG_NEEDLE_GEMMA = "ARC_SERVE_LAUNCHED .*quant=fp8 qcfg= graph=1"
KNOBS_NEEDLE_GEMMA = "ARC_SERVE_KNOBS dtype=float16 kvdtype=mxfp8"
LMCFORCE_NEEDLE_GEMMA = "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=mxfp8"

# ---- the r431 gemma extension overlay (the r429 kvtag overlay's own
# bytes + ONE blank line + the appended r431 block [tools/ar/
# r431_overlays/r431_gemma_probe_det.py -- the per-pool GROWTH-GUARDED
# [fmreg] g=i/n announce (one burst when the registry GROWS -- on this
# face exactly ONE per rank: the registry publishes once at the
# connector's VLLM_Detector.discover seat, the launch-4 publish-seat
# root-cause, and the census reads that one burst under the
# PRIMARY-VIEW law)
# + the [fmcap1] per-store-event zero-row record with the CLASS-NAMING
# SKIP form (empty=1 the benign no-op store / bytes=+mod= the true
# odd-rows gather / rw_nonpos -- the launch-3 fix: the bare odd_rows
# label could not name which class a skip was)]; INERT unless
# VLLM_ARC_R431_GEMMA=1: the direct-prefix law holds, the r429 bytes
# unchanged as the prefix). The LIVE cell-C bind (ARC_PD_LMCDIAG_DET)
# and the r420/r424 proofs' --overlay operand; the tagproof keeps the
# r429 operand [its P0c asserts the r429 overlay bytes], the mxproof
# the r427 vehicle. THE PIN MOVED this round (the launch-5 WRAP-SEAT fix:
# 2a3d156d -> 9eeaa3d4, the SEAT RE-BIND added to the block -- the base
# overlay's own exec-time probe install binds the BASE _fm_wrap OBJECT
# onto the DeviceOps INSTANCE dict BEFORE the r431 tail execs, so the
# module-global rebind alone never reached the live call seat (the
# launch-5 live proof: the [fmreg]/[fmcap1] rebinds worked -- each
# rides a call-time global -- the side table populated, yet [r431side]
# never fired and the refusals continued); _r431_reseat re-binds every
# live seat to the r431 wrap BY IDENTITY, never the _arc_fm_wrap_mark
# (the base wrap carries it too -- the base's own 'already' return is
# the trap), one [r431seat] line per process, RESEAT-FAIL an unclassed
# [r431side] form the census gate reds on -- the two-pass law: emit
# first, pin the measured bytes, never a retype; the previous move's
# record stands: 52400214 -> 2a3d156d, the CALLER-COHERENT REGISTRY
# seats -- the side table saved at every publish + the wrap-scope
# re-publish before every transfer, the shared-pool registry collision
# repaired -- and before it: d0e76be9 -> 52400214, the announce
# docstring re-told to the publish-seat truth) ----
GEMMA_DET_RIG = "/root/build/r431/r431_gemma_probe_det.py"
GEMMA_DET_MD5 = "9eeaa3d4f2cfdba4619c255fe0676625"

# ---- THE r421 SLOT-PLAN GATES, THE GEMMA RE-TELL. The D19 law applied
# forward: the r430 needles pinned the qwen4 hybrid lane's OWN geometry
# (fa_gidx 1-9, idx_layers=11, the hybrid + idx sibling lines) -- on the
# dense gemma six-group assembly the walk prints a DIFFERENT structural
# form and the tier siblings NEVER print. THE GEMMA WALK LAW: all six
# attention groups take the adapter's plain-spec arm
# (vllm_v1_adapter.py:2373-2375 -> fa_group_ids=[0..5]), so the walk
# prints source=handoff (fa_gidx=0 fa_gidxs=[0, 1, 2, 3, 4, 5]
# idx_layers=0) -- fa_gidx=0 is CORRECT here; the structural pins are
# the handoff + a NON-EMPTY group list + idx_layers=0; the fa
# cross-check vs a hybrid sibling is IMPOSSIBLE on gemma (no hybrid
# line exists) -> replaced by the GROUP-COUNT cross-check: the walk's
# own list length MUST equal the r396 assembly's six engines. THE TIER
# SIBLINGS are ABSENT-CLASS: a hybrid / idx line on a dense gemma boot
# = a PHANTOM TIER = a defect (the same law as the MXREC gate). The
# pre-fix FLATTENED-config walk (the r421 defect class) prints the
# EMPTY list fa_gidxs=[] -- the bad needle re-pins to the empty-list
# form ONLY (on gemma fa_gidx=0 alone names nothing; the empty list is
# the broken signature at any fa_gidx) ----
R421_GATES_GEMMA = (
    'R421_HOOK=$(gcount "wheel hook core <- patches.sched_kv_config_handoff OK")\n'
    'R421_WRAP=$(gcount "arc r421: generate_scheduler_kv_cache_config wrapped")\n'
    'R421_WALK_TOT=$(gcount "LMCache scheduler walk source=")\n'
    'R421_WALK=$(gcount "LMCache scheduler walk source=handoff '
    '(fa_gidx=[0-9][0-9]* fa_gidxs=\\[[0-9, ]*\\] idx_layers=0)")\n'
    'R421_WALK_EC=$(gcount "^(EngineCore pid=[0-9]*) .*LMCache scheduler walk source=")\n'
    'R421_SRCFALL=$(gcount "LMCache scheduler walk source=scheduler-config")\n'
    'R421_HM_ANY=$(gcount "LMCache hybrid mode: ")\n'
    'R421_IDX_ANY=$(gcount "LMCache compressed idx layers: ")\n'
    'R421_HM_BAD=$(gcount "fa_gidxs=\\[\\]")\n'
    'R421_RAISE=$(gcount "arc r421: LMCache scheduler-role walk classified")\n'
    'R421_HKFAIL=$(gcount "wheel hook .* FAILED")\n'
    'R421_ATTRFAIL=$(gcount "arc r421: sched_kv_config_handoff could not attach")\n'
    'docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|'
    'LMCache hybrid mode|LMCache compressed idx layers|ArcXpuPlatform: .*wheel hook" '
    '/root/serve_full.log > "$D/r421_lines.txt" 2>/dev/null || true\n'
    'R421_WALK_FA=$(sed -n "s/.*LMCache scheduler walk source=handoff '
    '(fa_gidx=\\([0-9][0-9]*\\).*/\\1/p" "$D/r421_lines.txt" 2>/dev/null | head -1)\n'
    'R421_WALK_NG=$(sed -n "s/.*LMCache scheduler walk source=handoff '
    '(fa_gidx=[0-9][0-9]* fa_gidxs=\\[\\([0-9, ]*\\)\\] idx_layers=[0-9]*).*/\\1/p" '
    '"$D/r421_lines.txt" 2>/dev/null | head -1 | awk -F", " \'{print NF}\')\n'
    'echo "r421_census hook_ok=$R421_HOOK wrap=$R421_WRAP walk=$R421_WALK '
    'walk_total=$R421_WALK_TOT walk_enginecore=$R421_WALK_EC '
    'source_fallback=$R421_SRCFALL hybrid_any=$R421_HM_ANY '
    'hybrid_emptylist=$R421_HM_BAD idx_any=$R421_IDX_ANY raise=$R421_RAISE '
    'hook_failed=$R421_HKFAIL attach_failed=$R421_ATTRFAIL '
    'walk_fa=${R421_WALK_FA:-NA} walk_ng=${R421_WALK_NG:-NA} '
    'lines=$(wc -l < "$D/r421_lines.txt" 2>/dev/null || echo 0)" '
    '| tee -a "$D/markers.txt"\n'
    'if [ "${R421_HOOK:-0}" -ge 1 ] && [ "${R421_WRAP:-0}" -ge 1 ]; then\n'
    '  echo "R431_C_R421HOOK_OK (the r421 hook ARMED: the platform wheel-hook OK line x$R421_HOOK + '
    'the wrap printed x$R421_WRAP -- the worker-config handoff is installed on this engine)"\n'
    'else\n'
    '  echo "R431_C_R421HOOK: FAIL (hook_ok=${R421_HOOK:-NA} wrap=${R421_WRAP:-NA} '
    'hook_failed=${R421_HKFAIL:-NA} attach_failed=${R421_ATTRFAIL:-NA} -- the r421 hook is NOT armed: '
    'zero = the _WHEEL_HOOKS entry or the hook file never loaded [the kit-md5 preflight names which]; '
    'a FAILED line = the patch raised at install = the unhooked flatten LIVE = RED)"; '
    'GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${R421_WALK_TOT:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] '
    '&& [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_HM_ANY:-1}" = "0" ] '
    '&& [ "${R421_IDX_ANY:-1}" = "0" ] && [ "${R421_WALK_NG:-0}" = "6" ] '
    '&& [ -n "${R421_WALK_FA:-}" ]; then\n'
    '  echo "R431_C_R421WALK_OK (THE GEMMA WALK LAW held: the scheduler-role walk read the '
    'worker-config handoff -- source=handoff, fa_gidx=${R421_WALK_FA:-NA} [the first full-attention '
    'group: all six groups take the plain-spec arm], the fa_gidxs list ng=$R421_WALK_NG '
    'CROSS-CHECKED equal to the r396 assembly\'s six engines, idx_layers=0 [no compressed tier on a '
    'dense model] -- exactly once, in the EngineCore; the hybrid + idx sibling lines ABSENT '
    '[the absent-class law: a dense gemma boot must never print a tier line -- the phantom-tier '
    'class the MXREC gate names])"\n'
    'else\n'
    '  echo "R431_C_R421WALK: FAIL (walk_total=${R421_WALK_TOT:-NA} handoff=${R421_WALK:-NA} '
    'enginecore=${R421_WALK_EC:-NA} source_fallback=${R421_SRCFALL:-NA} hybrid_any=${R421_HM_ANY:-NA} '
    'idx_any=${R421_IDX_ANY:-NA} walk_fa=${R421_WALK_FA:-NA} walk_ng=${R421_WALK_NG:-NA} -- total 0 = '
    'no scheduler-role walk line [never printed, or a pre-r421 adapter]; source_fallback>0 or the '
    'empty-list form = the WRONG-SLOT-PLAN CLASS LIVE [the walk consumed the flattened config]; '
    'walk_ng != 6 = the walk\'s group list disagrees with the r396 six-engine assembly '
    '[cross-read the SIXENG gate]; hybrid_any / idx_any > 0 = a PHANTOM TIER line on a dense boot '
    '[the skin-violation class]; total>1 = more than one scheduler-role init; read '
    '$D/r421_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${R421_RAISE:-1}" = "0" ] && [ "${R421_SRCFALL:-1}" = "0" ] '
    '&& [ "${R421_HM_BAD:-1}" = "0" ] && [ "${R421_IDX_ANY:-1}" = "0" ] '
    '&& [ "${R421_HKFAIL:-1}" = "0" ] && [ "${R421_ATTRFAIL:-1}" = "0" ]; then\n'
    '  echo "R431_C_R421QUIET_OK (six absences: no fail-loud raise, no scheduler-config fallback walk, '
    'no pre-fix empty-list walk, no compressed-idx line, no wheel-hook FAILED line, no hook attach '
    'failure -- the unhooked-flatten class ABSENT)"\n'
    'else\n'
    '  echo "R431_C_R421QUIET: FAIL (raise=${R421_RAISE:-NA} source_fallback=${R421_SRCFALL:-NA} '
    'hybrid_emptylist=${R421_HM_BAD:-NA} idx_any=${R421_IDX_ANY:-NA} hook_failed=${R421_HKFAIL:-NA} '
    'attach_failed=${R421_ATTRFAIL:-NA} -- a pre-fix class fired: read $D/r421_lines.txt + '
    '$D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
)

# ---- THE FM2/FM3 FIDELITY GATES, THE GEMMA RE-TELL (the D19 law: the
# r430 needles pinned /11 -- the qwen4 hybrid bundle's OWN layer count
# -- while nl is the ENGINE's bundle layer count, a per-engine term
# [the r396 assembly: ONE engine per attention group, its own 10-layer
# bundle each] and is BANKED by the census below, never pinned). The
# one-term-one-meaning law carries: TOT / SEAM / NZN / NULL keep the
# gcount needles with every count form-tolerant; CLN / N3B / the EQ law
# move to a HEREDOC-PYTHON PER-LINE EQUALITY CENSUS over the banked
# corpus -- every clean line's layers == views == reg == slice ==
# frozen == ITS OWN nl (fm3: frozen=0/0 structural -- the H2D form
# never carries a frozen snapshot); eqbad = a line ON the seam form
# whose readback counts DISAGREE (a real divergence: one readback saw
# fewer rows than another). THE CORPUS-IDENTITY CROSS-CHECK: the
# census's fm2/fm3 counts must EQUAL the gcount TOTs -- the census
# reads the same log the needles read; a disagreement = a line the
# census is BLIND to (the r427 class) or a mid-census store event (a
# real anomaly, read honestly). The nls term RECORDS the distinct nl
# values observed (the first leg BANKS the shape -- leg 2 may pin) ----
FM_GATES_GEMMA = (
    'FM2_TOT=$(gcount "\\[fm2\\]")\n'
    'FM2_SEAM=$(gcount "\\[fm2\\] D2H layers=[0-9]*/[0-9]* views=[0-9]*/[0-9]* '
    'n=[0-9]* form=ptrs readback=reg=[0-9]*/[0-9]* slice=[0-9]*/[0-9]* frozen=[0-9]*/[0-9]* nz=[0-9]'
    ' blk=[0-9]*-[0-9]*of[0-9]* fails=")\n'
    'FM2_NZN=$(gcount "\\[fm2\\] D2H .*nz=1 blk=")\n'
    'FM2_NULL=$(gcount "\\[fm2\\].*blk=0-[0-9]*of")\n'
    'FM3_TOT=$(gcount "\\[fm3\\]")\n'
    'FM3_SEAM=$(gcount "\\[fm3\\] H2D layers=[0-9]*/[0-9]* views=[0-9]*/[0-9]* '
    'n=[0-9]* form=ptrs readback=reg=[0-9]*/[0-9]* slice=[0-9]*/[0-9]* frozen=0/0 nz=[0-9] blk=[0-9]*-[0-9]*of[0-9]*'
    ' fails=")\n'
    'FM3_NZN=$(gcount "\\[fm3\\] H2D .*nz=1 blk=")\n'
    'FM3_NULL=$(gcount "\\[fm3\\].*blk=0-[0-9]*of")\n'
    'FMCAPN=$(gcount "\\[fmcap\\]")\n'
    'FMSKIPN=$(gcount "\\[fmskip\\]")\n'
    'FMRTN=$(gcount "\\[fmroute\\]")\n'
    'docker exec $CNAME grep -E "\\[(fm2|fm3)\\]" /root/serve_full.log '
    '> "$D/fm_eq_lines.txt" 2>/dev/null || true\n'
    'FMCENSUS=$(python3 - "$D/fm_eq_lines.txt" <<\'PYEOF\'\n'
    'import re\n'
    'import sys\n'
    'try:\n'
    '    lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()\n'
    'except OSError:\n'
    '    print("fm_eq_census class=UNREADABLE why=nofile")\n'
    '    sys.exit(0)\n'
    'F2 = re.compile(r"\\[fm2\\] D2H layers=(\\d+)/(\\d+) views=(\\d+)/(\\d+) n=(\\d+) "\n'
    '                r"form=ptrs readback=reg=(\\d+)/(\\d+) slice=(\\d+)/(\\d+) "\n'
    '                r"frozen=(\\d+)/(\\d+) nz=(\\d+) blk=(\\d+)-(\\d+)of(\\d+) "\n'
    '                r"fails=(.*)$")\n'
    'F3 = re.compile(r"\\[fm3\\] H2D layers=(\\d+)/(\\d+) views=(\\d+)/(\\d+) n=(\\d+) "\n'
    '                r"form=ptrs readback=reg=(\\d+)/(\\d+) slice=(\\d+)/(\\d+) "\n'
    '                r"frozen=(\\d+)/(\\d+) nz=(\\d+) blk=(\\d+)-(\\d+)of(\\d+) "\n'
    '                r"fails=(.*)$")\n'
    'def census(pat, frozen_law):\n'
    '    tot = clean = n3b = nz = null = eqbad = 0\n'
    '    nls = set()\n'
    '    for ln in lines:\n'
    '        m = pat.search(ln)\n'
    '        if not m:\n'
    '            continue\n'
    '        tot += 1\n'
    '        gg = m.groups()\n'
    '        nums = [int(x) for x in gg[:-1]]\n'
    '        fails = gg[-1]\n'
    '        nls.add(nums[0])\n'
    '        eq = (nums[0] == nums[1] and nums[2] == nums[3]\n'
    '              and nums[5] == nums[6] and nums[7] == nums[8])\n'
    '        if frozen_law == "eq":\n'
    '            eq = eq and nums[9] == nums[10] and nums[9] == nums[0]\n'
    '        else:\n'
    '            eq = eq and nums[9] == 0 and nums[10] == 0\n'
    '        if eq and not (nums[0] == nums[2] == nums[5] == nums[7]):\n'
    '            eq = False\n'
    '        if not eq:\n'
    '            eqbad += 1\n'
    '            continue\n'
    '        if nums[11] >= 1:\n'
    '            nz += 1\n'
    '        if nums[12] == 0:\n'
    '            null += 1\n'
    '        if fails == "[]":\n'
    '            clean += 1\n'
    '        else:\n'
    '            n3b += 1\n'
    '    return tot, clean, n3b, nz, null, eqbad, sorted(nls)\n'
    't2 = census(F2, "eq")\n'
    't3 = census(F3, "zero")\n'
    'print("fm_eq_census fm2=%d clean=%d n3b=%d nz=%d null=%d eqbad=%d "\n'
    '      "fm3=%d clean3=%d n3b3=%d nz3=%d null3=%d eqbad3=%d nls=%s" % (\n'
    '          t2[0], t2[1], t2[2], t2[3], t2[4], t2[5],\n'
    '          t3[0], t3[1], t3[2], t3[3], t3[4], t3[5],\n'
    '          sorted(set(t2[6]) | set(t3[6]))))\n'
    'PYEOF\n'
    ')\n'
    'printf \'%s\\n\' "$FMCENSUS" | tee "$D/fm_eq_census.txt" | tee -a "$D/markers.txt" >/dev/null\n'
    'FM2Q=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/^fm_eq_census fm2=\\([0-9]*\\) .*/\\1/p\' | head -1)\n'
    'FM2_CLN=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/^fm_eq_census fm2=[0-9]* clean=\\([0-9]*\\).*/\\1/p\' | head'
    ' -1)\n'
    'FM2_N3B=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/^fm_eq_census fm2=[0-9]* clean=[0-9]*'
    ' n3b=\\([0-9]*\\).*/\\1/p\' | head -1)\n'
    'FM2_EQBAD=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/^fm_eq_census .*eqbad=\\([0-9]*\\) fm3=.*/\\1/p\' | head'
    ' -1)\n'
    'FM3Q=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/^fm_eq_census .* fm3=\\([0-9]*\\) .*/\\1/p\' | head -1)\n'
    'FM3_CLN=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/^fm_eq_census .*fm3=[0-9]* clean3=\\([0-9]*\\).*/\\1/p\' '
    '| head -1)\n'
    'FM3_EQBAD=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/.*eqbad3=\\([0-9]*\\) nls=.*/\\1/p\' | head -1)\n'
    'FM_NLS=$(printf \'%s\\n\' "$FMCENSUS" | sed -n \'s/^fm_eq_census .* nls=//p\' | head -1)\n'
    'echo "fm_census fm2=$FM2_TOT seam=$FM2_SEAM clean=$FM2_CLN concurrent_writer=$FM2_N3B '
    'nz=$FM2_NZN nullblk=$FM2_NULL eqbad=$FM2_EQBAD fm3=$FM3_TOT clean3=$FM3_CLN nz3=$FM3_NZN nullblk3=$FM3_NULL'
    ' eqbad3=$FM3_EQBAD nls=$FM_NLS fmcap=$FMCAPN fmskip=$FMSKIPN '
    'fmroute=$FMRTN corpus=$FM2Q/$FM3Q" | tee -a "$D/markers.txt"\n'
    'echo "R431_C_FMGATES_RESEATED (THE MID-LEG FM COVARIATE SEAT -- the launch-6 '
    'RE-SITE LAW: the census + the counts stay as the recorded mid-leg read; the FM2/FM3 GATES re-seated POST-BATTERY'
    ' at the LOADFAM block [the loads fire '
    'during the warm phase + the battery: the first load event fired 17:40:42Z, AFTER this seat -- a load-family gate'
    ' HERE reds timing-vacuously; launch 6: '
    'FM3 lines=0 at this seat while the full log holds fm3=3360, and the FM2 eqbad=56 read here stayed 56 in the full'
    ' log -- confined pre-load; the '
    're-told gates read the FULL corpus where the battery loadbad + chunk_class exist -- the FM3 ARBITRATION LAW'
    ' inputs, structurally impossible at this '
    'seat)" | tee -a "$D/markers.txt"\n'
)

# ---- THE MX CENSUS GATES, THE GEMMA ABSENT-CLASS RE-TELL. The
# mx_census_all FUNCTION carries VERBATIM (the arm-T constraint: the
# reader never changes at a re-tell); the census itself runs fine over
# a zero-tagged-line population (the r428 prefix law over zero lines =
# pfx=0 nopfx=0 stray=0). WHAT CHANGES IS THE LAW THE GATES ENFORCE:
# the [r428mx] registry tags the idx/mamba CONNECTOR seams -- connector
# classes a DENSE gemma boot never instantiates -- so every tier
# transfer term reads ZERO BY CONSTRUCTION and the r430 >=1 gates
# would false-red a clean engine (the D19 class). THE GEMMA MX LAW:
# the class-level WRAP still fires (the overlay setattr-patches the
# connector classes at import regardless of instantiation -> wrap>=2
# is the NON-VACUOUS proof the census RAN); the FORM gate carries
# (stray==0 over zero lines = no line went unread); EVERY TIER TERM IS
# ASSERTED ZERO -- a nonzero tier term is a PHANTOM TIER TRANSFER, the
# same defect class the MXREC gate names (the qwen4 lane machinery
# must never run under a gemma skin). MXNAT / MXWINDOWS carry (the
# same zero/absence laws they already enforced); MXPOSMAM stays a
# RECORDED line (all zeros on gemma). The ATTENTION-tier byte
# fidelity -- the store/load round trip gemma's LMC proof rides --
# is the fm2/fm3 + r424 rt registry's own, gated in their blocks ----
MX_GATES_GEMMA = (
    'mx_census_all > "$D/mx_census.txt" 2>&1 || true\n'
    'cat "$D/mx_census.txt" | tee -a "$D/markers.txt"\n'
    'MXG=$(grep -m1 "^mx_gate " "$D/mx_census.txt" 2>/dev/null || true)\n'
    'MXLW=$(vfield "$MXG" lw)\n'
    'MXL0=$(vfield "$MXG" lwin0)\n'
    'MXLL=$(vfield "$MXG" lloads)\n'
    'MXMISS=$(vfield "$MXG" lmiss)\n'
    'MXPOSK=$(vfield "$MXG" lposk)\n'
    'MXPOSM=$(vfield "$MXG" lposm)\n'
    'MXPOSU=$(vfield "$MXG" lposunk)\n'
    'MXP1N=$(vfield "$MXG" lp1n)\n'
    'MXNL=$(vfield "$MXG" nloads)\n'
    'MXAI=$(vfield "$MXG" a_idx)\n'
    'MXAM=$(vfield "$MXG" a_mam)\n'
    'MXP2L=$(vfield "$MXG" p2_loads)\n'
    'MXP2P=$(vfield "$MXG" p2_p1n)\n'
    'MXIHP=$(vfield "$MXG" idx_hit)\n'
    'MXIZH=$(vfield "$MXG" idx_zhit)\n'
    'MXMHP=$(vfield "$MXG" mam_hit)\n'
    'MXMZH=$(vfield "$MXG" mam_zhit)\n'
    'MXP1S=$(vfield "$MXG" p1_stores)\n'
    'MXP1A=$(vfield "$MXG" p1_armed)\n'
    'MXP1I=$(vfield "$MXG" p1_idx)\n'
    'MXP1M=$(vfield "$MXG" p1_mam)\n'
    'MXWRAP=$(vfield "$MXG" wrap)\n'
    'MXWFAIL=$(vfield "$MXG" wfail)\n'
    'MXRTF=$(vfield "$MXG" rtfail)\n'
    'MXMIS=$(vfield "$MXG" missing)\n'
    'MXSTRAY=$(vfield "$MXG" stray)\n'
    'MXPFX=$(vfield "$MXG" pfx)\n'
    'MXNOPFX=$(vfield "$MXG" nopfx)\n'
    'MXNAMES=$(vfield "$MXG" names)\n'
    'MXPOSKI=$(vfield "$MXG" lposki)\n'
    'MXPOSMI=$(vfield "$MXG" lposmi)\n'
    'MXPOSUKI=$(vfield "$MXG" lposuki)\n'
    'MXPOSKM=$(vfield "$MXG" lposkm)\n'
    'MXPOSMM=$(vfield "$MXG" lposmm)\n'
    'MXPOSUKM=$(vfield "$MXG" lposukm)\n'
    'MXS0=$(vfield "$MXG" mam_s0)\n'
    'MXS1=$(vfield "$MXG" mam_s1)\n'
    'if [ "${MXSTRAY:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXFORM_OK (pfx=${MXPFX:-NA} nopfx=${MXNOPFX:-NA} stray=0 '
    'names=${MXNAMES:-NA} -- every tagged registry line READ: zero lines '
    'tagged IS the dense-lane law [the idx/mamba connectors never '
    'instantiate], and zero strays over zero lines is the closed form of '
    'the same law; a tagged line NO form parsed would be the '
    'silent-shortfall class [read the mx_stray lines in $D/mx_census.txt])"\n'
    'else\n'
    '  echo "R431_C_MXFORM: FAIL (stray=${MXSTRAY:-NA} pfx=${MXPFX:-NA} '
    'nopfx=${MXNOPFX:-NA} -- a tagged registry line no known form parsed: '
    'the census is PARTIALLY BLIND; read the mx_stray lines in '
    '$D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${MXWRAP:-0}" -ge 2 ] && [ "${MXWFAIL:-1}" = "0" ] && [ "${MXRTF:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXWRAP_OK (wrap=${MXWRAP} wfail=0 rtfail=0 -- THE NON-VACUOUS PROOF the census '
    'ran: the mx registry is CLASS-LEVEL, the overlay setattr-patches the connector classes at import '
    'on both TP workers regardless of instantiation -- on the dense gemma boot the classes are never '
    'instantiated and the install still proves the registry live)"\n'
    'else\n'
    '  echo "R431_C_MXWRAP: FAIL (wrap=${MXWRAP:-NA} wfail=${MXWFAIL:-NA} rtfail=${MXRTF:-NA} -- '
    'the wrap seat died or a capture raised; read $D/mx_census.txt + $D/serveC_afterbat.log)"; '
    'GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${MXAI:-1}" = "0" ] && [ "${MXAM:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXARM_OK (armed tier stores idx=0 mam=0 -- THE ABSENT-CLASS LAW: gemma4-31b has '
    'NO idx/mamba tier, the connector classes never instantiate, zero armed tier stores is the '
    'CORRECT dense form; the P1 window terms RECORDED '
    '[stores=${MXP1S:-NA} armed=${MXP1A:-NA} idx=${MXP1I:-NA} mam=${MXP1M:-NA}])"\n'
    'else\n'
    '  echo "R431_C_MXARM: FAIL (armed idx=${MXAI:-NA} mam=${MXAM:-NA} -- a PHANTOM TIER STORE on a '
    'dense gemma boot: the idx/mamba connector classes must never transfer on this model [the same '
    'defect class the MXREC gate names]; read the [r428mx] lines in $D/mx_census.txt + the engine '
    'log)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${MXLL:-1}" = "0" ] && [ "${MXMISS:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXLOAD_OK (tier loads=0 miss=0, the loaded windows '
    '[lw=${MXLW:-NA} empty=${MXL0:-NA}] RECORDED never gated -- THE ABSENT-CLASS '
    'LAW: zero idx/mamba transfers on a dense model; a window file with '
    'zero tier lines is the STRUCTURAL gemma form, never a defect)"\n'
    'else\n'
    '  echo "R431_C_MXLOAD: FAIL (tier loads=${MXLL:-NA} miss=${MXMISS:-NA} -- a PHANTOM TIER LOAD '
    'on a dense gemma boot; read the mx_census lines in $D/mx_census.txt)"; '
    'GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${MXPOSKI:-1}" = "0" ] && [ "${MXPOSMI:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXPOS_OK (posk_idx=0 posm_idx=0 -- THE ABSENT-CLASS LAW: the idx-tier position '
    'terms read zero on a dense model [no idx hits exist to carry positions]; the mam tier\'s '
    'position term is RECORDED below, never gated)"\n'
    'else\n'
    '  echo "R431_C_MXPOS: FAIL (posk_idx=${MXPOSKI:-NA} posm_idx=${MXPOSMI:-NA} -- a nonzero idx '
    'position term on a dense gemma boot = a PHANTOM TIER transfer; read the mx_census lines in '
    '$D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'echo "R431_C_MXPOSMAM (RECORDED, never a gate -- all terms read zero on the dense boot by the '
    'same absent-class law: mam loads pos=1 ${MXPOSKM:-NA} pos=0 ${MXPOSMM:-NA} posunk ${MXPOSUKM:-NA} '
    'over the loaded windows; mam stores start=0 ${MXS0:-NA} start>0 ${MXS1:-NA} whole-log)"\n'
    'if [ "${MXP2L:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXP1_OK (P2 tier loads=0 -- THE ABSENT-CLASS LAW: the first external load moves '
    'zero idx/mamba objects on a dense model; the attention-tier round trip is the r424 rt '
    'registry\'s own [rt_hit/rt_miss in the verdict]; the later-passes term RECORDED '
    'p1n=${MXP1N:-NA})"\n'
    'else\n'
    '  echo "R431_C_MXP1: FAIL (P2 tier loads=${MXP2L:-NA} armed=${MXP2P:-NA} -- a phantom-tier '
    'first-load on a dense gemma boot; read the mx_census P2 line in $D/mx_census.txt)"; '
    'GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${MXNL:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXNAT_OK (zero mx loads over every native window -- the connector-level witness '
    'of the native mode: no external object reached the engine on a native pass)"\n'
    'else\n'
    '  echo "R431_C_MXNAT: FAIL (native windows carried ${MXNL} mx loads -- a native pass loaded an '
    'external object: read the mx_census lines in $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${MXIHP:-1}" = "0" ] && [ "${MXIZH:-1}" = "0" ] && [ "${MXMHP:-1}" = "0" ] '
    '&& [ "${MXMZH:-1}" = "0" ]; then\n'
    '  echo "R431_C_MXVAC_OK (idx_hit=0 idx_zhit=0 mam_hit=0 mam_zhit=0 -- THE ABSENT-CLASS LAW: all '
    'four tier-identity terms zero on a dense model [no tier objects, no tier digests -- the '
    'vacuity question is MOOT at an absent tier; the attention-tier non-vacuity is the fm nz '
    'law\'s own gate])"\n'
    'else\n'
    '  echo "R431_C_MXVAC: FAIL (idx_hit=${MXIHP:-NA} idx_zhit=${MXIZH:-NA} mam_hit=${MXMHP:-NA} '
    'mam_zhit=${MXMZH:-NA} -- a nonzero tier-identity term = a PHANTOM TIER transfer on a dense '
    'gemma boot; read $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${MXMIS:-0}" = "0" ]; then\n'
    '  echo "R431_C_MXWINDOWS_OK (every expected window present)"\n'
    'else\n'
    '  echo "R431_C_MXWINDOWS: FAIL (${MXMIS} window files missing -- a census over absent windows '
    'is vacuous; read $D/mx_census.txt)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'MXV="loaded_win_${MXLW:-NA}_empty_${MXL0:-NA}_loads_${MXLL:-NA}_miss_${MXMISS:-NA}_posk_${MXPOSK:-NA}'
    '_posm_${MXPOSM:-NA}_posunk_${MXPOSU:-NA}_p1n_${MXP1N:-NA}_nat_${MXNL:-NA}_armed_idx_${MXAI:-NA}'
    '_armed_mam_${MXAM:-NA}_p2_${MXP2L:-NA}_${MXP2P:-NA}_p1win_${MXP1S:-NA}_${MXP1A:-NA}_${MXP1I:-NA}'
    '_${MXP1M:-NA}_wrap_${MXWRAP:-NA}_poski_${MXPOSKI:-NA}_posmi_${MXPOSMI:-NA}_poskm_${MXPOSKM:-NA}'
    '_posmm_${MXPOSMM:-NA}_pfx_${MXPFX:-NA}_nopfx_${MXNOPFX:-NA}_stray_${MXSTRAY:-NA}_mam_s0_${MXS0:-NA}'
    '_mam_s1_${MXS1:-NA}"\n'
    'echo "R431_MX_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $MXV"\n'
)

# ---- THE KVTAG CAPS GATE, THE GEMMA RE-TELL (the one kvtag gate whose
# r430 form pins tier seats: cap1 = the armed pass-1 stores' idx-tier
# gather + digest, cap4 = the mamba seed writes -- BOTH idx/mam-tier
# capture seats, ABSENT on the dense model, asserted ZERO [a nonzero =
# a phantom tier capture, the absent-class law]. cap2 = the armed
# store copy at batched_put, cap3 = the read-back at batched_get --
# STORAGE-LEVEL seats, they fire on gemma's attention objects and stay
# >=1. judged>=1 + rt=1 + bad3=0 + ranks>=2 carry unchanged [the byte
# round trip EXACT PER OBJECT, both TP ranks]. Every other kvtag gate
# in the family -- FORM / WRAP / ADAPTER / TRUE / KEYS / OPS / HITS --
# is storage-level and carries verbatim) ----
CAPS_GATE_GEMMA = (
    'if [ "${TGC1:-1}" = "0" ] && [ "${TGC2:-0}" -ge 1 ] && [ "${TGC3:-0}" -ge 1 ] '
    '&& [ "${TGC4:-1}" = "0" ] && [ "${TGCF:-1}" = "0" ] && [ "${TGJ:-0}" -ge 1 ] '
    '&& [ "${TGRT:-1}" = "1" ] && [ "${TGBAD3:-1}" = "0" ] && [ "${TGRANKS:-0}" -ge 2 ]; then\n'
    '  echo "R431_TAG_CAPS_OK (cap1=0 cap2=${TGC2} cap3=${TGC3} cap4=0 capfail=0 '
    'judged=${TGJ} rt=1 bad3=0 ranks=${TGRANKS} -- THE CAP LADDER LIVE AT THE STORAGE '
    'SEATS: cap2/cap3 fired [the armed pass-1 stores\' copy + the gets\' readback '
    'judged against the armed registry -- STORAGE-LEVEL, they fire on the dense '
    'model\'s attention objects], the byte round trip EXACT PER OBJECT [rt=1 on '
    'every judged get: bad3=0 -- the D18 mask CLOSED, one good rank can no longer '
    'hide a broken one], BOTH TP ranks read back [ranks>=2, capranks names who]; '
    'cap1/cap4 are the idx/mamba TIER capture seats -- ZERO by the absent-class law '
    '[a dense gemma boot instantiates neither tier; a nonzero term would be a '
    'PHANTOM TIER capture, the same defect class the MXREC gate names])"\n'
    'else\n'
    '  echo "R431_TAG_CAPS: FAIL (cap1=${TGC1:-NA} cap2=${TGC2:-NA} cap3=${TGC3:-NA} '
    'cap4=${TGC4:-NA} capfail=${TGCF:-NA} judged=${TGJ:-NA} rt=${TGRT:-NA} '
    'bad3=${TGBAD3:-NA} ranks=${TGRANKS:-NA} -- a STORAGE cap term 0 = that capture '
    'seat never fired [cap2 needs the armed pass-1 window: the /root/rt_p1.on '
    'flag; cap3 the gets]; cap1/cap4 nonzero = a PHANTOM TIER capture on a dense '
    'boot; judged=0 = no get of an armed-stored object; rt!=1 = THE BYTE ROUND '
    'TRIP BROKEN [the corruption the whole ladder exists to catch]; bad3>0 = a '
    'judged get whose OWN readback failed [the D18 mask class]; ranks<2 = a TP '
    'rank absent from the judged readback [capranks names who did]; capfail>0 = a '
    'capture raised)"; GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
)

