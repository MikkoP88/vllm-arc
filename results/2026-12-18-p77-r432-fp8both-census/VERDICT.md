# R432 VERDICT — GREEN (the fp8-both LMC cell census)

**Class**: the r387 read-only research leg over BANKED bytes — NO rig
contact, NO GPU allocation, NO serve, NO engine boot, W14 untouched
throughout. The 2026-12-18 FP8-BOTH LMC RE-PLAN directive (law 12) made
the fp8-both matrix the CURRENT queue; this census resolved, from banked
bytes alone, which cells are already green and which legs remain — the
design for the whole fp8-both rung derived entirely from recorded values
BEFORE any GPU spend.

## The census method (every claim pinned to source bytes)

`tools/ar/r432_fp8both_census.py` — read-only over three banks
(`results/2026-12-01-p649-cert32-battery-r301/`,
`results/2026-12-15-p77-r429-kvtag-ladder/`,
`results/2026-12-18-p77-r431-gemma-lmc-parked/`): 21 byte needles, each
self-verified at run time (exit 1 on any miss — the generator-authoring
laws: never a retype, every classification line points at a byte-exact
capture in `evidence/`). The one NEGATIVE claim (the ctrl load-path face
never ran) is proven by TWO readers: the ctrl bank holds no
`aa_times.txt` retrieval-face file (directory evidence) AND its battery
corpus carries no retrieval-face line (corpus evidence). The emitted
captures round-trip byte-exact: every file re-read as bytes, strict
utf-8, zero CR, decoded == the string composed from the source needles.

## THE SIX-CELL CLASSIFICATION (census.txt, byte-derived)

| model | cell | state | the banked evidence |
| --- | --- | --- | --- |
| qwen3.8 | weights-fp8 x LMC | GREEN | the r301 `lmc` lane (Law-11 named lane): quant fp8 + LMC ON at kv mxfp4 (the P-H4 posture-aware gate, interop-live), warm/cold retrieval face green (t1 6.21 s -> t2 1.88 s, retrieve 4->4), battery green — `evidence/qwen38-lmc-lane.txt` |
| qwen3.8 | kv-fp8 x LMC | NEEDS LEG | the r301 `ctrl`+`fpc` legs prove the BOOT posture (ARC_LMC_MX_POSTURE gate=on kv_dtype=fp8_e4m3, connector initialized, lmcache_lines=7, tracebacks=0, battery green) but the LOAD-PATH validation face never ran at fp8_e4m3 — `evidence/qwen38-ctrl-fp8kv-bootposture.txt` |
| qwen4 | weights-fp8 x LMC | GREEN | r429: the fp8 checkpoint + ARC_LMC=1, the lane's first full LMC leg — ops 1278 (store 970 / lookup 182 / retrieve 126), hits 140, cap ladder judged=1 rt=1 (stored digest == retrieved bytes), battery HELD-NONINF — `evidence/qwen4-r429-fp8both-cells.txt` |
| qwen4 | kv-fp8 x LMC | GREEN | the SAME r429 leg: `kv_cache_dtype: fp8_e4m3` EXPLICIT in the serve args, the whole load-path family green AT fp8_e4m3 — one posture validates both cells (the weights cell and the KV cell ride one boot) — `evidence/qwen4-r429-fp8both-cells.txt` |
| gemma | weights-fp8 lane / kv-fp8 lane | EXISTS | the r301 `g0` control leg IS the posture: online `--quantization fp8` over the BASE `/models/gemma4-31b` + `kv_cache_dtype: fp8_e4m3`, battery GREEN; every gemma lane runs online-fp8 weights (m8g/m4g/mkg differ only in KV dtype) — `evidence/gemma-g0-fp8both-lanes.txt` |
| gemma | weights-fp8 x LMC + kv-fp8 x LMC | NEEDS LEG (ONE leg covers both) | never run: the r431 leg ran the m8g lane (kv mxfp8) and PARKED at launch-6 (fixes committed f08a9e53, on-rig validation deferred); the committed r431 machinery (caller-coherent registry + reseat) is LOAD-BEARING — gemma's shared-pool two-geometry KV layout is KV-dtype-independent — `evidence/r431-m8g-park-carried.txt` |

## The plan-phrasing resolutions (the census's answers)

1. **qwen4**: the plan's conservative "needs its validation leg" phrasing
   is RESOLVED BY THE CENSUS — r429 IS that leg (one boot, explicit
   fp8_e4m3 + ARC_LMC=1, the full load-path family: rt_store 714 /
   rt_load 22 / loads 504 / miss 0). BOTH qwen4 cells are GREEN by
   r429's own banked verdict; no qwen4 leg is owed for the matrix.
2. **gemma**: the plan's "NEW LANES REQUIRED" splits in two — the fp8
   LANES already exist (g0 IS the posture, battery green, certified
   default KV dtype); what does NOT exist is the fp8-posture x LMC
   combination. ONE leg covers both gemma x LMC cells (the r429
   one-posture precedent: one boot carries weights-fp8 and kv-fp8).
3. **qwen3.8**: the one true remaining cell is kv-fp8 x LMC — the boot
   posture is already proven at this exact combination (ctrl + fpc), so
   the r433 leg is a validation leg (the load-path face), never a
   bring-up leg. Expected green: fp8 is not an MX lane (no
   ARC_LMC_MX_REFUSED class).

## The honest authoring-defect record (found and fixed BEFORE the bank)

1. **THE CP1252 CAPTURE-CORRUPTION DEFECT**: the first emit wrote the
   evidence captures with the Windows default encoding — every banked
   em dash (utf-8 `E2 80 94`) silently transcoded to cp1252 `0x97`, a
   mangled capture that still "looked" fine in a terminal. Root-caused by
   byte inspection (0x97 where the sources hold E2 80 94); fixed at the
   authoring source: strict utf-8 reads (a dirty source bank fails
   LOUD, never a silent replacement char), EXPLICIT `encoding="utf-8"`
   writes, and the byte round-trip self-check that now fires on exactly
   this class (strict decode + zero CR + decoded == authored, all six
   emitted files). The regenerated bank is proven clean: em dashes
   byte-exact, zero 0x97, zero CR, zero U+FFFD.
2. **The lint round**: ruff F841 (the extracted `lmc` leg row was
   checked then discarded — it now rides the qwen3.8 evidence capture as
   the lane-GREEN proof, the honest fix, not a deletion) + 8 x E501 on
   the census rows — eliminated content-neutrally by the literal
   re-split, PROVEN byte-neutral: census.txt md5-identical across the
   re-split. Ruff All-checks-passed over the tool.

## Hygiene

Born-CLEAN, no redaction pass owed: the census emits bank paths and
byte-derived captures only — no serve logs, no engine lines, no host
addresses. All emitted files utf-8, LF-only. The tool is idempotent
(two consecutive regens byte-identical across all six files). W14
untouched throughout (zero rig contact — the r387 class).

## THE REMAINING LEGS (the fp8-both current queue, from the census)

1. **r433 — the qwen3.8 kv-fp8 x LMC validation leg**: the cert32
   image, the lmc lane's own battery (the warm/cold retrieval face + the
   lmcache-lines posture census + the disc/battery faces) at
   `ARC_KVDTYPE=fp8_e4m3` + `ARC_LMC=1`. A RIG leg: local whole-runner
   validation first (the pre-rig directive), separate ship/launch ssh
   calls with md5 verify, W14 CLEAN restore after.
2. **r434 — the gemma fp8-both x LMC leg**: the g0 posture
   (online-fp8 weights + kv fp8_e4m3, the gemma skin) + `ARC_LMC=1` +
   the r431-committed overlay shipped (the caller-coherent registry +
   the reseat, f08a9e53; runner 6e062bec / ship 22cc257b). Doubles as
   the r431 fix bytes' FIRST on-rig live validation — the fp8-both
   queue pulls the P8.5 resumption class forward onto the fp8 lane.
3. **The P7.9 enumeration amendment**: the law-11 cert-cut set names
   the fp8-both seats per model (qwen3.8 kv-fp8-lmc joins lmc; gemma's
   fp8-both lane + the two new x LMC cells; qwen4's two cells already
   green in its lane's validation set).

NEXT: r433 — the qwen3.8 kv-fp8 x LMC validation leg, authoring first.
