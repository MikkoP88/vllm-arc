# r275 — the e2m1-V REP-LOOP disposition capture (P6.47)

**Leg**: the byte-mirrored m4g/mkg posture capture, 3× the banked simple
face (`merge_intervals`, prompt_tok=53, max_tokens 1536, temperature 0.0
greedy, nothink, g3 skin, graph=1, ARC_MXKV_NATIVE=1) — the instrument
that separates **quality-class** repetition (V-quantization trajectory
flip) from **corruption-class** repetition (wrong bytes at reads or
writes). Launched 00:23Z 2026-11-29, `R275_DONE rc=0 00:39:29Z`,
`W14_RESTORE rc=0 00:44:02Z`.

## 1. Reproduction (the instrument's own validity)

| leg | KV dtype | r271 banked hashes | r275 fresh-boot (3×) | verdict |
|-----|----------|--------------------|----------------------|---------|
| m4g | mxfp4 (K e2m1, V e2m1) | `c01e5824b6f7` ×3 cold, ×2 in every rehit | `c01e5824b6f7` ×3, identical | **byte-exact across sessions, boots, and images** |
| mkg | mxk8v4 (K e4m3, V e2m1) | `12c0e71e5be4` (cold-1 + r1-1), `cf75d9ad1812` (rest) | `cf75d9ad1812` ×3, identical | steady state reproduced byte-exact; the rare state did not recur |

Both captures ran on a **fresh zero-initialized pool** with the
request's own tokens only — no disc, no churn, no prior generations on
either boot. Stale-byte mechanisms are structurally excluded for this
face: whatever drives the loop is present on the first generation of a
clean engine.

## 2. The loop anatomy (both lanes, same attractor class)

The raw texts (banked) show the SAME whole-conversation cycle in both
lanes: the model answers correctly ONCE, then re-emits
`<start_of_turn>user` + the original prompt VERBATIM +
`<end_of_turn><start_of_turn>model` + its own answer, repeating until
the budget (`finish=length`).

- m4g: 13 prompt restatements over 7,399 chars — a ~550-char period
  (prompt + answer); window topology `n=13 span=4.4%` is that one
  cycle seen at 3 window phases; 123 distinct windows.
- mkg: 13 restatements over 7,192 chars; top window only `n=6`,
  555 distinct windows — the same cycle, more lexical variation.
- Content is coherent code-description prose end to end. Zero
  garbage tokens, zero nonfinites, zero failed checks — nothing of
  the severe face's `HEALTH our our our`/400-nan class. This is the
  base-checkpoint turn-hallucination form (gemma4-31b is a BASE
  checkpoint — no shipped chat template) caught in a periodic
  attractor.

## 3. THE DISPOSITION — the V=e2m1 axis

The r271 battery's same-face records complete the comparative table:

| lane | K | V | simple face | loop? |
|------|---|---|-------------|-------|
| g0 (native bf16) | bf16 | bf16 | `0c1750eb4ee9` ×3 + all rehits, garble **empty** | NO |
| m8g | e4m3 | e4m3 | `0c1750eb4ee9` ×3 — **byte-identical to g0** | NO |
| mkg | e4m3 | e2m1 | bistable `12c0e71e5be4`/`cf75d9ad1812` | YES |
| m4g | e2m1 | e2m1 | `c01e5824b6f7` deterministic | YES |
| m4q / mkq / m8q (qwen) | incl. e2m1 lanes | | clean, deterministic, garble empty | NO |

Three facts decide the class:

1. **The engine chain is generation-level lossless at e4m3**: m8g's
   output is BYTE-IDENTICAL to native bf16 (`0c1750eb4ee9` both,
   cold + rehits). The shared store/read path cannot be corrupting
   e4m3 reads or the identity would break.
2. **The looping lanes are exactly the V=e2m1 lanes.** mkg isolates
   the axis: K=e4m3 (the byte-proven-clean side) with V=e2m1 loops;
   m8g (e4m3 V) does not. A K=e2m1-only lane is untested in this
   battery — V=e2m1 is the minimal shared axis, and mkg proves it
   sufficient.
3. **The static e2m1 decode math is byte-proven** (r273 voracle:
   triton=0.0000 across all 12 decode cells, all three formats, both
   seeds; the e2m1 grid + exp2(code-127) scale laws engine-true;
   FINITE4 covers all 254 finite codes) and **deterministic across
   boots** (r271 hash == r275 hash ×3 on a fresh pool).

**DISPOSITION: quality-class, NOT corruption-class.** The simple-face
REP-LOOP is gemma's greedy trajectory flipping into the base-model
whole-conversation attractor when the value bytes carry e2m1
precision — a quantization-quality signature (the r271 verdict's own
"pure quality-class REP-LOOP, no corruption signature" reading, now
with the axis, reproducibility, and fresh-pool grounds). It is not
the severe face, not state-race-driven (deterministic on a zero pool),
and not the shared engine path (m8g==g0 identity).

## 4. mkg bistability (the state-conditional record)

The mkg simple face is **bistable**: the rare `12c0e71e5be4` (6,156
chars — a shorter, earlier-terminating variant) fired on r271's
first cold generation and once in the r1 rehit; `cf75d9ad1812`
(7,192 chars) everywhere else, including all three r275 fresh-boot
runs. Attractor selection is pool-history-conditional — the same
state-conditional class the r274 close-out narrowed (first-hit vs
re-hit). The raw text of the rare state is not banked (r271 kept
hashes only); the steady-state raw is banked here ×3.

## 5. What this disposition does NOT close

- **The mkg DISC severe face stays open** — `failed_checks=4`, the
  `'HEALTH our our our'`/400-nan class on the disc cells. That is the
  corruption surface, and r276 (shipped and ready) instruments its
  exact steps: storec content readback + decxchk byte-law decode
  oracle + finiteness monitors, per lane, per cell.
- **The residual runtime doubt**: r273's byte-exactness is STATIC;
  the r274 xcheck3 existence proof showed this engine carries
  "all static sub-checks clean + runtime output O(1)-wrong" lanes.
  The simple face is dispositioned; the severe face awaits the
  runtime oracles.
- The Law-11 posture is unchanged: m8g GREEN, m4g GREEN (its
  simple-face loop now explained as quality-class), **mkg RED** —
  no cert cut until the mkg disc goes green and the precondition
  gate prints `CERT_CUT_ALLOWED`.

## 6. Rig posture

Both legs identity-verified health (gemma4-31b on `/v1/models`);
request inventory per engine: exactly 3 POST completions (the
capture runs) + GET health polls only — no foreign generation
traffic; 7 client-address GET polls in the mkg window (KV-inert).
W14 restored by the EXIT trap: `W14_RESTORE rc=0 00:44:02Z`,
`W14_HEALTH_OK 00:43:56Z`, `W14_GEN_OK` (one real generation),
health 200 at close-out. Foreign containers untouched
(vxk-arc3-builder, litellm-proxy).

## 7. Bank

`out/`: capture JSONs + raw ×3 per leg + serve logs (redacted).
`logs/`: boot outputs, launch log, w14 restore log. SHA256SUMS over
all banked files. Raw host forms scrubbed per law 8 (rig + client
substitution; 8 + 1 rig-form and 7 client-form occurrences, perl
byte-exact, `grep -rE` confirms zero raw forms remain).
