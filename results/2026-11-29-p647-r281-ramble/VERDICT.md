# VERDICT — r281: the ramble evidence-capture leg + the classification call (2026-11-29)

Purpose: the r280 battery's compare face flagged m4g/simple and
mkg/simple with REP-LOOP vs a "clean" g0 — but the batteries bank no
raw generations (hashes + flags only), so WHAT the classifier caught
was unread anywhere. This leg replays the exact longprobe simple ride
twice per lane on the same image (cert31 candidate), hash-pinned to
the battery bytes, and banks the raw comb + per-channel sha + the
window census so the classification call is made on evidence.

## Integrity gates — all green

| Lane | sha (pin = battery) | CAPTURE_SHA | deterministic | reason/content chars |
|------|--------------------|-------------|---------------|----------------------|
| m4g  | c01e5824b6f7       | OK          | True          | 0 / 7386 |
| mkg  | cf75d9ad1812       | OK          | True          | 0 / 7179 |
| m8g  | 0c1750eb4ee9       | OK          | True          | 0 / 7011 |
| g0   | 0c1750eb4ee9       | OK          | True          | 0 / 7011 |

The census reads the EXACT bytes the battery flagged (all four pins
matched). Both rides per lane byte-identical. g0 == m8g on this ride
byte-for-byte. All four rides: `finish=length`, reasoning channel
EMPTY (enable_thinking=False ride), everything in content.

## The census read (classifier's own math, on the pinned bytes)

- m4g: reploop=YES, comb_max_count=13, comb_hot=120 — the hot window
  `'vals as input and merges '` re-hits 13×; the ctx is the
  `merge_intervals` answer text cycling.
- mkg: reploop=YES, comb_max_count=6, comb_hot=2 — hot windows
  `' list of merged intervals'` (×6) / `'list of merged intervals.'`
  (×5); the ctx is the SAME answer text the clean lanes produce.
- m8g: reploop=no, comb_max_count=0, comb_hot=0.
- g0: reploop=no, comb_max_count=0, comb_hot=0 — byte-identical ride
  to m8g.

Classifier semantics (the faithful reproduction): 25-char windows
sampled at 5-char offsets; a window flags when the SAME string starts
at ≥4 grid-aligned offsets. A long-period cycle whose wording drifts
per iteration scores 0; a tight grid-stable cycle scores high. The
metric measures CYCLE SHAPE, not content occurrence.

## The structural read (occurrence count over the raw bytes)

All four lanes — g0 included — run the SAME conversational-echo
attractor on this ride: the model answers the simple prompt
correctly (3 sentences, on-topic, the `merge_intervals` algorithm),
then hallucinates `<start_of_turn>user` re-asking the same prompt,
and re-answers — 12-13 echo turn-pairs until max_tokens:

| Lane | user turns | model turns | answer opens | occurrence max (25-char) |
|------|-----------|-------------|--------------|---------------------------|
| m8g  | 13 | 13 | 14 | 14 (`e \`merge_intervals\` funct`) |
| g0   | 13 | 13 | 14 | 14 (same window) |
| m4g  | 12 | 12 | 13 | 25 |
| mkg  | 13 | 12 | 13 | 26 |

The "clean" baseline is clean ONLY under the classifier's
short-cycle rule; structurally it has the same disease at a longer
period — the wording drifts per echo turn, so no window re-hits
grid-aligned ≥4.

## The classification call (per the comparative law)

**ATTRACTOR, NOT CORRUPTION — and not a new defect class.**

1. **Same attractor as the native baseline.** The flagged content is
   the CORRECT answer to the prompt, cycled — the same
   degenerate-finish=length conversational-echo the g0 native control
   itself runs on this very ride (13 echo pairs, occurrence count 14),
   and the same REP-LOOP attractor class the battery shows natively on
   essay/code/multi for ALL FOUR lanes (g0 included). The m4g/mkg
   delta is the cycle PERIOD/GRID-STABILITY, not the disease: the MX
   mxfp4/mxk8v4 KV lanes fall into the tight grid-stable cycle form
   where the classifier's windows re-hit (13/6); m8g/g0 stay in the
   drifting long-echo form where they do not (0).
2. **NOT think-spam**: the reasoning channel is EMPTY on all four
   lanes; the loop lives in the content channel. (The think-spam
   attractor is a reasoning-channel disease; this is not it.)
3. **NOT corruption** — every corruption-objective face is green on
   the same lanes and rides: disc red=0 (24/24 cells on the r280
   battery), LP_NAN=0 + LP_N>=1 every gemma leg, T1_SEED PASS,
   garbage 15/15, kernel health 0. m8g reproduces the g0 control
   byte-identically on this exact ride. The flagged rambles are
   hash-deterministic — both rides, both images (cert30 r271 and
   cert31 r280 banked the identical m4g bytes c01e5824 @ 7399 chars):
   a state-corruption signature would drift across boots and kernels;
   a computational attractor reproduces exactly. This reproduces
   exactly.
4. **The flag is real but measures the wrong thing for a corruption
   gate.** REP-LOOP on a degenerate finish=length simple ride
   distinguishes cycle shape between KV lanes — a generation-quality
   property of the quantized lanes on a BASE checkpoint under greedy
   decode — not content integrity.

## Consequence

The compare face's simple-class REP-LOOP flag is dispositioned
ATTRACTOR-CLASS: informational for the corruption verdict when the
corruption-objective faces are green on the same lane and the native
baseline shows the same attractor on the same ride. The next rung is
the evidence-backed gate amendment (the compare face gains this rule
with this bank as its evidence) and then the cert31 close-out decision
— the Law-11 named lanes (m8g/m4g/mkg/lmc) are ALL GREEN on the
battery's corruption-objective faces, which is what Law 11 gates.

## Bank

- 30 files, 540K: per-lane raw comb (.raw + .json with per-channel
  sha + census), serve.log per leg, markers, boot, leg_env;
  logs/launch.log.
- Host-address redaction: 18 rig + 7 client occurrences across the 4
  serve.logs, byte-exact, documented in
  `results/REDACTION-2026-11-29-r281-ramble.md`; SHA256SUMS
  regenerated for those 4 entries (28/28 verify);
  `SHA256SUMS.rig` preserves the pre-redaction hashes.
- W14 restored by the EXIT trap: `W14_RESTORE rc=0
  2026-11-29T11:40:28Z` (health-200 verified live post-restore).
