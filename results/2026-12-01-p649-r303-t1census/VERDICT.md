# VERDICT — r303: the T1 census (2026-12-01)

Image: `vllm-arc:v0.30.0-b70-cert32` (the r300 candidate, unchanged
from the r301 battery). Leg: `tools/ar/r303_census.sh` (the r281
lean-leg form) + `tools/ar/r303_t1census.py` (execs the SHIPPED p647
longprobe bytes, md5 `e452d0cee4016d1d8fef5fbb59a9ce4c`, — the exact
module the battery ran). Bank `/root/build/p649/r303_t1census`,
launched `R303_BEGIN 2026-12-01T09:30:19Z`, closed
`R303_DONE rc=1 2026-12-01T09:58:52Z`. rc=1 = `CENSUS_FAIL[fpc]` on
four pin asserts — the r281-template's "the ride did NOT reproduce the
battery bytes; investigate" path; this verdict closes the
investigation. Evidence only — no gate change here (the r281 law).

## What ran

Two postures of the same image, the r301 leg envs byte-exact from the
banked `leg_env.txt` (fpc = `ARC_FP8_CONT=1`, ctrl = the same minus
the override). Posture proof held EXACTLY — the census text is only
the flagged lane's bytes because the override engaged on fpc and
stayed off on ctrl:

| markers | fpc | ctrl | r301 battery fpc |
|---|---|---|---|
| act_route_lines | 1 | 0 | 1 |
| act_impl_lines | 1 | 0 | 1 |
| mx_backend_lines | 0 | 0 | 0 |
| lmcache_lines | 7 | 7 | 7 |
| tracebacks | 0 | 0 | 0 |

Per posture: all four classes' T0 + the seed-1234 T1 pair (pinned vs
the r301-banked fpc hashes), the window census on the code T1 text,
and a 12-draw code-class T1 base rate (seed 1234 + 7001..7011, every
draw's raw text banked).

## The pin pattern (the primary finding)

| class | T0 pin (want = r301 fpc) | T1 pin (want = r301 fpc) |
|---|---|---|
| essay  | **OK** e302eafd17e8 | **OK** 7dd0dc1c446f |
| simple | **OK** 84efc84cc142 | **OK** b74924c4a80b |
| code   | MISMATCH 21cedb008f9a (2237 ch) vs a7d34c8b1646 (3506 ch) | MISMATCH 4335220e2611 vs dcd30e997792 |
| multi  | MISMATCH 49b9cc78f32d vs 57278a5db648 | MISMATCH 998d6ba98aa4 vs bd5ab831ec77 |

- essay and simple **byte-reproduce the battery's draws across boots
  — including the SAMPLED seed-1234 T1 pair** (7dd0dc1c446f /
  b74924c4a80b): the boot's generation machinery is deterministic and
  the engine reproduces the battery's exact bytes wherever the class
  is boot-stable.
- code and multi drew **coherent, garble-clean, different-length**
  texts on the fresh boot — on BOTH the greedy (T0) and sampled (T1)
  paths, `seed_identical=True` within boot everywhere.
- The class boundary is not T0-vs-T1: it is essay/simple-stable vs
  code/multi-divergent.

## The divergence resolved: the banked cert6-era law

The exact phenomenon is banked from the p618b-repro campaign
(2026-11-03, `results/2026-11-03-p618b-repro/PROBE-NOTES.md`,
"diag-fp8" section) — **on the DEFAULT fp8 lane, four cert
generations before the override existed**:

> fp8 [code]/[multi] COLD outputs differ ACROSS boots
> (441e29854e32@2239 vs f9192d849270@2004; 0627e973e7b1@1096 vs
> 2243a4099b6f@1052) while essay/simple are boot-stable —
> boot-level numerical non-determinism (fp rounding near-ties;
> within-boot identities all hold). Bounds what byte-identity can
> mean: guaranteed within a path/boot, never across boots.

The r303 census re-observed the identical class boundary on the fpc
posture (and the fresh-boot code draw 21cedb008f9a@2237 lands in the
same char band as the cert6-era draws 441e29854e32@2239 /
f9192d849270@2004 — the near-tie family). Within-boot identities held
everywhere on every r301/r303 boot. The pinned-byte capture therefore
could not have reproduced the battery's code/multi bytes by
construction — the pin design over-transferred the r281 form (greedy
boot-stable draws) to divergent-class sampled draws. What the census
banks instead is the base rate, the trip-mode bytes, and the
genealogy — the correct evidence for a divergent class.

## The base rate (the r283-form condition (c)): NOT elevated

| posture | n | REP-LOOP hits | hit seeds |
|---|---|---|---|
| fpc (override ON)  | 12 | **0** | — (seed 1234 drew CLEAN this boot) |
| ctrl (default fp8) | 12 | **2** | 7003, 7009 |

The override lane is not elevated vs the default lane — on this
sample the DEFAULT lane trips more. The battery's single flagged draw
(fpc seed 1234) is a per-boot lottery event, not a lane property.

## The trip-mode classification: coherent enumeration, not degeneration

The two flagged ctrl draws (raw text banked, `ctrl/t1s7003.raw`,
`ctrl/t1s7009.raw`, ~2.2k chars each, `max_count=4` windows) are
**coherent, structured API summaries of the prompt's own repetitive
source material**. The code prompt (`build_code(3300)`) contains 73
template-identical `helper_N` functions by construction; a correct
summary enumerates them — "`helper_1: stride=1, slice [::1],
multiplier=2`" / "- `helper_2`: stride=2, 2%5=2 → step=2 ✓
(`rows[::2]`)" — and those enumeration lines repeat 25-char windows
≥4×. The p618 notes predicted exactly this ("the probe's source text
is deliberately repetitive, so the fp8 baseline must confirm the
detector stays clean there"). Both flagged draws carry natural
structure (markdown headers, a documented improved function,
`finish=length` on a 768-token budget) — no JUNK, no BLEED, no
attractor-style locked cycles (the cert6-era TQ Class-B attractors
repeated windows at counts far above 4 with 4.6k-char degenerate
overrun; these draws are half that length and stop enumerating).
All fpc census draws (T0, T1 pair, 12 base seeds) are garble-clean;
spot reads confirm the same coherent API-summary form.

## The historical precedent: the flag predates the override

The code-class T1 REP-LOOP trip on the qwen fp8 lane is banked from
the cert6 era, on the DEFAULT lane: `diag-fp8` t1 =
`e01cd709fd8b` `['REP-LOOP']`, `fp8v3` t1 = `c186db43e1d8`
`['REP-LOOP']` (both in `results/2026-11-03-p618b-repro/rig/`). The
r280 and r301 gates gate `t1_garble` byte-identically — the r301 fpc
RED is the **first qwen-fp8-lane leg ever exposed to the consistent
gate** (r280's qwen suite legs were MX-KV lanes, whose T1 draws were
clean), and the lane it exposed carries a documented lottery.

## Classification

**KNOWN-CLASS sampling lottery.** The r301 fpc RED's single failed
check (`t1_garble: ['REP-LOOP']` on the code class) is a coherent
enumeration trip of a deliberately-repetitive prompt at temperature
1.0 — a per-boot/per-seed lottery with (i) a direct pre-override
precedent on the default lane (cert6 era, banked), (ii) a
not-elevated override-vs-default base rate (0/12 vs 2/12), (iii)
byte-reproduction of the battery's draws on every boot-stable class
(essay + simple, greedy AND sampled), and (iv) every
corruption-objective face green on the r301 battery (T0 clean +
hash-stable across 3 cycles + 3 churn rehits, garbage 15/15,
LP_NAN=0, kernel health 0, codewords OK, T1_SEED PASS). NOT an
override corruption signal.

## Disposition

The r304 amendment is EARNED by this evidence: the T1-garble
disposition rule lands in the gate's longreturn summary (the r283
form — fail-loud conditions, never a silent pass; the census bank is
the required evidence artifact; the negative control — missing
evidence keeps the original RED) and the verdict replays on the r301
bank → the cut decision. Every condition the r301 VERDICT set for the
census is satisfied by evidence, not assumption.

## Posture

- W14 restored by the EXIT trap: `W14_RESTORE rc=0
  2026-12-01T10:03:26Z` (health-200 at 10:03:19 + one real
  generation — log `/root/build/logs/w14_restore_r303.log`).
- **cert31 remains the certified release** until the r304 replay
  prints `CERT_CUT_ALLOWED`.
- Host-address redaction: 16 occurrences (1 rig + 7 client per
  serve.log, the `r<leg>` pattern) — byte-exact python pass,
  newline counts preserved; the leg's own manifest preserved as
  `SHA256SUMS.rig` (pre-redaction anchor); the two changed entries
  regenerated in `SHA256SUMS` (48 unchanged entries verified).
  `results/REDACTION-2026-12-01-r303-census.md`.

Fill provenance: every read above is grepped from this bank's own
bytes (`census_fpc.json` / `census_ctrl.json` / `census.out` /
`markers.txt` / the raw `.raw` draws / `logs/launch.log`) and the
named historical banks — the genealogy hashes from
`results/2026-11-03-p618b-repro/` and
`results/2026-12-01-p649-cert32-battery-r301/`.
