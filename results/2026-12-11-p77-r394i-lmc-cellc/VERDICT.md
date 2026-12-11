# VERDICT — r394i: THE CELL-C FM2/FM3 LIVE SEAM PROOF (THE SEAT-FIXED RE-LEG)

**Leg**: r394i_lmc_cellc_p74r.sh, launched 2026-12-11T20:47:46Z (attempt 2),
verdict **2026-12-11T21:13:17Z**. Image `vllm-arc:v0.30.0-b70-p74r` (the
r413 build — the SAME image bytes as the r394h leg; zero image change).
Model `qwen4-35b-a3b-fp8`, TP2, ARC_LMC=1, ARC_SPEC=3, ARC_GRAPH=1, kv
fp8_e4m3, idx fp8, PLE 15g. The probe: the **r416 SEAT-FIXED overlay**
(`r416_probe_det.py`, md5 `eb7a54157215e5c90bc9b72cd5237bbe`) mounted
container-layer via ARC_PD_LMCDIAG_DET — the image bytes untouched.

**THE HONEST VERDICT: RED, GATE_FAIL=3 — WITH THE LEG'S DELIVERABLE
ACHIEVED AND ALL THREE FAILS ROOT-CAUSED.** The three FAILs: the
churn-cell score gate (the KNOWN-OPEN p2-SALAD consumer class re-firing,
the expected honest shape, p2_ct=479 vs r394h's 512 — the same class);
C_FM2 (the store-side compare, 708/714 — the sporadic contiguous-run
class, decomposed below); C_EXTHR (a METER defect — the gate pattern's
substring collision, the intent PROVEN by the banked non-zero lines).

---

## 1. THE SEAT CONVICTION CLOSED LIVE — the r394h probe-seat defect is FIXED and PROVEN

The r394h leg convicted C_FM2/C_FM3 as a probe-seat defect: the stock
connector invokes `device_ops.multi_layer_kv_transfer` — the DeviceOps
**INSTANCE** attribute, which the fork's own e01 wheel patch re-pins at
ensure_native — while the r394h probe wrapped the torch_ops **MODULE**
attribute the live call never reads: `[fmwrap] installed shadow=True`
x3 with ZERO `[fm2]`/`[fm3]` captures while `[r43xfer]` x2 + loads x2
proved the shadow transfers RAN.

**This leg closes it live:**

- `[fmwrap] installed seat=instance shadow=True` **x3** (TP0 + TP1 +
  EngineCore), `module=0 pending=0 probe_fail=0` — the wrap installed
  at THE INSTANCE SEAT, the live route the stock caller walks.
- **fm_captures=739** (fm2=714 + fm3=22 + 3 seat announces) vs the
  r394h leg's ZERO — the captures FIRE at the fixed seat.
- The re-homed presence gates ALL GREEN on the probe cell's own log:
  `[r43kvfmt]` x2 + `strided=True` x2 + `form=dim1rec` x2 + `[r43xfer]`
  x2 — the fix chain ENGAGED under the probe; SEEDDROP quiet (zero
  glue drop-warnings); SEEDGUARD quiet (zero Mamba-seed raises).

## 2. THE LOAD-SIDE SEAM PROVEN BYTE-TRUE LIVE — FM3 22/22

**`R394I_C_FM3_OK`: x22 load transfers, ALL byte-true** —
`[fm3] H2D layers=11/11 views=11/11 n=1152 form=ptrs fails=[]` on every
line. The load-side misplacement class is ABSENT at the seam, live:
the written pool rows == the source bytes, every layer, every view.
This is the live twin of the r414 offline round-trip proof (17/17) —
and it carried the r416 overlay's full capture machinery through the
real engine path with the workers surviving.

The loads themselves: **2 load events** (both TP ranks,
`attn=12672 idx=12672` — the idx==attn LOADEQ contract holds on every
event), external full (the pool churned past LRU: 402,566 tokens vs
the 316,888-token pool — the eviction margin reached, 30 store events
banked), and the instrument's vacuity control green (0 loads pre-pass-2).

## 3. THE HONEST FM2 FINDING — 708/714, the sporadic contiguous-run class

Six of 714 store-side compare lines carry EQ failures:

| count | rank | fails |
|---|---|---|
| 3 | TP0 + TP1 | `layers=6/11` — `L6 L7 L8 L9` |
| 2 | TP0 + TP1 | `layers=1/11` — `L1 L2 L3 L4` |
| 1 | TP1 | `layers=10/11` — `L6` |

**The decomposition (the line structure is the evidence):**
sporadic (6/714 — a deterministic layout bug fails deterministically),
contiguous layer RUNS (L1–L4, L6–L9 — a sweep, not scattered singles),
views=11/11 clean on every line (the metadata/layout is right), both
ranks, `form=ptrs n=1152` identical to the clean lines. The leading
class: **the concurrent-writer race on the probe's ground-truth read**
— the churn engine is WRITING KV into the live pool while the probe
re-reads the source rows for the compare; a write sweep touching
consecutive attn tensors shows as a contiguous EQ run. The r414
offline proof (17/17 clean) ran the same transfer ops with NO
concurrent writer; the live path has one. This is a probe-instrument
class (TOCTOU on the ground-truth read), not evidence of engine
corruption.

**The honest caveat, recorded**: the frozen-snapshot compare is
required to FULLY exonerate the stored bytes — the next r416-overlay
iteration freezes the source rows to a side buffer BEFORE the copy
and compares the bundle against the frozen snapshot (never the live
buffer). Until that leg, the store-side race stands as the leading
class AND as a store-side candidate input to the p2-SALAD hunt
(alongside the r409b consumer set — the r394h isolation convicted the
consumer on the strength of the offline seam proof; the live fm2
evidence honestly re-opens the store side as a candidate until the
frozen-snapshot compare decomposes it).

## 4. THE EXTHR METER DEFECT — the FAIL stands as gated, the intent PROVEN by the banked bytes

`R394I_C_EXTHR: FAIL (every External prefix cache hit rate line reads
0.0%)` — **the gate pattern is defective, inherited verbatim from the
r394h original** (`r394h_lmc_releg_p74r.sh:1818`):

```bash
... | grep -v "rate: 0.0%" | head -1 ...
```

The vLLM logger line carries BOTH hit-rate fields on ONE line:
`... Prefix cache hit rate: 0.0%, External prefix cache hit rate:
2.9%` — the `-v` pattern matches the NATIVE prefix field and kills
EVERY logger line, including the lines whose EXTERNAL field is
non-zero. **Latent at r394h** (cell A's window was genuinely all-0.0%
external — the gate's verdict happened to be correct there; the
substring collision never fired on a line that mattered), **exposed
here** by cell C's real non-zero lines.

The gate's INTENT — the external accounting ticks NON-ZERO, so the
load-side gates are not vacuous — is **PROVEN directly by the banked
bytes**: `serveC_final.log` carries **7 non-zero
`External prefix cache hit rate: 2.9%` lines** (grep
`"External prefix cache hit rate: [1-9]"`). The FAIL stands as gated
(honest record); the correct pattern for every future derived runner
is `grep -v "External prefix cache hit rate: 0.0%"`. No re-leg: the
answer is in the banked bytes.

## 5. THE FIRST-ATTEMPT RECORD — the honest set -u death

Attempt 1 (launched 20:26:32Z) booted GREEN (health + identity +
pool read + churn target) and died hard at the cell-A global preserve:
`line 1213: CHURN_CUM: unbound variable`. The r394i derivation excised
cells A+B; its census claimed the cellA guards were no-ops — true for
the ARTIFACT copies (`[ -f ]`-guarded), **wrong for the bare global
preserves** (`CHURN_CUM_A=$CHURN_CUM; ...` reads four cell-A-set
globals under `set -u`). The fix landed in the DERIVATION TOOL (the
r409b law — never a runner edit): a new count-asserted needle
`PRESERVE_OLD -> PRESERVE_NEW`, the four bare reads become
`:-NA`-guarded. The runner re-derived (md5 `463821d8...`), the
derivation diff re-banked. Attempt-1 evidence preserved
(`attempt1_leg.log`, `attempt1_markers.txt`, `attempt1_bootC.txt`).
The EXIT trap restored W14 cleanly on BOTH attempts (rc=0).

## 6. The full gate ledger

GREEN: MANIFEST quintet + the LMC kit set (r410 adapter `1c4ae5e9` +
r412 detector `ed68d379` + HMA connector) / SERVESCRIPT (`c02fa7a2`,
zero serve delta) / NLAYERS 40 / MTPCFG 1-layer draft / FACOUNT 10 /
PLESTORE / **OVERLAY (the r416 seat-fixed bytes at `eb7a5415`)** /
W14_STOPPED / **C_BOOT (health-200 21:01:55Z) + C_IDENTITY** /
CHURNSTORE x30 / **LOADVACUITY 0 / CHURNLOAD 2 / LOADEQ** / the
churn arithmetic (pool 316,888 -> target 396,110 -> cum 402,566) /
**C_FMWRAP seat gate (instance=3 module=0 pending=0 probe_fail=0)** /
**C_FM3 22/22** / KVFMT+FORM+XFER presence x2 each / SEEDDROP quiet /
SEEDGUARD quiet / **C_TRACEBACK 0** / RAM oom_lines=0 / KHEALTH
kernel_fault_lines=0 / **W14_RESTORE rc=0** (health-200 + one real
generation; foreign containers untouched; the rig never left on an
arc image).

RED (all root-caused above): **A_CHURNSCORE** (p1 coherent answer=1001
vs p2 class=SALAD nonascii=192 distinct=5 trans=32 p2_ct=479 — the
KNOWN-OPEN consumer class, the expected shape) / **C_FM2 708/714**
(the sporadic contiguous-run class; the frozen-snapshot compare named)
/ **C_EXTHR** (the meter's substring collision; intent proven by the
7 banked non-zero lines).

## 7. The bank

- The full leg corpus: `leg.log`, `markers.txt`, `bootC.txt`,
  `fm_capture_lines.txt` (739 capture lines), `serveC_final.log` (the
  probe-cell serve log, docker-cp'd, **born-redacted BOTH address
  classes: 8 main-LAN + 7 container-bridge byte occurrences, binary
  bytes.replace, zero residue** — see
  `results/REDACTION-2026-12-11-p77-r394i.md`), the cellC_* churn
  corpus (pass1/pass2 outputs, cum, hitrate, store lines, load-event
  lines, spec metrics, probe sha), `kv_pool_cellC.txt`, the RAM
  snapshots, `oom_scan.txt`, `kernel_faults.txt`, `w14_restore.log`,
  and the attempt-1 trio (the honest first-run death record).
- `as_run_tools/`: the as-run runner (`r394i_lmc_cellc_p74r.sh`,
  md5 `463821d8...`), the derivation generator
  (`r394i_make_runner.py`), the r416 seat-fixed overlay
  (`r416_probe_det.py`), and the derivation diff — all md5-identical
  to the tracked set.
- The runner is a DERIVED artifact (the r409b law): generated from the
  banked r394h as-run by the tracked generator; the derivation diff
  banks the excision (cells A+B per the improvement-convergence law:
  their verdicts are banked on this same image at r394h) and every
  needle edit.

## 8. NEXT (the standing chain)

The p2-SALAD hunt on THESE captures (the r409b consumer candidate set
+ the NEW store-side candidate input from the FM2 decomposition + the
frozen-snapshot compare capture point in the next overlay iteration +
the EXTHR pattern fix in every future derived runner) -> the EXTHR
window-accounting capture point + the MIX1 CPU-LRU class -> the
per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8
churn-cell load proof (the zero-ring expectation) -> the NEW gemma LMC
leg (the excluded-layer register census + the gemma skin law) -> the
multimodal + compile-lane rungs -> P7.8 the faces battery (the
pre-upgrade baseline) -> **P8 the v0.33.0 base upgrade (P8.0–P8.6)**
-> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED
all-models precondition, ON THE UPGRADED BASE) -> P7.10 the
docs-currency final phase (the LAST phase).
