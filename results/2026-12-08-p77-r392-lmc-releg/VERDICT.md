# r392 — the P7.7b LMCache re-leg, cell A honest RED (the r390 sizing defect located at its first runtime execution)

DATE: 2026-12-08
IMAGE: vllm-arc:v0.30.0-b70-p74j (built r391 — p74i 62e9c60c + the
1-file repaired-kit overlay of 12c3fd7c; installed kit md5 f080d912;
manifest + kit md5 + serve build c02fa7a2 all preflight-verified)
RUNNER: tools/ar/r392_lmc_releg_ab.sh (md5 3986995f, shipped + verified
byte-identical on the rig; banked here byte-exact)
LEG HOME: /root/build/p77_r392_lmc_releg (tar md5
a293f180438be7824fa44fb84e0bb1d2, verified both sides in SEPARATE ssh
calls; 146 members)

## THE VERDICT (re-derived from the banked bytes)

**R392_LMC_VERDICT RED GATE_FAIL=18** — re-derived from the banked
leg.log (59 `_OK` markers, 18 `: FAIL` markers) because the runner
itself died at its tail (see the runner-instrument section below): all
18 FAILs are the cell A boot-death cascade; cell B is GREEN end-to-end
and proves the image. The leg's REAL deliverables stand:

1. **THE R389 WALK REPAIR IS LIVE-PROVEN on the first real boot** — the
   lines that NEVER fired in r388 all fired, x2 TP ranks
   (serve.log :369-:371, :386-:388):
   - `LMCache compressed idx layers: 11 (third cache class; block=1152
     head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)` — the
     per-layer wrapper walk classified the compressed QSA idx cache
     (the r372 fp8 idx posture recorded in the census), the MLA third
     class BEFORE the Full/Sliding subclass trap;
   - `Hybrid model: forcing lmcache chunk_size 1024 -> 1152 (mamba
     tokens_per_page)` — the hybrid chunk clamp;
   - `LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5
     fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)`
     — the metadata carries the TRUE hybrid walk: the r388 dense-fallback
     form `kv_shape=(41, 2, 1024, 1, 256)` is GONE (banked
     pass-by-absence count 0), the p628 uniform-row raise never fired.
2. **THE MERGED MAMBA ENGINE BUILT** (serve.log :409/:412):
   `Mamba engine CPU pool scaled 16 GB -> 8 GB (ratio=2,
   page_bytes=589824, tokens_per_page=1152 layers=31)` — the r387
   max->pad->inject chain held at runtime (GDN + PLE at the IDENTICAL
   padded page, merged into ONE engine, zero differing-geometry
   raises). The r390 idx engine construction follows it in program
   order — the boot advanced EXACTLY one site further than r388.
3. **THE LOCATED DEFECT — the r390 pool sizing, first-ever execution**
   (serve.log :454, both TP workers, ~3 min into the boot):
   `ValueError: arc r390: cannot size the idx pool: the main engine
   kv_dtype torch.uint8 carries no element_size` at
   vllm_v1_adapter.py:1925. Root cause: **torch.dtype objects carry NO
   `element_size` on this wheel's torch (2.13.0+xpu)**; the guard
   `hasattr(kv_dtype, "element_size")` tripped on
   `metadata.kv_dtype == torch.uint8` — the fp8-KV storage dtype under
   the r370-established champion fp8 main-KV posture. The latent twin at
   :1941 (`_idt.element_size()`) would have fired next. FIXED in the
   sibling increment r393 (the `itemsize` int attribute, probe-proven
   on the p74j image BEFORE the fix shipped: uint8=1, bfloat16=2,
   float8_e4m3fn=1; bank `results/2026-12-08-p77-r393-itemsize-fix/`).
   The two other `element_size()` sites in the kit are TENSOR calls
   (:1186, :2437) — real on tensors, untouched.
4. **CELL B GREEN END-TO-END — the control proves the image and the
   posture** (18 `R392_B_*_OK` markers, zero B FAILs): identity OK,
   W13b armed banner x2 (the r386 record), the fused path held (ZERO
   :120 fallback lines), speculator capture x2, spec args 4/4,
   ZERO Quantized lines, **pool 323,205 tokens EXACTLY the r386/r388
   record**, the 3-prompt battery PROMPT_OK 262/225/287 LP_NAN 0
   (byte-count-identical to the r386 generations — the r384 determinism
   law holding across the image delta), acceptance IN the r383 band
   (mean 2.59, pos1 0.864, avg 53.1%), the LMC-absence proofs all
   zero (KVTIB/REGNB/HYBIB/IDXWALKB/IDXREGB/LOADEVB/STOREWB = 0),
   champion axes + environ census green. **Cell A's death is
   LMC-specific: the p74j image, the champion posture, the spec+graph
   lane, and the mamba half of the LMC path are all proven.**
5. **THE CENSUS RE-DERIVATIONS for the re-leg** (recorded bytes, the
   r387 expectations corrected — the derivation's assumption broken,
   honestly recorded): the walk census says **idx layers=11** (not 10 —
   the MTP draft layer's own QSA indexer is the 11th compressed
   cache), the hybrid mode says **attn layers=11 mamba layers=31**
   (not 10/30 — the draft's attn + the PLE short_conv spec ride the
   classes; 30 GDN + 1 PLE = 31 mamba, fa_gidx=5 with
   mamba_gidxs=[0,1,2,3]). Two of the 18 FAILs are exactly this class:
   MAMBA_CENSUS and IDXWALK grepped the r387-derived 10/30/10 forms
   while the lines FIRED with the recorded 11/31 — **substance GREEN,
   form stale**; the r394 runner re-derives all four census gates
   (CENSUS/MBMERGE/IDXWALK/IDXREG) from these recorded bytes.
6. **THE CELL A POOL RECORD** (kv_pool_cellA.txt): the pool line
   printed 316,888 tokens BEFORE the connector death — EXACTLY the
   r388 figure (the GPU-side arithmetic precedes the connector init;
   the A/B record ab_pool_delta=-6,317 matches r388; the idx engine's
   CPU pool would have been the NEXT consumer — its cost re-records at
   the re-leg).

## The runner instrument defects (honestly recorded)

- **The tail death**: `r392_lmc_releg_ab.sh: line 1348: STORES1:
  unbound variable` — the A/B record block's
  `store_lines=$STORES1` reference is unguarded under the runner's
  `set -u`; cell A died at boot so the churn cell early-returned and
  STORES1 was never set. The script died AFTER every gate had been
  evaluated and AFTER the A/B diff/acceptance lines printed, but
  BEFORE the verdict line — so the verdict above is re-derived from
  the banked markers (the r386 BARGS precedent: no re-run spent; every
  capture point is already recorded). The EXIT trap fired the W14
  restore correctly on the script death: **W14_HEALTH_OK
  2026-12-08T20:32:03Z + W14_GEN_OK, rc=0** (w14_restore.log, banked).
  The r394 repair: `${STORES1:-NA}` (the same self-review class as the
  prior segment's CHURN1_FULL/CHURN2_FULL fix — this ref slipped it).
- **The lost tail gates**: the traceback/oom/khealth hygiene section
  never executed. Re-derived from banked bytes where lawful: cell A's
  serve log carries the r390 traceback (the located defect's OWN
  record — count 3 sites, the raise + the two cascade reprints), cell
  B zero tracebacks, zero oom lines; the kernel-health evidence is the
  post-leg W14 restore serving GREEN (HEALTH_OK + a real generation —
  a wedged GPU cannot serve) plus zero Engine-reset/devcoredump in the
  leg window.
- **The stale census forms** (item 5 above): MAMBA_CENSUS/IDXWALK/
  CENSUS/IDXREG pinned the r387-derived 10/30/10 numbers; the r394
  runner carries the recorded 11/31/11 forms.

## The bank

144 leg files (both cells' captures + the churn corpus + the markers +
the as-run leg.log + the W14 restore log) + the three as-run tools
byte-exact (r391_build_p74j.sh aab6bf69, r391_ship_p74j.sh 06566d92,
r392_lmc_releg_ab.sh 3986995f) + VERDICT + SHA256SUMS. The serve logs
carry the mq_connect_ip rig-literal class (3 lines across 3 files) —
the born-redaction pass applied byte-exact (binary-mode python,
counts 3/3, residue zero; note
`results/REDACTION-2026-12-08-p77-r392.md`). The uvicorn client lines
are loopback (in-container probes) — not a class this leg.

## NEXT

r393 (the kit itemsize fix) commits, then the **p74k image build**
carrying the fixed kit (the improvement-convergence law), then the
**r394 re-leg**: the r392 runner with the pins updated (p74k, the r393
content commit, the new kit md5 886a2f89) + the four re-derived census
forms (11/31/11) + the STORES1 guard — the churn-cell gate (pass 1
store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0,
external full, THE LOAD FIRES — the first actual LMC retrieval on any
lane) + the acceptance windows in the r383 band. Then the multimodal +
compile-lane rungs, P7.8 the faces battery, P7.9 cert (the WIDENED
all-models precondition), P7.10 the docs-currency final phase (the
LAST phase).
