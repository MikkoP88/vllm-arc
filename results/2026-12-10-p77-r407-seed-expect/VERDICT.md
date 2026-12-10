# VERDICT — r407: the load-side seed-expectation fix — WRITTEN + PROBE-PROVEN GREEN (19 gates)

**The defect** (the SEVENTH first-execution defect, located live by the
r394e leg at 2026-12-10 13:49:47Z, one second after THE FIRST LOAD EVENT
any lane ever fired — see `results/2026-12-10-p77-r394e-lmc-releg/`):

```
RuntimeError: Mamba seed size 17399808 != expected 17776640
for req cmpl-9412e05cc6225634-0-8b261bf3   (x2 TP ranks)
```

**The site**: `vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py:3614` —
the load-side expected-seed-size derivation on the mamba retrieve block
still used the LEGACY uniform product
`self._mamba_page_size_bytes * len(self._mamba_layer_names)` =
573,440 × 31 = 17,776,640 B, while the store side (the r402 fix, proven
live the same leg) seeds by the register-measured per-layer TRUE page sum
(30 GDN × 573,440 + the PLE singleton 196,608 = 17,399,808 B/chunk). The
PLE page delta 376,832 B made every loaded seed look undersized; the r31
fork-delta guard (undersized = hard error) killed both TP workers right
after the load events fired. The r394c sizing class, one site deeper, on
the retrieve path — a defect that could not surface before the five
register fixes and the r405 byte-view write stood in front of it.

**The fix** (+25/-1, ONE site + one comment block — the full diff read
end-to-end before banking, the r389/r390 law; the kit 5,335 → 5,359 lines
/ 257,713 B, md5 `7454b6392fc3825c4317a7a6e44d6d2b`, LF-pure):

```python
_seed_bytes_expected = (
    getattr(
        getattr(self.mamba_engine, "gpu_connector", None),
        "seed_page_bytes_sum",
        0,
    )
    or (
        self._mamba_page_size_bytes
        * len(self._mamba_layer_names)
    )
)
```

The load side now reads the SAME register-time sum the store side parked
on the connector (`seed_page_bytes_sum` — the r402 attribute, set by the
register walk when it measured every mamba layer's true bytes), with the
legacy product kept as the exact fallback: the r402 exception-path law
(the measurement never ran → the exact legacy semantics) + byte-identity
on every uniform pool (the sum EQUALS the product there — every
dense-GDN lane, the r402 byte-preservation law). The r31 guard pair is
untouched: undersized still raises (real truncation), oversized still
takes the ceil-pad slice (a future layout drift) — only the SIZING TERM
moved.

**The probe** (`tools/ar/r407_probe.py`, banked as-run
`r407_probe_asrun.out` — R407_PROBE_GREEN, 19 gates, 0 FAIL, pure host
arithmetic against the REAL committed kit bytes: there is no kernel in
this defect class — the missing torch-XPU kernel was the SIXTH defect,
closed by r405, and the load events firing in the banked log are the
proof):

- SITE ×6 — the r407 comment exactly once; the defensive nested getattr
  (a missing connector falls to legacy, never raises); the sum read with
  the 0 default; the legacy product survives exactly once (as the
  fallback); the bare legacy assignment at the load site GONE; the r31
  guard pair intact
- AS_BANKED — the banked raise reproduced on-command: stored 17,399,808
  < legacy 17,776,640, the delta exactly the PLE page delta 376,832 B
- FIXED_EXPECT — the parked sum 17,399,808 → the guard passes (==, no
  raise, no clone)
- FALLBACK ×3 — no gpu_connector attribute / sum=None / sum=0 → every
  shape falls to the exact legacy product 17,776,640
- UNIFORM — the dense-GDN lane's operands (858,112 × 48): the sum ==
  the product == 41,189,376 — the fix is a no-op on every certified
  dense lane
- CONSUMER — the seed-write end (`_lmc_seed_write`'s per-layer
  `pg.numel()` slicing, the twin of `_lmc_snap_boundary`'s own
  collection) consumes exactly 17,399,808 on the qwen4 page vector
  [573,440 ×30, 196,608]: no short slice (a silent wrong-page write), no
  over-read (a short last slice raising at copy_) — **the no-eighth-site
  proof, probed not assumed**
- GUARD_SEMANTICS ×2 — the oversize ceil-pad slice and the undersize
  refusal both keep their edges

**Gates**: py_compile OK; ruff the finding set byte-identical to the
banked HEAD baseline 12/12 ZERO-NEW (1 E501, 5 F821, 1 F841, 1 SIM102,
2 SIM108, 2 UP031 — same codes, same order); the CR-byte scan 0; the
probe tool itself lint-clean under the repo ruff face (the 15
UP031/SIM300 formatting findings rewritten — f-strings and
operand-order flips only, zero semantic change: the cleaned probe
re-runs byte-identical to the as-run output, and the tracked
`tools/ar/r407_probe.py` and this banked copy are byte-synced — the
r374-probe tracked-tool convention).

**NEXT**: the p74p CONVERGED image build carrying the r407 kit (the
improvement-convergence law: a re-leg on p74o dies at this guard — the
banked traceback the proof), then the r394f re-leg where THE LOAD FIRES
and the pass-2 record CARRIES 1400 (the score-level identity contract)
+ the mixed-source arm + every r394e gate.

(r407) (2026-12-10)
