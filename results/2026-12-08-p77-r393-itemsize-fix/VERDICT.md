# r393 — the torch.dtype itemsize fix (P7.7b, the r392 cell-A located defect)

DATE: 2026-12-08
CLASS: code-repair increment (NO GPU, NO serve, no rig GPU contact — the
probes are CPU-only `docker run --rm` python on the p74j image, the
established read-only class; W14 untouched)
PRIOR STATE: r389+r390 kit repairs landed (PR #376, commit 12c3fd7c,
image p74j built r391); the r392 re-leg cell A died at boot (see the
sibling bank `results/2026-12-08-p77-r392-lmc-releg/`).

## The defect (located at the r392 cell-A boot death)

The first-ever runtime execution of the r390 idx-pool sizing code killed
both TP workers ~3 min into the boot, fail-loud exactly as designed:

```
File ".../vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py", line 1925, in __init__
    raise ValueError(
ValueError: arc r390: cannot size the idx pool: the main engine
kv_dtype torch.uint8 carries no element_size
```

Root cause: **torch.dtype objects carry NO `element_size` on this
wheel's torch** (2.13.0+xpu). The r390 sizing block guarded
`hasattr(kv_dtype, "element_size")` and computed
`_kv_dtype.element_size()` — an API form that does not exist on
`torch.dtype` here. `metadata.kv_dtype` is `torch.uint8` because the
champion posture stores fp8 KV as uint8 bytes (the r370-established
fp8 main-KV posture) — so the guard tripped on the FIRST lane that
ever reached the site (the qwen4 LMC lane; the dense lane never enters
the idx branch — `_idx_layer_names == []`).

The two other `element_size()` sites in the kit are TENSOR calls
(`:1186` the QSAIdxPageConnector shape law, `:2437` the register-time
dtype-true override) — tensors have carried `.element_size()` since
forever; only the two DTYPE-object sites (`:1930`, `:1941`) were
defective, and `:1941` (`row_bytes=int(_ihs * _idt.element_size())`)
was a latent twin that would have fired immediately after `:1930` was
fixed alone.

## The fix form, probe-proven BEFORE shipping (the r391 discipline)

Two CPU-only probes on the p74j image (`r393_dtype_bytes_probe.py`,
banked; outputs in `probe_run.txt`):

```
torch 2.13.0+xpu
hasattr_dtype_element_size: False        <- the death cause confirmed
hasattr_dtype_itemsize: True
TENSOR_FORM_OK uint8 1 / bfloat16 2 / float16 2 / float32 4
                 / fp8_e4m3fn 1 / fp8_e5m2 1
itemsize_attr: 1 int                     <- int attribute, NOT callable
bf16_itemsize: 2  fp8_e4m3fn_itemsize: 1
```

The fix uses the dtype `itemsize` **int attribute** (the direct form of
what the code intended). The fail-loud guard is KEPT, re-pointed:
`hasattr(_kv_dtype, "itemsize")` — a future metadata that is not a real
dtype still dies legibly at boot, never at request time.

## The fix (+12/-4, one file: the kit adapter)

- `vllm_v1_adapter.py` r390 sizing block: guard re-pointed to
  `itemsize`, `_attn_chunk_bytes = int(_kv_dtype.itemsize)` (the main
  engine chunk bytes — the attn/idx pool ratio's numerator), and the
  latent twin `row_bytes=int(_ihs * _idt.itemsize)` (the spec-side row
  bytes that the register-time dtype-true override can re-point).
- No instrument lines touched: all 22 r391 build byte-forms still
  count=1 (the structure probe re-run, GREEN).
- The dense lane: the whole block sits inside
  `if self._idx_layer_names and self._idx_geom is not None:` — dense
  never enters; the certified ARC_LMC=0 path byte-preserved in the same
  proof class as the r389/r390 increment.

Local gates (all GREEN):
- `py_compile` OK.
- ruff: the finding set BYTE-IDENTICAL to the committed 12c3fd7c
  baseline (1 E501 + 5 F821 + 1 F841 + 1 M102 + 2 M108 + 2 P031 —
  zero new findings from this edit; the MemoryObj/KVCacheBlocks F821s
  are the established quoted-annotation idiom).
- The banked structure probe
  (`../2026-12-08-p77-r389-r390-kitrepair/r389_r390_structure_probe.py`)
  re-run GREEN: the connector's 8 methods, the walk isinstance
  line-order Uniform -> Mamba -> MLA -> Full/Sliding -> the plain
  chains, all nine r390 instruments + guards count=1, DENSE_OK.

## Why the defect survived the whole r389/r390 gate set

The kit repair was a NO-GPU increment: py_compile, ruff, the AST
censuses, the exact-line form checks, and the structure probe all pass
code that assumes a modern-torch API — the first EXECUTION on the real
wheel is what kills it. Law recorded in memory
(`torch-dtype-itemsize-not-element-size`): any NEW kit code that
computes bytes from a dtype object uses `.itemsize`; probe new
torch-API assumptions on the image BEFORE riding them into a
build+boot cycle.

## NEXT

The p74k image build (this fix rides the build — the
improvement-convergence law), then the r394 re-leg: the r392 runner
with the pins updated (image p74k, the r393 content commit, the new
kit md5) AND the gate forms re-derived from the r392 RECORDED bytes:
the walk census `idx layers: 11` (not 10 — the MTP draft's own QSA
indexer is the 11th compressed cache), the hybrid-mode line
`attn layers=11 mamba layers=31` (not 10/30 — the draft attn + the PLE
mamba), the register census `11 attn tensors (engine expects 11
layers)`, the idx register `11 tensors` — all four recorded at the
r392 boot (`:369/:371` in serve.log, banked in the r392 leg bank).
Then the churn-cell gate (pass 1 store -> CHURN until native-GPU-prefix
eviction -> pass 2 local hit 0, external full, THE LOAD FIRES) + the
acceptance windows in the r383 band, then the multimodal + compile-lane
rungs, P7.8, P7.9 cert (the WIDENED all-models precondition), P7.10
the docs-currency final phase.
