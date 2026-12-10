# r410 — the eighth-defect FIX: the FA2 pool-class byte-true view + the fail-loud refusal + the detector pair-row guard (2026-12-10)

**R410_VERDICT: GREEN — the fix landed per the pre-declared shape, every
construction-side proof 17/17 PASS on the exact r409b banked geometry
(as-run `r410proof_p74p.out`, md5 cef98fff, PROOF_RC=0, torch
2.13.0+xpu, the p74p image's own environment). No new image built this
increment (the fix ships in the p74q build); no engine boot; no GPU
touch (CPU-torch proof of a device-independent construction).**

## The fix (kit_r410.diff, +72 adapter / detector net, 202 lines, read
end-to-end before banking; the ONLY modified tracked bytes are the two
kit files + the new tracked proof tool)

1. **`vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` — the third
   producing branch in `_arc_attn_pool_view`** for the FlashAttention
   wrapper pool class: raw `(NB, 1, BS, 2*HS)` (any dtype — the class
   property is the SHAPE, from the wheel's own contract), row >= 256 and
   even. The byte-true view:
   `t.unflatten(3, (2, HS)).permute(0, 2, 1, 3, 4)` ->
   `(NB, BS, 1, TWO=2, HS)`, element `(P, N, 0, two, hs)` addressing byte
   `P*stride0 + N*row + two*HS + hs` — exactly the kernel's own
   `[K(HS) | V(HS)]` slot row. Two register-time proofs per the r396 law
   (view form): **data_ptr identity** (a silent unflatten/permute copy
   can never pass it) and **the stride triple** (`s4==1`, `s3==HS`,
   `s1==2*HS` — the pair-row addressing). Layout drift refuses LOUDLY
   with the full facts in the message.

2. **The same file — the fail-loud refusal replacing the convicted
   silent `return t`** (the r409b conviction: the silent fall-through
   fed unviewed pools to stock discovery and the store/load stayed
   self-consistent over bytes the engine never reads). Every caller of
   `_arc_attn_pool_view` passes an ATTN pool (the connector's
   `kv_caches` holds attn layers only — :2641; idx and mamba pools
   register through their own engines), so an unrecognized class refuses
   at REGISTER (the r396 posture), never corrupts at request time. The
   gemma lane boots ARC_LMC=0 (register never runs); when its LMC leg
   begins, an unknown pool class now refuses with the full geometry in
   the message instead of silently mis-storing.

3. **`vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py` — the guard
   extension**: the old `t.is_contiguous()` gate is replaced by the
   **pair-row stride triple** (`stride4==1`, `stride3==HS`,
   `stride1==2*HS`). A contiguous tensor of this shape satisfies all
   three (the dense r43 and TQ lanes pass UNCHANGED — regression-proven
   in the proof), and the BLNHC strided class is admitted with the page
   pitch (stride0) free — the shadow transfer's advanced indexing is
   stride-true for any pitch. The canonicalizing reshape never runs on a
   strided tensor (every kit view carries the singleton head axis at dim
   2 with shape[1]==bs), so the r396 silent-copy law cannot fire there.
   The `[r43kvfmt]` announce now carries `strided=` (the re-leg's
   presence gate for the NEW class).

## The K/V byte order — CONFIRMED from source, the decisive live fact
resolved WITHOUT a live leg

The wheel's own `vllm/v1/attention/backends/flash_attn.py` (upstream
vllm, the file the p33_ref extraction copied; the installed p74p bytes
verified live — `[r410wheel]` lines at :1185/:1233/:1454):

- `:1184-1185` the pool contract: `kv_cache: shape =
  [num_blocks, num_kv_heads, block_size, 2 * head_size]` — the EXACT
  r409b banked raw class `(301, 1, 1152, 512)`, axis-1 = num_kv_heads
  (== 1 at TP2, the degenerate-stride case the wheel itself calls out at
  :1234);
- `:1233` the attention READ side: `kv_cache.transpose(1,
  2).split(self.head_size, dim=-1)` -> **key_cache = the FIRST
  head_size bytes of the row, value_cache = the second**;
- `:1454` the WRITE side (the definitive one):
  `reshape_and_cache_flash(key, value, key_cache, value_cache, ...)` —
  K lands in the first half-row, V in the second.

So `unflatten(3, (2, HS))` with the (K, V) axis order is byte-true —
**K first, V second** — and the r410 proof's full-range K/V order demo
confirms the view maps `two=0` onto the row's first half (the kernel's
key_cache side) and `two=1` onto the second, exactly the wheel's split.

## The proof (tools/ar/r410_strideproof.py, shipped md5 5d183637,
as-run on the p74p image, 17/17 PASS)

On the EXACT banked geometry (NB=301, BS=1152, row=512, HS=256,
page_pitch=6,893,568, layer_span=589,824, a 2,074,558,464-byte backing):

- the 11 per-layer views alias ONE backing at bases L*589,824 and tile
  each page's 6,488,064-byte layer span disjointly (BLNHC law restated);
- view-ness: data_ptr + untyped-storage identity (no silent copy);
- view shape + the semantic strides (s0=page_pitch, s1=row, s3=HS, s4=1);
- the detector triple accepts the strided view; the OLD is_contiguous
  gate would reject it (the r409b `[r409disc]` conviction, arithmetic
  replay); the canonicalization is a no-op for the r410 form; the dense
  contiguous class still passes (regression);
- the shadow transfer's exact move pattern on the strided pool: the
  size-1 squeeze reshape stays a view; advanced-index gather reads the
  true bytes for every sampled slot (64 x 512, exact); scatter changes
  EXACTLY the addressed ranges (full ghost diff over 2.07 GB) and writes
  the exact payload bytes; the D2H->H2D round-trip is byte-identical;
  the K/V order demo writes two=0 onto the row's first half (K), two=1
  onto the second (V) — full-range.

**The honest torch-2.13 quirk found during the proof**: the
unflatten+permute view reports the SIZE-1 dim-2 stride as the natural
`bs*row` (589,824), not the raw axis-1 stride (512) — a semantically
irrelevant value for a size-1 axis (ptr identity and the full-range
byte proofs are the addressing truth). THE KIT CODE IS UNAFFECTED: the
adapter's register-time assert and the detector's guard pin only
s1/s3/s4 + ptr identity, never s2. The proof script pins the semantic
axes and documents the quirk.

## The FM2/FM3 seam census (the r409b open item closed: the REAL
CS-path ops, named from the installed v0.5.6 source)

The census (15 `[r410census]` lines in the as-run output) walks the
installed lmcache/vllm_gaudi/vllm trees (never imported — path-walked):

- `lmcache/v1/gpu_connector/kv_format/detection.py:25: def extract_kv`
  and the format-spec class
  `lmcache/v1/gpu_connector/kv_format/specs/nl_x_nb_bs_nh_cs.py`
  (NL_X_NB_BS_NH_CS x2) + `gpu_connector/utils.py` (x2) — the 0.5.6
  format-spec machinery the stock CS store/load actually rides (why the
  r409b wrap over `multi_layer_kv_transfer` saw ZERO calls on the CS
  path: the CS lane never goes through that op);
- the `multi_layer_kv_transfer` def sites: torch_ops.py:598/:732,
  mem_kernels.py:22/:160, device_ops.py:219/:222 (+ `_tensor_from_ptr`
  at torch_ops.py:81 and _tensor_from_ptr.py:47) — the op family the
  r43 shadow overrides;
- **`mem_meta_to_uint64` DOES NOT EXIST in v0.5.6** — the r409
  candidate name is corrected by the census (the real CS-path classes
  are the spec + extract_kv above). Post-fix the CS path never runs on
  this lane (discovery returns TWO_HS and the r43 shadow owns the
  transfer); the census is the FM2/FM3 history record.

## The shadow-install ordering read (the r409b `shadow=False`
disposition)

The kit installs are the STANDING `_WHEEL_HOOKS` table
(vllm_gaudi/xpu/platform.py:124-125): the meta-path finder fires each
hook at its target's FIRST import, engine-boot order — the dense lane's
295 banks carrying `[r43xfer]` prove the chain fires on this image
class. The r409b probe's `shadow=False` was the OVERLAY's own
early-import artifact (the probe imported torch_ops to wrap it BEFORE
the finder existed, consuming the first-import). The r394g re-leg (no
view-wrap overlay) asserts BOTH `[r43kvfmt] ... strided=True` AND
`[r43xfer]` presence — the presence-wise close of this question.

## What this increment does NOT yet prove (honest scope)

The engine-side live confirmation: the qwen4 lane's discovery returning
TWO_HS, the shadow announcing `[r43xfer]`, the store/load byte fidelity
at the shadow seam, and the score-level identity contract surviving the
native greedy-divergence class — ALL of that is the **r394g re-leg on
the p74q image** (the unmodified kit, the score gates restored, the
identity contract re-derived: pass-2 compared against pass-1's own
content class with the known-answer check as secondary evidence, per
the r409b landing). The fix bytes land first (this increment), then the
p74q build (needles per the r397 law + the local embedded-assert
dry-run), then the re-leg.

## Hygiene

- No container stopped or started: `docker run --rm` transient
  containers only (CPU python, all exited); radiance-test (W14),
  vxk-arc3-builder, litellm-proxy untouched; the rig was never on an
  arc image this increment; W14 health verified after the last proof
  run.
- No redaction owed: the proof output carries only in-container paths
  (`/opt/venv/...` — census lines) and torch version, zero rig
  addresses (the leak_sweep over the bank is the arbiter at gate time).
- Gates at file-write time: the two kit files py_compile OK, ruff
  ZERO-NEW vs the kit HEAD baseline (12 findings before, 12 after, same
  codes same order — only line numbers shifted +72 from the insert),
  CR-byte scan 0 on the authored set; the proof tool lint-clean under
  the repo ruff face.

## NEXT

The p74q CONVERGED image build carrying the r410 kit (the improvement-
convergence law: a re-leg on p74p reproduces the convicted route — the
r409b probe proved the p74p bytes' fall-through 22/22) — needle set
derived per the r397 law + the local embedded-assert dry-run — then the
r394g re-leg: the churn cell + THE LOAD with the score-level identity
contract (pass-2 vs pass-1 content class, known-answer secondary), the
`[r43kvfmt] strided=True` + `[r43xfer]` presence gates, the FM2/FM3
store/load byte-fidelity probe at the shadow seam (wrap installed AFTER
the wheel hook), the LMC-off control cell (the 2026-12-10 compare-test
law), then the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4), the dense
qwen3.8 churn-cell load proof, the NEW gemma LMC leg, the multimodal +
compile-lane rungs, P7.8 the faces battery, P7.8b the
professionalization sweep, P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase (the LAST phase).
