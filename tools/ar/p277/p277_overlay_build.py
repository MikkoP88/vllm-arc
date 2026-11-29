#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p277_overlay_build.py -- build the r277 prefill-oracle + ownership
registry overlay from the cert30 image's OWN mx_kv module copy.

THE r276 BANK this leg follows (PR #211): the decode-path runtime
oracle REFUSED both pre-registered discriminators -- storec sdiff sits
at the e2m1-V live-magnitude quant floor (3.95-3.98, clean AND RED
cells alike), decxchk dmax <= 0.21 everywhere including the RED
cells' finite steps -- so the store chain and both decode kernels are
faithful, and the nonfinites are born UPSTREAM: 31,918 stores
received already-nonfinite raw K/V (sdiff=nan kfin=0; zero before
00:55:26).  Fib's prefill STORE was healthy (kfin=1) yet its
first-decode store input was nan 40 ms later: the PREFILL COMPUTE
(uninstrumented in r276: decxchk covers decode only) produced nan
from healthy inputs.  THE ONE TRUE UNKNOWN = the prefill nan birth
site.

THE r276 CLOSE-OUT'S BLOCK-623 CORRECTION (verified against the
banked trace this session; banked formally in this leg's VERDICT):
fib's group-C row [620, 623] is VERIFIED (stores into 623 from
00:55:35; row at sl=93-94 over 00:55:40-46), but the previous 623
holder was T0 ITSELF (row [709, 623]; its window-end 00:55:26 is its
completion; T0-era advancing writes hit 624:7-36, not 623) -- fib's
623 use was reuse-after-free of T0's prefix-CACHED block, NOT a
live double-hold, and the boundary health-gens cannot read 623 at
prefill (first-chunk reads no pool) so their nan is the same
prefill-compute birth.  The registry in this overlay settles the
allocation-order question with line-ordered evidence instead of the
second-resolution guess.

The r276 edit set is applied BY IMPORT from the banked
p276_overlay_build.py (byte-exact by construction; the r274 decx
emitter is kept byte-identical so the banked p274c/p274d/p276 joins
stay applicable).  P277 edits (anchored, count-asserted, refuse on
drift; compile-checked before write):

  preq   -- per _prefill_attention entry: q/k/v finiteness.  query
            is the projection of the layer's input hidden state:
            its finiteness per layer per group gives the nan-birth
            CHRONOLOGY (storec proves k/v at STORE time only; the
            query was never monitored).
  preout -- the FIRST-CHUNK prefill oracle (two call sites: the
            batch fast path and the loop's firstchunk branch -- both
            read NO pool by construction).  Reference: plain SDPA
            over the SAME in-tensor q/k/v with the wheel's
            causal+window law (flash runs window_size=(W-1,0); the
            mask mirrors it: q-k < W).  Nonfiniteness born here is
            nan from FINITE inputs on a no-pool-read path -- the
            r276 OUTSIDE_PERCALL_LANE narrowing, now inside the
            per-call lane; a finite deviation is a prefill-kernel
            defect (the xcheck3 bulk class on the first-chunk lane).
            Full oracle q<=512; bigger chunks keep the finiteness
            canary (omax=SKIP).
  preout -- synth/bulk continuation rows: output finiteness only
            (content rides the split-path xcheck3 law).
  pfbl   -- per-request FULL live block row at prefill entry (first
            ceil(sl/bs) entries; past-live entries are stale
            row-buffer junk, r274 law) -- the ownership datum at the
            ALLOCATION moment.
  btf    -- the decode-side registry datum: FULL live block row per
            request per step (decx banks first-4 only).

DECISION TREE (p277_join.py reads it off the bank):
  preout ofin=0 with qfin/kfin/vfin=1     -> PREFILL_COMPUTE birth on
     a no-pool-read path; per-id chronology + prior-step state
     discriminate kernel vs shared-workspace
  preq qfin=0 at entry (first layer id)   -> RESIDUAL_BIRTH upstream
     of attention (MLP/norm); the preq chronology names the layer
  preout omax >> clean-ref band (finite)   -> prefill KERNEL deviation
  registry: same group holds one block in two same-step live rows
                                          -> DOUBLE_ALLOC
  registry: freed-then-reused block whose prior holder stored
     kfin=0 bytes into rows the reuser walks -> POISON_REUSE
  all preout/preq clean                    -> birth outside the
     instrumented surface (next: impl-caller residual hook)

D2H syncs per traced call (tolist/isfinite/SDPA-ref) -- EAGER
DIAGNOSTIC ONLY; this overlay must never ship on a certified hot
path.

Usage: python3 p277_overlay_build.py <overlay_dir>
Exit 0 + `R277_OVERLAY_BUILD_OK engine_md5=... decx=1 decxchk=2
storec=1 preq=1 pfbl=1 btf=1 fc_calls=2 triton_md5=...` on success;
nonzero + `R277_OVERLAY_BUILD_FAIL (...)` on any drift.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

# The r276 edit set, imported from the banked builder so it is
# byte-exact by construction (same dir when staged; ../p276 in-tree).
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "p276"):
    if (_cand / "p276_overlay_build.py").is_file():
        sys.path.insert(0, str(_cand))
        import p276_overlay_build as _p276  # noqa: E402
        break
else:  # pragma: no cover - refuses loudly when staged without parent
    print("R277_OVERLAY_BUILD_FAIL (p276_overlay_build.py not found "
          "beside this builder)")
    sys.exit(3)

TRACE_READ = _p276.TRACE_READ
TRACE_TRUE = _p276.TRACE_TRUE
DEC_ANCHOR = _p276.DEC_ANCHOR
DECX_BLOCK = _p276.DECX_BLOCK
STORE_ANCHOR = _p276.STORE_ANCHOR
STORE_BLOCK = _p276.STORE_BLOCK
NAT_ANCHOR = _p276.NAT_ANCHOR
NAT_NEW = _p276.NAT_NEW
TRI_ANCHOR = _p276.TRI_ANCHOR
TRI_NEW = _p276.TRI_NEW
HELPER_ANCHOR = _p276.HELPER_ANCHOR
HELPER_BLOCK = _p276.HELPER_BLOCK

# ------------------------------------------------------------------ #
# P277 SET                                                            #
# ------------------------------------------------------------------ #
# preq: entry monitors after the pre emitter (byte-verified at the
# pristine engine's _prefill_attention head; hq/d are unpacked from
# query.shape BEFORE this point).
PRE_ANCHOR = (
    '        _trace(\n'
    '            "pre", f"n_tok={n_tok}",\n'
    '            f"mql={attn_metadata.max_query_len}",\n'
    '            f"msl={attn_metadata.max_seq_len}",\n'
    '            f"id={id(self)}",\n'
    '        )\n'
)
PREQ_BLOCK = (
    '        if _TRACE:\n'
    '            # r277 preq: the residual canary at prefill entry --\n'
    '            # query is the projection of the layer input hidden\n'
    '            # state, so its finiteness per layer per group is\n'
    '            # the nan-birth chronology the decode lane could not\n'
    '            # give (storec proves k/v at STORE time only; the\n'
    '            # query was never monitored).  D2H per call:\n'
    '            # DIAGNOSTIC ONLY.\n'
    '            _trace(\n'
    '                "preq", f"q={n_tok}", f"hq={hq}", f"d={d}",\n'
    '                f"qfin={int(torch.isfinite(query).all())}",\n'
    '                f"kfin={int(torch.isfinite(key).all())}",\n'
    '                f"vfin={int(torch.isfinite(value).all())}",\n'
    '                f"msl={attn_metadata.max_seq_len}",\n'
    '                f"id={id(self)}",\n'
    '            )\n'
)

# btf: decode-side registry rows, inserted right after the decx block
# (its 16-space id line + 12-space close paren is unique until the
# preq block is inserted -- hence btf is applied BEFORE preq).
DECX_TAIL = '                f"id={id(self)}",\n            )\n'
BTF_BLOCK = (
    '        if _TRACE and query.shape[0] <= 4:\n'
    '            # r277 btf: the decode-side ownership-registry datum\n'
    '            # -- the FULL live block row per request (decx banks\n'
    '            # first-4 only; the reuse/double-allocation audit\n'
    '            # needs every live entry).  D2H per row: DIAGNOSTIC\n'
    '            # ONLY.\n'
    '            _slb = attn_metadata.seq_lens\n'
    '            _btb = attn_metadata.block_table\n'
    '            _bszb = kv_cache.shape[1]\n'
    '            for _i in range(min(query.shape[0], 4)):\n'
    '                _s = int(_slb[_i])\n'
    '                if _s <= 0:\n'
    '                    continue\n'
    '                _nb = (_s + _bszb - 1) // _bszb\n'
    '                _trace(\n'
    '                    "btf", f"i={_i}", f"sl={_s}",\n'
    '                    f"bt={_btb[_i, :_nb].tolist()}",\n'
    '                    f"id={id(self)}",\n'
    '                )\n'
)

# preout on the batch fast path (mql == msl; reads NO pool).
FAST_ANCHOR = (
    '        if _tq._HAS_FLASH_ATTN and attn_metadata.max_query_len == attn_metadata.max_seq_len:\n'
    '            _trace("path", "batch-firstchunk", f"n_tok={n_tok}")\n'
    '            return self._flash_attn_varlen(\n'
    '                q=query,\n'
    '                k=key,\n'
    '                v=value,\n'
    '                cu_seqlens_q=attn_metadata.query_start_loc,\n'
    '                cu_seqlens_k=attn_metadata.query_start_loc,\n'
    '                max_seqlen_q=attn_metadata.max_query_len,\n'
    '                max_seqlen_k=attn_metadata.max_query_len,\n'
    '            )\n'
)
FAST_NEW = (
    '        if _tq._HAS_FLASH_ATTN and attn_metadata.max_query_len == attn_metadata.max_seq_len:\n'
    '            _trace("path", "batch-firstchunk", f"n_tok={n_tok}")\n'
    '            out = self._flash_attn_varlen(\n'
    '                q=query,\n'
    '                k=key,\n'
    '                v=value,\n'
    '                cu_seqlens_q=attn_metadata.query_start_loc,\n'
    '                cu_seqlens_k=attn_metadata.query_start_loc,\n'
    '                max_seqlen_q=attn_metadata.max_query_len,\n'
    '                max_seqlen_k=attn_metadata.max_query_len,\n'
    '            )\n'
    '            if _TRACE:\n'
    '                # r277 preout: the fast path reads NO pool -- every\n'
    '                # nonfiniteness born here is a prefill-kernel\n'
    '                # event on in-tensor inputs (the r276\n'
    '                # OUTSIDE_PERCALL_LANE narrowing, now inside the\n'
    '                # per-call lane).\n'
    '                try:\n'
    '                    _qslo = (\n'
    '                        attn_metadata.query_start_loc_cpu\n'
    '                        if attn_metadata.query_start_loc_cpu is not None\n'
    '                        else attn_metadata.query_start_loc\n'
    '                    ).tolist()\n'
    '                    for _i in range(len(_qslo) - 1):\n'
    '                        _qs, _qe = int(_qslo[_i]), int(_qslo[_i + 1])\n'
    '                        if _qe <= _qs:\n'
    '                            continue\n'
    '                        _r277_fc_check(\n'
    '                            out[_qs:_qe], query[_qs:_qe],\n'
    '                            key[_qs:_qe], value[_qs:_qe],\n'
    '                            self, f"fast i={_i}",\n'
    '                        )\n'
    '                except Exception as _e:  # noqa: BLE001\n'
    '                    _trace(\n'
    '                        "preout", "tag=fast-outer",\n'
    '                        f"ERR={type(_e).__name__}:{_e}"[:200],\n'
    '                    )\n'
    '            return out\n'
)

# preout on the loop's firstchunk branch (flash or SDPA ran; the
# reference is always plain masked SDPA).
FC_ANCHOR = (
    '                output[q_start:q_end] = out.to(query.dtype)\n'
    '                continue\n'
)
FC_NEW = (
    '                output[q_start:q_end] = out.to(query.dtype)\n'
    '                if _TRACE:\n'
    '                    # r277 preout: same oracle, loop branch -- a\n'
    '                    # flash-vs-SDPA disagreement on finite inputs\n'
    '                    # names the kernel.  Big rows take the\n'
    '                    # helper\'s finiteness-only SKIP branch.\n'
    '                    _r277_fc_check(\n'
    '                        output[q_start:q_end], q_seq, k_seq, v_seq,\n'
    '                        self, f"fc i={i}",\n'
    '                    )\n'
    '                continue\n'
)

# preout monitor on synth continuation rows.
SYNTH_ANCHOR = (
    '                output[q_start:q_end] = out.to(query.dtype)\n'
    '            else:\n'
)
SYNTH_NEW = (
    '                output[q_start:q_end] = out.to(query.dtype)\n'
    '                if _TRACE:\n'
    '                    # r277 preout monitor: continuation-row output\n'
    '                    # finiteness (content rides the split-path\n'
    '                    # xcheck3 law; synth rows carry the canary).\n'
    '                    _trace(\n'
    '                        "preout", f"tag=synth i={i}", f"q={q_len}",\n'
    '                        f"ofin={int(torch.isfinite(output[q_start:q_end]).all())}",\n'
    '                        f"cl={cached_len}", f"id={id(self)}",\n'
    '                    )\n'
    '            else:\n'
)

# preout monitor on bulk continuation rows.
BULK_ANCHOR = (
    '                output[q_start:q_end] = out.to(query.dtype)\n'
    '\n'
    '        if split_rows:\n'
)
BULK_NEW = (
    '                output[q_start:q_end] = out.to(query.dtype)\n'
    '                if _TRACE:\n'
    '                    # r277 preout monitor: bulk continuation rows\n'
    '                    # (dequant-prefix + flash; the xcheck3 lane).\n'
    '                    _trace(\n'
    '                        "preout", f"tag=bulk i={i}", f"q={q_len}",\n'
    '                        f"ofin={int(torch.isfinite(output[q_start:q_end]).all())}",\n'
    '                        f"cl={cached_len}", f"id={id(self)}",\n'
    '                    )\n'
    '\n'
    '        if split_rows:\n'
)

# pfbl: per-request full live block row at prefill entry.
PFBL_ANCHOR = '            seq_len = seq_lens_list[i]\n'
PFBL_NEW = (
    '            seq_len = seq_lens_list[i]\n'
    '            if _TRACE:\n'
    '                # r277 pfbl: the ownership-registry datum -- this\n'
    '                # group\'s FULL live block row for this request at\n'
    '                # this step (first ceil(sl/bs) entries; past-live\n'
    '                # entries are stale row-buffer junk, r274 law).\n'
    '                # One .tolist per request per step: DIAGNOSTIC ONLY.\n'
    '                _bsz = kv_cache.shape[1]\n'
    '                _nb = (seq_len + _bsz - 1) // _bsz if seq_len > 0 else 0\n'
    '                _trace(\n'
    '                    "pfbl", f"i={i}", f"q={q_len}", f"sl={seq_len}",\n'
    '                    f"cached={seq_len - q_len}",\n'
    '                    f"bt={attn_metadata.block_table[i, :_nb].tolist() if _nb else []}",\n'
    '                    f"id={id(self)}",\n'
    '                )\n'
)

P277_HELPER_BLOCK = (
    '\n'
    '\n'
    'def _r277_fc_check(out, q_seq, k_seq, v_seq, mod, tag):\n'
    '    """r277 preout: the FIRST-CHUNK prefill oracle.  The batch\n'
    '    fast path and the loop\'s firstchunk branch read NO pool (all\n'
    '    K/V in the batch, by construction) -- so any nonfiniteness\n'
    '    here is nan BORN IN THE PREFILL ATTENTION COMPUTE from finite\n'
    '    in-tensor inputs, and any finite deviation here is a\n'
    '    prefill-kernel defect (the xcheck3 bulk class, now tested on\n'
    '    the first-chunk lane).  Reference: plain SDPA over the SAME\n'
    '    q/k/v with the wheel\'s causal+window law (flash runs\n'
    '    window_size=(W-1,0); the mask mirrors it: q-k < W).  torch\n'
    '    amax propagates nan, so omax=nan is emitted literally -- the\n'
    '    r276 nan-comparison trap cannot recur here.  EAGER\n'
    '    DIAGNOSTIC ONLY (D2H per call); never raises."""\n'
    '    try:\n'
    '        ql = q_seq.shape[0]\n'
    '        if ql > 512:\n'
    '            _trace(\n'
    '                "preout", f"tag={tag}", f"q={ql}",\n'
    '                f"ofin={int(torch.isfinite(out).all())}",\n'
    '                f"qfin={int(torch.isfinite(q_seq).all())}",\n'
    '                f"kfin={int(torch.isfinite(k_seq).all())}",\n'
    '                f"vfin={int(torch.isfinite(v_seq).all())}",\n'
    '                "omax=SKIP", f"id={id(mod)}",\n'
    '            )\n'
    '            return\n'
    '        hq = q_seq.shape[1]\n'
    '        hk = k_seq.shape[1]\n'
    '        w = mod.sliding_window\n'
    '        qp = torch.arange(ql, device=q_seq.device).unsqueeze(1)\n'
    '        kp = torch.arange(ql, device=q_seq.device).unsqueeze(0)\n'
    '        m = kp <= qp\n'
    '        if w:\n'
    '            m = m & ((qp - kp) < int(w))\n'
    '        ref = F.scaled_dot_product_attention(\n'
    '            q_seq.transpose(0, 1).unsqueeze(0).float(),\n'
    '            k_seq.transpose(0, 1).unsqueeze(0).float(),\n'
    '            v_seq.transpose(0, 1).unsqueeze(0).float(),\n'
    '            attn_mask=m,\n'
    '            scale=mod.scale,\n'
    '            enable_gqa=(hk < hq),\n'
    '        )[0].transpose(0, 1)\n'
    '        dh = (out.float() - ref).abs().amax(dim=(0, 2))  # (Hq,)\n'
    '        _trace(\n'
    '            "preout", f"tag={tag}", f"q={ql}",\n'
    '            f"ofin={int(torch.isfinite(out).all())}",\n'
    '            f"qfin={int(torch.isfinite(q_seq).all())}",\n'
    '            f"kfin={int(torch.isfinite(k_seq).all())}",\n'
    '            f"vfin={int(torch.isfinite(v_seq).all())}",\n'
    '            f"omax={float(dh.max()):.6f}",\n'
    '            f"oh={int(dh.argmax())}",\n'
    '            f"omed={float(dh.median()):.6f}",\n'
    '            f"id={id(mod)}",\n'
    '        )\n'
    '    except Exception as e:  # noqa: BLE001 -- never kills the leg\n'
    '        _trace("preout", f"tag={tag}",\n'
    '               f"ERR={type(e).__name__}:{e}"[:200])\n'
)


def fail(reason: str) -> None:
    print(f"R277_OVERLAY_BUILD_FAIL ({reason})")
    sys.exit(3)


def main() -> int:
    if len(sys.argv) != 2:
        fail("usage: p277_overlay_build.py <overlay_dir>")
        return 3  # unreachable
    ov = Path(sys.argv[1])
    eng = ov / "engine.py"
    tri = ov / "triton_mx_decode.py"
    if not eng.is_file():
        fail(f"no engine.py at {eng}")
        return 3
    if not tri.is_file():
        fail(f"no triton_mx_decode.py at {tri}")
        return 3
    text = eng.read_text(encoding="utf-8")

    def want(n: int, needle: str, what: str) -> None:
        c = text.count(needle)
        if c != n:
            fail(f"{what} count={c} != {n} -- image module drifted")
            raise SystemExit(3)

    # ---- r276 set (banked builder's own constants, same order) ----
    want(1, TRACE_READ, "_TRACE env-read")
    text = text.replace(TRACE_READ, TRACE_TRUE)
    want(1, DEC_ANCHOR, "dec anchor")
    text = text.replace(DEC_ANCHOR, DEC_ANCHOR + DECX_BLOCK)
    want(1, STORE_ANCHOR, "mx_store site")
    text = text.replace(STORE_ANCHOR, STORE_ANCHOR + STORE_BLOCK)
    want(1, NAT_ANCHOR, "windowed decode block")
    text = text.replace(NAT_ANCHOR, NAT_NEW)
    want(1, TRI_ANCHOR, "triton decode block")
    text = text.replace(TRI_ANCHOR, TRI_NEW)
    want(1, HELPER_ANCHOR, "MX_KV_DTYPES line")

    # ---- p277 set (btf FIRST: its anchor is unique only before the
    # preq block introduces a second 16-space id + 12-space close) --
    want(1, DECX_TAIL, "decx block tail (16-space id)")
    text = text.replace(DECX_TAIL, DECX_TAIL + BTF_BLOCK)
    want(1, PRE_ANCHOR, "pre emitter block")
    text = text.replace(PRE_ANCHOR, PRE_ANCHOR + PREQ_BLOCK)
    want(1, FAST_ANCHOR, "batch-firstchunk fast path")
    text = text.replace(FAST_ANCHOR, FAST_NEW)
    want(1, FC_ANCHOR, "firstchunk assignment+continue")
    text = text.replace(FC_ANCHOR, FC_NEW)
    want(1, SYNTH_ANCHOR, "synth assignment tail")
    text = text.replace(SYNTH_ANCHOR, SYNTH_NEW)
    want(1, BULK_ANCHOR, "bulk assignment tail")
    text = text.replace(BULK_ANCHOR, BULK_NEW)
    want(1, PFBL_ANCHOR, "seq_lens_list[i] line")
    text = text.replace(PFBL_ANCHOR, PFBL_NEW)
    text = text.replace(
        HELPER_ANCHOR, HELPER_ANCHOR + HELPER_BLOCK + P277_HELPER_BLOCK
    )

    # ---- post-edit asserts (r276 set byte-identity) ----
    if text.count("_TRACE = True") != 1:
        fail(f"_TRACE=True count={text.count('_TRACE = True')} != 1")
    if text.count('"decx"') != 1:
        fail(f"decx emitter count={text.count(chr(34) + 'decx' + chr(34))} != 1")
    if text.count("_r276_decx_check(") != 3:
        fail(f"decxchk call sites={text.count('_r276_decx_check(')} != 3 "
             "(1 def + 2 lanes)")
    if text.count("_r276_store_check(") != 2:
        fail(f"storec call sites={text.count('_r276_store_check(')} != 2 "
             "(1 def + 1 call)")
    if text.count('"decxchk"') != 3 or text.count('"storec"') != 3:
        fail(f"r276 emitter labels decxchk={text.count(chr(34) + 'decxchk' + chr(34))} "
             f"storec={text.count(chr(34) + 'storec' + chr(34))} != 3/3")

    # ---- post-edit asserts (p277 set) ----
    # preq/pfbl/btf: 1 emitter literal each.
    if text.count('"preq"') != 1:
        fail(f"preq label count={text.count(chr(34) + 'preq' + chr(34))} != 1")
    if text.count('"pfbl"') != 1:
        fail(f"pfbl label count={text.count(chr(34) + 'pfbl' + chr(34))} != 1")
    if text.count('"btf"') != 1:
        fail(f"btf label count={text.count(chr(34) + 'btf' + chr(34))} != 1")
    # preout label sites: helper SKIP branch 1, normal 1, ERR 1;
    # synth monitor 1; bulk monitor 1; fast-outer guard 1 -> 6.
    if text.count('"preout"') != 6:
        fail(f"preout label count={text.count(chr(34) + 'preout' + chr(34))} != 6")
    if text.count("_r277_fc_check(") != 3:
        fail(f"fc-check call sites={text.count('_r277_fc_check(')} != 3 "
             "(1 def + fast + fc)")
    if text.count('"batch-firstchunk"') != 1:
        fail("fast-path path line count != 1")
    if text.count("seq_len = seq_lens_list[i]") != 1:
        fail("pfbl anchor line count != 1 after edit")

    # ---- the patched engine must compile before we write it ----
    try:
        compile(text, str(eng), "exec")
    except SyntaxError as e:
        fail(f"patched engine does not compile: {e}")

    eng.write_text(text, encoding="utf-8", newline="\n")
    md5 = hashlib.md5(eng.read_bytes()).hexdigest()
    print(
        f"R277_OVERLAY_BUILD_OK engine_md5={md5} decx=1 decxchk=2 "
        f"storec=1 preq=1 pfbl=1 btf=1 fc_calls=2 "
        f"triton_md5={hashlib.md5(tri.read_bytes()).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
