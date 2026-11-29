#!/usr/bin/env python3
# SPDX-License-Identifier-Identifier: Apache-2.0
"""p276_overlay_build.py -- build the r276 decode-path runtime-oracle
overlay from the cert30 image's OWN mx_kv module copy.

THE r274 BANK this leg follows (PR #207): every STATIC surface is
clean -- 50,760/50,760 decode + 7,680/7,680 prefill store entries
OWN_CORRECT (address-correct) across all 8 disc cells INCLUDING all
five REDs; every audited slot-build site mod-correct; the static
decode kernels masked + walk-bounded (r273f); r273 voracle
triton=0.0000.  The xcheck3 existence proof (the warmup q=6
continuation: bulk/flash arm deviates at the MEDIAN head 0.49-1.13,
worst 14.4, on inputs byte-proven clean, while the shipping wheel
arm matches the byte-law oracle to 0.004) shows the LIVE class this
engine carries: "all static sub-checks clean + runtime output
O(1)-wrong".  r276 runs exactly that instrument class on the DECODE
and STORE sites of the RED cells' own steps.

Edits (anchored, count-asserted, refuse on drift; the overlay is
always the image's own bytes + exactly these known edits):

  1. `_TRACE = os.environ.get(...) == "1"` -> `_TRACE = True`
     (the r268 dead letter: the curated export list drops the env).
  2. The decx emitter after the unique `dec` anchor (byte-identical
     to r274's -- the r276 trace is a SUPERSET of the r274 trace, so
     the banked p274c/p274d joins stay applicable).
  3. `_r276_store_check` call after the unique `mx_store(...)` line
     in `_store_kv`: the storec readback -- dequant the bytes AT the
     slots the store just wrote vs the raw K/V this forward handed
     it (the xcheck3 chunk_cache_vs_raw law generalized to every
     store call).  ADDRESSES were proven correct by r274; storec
     proves the CONTENT.
  4. `_r276_decx_check` calls between each decode branch's `out =`
     and its `return out.to(query.dtype)`: the decxchk oracle -- a
     byte-law eager decode over the SAME pool rows (block table +
     seq_lens, the same walk law the xcheck3 reference uses) vs the
     SHIPPING output, plus the q/out finiteness monitor.  Fires only
     for q<=4 and sl<=512 (disc geometry; the warmup 8192-class
     decode steps are skipped -- they are not under hunt and their
     oracle gather would dominate the leg wall).
  5. The module-level helper block after `MX_KV_DTYPES = (...)`.

DECISION TREE the two emitters implement (the close-out reads it
straight off the trace):
  storec sdiff >> noise on RED steps   -> store-chain CONTENT bug
                                          (wrong bytes at right
                                          addresses; bisect
                                          projection->quantize->write)
  storec clean + decxchk dmax >> floor -> runtime READ-path defect
                                          (bisect the kernel call)
  both clean on RED steps              -> the corruption is OUTSIDE
                                          the per-call MX attention
                                          lane (upstream hidden
                                          state or downstream); the
                                          qfin/ofin monitors name any
                                          nonfinite locus per pool id
Noise floors (banked): store-vs-raw ~0.03 (MX quant), shipping-vs-
oracle ~0.002-0.004 (xcheck3 split arms).  The leg banks RAW numbers;
the verdict compares RED cells against the clean cells' own floors.

D2H syncs per traced call (tolist/float/isfinite) -- EAGER
DIAGNOSTIC ONLY; this overlay must never ship on a certified hot
path.

Usage: python3 p276_overlay_build.py <overlay_dir>
Exit 0 + `R276_OVERLAY_BUILD_OK engine_md5=... decx=1 decxchk=2
storec=1` on success; nonzero + `R276_OVERLAY_BUILD_FAIL (...)` on
any drift.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

TRACE_READ = '_TRACE = os.environ.get("ARC_MXKV_TRACE", "") == "1"'
TRACE_TRUE = "_TRACE = True  # r276 overlay: hardcoded (export list drops the env)"

DEC_ANCHOR = (
    '        _trace(\n'
    '            "dec", f"B={query.shape[0]}", f"msl={attn_metadata.max_seq_len}",\n'
    '            f"id={id(self)}",\n'
    '        )\n'
)

# byte-identical to r274's block (the r276 trace stays joinable by the
# banked p274c/p274d instruments).
DECX_BLOCK = (
    '        if _TRACE and query.shape[0] <= 4:\n'
    '            # r274 decx (kept): decode-metadata trace. .tolist() is a\n'
    '            # D2H sync (.item() trap law): EAGER DIAGNOSTIC ONLY.\n'
    '            _sl = attn_metadata.seq_lens\n'
    '            _bt = attn_metadata.block_table\n'
    '            _trace(\n'
    '                "decx",\n'
    '                f"win={self.sliding_window}", f"fmt={self.mx_config.fmt}",\n'
    '                f"cache={tuple(kv_cache.shape)}",\n'
    '                f"sl={_sl[:4].tolist() if _sl.numel() else []}",\n'
    '                f"bt0={_bt[0, :4].tolist() if _bt.numel() else []}",\n'
    '                f"bt1={_bt[1, :4].tolist() if _bt.shape[0] > 1 else []}",\n'
    '                f"btw={int(_bt.shape[1])}",\n'
    '                f"id={id(self)}",\n'
    '            )\n'
)

STORE_ANCHOR = (
    '        tok_block = torch.div(slot_mapping, block_size, rounding_mode="floor")\n'
    '        tok_pos = slot_mapping - tok_block * block_size\n'
    '        mx_store(key, value, kv_cache, tok_block.to(torch.int32), tok_pos.to(torch.int32))\n'
)

STORE_BLOCK = (
    '        if _TRACE and key.shape[0] <= 512:\n'
    '            # r276 storec: readback check -- bytes AT the slots vs the\n'
    '            # raw K/V handed the store. One scalar D2H per call;\n'
    '            # never raises into the engine (guard-all below).\n'
    '            _r276_store_check(key, value, kv_cache, slot_mapping,\n'
    '                              block_size, self)\n'
)

NAT_ANCHOR = (
    '            out = mx_decode_native(\n'
    '                query,\n'
    '                kv_cache,\n'
    '                attn_metadata.block_table,\n'
    '                attn_metadata.seq_lens,\n'
    '                self.scale,\n'
    '                attn_metadata.max_seq_len,\n'
    '                self.mx_config.fmt,\n'
    '                sliding_window=self.sliding_window,\n'
    '            )\n'
    '            return out.to(query.dtype)\n'
)
NAT_NEW = (
    '            out = mx_decode_native(\n'
    '                query,\n'
    '                kv_cache,\n'
    '                attn_metadata.block_table,\n'
    '                attn_metadata.seq_lens,\n'
    '                self.scale,\n'
    '                attn_metadata.max_seq_len,\n'
    '                self.mx_config.fmt,\n'
    '                sliding_window=self.sliding_window,\n'
    '            )\n'
    '            if _TRACE and query.shape[0] <= 4:\n'
    '                # r276 decxchk: the runtime oracle on the windowed lane\n'
    '                out = _r276_decx_check(out, query, kv_cache,\n'
    '                                      attn_metadata, self, "nat")\n'
    '            return out.to(query.dtype)\n'
)

TRI_ANCHOR = (
    '        out = mx_decode(\n'
    '            query,\n'
    '            kv_cache,\n'
    '            attn_metadata.block_table,\n'
    '            attn_metadata.seq_lens,\n'
    '            self.scale,\n'
    '        )\n'
    '        return out.to(query.dtype)\n'
)
TRI_NEW = (
    '        out = mx_decode(\n'
    '            query,\n'
    '            kv_cache,\n'
    '            attn_metadata.block_table,\n'
    '            attn_metadata.seq_lens,\n'
    '            self.scale,\n'
    '        )\n'
    '        if _TRACE and query.shape[0] <= 4:\n'
    '            # r276 decxchk: the runtime oracle on the Triton lane\n'
    '            out = _r276_decx_check(out, query, kv_cache,\n'
    '                                  attn_metadata, self, "tri")\n'
    '        return out.to(query.dtype)\n'
)

HELPER_ANCHOR = 'MX_KV_DTYPES = ("mxfp4", "mxfp8", "mxk8v4")\n'

HELPER_BLOCK = (
    '\n'
    '\n'
    '# ------------------------------------------------------------------ #\n'
    '# r276 runtime oracles (P6.47; eager diagnostic ONLY -- D2H per call)\n'
    '# ------------------------------------------------------------------ #\n'
    'def _r276_fmt_of(d, slot):\n'
    '    for f in MX_KV_DTYPES:\n'
    '        if slot_bytes(d, f) == slot:\n'
    '            return f\n'
    '    return None\n'
    '\n'
    '\n'
    'def _r276_store_check(key, value, kv_cache, slot_mapping, block_size, mod):\n'
    '    """r276 storec: dequant the bytes AT the slots the store just\n'
    '    wrote vs the raw K/V this forward handed it -- the xcheck3\n'
    '    chunk_cache_vs_raw law generalized to every store call.  r274\n'
    '    proved the ADDRESSES correct; this proves the CONTENT.  Never\n'
    '    raises into the engine."""\n'
    '    try:\n'
    '        sm = slot_mapping.tolist()\n'
    '        idx = [j for j, s in enumerate(sm) if s >= 0]\n'
    '        if not idx:\n'
    '            return\n'
    '        d = key.shape[-1]\n'
    '        fmt = _r276_fmt_of(d, kv_cache.shape[-1])\n'
    '        if fmt is None:\n'
    '            _trace("storec", f"ERR=fmt slot={kv_cache.shape[-1]} d={d}")\n'
    '            return\n'
    '        vo = _mx_offsets(d, fmt)["v"]\n'
    '        blks = [sm[j] // block_size for j in idx]\n'
    '        poss = [sm[j] % block_size for j in idx]\n'
    '        sb = kv_cache[blks, poss]  # (n, Hk, slot)\n'
    '        rk, rv = _ref_decode_kv(sb[:, :, :vo], sb[:, :, vo:], fmt, d)\n'
    '        dec = torch.cat([rk, rv], dim=-1)\n'
    '        raw = torch.cat([key[idx].float(), value[idx].float()], dim=-1)\n'
    '        sdiff = float((dec - raw).abs().max())\n'
    '        _trace(\n'
    '            "storec", f"fmt={fmt}", f"n={len(idx)}",\n'
    '            f"sdiff={sdiff:.6f}",\n'
    '            f"kfin={int(torch.isfinite(key[idx]).all())}",\n'
    '            f"cache={tuple(kv_cache.shape)}",\n'
    '            f"id={id(mod)}",\n'
    '        )\n'
    '    except Exception as e:  # noqa: BLE001 -- never kills the leg\n'
    '        _trace("storec", f"ERR={type(e).__name__}:{e}"[:200])\n'
    '\n'
    '\n'
    'def _r276_decx_check(out, query, kv_cache, attn_metadata, mod, lane):\n'
    '    """r276 decxchk: byte-law eager decode over the SAME pool rows\n'
    '    (block table + seq_lens + window law) vs the SHIPPING output,\n'
    '    plus the q/out finiteness monitor.  Fires only q<=4, sl<=512\n'
    '    (disc geometry).  Never raises into the engine."""\n'
    '    try:\n'
    '        B = min(query.shape[0], 4)\n'
    '        hq = query.shape[1]\n'
    '        d = query.shape[-1]\n'
    '        hk = kv_cache.shape[2]\n'
    '        bs = kv_cache.shape[1]\n'
    '        fmt = _r276_fmt_of(d, kv_cache.shape[-1])\n'
    '        if fmt is None:\n'
    '            _trace("decxchk", f"lane={lane}",\n'
    '                   f"ERR=fmt slot={kv_cache.shape[-1]} d={d}")\n'
    '            return out\n'
    '        vo = _mx_offsets(d, fmt)["v"]\n'
    '        sls = attn_metadata.seq_lens[:B].tolist()\n'
    '        bt = attn_metadata.block_table\n'
    '        dmax = 0.0\n'
    '        hworst = -1\n'
    '        hmed = 0.0\n'
    '        oskip = 0\n'
    '        for i in range(B):\n'
    '            sl = int(sls[i])\n'
    '            if sl <= 0 or sl > 512:\n'
    '                oskip += 1\n'
    '                continue\n'
    '            t = torch.arange(sl, device=query.device)\n'
    '            blks = bt[i, torch.div(t, bs, rounding_mode="floor")].long()\n'
    '            poss = (t % bs).long()\n'
    '            sb = kv_cache[blks, poss]  # (sl, Hk, slot)\n'
    '            w = mod.sliding_window\n'
    '            if w and sl > int(w):\n'
    '                sb = sb[t >= (sl - int(w))]\n'
    '            kr, vr = _ref_decode_kv(sb[:, :, :vo], sb[:, :, vo:], fmt, d)\n'
    '            grp = max(hq // hk, 1)\n'
    '            kr_e = kr.repeat_interleave(grp, dim=1)  # (sl, Hq, d)\n'
    '            vr_e = vr.repeat_interleave(grp, dim=1)\n'
    '            qi = query[i].float()  # (Hq, d)\n'
    '            sc = torch.einsum("hd,shd->hs", qi, kr_e) * mod.scale\n'
    '            p = torch.softmax(sc, dim=-1)\n'
    '            ref = torch.einsum("hs,shd->hd", p, vr_e)\n'
    '            dh = (out[i].float() - ref).abs().amax(dim=-1)  # (Hq,)\n'
    '            m = int(dh.argmax())\n'
    '            dm = float(dh[m])\n'
    '            if dm > dmax:\n'
    '                dmax = dm\n'
    '                hworst = m\n'
    '            hmed = max(hmed, float(dh.median()))\n'
    '        _trace(\n'
    '            "decxchk", f"lane={lane}", f"fmt={fmt}", f"q={B}",\n'
    '            f"sl={sls}", f"dmax={dmax:.6f}", f"hworst={hworst}",\n'
    '            f"hmed={hmed:.6f}", f"oskip={oskip}",\n'
    '            f"qfin={int(torch.isfinite(query).all())}",\n'
    '            f"ofin={int(torch.isfinite(out).all())}",\n'
    '            f"id={id(mod)}",\n'
    '        )\n'
    '    except Exception as e:  # noqa: BLE001 -- never kills the leg\n'
    '        _trace("decxchk", f"lane={lane}",\n'
    '               f"ERR={type(e).__name__}:{e}"[:200])\n'
    '    return out\n'
)


def fail(reason: str) -> None:
    print(f"R276_OVERLAY_BUILD_FAIL ({reason})")
    sys.exit(3)


def main() -> int:
    if len(sys.argv) != 2:
        fail("usage: p276_overlay_build.py <overlay_dir>")
        return 3  # unreachable
    ov = Path(sys.argv[1])
    eng = ov / "engine.py"
    if not eng.is_file():
        fail(f"no engine.py at {eng}")
        return 3
    text = eng.read_text(encoding="utf-8")

    def want(n: int, needle: str, what: str) -> None:
        c = text.count(needle)
        if c != n:
            fail(f"{what} count={c} != {n} -- image module drifted")
            raise SystemExit(3)

    # 1. _TRACE flip
    want(1, TRACE_READ, "_TRACE env-read")
    text = text.replace(TRACE_READ, TRACE_TRUE)

    # 2. decx emitter (r274 bytes, kept for join compatibility)
    want(1, DEC_ANCHOR, "dec anchor")
    text = text.replace(DEC_ANCHOR, DEC_ANCHOR + DECX_BLOCK)

    # 3. storec call after the store
    want(1, STORE_ANCHOR, "mx_store site")
    text = text.replace(STORE_ANCHOR, STORE_ANCHOR + STORE_BLOCK)

    # 4. decxchk on both decode lanes
    want(1, NAT_ANCHOR, "windowed decode block")
    text = text.replace(NAT_ANCHOR, NAT_NEW)
    want(1, TRI_ANCHOR, "triton decode block")
    text = text.replace(TRI_ANCHOR, TRI_NEW)

    # 5. helpers
    want(1, HELPER_ANCHOR, "MX_KV_DTYPES line")
    text = text.replace(HELPER_ANCHOR, HELPER_ANCHOR + HELPER_BLOCK)

    # post-edit asserts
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
    # 3 label sites each: the normal emitter, the ERR=fmt guard, and
    # the exception path (all inside the helper block)
    if text.count('"decxchk"') != 3 or text.count('"storec"') != 3:
        fail(f"emitter label counts decxchk={text.count(chr(34) + 'decxchk' + chr(34))} "
             f"storec={text.count(chr(34) + 'storec' + chr(34))} != 3/3")

    eng.write_text(text, encoding="utf-8", newline="\n")
    md5 = hashlib.md5(eng.read_bytes()).hexdigest()
    print(f"R276_OVERLAY_BUILD_OK engine_md5={md5} decx=1 decxchk=2 "
          f"storec=1 "
          f"triton_md5={hashlib.md5((ov / 'triton_mx_decode.py').read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
