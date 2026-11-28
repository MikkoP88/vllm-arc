#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p274_overlay_build.py -- build the r274 trace overlay from the cert30
image's OWN mx_kv module copy.

The stock engine.py already emits `MXKVTRACE store` (cache shape,
stride, slot map, page size), `path` (routing), and `dec` (B/msl only)
under ARC_MXKV_TRACE -- but it has NO `decx` emitter: the per-decode
bt-rows/seq_lens/cache-shape trace was an r268c-overlay ADDITION, not
stock.  A bare _TRACE flip on the stock module would therefore bank
store/path/dec lines while staying BLIND on exactly the decode
metadata the mkg hunt needs to name (pool id, page size, route
window, fmt, live seq_lens, block-table rows).  This builder patches
the COPY with anchored inserts + count asserts and refuses on any
drift, so the overlay is always the image's own bytes + exactly two
known edits:

  1. `_TRACE = os.environ.get(...) == "1"` -> `_TRACE = True`
     (the r268 dead letter: serve_arc_b70.sh's curated export list
     drops ARC_MXKV_TRACE, so the env never reaches the engine).
  2. The decx emitter, inserted directly after the unique `dec`
     trace anchor in `_decode_attention` -- BEFORE the
     sliding_window branch, so both routes (windowed native twin /
     Triton) trace with the win= field naming the route.

The decx emitter calls .tolist() on device tensors -- a D2H sync
(the .item() trap law): it is an EAGER-DIAGNOSTIC-ONLY instrument and
this overlay must never ship on a certified hot path.

Usage: python3 p274_overlay_build.py <overlay_dir>
Exit 0 + `R274_OVERLAY_BUILD_OK engine_md5=... decx=1` on success;
nonzero + a `R274_OVERLAY_BUILD_FAIL (...)` reason on any drift.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

TRACE_READ = '_TRACE = os.environ.get("ARC_MXKV_TRACE", "") == "1"'
TRACE_TRUE = "_TRACE = True  # r274 overlay: hardcoded (export list drops the env)"

DEC_ANCHOR = (
    '        _trace(\n'
    '            "dec", f"B={query.shape[0]}", f"msl={attn_metadata.max_seq_len}",\n'
    '            f"id={id(self)}",\n'
    '        )\n'
)

DECX_BLOCK = (
    '        if _TRACE and query.shape[0] <= 4:\n'
    '            # r274 decx (the r268c-overlay addition stock lacks): the\n'
    '            # decode-metadata trace -- pool id, cache shape (page size),\n'
    '            # route window, fmt, live seq_lens + bt rows. .tolist() is a\n'
    '            # D2H sync (.item() trap law): EAGER DIAGNOSTIC ONLY, never\n'
    '            # on a certified hot path.\n'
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


def fail(reason: str) -> None:
    print(f"R274_OVERLAY_BUILD_FAIL ({reason})")
    sys.exit(3)


def main() -> int:
    if len(sys.argv) != 2:
        fail("usage: p274_overlay_build.py <overlay_dir>")
        return 3  # unreachable
    ov = Path(sys.argv[1])
    eng = ov / "engine.py"
    if not eng.is_file():
        fail(f"no engine.py at {eng}")
        return 3
    text = eng.read_text(encoding="utf-8")

    if text.count(TRACE_READ) != 1:
        fail(f"_TRACE env-read count={text.count(TRACE_READ)} != 1 "
             "-- cert30 module drifted vs the repo pattern")
        return 3
    text = text.replace(TRACE_READ, TRACE_TRUE)

    if text.count(DEC_ANCHOR) != 1:
        fail(f"dec-anchor count={text.count(DEC_ANCHOR)} != 1 "
             "-- _decode_attention drifted vs the repo pattern")
        return 3
    text = text.replace(DEC_ANCHOR, DEC_ANCHOR + DECX_BLOCK)

    if text.count('"decx"') != 1:
        fail(f"decx emitter count={text.count(chr(34) + 'decx' + chr(34))} != 1")
        return 3
    if text.count("_TRACE = True") != 1:
        fail(f"_TRACE=True count={text.count('_TRACE = True')} != 1")
        return 3

    eng.write_text(text, encoding="utf-8", newline="\n")
    md5 = hashlib.md5(eng.read_bytes()).hexdigest()
    print(f"R274_OVERLAY_BUILD_OK engine_md5={md5} decx=1 "
          f"triton_md5={hashlib.md5((ov / 'triton_mx_decode.py').read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
