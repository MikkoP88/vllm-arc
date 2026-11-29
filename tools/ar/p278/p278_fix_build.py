#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""p278_fix_build.py -- P6.47 r278: build the WINDOWED-TRITON fix overlay
from an mx_kv module copy (the cert30 image's OWN copy; the runner copies
it out and pins triton_mx_decode.py to the r269-fixed md5 e33aa7b7 first).

THE FIX (the r277 bank's evidence, results/2026-11-29-p647-r277-prefill):
the native windowed decode kernel births nan from ALL-FINITE inputs
(content-dependent; first at T1's first decode step; ALL 530 births
lane=nat, ZERO on the r269-fixed Triton base; the twin control pins the
deciding variable as QUERY x KERNEL content) -- the prefill path is
exonerated end-to-end.  The fix gives the PROVEN-CLEAN Triton lane the
window surface it lacked (the P-C2 hard-fork's own stated reason for
native-only routing) and reroutes the engine's windowed decode to it.

Edit set (anchored, count-asserted, compile-checked -- refuses on any
drift; the r276/r277 builder discipline):

  triton_mx_decode.py:
    T1  solo kernel signature: + WINDOW constexpr
    T2  solo kernel walk: _start = max(seq_len - WINDOW, 0) (W=0 keeps
        range(0, ...) = the certified v1 bytes; tiles start at _start
        itself -- the block load indexes offs_n, alignment not required)
    T3  v2 kernel signature: + WINDOW constexpr (the "(v2 A/B)" comment
        is unique)
    T4  v2+v3 clamp (ONE shared edit, count=2): split_start = max(
        split_start, seq_len - WINDOW) after split_end -- below-floor
        splits park empty via the existing guard, the straddling split
        starts AT the floor, ranges stay disjoint and cover [floor,
        seq_len); W >= seq_len -> clamp no-op = the certified bytes
    T5  v3 kernel signature: + WINDOW constexpr (chunk-scoped -- the
        "(v2/v3 A/B)" comment byte-form also appears on the v4 rows
        kernel, which must NOT gain the surface)
    T6  _split_launch signature + stage1 launch: + window -> WINDOW
    T7  _mx_decode_v2/_mx_decode_v3 wrappers: + window: int = 0 (one
        edit, count=2) and the positional call gains window (count=2)
    T8  mx_decode entry: + sliding_window param; v2/v3 dispatch passes
        int(sliding_window or 0); the v1 branch passes WINDOW=...
        (rows/rows_dot entries are UNTOUCHED -- windowless-only, the
        verify path is env-dormant and spec-off on the gemma posture)

  engine.py:
    E1  _decode_attention windowed branch: mx_decode_native -> mx_decode
        with sliding_window (the native-windowed-raises guard goes with
        it -- windowed no longer requires ARC_MXKV_NATIVE)
    E2  the synth (eager continuation) windowed branch: same reroute;
        synth_seq_lens now cast like the windowless else-branch (the
        proven Triton form for this data); the stride-0 expand bt is
        lawful on the Triton lane (the native wheel cannot -- the r262
        stride law)

The verify-batch native site (env-routed, DORMANT default, spec-off on
gemma) is deliberately UNTOUCHED.  Post-edit asserts + compile() on both
files before write.  Emits P278_FIX_BUILD_OK with both md5s.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

TRI = "triton_mx_decode.py"
ENG = "engine.py"


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def want(text: str, n: int, needle: str, what: str) -> None:
    c = text.count(needle)
    if c != n:
        raise SystemExit(f"ANCHOR_FAIL {what}: want {n} got {c} of {needle!r}")


def edit(text: str, old: str, new: str, what: str, n: int = 1) -> str:
    want(text, n, old, what)
    return text.replace(old, new)


def chunk_edit(
    text: str, start: str, end: str, old: str, new: str, what: str, n: int = 1
) -> str:
    """Edit only inside the [start, end) text region (marker-exact)."""
    i = text.index(start)
    j = text.index(end, i)
    seg = text[i:j]
    return text[:i] + edit(seg, old, new, what, n) + text[j:]


# ---- triton_mx_decode.py edits ----------------------------------------- #

T1_OLD = """    BLOCK_N: tl.constexpr,  # decode tile
):
"""
T1_NEW = """    BLOCK_N: tl.constexpr,  # decode tile
    WINDOW: tl.constexpr,  # r278: sliding window width; 0 = off
):
"""

T2_OLD = """    for start_n in range(0, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        nmask = offs_n < seq_len
"""
T2_NEW = """    # r278: windowed decode rides Triton (the native windowed kernel
    # births nan from all-finite inputs; results/2026-11-29-p647-
    # r277-prefill). _start = the row's first live key (flash's
    # window_size=(W-1,0) law); W >= seq_len keeps _start 0 = the
    # certified v1 bytes. Tiles start at _start itself -- the block
    # load indexes offs_n, alignment is not required.
    if WINDOW > 0:
        _start = tl.maximum(seq_len - WINDOW, 0)
    else:
        _start = 0
    for start_n in range(_start, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        nmask = offs_n < seq_len
"""

T3_OLD = """    SHIFT: tl.constexpr,  # e2m1 unpack flavor (v2 A/B)
):
"""
T3_NEW = """    SHIFT: tl.constexpr,  # e2m1 unpack flavor (v2 A/B)
    WINDOW: tl.constexpr,  # r278: sliding window width; 0 = off
):
"""

T4_OLD = """    split_end = tl.minimum(split_start + split_len, seq_len)
"""
T4_NEW = """    split_end = tl.minimum(split_start + split_len, seq_len)
    if WINDOW > 0:
        # r278 window floor: keys [seq_len-W, seq_len) attend (flash's
        # window_size=(W-1,0) law). Clamping each split's start parks
        # below-floor splits empty via the guard below and starts the
        # straddling split AT the floor -- ranges stay disjoint and
        # cover [floor, seq_len). W >= seq_len -> clamp no-op = the
        # certified v2/v3 bytes.
        split_start = tl.maximum(split_start, seq_len - WINDOW)
"""

T5_OLD = """    SHIFT: tl.constexpr,  # e2m1 unpack flavor (v2/v3 A/B)
):
"""
T5_NEW = """    SHIFT: tl.constexpr,  # e2m1 unpack flavor (v2/v3 A/B)
    WINDOW: tl.constexpr,  # r278: sliding window width; 0 = off
):
"""

T6_OLD = """    shift: bool,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
"""
T6_NEW = """    shift: bool,
    window: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
"""

T6B_OLD = """        SHIFT=shift,
        num_warps=num_warps,
"""
T6B_NEW = """        SHIFT=shift,
        WINDOW=window,
        num_warps=num_warps,
"""

T7_OLD = """    shift: bool,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
"""
T7_NEW = """    shift: bool,
    window: int = 0,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
"""

T7B_OLD = """        block_size, block_n, shift, num_warps, num_stages,
    )
"""
T7B_NEW = """        block_size, block_n, shift, window, num_warps, num_stages,
    )
"""

T8_OLD = """    num_stages: int | None = None,
) -> torch.Tensor:
"""
T8_NEW = """    num_stages: int | None = None,
    sliding_window: int | None = None,  # r278: windowed decode floor
) -> torch.Tensor:
"""

T8B_OLD = """            q, cache, block_tables, seq_lens, sm_scale, block_size, block_n,
            shift, num_warps, num_stages,
        )
"""
T8B_NEW = """            q, cache, block_tables, seq_lens, sm_scale, block_size, block_n,
            shift, int(sliding_window or 0), num_warps, num_stages,
        )
"""

T8C_OLD = """        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
"""
T8C_NEW = """        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        WINDOW=int(sliding_window or 0),
        num_warps=4,
    )
    return out
"""

# ---- engine.py edits ---------------------------------------------------- #

E1_OLD = """        if self.sliding_window:
            # P-C2 (2026-11-25): windowed solo decode rides the native
            # lane — the Triton decode kernel carries no window surface
            # and would attend the full context at ctx > W. Same row
            # contract as the verify path: one row per request, its
            # causal limit is the live seq_len (device tensor; the
            # bridge casts/cu-fills device-side — capture-safe).
            if not _NATIVE:
                raise NotImplementedError(
                    "MXKV sliding_window="
                    f"{self.sliding_window} decode requires "
                    "ARC_MXKV_NATIVE=1 (the init gate normally refuses "
                    "this posture at boot)"
                )
            out = mx_decode_native(
                query,
                kv_cache,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                self.scale,
                attn_metadata.max_seq_len,
                self.mx_config.fmt,
                sliding_window=self.sliding_window,
            )
            return out.to(query.dtype)
"""
E1_NEW = """        if self.sliding_window:
            # P-C2/r278 (2026-11-29): windowed decode rides the TRITON
            # lane with the r278 window floor (keys [seq_len-W, seq_len)
            # attend — flash's window_size=(W-1,0) law, the preout
            # oracle's mask). The native windowed kernel births nan
            # from ALL-FINITE inputs (content-dependent; 530/530
            # births lane=nat, 0 on the Triton base; the twin control
            # pins QUERY x KERNEL content — the bank:
            # results/2026-11-29-p647-r277-prefill), so the r269-fixed
            # Triton math gets the window surface and the defective
            # kernel loses the lane.
            out = mx_decode(
                query,
                kv_cache,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                self.scale,
                sliding_window=self.sliding_window,
            )
            return out.to(query.dtype)
"""

E2_OLD = """                if self.sliding_window:
                    # P-C2: windowed synthetic decode rides native
                    # (eager-only path; the Triton kernel is
                    # window-blind). Rows share one block table; the
                    # per-row synth limits carry each row's true
                    # position — the window band rides them in the
                    # kernel.
                    out = mx_decode_native(
                        q_seq,
                        kv_cache,
                        synth_bt,
                        synth_seq_lens,
                        self.scale,
                        attn_metadata.max_seq_len,
                        self.mx_config.fmt,
                        sliding_window=self.sliding_window,
                    )
"""
E2_NEW = """                if self.sliding_window:
                    # P-C2/r278: windowed synthetic decode rides the
                    # Triton lane with the window floor (the native
                    # windowed kernel births nan from all-finite
                    # inputs — the bank:
                    # results/2026-11-29-p647-r277-prefill; see
                    # _decode_attention). Rows share one block table
                    # (stride-0 expand — the Triton lane honors the
                    # stride, the native wheel cannot, the r262 law);
                    # the per-row synth limits carry each row's true
                    # position and the kernel derives each row's floor
                    # [pos-W, pos) from them.
                    out = mx_decode(
                        q_seq,
                        kv_cache,
                        synth_bt,
                        synth_seq_lens.to(attn_metadata.seq_lens.dtype),
                        self.scale,
                        sliding_window=self.sliding_window,
                    )
"""

V2_HEAD = "@triton.jit\ndef _mx_decode_split(\n"
V3_HEAD = "@triton.jit\ndef _mx_decode_split_gqa(\n"
V4_HEAD = "@triton.jit\ndef _mx_decode_split_rows(\n"
LAUNCH_HEAD = "def _split_launch(\n"
V2WRAP_HEAD = "def _mx_decode_v2(\n"


def build_tri(text: str) -> str:
    want(text, 1, T1_OLD, "T1 solo sig")
    want(text, 1, T2_OLD, "T2 solo walk")
    want(text, 1, T3_OLD, "T3 v2 sig")
    want(text, 2, T4_OLD, "T4 v2+v3 clamp")
    want(text, 1, T6_OLD, "T6 _split_launch sig")
    # T6B is chunk-scoped only: the byte-form also sits on the rows
    # launcher (line ~1475) -- the in-chunk assert is the real gate.
    want(text, 2, T7_OLD, "T7 wrapper sigs")
    want(text, 2, T7B_OLD, "T7b wrapper calls")
    want(text, 1, T8_OLD, "T8 entry sig")
    want(text, 1, T8B_OLD, "T8b dispatch")
    want(text, 1, T8C_OLD, "T8c v1 tail")
    text = edit(text, T1_OLD, T1_NEW, "T1")
    text = edit(text, T2_OLD, T2_NEW, "T2")
    text = edit(text, T3_OLD, T3_NEW, "T3")
    text = edit(text, T4_OLD, T4_NEW, "T4", n=2)
    # v3's SHIFT comment byte-form also sits on the v4 rows kernel --
    # scope the edit to the v3 kernel's own text region.
    text = chunk_edit(
        text, V3_HEAD, V4_HEAD, T5_OLD, T5_NEW, "T5 v3 sig (chunk-scoped)"
    )
    text = chunk_edit(
        text, LAUNCH_HEAD, V2WRAP_HEAD, T6_OLD, T6_NEW, "T6 launch sig"
    )
    text = chunk_edit(
        text, LAUNCH_HEAD, V2WRAP_HEAD, T6B_OLD, T6B_NEW, "T6b stage1 kwarg"
    )
    text = edit(text, T7_OLD, T7_NEW, "T7", n=2)
    text = edit(text, T7B_OLD, T7B_NEW, "T7b", n=2)
    text = edit(text, T8_OLD, T8_NEW, "T8")
    text = edit(text, T8B_OLD, T8B_NEW, "T8b")
    text = edit(text, T8C_OLD, T8C_NEW, "T8c")
    # post-edit census
    want(text, 3, "WINDOW: tl.constexpr", "C1 three kernel WINDOWs")
    want(text, 1, "WINDOW=window,", "C2 stage1 pass")
    want(text, 1, "window: int,", "C3 launch sig")
    want(text, 2, "window: int = 0,", "C4 wrapper sigs")
    want(text, 2, "int(sliding_window or 0)", "C5 entry threading")
    want(text, 2, "tl.maximum(split_start, seq_len - WINDOW)", "C6 clamps")
    want(text, 1, "_start = tl.maximum(seq_len - WINDOW, 0)", "C7 solo start")
    return text


def build_eng(text: str) -> str:
    want(text, 1, E1_OLD, "E1 windowed branch")
    want(text, 1, E2_OLD, "E2 synth windowed branch")
    want(text, 3, "out = mx_decode_native(", "E0 native sites pre-census")
    text = edit(text, E1_OLD, E1_NEW, "E1")
    text = edit(text, E2_OLD, E2_NEW, "E2")
    want(text, 1, "out = mx_decode_native(", "C8 verify-path native remains")
    want(text, 3, "sliding_window=self.sliding_window", "C9 window passes")
    want(text, 2, "results/2026-11-29-p647-r277-prefill", "C10 provenance")
    return text


def main(ov: str) -> None:
    base = Path(ov)
    tri_p = base / TRI
    eng_p = base / ENG
    # UTF-8 EXPLICIT: the module bytes carry em-dashes and the Windows
    # default codec would mojibake every anchor (the rig's Linux
    # python3 defaults to UTF-8; the self-test must hold everywhere).
    tri = tri_p.read_text(encoding="utf-8")
    eng = eng_p.read_text(encoding="utf-8")
    tri_md5_pre = _md5(tri)
    eng_md5_pre = _md5(eng)

    new_tri = build_tri(tri)
    new_eng = build_eng(eng)
    compile(new_tri, str(tri_p), "exec")
    compile(new_eng, str(eng_p), "exec")

    tri_p.write_text(new_tri, encoding="utf-8", newline="\n")
    eng_p.write_text(new_eng, encoding="utf-8", newline="\n")
    print(
        f"P278_FIX_BUILD_OK engine_md5={_md5(new_eng)} "
        f"triton_md5={_md5(new_tri)} "
        f"pre_engine_md5={eng_md5_pre} pre_triton_md5={tri_md5_pre}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: p278_fix_build.py <mx_kv-overlay-dir>")
    main(sys.argv[1])
