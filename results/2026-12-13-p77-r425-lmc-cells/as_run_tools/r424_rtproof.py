#!/usr/bin/env python3
"""r424_rtproof.py -- the offline CPU proof of the r424 CONTENT
ROUND-TRIP REGISTRY (the block the r424 generator APPENDS to the r420
probe overlay).

The r420 proof (r420_probeproof_p74s.py, byte-identical on this leg,
42 checks) proves the capture block's SEAMS -- each against its OWN
sides: the stored bundle against the frozen pool rows, the written
pool rows against the source bundle. It never compares the two ends of
the external store against each other. This proof exercises the NEW
block's own semantics, offline, on the image's own bytes (the same
transient class: docker run --rm --network none, NO engine boot, NO
GPU, torch on CPU):

  P0  the shipped overlay: md5 == the pin, no CR byte, the detector
      prefix byte-for-byte (the P0c law: the INSTALLED detector bytes,
      one blank line, then the capture block) -- the rt block sits at
      the END, the prefix untouched
  A   the rt block EXISTS after the overlay execs (the name the wrap
      calls + the pure core + the registry + the armed set) and the
      registry + the armed set start EMPTY; the proof rebinds the arm
      flag to a TEMP path of this transient (never the live /root
      signal), ABSENT at the start
  B   the STORE arm: a synthetic D2H seat call through _fm_wrap (the
      list-form ptrs, a REAL twin-copy stub under it) prints ONE [fm2]
      line AND ONE [r424rt] store line in the exact census form (p1=0:
      unarmed), and the registry holds every stored row
  C   the LOAD HIT arm: the H2D twin (the same rows handed back under
      the same slots) prints ONE [fm3] line AND ONE [r424rt] load line
      with hit == rows and miss == 0 -- stored-object == retrieved-
      object across the seat's two sides, the r423 verdict's ONE
      UNPROVEN LINK, reproduced on synthetic bytes -- and the line
      carries the record terms (src0 + the smin..smax bracket of the
      hits' first stores; p1n == 0: nothing armed yet) and the dev= +
      pid= rank tags
  D   the DELIBERATE-MISS control: ONE mutated row in the load slab
      reads miss == 1 (the registry is content-true, never vacuous)
      while the untouched rows still hit
  F   the FIRST-MATCH + RE-STORE round trip: the same content stored
      again under NEW slots does not overwrite the first store's
      lineage (the registry keeps the FIRST store), and a load from
      the new slots hits with src0 == the first store's index
  H   the SKIP-PREFIX arm: skip_prefix_n_tokens > 0 drops the SAME
      leading rows the fm mask drops (the rt rows are the frozen
      snapshot's rows -- never a misaligned slice) + the MIXED-LINEAGE
      load (H3/H4): rows first stored by two DIFFERENT store events
      load back with srcn == 2 and the record bracket smin..smax
      spanning both first-store indices
  I   the ZERO-ROW arm: unwritten (all-zero) pool memory is counted on
      both sides (store zero == rows; ONE hash for every zero row) and a
      shifted load of those rows hits with zhit == rows and off_miss == 0
      (the zero-row law) -- hits - zhit == 0 is the VACUOUS case the
      runner's non-vacuity term refuses
  J   THE ARMED WINDOW (the lineage law: a hit is the probe's own row
      iff an ARMED store carried it): every store so far printed p1=0
      and the armed set is EMPTY (J0); an unarmed re-store joins
      NOTHING (J1); the flag present -> the store prints p1=1 and joins
      EVERY row it carries (J2); a load mixing armed rows with rows an
      UNARMED store carried reads hit == rows with p1n < hits -- THE
      FOREIGN SHAPE, while the first-store bracket alone would read it
      the probe's (J3); the per-process identity's FALSE-GREEN class
      named: rows stored UNARMED load back hit == rows, miss == 0,
      off_miss == 0, smin..smax inside the window -- and p1n == 0 (J4);
      the flag removed -> p1=0 again, the armed set keeps the window's
      rows (J5)
  E   the ARMED-GATE silence: block_size=0 (the unarmed route) prints
      NO [r424rt] line -- the registry never fires off the armed seat
  G   the LINE-FORM census: every [r424rt] line starts with one of the
      exact prefixes the runner's census greps (store si=, load li=,
      the skip + fail classes) -- a line the census cannot count is a
      silent rt shortfall at the live leg

The wrap call chain is the REAL one: _fm_wrap -> the freeze (D2H) ->
the twin-copy stub standing in for the transfer -> the fm verify ->
the rt capture. Only the transfer itself is a twin (the r420 proof
does the same for its arms). The registry's pure core (the row hashing
+ the first-match law + the armed-set membership) is proven OFFLINE in
the generator's self-test on plain bytes; this proof adds the torch
plumbing on top.

Its FAIL is a REFUSAL: the runner runs this proof BEFORE the live leg
-- a live leg on a broken instrument reads as an rt census FAIL and
costs a boot.

Usage (in-image, the r418 recipe):
  docker run --rm --network none -v <proof>:/tmp/rt.py:ro \
    -v <overlay>:/tmp/ov.py:ro --entrypoint /bin/bash <image> -c \
    '<the LD_LIBRARY_PATH preamble>; /opt/venv/bin/python /tmp/rt.py \
     --overlay /tmp/ov.py --overlay-md5 <md5>'
Prints R424_RTPROOF_OK checks=<n> fails=<m> on the green path.
"""
import argparse
import hashlib
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout

import torch  # module-level: the slots() helper builds the padded mapping

PREFIX = "R424_RT_CHECK"
OK = "R424_RTPROOF_OK"
DET_REL = "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
LINE_FORMS = ("[r424rt] store si=", "[r424rt] load li=",
              "[r424rt] store skip", "[r424rt] RT-FAIL",
              "[r424rt] skip empty")
NL = 2      # layers (the live pool carries 11; the registry is layer-blind)
BS = 8      # tokens per block (the live block is 1152)
HS = 16     # the live hidden size is 256
NB = 8      # pool blocks
T = 16      # the slab's token axis -- the slot_mapping is padded to this
            # length (the live invariant: a -1 tail is the padding class the
            # fm mask exists to drop; a mask shorter than the token axis is
            # not a live form)
PAGE_TOKENS = NB * BS

CHECKS = 0
FAILS = []


def check(name, ok):
    global CHECKS
    CHECKS += 1
    tag = "PASS" if ok else "FAIL"
    print(f"{PREFIX} {tag} {name}", flush=True)
    if not ok:
        FAILS.append(name)


def picks(out, mark):
    return [ln for ln in out.splitlines() if ln.startswith(f"[{mark}]")]


def call(fn, *a, **kw):
    """One wrap call with stdout captured -> (text, exception)."""
    buf = io.StringIO()
    err = None
    with redirect_stdout(buf):
        try:
            fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            err = e
    return buf.getvalue(), err


def field(line, key):
    """The integer value of a `key=<int>` token on an rt line, or None."""
    for tok in line.split():
        if tok.startswith(key + "="):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                return None
    return None


def fill_pool(pool):
    """Unique bytes per (layer, block, offset, k/v): every row distinct."""
    for lid, page in enumerate(pool):
        for b in range(NB):
            for t in range(BS):
                base = (lid * 97 + b * 31 + t * 7) % 200
                page[b, t, 0, :] = base
                page[b, t, 1, :] = base + 1


def slots(*values):
    """A length-T slot_mapping: the valid slots then -1 padding (the live
    invariant: the slab's token axis and the slot_mapping are the SAME
    length; the -1 tail is the padding class the fm mask exists to drop --
    a mask shorter than the slab's token axis is not a live form)."""
    t = torch.full((T,), -1, dtype=torch.long)
    for i, v in enumerate(values):
        t[i] = v
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--overlay-md5", required=True)
    ap.add_argument("--kit-root", default=(
        "/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint"))
    args = ap.parse_args()

    # ---- P0: the shipped overlay bytes ----
    with open(args.overlay, "rb") as fh:
        ov_bytes = fh.read()
    with open(f"{args.kit_root}/lmc_kvfmt_detector.py", "rb") as fh:
        det_bytes = fh.read()
    got_md5 = hashlib.md5(ov_bytes).hexdigest()
    check("P0a the shipped overlay is the generated bytes (md5 == the "
          "pin; no CR byte)",
          got_md5 == args.overlay_md5 and b"\r" not in ov_bytes)
    check("P0b the overlay's detector prefix is the INSTALLED detector byte "
          "for byte (one blank line, then the capture block)",
          ov_bytes.startswith(det_bytes)
          and ov_bytes[len(det_bytes):len(det_bytes) + 1] == b"\n"
          and ov_bytes[len(det_bytes) + 1:].startswith(b"# ----"))

    # ---- exec the overlay standalone (its install probe runs muted) ----
    ns = {"__name__": "r424_rt_probe_det"}
    boot = io.StringIO()
    err = None
    with redirect_stdout(boot):
        try:
            exec(compile(ov_bytes, "r424_rt_probe_det.py", "exec"), ns)
        except Exception as e:  # noqa: BLE001
            err = e
    check("A1 the overlay execs standalone (no exception)", err is None)
    names = ("_rt_capture", "_rt_slots", "_rt_row_digest", "_rt_index_rows",
             "_rt_lookup_rows", "_RT_ROWS", "_RT_P1", "_RT_P1_FLAG")
    have = [nm for nm in names if nm in ns]
    check("A2 the rt block is present after the exec (the capture fn + "
          "the slot mask + the pure core + the registry + the armed set "
          "+ its flag)",
          have == list(names))
    check("A3 the registry starts EMPTY (no row carried in)",
          not ns.get("_RT_ROWS"))
    if err is not None or have != list(names):
        print(f"{OK.replace('_OK', '_FAIL')} checks={CHECKS} "
              f"fails={len(FAILS)} (the overlay did not exec)", flush=True)
        return 1
    check("A4 the armed set starts EMPTY (no store has been armed)",
          not ns["_RT_P1"])
    # the arm flag rebinds to THIS transient's temp dir: the live signal
    # path is the runner's to create and remove, never this proof's
    ns["_RT_P1_FLAG"] = os.path.join(tempfile.gettempdir(), "r424_rtproof_p1.on")
    flag = ns["_RT_P1_FLAG"]
    check("A5 the proof's arm flag is a TEMP path of this transient (never "
          "the live /root signal) and starts ABSENT",
          flag != "/root/rt_p1.on" and not os.path.exists(flag))

    import lmcache.lmcache_native as lmcache_native
    two_hs = ns["_FM_TWO_HS"]
    h2d_dir = int(lmcache_native.TransferDirection.H2D)
    d2h_dir = int(lmcache_native.TransferDirection.D2H)
    wrap = ns["_fm_wrap"]

    # the twin-copy stub standing in for the transfer (the r420 proof's
    # own shadow-twin law: D2H gathers the pool rows into the slab, H2D
    # scatters the slab rows into the pool, per layer; the skip prefix
    # is masked exactly as the real seat's valid mask is)
    def under(key_value, key_value_ptrs, slot_mapping, paged_memory_device,
              page_buffer_size, direction, engine_kv_format, block_size=0,
              head_size=0, skip_prefix_n_tokens=0, block_stride_elems=0):
        kv_device = key_value.device
        slots_kv = slot_mapping.to(dtype=torch.long).to(kv_device)
        valid = slots_kv >= 0
        if int(skip_prefix_n_tokens) > 0:
            valid[:int(skip_prefix_n_tokens)] = False
        valid_slots = slots_kv[valid]
        bs = int(block_size)
        if bs <= 0:
            return None  # the unarmed route: the real seat never divides
        bidx = valid_slots // bs
        boff = valid_slots % bs
        for lid in range(int(key_value.size(1))):
            paged = key_value_ptrs[lid]
            if int(direction) == h2d_dir:
                src = key_value[:, lid, valid, :].transpose(0, 1)
                paged[bidx, boff, :, :] = src.to(paged.device)
            else:
                got = paged[bidx, boff, :, :].to(kv_device)
                key_value[:, lid, valid, :] = got.transpose(0, 1)
        return None

    ns["_FM_UNDER"] = under
    layer_shape = (NB, BS, 2, HS)
    pool = [torch.zeros(layer_shape, dtype=torch.uint8) for _ in range(NL)]
    fill_pool(pool)

    n = 12
    slots_a = slots(*([2 * BS + t for t in range(BS)]
                      + [3 * BS + t for t in range(n - BS)]))
    slab = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    stores_seen = []  # every store line so far (J0 reads their p1= terms)

    # ---- B: the STORE arm (D2H) ----
    out, err = call(wrap, slab, pool, slots_a, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS)
    fm2 = picks(out, "fm2")
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    stores_seen += st
    check("B1 the D2H wrap prints ONE [fm2] line (the capture block intact)",
          err is None and len(fm2) == 1)
    check("B2 the D2H wrap prints ONE [r424rt] store line in the census form "
          "(p1=0: no arm flag)",
          len(st) == 1 and f" si=0 rows={n} blk=2-3 " in st[0]
          and " p1=0 " in st[0]
          and st[0].endswith(" dev=cpu pid=" + str(ns["_RT_PID"])))
    check("B3 the registry holds every stored row (one hash per row)",
          len(ns["_RT_ROWS"]) == n)

    # ---- C: the LOAD HIT arm (H2D, the same rows handed back) ----
    slab_load = slab.clone()
    out, err = call(wrap, slab_load, pool, slots_a, "cpu", PAGE_TOKENS,
                    h2d_dir, two_hs, block_size=BS, head_size=HS)
    fm3 = picks(out, "fm3")
    ld = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[1])]
    check("C1 the H2D wrap prints ONE [fm3] line (the capture block intact)",
          err is None and len(fm3) == 1)
    check("C2 the H2D wrap prints ONE [r424rt] load line with hit == rows "
          "and miss == 0 (stored-object == retrieved-object on the twin)",
          len(ld) == 1 and f" li=0 rows={n} hit={n} miss=0 " in ld[0])
    check("C3 the load line's record terms name the first store (src0 + "
          "the smin..smax bracket == 0: one store event so far), no hit "
          "is an all-zero row, and p1n == 0 (nothing armed)",
          len(ld) == 1 and " src0=0 srcblk=2" in ld[0]
          and " smin=0 smax=0 " in ld[0] and " zhit=0 " in ld[0]
          and " p1n=0 " in ld[0])
    check("C4 the load line carries the rank tags (dev= + pid= -- one "
          "registry per TP worker: the merged serve log needs the tag)",
          len(ld) == 1 and ld[0].endswith(" dev=cpu pid="
                                          + str(ns["_RT_PID"])))

    # ---- D: the DELIBERATE-MISS control, into the throwaway blocks 0 +
    # 1 (the twin SCATTERS the load slab into the pool: a mutated row
    # written into block 2 would stay there and read as a MISS in every
    # later arm that stores block 2 -- the registry reads the row
    # CONTENT, so the destination slots are free) ----
    slab_bad = slab.clone()
    slab_bad[:, :, 5, :] = slab_bad[:, :, 5, :] ^ 0xFF
    slots_d = slots(*([0 * BS + t for t in range(BS)]
                      + [1 * BS + t for t in range(n - BS)]))
    out, err = call(wrap, slab_bad, pool, slots_d, "cpu", PAGE_TOKENS,
                    h2d_dir, two_hs, block_size=BS, head_size=HS)
    ld = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[1])]
    hit = field(ld[0], "hit") if ld else None
    miss = field(ld[0], "miss") if ld else None
    smax = field(ld[0], "smax") if ld else None
    check("D the DELIBERATE-MISS control: one mutated row reads miss == 1 "
          "and the untouched rows still hit (hit == rows - 1; the record "
          "bracket stays 0..0 over the hits, zero offset misses)",
          err is None and len(ld) == 1 and miss == 1 and hit == n - 1
          and smax == 0 and field(ld[0], "off_miss") == 0)

    # ---- F: the first-match + re-store round trip ----
    for lid in range(NL):
        pool[lid][5, :BS, :, :] = pool[lid][2, :BS, :, :].clone()
    slots_b = slots(*([5 * BS + t for t in range(BS)]
                      + [6 * BS + t for t in range(n - BS)]))
    for lid in range(NL):
        pool[lid][6, :n - BS, :, :] = pool[lid][3, :n - BS, :, :].clone()
    slab_b = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    out, err = call(wrap, slab_b, pool, slots_b, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS)
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    stores_seen += st
    check("F1 the RE-STORE under new slots prints store si=1 (the second "
          "store event) with the same row count",
          err is None and len(st) == 1 and " si=1 rows=" in st[0])
    check("F2 the registry keeps the FIRST store's lineage (no overwrite: "
          "still one hash per distinct row)", len(ns["_RT_ROWS"]) == n)
    slab_c = slab_b.clone()
    out, err = call(wrap, slab_c, pool, slots_b, "cpu", PAGE_TOKENS, h2d_dir,
                    two_hs, block_size=BS, head_size=HS)
    ld = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[1])]
    check("F3 the load from the RE-STORED slots hits every row with "
          "src0 == 0 (the first-match law: the lineage is the FIRST "
          "store, never the latest duplicate)",
          err is None and len(ld) == 1 and f"hit={n} miss=0" in ld[0]
          and " src0=0 srcblk=2" in ld[0] and " smin=0 smax=0 " in ld[0])

    # ---- H: the skip-prefix arm (block 7: never stored before) ----
    skip = 3
    nh = 8
    slots_h = slots(*[7 * BS + t for t in range(nh)])
    slab_h = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    out, err = call(wrap, slab_h, pool, slots_h, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS,
                    skip_prefix_n_tokens=skip)
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    stores_seen += st
    check("H1 the SKIP-PREFIX store prints rows == the fm-masked row count "
          "(the leading skip_prefix_n_tokens rows dropped: the rt rows ARE "
          "the frozen snapshot's rows)",
          err is None and len(st) == 1
          and f" si=2 rows={nh - skip} blk=7-7 " in st[0])
    check("H2 the registry grew by exactly the masked rows (fresh block: "
          "one hash per un-skipped row)",
          len(ns["_RT_ROWS"]) == n + nh - skip)

    # ---- H3/H4: the MIXED-LINEAGE load (rows first stored by TWO
    # different store events: smin names the earliest first store, smax
    # the latest -- a RECORD bracket) ----
    nx = BS + nh - skip
    slots_x = slots(*([2 * BS + t for t in range(BS)]
                      + [7 * BS + skip + t for t in range(nh - skip)]))
    slab_x = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    out, err = call(wrap, slab_x, pool, slots_x, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS)
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    stores_seen += st
    check("H3 the MIXED store (known rows only: block 2 + the un-skipped "
          "block 7 rows) prints si=3 with the row count, no zero row, and "
          "grows the registry by NOTHING",
          err is None and len(st) == 1
          and f" si=3 rows={nx} blk=2-7 zero=0 " in st[0]
          and len(ns["_RT_ROWS"]) == n + nh - skip)
    out, err = call(wrap, slab_x, pool, slots_x, "cpu", PAGE_TOKENS, h2d_dir,
                    two_hs, block_size=BS, head_size=HS)
    ld = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[1])]
    check("H4 the MIXED-LINEAGE load: every row hits, srcn == 2, and the "
          "record bracket spans both first stores (smin == 0, smax == 2)",
          err is None and len(ld) == 1 and f"hit={nx} miss=0" in ld[0]
          and f" srcn=2 sbhit={nx} smin=0 smax=2 " in ld[0])

    # ---- I: the ZERO-ROW arm (unwritten pool memory) ----
    for lid in range(NL):
        pool[lid][4].zero_()
    slots_z = slots(*[4 * BS + t for t in range(BS)])
    slab_z = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    out, err = call(wrap, slab_z, pool, slots_z, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS)
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    stores_seen += st
    check("I1 the ZERO-ROW store counts every all-zero row (zero == rows: "
          "the rows the store was GIVEN empty)",
          err is None and len(st) == 1
          and f" si=4 rows={BS} blk=4-4 zero={BS} " in st[0])
    check("I2 the registry grows by exactly ONE hash (every zero row shares "
          "one digest)",
          len(ns["_RT_ROWS"]) == n + nh - skip + 1)
    slots_z2 = slots(*[4 * BS + (BS - 1 - t) for t in range(BS)])
    out, err = call(wrap, slab_z, pool, slots_z2, "cpu", PAGE_TOKENS,
                    h2d_dir, two_hs, block_size=BS, head_size=HS)
    ld = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[1])]
    zhit = field(ld[0], "zhit") if ld else None
    offm = field(ld[0], "off_miss") if ld else None
    check("I3 the SHIFTED zero load: every row hits, zhit == rows, "
          "off_miss == 0 (the zero-row law) -- hits - zhit == 0 is the "
          "VACUOUS case the runner's non-vacuity term refuses",
          err is None and len(ld) == 1 and f"hit={BS} miss=0" in ld[0]
          and zhit == BS and offm == 0 and " smin=4 smax=4 " in ld[0])

    # ---- J: THE ARMED WINDOW (the lineage law). The flag is this
    # transient's temp file: created = the runner's rt_boundary lo,
    # removed = rt_boundary hi. slots_x = block 2 (8 rows, first stored
    # at si=0) + block 7 rows 3..7 (first stored at si=2). slots_y =
    # block 2 + block 6 (block 6 rows 0..3 carry block 3's content,
    # stored UNARMED at si=0 and si=1). The load slabs carry the content
    # the twin store returns: slab_b (F's D2H fill) holds exactly block
    # 2's + block 6's rows ----
    check("J0 the UNARMED phase: every store line so far (five events) "
          "carries p1=0 and the armed set is EMPTY",
          len(stores_seen) == 5 and all(" p1=0 " in ln for ln in stores_seen)
          and not ns["_RT_P1"])
    slab_j = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    out, err = call(wrap, slab_j, pool, slots_x, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS)
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    check("J1 the UNARMED re-store (flag absent) prints p1=0 and joins "
          "NOTHING to the armed set",
          err is None and len(st) == 1 and f" si=5 rows={nx} " in st[0]
          and " p1=0 " in st[0] and not ns["_RT_P1"])
    with open(flag, "w", newline="\n") as fh:
        fh.write("on\n")
    out, err = call(wrap, slab_j, pool, slots_x, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS)
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    check("J2 the ARMED store (flag present) prints p1=1 and joins EVERY "
          "row it carries to the armed set (the registry itself grows by "
          "nothing: these rows were already indexed)",
          err is None and len(st) == 1 and f" si=6 rows={nx} " in st[0]
          and " p1=1 " in st[0] and len(ns["_RT_P1"]) == nx
          and len(ns["_RT_ROWS"]) == n + nh - skip + 1)
    slots_y = slots(*([2 * BS + t for t in range(BS)]
                      + [6 * BS + t for t in range(n - BS)]))
    slab_y = slab_b.clone()
    out, err = call(wrap, slab_y, pool, slots_y, "cpu", PAGE_TOKENS, h2d_dir,
                    two_hs, block_size=BS, head_size=HS)
    ld = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[1])]
    check("J3 the MIXED load (8 rows the armed store carried + 4 rows only "
          "an UNARMED store carried): every row hits, p1n == 8 < hits -- "
          "THE FOREIGN SHAPE (nonp1 == 4), while the first-store bracket "
          "alone reads 0..0",
          err is None and len(ld) == 1 and f"hit={n} miss=0" in ld[0]
          and f" p1n={BS} " in ld[0] and " smin=0 smax=0 " in ld[0]
          and field(ld[0], "off_miss") == 0)
    slots_w = slots(*[6 * BS + t for t in range(n - BS)])
    slab_w = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    slab_w[:, :, :n - BS, :] = slab_b[:, :, BS:BS + (n - BS), :]
    out, err = call(wrap, slab_w, pool, slots_w, "cpu", PAGE_TOKENS, h2d_dir,
                    two_hs, block_size=BS, head_size=HS)
    ld = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[1])]
    check("J4 the per-process identity's FALSE-GREEN class: the 4 rows "
          "stored UNARMED load back hit == rows, miss == 0, off_miss == 0, "
          "smin..smax == 0..0 -- and p1n == 0 names them NOT the probe's",
          err is None and len(ld) == 1 and f"hit={n - BS} miss=0" in ld[0]
          and " p1n=0 " in ld[0] and field(ld[0], "off_miss") == 0
          and " smin=0 smax=0 " in ld[0])
    os.remove(flag)
    out, err = call(wrap, slab_j, pool, slots_x, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=BS, head_size=HS)
    st = [ln for ln in picks(out, "r424rt") if ln.startswith(LINE_FORMS[0])]
    check("J5 the DISARMED store (flag removed) prints p1=0 and leaves the "
          "armed set at the window's rows",
          err is None and len(st) == 1 and " si=7 " in st[0]
          and " p1=0 " in st[0] and len(ns["_RT_P1"]) == nx)

    # ---- E: the armed-gate silence ----
    out, err = call(wrap, slab, pool, slots_a, "cpu", PAGE_TOKENS, d2h_dir,
                    two_hs, block_size=0, head_size=HS)
    check("E the ARMED-GATE silence: block_size=0 (the unarmed route) "
          "prints NO [r424rt] line",
          err is None and not picks(out, "r424rt")
          and picks(out, "fmroute"))

    # ---- G: the line-form census over a complete store + load pair ----
    corpus = io.StringIO()
    slab_d = torch.full((2, NL, T, HS), 0xEE, dtype=torch.uint8)
    with redirect_stdout(corpus):
        wrap(slab_d, pool, slots_b, "cpu", PAGE_TOKENS, d2h_dir, two_hs,
             block_size=BS, head_size=HS)
        wrap(slab_d, pool, slots_b, "cpu", PAGE_TOKENS, h2d_dir, two_hs,
             block_size=BS, head_size=HS)
    rt_lines = picks(corpus.getvalue(), "r424rt")
    check("G the LINE-FORM census: every [r424rt] line starts with a census "
          "prefix (a line the runner cannot count is a silent shortfall)",
          len(rt_lines) == 2
          and all(ln.startswith(LINE_FORMS) for ln in rt_lines))

    for nm in FAILS:
        print(f"R424_RT_FAILED {nm}", flush=True)
    print(f"{OK} checks={CHECKS} fails={len(FAILS)}", flush=True)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
