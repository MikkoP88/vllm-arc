#!/usr/bin/env python3
"""r410 - the FA2 pool view fix's stride-geometry proof + the seam census.

Proves, on the exact r409b banked geometry (raw pool dim=4 shape=(301, 1,
1152, 512) strides=(6893568, 512, 512, 1) dtype=uint8 -- the FlashAttention
wrapper class the wheel's flash_attn.py:1184 docstring documents, banked
live on both TP workers in results/2026-12-10-p77-r409b-lmc-probe), that
the r410 view construction is byte-true end-to-end:

  (1) VIEW-NESS: unflatten(3, (2, HS)).permute(0, 2, 1, 3, 4) on the
      strided raw pool is a pure view (same data_ptr, same storage) -- a
      silent copy can never pass the ptr identity gate;
  (2) ADDRESSING: element (P, N, 0, two, hs) of the view addresses byte
      P*6893568 + N*512 + two*256 + hs of the backing -- exactly the
      kernel's own [K(HS) | V(HS)] slot row (flash_attn.py:1233 the
      transpose(1,2).split(head_size, dim=-1) attention read, :1454 the
      reshape_and_cache_flash write; K first, V second);
  (3) TRANSFER: the r43 shadow's exact move pattern -- the size-1 squeeze
      reshape stays a view on the strided pool, advanced-index gather
      reads the true bytes for every sampled slot, advanced-index scatter
      writes exactly the addressed bytes (full-range ghost diff), the
      D2H->H2D round-trip is byte-identical, and the K/V order demo
      writes view[two=0] onto the row's first half (the kernel's
      key_cache side) and view[two=1] onto the second;
  (4) GUARD: the extended detector triple (s4==1, s3==HS, s1==2*HS)
      accepts the strided view, subsumes the old is_contiguous gate for
      the dense-lane class (regression proof), and the canonicalizing
      reshape is a no-op for the r410 form;
  (5) BLNHC TILING: the 11 per-layer views at bases 589,824 apart alias
      one backing and tile each page's 6,488,064-byte layer span
      disjointly -- the shared-pool law restated;
  (6) SEAM CENSUS: the installed lmcache 0.5.6 tree's CS-path transfer op
      sites (multi_layer_kv_transfer / mem_meta_to_uint64 / extract_kv
      defs and the NL_X_NB_BS_NH_CS consumers) and the installed wheel's
      K/V split law -- naming the ops the pre-fix salad ran through.

CPU-torch proof of a device-independent construction (torch view and
indexing semantics are identical across devices); the engine-side
confirmation is the r394g re-leg's [r43kvfmt]+[r43xfer] announces and
the score gates on the real XPU pool. No GPU, no engine boot, no imports
beyond torch + stdlib (the wheel/lmcache trees are located by walking
sys.path, never imported).

Prints one PASS/FAIL line per named check and a final tally; exits
non-zero on any FAIL.
"""

import glob
import math
import os
import random
import sys

import torch

FAILS = []
CHECKS = 0
CENSUS_LINES = []


def check(name, ok):
    global CHECKS
    CHECKS += 1
    tag = "PASS" if ok else "FAIL"
    print(f"[r410proof] {tag} {name}", flush=True)
    if not ok:
        FAILS.append(name)


def find_pkg_dir(name):
    for root in sys.path:
        if not root or not os.path.isdir(root):
            continue
        cand = os.path.join(root, name)
        if os.path.isdir(cand):
            return cand
        hit = glob.glob(os.path.join(root, name + "-*.dist-info"))
        if hit:
            cand2 = os.path.join(root, name)
            if os.path.isdir(cand2):
                return cand2
    return None


def main():
    nb, bs_n, row, hs = 301, 1152, 512, 256
    page_pitch = 6893568
    layer_span = bs_n * row  # 589,824: consecutive per-layer base offsets
    n_layers = 11
    backing_bytes = (nb - 1) * page_pitch + n_layers * layer_span
    pat = torch.arange(251, dtype=torch.uint8)
    backing = pat.repeat(math.ceil(backing_bytes / 251))[:backing_bytes]
    ghost = backing.clone()

    print(f"[r410proof] torch {torch.__version__} geometry NB={nb} BS={bs_n} "
          f"row={row} HS={hs} page_pitch={page_pitch} layer_span={layer_span} "
          f"backing={backing_bytes} B", flush=True)

    # --- (5) BLNHC tiling, stated first: the 11 layer views ---
    layer_views = []
    tiling_ok = True
    for lay in range(n_layers):
        tv = backing[lay * layer_span:].as_strided(
            (nb, 1, bs_n, row), (page_pitch, row, row, 1)
        )
        layer_views.append(tv)
        if tv.data_ptr() - backing.data_ptr() != lay * layer_span:
            tiling_ok = False
    check("11 per-layer views alias ONE backing at bases L*589824",
          tiling_ok and n_layers * layer_span <= page_pitch
          and (n_layers - 1) * layer_span + layer_span == 6488064)

    # --- (1)+(2) the r410 view on the exact banked geometry (layer 0) ---
    t0 = layer_views[0]
    check("raw pool class matches the r409b banked facts",
          tuple(t0.shape) == (nb, 1, bs_n, row)
          and tuple(t0.stride()) == (page_pitch, row, row, 1)
          and t0.dtype == torch.uint8 and not t0.is_contiguous())
    view = t0.unflatten(3, (2, hs)).permute(0, 2, 1, 3, 4)
    check("view-ness: data_ptr + storage identity (no silent copy)",
          view.data_ptr() == t0.data_ptr()
          and view.untyped_storage().data_ptr()
          == backing.untyped_storage().data_ptr())
    # torch 2.13 reports the singleton dim-2 stride as the natural
    # bs*row (589,824 here), not the raw axis-1 stride -- a semantically
    # irrelevant value for a size-1 axis (proven live: ptr identity and
    # the full-range gather/scatter below). Pin only the semantic axes.
    vs = view.stride()
    check("view shape + semantic strides (NB, BS, 1, TWO, HS; s0/s1/s3/s4)",
          tuple(view.shape) == (nb, bs_n, 1, 2, hs)
          and int(vs[0]) == page_pitch and int(vs[1]) == row
          and int(vs[3]) == hs and int(vs[4]) == 1)

    # --- (4) guard arithmetic, before the transfers that use it ---
    s = view.stride()
    hs_d = int(view.shape[4])
    check("detector r410 triple accepts the strided view",
          int(s[4]) == 1 and int(s[3]) == hs_d and int(s[1]) == 2 * hs_d)
    check("the OLD is_contiguous gate would reject this class "
          "(the r409b [r409disc] conviction, arithmetic replay)",
          not view.is_contiguous())
    check("detector canonicalization is a no-op for the r410 form "
          "(NH at dim 2, bs at dim 1)",
          int(view.shape[2]) == 1 and int(view.shape[1]) >= 16)
    dense = torch.arange(64 * 1152 * 2 * 256, dtype=torch.int64).to(torch.uint8)
    dense5 = dense.reshape(64, 1152, 1, 2, 256)
    sd = dense5.stride()
    check("dense r43 view still passes the triple (contiguity subsumed)",
          int(sd[4]) == 1 and int(sd[3]) == 256 and int(sd[1]) == 512)

    # --- (3) the r43 shadow's exact move pattern on the strided pool ---
    paged = view.reshape(nb, bs_n, 2, hs)  # the shadow's size-1 squeeze
    check("shadow squeeze reshape is a view on the strided pool",
          paged.data_ptr() == view.data_ptr())
    rng = random.Random(410)
    slots = torch.tensor(rng.sample(range(nb * bs_n), 64), dtype=torch.long)
    bi = slots // bs_n
    bo = slots % bs_n
    gathered = paged[bi, bo, :, :]
    ok_gather = True
    for i in range(slots.numel()):
        sslot = int(slots[i])
        addr = (sslot // bs_n) * page_pitch + (sslot % bs_n) * row
        for two in range(2):
            for h in range(hs):
                if int(gathered[i, two, h]) != int(backing[addr + two * hs + h]):
                    ok_gather = False
    check("advanced-index gather reads the true bytes for every slot "
          "(64 x 512 bytes, exact)", ok_gather)

    src = torch.empty((slots.numel(), 2, hs), dtype=torch.uint8)
    for i in range(slots.numel()):
        src[i] = ((torch.arange(2 * hs, dtype=torch.int64) % 251
                   + 37 * i) % 251).reshape(2, hs).to(torch.uint8)
    paged[bi, bo, :, :] = src
    diff_idx = (backing != ghost).nonzero().flatten()
    written = set()
    for i in range(slots.numel()):
        sslot = int(slots[i])
        base_w = (sslot // bs_n) * page_pitch + (sslot % bs_n) * row
        written.update(range(base_w, base_w + row))
    ok_scatter_place = (diff_idx.numel() == len(written)
                        and all(int(x) in written for x in diff_idx.tolist()))
    ok_scatter_vals = True
    for i in range(slots.numel()):
        sslot = int(slots[i])
        base_w = (sslot // bs_n) * page_pitch + (sslot % bs_n) * row
        for two in range(2):
            for h in range(hs):
                if int(backing[base_w + two * hs + h]) != int(src[i, two, h]):
                    ok_scatter_vals = False
    check("scatter changes EXACTLY the addressed ranges (full ghost diff)",
          ok_scatter_place)
    check("scatter writes the exact payload bytes (64 x 512, exact)",
          ok_scatter_vals)

    # round-trip: fresh pool = the pre-scatter ghost backing; D2H->H2D
    ghost_view = ghost.as_strided((nb, 1, bs_n, row), (page_pitch, row, row, 1))
    ghost_paged = (ghost_view.unflatten(3, (2, hs))
                   .permute(0, 2, 1, 3, 4).reshape(nb, bs_n, 2, hs))
    ghost_paged[bi, bo, :, :] = gathered
    regather = ghost_paged[bi, bo, :, :]
    check("D2H->H2D round-trip byte-identical (64 slots, full rows)",
          torch.equal(regather, gathered))
    ok_rt_ranges = True
    for i in range(slots.numel()):
        sslot = int(slots[i])
        base_w = (sslot // bs_n) * page_pitch + (sslot % bs_n) * row
        for two in range(2):
            for h in range(hs):
                if int(ghost[base_w + two * hs + h]) != int(gathered[i, two, h]):
                    ok_rt_ranges = False
    check("round-trip wrote the exact addressed bytes into the fresh pool",
          ok_rt_ranges)

    # K/V order demo: view[two=0] -> the row's FIRST half (key_cache side
    # of the wheel's split), view[two=1] -> the second (value_cache side)
    kv_src = torch.empty((slots.numel(), 2, hs), dtype=torch.uint8)
    kv_src[:, 0, :] = 0x5A
    kv_src[:, 1, :] = 0xA5
    ghost_paged[bi, bo, :, :] = kv_src
    ok_order = True
    for i in range(slots.numel()):
        sslot = int(slots[i])
        base_w = (sslot // bs_n) * page_pitch + (sslot % bs_n) * row
        if not all(int(ghost[base_w + h]) == 0x5A for h in range(hs)):
            ok_order = False
        if not all(int(ghost[base_w + hs + h]) == 0xA5 for h in range(hs)):
            ok_order = False
    check("K/V order: two=0 writes the row's first half (K), two=1 the "
          "second (V) -- full-range, the wheel's split law", ok_order)

    # --- (6) seam census + the installed wheel's split law ---
    lmc_dir = find_pkg_dir("lmcache")
    vg_dir = find_pkg_dir("vllm_gaudi")
    vllm_dir = find_pkg_dir("vllm")
    print(f"[r410proof] lmcache tree: {lmc_dir}", flush=True)
    print(f"[r410proof] vllm_gaudi tree: {vg_dir}", flush=True)
    print(f"[r410proof] vllm tree: {vllm_dir}", flush=True)
    needles = ("def multi_layer_kv_transfer", "def mem_meta_to_uint64",
               "def extract_kv", "def _tensor_from_ptr")
    for root, label in ((lmc_dir, "lmcache"), (vg_dir, "vllm_gaudi"),
                        (vllm_dir, "vllm")):
        if not root:
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dirpath, fn)
                with open(p, encoding="utf-8", errors="replace") as fh:
                    for ln, line in enumerate(fh, 1):
                        st = line.strip()
                        for nd in needles:
                            if st.startswith(nd) or st.startswith(f"static {nd}"):
                                rel = os.path.relpath(p, root)
                                CENSUS_LINES.append(
                                    f"[r410census] {label}/{rel}:{ln}: {nd}")
        # the CS-format consumer census, per-file counts
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for fn in sorted(filenames):
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dirpath, fn)
                with open(p, encoding="utf-8", errors="replace") as fh:
                    body = fh.read()
                n_cs = body.count("NL_X_NB_BS_NH_CS")
                if n_cs:
                    rel = os.path.relpath(p, root)
                    CENSUS_LINES.append(
                        f"[r410census] {label}/{rel}: NL_X_NB_BS_NH_CS x{n_cs}")
    for line in CENSUS_LINES:
        print(line, flush=True)
    check("seam census recorded (transfer-op defs + CS-format consumers)",
          any("multi_layer_kv_transfer" in x for x in CENSUS_LINES))

    # the FlashAttention wrapper lives in the UPSTREAM vllm wheel
    # (vllm/v1/attention/backends/flash_attn.py -- the file the p33_ref
    # extraction copied); search vllm first, then any package root.
    fa_path = None
    for cand_root in (vllm_dir, vg_dir, lmc_dir):
        if not cand_root:
            continue
        cand = os.path.join(cand_root, "v1", "attention", "backends",
                           "flash_attn.py")
        if os.path.isfile(cand):
            fa_path = cand
            break
    if fa_path and os.path.isfile(fa_path):
        with open(fa_path, encoding="utf-8", errors="replace") as fh:
            fa_lines = fh.readlines()
        split_sites = [i for i, ln_txt in enumerate(fa_lines, 1)
                       if ".split(self.head_size, dim=-1)" in ln_txt]
        doc_sites = [i for i, ln_txt in enumerate(fa_lines, 1)
                     if "[num_blocks, num_kv_heads, block_size, "
                     "2 * head_size]" in ln_txt]
        for i in split_sites:
            print(f"[r410wheel] flash_attn.py:{i}: the K/V split site "
                  "(key FIRST, value SECOND)", flush=True)
        for i in doc_sites:
            print(f"[r410wheel] flash_attn.py:{i}: the [NB, H, BS, 2*head_size] "
                  "pool docstring", flush=True)
        check("installed wheel carries the FA K/V split law "
              "(>=2 split sites + the pool docstring)",
              len(split_sites) >= 2 and len(doc_sites) >= 1)
    else:
        check("installed wheel flash_attn.py found", False)

    print(f"[r410proof] tally: {len(FAILS)} FAIL / "
          f"{CHECKS - len(FAILS)} PASS of {CHECKS}", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
