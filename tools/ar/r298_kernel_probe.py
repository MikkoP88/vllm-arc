#!/usr/bin/env python3
"""r298 -- the offline continuation-path A/B probe (r296/r297 NEXT step 2).

THE r297 DISPATCH CORRECTION (why this file is a flash A/B, not a dequant
A/B): the banked r297 dispatch map was WRONG on the q-lane. The live
wheel's platforms/xpu.py get_attn_backend_cls routes ONLY
kv_cache_dtype.startswith("turboquant_") to TURBOQUANT; ``fp8_e4m3``
falls through to the STANDARD FlashAttention backend (qf3 serve.log:
"[xpu.py:199] Using Flash Attention backend.", zero turboquant lines,
pool arithmetic 398363/386484 = 1.0307 ~= 528/512 = plain-fp8 K+V per
token/head). So the fp8-KV lanes' continuation pays NO dequant pass at
all -- their O(ctx^2) lives INSIDE the paged-fp8 flash walk -- while the
MX lanes pay dequant + trim/transpose + concat + DENSE-fp16 flash and
still halve the prefill quadratic (r296: b 2.69-2.92e-9 vs 1.47-1.53e-9,
identical linear terms). The 2x must therefore be measured at the
FLASH stage, total-vs-total:

  fa_paged_fp8  the q-lane's exact call: paged fp8 pool
               [blocks, Hk, 832, 512] -> transpose(1,2) -> split(256)
               -> fp8 views + block_table + seqused_k + descale ones,
               causal, out= (wheel flash_attn.py forward 1233-1406
               replicated call-for-call).
  fa_paged_fp16 the paging control: same pool geometry, same gather,
               fp16 elements -- separates the paging cost from the
               fp8 cost.
  fa_dense_fp16 the MX lane's flash stage: dense fp16 [seq, Hk, D],
               cu_seqlens_k (wheel turboquant_attn._flash_attn_varlen
               372-407 replicated; out allocated inside, as there).
  mx_dequant_*  the MX dequant stage alone: mx_dequant_cache at block
               1600, slots 272/528/400, cached_len = rung - 8192.
  mx_cast_concat the MX stage 2: trim/transpose + slice-assign concat
               + live-chunk copy (our engine.py 1584-1593; the .to(fp16)
               is a no-op view there -- the dequant already emits fp16).

Both flash forms land in the same vllm_xpu_kernels
flash_attn_interface.flash_attn_varlen_func (xpu_ops staticmethod,
wheel _xpu_ops.py 957-1034; num_splits/fa_version are API-compat NO-OPS
on XPU -- the forward does not pass them on).

Geometry from the model config text_config (qwen3.8 VL wrapper):
kv_heads 4 -> Hk=2 (TP2), q heads 24 -> Hq=12, head_dim D=256; blocks
832 (q-lane) / 1600 (MX lane) from the banked r290 serve logs; q_len =
8192 (the engine chunk width, MNBT).

Correctness cells: cross-lane value agreement -- the fp8 pool and the
fp16 lanes are filled with the SAME decoded values (k_dec = fp8(k).fp16
-- e4m3 decode is exact), so all three flash outs must agree to fp16
roundoff at the no-offset rung (8192) AND the offset rung (16384,
causal right-aligned at cached_len); an SDPA cell with the engine's
true-position mask (engine.py fallback 1614-1628) adjudicates alignment
at the offset rung. Reference-decode cells per MX format (probe-mode
canary law). NaN-poison canary on the first launch per lane (r224).
Forced sweep (5 timed reps, median); same-box A/B (kernel binary-layout
dice law); no engine boot, no port 8000 (the container runs with
--network none).

Rig window: W14 (radiance-test) owns essentially ALL of the merged
dual-tile device's 31.9 GiB while it serves, so the probe runs in the
standard arc-leg window: W14 stopped before, restored after with the
CLEAN recipe (r262_w14_restore.sh) -- clean GPUs, uncontended lanes.
Container: --entrypoint /opt/venv/bin/python on cert31 (the image's
default ENTRYPOINT sources oneAPI setvars.sh, whose sycl/ur loader
order breaks torch import in transient containers -- urDeviceWaitExp
LIBUR_LOADER_0.12; the venv's bundled stack needs no oneAPI env; the
proven probe form, b70_probe21_d2d.sh).

Deviations from the engine, all noise-class and noted: workspace/dense
buffers hoisted per rung (the caching allocator makes torch.empty ~us);
randn sources replace real activations (rate A/B is value-independent).
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

OUT_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
MX_PKG = sys.argv[2] if len(sys.argv) > 2 else "/p298/mx_pkg"
CFG_CANDIDATES = (
    "/models/target/config.json",
    "/models/qwen3.8-27b-fp8/config.json",
)

DEV = torch.device("xpu")
D = 256          # head_dim (asserted from the model config)
HK = 2           # KV heads per GPU (TP2 of 4)
HQ = 12          # query heads per GPU (TP2 of 24)
Q_LEN = 8192     # the engine's chunk width (MNBT, banked r290)
BLK_FA = 832     # q-lane attention block size (qf3 serve log, r290)
BLK_MX = 1600    # MX-lane attention block size (kvm4 serve log, r290)
RUNGS = [8192, 16384, 32768, 65536, 131072]
TIMED = 5
SCALE = 0.0625   # 1/sqrt(head_dim=256)
TOL_FLASH = 5e-2
TOL_DEQ = 2e-2

LUT_E4M3 = None
LUT_E2M1 = None


def log(msg):
    print(msg, flush=True)


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_luts():
    """256-entry e4m3fn (OCP FP8) + 16-entry e2m1 (MX FP4) decode tables."""
    global LUT_E4M3, LUT_E2M1
    e4 = []
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 7
        v = (s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)) if e > 0 \
            else (s * (m / 8.0) * (2.0 ** -6))
        if (b & 0x7F) == 0x7F:  # e4m3fn: S.1111.111 is NaN
            v = float("nan")
        e4.append(v)
    e2 = []
    for b in range(16):
        s = -1.0 if b & 8 else 1.0
        e = (b >> 1) & 3
        m = b & 1
        v = s * (1.0 + m * 0.5) * (2.0 ** (e - 1)) if e > 0 else s * (m * 0.5)
        e2.append(v)
    LUT_E4M3 = torch.tensor(e4, dtype=torch.float32, device=DEV)
    LUT_E2M1 = torch.tensor(e2, dtype=torch.float32, device=DEV)


def nibble_elems(bytes_row):
    """D elements from D/2 packed bytes: even = low nibble (engine law)."""
    lo = LUT_E2M1[bytes_row & 0xF]
    hi = LUT_E2M1[bytes_row >> 4]
    return torch.stack((lo, hi), dim=-1).reshape(-1)


def make_geometry():
    """Read the real model geometry (qwen3.8 VL wrapper: text_config)."""
    cfg = None
    for path in CFG_CANDIDATES:
        if Path(path).exists():
            cfg = json.loads(Path(path).read_text())
            log("model config: {}".format(path))
            break
    assert cfg is not None, "no config in {}".format(CFG_CANDIDATES)
    if "text_config" in cfg:
        cfg = cfg["text_config"]
    hkv = int(cfg.get("num_key_value_heads") or cfg["num_attention_heads"])
    hq = int(cfg["num_attention_heads"])
    hd = int(cfg.get("head_dim", 128))
    lts = cfg.get("layer_types") or []
    n_full = sum(1 for t in lts if "full" in str(t)) \
        or int(cfg.get("num_hidden_layers", 64))
    log("geometry: kv_heads={} q_heads={} head_dim={} full_attn_layers={}"
        " -> Hk/GPU={} Hq/GPU={} D={}".format(
            hkv, hq, hd, n_full, hkv // 2, hq // 2, hd))
    assert hd == D, "model head_dim {} != probe D {}".format(hd, D)
    assert hkv // 2 == HK and hq // 2 == HQ, "unexpected TP2 head split"
    return {"kv_heads": hkv, "q_heads": hq, "head_dim": hd,
            "full_layers": n_full}


def row_bytes(cache, bt, tok, head, blk):
    """The raw slot bytes at (tok, head): [block, pos, head, slot] row."""
    blk_id = int(bt[0, tok // blk])
    per_pos = cache.shape[2] * cache.shape[3]
    base = blk_id * (blk * per_pos) + (tok % blk) * per_pos \
        + head * cache.shape[3]
    return cache.view(-1)[base: base + cache.shape[3]].to(torch.int32)


def ref_mx_row(cache, bt, tok, head, fmt, blk):
    """Reference decode of one (tok, head) row from the MX cache.

    Mirrors _mx_full_dequant exactly (mx_layout law: each block is
    DATA first, THEN its ng=D/32 E8M0 scale codes): K data at
    row[0:kb] (kb = D//2 for e2m1 K else D), K scales at row[kb:kb+ng],
    V's block at v_off = kb + ng, V's scales after V's data.
    """
    ng = D // 32
    k4 = fmt == "mxfp4"
    v4 = fmt in ("mxfp4", "mxk8v4")
    row = row_bytes(cache, bt, tok, head, blk)
    kb = D // 2 if k4 else D
    v_off = kb + ng

    def scales(codes):
        return torch.exp2(codes.to(torch.float32) - 127.0).repeat_interleave(32)

    k = (nibble_elems(row[: kb]) if k4
         else LUT_E4M3[row[: kb]]) * scales(row[kb: kb + ng])
    if v4:
        vsc = row[v_off + D // 2: v_off + D // 2 + ng]
        v = nibble_elems(row[v_off: v_off + D // 2]) * scales(vsc)
    else:
        vsc = row[v_off + D: v_off + D + ng]
        v = LUT_E4M3[row[v_off: v_off + D]] * scales(vsc)
    return k, v


def sync():
    torch.xpu.synchronize()


def time_call(call, reps):
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        call()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts


def fill_paged(pool, bt, src, half_off, blk):
    """Scatter src [HK, seq, D] into pool pages via the block table.

    Unwritten positions keep the pool's poison fill -- exactly the
    engine's stale tail bytes, masked out by seqused_k.
    """
    n = src.shape[1]
    for p in range((n + blk - 1) // blk):
        lo = p * blk
        hi = min(lo + blk, n)
        pool[int(bt[0, p]), :, : hi - lo, half_off: half_off + D] = \
            src[:, lo:hi]


def sdpa_ref(q, k_full, v_full, cached):
    """The engine's fallback form (engine.py 1614-1628): true positions."""
    q_pos = torch.arange(q.shape[0], device=DEV).unsqueeze(1) + cached
    k_pos = torch.arange(k_full.shape[0], device=DEV).unsqueeze(0)
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k_full.transpose(0, 1).unsqueeze(0),
        v_full.transpose(0, 1).unsqueeze(0),
        attn_mask=k_pos <= q_pos,
        scale=SCALE,
        enable_gqa=True,
    )
    return out[0].transpose(0, 1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    build_luts()
    geo = make_geometry()

    # -- live wheel flash entry (byte-exact provenance) ---------------------
    import vllm
    import vllm._xpu_ops as xmod
    from vllm._xpu_ops import xpu_ops
    xpu_sha = sha256_of(xmod.__file__)
    log("wheel flash entry: {} sha256={}".format(xmod.__file__, xpu_sha[:16]))
    log("vllm {} torch {} triton {}".format(
        vllm.__version__, torch.__version__, triton.__version__))

    # -- our MX package, byte-exact from the shipped tree -------------------
    sys.path.insert(0, str(Path(MX_PKG).parent))
    from mx_pkg import mx_dequant
    from mx_pkg.mx_layout import slot_bytes
    for f in ("mx_dequant.py", "triton_mx_decode.py", "mx_layout.py",
              "mx_quant.py"):
        log("mx module {} sha256={}".format(
            f, sha256_of(Path(MX_PKG) / f)[:16]))

    formats = [
        ("mx_mxfp4", "mxfp4"),
        ("mx_mxfp8", "mxfp8"),
        ("mx_mxk8v4", "mxk8v4"),
    ]
    log("slot bytes: " + ", ".join(
        "{}={}".format(nm, slot_bytes(D, fm)) for nm, fm in formats))

    try:
        free_b, total_b = torch.xpu.mem_get_info()
    except AttributeError:
        free_b, total_b = 4 * 2**30, 32 * 2**30
    log("xpu {} mem free {:.2f} GiB / total {:.2f} GiB".format(
        torch.xpu.get_device_name(0), free_b / 2**30, total_b / 2**30))

    Q = torch.randn(Q_LEN, HQ, D, dtype=torch.float16, device=DEV)
    CU_Q = torch.tensor([0, Q_LEN], dtype=torch.int32, device=DEV)
    # the kernel normalizes descale to a view of a SINGLE scalar tensor
    # (vllm_xpu_kernels _normalize_descale_tensor asserts 1-element
    # storage) -- the engine passes _k_scale.expand((1, num_kv_heads)),
    # a broadcast view over the scalar's storage. Mirror exactly.
    KDES = torch.ones((), dtype=torch.float32, device=DEV).expand(1, HK)
    VDES = torch.ones((), dtype=torch.float32, device=DEV).expand(1, HK)

    results = []
    cells = []
    all_ok = True

    def record(lane, rung, med, best, ts, kv_b):
        results.append({
            "lane": lane, "rung": rung, "ms_med": med, "ms_best": best,
            "ms_all": ts,
            "gb_s": kv_b / (med / 1e3) / 1e9,
        })
        log("  {} rung {:>6}: med {:8.2f} ms  best {:8.2f}  {:7.1f} GB/s"
            .format(lane, rung, med, best, kv_b / (med / 1e3) / 1e9))

    def make_paged(key, val, out, sq, sl, btab, kdes, vdes):
        """The q-lane's flash call (wheel flash_attn.py 1381-1406;
        num_splits is an API no-op on XPU -- the forward drops it)."""
        def go():
            xpu_ops.flash_attn_varlen_func(
                q=Q, k=key, v=val, out=out,
                cu_seqlens_q=CU_Q, max_seqlen_q=Q_LEN,
                seqused_k=sq, max_seqlen_k=sl,
                softmax_scale=SCALE, causal=True,
                block_table=btab,
                alibi_slopes=None, window_size=None, softcap=0.0,
                scheduler_metadata=None, fa_version=2,
                q_descale=None, k_descale=kdes, v_descale=vdes,
                dynamic_causal=None, num_splits=0,
                s_aux=None, mask_mod=None, aux_tensors=None,
            )
        return go

    def make_dense(k, v, cuk, sl):
        """The MX lane's flash stage (wheel turboquant_attn
        _flash_attn_varlen 372-407; out allocated inside, as there)."""
        def go():
            return xpu_ops.flash_attn_varlen_func(
                q=Q, k=k, v=v,
                cu_seqlens_q=CU_Q, cu_seqlens_k=cuk,
                max_seqlen_q=Q_LEN, max_seqlen_k=sl,
                softmax_scale=SCALE, causal=True, fa_version=2,
            )
        return go

    def make_dequant(cache, btd, kb, vb, cached):
        def go():
            mx_dequant.mx_dequant_cache(cache, btd, kb, vb, cached)
        return go

    def make_concat(kb, vb, kf, vf, kc, vc, n):
        """The MX stage-2 concat (engine.py 1584-1593; the .to(fp16) is
        a no-op view in-engine -- the dequant already emits fp16)."""
        def go():
            k_cached = kb[0, :, :n, :].transpose(0, 1)
            v_cached = vb[0, :, :n, :].transpose(0, 1)
            kf[:n] = k_cached.to(torch.float16)
            kf[n:] = kc
            vf[:n] = v_cached.to(torch.float16)
            vf[n:] = vc
        return go

    # -- flash lanes: the paged-fp8 lane, its paging control, the MX dense --
    for rung in RUNGS:
        cached = rung - Q_LEN
        if rung > 65536 and free_b < 2 * 2**30:
            log("flash rung {} skipped (mem guard: {:.2f} GiB free)".format(
                rung, free_b / 2**30))
            continue

        # CPU sources; fp8 encodings and their exact fp16 decodes (the
        # values every flash lane must agree on).
        k_src = torch.randn(rung, HK, D, dtype=torch.float16)
        v_src = torch.randn(rung, HK, D, dtype=torch.float16)
        k8f = k_src.to(torch.float8_e4m3fn)
        v8f = v_src.to(torch.float8_e4m3fn)
        k_dec = k8f.to(torch.float16)
        v_dec = v8f.to(torch.float16)
        k8t = k8f.view(torch.uint8).transpose(0, 1).contiguous().to(DEV)
        v8t = v8f.view(torch.uint8).transpose(0, 1).contiguous().to(DEV)
        kdt = k_dec.transpose(0, 1).contiguous().to(DEV)
        vdt = v_dec.transpose(0, 1).contiguous().to(DEV)
        k_full = k_dec.contiguous().to(DEV)
        v_full = v_dec.contiguous().to(DEV)

        npg = (rung + BLK_FA - 1) // BLK_FA
        pool_n = npg + max(npg // 2, 2)
        bt = torch.randperm(pool_n)[:npg].to(torch.int32) \
            .unsqueeze(0).contiguous().to(DEV)
        pool8 = torch.full((pool_n, HK, BLK_FA, 2 * D), 0x7F,
                           dtype=torch.uint8, device=DEV)
        pool16 = torch.full((pool_n, HK, BLK_FA, 2 * D), float("nan"),
                            dtype=torch.float16, device=DEV)
        fill_paged(pool8, bt, k8t, 0, BLK_FA)
        fill_paged(pool8, bt, v8t, D, BLK_FA)
        fill_paged(pool16, bt, kdt, 0, BLK_FA)
        fill_paged(pool16, bt, vdt, D, BLK_FA)

        # the engine's exact view chain (flash_attn.py 1233-1255):
        # (B, H, N, 2D) -> transpose(1,2) -> split(D, -1); fp8 view only
        # on the quantized lane. HK=2 -> no singleton dims -> the
        # canonicalize step is a no-op here.
        key8, val8 = pool8.transpose(1, 2).split(D, dim=-1)
        key8 = key8.view(torch.float8_e4m3fn)
        val8 = val8.view(torch.float8_e4m3fn)
        key16, val16 = pool16.transpose(1, 2).split(D, dim=-1)

        seqused = torch.tensor([rung], dtype=torch.int32, device=DEV)
        cu_k = torch.tensor([0, rung], dtype=torch.int32, device=DEV)

        out8 = torch.full((Q_LEN, HQ, D), float("nan"),
                          dtype=torch.float16, device=DEV)
        out16 = torch.full((Q_LEN, HQ, D), float("nan"),
                           dtype=torch.float16, device=DEV)

        call_p8 = make_paged(key8, val8, out8, seqused, rung, bt, KDES, VDES)
        call_p16 = make_paged(key16, val16, out16, seqused, rung, bt,
                              KDES, VDES)
        call_d16 = make_dense(k_full, v_full, cu_k, rung)

        # NaN-poison canaries (r224): the dense lane's poison check needs
        # the out= form the engine never takes -- one direct call.
        for nm, call, out in (("fa_paged_fp8", call_p8, out8),
                              ("fa_paged_fp16", call_p16, out16)):
            call()
            sync()
            bad = int(torch.isnan(out).sum())
            if rung == RUNGS[0]:
                ok = bad == 0
                log("{} rung {} canary: nonfinite={} -> {}".format(
                    nm, rung, bad, "OK" if ok else "FAIL"))
                all_ok = all_ok and ok
            else:
                assert bad == 0, "{} rung {} canary regression".format(nm, rung)
        out_poison = torch.full((Q_LEN, HQ, D), float("nan"),
                                dtype=torch.float16, device=DEV)
        xpu_ops.flash_attn_varlen_func(
            q=Q, k=k_full, v=v_full, out=out_poison,
            cu_seqlens_q=CU_Q, cu_seqlens_k=cu_k,
            max_seqlen_q=Q_LEN, max_seqlen_k=rung,
            softmax_scale=SCALE, causal=True, fa_version=2,
        )
        bad = int(torch.isnan(out_poison).sum())
        if rung == RUNGS[0]:
            ok = bad == 0
            log("fa_dense_fp16 rung {} canary: nonfinite={} -> {}".format(
                rung, bad, "OK" if ok else "FAIL"))
            all_ok = all_ok and ok
        else:
            assert bad == 0, "fa_dense_fp16 rung {} canary regression".format(rung)

        # value-agreement cells at the first two rungs: all three lanes
        # compute on the SAME decoded values -> fp16-roundoff agreement.
        # The 8192 rung has no causal offset (convention-free); 16384
        # has it, and the SDPA cell adjudicates the true-position mask.
        # (wheel forward 1265-1273: descale tensors are computed
        # unconditionally, even for fp16 KV -- so both paged lanes carry
        # the ones-descale the engine would hand the kernel.)
        if rung in RUNGS[:2]:
            out8ref = out8.clone()
            out16ref = out16.clone()
            outdref = call_d16().clone()
            d_p8 = float((out8ref - outdref).abs().max())
            d_p16 = float((out16ref - outdref).abs().max())
            d_sd = None
            if rung == RUNGS[0]:
                # no causal offset at 8192: SDPA arbitrates the shared
                # convention; the offset rung gates on lane-vs-lane only.
                d_sd = float((sdpa_ref(Q, k_full, v_full, cached)
                              - outdref).abs().max())
                ok = d_p8 < TOL_FLASH and d_p16 < TOL_FLASH and d_sd < TOL_FLASH
            else:
                ok = d_p8 < TOL_FLASH and d_p16 < TOL_FLASH
            log("{} rung {}: |fp8-dense|={:.5f} |p16-dense|={:.5f} "
                "|sdpa-dense|={} -> {}".format(
                    "value cells" if rung == RUNGS[0] else "offset cells",
                    rung, d_p8, d_p16,
                    "{:.5f}".format(d_sd) if d_sd is not None else "n/a",
                    "OK" if ok else "FAIL"))
            cells.append({"rung": rung, "d_fp8_vs_dense": d_p8,
                          "d_p16_vs_dense": d_p16,
                          "d_sdpa_vs_dense": d_sd, "ok": ok})
            all_ok = all_ok and ok

        kv_b8 = rung * HK * D * 2 * 1
        kv_b16 = rung * HK * D * 2 * 2
        med, best, ts = time_call(call_p8, TIMED)
        record("fa_paged_fp8", rung, med, best, ts, kv_b8)
        med, best, ts = time_call(call_p16, TIMED)
        record("fa_paged_fp16", rung, med, best, ts, kv_b16)
        med, best, ts = time_call(call_d16, TIMED)
        record("fa_dense_fp16", rung, med, best, ts, kv_b16)

        del pool8, pool16, key8, val8, key16, val16, k_full, v_full
        del k8t, v8t, kdt, vdt, out8, out16, out_poison

    # -- MX dequant lanes (cached prefix only; 8192 has none) ---------------
    def run_dequant(name, fmt, rung):
        nonlocal all_ok
        sb = slot_bytes(D, fmt)
        cached = rung - Q_LEN
        alloc = (cached + BLK_MX - 1) // BLK_MX * BLK_MX
        nblocks = alloc // BLK_MX
        pool = nblocks + max(nblocks // 2, 2)
        cache = torch.randint(0, 256, (pool, BLK_MX, HK, sb),
                              dtype=torch.uint8, device=DEV)
        # decode-safe fill: bytes > 134 decode nonfinite in fp16 (the
        # 0x7F/0xFF e4m3 NaN encodings; E8M0 scales with
        # 2^(c-127)*448 >= 65504) and would trip the canary on a
        # CORRECT kernel -- remap. Kernel and ref decode the same
        # bytes either way, so the ref cells stay exact.
        cache[cache > 134] = 0x3C
        btd = torch.randperm(pool)[:nblocks].to(torch.int32) \
            .unsqueeze(0).contiguous().to(DEV)
        shape = (1, HK, alloc, D)
        k_buf = torch.full(shape, float("nan"), dtype=torch.float16, device=DEV)
        v_buf = torch.full(shape, float("nan"), dtype=torch.float16, device=DEV)

        go = make_dequant(cache, btd, k_buf, v_buf, cached)

        go()
        sync()
        # gate on the semantic region only (the engine trims at cached);
        # the tail past cached_len is workspace the engine never reads.
        bad = int(torch.isnan(k_buf[0, :, :cached]).sum()) + \
            int(torch.isnan(v_buf[0, :, :cached]).sum())
        if rung == RUNGS[1]:
            ok = bad == 0
            log("{} rung {} canary: nonfinite={} -> {}".format(
                name, rung, bad, "OK" if ok else "FAIL"))
            all_ok = all_ok and ok
        else:
            assert bad == 0, "{} rung {} canary regression".format(name, rung)

        if rung == RUNGS[1]:
            dmax = 0.0
            for tok in (0, cached // 3, cached // 2, cached - 1):
                for head in (0, HK - 1):
                    rk, rv = ref_mx_row(cache, btd, tok, head, fmt, BLK_MX)
                    dmax = max(
                        dmax,
                        float((rk - k_buf[0, head, tok].float()).abs().max()),
                        float((rv - v_buf[0, head, tok].float()).abs().max()),
                    )
            ok = dmax < TOL_DEQ
            log("{} ref cells: dmax={:.5f} -> {}".format(
                name, dmax, "OK" if ok else "FAIL"))
            all_ok = all_ok and ok

        med, best, ts = time_call(go, TIMED)
        elems = cached * HK * D * 2
        read_b = cached * HK * sb
        write_b = cached * HK * D * 2 * 2
        record(name, rung, med, best, ts, read_b + write_b)
        results[-1]["ns_per_elem"] = med * 1e6 / elems
        log("    {:.4f} ns/elem".format(results[-1]["ns_per_elem"]))
        del cache, k_buf, v_buf

    for rung in RUNGS[1:]:
        if rung > 65536 and free_b < 2 * 2**30:
            log("dequant rung {} skipped (mem guard)".format(rung))
            continue
        for nm, fmt in formats:
            run_dequant(nm, fmt, rung)

    # -- the MX cast/concat stage (engine.py 1584-1593) ----------------------
    for rung in RUNGS[1:]:
        if rung > 65536 and free_b < 2 * 2**30:
            continue
        cached = rung - Q_LEN
        alloc = (cached + BLK_MX - 1) // BLK_MX * BLK_MX
        nblocks = alloc // BLK_MX
        pool = nblocks + max(nblocks // 2, 2)
        sb = slot_bytes(D, "mxfp4")
        cache = torch.randint(0, 256, (pool, BLK_MX, HK, sb),
                              dtype=torch.uint8, device=DEV)
        cache[cache > 134] = 0x3C  # decode-safe fill (see run_dequant)
        btd = torch.randperm(pool)[:nblocks].to(torch.int32) \
            .unsqueeze(0).contiguous().to(DEV)
        k_buf, v_buf = (torch.full((1, HK, alloc, D), float("nan"),
                                   dtype=torch.float16, device=DEV)
                        for _ in range(2))
        mx_dequant.mx_dequant_cache(cache, btd, k_buf, v_buf, cached)
        key_chunk = torch.randn(Q_LEN, HK, D, dtype=torch.float16, device=DEV)
        val_chunk = torch.randn(Q_LEN, HK, D, dtype=torch.float16, device=DEV)
        k_full = torch.full((rung, HK, D), float("nan"),
                            dtype=torch.float16, device=DEV)
        v_full = torch.full((rung, HK, D), float("nan"),
                            dtype=torch.float16, device=DEV)

        go = make_concat(k_buf, v_buf, k_full, v_full,
                         key_chunk, val_chunk, cached)

        go()
        sync()
        bad = int(torch.isnan(k_full).sum()) + int(torch.isnan(v_full).sum())
        if rung == RUNGS[1]:
            ok = bad == 0
            log("mx_cast_concat rung {} canary: nonfinite={} -> {}".format(
                rung, bad, "OK" if ok else "FAIL"))
            all_ok = all_ok and ok
        else:
            assert bad == 0, "mx_cast_concat rung {} canary".format(rung)

        med, best, ts = time_call(go, TIMED)
        moved = (cached + rung + Q_LEN) * HK * D * 4  # buf reads + full writes
        record("mx_cast_concat", rung, med, best, ts, moved)
        del cache, k_buf, v_buf, k_full, v_full, key_chunk, val_chunk

    # -- the A/B table: q-lane total vs MX total, with stage splits ---------
    log("")
    log("=== continuation A/B (ms medians) ===")
    by = {}
    for r in results:
        by.setdefault(r["lane"], {})[r["rung"]] = r["ms_med"]
    ab = {}
    for rung in RUNGS:
        row = {ln: d.get(rung) for ln, d in by.items()}
        fp8 = row.get("fa_paged_fp8")
        d16 = row.get("fa_dense_fp16")
        cc = row.get("mx_cast_concat")
        dq4 = row.get("mx_mxfp4")
        dq8 = row.get("mx_mxfp8")
        dqk = row.get("mx_mxk8v4")
        mx_total = None
        if d16 is not None and cc is not None and dq4 is not None:
            mx_total = d16 + cc + dq4
        ratio = fp8 / mx_total if (fp8 and mx_total) else None
        ab[rung] = {
            "fa_paged_fp8": fp8, "fa_paged_fp16": row.get("fa_paged_fp16"),
            "fa_dense_fp16": d16, "mx_dequant_mxfp4": dq4,
            "mx_dequant_mxfp8": dq8, "mx_dequant_mxk8v4": dqk,
            "mx_cast_concat": cc, "mx_total": mx_total, "fp8_over_mx": ratio,
        }
        log("  rung {:>6}: fp8 {:>8.2f}  p16 {:>8.2f}  d16 {:>8.2f} | "
            "deq4 {:>7.2f} cc {:>7.2f} | MX_TOTAL {:>8.2f}  fp8/MX {}".format(
                rung,
                fp8 if fp8 else -1.0,
                row.get("fa_paged_fp16") or -1.0,
                d16 if d16 else -1.0,
                dq4 if dq4 else -1.0,
                cc if cc else -1.0,
                mx_total if mx_total else -1.0,
                "{:.2f}x".format(ratio) if ratio else "-"))

    payload = {
        "env": {
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "triton": triton.__version__,
            "xpu": torch.xpu.get_device_name(0),
            "xpu_ops_sha256": xpu_sha,
            "geometry": geo,
            "d": D, "hk": HK, "hq": HQ, "q_len": Q_LEN,
            "blk_fa": BLK_FA, "blk_mx": BLK_MX,
            "free_gib": free_b / 2**30,
        },
        "results": results,
        "cells": cells,
        "ab": ab,
        "all_ok": all_ok,
    }
    (OUT_DIR / "r298_probe.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log("PROBE_DONE all_ok={}".format(all_ok))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
