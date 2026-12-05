# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/xpu/telemetry.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: the vllm_gaudi.models.qwen4_exp self-path -> vllm_gaudi.xpu.qwen4 (the flattened port path; 1 line).
# SPDX-License-Identifier: Apache-2.0
# Radiance XPU telemetry — comprehensive, env-gated capture points for the
# Qwen4Exp forward path. Zero overhead when RADIANCE_TEL is unset.
#
# Env knobs:
#   RADIANCE_TEL=1                master gate
#   RADIANCE_TEL_DIR=<dir>        output dir (default /tmp/radiance_tel)
#   RADIANCE_TEL_MAX_STEPS=<n>    stop recording after n engine steps (0=∞)
#   RADIANCE_TEL_LAYERS=<csv>     restrict per-layer capture (default all)
#   RADIANCE_TEL_DUMP_LAYERS=<csv>raw-tensor (.pt) dump for these layers
#   RADIANCE_TEL_TOPK=<n>         logits top-k to record (default 5)
#   RADIANCE_TEL_SLOTS=1          per-slot max-abs profiles of GDN state caches
#
# Output: steps.jsonl — one JSON record per capture point, fields:
#   {step, where, layer, shape, dtype, min, max, mean, std, nan, inf,
#    p1, p99, extra{...}} plus ALARM records for non-finite values and
#   topk records {step, where="logits", topk:[(id,logit)...]}.

from __future__ import annotations

import json
import os
from typing import Any

import torch

_ENABLED = os.getenv("RADIANCE_TEL", "0") == "1"
_DIR = os.getenv("RADIANCE_TEL_DIR", "/tmp/radiance_tel")
_MAX_STEPS = int(os.getenv("RADIANCE_TEL_MAX_STEPS", "64"))
_LAYERS: set[int] | None = None
if _ENABLED and os.getenv("RADIANCE_TEL_LAYERS"):
    _LAYERS = {
        int(x) for x in os.getenv("RADIANCE_TEL_LAYERS", "").split(",")
        if x.strip()
    }
_DUMP_LAYERS: set[int] = set()
if _ENABLED and os.getenv("RADIANCE_TEL_DUMP_LAYERS"):
    _DUMP_LAYERS = {
        int(x) for x in os.getenv("RADIANCE_TEL_DUMP_LAYERS", "").split(",")
        if x.strip()
    }
_TOPK = int(os.getenv("RADIANCE_TEL_TOPK", "5"))
_SLOTS = os.getenv("RADIANCE_TEL_SLOTS", "0") == "1"
_DUMP_MAX_STEPS = int(os.getenv("RADIANCE_TEL_DUMP_MAX_STEPS", "3"))
_CAP_DUMP = os.getenv("RADIANCE_TEL_CAP_DUMP", "0") == "1"
_DUMP_STEPS: set[int] | None = None
if _ENABLED and os.getenv("RADIANCE_TEL_DUMP_STEPS"):
    _DUMP_STEPS = {
        int(x) for x in os.getenv("RADIANCE_TEL_DUMP_STEPS", "").split(",")
        if x.strip()
    }
_CAP_DUMP_MAX_NUMEL = int(os.getenv("RADIANCE_TEL_CAP_DUMP_MAX_NUMEL",
                                    "2000000"))

_step = -1
_fh = None
_GDN_L0: list[Any] | None = None  # [conv_state, ssm_state] of GDN layer 0


def _gdn_l0() -> list[Any] | None:
    return _GDN_L0


def _set_gdn_l0(kv: list[Any]) -> None:
    global _GDN_L0
    _GDN_L0 = kv


def _profile_l0(tag: str) -> None:
    """Slot-profile of GDN layer-0 state caches (for align-copy tracing)."""
    if _GDN_L0 is None or _fh is None:
        return
    try:
        for name, t in (("conv", _GDN_L0[0]), ("ssm", _GDN_L0[1])):
            a = t.detach().abs().flatten(1).max(dim=1).values.float()
            n = int(a.numel())
            vals, idx = torch.topk(a, min(6, n))
            _fh.write(json.dumps({
                "step": _step, "where": f"align.L0.{tag}.{name}",
                "n_slots": n,
                "top": [[int(i), round(float(v), 3)] for i, v in
                        zip(idx.tolist(), vals.tolist())],
                "n_big": int((a > 100).sum()),
            }) + "\n")
    except Exception as e:
        _fh.write(json.dumps({
            "step": _step, "where": "ALIGN-PROF-ERR",
            "error": f"{type(e).__name__}: {e}"}) + "\n")


def install_mamba_align_telemetry() -> None:
    """Trace the stock align-mode mamba state-copy machinery: call sites,
    arguments, per-state geometry, and L0 cache profiles around each call."""
    if not _ENABLED:
        return
    try:
        from vllm.v1.worker import mamba_utils as mu
        from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh

        def _wrap_obj(obj, name, label):
            orig = getattr(obj, name)

            def wrapper(*a, **kw):
                if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                    _fh and _fh.write(json.dumps({
                        "step": _step, "where": f"align.{label}",
                        "args": [str(x)[:80] for x in a[:4]]}) + "\n")
                    _profile_l0(f"{label}.before")
                out = orig(*a, **kw)
                if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                    _profile_l0(f"{label}.after")
                return out

            setattr(obj, name, wrapper)

        # class-level wraps: patch on the class so instances route through
        _wrap_obj(mu.MambaSpecDecodeGPUContext, "run_fused_precopy",
                  "run_fused_precopy")
        _wrap_obj(mu.MambaSpecDecodeGPUContext, "run_fused_postprocess_align",
                  "run_fused_postprocess_align")
        _wrap_obj(mu.MambaSpecDecodeGPUContext, "run_fused_postprocess",
                  "run_fused_postprocess")
        _wrap_obj(mh.MambaHybridModelState, "preprocess_state",
                  "preprocess_state")
        _wrap_obj(mh.MambaHybridModelState, "postprocess_state",
                  "postprocess_state")
        note("align.telemetry-installed", "mamba align machinery wrapped")

        # After ctx init, dump the flattened per-state geometry table.
        _orig_init = mu.MambaSpecDecodeGPUContext.initialize_from_forward_context

        def init_and_dump(self, *a, **kw):
            out = _orig_init(self, *a, **kw)
            try:
                rows = []
                for i in range(self.num_states):
                    rows.append({
                        "i": i,
                        "base": hex(int(self.state_base_addrs[i].item())),
                        "stride": int(self.state_block_strides[i].item()),
                        "elem": int(self.state_elem_sizes[i].item()),
                        "inner": int(self.state_inner_sizes[i].item()),
                        "conv_w": int(self.state_conv_widths[i].item()),
                        "grp": int(self.state_group_indices[i].item()),
                    })
                note("align.geometry", f"{self.num_states} states", rows)
            except Exception as e:
                note("align.geometry-err", f"{type(e).__name__}: {e}")
            return out

        mu.MambaSpecDecodeGPUContext.initialize_from_forward_context = \
            init_and_dump

        # ---- stage 2: the unwrapped step-boundary suspects -------------
        def _pool_tag(p: int) -> str:
            """Attribute a raw device pointer to the L0 conv/ssm pools."""
            tags = []
            for nm, t in (("l0conv", _GDN_L0[0] if _GDN_L0 else None),
                          ("l0ssm", _GDN_L0[1] if _GDN_L0 else None)):
                if t is None:
                    continue
                b = t.data_ptr()
                if b <= p < b + t.numel() * t.element_size():
                    tags.append(f"{nm}+{p - b}")
            return ",".join(tags) or "-"

        def _wrap_mu(fn_name, label, argdump=True):
            if not hasattr(mu, fn_name):
                note(f"align.{label}-missing", "not present")
                return
            orig = getattr(mu, fn_name)

            def wrapper(*a, **kw):
                live = _MAX_STEPS and _step < min(_MAX_STEPS, 8)
                if live:
                    _fh and _fh.write(json.dumps({
                        "step": _step, "where": f"align.{label}",
                        "args": [str(x)[:80] for x in a[:4]]}) + "\n")
                    _profile_l0(f"{label}.before")
                out = orig(*a, **kw)
                if live:
                    _profile_l0(f"{label}.after")
                return out

            setattr(mu, fn_name, wrapper)

        _wrap_mu("do_mamba_copy_block", "do_mamba_copy_block")
        _wrap_mu("collect_mamba_copy_meta", "collect_mamba_copy_meta")

        # batch_memcpy: log the raw (src, dst, size) triples — the only
        # primitive that moves bytes between raw device addresses.
        _orig_bm = getattr(mu, "batch_memcpy", None)
        if _orig_bm is not None:
            def bm_traced(src_ptrs, dst_ptrs, sizes):
                live = _MAX_STEPS and _step < min(_MAX_STEPS, 8)
                if live and _fh:
                    try:
                        n = int(sizes.numel())
                        rows = []
                        sv = src_ptrs[:min(n, 6)].to("cpu").tolist()
                        dv = dst_ptrs[:min(n, 6)].to("cpu").tolist()
                        zv = sizes[:min(n, 6)].to("cpu").tolist()
                        for s, d, z in zip(sv, dv, zv):
                            rows.append([hex(int(s)) + f"|{_pool_tag(int(s))}",
                                         hex(int(d)) + f"|{_pool_tag(int(d))}",
                                         int(z)])
                        _fh.write(json.dumps({
                            "step": _step, "where": "align.batch_memcpy",
                            "n": n, "triples": rows}) + "\n")
                    except Exception as e:
                        note("align.bm-dump-err", f"{type(e).__name__}: {e}")
                    _profile_l0("batch_memcpy.before")
                out = _orig_bm(src_ptrs, dst_ptrs, sizes)
                if live:
                    _profile_l0("batch_memcpy.after")
                return out
            mu.batch_memcpy = bm_traced

        # compute_aligned_state_indices: also dump the produced block ids.
        _orig_casi = mu.MambaSpecDecodeGPUContext.\
            compute_aligned_state_indices

        def casi_and_dump(self, seq_lens, num_reqs):
            out = _orig_casi(self, seq_lens, num_reqs)
            if _MAX_STEPS and _step < min(_MAX_STEPS, 8) and _fh:
                try:
                    ids = out[:, :num_reqs].to("cpu").tolist()
                    _fh.write(json.dumps({
                        "step": _step,
                        "where": "align.aligned_state_indices",
                        "num_reqs": int(num_reqs),
                        "ids": ids}) + "\n")
                except Exception as e:
                    note("align.casi-dump-err", f"{type(e).__name__}: {e}")
            return out

        mu.MambaSpecDecodeGPUContext.compute_aligned_state_indices = \
            casi_and_dump

        # prepare_attn on the hybrid model-state (runs inside execute,
        # before forward; NOT covered by preprocess/postprocess wraps).
        _wrap_obj(mh.MambaHybridModelState, "prepare_attn", "prepare_attn")

        # QSA impl: bisect the writer between the KV scatter
        # (do_kv_cache_update) and the sparse kernel (forward_qsa), plus
        # the cache-tensor identity check vs the mamba ssm pool.
        try:
            from vllm_gaudi.xpu.qwen4.qsa import \
                Qwen4ExpQSAFlashAttentionImpl as QI

            for m, kv_arg, sm_arg in (("do_kv_cache_update", 4, 5),
                                      ("forward_qsa", 5, None)):
                fn = getattr(QI, m, None)
                if fn is None:
                    continue

                def mk(fn=fn, m=m, kv_arg=kv_arg, sm_arg=sm_arg):
                    def qwrapper(*a, **kw):
                        live = _MAX_STEPS and _step < min(_MAX_STEPS, 8)
                        if live and _fh:
                            try:
                                kv = kw.get("kv_cache") or (
                                    a[kv_arg]
                                    if len(a) > kv_arg else None)
                                rec = {
                                    "step": _step,
                                    "where": f"align.qsa.{m}",
                                    "argc": len(a),
                                    "arg_shapes": [
                                        (f"{list(x.shape)}:{x.dtype}"
                                         if isinstance(x, torch.Tensor)
                                         else type(x).__name__)
                                        for x in a[:8]
                                    ],
                                    "kv_ptr": (hex(kv.data_ptr())
                                               if isinstance(kv,
                                                             torch.Tensor)
                                               else "?"),
                                    "kv_shape": (list(kv.shape)
                                                 if isinstance(kv,
                                                               torch.Tensor)
                                                 else "?"),
                                    "kv_dtype": (str(kv.dtype)
                                                 if isinstance(kv,
                                                               torch.Tensor)
                                                 else "?"),
                                    "kv_stride": (list(kv.stride())
                                                  if isinstance(kv,
                                                                torch.Tensor)
                                                  else "?"),
                                    "is_l0_ssm": (
                                        isinstance(kv, torch.Tensor)
                                        and _GDN_L0 is not None
                                        and kv.data_ptr()
                                        == _GDN_L0[1].data_ptr()),
                                }
                                if sm_arg is not None \
                                        and len(a) > sm_arg \
                                        and isinstance(a[sm_arg],
                                                       torch.Tensor):
                                    sm = a[sm_arg]
                                    _fh.write(json.dumps({
                                        "step": _step,
                                        "where": f"align.qsa.{m}.sm",
                                        "sm_shape": list(sm.shape),
                                        "sm_dtype": str(sm.dtype),
                                        "sm_n": int(sm.numel()),
                                        "sm_min": int(sm.min()),
                                        "sm_max": int(sm.max()),
                                        "sm_neg": int((sm < 0).sum()),
                                        "sm_head64": sm.flatten()[
                                            :64].to("cpu").tolist(),
                                    }) + "\n")
                                _fh.write(json.dumps(rec) + "\n")
                            except Exception as e:
                                note(f"align.qsa.{m}.err",
                                     f"{type(e).__name__}: {e}"[:160])
                            _profile_l0(f"qsa.{m}.before")
                        out = fn(*a, **kw)
                        if live:
                            _profile_l0(f"qsa.{m}.after")
                        return out
                    return qwrapper
                setattr(QI, m, mk())
        except Exception as e:
            note("align.qsa-wrap-err", f"{type(e).__name__}: {e}")

        # execute_model entry/exit on the live runner (fork HPUModelRunner
        # overrides it; stock XPUModelRunner as fallback) + lazy
        # graph-runner replay/capture wrap + one-shot pool layout note.
        try:
            _RunnerCls = None
            try:
                from vllm_gaudi.v1.worker.hpu_model_runner import \
                    HPUModelRunner as _RunnerCls
            except Exception:
                from vllm.v1.worker.xpu_model_runner import \
                    XPUModelRunner as _RunnerCls

            _pool_note_done = [False]
            _gr_wrapped = [False]

            def _pool_note_once():
                if _pool_note_done[0] or _GDN_L0 is None or _fh is None:
                    return
                _pool_note_done[0] = True
                try:
                    _fh.write(json.dumps({
                        "step": _step, "where": "align.poollayout",
                        "l0conv": hex(_GDN_L0[0].data_ptr()),
                        "l0conv_nbytes": _GDN_L0[0].numel()
                        * _GDN_L0[0].element_size(),
                        "l0ssm": hex(_GDN_L0[1].data_ptr()),
                        "l0ssm_nbytes": _GDN_L0[1].numel()
                        * _GDN_L0[1].element_size(),
                    }) + "\n")
                except Exception as e:
                    note("align.poollayout-err", f"{type(e).__name__}: {e}")

            def _wrap_graph_runner(runner):
                if _gr_wrapped[0] or runner is None:
                    return
                _gr_wrapped[0] = True
                for m in ("replay", "capture", "capture_begin"):
                    fn = getattr(runner, m, None)
                    if fn is None:
                        continue

                    def mk(fn=fn, m=m):
                        def gwrapper(*a, **kw):
                            if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                                _fh and _fh.write(json.dumps({
                                    "step": _step,
                                    "where": f"align.graph.{m}"}) + "\n")
                                _profile_l0(f"graph.{m}.before")
                            out = fn(*a, **kw)
                            if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                                _profile_l0(f"graph.{m}.after")
                            return out
                        return gwrapper
                    setattr(runner, m, mk())

            _orig_exec = _RunnerCls.execute_model

            def exec_traced(self, *a, **kw):
                if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                    _fh and _fh.write(json.dumps({
                        "step": _step, "where": "align.exec.entry",
                        "cls": type(self).__name__}) + "\n")
                    _pool_note_once()
                    _wrap_graph_runner(
                        getattr(self, "xpu_graph_runner", None)
                        or getattr(self, "graph_runner", None))
                    _profile_l0("exec.entry")
                out = _orig_exec(self, *a, **kw)
                if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                    _profile_l0("exec.exit")
                return out

            _RunnerCls.execute_model = exec_traced

            # Dummy runs bypass execute_model entirely — wrap them, and
            # lazily wrap any graph-runner object on the runner instance.
            _gr_done = [False]

            def _wrap_graph_objs(self):
                if _gr_done[0]:
                    return
                _gr_done[0] = True
                for attr, val in list(vars(self).items()):
                    cname = type(val).__name__
                    if "Graph" not in cname and "graph" not in attr:
                        continue
                    for m in ("replay", "capture", "capture_begin",
                              "run", "warmup"):
                        fn = getattr(val, m, None)
                        if not callable(fn):
                            continue

                        def mk(fn=fn, m=m, cname=cname, attr=attr):
                            def gwrapper(*a, **kw):
                                if _MAX_STEPS and _step < min(_MAX_STEPS,
                                                              8):
                                    _fh and _fh.write(json.dumps({
                                        "step": _step,
                                        "where": f"align.graph.{m}",
                                        "obj": f"{cname}.{attr}"}) + "\n")
                                    _profile_l0(f"graph.{m}.before")
                                out = fn(*a, **kw)
                                if _MAX_STEPS and _step < min(_MAX_STEPS,
                                                              8):
                                    _profile_l0(f"graph.{m}.after")
                                return out
                            return gwrapper
                        setattr(val, m, mk())

            _orig_dummy = getattr(_RunnerCls, "_dummy_run", None)
            if _orig_dummy is not None:
                def dummy_traced(self, *a, **kw):
                    if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                        _fh and _fh.write(json.dumps({
                            "step": _step, "where": "align.dummy_run",
                            "args": [str(x)[:60] for x in a[:2]]}) + "\n")
                        _wrap_graph_objs(self)
                        _profile_l0("dummy_run.before")
                    out = _orig_dummy(self, *a, **kw)
                    if _MAX_STEPS and _step < min(_MAX_STEPS, 8):
                        _profile_l0("dummy_run.after")
                    return out
                _RunnerCls._dummy_run = dummy_traced
        except Exception as e:
            note("align.exec-wrap-err", f"{type(e).__name__}: {e}")
    except Exception as e:
        note("align.install-err", f"{type(e).__name__}: {e}")


def _watch_l0(tag: str) -> None:
    """Watch the L0 ssm pool around EVERY GDN layer during early steps —
    the first layer whose exit flips n_big names the poison writer."""
    if not _ENABLED or _fh is None or not _SLOTS or _GDN_L0 is None:
        return
    if _step > 2:
        return
    _cap_slots(f"watch.{tag}", _GDN_L0[1], 0)


_lw_done: set[int] = set()
_lw_nongdn: list[int] = [0]


def install_layer_watch(layer: Any, layer_idx: int) -> None:
    """Watch the L0 ssm pool around this whole decoder layer; for the first
    two non-GDN layers also wrap every child and grandchild module —
    localizes any OOB/misdirected write into the mamba state pool."""
    if not _ENABLED or not _SLOTS or layer_idx in _lw_done:
        return
    _lw_done.add(layer_idx)
    try:
        def mk(orig, tag):
            def w(*a, **kw):
                _watch_l0(f"{tag}.pre")
                out = orig(*a, **kw)
                _watch_l0(f"{tag}.post")
                return out
            return w

        lf = getattr(layer, "forward", None)
        if callable(lf):
            layer.forward = mk(lf, f"blk{layer_idx}")
        is_gdn = getattr(layer, "linear_attn", None) is not None
        if not is_gdn and _lw_nongdn[0] < 2:
            _lw_nongdn[0] += 1
            for name, child in layer.named_children():
                cf = getattr(child, "forward", None)
                if callable(cf):
                    child.forward = mk(cf, f"blk{layer_idx}.{name}")
                for gname, gchild in child.named_children():
                    gf = getattr(gchild, "forward", None)
                    if callable(gf):
                        gchild.forward = mk(
                            gf, f"blk{layer_idx}.{name}.{gname}")
        note("layerwatch.installed", layer_idx, {"gdn": is_gdn})
    except Exception as e:
        note("layerwatch.err", f"{type(e).__name__}: {e}", {"layer": layer_idx})


def _cap_slots(where: str, t: torch.Tensor, layer: int | None) -> None:
    """Per-slot max-abs profile: which cache slots hold large values."""
    if not _ENABLED or _fh is None or not _SLOTS:
        return
    if not _layer_ok(layer):
        return
    try:
        a = t.detach().abs().flatten(1).max(dim=1).values.float()
        n = int(a.numel())
        vals, idx = torch.topk(a, min(8, n))
        _fh.write(json.dumps({
            "step": _step, "where": where, "layer": layer,
            "n_slots": n,
            "top": [[int(i), round(float(v), 3)] for i, v in
                    zip(idx.tolist(), vals.tolist())],
            "n_big": int((a > 100).sum()),
            "n_active": int((a > 0).sum()),
        }) + "\n")
    except Exception as e:
        _fh.write(json.dumps({
            "step": _step, "where": "SLOT-ERR", "site": where,
            "layer": layer, "error": f"{type(e).__name__}: {e}"}) + "\n")


def enabled() -> bool:
    return _ENABLED


def step() -> int:
    return _step


def advance_step(num_tokens: int, extra: dict | None = None) -> None:
    """Called once per engine forward from the model-level forward."""
    global _step, _fh
    if not _ENABLED:
        return
    _step += 1
    if _MAX_STEPS and _step >= _MAX_STEPS:
        return
    if _fh is None:
        os.makedirs(_DIR, exist_ok=True)
        _fh = open(os.path.join(_DIR, "steps.jsonl"), "a", buffering=1)
    rec: dict[str, Any] = {
        "step": _step,
        "where": "engine",
        "num_tokens": int(num_tokens),
    }
    if extra:
        rec["extra"] = extra
    _fh.write(json.dumps(rec) + "\n")


def _stats(t: torch.Tensor) -> dict:
    f = t.detach()
    if f.dtype in (torch.bfloat16, torch.float16):
        f = f.float()
    elif not f.is_floating_point():
        f = f.float()
    nan = int(torch.isnan(f).sum())
    inf = int(torch.isinf(f).sum())
    if nan or inf:
        finite = f[torch.isfinite(f)]
        if finite.numel():
            mn, mx = finite.min().item(), finite.max().item()
            mean = finite.mean().item()
            std = finite.std().item() if finite.numel() > 1 else 0.0
            q = torch.quantile(finite.flatten()[:: max(1, finite.numel() // 10000)].cpu(),
                               torch.tensor([0.01, 0.99]))
            p1, p99 = float(q[0]), float(q[1])
        else:
            mn = mx = mean = std = p1 = p99 = 0.0
    else:
        mn, mx = f.min().item(), f.max().item()
        mean = f.mean().item()
        std = f.std().item() if f.numel() > 1 else 0.0
        sample = f.flatten()
        if sample.numel() > 10000:
            sample = sample[:: sample.numel() // 10000]
        q = torch.quantile(sample.cpu(), torch.tensor([0.01, 0.99]))
        p1, p99 = float(q[0]), float(q[1])
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).replace("torch.", ""),
        "min": mn, "max": mx, "mean": mean, "std": std,
        "nan": nan, "inf": inf, "p1": p1, "p99": p99,
    }


def _layer_ok(layer: int | None) -> bool:
    if _LAYERS is None:
        return True
    return layer is not None and layer in _LAYERS


def cap(where: str, t: torch.Tensor, layer: int | None = None,
        extra: dict | None = None) -> None:
    """Capture stats for one tensor at one point in the forward."""
    if not _ENABLED or _fh is None:
        return
    if _MAX_STEPS and _step >= _MAX_STEPS:
        return
    if not _layer_ok(layer):
        return
    try:
        s = _stats(t)
    except Exception as e:  # telemetry must never kill the serve
        _fh.write(json.dumps({
            "step": _step, "where": where, "layer": layer,
            "error": f"{type(e).__name__}: {e}"}) + "\n")
        return
    rec: dict[str, Any] = {"step": _step, "where": where, "layer": layer}
    rec.update(s)
    if extra:
        rec["extra"] = {k: v for k, v in extra.items()
                        if isinstance(v, (int, float, str, bool, list))}
    _fh.write(json.dumps(rec) + "\n")
    if s["nan"] or s["inf"]:
        _fh.write(json.dumps({
            "step": _step, "where": "ALARM", "site": where, "layer": layer,
            "nan": s["nan"], "inf": s["inf"]}) + "\n")
    # Raw-tensor dump for the full-model layer walk: same filter as the
    # stats above, restricted to explicit steps and small tensors so the
    # 4096-token dummy run and the GDN state pools never flood the disk.
    if _CAP_DUMP and (_DUMP_STEPS is None or _step in _DUMP_STEPS) \
            and t.numel() <= _CAP_DUMP_MAX_NUMEL:
        try:
            os.makedirs(_DIR, exist_ok=True)
            torch.save(t.detach().to("cpu", copy=True),
                       os.path.join(_DIR, f"t{_step}_L{layer}_{where}.pt"))
        except Exception as e:
            _fh.write(json.dumps({
                "step": _step, "where": "CAPDUMP-ERR", "site": where,
                "layer": layer, "error": str(e)}) + "\n")


def cap_many(where: str, named: dict[str, torch.Tensor],
             layer: int | None = None) -> None:
    for suffix, t in named.items():
        cap(f"{where}.{suffix}" if suffix else where, t, layer)


def cap_topk(where: str, logits_row: torch.Tensor, layer: int | None = None,
             extra: dict | None = None) -> None:
    """Capture top-k of the final logits row (decode) or last row (prefill)."""
    if not _ENABLED or _fh is None:
        return
    row = logits_row.detach().float()
    if row.dim() > 1:
        row = row[row.shape[0] - 1] if row.shape[0] else row.flatten()
    k = min(_TOPK, row.numel())
    vals, ids = torch.topk(row, k)
    rec = {
        "step": _step, "where": where, "layer": layer,
        "topk": [[int(i), round(float(v), 4)] for i, v in zip(ids.tolist(),
                                                              vals.tolist())],
    }
    if extra:
        rec["extra"] = extra
    _fh.write(json.dumps(rec) + "\n")


def dump(where: str, t: torch.Tensor, layer: int | None = None) -> None:
    """Raw-tensor dump for deep-diving selected layers/steps."""
    if not _ENABLED:
        return
    if layer is not None and layer not in _DUMP_LAYERS:
        return
    if layer is None and _DUMP_LAYERS:
        return
    if _step >= _DUMP_MAX_STEPS:
        return
    if _MAX_STEPS and _step >= _MAX_STEPS:
        return
    os.makedirs(_DIR, exist_ok=True)
    path = os.path.join(_DIR, f"s{_step}_L{layer}_{where}.pt")
    try:
        torch.save(t.detach().to("cpu", copy=True), path)
    except Exception as e:
        if _fh:
            _fh.write(json.dumps({
                "step": _step, "where": "DUMP-ERR", "site": where,
                "layer": layer, "error": str(e)}) + "\n")


def note(where: str, msg: str, extra: dict | None = None) -> None:
    """Free-form text note into the stream (config snapshots, warnings)."""
    if not _ENABLED:
        return
    global _fh
    if _fh is None:
        os.makedirs(_DIR, exist_ok=True)
        _fh = open(os.path.join(_DIR, "steps.jsonl"), "a", buffering=1)
    rec: dict[str, Any] = {"step": _step, "where": where, "msg": msg}
    if extra:
        rec["extra"] = extra
    _fh.write(json.dumps(rec) + "\n")


def install_gdn_telemetry(gdn_layer: Any, layer_idx: int) -> None:
    """Attach capture points to a QwenGatedDeltaNetAttention instance:
    projection in/out via forward hooks, states + params via a forward_xpu
    wrapper. Never raises into the model."""
    try:
        for attr in ("in_proj_qkvz", "in_proj_ba", "out_proj"):
            mod = getattr(gdn_layer, attr, None)
            if mod is None:
                continue

            def _mk(attr=attr):
                def hook(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cap(f"gdn.{attr}", t, layer_idx)
                return hook

            mod.register_forward_hook(_mk())

        orig = getattr(gdn_layer, "_forward_method", None) \
            or gdn_layer.forward_xpu
        noted = {"done": False}

        def tel_forward_xpu(hidden_states, *args, **kw):
            cap("gdn.hidden_in", hidden_states, layer_idx)
            kv = getattr(gdn_layer, "kv_cache", None)
            has_states = kv is not None and isinstance(kv, (list, tuple)) \
                and len(kv) >= 2
            if has_states and layer_idx == 0 and _GDN_L0 is None:
                _set_gdn_l0([kv[0], kv[1]])
            if has_states:
                cap("gdn.conv_state.pre", kv[0], layer_idx)
                cap("gdn.ssm_state.pre", kv[1], layer_idx)
                _cap_slots("gdn.ssm_slots.pre", kv[1], layer_idx)
                _watch_l0(f"lay{layer_idx}.pre")
                dump("ssm_pre", kv[1], layer_idx)
                dump("conv_pre", kv[0], layer_idx)
            if not noted["done"]:
                noted["done"] = True
                for nm in ("A_log", "dt_bias"):
                    t = getattr(gdn_layer, nm, None)
                    if t is not None:
                        cap(f"gdn.{nm}", t, layer_idx)
                conv = getattr(gdn_layer, "conv1d", None)
                if conv is not None and getattr(conv, "weight", None) is not None:
                    cap("gdn.conv1d_w", conv.weight, layer_idx)
                    if getattr(conv, "bias", None) is not None:
                        cap("gdn.conv1d_b", conv.bias, layer_idx)
                note("gdn.params-captured", layer_idx, {
                    "gqa_interleaved_layout":
                        bool(getattr(gdn_layer, "gqa_interleaved_layout", True)),
                    "prefix": str(getattr(gdn_layer, "prefix", "?")),
                })
            out = orig(hidden_states, *args, **kw)
            cap("gdn.out", out, layer_idx)
            if has_states:
                cap("gdn.conv_state.post", kv[0], layer_idx)
                cap("gdn.ssm_state.post", kv[1], layer_idx)
                _cap_slots("gdn.ssm_slots.post", kv[1], layer_idx)
                _watch_l0(f"lay{layer_idx}.post")
                dump("ssm_post", kv[1], layer_idx)
                dump("conv_post", kv[0], layer_idx)
            return out

        # forward() dispatches via the bound _forward_method captured at
        # __init__, so patch that (and forward_xpu for direct callers).
        gdn_layer._forward_method = tel_forward_xpu
        gdn_layer.forward_xpu = tel_forward_xpu
    except Exception as e:  # telemetry must never break the model
        try:
            note("gdn.tel-install-err", f"{type(e).__name__}: {e}",
                 {"layer": layer_idx})
        except Exception:
            pass
