"""r427 -- THE IDX/MAMBA ROUND-TRIP REGISTRY overlay block + its maker.

The r424 registry closed the external store's two ends at the armed
TWO_HS attention tier only -- its own scope law names the idx + mamba
tiers as other routes (the r409b consumer-side set). This block closes
THOSE tiers at their connector seams and appends it to the r424 overlay
bytes: the emitted file is the tracked r424 vehicle BYTE-IDENTICAL plus
ONE blank line plus this block (the P0c prefix law, asserted by the
maker). The maker is md5-gated on the r424 source.

Seats (verified against the live adapter, vllm_v1_adapter.py):
  QSAIdxPageConnector.from_gpu  line 1436 -- store, per object; the
      batched form (1486) delegates per object with (obj, start, end),
      so this seat sees every idx transfer
  QSAIdxPageConnector.to_gpu    line 1453 -- load, per object (the
      r405 byte-view index_copy_ pool write); batched_to_gpu (1490)
      delegates per object the same way
  MambaPageConnector.batched_from_gpu line 1240 -- store: the frozen
      CPU boundary seeds fill the CPU MemoryObj (lmc_seed_bytes)
  MambaPageConnector.batched_to_gpu   line 1313 -- load: the returned
      obj's bytes are parked into the lmc_seed holder
The mamba per-object from_gpu/to_gpu are NOT wrapped: the batched forms
delegate to them (1311/1327), so wrapping both would double-fire; the
per-object route alone is the dead seedless refusal path (the r398 law).

THE LIVE-MODULE LAW: at transfer time the classes live under the
VENDORED name vllm...lmcache_integration.vllm_v1_adapter -- the r41b
HMA connector hook swaps the kit file in under that name
(lmcache_hma_connector._SrcOverrideFinder); a kit-path import of the
same file is a SECOND module object whose classes never see a transfer.

THE IMPORT-ORDER LAW: this overlay IS the detector wheel-hook module
(platform._WHEEL_HOOKS -> lmcache.v1.gpu_connector.kv_format.detectors
.vllm); its body runs inside lmcache's own import chain, when the
adapter is absent or MID-EXEC. The boot never imports the adapter (an
import from inside a half-initialized chain re-enters it); it installs
at once only when the module is already complete, and otherwise defers
to a daemon poll (the classes appear when the adapter's exec finishes,
long before any engine request). The per-process module exec is the
proven live shape (the r424 registries print two worker pids).

THE STREAM LAW: the boot lines ([mxwrap] *) ride stderr. The module
body runs on the import chain, and the r420 proof's P2a arm captures the
full-overlay exec's stdout and FULLMATCHES it against the vehicle's own
single [fmwrap] line -- a boot line on stdout there fails that proof
over the longer vehicle (caught in the r427 pre-wire transient: the
r420 proof 41/1, the r424 proof 33/0). The serve log carries both
streams (the r386 script: > serve_full.log 2>&1), so the runner's
census reads the boot lines where it reads every other line. The
registry lines ([r427mx] *) print at transfer time, on stdout like
every other registry.
"""

import hashlib
import sys
from pathlib import Path

SRC = Path("tools/ar/r424_overlays/r424_rt_probe_det.py")
SRC_MD5 = "7efb846eb1563d9e356d0db29e038f2d"
DST = Path("tools/ar/r427_overlays/r427_mxrt_probe_det.py")
DIFF = Path("tools/ar/r427_overlays/DERIVATION-r427-mxrt.txt")

MX_BLOCK = r'''
# ---- THE r427 IDX/MAMBA ROUND-TRIP REGISTRY (appended by the r427
# generator; every byte above is the r424 vehicle, byte-identical). ----
# The r424 registry closed the external store's two ends at the armed
# TWO_HS attention tier only -- its own scope law names the idx + mamba
# tiers as other routes. This block closes THOSE tiers at their
# connector seams, the one route each tier's objects ever take:
#   idx  QSAIdxPageConnector.from_gpu (store: idx pool -> CPU MemoryObj)
#        QSAIdxPageConnector.to_gpu   (load: CPU MemoryObj -> idx pool;
#        the batched forms delegate per object, so the per-object seats
#        see every transfer)
#   mam  MambaPageConnector.batched_from_gpu (store: the frozen CPU
#        boundary seeds fill the CPU MemoryObj -- lmc_seed_bytes)
#        MambaPageConnector.batched_to_gpu   (load: the returned obj's
#        bytes are parked into the lmc_seed holder)
# The identity law per tier: at every STORE the object's byte digest is
# registered under the chunk start it was stored for; at every LOAD the
# returned object's digest is looked up. hit = the exact bytes THIS
# process handed the external store; pos = the hit's stored start ==
# this load's start (the key-lineage term: the object THIS boundary
# asked for, never another chunk's); zero = the all-zero object (an
# unwritten object carries no position -- its identity is vacuous, so a
# zero hit never counts a pos miss and never proves non-vacuity); p1n =
# the hits an ARMED store carried (the runner's pass-1 window, the same
# /root/rt_p1.on signal the attention registry rides). Capture only:
# the worst case is a [r427mx] RT-FAIL line, never a raised engine.
# The boot lines ([mxwrap] *) ride stderr: this body runs on the import
# chain, inside capture windows that fullmatch the vehicle's own stdout;
# the serve log carries both streams (> serve_full.log 2>&1).
import threading  # noqa: E402
import time  # noqa: E402

# THE LIVE-MODULE LAW: the adapter's classes at transfer time live under
# the VENDORED name (the r41b HMA connector hook swaps the kit file in
# as vllm...lmcache_integration.vllm_v1_adapter); a kit-path import of
# the same file is a SECOND module object whose classes never transfer.
_MX_ADAPTER = ("vllm.distributed.kv_transfer.kv_connector.v1."
               "lmcache_integration.vllm_v1_adapter")
_MX_TIERS = (("idx", "QSAIdxPageConnector", ("from_gpu", "to_gpu")),
             ("mam", "MambaPageConnector", ("batched_from_gpu", "batched_to_gpu")))
_MX_TI = {}
_MX_LI = {}
_MX_ROWS = {}
_MX_P1 = {}
_MX_PID = os.getpid()
_MX_FLAG = "/root/rt_p1.on"


def _mx_raw(t):
    f = t.detach().reshape(-1).to("cpu").contiguous()
    return f.view(torch.uint8).numpy().tobytes()


def _mx_armed():
    try:
        return os.path.exists(_MX_FLAG)
    except OSError:
        return False


def _mx_store(tier, raw, st):
    # the lineage record: a digest carries its FIRST store (the src terms)
    # AND the SET of chunk starts it was stored under -- the same content
    # legitimately re-stores under several starts (every loaded pass
    # re-stores the probe chunks), so identity is "stored under THIS start"
    reg = _MX_ROWS.setdefault(tier, {})
    ar = _mx_armed()
    si = next(_MX_TI.setdefault(tier, itertools.count()))
    dg = hashlib.md5(raw).digest()
    got = reg.get(dg)
    if got is None:
        reg[dg] = [si, int(st), {int(st)}]
    else:
        got[2].add(int(st))
    if ar:
        _MX_P1.setdefault(tier, set()).add(dg)
    print(f"[r427mx] store tier={tier} si={si} start={int(st)} bytes={len(raw)} "
          f"zero={int(not raw.strip(chr(0).encode()))} p1={int(ar)} pid={_MX_PID}", flush=True)


def _mx_load(tier, raw, st):
    reg = _MX_ROWS.get(tier) or {}
    p1 = _MX_P1.get(tier) or set()
    li = next(_MX_LI.setdefault(tier, itertools.count()))
    dg = hashlib.md5(raw).digest()
    z = int(not raw.strip(chr(0).encode()))
    got = reg.get(dg)
    hit = 1 if got is not None else 0
    zh = 1 if (hit and z) else 0
    # a zero hit is position-vacuous (the zero-row law); a non-zero hit must
    # have been stored under THIS load's chunk start (the key-lineage term)
    po = 1 if (hit and (z or int(st) in got[2])) else 0
    pn = 1 if (hit and dg in p1) else 0
    print(f"[r427mx] load tier={tier} li={li} start={int(st)} bytes={len(raw)} "
          f"hit={hit} miss={1 - hit} zero={z} zhit={zh} pos={po} p1n={pn} "
          f"src_si={got[0] if got else -1} src_start={got[1] if got else -1} "
          f"nstarts={len(got[2]) if got else 0} pid={_MX_PID}", flush=True)


def _mx_wrap_one(fn, tier, name, batched):
    # the factory law: every wrapper binds its OWN fn/name/tier -- a def
    # inside the install loop would capture the loop variables by
    # reference and all wraps would see the LAST method
    def wrapped(self, *a, **kw):
        ret = fn(self, *a, **kw)  # the real work; its raises propagate
        try:
            # positional OR keyword forms: a start is read from argv first,
            # then from the keyword; an absent start is -1 (never a pos hit)
            if batched:
                objs = list(a[0] if a else kw.get("memory_objs") or [])
                starts = a[1] if len(a) > 1 else kw.get("starts")
                starts = list(starts) if starts is not None else [-1] * len(objs)
            else:
                objs = [a[0] if a else kw.get("memory_obj")]
                starts = [a[1] if len(a) > 1 else kw.get("start", -1)]
            for obj, st in zip(objs, starts):
                raw = _mx_raw(obj.tensor)
                if name.endswith("from_gpu"):
                    _mx_store(tier, raw, st)
                else:
                    _mx_load(tier, raw, st)
        except Exception as e:  # noqa: BLE001
            print(f"[r427mx] RT-FAIL tier={tier} m={name} {e!r} pid={_MX_PID}",
                  flush=True)
        return ret

    wrapped._arc_mx_mark = True
    wrapped.__name__ = name
    return wrapped


def _mx_install(cls, tier, methods):
    n = 0
    for name in methods:
        fn = cls.__dict__.get(name)
        if fn is None:
            continue
        if getattr(fn, "_arc_mx_mark", False):
            n += 1  # already wrapped (a re-entry counts, never double-wraps)
            continue
        setattr(cls, name, _mx_wrap_one(fn, tier, name, name.startswith("batched_")))
        n += 1
    return n


def _mx_try_install():
    # NEVER imports the adapter: this body runs inside lmcache's own
    # import chain (the detector wheel hook), when the adapter is absent
    # or mid-exec. None = not ready yet.
    mod = sys.modules.get(_MX_ADAPTER)
    if mod is None:
        return None
    if getattr(getattr(mod, "__spec__", None), "_initializing", False):
        return None
    n = 0
    seats = []
    for tier, cname, methods in _MX_TIERS:
        c = getattr(mod, cname, None)
        if c is None:
            seats.append(cname + ":absent")
            continue
        k = _mx_install(c, tier, methods)
        seats.append(cname + ":" + str(k))
        n += k
    return n, seats


def _mx_bootline(s):
    # THE STREAM LAW: the boot lines ride stderr -- this module body runs on
    # lmcache's import chain, inside capture windows that fullmatch the
    # vehicle's OWN stdout (the r420 proof's P2a arm over the same file);
    # the serve log carries both streams (the r386 script: > serve_full.log
    # 2>&1). The registry lines print at transfer time, on stdout like
    # every other registry.
    print(s, file=sys.stderr, flush=True)


def _mx_announce(n, seats, deferred):
    if n == 4:
        _mx_bootline(f"[mxwrap] installed methods={n} seats={','.join(seats)} "
                     f"deferred={deferred} pid={_MX_PID}")
    else:
        _mx_bootline(f"[mxwrap] SEAT-MISSING methods={n} seats={','.join(seats)} "
                     f"deferred={deferred} pid={_MX_PID}")


def _mx_defer():
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        time.sleep(0.05)
        try:
            r = _mx_try_install()
        except Exception as e:  # noqa: BLE001
            _mx_bootline(f"[mxwrap] PROBE-FAIL {e!r} pid={_MX_PID}")
            return
        if r is not None:
            _mx_announce(r[0], r[1], 1)
            return
    _mx_bootline(f"[mxwrap] NOT-INSTALLED timeout adapter-absent pid={_MX_PID}")


def _mx_boot():
    try:
        r = _mx_try_install()
        if r is not None:
            _mx_announce(r[0], r[1], 0)
            return
        mod = sys.modules.get(_MX_ADAPTER)
        state = "absent" if mod is None else "initializing"
        _mx_bootline(f"[mxwrap] deferred adapter={state} pid={_MX_PID}")
        threading.Thread(target=_mx_defer, name="r427mx", daemon=True).start()
    except Exception as e:  # noqa: BLE001
        _mx_bootline(f"[mxwrap] PROBE-FAIL {e!r} pid={_MX_PID}")


_mx_boot()
'''


def main():
    src = SRC.read_bytes()
    got = hashlib.md5(src).hexdigest()
    if got != SRC_MD5:
        print(f"R427_MXRT_BLOCK: FAIL (the r424 overlay drifted: md5 {got} != pin {SRC_MD5})")
        return 1
    block = MX_BLOCK.encode("utf-8")
    # the P0c law BY CONSTRUCTION: the vehicle's own last newline, ONE blank
    # line, then the block's first line -- the raw string opens with a
    # newline, so exactly that one is dropped (a naive concat would emit TWO
    # blank lines; the r427 proof's P0c arm caught it)
    assert src.endswith(b"\n"), "the r424 vehicle must end with a newline"
    assert block.startswith(b"\n# ---- THE r427 "), "the block opens on its header line"
    new = src + b"\n" + block[1:]
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_bytes(new)
    assert new[: len(src)] == src
    assert new[len(src) : len(src) + 1] == b"\n"
    assert new[len(src) + 1 :] == block[1:]
    assert b"\r" not in block
    DIFF.write_text(
        "the r427 mx registry = the tracked r424 overlay (md5 " + SRC_MD5 + ")\n"
        "+ ONE blank line + the r427 block (the P0c prefix law).\n"
        "src bytes=" + str(len(src)) + " new bytes=" + str(len(new)) + "\n"
        "the live-module law: the wrap targets the VENDORED adapter name\n"
        "(vllm...lmcache_integration.vllm_v1_adapter, the r41b src-override\n"
        "seat), never the kit-path import; the import-order law: the boot\n"
        "never imports the adapter (the detector wheel hook fires inside\n"
        "lmcache's import chain) -- install at once when complete, else a\n"
        "daemon poll until its classes exist.\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"R427_MXRT_BLOCK_OK src={got} new={hashlib.md5(new).hexdigest()} "
          f"src_bytes={len(src)} new_bytes={len(new)} block_lines={MX_BLOCK.count(chr(10))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
