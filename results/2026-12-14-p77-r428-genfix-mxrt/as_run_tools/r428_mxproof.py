#!/usr/bin/env python3
"""r428_mxproof.py -- the offline CPU proof of the r427 IDX/MAMBA
ROUND-TRIP REGISTRY + ARM T THE PREFIX COUPLING. DERIVED, never
hand-edited: the output of tools/ar/r428_mxproof_make.py over the
tracked r427 proof tools/ar/r427_mxproof.py (md5 9e2a35bf955cad52900011a5c7cbb4ba) -- the
r427 arms ride byte-identical under the r428 marker ids.

The r424 proof (r424_rtproof.py, byte-identical on this leg, 33 checks)
closes the external store's two ends at the armed TWO_HS attention tier.
This proof exercises the NEW block's own semantics, offline, on the
image's own bytes (the same transient class: docker run --rm --network
none, NO engine boot, NO GPU, torch on CPU):

  P0  the shipped overlay: md5 == the pin, no CR byte, the r424 prefix
      byte-for-byte (the P0c law: the r424 vehicle, one blank line, then
      the r427 block)
  A   the block EXISTS after the overlay execs and the registry + the
      armed set start EMPTY; THE IMPORT-ORDER LAW: in this transient the
      adapter is never imported, so the boot DEFERS (one [mxwrap]
      deferred adapter=absent line, no install claimed, a daemon poll
      live); THE LIVE-MODULE LAW: the wrap targets the VENDORED adapter
      name, never the kit path; THE STREAM LAW (G2): the boot lines ride
      stderr, the registry lines stdout -- the r420 proof's P2a arm
      fullmatches the overlay exec's stdout over this same file
  C   the guards: ABSENT -> None; MID-EXEC (__spec__._initializing) ->
      None (never a half-exec'd module, and the live daemon poll
      installs nothing on it); the DRIFT class (a complete module missing
      one class -> SEAT-MISSING, fail loud); the TIMEOUT path
      (NOT-INSTALLED when the adapter never appears)
  B   THE DEFERRED INSTALL: the module's exec "finishes" -> the daemon's
      poll installs within seconds: [mxwrap] installed methods=4
      deferred=1; the four seat methods carry the mark; idempotence; the
      IMMEDIATE path (a complete module at boot -> deferred=0)
  D-H the identity law through the REAL wrappers on stub seats (the real
      work runs first, its raises propagate): STORE (one line, the census
      form, the digest registered under its chunk start), LOAD HIT
      (hit=1 pos=1 p1n=0), the DELIBERATE-MISS control, the POSITION-
      LINEAGE control (hit under a start the content was never stored
      at -> pos=0), the RE-STORE round trip (the lineage set grows; the
      src terms keep the FIRST store)
  I   the ZERO-ROW arm (store zero=1; a load of zeros anywhere reads
      zhit=1 pos=1 -- position-vacuous, the identity the non-vacuity
      term refuses)
  J   THE ARMED WINDOW: the flag at a TEMP path of this transient (never
      the live /root signal); armed stores print p1=1 and join the
      armed set; their loads read p1n=1; an UNARMED store's content
      loads p1n=0 (the foreign shape); the flag removed -> p1=0
  K   THE BATCHED FORMS (the mam seats): one line PER object with
      per-object starts; starts=None -> -1 (never a pos hit); the
      keyword forms (starts= / start=) read the real starts
  L   THE FACTORY LAW: every wrapper binds its own fn/tier/name
  M   THE CAPTURE-ONLY law: a capture failure prints ONE RT-FAIL line and
      STILL returns the real fn's value; a raising real fn propagates its
      raise and prints NO registry line
  N   THE SEAT CENSUS on the REAL adapter file bytes (md5 == the pin):
      the two classes, the four methods, the positional shapes (a[0] the
      obj, a[1] the chunk start), the batched_to_gpu defaults, and THE
      DELEGATION LAW (the idx batched forms call self.from_gpu /
      self.to_gpu per object)
  G   the LINE-FORM census: every line the arms printed starts with a
      prefix the runner's census parses
  T   ARM T -- THE PREFIX COUPLING (the r427 escape: its census matched
      the registry forms at column 0 and read 0 of 2392 live lines, every
      one prefixed by the image's own log prefixer). THIS proof mounts the
      leg's runner (md5 == the pin), extracts the census seat from its
      bytes (the heredoc under mx_census_all), prints its OWN registry
      lines through the IMAGE'S vllm.utils.system_utils._add_prefix on a
      real file (plain / colored / bare) and reads them back through that
      census: pfx == the lines printed, nopfx and stray exactly what the
      form dictates; the r427 column-0 rule runs beside as the blind
      control (0 of N -- the escape reproduced on the same bytes)

Its FAIL is a REFUSAL: the runner runs this proof BEFORE the live leg
-- a live leg on a broken instrument reads as an mx census FAIL and
costs a boot.

Usage (in-image, the r418 recipe):
  docker run --rm --network none -v <proof>:/tmp/mx.py:ro \\
    -v <overlay>:/tmp/ov.py:ro -v <r424 overlay>:/tmp/r424.py:ro \\
    --entrypoint /bin/bash <image> -c \\
    '<the LD_LIBRARY_PATH preamble>; /opt/venv/bin/python /tmp/mx.py \\
     --overlay /tmp/ov.py --overlay-md5 <md5> --r424 /tmp/r424.py \\
     --r424-md5 <md5> --adapter <adapter> --adapter-md5 <md5> \
     --runner /tmp/runner.sh --runner-md5 <md5>'
Prints R428_MXPROOF_OK checks=<n> fails=<m> on the green path.

--block-only is the AUTHORING pre-check (the authoring host has no
lmcache, and the r424 vehicle's own exec imports it): P0 runs on the
file bytes, then only the appended block bytes execute in a namespace
seeded with the vehicle's imports. It prints R428_MXBLOCK_OK -- never
the proof-of-record marker -- and the runner does not run it; arm T is
skipped on that path (no runner mounted).
"""
import argparse
import ast
import hashlib
import importlib.machinery
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import types

PREFIX = "R428_MX_CHECK"
OK = "R428_MXPROOF_OK"
ADAPTER_MD5 = "49f4d10b7920539151493044fbaab328"
VENDORED = ("vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration"
            ".vllm_v1_adapter")
KIT_PATH = "vllm_gaudi.xpu.patches.lmcint.vllm_v1_adapter"
LINE_FORMS = ("[r427mx] store tier=", "[r427mx] load tier=", "[r427mx] RT-FAIL tier=")
BOOT_FORMS = ("[mxwrap] installed methods=", "[mxwrap] SEAT-MISSING ",
              "[mxwrap] deferred adapter=", "[mxwrap] NOT-INSTALLED ",
              "[mxwrap] PROBE-FAIL ")
NAMES = ("_mx_raw", "_mx_store", "_mx_load", "_mx_wrap_one", "_mx_install",
         "_mx_try_install", "_mx_bootline", "_mx_announce", "_mx_defer", "_mx_boot",
         "_MX_TIERS", "_MX_ROWS", "_MX_P1", "_MX_ADAPTER", "_MX_FLAG")
SEATS = ("from_gpu", "to_gpu", "batched_from_gpu", "batched_to_gpu")
NB = 64      # bytes per stub object
CHECKS = 0
FAILS = []
REAL = sys.stdout
REAL_ERR = sys.stderr


def check(name, ok):
    global CHECKS
    CHECKS += 1
    print(f"{PREFIX} {'PASS' if ok else 'FAIL'} {name}", file=REAL, flush=True)
    if not ok:
        FAILS.append(name)


class Sink:
    """A thread-safe line sink standing in for sys.stdout / sys.stderr: the
    daemon poll's prints land here too (redirect_stdout is not
    thread-safe)."""

    def __init__(self):
        self.lines = []
        self._lock = threading.Lock()
        self._buf = ""

    def write(self, s):
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                ln, self._buf = self._buf.split("\n", 1)
                self.lines.append(ln)

    def flush(self):
        pass


def md5(b):
    return hashlib.md5(b).hexdigest()


def seed(start):
    """Non-zero deterministic content for a chunk start."""
    return bytes((start * 7 + i) % 251 + 1 for i in range(NB))


class Obj:
    def __init__(self, raw=None):
        import torch
        self.tensor = torch.zeros(NB, dtype=torch.uint8)
        if raw is not None:
            self.tensor.copy_(torch.tensor(list(raw), dtype=torch.uint8))


def fill(obj, raw):
    import torch
    obj.tensor.copy_(torch.tensor(list(raw), dtype=torch.uint8))


def make_classes(log):
    """The stub seats: the same positional shapes as the real adapter's,
    doing what the real ones do to the object (store fills it, load reads
    it). The idx store fills only an EMPTY object, so a pre-filled object
    stores the content it was GIVEN (the re-store arm needs that)."""
    class QSAIdxPageConnector:
        def from_gpu(self, memory_obj, start, end, **kwargs):
            if int(memory_obj.tensor.sum()) == 0:
                fill(memory_obj, seed(start))
            log.append(("idx", "store", start))

        def to_gpu(self, memory_obj, start, end, **kwargs):
            log.append(("idx", "load", start))

        def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
            for o, s, e in zip(memory_objs, starts, ends, strict=False):
                self.from_gpu(o, s, e, **kwargs)

        def batched_to_gpu(self, memory_objs, starts=None, ends=None, **kwargs):
            for o, s, e in zip(memory_objs, starts, ends, strict=False):
                self.to_gpu(o, s, e, **kwargs)

    class MambaPageConnector:
        def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
            for o, s in zip(memory_objs, starts, strict=False):
                fill(o, seed(s))
                log.append(("mam", "store", s))

        def batched_to_gpu(self, memory_objs, starts=None, ends=None, **kwargs):
            for o in memory_objs:
                log.append(("mam", "load"))

    return QSAIdxPageConnector, MambaPageConnector


def fake_module(idx_cls, mam_cls, initializing=False):
    """A stand-in for the vendored adapter module in sys.modules, with the
    post-load __spec__ shape (_initializing False) unless mid-exec."""
    m = types.ModuleType(VENDORED)
    if idx_cls is not None:
        m.QSAIdxPageConnector = idx_cls
    if mam_cls is not None:
        m.MambaPageConnector = mam_cls
    spec = importlib.machinery.ModuleSpec(VENDORED, loader=None)
    spec._initializing = initializing
    m.__spec__ = spec
    return m


def wait_line(sink, prefix, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        hits = [ln for ln in sink.lines if ln.startswith(prefix)]
        if hits:
            return hits[0]
        time.sleep(0.02)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--overlay-md5", required=True)
    ap.add_argument("--r424", required=True)
    ap.add_argument("--r424-md5", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--adapter-md5", default=ADAPTER_MD5)
    ap.add_argument("--runner", default=None,
                    help="the leg's runner, mounted read-only: arm T extracts the mx "
                         "census seat from these bytes and reads this proof's own "
                         "prefixed lines back through it")
    ap.add_argument("--runner-md5", default=None,
                    help="the md5 the mounted runner must carry (the ship's pin)")
    ap.add_argument("--block-only", action="store_true",
                    help="the AUTHORING pre-check: execute only the appended block "
                         "bytes of the emitted overlay (the r424 vehicle's own exec "
                         "needs lmcache -- in-image only). Prints R428_MXBLOCK_OK, "
                         "never the proof-of-record marker")
    args = ap.parse_args()
    pid = os.getpid()

    # ---- P0: the shipped bytes
    with open(args.overlay, "rb") as fh:
        ov = fh.read()
    with open(args.r424, "rb") as fh:
        r424 = fh.read()
    check("P0a the shipped overlay is the generated bytes (md5 == the pin; no CR byte)",
          md5(ov) == args.overlay_md5 and b"\r" not in ov)
    check("P0b the shipped r424 vehicle is the tracked bytes (md5 == the pin)",
          md5(r424) == args.r424_md5)
    check("P0c the P0c prefix law: the r424 bytes, ONE blank line, then the r427 block",
          len(ov) > len(r424) + 1 and ov[:len(r424)] == r424
          and ov[len(r424):len(r424) + 1] == b"\n"
          and ov[len(r424) + 1:].startswith(b"# ---- THE r427 "))

    # ---- A: the exec (every later print, from any thread, lands in a sink:
    # the registry lines on stdout, the boot lines on stderr -- the stream law)
    sink = Sink()
    boot_sink = Sink()
    sys.stdout = sink
    sys.stderr = boot_sink
    ns = {"__name__": "r427_mxrt_probe_det", "__file__": args.overlay}
    if args.block_only:
        # the block bytes of the emitted file (P0c-proven above), in a namespace
        # seeded with what the vehicle's imports would have bound
        for m in ("os", "itertools", "hashlib", "sys", "torch"):
            ns[m] = importlib.import_module(m)
        code, origin = ov[len(r424) + 1:], "r427_mxrt_probe_det.py[block]"
    else:
        code, origin = ov, "r427_mxrt_probe_det.py"
    err = None
    try:
        exec(compile(code, origin, "exec"), ns)  # noqa: S102
    except Exception as e:  # noqa: BLE001
        err = e
    names = [n for n in NAMES if n in ns]
    what = "the appended block" if args.block_only else "the overlay"
    check(f"A1 {what} execs standalone (no exception)", err is None)
    check("A2 the mx block is present after the exec (the capture fns + the "
          "install/defer/boot chain + the registry + the armed set + the tiers "
          "+ the live-module constant)",
          names == list(NAMES))
    boot = [ln for ln in boot_sink.lines if ln.startswith("[mxwrap] ")]
    live = [t.name for t in threading.enumerate() if t.name == "r427mx" and t.is_alive()]
    check("A3 THE IMPORT-ORDER LAW: in this transient (the adapter never "
          "imported) the boot DEFERS -- exactly one [mxwrap] deferred "
          "adapter=absent line, no install claimed, a daemon poll live",
          err is None and boot == [f"[mxwrap] deferred adapter=absent pid={pid}"]
          and live == ["r427mx"])
    check("A4 the registry + the armed set start EMPTY",
          not ns.get("_MX_ROWS") and not ns.get("_MX_P1"))
    check("A5 THE LIVE-MODULE LAW: the wrap targets the VENDORED adapter name "
          "(the r41b src-override seat), never the kit path",
          ns.get("_MX_ADAPTER") == VENDORED and ns.get("_MX_ADAPTER") != KIT_PATH)
    check("A6 the arm signal is the runner's pass-1 flag path (/root/rt_p1.on, "
          "the signal the r424 attention registry rides) and is ABSENT in this "
          "transient (no armed window here -> every store prints p1=0 until "
          "arm J raises its TEMP flag)",
          ns.get("_MX_FLAG") == "/root/rt_p1.on"
          and not os.path.exists("/root/rt_p1.on"))
    if err is not None or names != list(NAMES):
        sys.stdout = REAL
        sys.stderr = REAL_ERR
        print(f"{'R428_MXBLOCK_FAIL' if args.block_only else 'R428_MXPROOF_FAIL'} "
              f"checks={CHECKS} fails={len(FAILS)} ({what} did not exec: {err!r})",
              flush=True)
        return 1

    log = []
    idx_cls, mam_cls = make_classes(log)

    def marked():
        return [n for c in (idx_cls, mam_cls) for n in SEATS
                if getattr(getattr(c, n, None), "_arc_mx_mark", False)]

    # ---- C1: the ABSENT guard
    sys.modules.pop(VENDORED, None)
    check("C1 the ABSENT guard: no adapter in sys.modules -> _mx_try_install() "
          "is None (nothing installed, nothing claimed)",
          ns["_mx_try_install"]() is None and marked() == [])
    # ---- C2: the MID-EXEC guard (the live daemon poll is watching too)
    fm = fake_module(idx_cls, mam_cls, initializing=True)
    sys.modules[VENDORED] = fm
    r = ns["_mx_try_install"]()
    time.sleep(0.3)
    check("C2 the MID-EXEC guard: __spec__._initializing True -> None (never a "
          "half-exec'd module) and the live daemon poll installs nothing on it",
          r is None and marked() == [] and
          not [ln for ln in boot_sink.lines if ln.startswith("[mxwrap] installed")])

    # ---- B: the deferred install (the module's exec "finishes")
    fm.__spec__._initializing = False
    got = wait_line(boot_sink, "[mxwrap] installed methods=4", 5.0)
    check("B1 THE DEFERRED INSTALL: the daemon's poll installs once the module "
          "is complete -- [mxwrap] installed methods=4 seats=<2,2> deferred=1 "
          "pid=<this process>",
          got == f"[mxwrap] installed methods=4 seats=QSAIdxPageConnector:2,"
                 f"MambaPageConnector:2 deferred=1 pid={pid}")
    check("B2 the four seat methods carry the wrap mark (idx per-object x2 + "
          "mam batched x2); the idx batched forms stay bare (they delegate to "
          "the wrapped per-object seats)",
          marked() == list(SEATS)
          and not getattr(idx_cls.batched_from_gpu, "_arc_mx_mark", False)
          and not getattr(idx_cls.batched_to_gpu, "_arc_mx_mark", False))
    check("B3 idempotence: a second _mx_try_install() counts 4 again (the mark "
          "check) and double-wraps nothing",
          ns["_mx_try_install"]() == (4, ["QSAIdxPageConnector:2", "MambaPageConnector:2"])
          and marked() == list(SEATS))
    n0 = len(boot_sink.lines)
    ns["_mx_boot"]()
    check("B4 the IMMEDIATE path: with the adapter complete a boot installs at "
          "once (deferred=0)",
          boot_sink.lines[n0:] == [f"[mxwrap] installed methods=4 seats=QSAIdxPageConnector:2,"
                                   f"MambaPageConnector:2 deferred=0 pid={pid}"])

    # ---- C3: the DRIFT class (a complete module missing one class)
    sys.modules[VENDORED] = fake_module(idx_cls, None, initializing=False)
    r = ns["_mx_try_install"]()
    n0 = len(boot_sink.lines)
    ns["_mx_announce"](r[0], r[1], 0)
    check("C3 the DRIFT class: a complete module missing one class -> the seat "
          "census names it :absent and the announce is SEAT-MISSING (fail loud, "
          "never a silent wrap)",
          r == (2, ["QSAIdxPageConnector:2", "MambaPageConnector:absent"])
          and boot_sink.lines[n0:] == [f"[mxwrap] SEAT-MISSING methods=2 "
                                       f"seats=QSAIdxPageConnector:2,MambaPageConnector:absent "
                                       f"deferred=0 pid={pid}"])
    sys.modules[VENDORED] = fm
    # ---- C4: the TIMEOUT path (a fake clock; the deferrer run synchronously)
    del sys.modules[VENDORED]

    class FakeTime:
        t = 0.0

        def monotonic(self):
            self.t += 400.0
            return self.t

        def sleep(self, s):
            pass

    real_time = ns["time"]
    ns["time"] = FakeTime()
    n0 = len(boot_sink.lines)
    ns["_mx_defer"]()
    check("C4 the TIMEOUT path: the deferrer names NOT-INSTALLED when the "
          "adapter never appears (a process with no adapter to instrument -- "
          "a worker that never installs shows as wrap < 2, never as this)",
          boot_sink.lines[n0:] == [f"[mxwrap] NOT-INSTALLED timeout adapter-absent "
                                   f"pid={pid}"])
    ns["time"] = real_time
    sys.modules[VENDORED] = fm

    idx = idx_cls()
    mam = mam_cls()
    dg = hashlib.md5(seed(1152)).digest()

    # ---- D: the STORE arm
    n0 = len(sink.lines)
    o = Obj()
    idx.from_gpu(o, 1152, 2304, slot_mapping=None)
    check("D1 the STORE arm through the REAL wrapper: the real seat ran (the "
          "stub filled the empty obj) and ONE [r427mx] store line in the "
          "census form",
          log[-1] == ("idx", "store", 1152)
          and sink.lines[n0:] == [f"[r427mx] store tier=idx si=0 start=1152 bytes={NB} "
                                  f"zero=0 p1=0 pid={pid}"])
    check("D2 the registry holds the digest under the chunk start it was "
          "stored for (the first store's index + start + the start set)",
          ns["_MX_ROWS"]["idx"].get(dg) == [0, 1152, {1152}])

    # ---- E: the LOAD HIT arm
    n0 = len(sink.lines)
    idx.to_gpu(Obj(seed(1152)), 1152, 2304, slot_mapping=None)
    check("E THE LOAD HIT arm: the same bytes under the same start -> hit=1 "
          "miss=0 pos=1 p1n=0 zhit=0, the src terms naming the first store "
          "(stored-object == retrieved-object + the key lineage)",
          sink.lines[n0:] == [f"[r427mx] load tier=idx li=0 start=1152 bytes={NB} "
                              f"hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=0 src_si=0 "
                              f"src_start=1152 nstarts=1 pid={pid}"])

    # ---- F: the DELIBERATE-MISS control
    b = bytearray(seed(1152))
    b[5] ^= 0xFF
    n0 = len(sink.lines)
    idx.to_gpu(Obj(bytes(b)), 1152, 2304, slot_mapping=None)
    ln = sink.lines[n0:]
    check("F the DELIBERATE-MISS control: one mutated byte -> hit=0 miss=1 "
          "pos=0 (the registry is content-true, never vacuous)",
          len(ln) == 1 and " hit=0 miss=1 zero=0 zhit=0 pos=0 p1n=0 " in ln[0]
          and "src_si=-1 src_start=-1 nstarts=0" in ln[0])

    # ---- G: the POSITION-LINEAGE control
    n0 = len(sink.lines)
    idx.to_gpu(Obj(seed(1152)), 4608, 5760, slot_mapping=None)
    ln = sink.lines[n0:]
    check("G THE POSITION-LINEAGE control: the same bytes under a start the "
          "content was NEVER stored at -> hit=1 pos=0, src_start=1152 (the "
          "key-lineage miss class the runner's census gates)",
          len(ln) == 1 and " hit=1 miss=0 zero=0 zhit=0 pos=0 p1n=0 " in ln[0]
          and " src_si=0 src_start=1152 nstarts=1 " in ln[0])

    # ---- H: the RE-STORE round trip (the lineage SET grows; src keeps the FIRST)
    n0 = len(sink.lines)
    idx.from_gpu(Obj(seed(1152)), 8064, 9216, slot_mapping=None)
    ln = sink.lines[n0:]
    check("H1 the RE-STORE of the same content under a new start prints si=1 "
          "start=8064 and the registry keeps the FIRST store (src) while the "
          "start set grows",
          ln == [f"[r427mx] store tier=idx si=1 start=8064 bytes={NB} zero=0 "
                 f"p1=0 pid={pid}"] and ns["_MX_ROWS"]["idx"][dg] == [0, 1152, {1152, 8064}])
    n0 = len(sink.lines)
    idx.to_gpu(Obj(seed(1152)), 8064, 9216, slot_mapping=None)
    ln = sink.lines[n0:]
    check("H2 a load at the re-store's start reads pos=1 (stored under THIS "
          "start) with src_start=1152 nstarts=2 (the first-match law)",
          len(ln) == 1 and " pos=1 " in ln[0] and " src_si=0 src_start=1152 nstarts=2 " in ln[0])

    # ---- I + M: the Lax seat (touches nothing: the capture sees the obj as given)
    class Lax:
        def from_gpu(self, memory_obj, start, end, **kwargs):
            return "ret"

        def to_gpu(self, memory_obj, start, end, **kwargs):
            return "ret"

    lax = Lax()
    ns["_mx_install"](Lax, "idx", ("from_gpu", "to_gpu"))
    n0 = len(sink.lines)
    lax.from_gpu(Obj(), 999, 1063)  # an all-zero object
    ln = sink.lines[n0:]
    check("I1 the ZERO-ROW store: an all-zero object is counted zero=1",
          ln == [f"[r427mx] store tier=idx si=2 start=999 bytes={NB} zero=1 p1=0 pid={pid}"])
    n0 = len(sink.lines)
    lax.to_gpu(Obj(), 555, 619)  # zeros, under any start
    ln = sink.lines[n0:]
    check("I2 the ZERO-ROW load: zeros under ANY start -> hit=1 zhit=1 pos=1 "
          "(position-vacuous -- the identity the non-vacuity term refuses)",
          len(ln) == 1 and " hit=1 miss=0 zero=1 zhit=1 pos=1 p1n=0 " in ln[0]
          and " src_si=2 src_start=999 " in ln[0])

    # ---- J: THE ARMED WINDOW (the flag is this transient's temp file)
    flag = os.path.join(tempfile.gettempdir(), "r428_mxproof_p1.on")
    ns["_MX_FLAG"] = flag
    if os.path.exists(flag):
        os.remove(flag)
    check("J0 the proof's arm flag is a TEMP path of this transient (never the "
          "live /root signal) and starts ABSENT",
          flag != "/root/rt_p1.on" and not os.path.exists(flag))
    x = Obj(seed(77))
    dgx = hashlib.md5(seed(77)).digest()
    n0 = len(sink.lines)
    lax.from_gpu(x, 7000, 7064)
    check("J1 the UNARMED store prints p1=0 and joins NOTHING to the armed set",
          sink.lines[n0:] == [f"[r427mx] store tier=idx si=3 start=7000 bytes={NB} "
                              f"zero=0 p1=0 pid={pid}"] and not ns["_MX_P1"])
    with open(flag, "w", newline="\n") as fh:
        fh.write("on\n")
    n0 = len(sink.lines)
    lax.from_gpu(x, 7000, 7064)
    check("J2 the ARMED store prints p1=1 and joins its digest to the armed set",
          sink.lines[n0:] == [f"[r427mx] store tier=idx si=4 start=7000 bytes={NB} "
                              f"zero=0 p1=1 pid={pid}"] and ns["_MX_P1"].get("idx") == {dgx})
    n0 = len(sink.lines)
    lax.to_gpu(Obj(seed(77)), 7000, 7064)
    idx.to_gpu(Obj(seed(1152)), 1152, 2304, slot_mapping=None)
    ln = sink.lines[n0:]
    check("J3 the lineage law: the armed content loads p1n=1 while the content "
          "an UNARMED store carried loads hit=1 pos=1 p1n=0 -- THE FOREIGN SHAPE",
          len(ln) == 2 and " hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=1 " in ln[0]
          and " hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=0 " in ln[1])
    os.remove(flag)
    n0 = len(sink.lines)
    lax.from_gpu(x, 7000, 7064)
    check("J4 the DISARMED store prints p1=0 and leaves the armed set at the "
          "window's digest",
          sink.lines[n0:] == [f"[r427mx] store tier=idx si=5 start=7000 bytes={NB} "
                              f"zero=0 p1=0 pid={pid}"] and ns["_MX_P1"].get("idx") == {dgx})

    # ---- K: THE BATCHED FORMS (the mam seats)
    n0 = len(sink.lines)
    mam.batched_from_gpu([Obj(), Obj()], [1152, 2304], [2304, 3456])
    check("K1 batched_from_gpu prints ONE store line PER object with "
          "per-object starts (si advances per object)",
          sink.lines[n0:] == [f"[r427mx] store tier=mam si=0 start=1152 bytes={NB} "
                              f"zero=0 p1=0 pid={pid}",
                              f"[r427mx] store tier=mam si=1 start=2304 bytes={NB} "
                              f"zero=0 p1=0 pid={pid}"])
    n0 = len(sink.lines)
    mam.batched_to_gpu([Obj(seed(1152)), Obj(seed(2304))], [1152, 2304], [2304, 3456])
    ln = sink.lines[n0:]
    check("K2 the batched load: per-object hits pos=1 (each object under its own start)",
          len(ln) == 2 and all(" hit=1 miss=0 zero=0 zhit=0 pos=1 p1n=0 " in x_ for x_ in ln)
          and " start=1152 " in ln[0] and " start=2304 " in ln[1])
    n0 = len(sink.lines)
    mam.batched_to_gpu([Obj(seed(1152))])
    ln = sink.lines[n0:]
    check("K3 starts=None (the default) -> the start reads -1 and is never a pos "
          "hit (hit=1 pos=0)",
          len(ln) == 1 and " start=-1 " in ln[0] and " hit=1 miss=0 " in ln[0]
          and " pos=0 " in ln[0])
    n0 = len(sink.lines)
    mam.batched_to_gpu([Obj(seed(1152))], starts=[1152], ends=[2304])
    ln = sink.lines[n0:]
    check("K4 the KEYWORD form (starts= passed by name) reads the real start "
          "-> pos=1",
          len(ln) == 1 and " start=1152 " in ln[0] and " pos=1 " in ln[0])
    n0 = len(sink.lines)
    idx.to_gpu(memory_obj=Obj(seed(1152)), start=1152, end=2304)
    ln = sink.lines[n0:]
    check("K5 the per-object KEYWORD form (memory_obj= / start=) reads the "
          "real object + start -> pos=1",
          len(ln) == 1 and " start=1152 " in ln[0] and " pos=1 " in ln[0])

    # ---- L: THE FACTORY LAW
    check("L THE FACTORY LAW: every wrapper binds its own fn/name/tier (the "
          "idx store lines read tier=idx, the mam batched lines tier=mam; "
          "__name__ carries the seat's own name)",
          idx_cls.from_gpu.__name__ == "from_gpu"
          and mam_cls.batched_to_gpu.__name__ == "batched_to_gpu"
          and log[-1] == ("idx", "load", 1152))

    # ---- M: THE CAPTURE-ONLY law
    n0 = len(sink.lines)
    ret = lax.from_gpu(object(), 1, 2)
    ln = sink.lines[n0:]
    check("M1 a capture failure prints ONE [r427mx] RT-FAIL line and STILL "
          "returns the real fn's value (never a raised engine)",
          ret == "ret" and len(ln) == 1
          and ln[0].startswith("[r427mx] RT-FAIL tier=idx m=from_gpu ")
          and ln[0].endswith(f" pid={pid}"))

    class Raiser:
        def from_gpu(self, memory_obj, start, end, **kwargs):
            raise ValueError("boom")

    ns["_mx_install"](Raiser, "idx", ("from_gpu",))
    n0 = len(sink.lines)
    raised = None
    try:
        Raiser().from_gpu(Obj(), 1, 2)
    except ValueError as e:
        raised = e
    check("M2 a raising real fn propagates its raise (never swallowed) and "
          "prints NO registry line",
          raised is not None and sink.lines[n0:] == [])

    # ---- N: THE SEAT CENSUS on the REAL adapter file bytes
    with open(args.adapter, "rb") as fh:
        ad = fh.read()
    check("N0 the adapter file is the pinned fixed adapter (md5 == the pin)",
          md5(ad) == args.adapter_md5)
    tree = ast.parse(ad)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}

    def meth(cname, mname):
        body = classes[cname].body if cname in classes else []
        for n in body:
            if isinstance(n, ast.FunctionDef) and n.name == mname:
                return n
        return None

    def shape(fn):
        return ([a.arg for a in fn.args.args],
                fn.args.kwarg.arg if fn.args.kwarg else None,
                [d.value if isinstance(d, ast.Constant) else "?" for d in fn.args.defaults])

    per_obj = (["self", "memory_obj", "start", "end"], "kwargs", [])
    batched = (["self", "memory_objs", "starts", "ends"], "kwargs", [])
    want = {"QSAIdxPageConnector": {"from_gpu": per_obj, "to_gpu": per_obj},
            "MambaPageConnector": {"batched_from_gpu": batched,
                                   "batched_to_gpu": batched[:2] + ([None, None],)}}
    found = {(c, m): meth(c, m) for c, ms in want.items() for m in ms}
    missing = [k for k, v in found.items() if v is None]
    check("N1 the two seat classes + the four seat methods exist in the adapter "
          "source (the wrap's targets)",
          not missing and set(want) <= set(classes))
    drift = {k: shape(v) for k, v in found.items() if v is not None and shape(v) != want[k[0]][k[1]]}
    check("N2 the positional shapes hold: per-object (self, memory_obj, start, "
          "end, **kwargs) [a[0] the obj, a[1] the chunk start]; batched (self, "
          "memory_objs, starts, ends, **kwargs) with batched_to_gpu's "
          "starts=None ends=None defaults",
          not missing and not drift)

    def calls(cname, mname):
        fn = meth(cname, mname)
        if fn is None:
            return []
        return [n.func.attr for n in ast.walk(fn)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]

    check("N3 THE DELEGATION LAW: the idx batched forms call self.from_gpu / "
          "self.to_gpu per object (the wrapped per-object seats see EVERY "
          "transfer; the batched idx forms need no wrap of their own)",
          "from_gpu" in calls("QSAIdxPageConnector", "batched_from_gpu")
          and "to_gpu" in calls("QSAIdxPageConnector", "batched_to_gpu"))

    # ---- G: the line-form census + THE STREAM LAW
    mx = [ln for ln in sink.lines if ln.startswith("[r427mx]")]
    bt = [ln for ln in boot_sink.lines if ln.startswith("[mxwrap]")]
    check("G the LINE-FORM census: every [r427mx] + [mxwrap] line the arms "
          "printed starts with a prefix the runner's census parses (a line it "
          "cannot count is a silent shortfall at the live leg)",
          len(mx) >= 20 and len(bt) >= 5
          and all(ln.startswith(LINE_FORMS) for ln in mx)
          and all(ln.startswith(BOOT_FORMS) for ln in bt))
    check("G2 THE STREAM LAW: every [mxwrap] boot line arrived on STDERR and "
          "every [r427mx] registry line on STDOUT, none crossed (the r420 "
          "proof's P2a fullmatches the overlay exec's stdout over this same "
          "file -- a boot line on stdout fails it; the serve log carries both "
          "streams)",
          len(bt) >= 5 and len(mx) >= 20
          and not [ln for ln in sink.lines if ln.startswith("[mxwrap]")]
          and not [ln for ln in boot_sink.lines if ln.startswith("[r427mx]")])

    # ---- T: ARM T -- THE PREFIX COUPLING (the r427 escape, closed at the
    # source). The authoring pre-check has no runner mounted: skipped.
    if not args.block_only:
        mx_lines = [ln for ln in sink.lines if ln.startswith("[r427mx]")]
        bt_lines = [ln for ln in boot_sink.lines if ln.startswith("[mxwrap]")]
        runner = b""
        if args.runner is not None:
            with open(args.runner, "rb") as fh:
                runner = fh.read()
        check("T1 the mounted runner is the shipped bytes (md5 == the pin; no CR byte)",
              args.runner is not None and bool(args.runner_md5)
              and md5(runner) == args.runner_md5 and b"\r" not in runner)
        seat = '  python3 - "$D/bat/win" "$D/serveC_afterbat.log" <<\'PYEOF\'\n'
        rlines = runner.decode("utf-8", "replace").split("\n")
        seats = [i for i, ln in enumerate(rlines) if ln + "\n" == seat]
        census_src = ""
        if len(seats) == 1:
            end = rlines.index("PYEOF", seats[0] + 1)
            census_src = "\n".join(rlines[seats[0] + 1:end]) + "\n"
        check("T2 the census seat is in the mounted runner EXACTLY once (the heredoc "
              "under mx_census_all, its body closed by the first PYEOF)",
              len(seats) == 1 and len(census_src) > 1000)
        try:
            compile(census_src, "runner_census", "exec")  # noqa: S102
            t3 = True
        except SyntaxError:
            t3 = False
        check("T3 the extracted census seat compiles", t3)
        tdir = tempfile.mkdtemp(prefix="r428_mxproof_")
        wdir = os.path.join(tdir, "win")
        os.mkdir(wdir)
        p2 = os.path.join(wdir, "P2.log")
        p1 = os.path.join(wdir, "P1.log")
        serve = os.path.join(tdir, "serve.log")

        def emit(path, lines, name, pidx, colored):
            """Print lines through the IMAGE'S OWN prefixer on a real file
            (the object decorate_logs installs on stdout AND stderr)."""
            import vllm.utils.system_utils as su
            old = (su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR)
            if colored:
                su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR = False, "1"
            try:
                with open(path, "a", encoding="utf-8", newline="\n") as fh:
                    su._add_prefix(fh, name, pidx)
                    for ln in lines:
                        print(ln, file=fh)
            finally:
                su.envs.NO_COLOR, su.envs.VLLM_LOGGING_COLOR = old

        def readback():
            """The extracted census over the temp window dir + serve log
            (python - : the program on stdin, the heredoc's own form)."""
            proc = subprocess.run([sys.executable, "-", wdir, serve],
                                  input=census_src.encode("utf-8"),
                                  capture_output=True, timeout=120)
            out = proc.stdout.decode("utf-8", "replace").split("\n")

            def kv(ln):
                d = {}
                for w in ln.split():
                    if "=" in w:
                        k, v = w.split("=", 1)
                        d[k] = v
                return d
            win = [kv(ln) for ln in out if ln.startswith("mx_census P2 ")]
            nat = [kv(ln) for ln in out if ln.startswith("mx_census P1 ")]
            boot = [kv(ln) for ln in out if ln.startswith("mx_boot ")]
            gate = [kv(ln) for ln in out if ln.startswith("mx_gate ")]
            return (proc.returncode, (win[0] if len(win) == 1 else {}),
                    (nat[0] if len(nat) == 1 else {}), (boot[0] if len(boot) == 1 else {}),
                    (gate[0] if len(gate) == 1 else {}))

        n = len(mx_lines)
        b = len(bt_lines)

        # T4 PLAIN: the redirected-stream form the live serve log carries
        emit(p2, mx_lines, "Worker_TP0", 4242, False)
        emit(serve, bt_lines, "EngineCore", 4243, False)
        rc, win, nat, boot, gate = readback()
        check("T4 THE PLAIN FORM: this proof's own registry lines printed through "
              "the image's _add_prefix (Worker_TP0) + its boot lines (EngineCore) "
              "read back by the extracted census -- pfx == the lines printed, "
              "nopfx = stray = 0, names exact",
              rc == 0 and n >= 20 and b >= 5
              and (win.get("pfx"), win.get("nopfx"), win.get("stray")) == (str(n), "0", "0")
              and (boot.get("pfx"), boot.get("nopfx"), boot.get("stray")) == (str(b), "0", "0")
              and (gate.get("pfx"), gate.get("nopfx"), gate.get("stray"))
              == (str(n + b), "0", "0")
              and gate.get("names") == f"EngineCore:{b},Worker_TP0:{n}")
        # T5 COLORED: the tty form (CYAN / RESET wrapped), ANSI-stripped first
        emit(p2, mx_lines, "Worker_TP1", 5252, True)
        with open(p2, "rb") as fh:
            data = fh.read()
        rc, win, nat, boot, gate = readback()
        check("T5 THE COLORED FORM: the CYAN/RESET-wrapped prefix is stripped "
              "(ANSI first) -- pfx doubles, stray stays 0, the escape bytes in "
              "the file",
              rc == 0 and b"\x1b[0;36m" in data
              and (win.get("pfx"), win.get("nopfx"), win.get("stray"))
              == (str(2 * n), "0", "0")
              and gate.get("names") == f"EngineCore:{b},Worker_TP0:{n},Worker_TP1:{n}")
        # T6 BARE: the offline proof's own form (the r427 tests printed this)
        with open(p1, "w", encoding="utf-8", newline="\n") as fh:
            for ln in mx_lines:
                print(ln, file=fh)
        rc, win, nat, boot, gate = readback()
        check("T6 THE BARE TWIN: unprefixed lines read as nopfx, never stray -- "
              "the census reads both forms",
              rc == 0 and (nat.get("pfx"), nat.get("nopfx"), nat.get("stray"))
              == ("0", str(n), "0")
              and (gate.get("pfx"), gate.get("nopfx"), gate.get("stray"))
              == (str(2 * n + b), str(n), "0"))
        # T7 THE BLIND CONTROL: the r427 column-0 rule on the same bytes
        ansi = re.compile(rb"\x1b\[[0-9;]*m")
        raws = data.split(b"\n")
        col0 = [r for r in raws if ansi.sub(b"", r).startswith(b"[r427mx]")]
        anywhere = [r for r in raws if b"[r427mx]" in r]
        check("T7 THE BLIND CONTROL: the r427 column-0 rule reads 0 of the "
              "prefixed registry lines (the escape reproduced on these very "
              "bytes) while the stripped rule reads them all",
              len(anywhere) == 2 * n and not col0)

    sys.stdout = REAL
    sys.stderr = REAL_ERR
    for nm in FAILS:
        print(f"R428_MX_FAILED {nm}", flush=True)
    # the block-only pre-check never prints the proof-of-record marker
    print(f"{'R428_MXBLOCK_OK' if args.block_only else OK} checks={CHECKS} "
          f"fails={len(FAILS)}", flush=True)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
