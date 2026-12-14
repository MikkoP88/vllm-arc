#!/usr/bin/env python3
"""r429_tagproof.py -- the offline CPU proof of the r429 ENGINE KV-DTYPE
IDENTITY TAG + the key-identity registry's install. DERIVED, never
hand-edited: its vehicle is the r427 mx registry (the emitted r429 overlay
tools/ar/r429_overlays/r429_kvtag_probe_det.py, md5 d829388faa762317003287f379d2524a
-- the tracked r427 vehicle 52cef638be7e194a0e3baacf780c246f, ONE blank line,
then the r429 block), its subject the r429-patched adapter
vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py (md5 a7b3bbf6ac5d6f5270550bdc09dd444e).

The r428 proof closed the idx/mamba round trip at the connector seats. This
proof closes the r429 subject -- the TAG -- offline, on the image's own bytes
(the same transient class: docker run --rm --network none, NO engine boot, NO
GPU, torch on CPU):

  P0  the shipped bytes: the overlay md5 + the r427 vehicle prefix
      byte-for-byte; THE ARM LAW (the block is INERT unless
      VLLM_ARC_R429_LADDER=1 -- the three pinned preflight proofs stay green
      over the extended overlay); the patched adapter md5 + compile + the
      funnel symbols
  A   THE ARM LAW LIVE: the overlay exec WITHOUT the env -- the vehicle boots
      ([mxwrap] installed) and the block prints NOTHING, installs NOTHING,
      starts NO thread; the SAME overlay exec WITH the env -- [kvwrap]
      installed keys/ops/sm/conn + [kvseedwrap] installed seats, the real
      lmcache classes marked, idempotence (a re-boot re-installs nothing);
      the guards (a BARE adapter method refuses the conn wrap; a
      mid-import module defers)
  C   THE FUNNEL, extracted verbatim from the patched adapter's own source
      and executed: the signature compose (byte-equal, the facts echo, the
      absent-class arms attn-/idx-/mam-), THE F7 RESOLVER (turboquant_/MX ->
      torch.uint8 while the stock vllm resolver RAISES on the MX names),
      the apply law (engine wins, the override warned ONCE, the None
      passthrough), the switch (VLLM_ARC_LMC_KVTAG=0 -> sig=none), THE
      DEGRADE LAW (a hostile compose input -> the tag drops + one
      "[kvtag] compose_error=" warning, never a raise), the escape law (a
      hostile mamba dtype name -> _at_/_pc_, never a raw @ / %), the
      extract funnel (the tag rides every request; the early-return seat
      composes too), the role-symmetric mamba note
  B   THE KEY SEAT over the REAL classes: the tagged key made through the
      REAL TokenDatabase._make_key_by_hash records [kvkey] with the true
      sig8/dtype/chunk hash, THE LOST TERM stays 0 through the real seat
      (the cfg carried it and the key kept it -- kl==0), the KEYMAX cap
      (the per-key lines stop at 60000, the counters never do); the REAL
      CacheEngineKey semantics: None == {} (the untagged space is ONE),
      ORDER-DEPENDENT tags, the @ reservation (a raw "@" in a tag value
      CORRUPTS the key string round-trip -- the escape's reason), the
      to_string / from_string and to_dict / from_dict round-trips of the
      adapter's own escaped signature
  D   THE IDENTITY-ISOLATION A/B on a REAL LMCacheEngine (CPU backends, a
      stub GPU connector, the adapter's own call forms): the same tokens
      stored under the fp8 tag, then looked up under (1) the SAME tag ->
      hit, (2) the mxfp8 tag -> MISS ALWAYS (the quant-parity lanes can
      never cross-load), (3) NO tag -> MISS (the tagged space is sealed),
      then stored AGAIN untagged -> the untagged lookup HITS (the
      pre-r429 key space still works -- the tag is additive, never
      destructive); the retrieve round trip closes CAP-2 -> CAP-3 (the
      stored digest == the read-back digest, judged/rt per object)
  E   THE LOOKUP SERVER: a REAL LMCacheLookupServer on a stub transport --
      the request_configs frame is the client's own JSON form, the server
      thread makes the keys with the tags intact (same-tag hit through
      the RPC, cross-tag miss), the [kvop] lookup line from the server's
      own thread
  R   THE CONNECTOR LADDER on the r427-marked stub seats: [cap1] idx (the
      pool re-gather equal per layer), [cap4] idx, [cap1] mam (the seed
      boundary, the CEIL pad), [cap4] mam hold (the holder digest), the
      mamba SEED-WRITE seat (the true placement: the pages the resume
      carries FROM, eqp full, the holder term eqh=1)
  G   the LINE-FORM census + THE STREAM LAW: every registry line the arms
      printed starts with a form the runner's census parses; the boot
      lines rode stderr, the registry stdout, none crossed
  T   ARM T -- THE PREFIX COUPLING (the r427 escape, closed at the source):
      this proof mounts the leg's runner (md5 == the pin), extracts the
      kvtag census seat from its bytes, prints its OWN registry lines
      through the IMAGE'S vllm.utils.system_utils._add_prefix on a real
      file (plain / colored / bare) and reads them back through that
      census: pfx == the lines printed, nopfx and stray exactly what the
      form dictates; the r427 column-0 rule runs beside as the blind
      control

Its FAIL is a REFUSAL: the runner runs this proof BEFORE the live leg -- a
live leg on a broken instrument reads as a kvtag census FAIL and costs a
boot.

Usage (in-image, the r418 recipe):
  docker run --rm --network none -v <proof>:/tmp/tag.py:ro \\
    -v <overlay>:/tmp/ov.py:ro -v <r427 vehicle>:/tmp/veh.py:ro \\
    --entrypoint /bin/bash <image> -c \\
    '<the LD_LIBRARY_PATH preamble>; /opt/venv/bin/python /tmp/tag.py \\
     --overlay /tmp/ov.py --overlay-md5 <md5> --vehicle /tmp/veh.py \\
     --vehicle-md5 <md5> --adapter <adapter> --adapter-md5 <md5> \\
     --runner /tmp/runner.sh --runner-md5 <md5>'
Prints R429_TAGPROOF_OK checks=<n> fails=<m> on the green path.

--block-only is the AUTHORING pre-check (the authoring host has no lmcache
and the vehicle's own exec imports it): P0 runs on the file bytes, then only
the appended block bytes execute -- UNARMED, in a namespace seeded with the
vehicle's own imports -- proving the arm law's inertness on the authoring
host. It prints R429_TAGBLOCK_OK -- never the proof-of-record marker -- and
the runner does not run it; arm T is skipped on that path (no runner
mounted).
"""
import argparse
import ast
import hashlib
import importlib
import importlib.machinery
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types

PREFIX = "R429_TAG_CHECK"
OK = "R429_TAGPROOF_OK"
BLOCK_OK = "R429_TAGBLOCK_OK"
VEHICLE_MD5 = "52cef638be7e194a0e3baacf780c246f"  # the r427 mx vehicle
ADAPTER_MD5 = "a7b3bbf6ac5d6f5270550bdc09dd444e"  # the r429-patched adapter
ARM_ENV = "VLLM_ARC_R429_LADDER"
TAG = "lmcache.tag.kv_dtype"
VENDORED = ("vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration"
            ".vllm_v1_adapter")
GLUE = "vllm_gaudi.xpu.patches.mamba_lmcache_glue"
MAMBA_UTILS = "vllm.v1.worker.mamba_utils"
# the census seat inside the r429 runner (arm T extracts exactly this line);
# the kvtag argv tail keeps the needle distinct from the r428 mx census seat
CENSUS_SEAT = '  python3 - "$D/bat/win" "$D/serveC_afterbat.log" kvtag <<\'PYEOF\'\n'
LINE_FORMS = ("[kvkey] n=", "[kvkey] CAP n=", "[kvkey] KEY-FAIL ",
              "[kvop] op=", "[kvop] OP-FAIL ", "[kvhit] eng=",
              "[kvhit] CAP-FAIL ", "[cap1] tier=", "[cap1] CAP-FAIL ",
              "[cap2] eng=", "[cap2] CAP-FAIL ", "[cap3] eng=",
              "[cap3] CAP-FAIL ", "[cap4] tier=", "[cap4] CAP-FAIL ")
BOOT_FORMS = ("[kvwrap] installed ", "[kvwrap] deferred ",
              "[kvwrap] NOT-INSTALLED ", "[kvwrap] PROBE-FAIL ",
              "[kvseedwrap] installed ", "[kvseedwrap] deferred ",
              "[kvseedwrap] NOT-INSTALLED ", "[kvseedwrap] PROBE-FAIL ")
FUNNEL = ("_arc_kv_tag_code", "_arc_kv_storage_dtype", "_arc_kv_signature",
          "_arc_kv_tag_compose", "_arc_kv_tag_apply", "_arc_kv_tag_only",
          "_arc_mamba_note", "extract_request_configs")
# the seat census on the patched adapter: the apply seats, the mamba
# tag_only seats, the compose site (all counted by the AST, a drift in any
# is the F1-class regression)
N_APPLY = 5
N_ONLY = 5
N_COMPOSE = 1
CHECKS = 0
FAILS = []
REAL = sys.stdout
REAL_ERR = sys.stderr


def check(name, ok, extra=""):
    global CHECKS
    CHECKS += 1
    print(f"{PREFIX} {'PASS' if ok else 'FAIL'} {name}", file=REAL, flush=True)
    if not ok:
        FAILS.append(name)
        if extra:
            # a FAIL without its evidence is a blind FAIL: the diagnostic
            # rides the REAL stdout, after the check line
            for ln in extra.split("\n"):
                print(f"{PREFIX} DIAG {ln}", file=REAL, flush=True)


class Sink:
    """A thread-safe line sink standing in for sys.stdout / sys.stderr: the
    daemon poll's and the lookup server's prints land here too
    (redirect_stdout is not thread-safe)."""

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


def wait_line(sink, prefix, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        hits = [ln for ln in sink.lines if ln.startswith(prefix)]
        if hits:
            return hits[0]
        time.sleep(0.02)
    return None


def kv(ln):
    d = {}
    for w in ln.split():
        if "=" in w:
            k, v = w.split("=", 1)
            d[k] = v
    return d


class LogStub:
    """The funnel's logger: the warning calls recorded, never raised."""

    def __init__(self):
        self.calls = []

    def warning(self, fmt, *a):
        self.calls.append("W:" + (fmt % a if a else fmt))

    def info(self, fmt, *a):
        self.calls.append("I:" + (fmt % a if a else fmt))

    def exception(self, fmt, *a):
        self.calls.append("E:" + (fmt % a if a else fmt))


def fake_module(idx_cls, mam_cls, initializing=False, bare=False):
    """A stand-in for the vendored adapter module in sys.modules, with the
    post-load __spec__ shape (_initializing False) unless mid-exec. bare:
    the idx store method carries NO r427 mark (the bare-method guard)."""
    m = types.ModuleType(VENDORED)

    class QSAIdxPageConnector:
        def from_gpu(self, memory_obj, start, end, **kwargs):
            raise AssertionError("never called")

        def to_gpu(self, memory_obj, start, end, **kwargs):
            raise AssertionError("never called")

    if bare:
        m.QSAIdxPageConnector = QSAIdxPageConnector
    elif idx_cls is not None:
        m.QSAIdxPageConnector = idx_cls
    if mam_cls is not None:
        m.MambaPageConnector = mam_cls
    spec = importlib.machinery.ModuleSpec(VENDORED, loader=None)
    spec._initializing = initializing
    m.__spec__ = spec
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--overlay-md5", required=True)
    ap.add_argument("--vehicle", required=True,
                    help="the tracked r427 vehicle (the overlay's byte-exact prefix)")
    ap.add_argument("--vehicle-md5", default=VEHICLE_MD5)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--adapter-md5", default=ADAPTER_MD5)
    ap.add_argument("--runner", default=None,
                    help="the leg's runner, mounted read-only: arm T extracts the kvtag "
                         "census seat from these bytes and reads this proof's own "
                         "prefixed lines back through it")
    ap.add_argument("--runner-md5", default=None,
                    help="the md5 the mounted runner must carry (the ship's pin)")
    ap.add_argument("--block-only", action="store_true",
                    help="the AUTHORING pre-check: P0 over the file bytes, then only "
                         "the appended block bytes execute UNARMED in a seeded "
                         "namespace. Prints R429_TAGBLOCK_OK, never the marker")
    args = ap.parse_args()

    # ---- P0: the shipped bytes
    with open(args.overlay, "rb") as fh:
        ov = fh.read()
    with open(args.vehicle, "rb") as fh:
        veh = fh.read()
    with open(args.adapter, "rb") as fh:
        ad = fh.read()
    check("P0a the shipped overlay is the generated bytes (md5 == the pin; no CR byte)",
          md5(ov) == args.overlay_md5 and b"\r" not in ov)
    check("P0b the r427 vehicle is the tracked bytes (md5 == the pin)",
          md5(veh) == args.vehicle_md5)
    check("P0c the prefix law: the vehicle, ONE blank line, then the r429 block",
          len(ov) > len(veh) + 1 and ov[:len(veh)] == veh
          and ov[len(veh):len(veh) + 1] == b"\n"
          and ov[len(veh) + 1:].startswith(b"# ---- THE r429 "))
    blk = ov[len(veh) + 1:]
    # THE ARM LAW in the bytes: the block is INERT unless the env names it.
    # The three pinned preflight proofs (r420 / r424 / r428) exec THE OVERLAY
    # THIS LEG SERVES and assert exact stdout/stderr slices; they were authored
    # against the r427 vehicle, so this block must never install beside them.
    check("P0d THE ARM LAW in the bytes: the block reads ONE env, the boot gate "
          "returns before any install, and no other arm path exists",
          blk.count(b'os.environ.get("VLLM_ARC_R429_LADDER")') == 1
          and b"_KV_ARM = os.environ.get(\"VLLM_ARC_R429_LADDER\") == \"1\"" in blk
          and b"if not _KV_ARM:\n        return" in blk)
    try:
        compile(ad, args.adapter, "exec")
        p0e = True
    except SyntaxError:
        p0e = False
    check("P0e the patched adapter is the committed bytes (md5 == the pin) and compiles",
          md5(ad) == args.adapter_md5 and p0e)

    tree = ast.parse(ad)
    lines = ad.decode("utf-8").split("\n")
    fdefs = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNNEL:
            fdefs[node.name] = node
    check("P0f the funnel's eight functions are in the patched adapter source",
          set(fdefs) == set(FUNNEL))
    calls = {"_arc_kv_tag_apply": 0, "_arc_kv_tag_only": 0, "_arc_kv_tag_compose": 0}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in calls):
            calls[node.func.id] += 1
    check("P0g THE SEAT CENSUS: apply x5, tag_only x5, compose x1 -- a drift in "
          "any seat is the F1-class regression",
          calls["_arc_kv_tag_apply"] == N_APPLY
          and calls["_arc_kv_tag_only"] == N_ONLY
          and calls["_arc_kv_tag_compose"] == N_COMPOSE)
    check("P0h the boot + inventory line forms + the F7 resolver + the reserve "
          "escape are in the adapter source",
          b"[kvtag] role=%s sig=%s" in ad and b"[kvtag-true] sig=%s engines=%d" in ad
          and b"cache_dtype.startswith(\"turboquant_\")" in ad
          and b'.replace("@", "_at_").replace("%", "_pc_")' in ad)

    # ---- the block-only authoring pre-check: the appended block bytes,
    # UNARMED, in a namespace seeded with the vehicle's own imports (the
    # vehicle's exec needs lmcache -- in-image only)
    if args.block_only:
        ns = {"__name__": "r429_kvtag_probe_det[block]", "__file__": args.overlay}
        for m in ("os", "sys", "threading", "time", "hashlib", "itertools"):
            ns[m] = importlib.import_module(m)
        ns["_mx_bootline"] = lambda s: None
        ns["_RT_P1_FLAG"] = "/tmp/r429_blockonly_flag"
        b = Sink()
        sys.stdout = b
        try:
            exec(compile(blk, "r429_kvtag_probe_det.py[block]", "exec"), ns)  # noqa: S102
            bo = True
        except Exception as e:  # noqa: BLE001
            print(f"R429_TAG_BLOCKFAIL {e!r}", file=REAL, flush=True)
            bo = False
        sys.stdout = REAL
        check("B0 THE ARM LAW on the authoring host: the block bytes execute "
              "UNARMED and print NOTHING, install NOTHING, start NO thread",
              bo and not b.lines
              and not [t.name for t in threading.enumerate() if t.name.startswith("r429")])
        for nm in FAILS:
            print(f"R429_TAG_FAILED {nm}", flush=True)
        print(f"{BLOCK_OK if not FAILS else 'R429_TAGBLOCK_FAIL'} "
              f"checks={CHECKS} fails={len(FAILS)}", flush=True)
        return 0 if not FAILS else 1

    # ================= in-image arms =================
    import torch  # noqa: PLC0415
    import lmcache  # noqa: PLC0415,F401
    import lmcache.utils as lmu  # noqa: PLC0415
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    from lmcache.v1.config import LMCacheEngineConfig
    from lmcache.v1.metadata import LMCacheMetadata
    from lmcache.v1.token_database import ChunkedTokenDatabase
    import lmcache.v1.lookup_client.lmcache_lookup_client as llc  # noqa: PLC0415
    # the block's _KV_LM triple, every member present BEFORE the armed exec:
    # the boot installs at once only when every seat module is already in
    # sys.modules (the poll NEVER imports anything -- an absent member means
    # the boot defers and the installed line reads deferred=1)
    import lmcache.v1.storage_backend.storage_manager as sms  # noqa: PLC0415

    # ---- C: the funnel, extracted verbatim from the patched adapter and
    # executed (the mutated-module loader law: compile() + exec the EXTRACTED
    # text -- the shipped code, never a retelling)
    fn_ns = {
        "__name__": "r429_funnel",
        "os": os, "torch": torch, "Any": object,
        "get_kv_cache_torch_dtype": importlib.import_module(
            "vllm.utils.torch_utils").get_kv_cache_torch_dtype,
        "logger": LogStub(),
    }
    class _SP:  # noqa: N801 -- the annotation name only; never instantiated
        pass
    fn_ns["SamplingParams"] = _SP
    segs = []
    for node in tree.body:
        # the two module constants open the funnel (the state line is an
        # AnnAssign in the shipped source -- both forms are picked up)
        names = []
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif (isinstance(node, ast.AnnAssign)
              and isinstance(node.target, ast.Name)):
            names = [node.target.id]
        if "_ARC_KV_DTYPE_TAG" in names or "_ARC_KV_TAG_STATE" in names:
            segs.append("\n".join(lines[node.lineno - 1:node.end_lineno]))
    segs.extend("\n".join(lines[fdefs[n].lineno - 1:fdefs[n].end_lineno]) for n in FUNNEL)
    try:
        exec(compile("\n\n".join(segs) + "\n", "r429_funnel", "exec"), fn_ns)  # noqa: S102
        c0 = True
    except Exception as e:  # noqa: BLE001
        print(f"R429_TAG_FUNNELEXEC {e!r}", file=REAL, flush=True)
        c0 = False
    check("C0 the extracted funnel compiles and binds all eight functions", c0)
    sig1 = sig2 = None
    if c0:
        flog = fn_ns["logger"]
        comp = fn_ns["_arc_kv_tag_compose"]
        sign = fn_ns["_arc_kv_signature"]
        appl = fn_ns["_arc_kv_tag_apply"]
        only = fn_ns["_arc_kv_tag_only"]
        resl = fn_ns["_arc_kv_storage_dtype"]
        extr = fn_ns["extract_request_configs"]
        note = fn_ns["_arc_mamba_note"]

        class CCfg:
            cache_dtype = "fp8"

        class MCfg:
            dtype = torch.bfloat16

        vc = types.SimpleNamespace(cache_config=CCfg(), model_config=MCfg())
        groups = [{"layer_names": [f"a{i}" for i in range(28)],
                   "dtype": torch.uint8}]
        geom = (1, 2, 3, torch.uint8)
        kw = dict(attn_groups=groups, idx_layers=28, idx_geom=geom,
                  mamba_page_bytes=65536, mamba_tpp=7,
                  mamba_dtypes=["fp16"], mamba_cache_mode=1)
        sig1 = comp(vc, **kw)
        want = ("v1,kv-fp8,dt-bfloat16,attn-L28G1Tuint8,idx-L28Tuint8,"
                "mam-Dfp16M1P65536x7")
        check("C1 THE COMPOSE LAW: the fp8 lane's signature byte-equal + the "
              "facts echo (the launch config + this role's walk)",
              sig1 == want and fn_ns["_ARC_KV_TAG_STATE"]["facts"] == {
                  "cache_dtype": "fp8", "model_dtype": "bfloat16",
                  "attn_groups": 1, "idx_layers": 28, "mamba": 1}
              and comp(vc, **kw) == sig1)
        sig2 = comp(types.SimpleNamespace(
            cache_config=types.SimpleNamespace(cache_dtype="mxfp8"),
            model_config=MCfg()), **kw)
        check("C2 THE QUANT-PARITY PAIR: the mxfp8 lane composes its OWN "
              "signature (the A/B's second identity; only the kv- term moves)",
              sig2 == want.replace("kv-fp8", "kv-mxfp8") and sig2 != sig1)
        deg = sign("fp8", torch.bfloat16, [], 0, None, None, None)
        check("C3 the absent-class arms: attn- idx- mam- when a tier is absent",
              deg == "v1,kv-fp8,dt-bfloat16,attn-,idx-,mam-")
        esc = sign("fp8", torch.bfloat16, groups, 28, geom, 65536, 7,
                  ["fp16@x%y"], 1)
        check("C4 THE ESCAPE LAW: a hostile mamba dtype name escapes _at_/_pc_ "
              "(CacheEngineKey reserves @ and % -- C9 convicts the raw form)",
              "mam-Dfp16_at_x_pc_yM1P65536x7" in esc
              and "@" not in esc and "%" not in esc)
        ok_f7 = (resl("mxfp8", torch.bfloat16) is torch.uint8
                 and resl("mxfp4", torch.bfloat16) is torch.uint8
                 and resl("mxk8v4", torch.bfloat16) is torch.uint8
                 and resl("turboquant_z", torch.bfloat16) is torch.uint8
                 and resl("fp8", torch.bfloat16)
                 == fn_ns["get_kv_cache_torch_dtype"]("fp8", torch.bfloat16))
        raised = False
        try:
            fn_ns["get_kv_cache_torch_dtype"]("mxfp4", torch.bfloat16)
        except ValueError:
            raised = True
        check("C5 THE F7 RESOLVER: the MX / turboquant names -> torch.uint8 "
              "while the STOCK vllm resolver RAISES on them (the unguarded "
              "scheduler-role death the resolver exists to prevent)",
              ok_f7 and raised)
        # the apply law (engine wins).  C2's compose PUBLISHED sig2 to
        # _ARC_KV_TAG_STATE["sig"] -- the apply law reads that state, so the
        # state must be re-armed to sig1 first or the assertions below would
        # honestly compare against sig2 (the first in-image run's C6 FAIL:
        # a proof-sequencing defect, not a funnel defect)
        comp(vc, **kw)
        r1 = appl(None)
        r2 = appl({"lmcache.ttl": 5})
        r3 = appl({TAG: "caller"})
        r4 = appl({TAG: "caller"})
        w = [c for c in flog.calls if "overriding it" in c]
        check("C6 THE APPLY LAW: the engine value wins (a caller tag is "
              "replaced, the warning fired ONCE), other lmcache keys pass, "
              "the None seat composes the tag alone",
              r1 == {TAG: sig1} and r2 == {"lmcache.ttl": 5, TAG: sig1}
              and r3 == {TAG: sig1} and r4 == {TAG: sig1} and len(w) == 1)
        flog.calls.clear()
        os.environ["VLLM_ARC_LMC_KVTAG"] = "0"
        off = comp(vc, **kw)
        del os.environ["VLLM_ARC_LMC_KVTAG"]
        check("C7 THE SWITCH: VLLM_ARC_LMC_KVTAG=0 records sig=none (the "
              "falsification posture) and the funnel degrades to passthrough",
              off is None and fn_ns["_ARC_KV_TAG_STATE"]["error"] == "disabled"
              and fn_ns["_ARC_KV_TAG_STATE"]["sig"] is None
              and appl({"lmcache.ttl": 1}) == {"lmcache.ttl": 1})
        # the hostile input must reach INSIDE the guarded signature call: the
        # facts line runs OUTSIDE the try (an int() there would raise out), so
        # the hostile term is one the facts echo tolerates -- the page bytes
        # (truthy for facts, int() only inside the signature)
        comp(vc, **dict(kw, mamba_page_bytes=object()))
        check("C8 THE DEGRADE LAW: a hostile compose input drops the tag (one "
              "\"[kvtag] compose_error=\" warning, never a raise) and the "
              "passthrough holds",
              fn_ns["_ARC_KV_TAG_STATE"]["sig"] is None
              and len([c for c in flog.calls if "compose_error=" in c]) == 1)
        comp(vc, **kw)  # re-arm for the arms below
        p_none = types.SimpleNamespace(extra_args=None)
        p_early = types.SimpleNamespace(extra_args={"kv_transfer_params": None})
        p_cfg = types.SimpleNamespace(
            extra_args={"kv_transfer_params": {"lmcache.ttl": 5}})
        p_other = types.SimpleNamespace(extra_args={"other": 1})
        e1 = extr(p_none)
        e2 = extr(p_early)
        e3 = extr(p_cfg)
        e4 = extr(p_other)
        check("C9 THE EXTRACT FUNNEL: the tag rides EVERY request (no "
              "extra_args, the early-return seat, a non-lmcache extra) and "
              "the caller's lmcache keys pass beside it",
              e1 == {TAG: sig1} and e2 == {TAG: sig1}
              and e3 == {"lmcache.ttl": 5, TAG: sig1} and e4 == {TAG: sig1}
              and only({"lmcache.ttl": 5}) == {TAG: sig1}
              and only() == {TAG: sig1})

        class Spec:
            dtypes = (torch.float16, torch.float16, torch.bfloat16)
            mamba_cache_mode = 1

        conn = types.SimpleNamespace(_mamba_dtypes=[], _mamba_cache_mode=None)
        note(conn, Spec())
        note(conn, Spec())
        check("C10 THE MAMBA NOTE: the walked state dtypes dedup in "
              "first-appearance order (the code's full names) and the cache "
              "mode is noted once",
              conn._mamba_dtypes == ["float16", "bfloat16"]
              and conn._mamba_cache_mode == 1)

    # ---- A: the exec + THE ARM LAW LIVE
    sink = Sink()
    boot_sink = Sink()
    sys.stdout = sink
    sys.stderr = boot_sink

    # THE CRASH-VISIBILITY LAW: from here the Sink IS sys.stderr -- an
    # unhandled exception would print its traceback INTO the sink (the
    # container dies with the evidence inside; both prior runs died this
    # way, silently, mid-engine-build, no traceback, no marker).  The hook
    # prints the death + the boot lines the sink holds to the REAL stdout
    # so the log stream carries the conviction.
    def _r429_death(t, e, tb):
        print("".join(traceback.format_exception(t, e, tb)), file=REAL,
              flush=True)
        print(f"R429_TAG_ABORT boot_lines={boot_sink.lines!r}", file=REAL,
              flush=True)
        print(f"R429_TAG_ABORT tail={sink.lines[-24:]!r}", file=REAL,
              flush=True)
    sys.excepthook = _r429_death

    class StubConn:
        """The A/B's GPU connector: the engine's own call forms, a stub that
        fills deterministic per-chunk content (the value CAP-2/3 hash)."""

        def __init__(self):
            self.stored = []
            self.loaded = []

        def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
            for o, s in zip(memory_objs, starts, strict=False):
                flat = o.tensor.view(torch.uint8).reshape(-1)
                flat.copy_(((torch.arange(flat.numel(), dtype=torch.int32)
                             + s * 7) % 251 + 1).to(torch.uint8))
                self.stored.append(s)

        def batched_to_gpu(self, memory_objs, starts, ends, **kwargs):
            for o in memory_objs:
                self.loaded.append(int(o.tensor.view(torch.uint8).sum()))

    def make_conn_classes():
        """The r427-shaped stub connector classes (the four seat methods with
        the positional shapes the adapter's real classes carry)."""

        class QSAIdxPageConnector:
            def __init__(self):
                self.num_layers = 2
                self.states_per_block = 3
                self.row_bytes = 5
                self.kvcaches = [torch.zeros(16, 3, 5, dtype=torch.uint8)
                                 for _ in range(2)]
                self._lmc_chunk_pages = {}

            def _block_ids(self, slot_mapping, start, end):
                return torch.tensor([start, start + 1], dtype=torch.long)

            def from_gpu(self, memory_obj, start, end, **kwargs):
                ids = self._block_ids(kwargs.get("slot_mapping"), start, end)
                obj = memory_obj.tensor.view(torch.uint8).reshape(
                    self.num_layers, len(ids), self.states_per_block,
                    self.row_bytes)
                for li, t in enumerate(self.kvcaches):
                    t[ids] = obj[li]

            def to_gpu(self, memory_obj, start, end, **kwargs):
                ids = self._block_ids(kwargs.get("slot_mapping"), start, end)
                obj = memory_obj.tensor.view(torch.uint8).reshape(
                    self.num_layers, len(ids), self.states_per_block,
                    self.row_bytes)
                for li, t in enumerate(self.kvcaches):
                    obj[li] = t[ids]

            def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
                for o, s, e in zip(memory_objs, starts, ends, strict=False):
                    self.from_gpu(o, s, e, **kwargs)

            def batched_to_gpu(self, memory_objs, starts=None, ends=None, **kwargs):
                for o, s, e in zip(memory_objs, starts, ends, strict=False):
                    self.to_gpu(o, s, e, **kwargs)

        class MambaPageConnector:
            def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
                seeds = kwargs.get("lmc_seed_bytes")
                for i, o in enumerate(memory_objs):
                    raw = seeds[i] if seeds is not None else None
                    flat = o.tensor.view(torch.uint8).reshape(-1)
                    if raw is not None:
                        flat[:raw.numel()].copy_(raw.view(torch.uint8).reshape(-1))

            def batched_to_gpu(self, memory_objs, starts=None, ends=None, **kwargs):
                holder = kwargs.get("lmc_seed")
                for o in memory_objs:
                    if holder is not None and holder.get("bytes") is not None:
                        raw = holder["bytes"]
                        flat = o.tensor.view(torch.uint8).reshape(-1)
                        flat[:raw.numel()].copy_(raw.view(torch.uint8).reshape(-1))

        return QSAIdxPageConnector, MambaPageConnector

    idx_cls, mam_cls = make_conn_classes()
    sys.modules[VENDORED] = fake_module(idx_cls, mam_cls)
    for nm in (GLUE, MAMBA_UTILS):
        gm = types.ModuleType(nm)
        gm.__name__ = nm

        def _lmc_seed_write(req_id, seed_tokens, prev_state_idx, block_size,
                            req_state, kv_cache_config, mamba_group_ids,
                            forward_context, seed_bytes, *a, **kw):
            return None

        gm._lmc_seed_write = _lmc_seed_write
        sys.modules[nm] = gm

    # A1: the FIRST exec -- the env ABSENT. The vehicle boots (its own
    # [mxwrap] line proves the exec ran); the block must stay SILENT.
    # pop/restore (never an os.environ assignment): the serve container may
    # carry the env into this process -- the unarmed conviction must hold
    # regardless of the caller's environment.
    had_env = os.environ.pop(ARM_ENV, None)
    try:
        ns1 = {"__name__": "r429_kvtag_probe_det", "__file__": args.overlay}
        exec(compile(ov, "r429_kvtag_probe_det.py", "exec"), ns1)  # noqa: S102
        a1 = True
    except Exception as e:  # noqa: BLE001
        print(f"R429_TAG_EXEC1 {e!r}", file=REAL, flush=True)
        a1 = False
    if had_env is not None:
        os.environ[ARM_ENV] = had_env
    mxw = [ln for ln in boot_sink.lines if ln.startswith("[mxwrap] ")]
    kvb = [ln for ln in boot_sink.lines if ln.startswith("[kvwrap] ")]
    kvs = [ln for ln in boot_sink.lines if ln.startswith("[kvseedwrap] ")]
    check("A1 THE ARM LAW LIVE: the overlay exec WITHOUT the env -- the "
          "vehicle installed ([mxwrap] present) and the r429 block printed "
          "nothing, started no thread",
          a1 and mxw and not kvb and not kvs
          and not [t.name for t in threading.enumerate()
                  if t.name.startswith("r429")])

    # A2: the armed exec -- the block installs over the REAL lmcache classes
    os.environ[ARM_ENV] = "1"
    ns = {"__name__": "r429_kvtag_probe_det", "__file__": args.overlay}
    exec(compile(ov, "r429_kvtag_probe_det.py", "exec"), ns)  # noqa: S102
    kwline = wait_line(boot_sink, "[kvwrap] installed ", 10)
    ksline = wait_line(boot_sink, "[kvseedwrap] installed ", 10)
    kx = [ln for ln in boot_sink.lines
          if ln.startswith(("[kvwrap] ", "[kvseedwrap] "))]
    check("A2 THE ARMED BOOT: [kvwrap] installed (the key seat over the real "
          "TokenDatabase tree, the three engine ops, the three storage-manager "
          "seats, 4/4 connector seats) + [kvseedwrap] installed (both module "
          "names, ONE wrapper)",
          kwline is not None and ksline is not None
          and re.search(r" keys=\d+ ops=3 sm=3 conn=4/4 deferred=0 ", kwline)
          and "seats=2" in ksline
          and sorted(kv(ksline)["at"].split(",")) == sorted([GLUE, MAMBA_UTILS])
          and getattr(sys.modules[GLUE]._lmc_seed_write, "_arc_kv_mark", False)
          and getattr(sys.modules[MAMBA_UTILS]._lmc_seed_write, "_arc_kv_mark", False)
          and sys.modules[GLUE]._lmc_seed_write is sys.modules[MAMBA_UTILS]._lmc_seed_write,
          "\n".join(kx) or "NO [kvwrap]/[kvseedwrap] LINE AT ALL -- the armed "
          "exec printed nothing (the block never booted)")
    from lmcache.v1.token_database import TokenDatabase  # noqa: PLC0415
    import lmcache.v1.cache_engine as cem  # noqa: PLC0415
    marked_ops = [getattr(cem.LMCacheEngine, op)._arc_kv_mark
                  for op in ("store", "retrieve", "lookup")]
    marked_sm = [getattr(sms.StorageManager, n)._arc_kv_mark
                 for n in ("batched_put", "batched_get", "batched_contains")]
    check("A3 the marks: the three engine ops + the three storage-manager "
          "seats + the key seat are the block's wrappers",
          all(marked_ops) and all(marked_sm)
          and getattr(TokenDatabase._make_key_by_hash, "_arc_kv_mark", False)
          and getattr(idx_cls.from_gpu, "_arc_kv_mark", False)
          and getattr(idx_cls.to_gpu, "_arc_kv_mark", False)
          and getattr(mam_cls.batched_from_gpu, "_arc_kv_mark", False)
          and getattr(mam_cls.batched_to_gpu, "_arc_kv_mark", False))
    n0 = len(boot_sink.lines)
    pre_store = cem.LMCacheEngine.store
    pre_mk = TokenDatabase._make_key_by_hash
    pre_seed = sys.modules[GLUE]._lmc_seed_write
    ns["_kv_boot"]()
    b2w = [ln for ln in boot_sink.lines[n0:]
           if ln.startswith("[kvwrap] installed ")]
    b2s = [ln for ln in boot_sink.lines[n0:]
           if ln.startswith("[kvseedwrap] installed ")]
    check("A4 IDEMPOTENCE: a re-boot re-reports the installed state (one "
          "[kvwrap] + one [kvseedwrap] line) and re-wraps NOTHING -- the "
          "wrapped class attributes and the ONE seed wrapper are the SAME "
          "objects (a double wrap would double-count every registry line "
          "at the live leg)",
          len(b2w) == 1 and len(b2s) == 1
          and cem.LMCacheEngine.store is pre_store
          and TokenDatabase._make_key_by_hash is pre_mk
          and sys.modules[GLUE]._lmc_seed_write is pre_seed
          and pre_seed is sys.modules[MAMBA_UTILS]._lmc_seed_write,
          "\n".join(ln for ln in boot_sink.lines[n0:]
                    if ln.startswith(("[kvwrap] ", "[kvseedwrap] "))))
    # the guards: a BARE adapter method refuses the conn wrap; a mid-import
    # module defers
    bare_mod = fake_module(None, mam_cls, bare=True)
    old = sys.modules[VENDORED]
    sys.modules[VENDORED] = bare_mod
    b1 = ns["_kv_install_conn"]()
    sys.modules[VENDORED] = fake_module(idx_cls, mam_cls, initializing=True)
    b2 = ns["_kv_install_conn"]()
    sys.modules[VENDORED] = old
    check("A5 THE GUARDS: a BARE seat method (no r427 mark) refuses the conn "
          "wrap (the method left unwrapped); a mid-import module defers -- "
          "never a half-wrapped class",
          b1 is None and b2 is None
          and not getattr(bare_mod.QSAIdxPageConnector.from_gpu,
                           "_arc_kv_mark", False)
          and not getattr(bare_mod.QSAIdxPageConnector.to_gpu,
                          "_arc_kv_mark", False))

    # ---- the flag: the armed-window signal at a TEMP path of this transient
    # (never the live /root signal); both the vehicle's and the block's.
    # The FILE is created HERE, before the B/D arms: _kv_wrap_put gates
    # [cap2] on os.path.exists(_KV_FLAG) -- a flag created only in the R
    # section (the first in-image run's shape) leaves D1's stores silent
    # and D5's dg_by_h empty (an honest FAIL, never a skipped check).
    tdir = tempfile.mkdtemp(prefix="r429_tagproof_")
    flag = os.path.join(tdir, "rt_p1.on")
    open(flag, "w", encoding="utf-8").close()
    ns["_RT_P1_FLAG"] = flag
    ns["_KV_FLAG"] = flag

    # ---- C-side arm over the real key class (no block involvement)
    CK = lmu.CacheEngineKey

    def rkey(cfg=None, h=0x1234):
        return CK("r429-proof", 1, 0, h, torch.uint8, cfg)

    k_none = rkey(None)
    k_empty = rkey({})
    k_ab = rkey({"lmcache.tag.a": "1", "lmcache.tag.b": "2"})
    k_ba = rkey({"lmcache.tag.b": "2", "lmcache.tag.a": "1"})
    roundtrip = CK.from_string(k_ab.to_string())
    dict_rt = CK.from_dict(k_ab.to_dict())
    ok_b1 = (k_none == k_empty and hash(k_none) == hash(k_empty)
             and k_none.to_string() == k_empty.to_string()
             and k_ab != k_ba and hash(k_ab) != hash(k_ba)
             and k_ab.tags == (("a", "1"), ("b", "2"))
             and roundtrip == k_ab and dict_rt == k_ab
             # a NON-lmcache config key is not a tag
             and rkey({"other": "x"}).tags is None
             and "kv_dtype%v1,kv-fp8" in rkey({TAG: "v1,kv-fp8"}).to_string())
    check("B1 THE REAL KEY SEMANTICS: None == {} (the untagged space is ONE), "
          "tags are ORDER-DEPENDENT, to_string / from_string / to_dict "
          "round-trip, only lmcache.* keys are tags",
          ok_b1)
    bad = rkey({TAG: "v1@evil"})
    corrupt = False
    try:
        CK.from_string(bad.to_string())
    except ValueError:
        corrupt = True
    sig1s = rkey({TAG: sig1})
    sig1_rt = CK.from_string(sig1s.to_string()) == sig1s
    check("B2 THE @ RESERVATION CONVICTED: a raw \"@\" in a tag value CORRUPTS "
          "the key string round-trip (ValueError) while the adapter's own "
          "escaped signature round-trips EXACTLY -- the escape's reason",
          corrupt and "@" not in sig1 and sig1_rt)

    # ---- B: the key seat over the REAL TokenDatabase
    cfg_a = LMCacheEngineConfig.from_defaults(
        chunk_size=512, local_cpu=True, max_local_cpu_size=0.5,
        save_decode_cache=False, enable_blending=False)
    check("B3 the engine config factory honors the proof's kwargs (no "
          "LMCACHE_* env poisoning this transient)",
          cfg_a.chunk_size == 512 and cfg_a.local_cpu
          and cfg_a.local_disk is None and cfg_a.remote_url is None)
    meta = LMCacheMetadata(model_name="r429-proof", world_size=1,
                           local_world_size=1, worker_id=0, local_worker_id=0,
                           kv_dtype=torch.uint8,
                           kv_shape=(2, 2, 512, 2, 8), use_mla=False,
                           role="worker", chunk_size=512, engine_id="r429A")
    tdb = ChunkedTokenDatabase(cfg_a, meta)
    n0 = len(sink.lines)
    k1 = tdb._make_key_by_hash(0x99, {TAG: sig1})
    l1 = [ln for ln in sink.lines[n0:] if ln.startswith("[kvkey] ")]
    check("B4 THE KEY SEAT: the real _make_key_by_hash (the block's wrap) "
          "records the key with the true sig8 / dtype / chunk hash, the tag "
          "kept (lost=0 -- the seat the F1 defect hid in)",
          k1.tags == (("kv_dtype", sig1),)
          and len(l1) == 1 and kv(l1[0])["tag"] == "1" and kv(l1[0])["lost"] == "0"
          and kv(l1[0])["sig8"] == md5(sig1.encode())[:8]
          and kv(l1[0])["dt"] == "torch.uint8" and kv(l1[0])["h"] == str(0x99)
          and kv(l1[0]).get("sig") == sig1)
    n0 = len(sink.lines)
    k2 = tdb._make_key_by_hash(0x9A, None)
    l2 = [ln for ln in sink.lines[n0:] if ln.startswith("[kvkey] ")]
    check("B5 the untagged key through the same seat: tag=0 lost=0 (the LOST "
          "term is the conviction seat -- it stays 0 through the real seat "
          "because the real seat always keeps what the cfg carried)",
          k2.tags is None and len(l2) == 1 and kv(l2[0])["tag"] == "0"
          and kv(l2[0])["lost"] == "0" and "sig" not in kv(l2[0]))

    # ---- D: THE IDENTITY-ISOLATION A/B on a REAL LMCacheEngine
    stub = StubConn()
    eng = LMCacheEngineBuilder.get_or_create(
        "vllm-instance-r429A", cfg_a, meta, stub,
        lambda t, i: None, lambda o, i: o)
    # THE LIVE-LEG CONTRACT: the builder does NOT build the storage manager
    # (post_inited False, storage_manager None -- the store assert at
    # cache_engine.py:432 caught live in-image, the engine dead on its
    # first store); the adapter's factory calls post_init AFTER the build,
    # and THAT is where the StorageManager is created.  The proof walks the
    # same contract.
    eng.post_init()
    check("D0 THE FACTORY CONTRACT: post_init built the storage manager (the "
          "LocalCPUBackend behind the A/B -- the engine would be a dead "
          "shell without it)",
          eng.post_inited and eng.storage_manager is not None)
    T1 = list(range(1000, 1000 + 1024))
    n0 = len(sink.lines)
    eng.store(T1, mask=None, kvcaches=None, slot_mapping=None,
              offset=0, transfer_spec=None, request_configs={TAG: sig1})
    opline = [ln for ln in sink.lines[n0:] if ln.startswith("[kvop] op=store")]
    klines = [ln for ln in sink.lines[n0:] if ln.startswith("[kvkey] n=")]
    c2 = [ln for ln in sink.lines[n0:] if ln.startswith("[cap2] eng=")]
    d_op = kv(opline[0]) if len(opline) == 1 else {}
    d2a, d2b = (kv(c2[0]), kv(c2[1])) if len(c2) == 2 else ({}, {})
    check("D1 THE TAGGED STORE: the adapter's own call form through the real "
          "engine -- [kvop] keys=2 tag=2 (both chunks tagged), 2 [kvkey] lines "
          "lost=0, 2 armed [cap2] lines with DISTINCT digests + the "
          "attn-layout link term",
          d_op.get("eng") == "r429A" and d_op.get("tier") == "attn"
          and d_op.get("cfg") == "1" and d_op.get("keys") == "2"
          and d_op.get("tag") == "2" and d_op.get("kl") == "0"
          and len(klines) == 2 and all(kv(ln)["lost"] == "0" for ln in klines)
          and len(c2) == 2 and d2a.get("arm") == "1" and d2b.get("arm") == "1"
          and d2a.get("tag") == "1" and d2a.get("dg") != d2b.get("dg")
          and d2a.get("c1", "").startswith("rt:")
          and d2a.get("bytes", "0") != "0" and len(stub.stored) == 2)
    dg_by_h = {d2a.get("h"): d2a.get("dg"), d2b.get("h"): d2b.get("dg")}

    n0 = len(sink.lines)
    r_same = eng.lookup(tokens=T1, lookup_id="r429-same", pin=False,
                        request_configs={TAG: sig1})
    hl = [ln for ln in sink.lines[n0:] if ln.startswith("[kvhit] ")]
    ls = [ln for ln in sink.lines[n0:] if ln.startswith("[kvop] op=lookup")]
    check("D2 THE SAME-TAG HIT: the same tokens under the SAME tag round-trip "
          "(hit=2, the [kvhit] tag=2, the [kvop] ret= the full length)",
          r_same == 1024 and len(hl) == 1 and kv(hl[0])["hit"] == "2"
          and kv(hl[0])["tag"] == "2" and kv(hl[0])["pin"] == "0"
          and len(ls) == 1 and kv(ls[0])["ret"] == "1024"
          and kv(ls[0])["keys"] == "2" and kv(ls[0])["tag"] == "2")
    n0 = len(sink.lines)
    r_cross = eng.lookup(tokens=T1, lookup_id="r429-cross", pin=False,
                         request_configs={TAG: sig2})
    r_untag = eng.lookup(tokens=T1, lookup_id="r429-untag", pin=False,
                         request_configs=None)
    hl3 = [ln for ln in sink.lines[n0:] if ln.startswith("[kvhit] ")]
    check("D3 THE ISOLATION CONVICTION: the same tokens under the mxfp8 tag "
          "MISS ALWAYS (the quant-parity lanes never cross-load) and the "
          "UNTAGGED lookup misses the tagged space (the tag seals it) -- BOTH "
          "lookups' [kvhit] lines read hit=0",
          r_cross == 0 and r_untag == 0 and len(hl3) == 2
          and all(kv(ln)["hit"] == "0" for ln in hl3))
    n0 = len(sink.lines)
    eng.store(T1, mask=None, kvcaches=None, slot_mapping=None,
              offset=0, transfer_spec=None, request_configs=None)
    opline = [ln for ln in sink.lines[n0:] if ln.startswith("[kvop] op=store")]
    r_cf = eng.lookup(tokens=T1, lookup_id="r429-cf", pin=False,
                      request_configs=None)
    r_cross2 = eng.lookup(tokens=T1, lookup_id="r429-cross2", pin=False,
                          request_configs={TAG: sig2})
    check("D4 THE PRE-TAG COUNTERFACTUAL, LIVE: the same tokens stored WITHOUT "
          "the tag -> the untagged lookup HITS (this is exactly the pre-r429 "
          "cross-load class -- same tokens, same hashes, same kv dtype) while "
          "the mxfp8 tag STILL misses -- the tag is additive, never "
          "destructive",
          kv(opline[0])["cfg"] == "0" and kv(opline[0])["tag"] == "0"
          and r_cf == 1024 and r_cross2 == 0)
    n0 = len(sink.lines)
    # THE REAL SIGNATURE (caught live in-image): retrieve(tokens, mask=None,
    # **kwargs) -> torch.Tensor -- the boolean mask is the RETURN VALUE in
    # this lmcache (no out-param), and True means the token needs to be
    # MATCHED: an all-False mask (the first attempt) matches nothing and
    # batched_get never fires.  All-True: match every token.
    mask = torch.ones(1024, dtype=torch.bool)
    ret = eng.retrieve(T1, mask, kvcaches=None, slot_mapping=None,
                       request_configs={TAG: sig1}, req_id="r429-r1")
    c3 = [ln for ln in sink.lines[n0:] if ln.startswith("[cap3] eng=")]
    rl = [ln for ln in sink.lines[n0:] if ln.startswith("[kvop] op=retrieve")]
    d3a, d3b = (kv(c3[0]), kv(c3[1])) if len(c3) == 2 else ({}, {})
    check("D5 THE RETRIEVE ROUND TRIP closes CAP-2 -> CAP-3: the read-back "
          "digests equal the stored digests per chunk hash (judged=1 rt=1 x2) "
          "and the [kvop] retrieve line counts the tagged keys",
          len(c3) == 2 and d3a.get("judged") == "1" and d3a.get("rt") == "1"
          and d3b.get("judged") == "1" and d3b.get("rt") == "1"
          and dg_by_h.get(d3a.get("h")) == d3a.get("dg")
          and dg_by_h.get(d3b.get("h")) == d3b.get("dg")
          and len(rl) == 1 and kv(rl[0])["keys"] == "2" and kv(rl[0])["tag"] == "2"
          and bool(ret.all()) and len(stub.loaded) == 2,
          f"c3={c3!r} rl={rl!r} dg_by_h={dg_by_h!r} "
          f"ret_all={bool(ret.all()) if hasattr(ret, 'all') else ret} "
          f"loaded={stub.loaded!r}")
    kl_now = int(d_op["kl"])
    ops_all = [kv(ln) for ln in sink.lines if ln.startswith("[kvop] op=")]
    check("D6 THE LOST TERM ZERO + the op-line tag law across the whole A/B: "
          "every op with cfg=1 carries tag == keys (every key the op made "
          "kept the tag), every cfg=0 op carries tag=0, and kl never moved",
          kl_now == 0 and all(
              (o["tag"] == o["keys"]) if o["cfg"] == "1" else (o["tag"] == "0")
              for o in ops_all))

    # ---- E: THE LOOKUP SERVER (the real server thread + the client's own
    # frame form; the stub transport carries the frames, no zmq URL derived)
    hashes, offsets = [], []
    for s, e, h in tdb.process_tokens(T1, make_key=False):
        hashes.append(h)
        offsets.append(e - s)

    class Tport:
        def __init__(self, frames):
            self.q = list(frames)
            self.sent = []

        def recv_request(self):
            if not self.q:
                time.sleep(0.02)
                return None
            return self.q.pop(0)

        def send_response(self, identity, response):
            self.sent.append((identity, response))

    n0 = len(sink.lines)
    # the request_configs frames in the CLIENT'S OWN wire form (json.dumps --
    # the server json.loads them; a Python repr is NOT valid JSON)
    tp = Tport([
        ("id0", [hashes, offsets, b"r429-srv",
                 json.dumps({TAG: sig1}).encode()]),
        ("id1", [hashes, offsets, b"r429-srv2",
                 json.dumps({TAG: sig2}).encode()]),
    ])
    server = llc.LMCacheLookupServer(eng, meta, tp)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and len(tp.sent) < 2:
        time.sleep(0.05)
    server.running = False
    got = [int.from_bytes(r, "big") for _, r in tp.sent]
    sl = [ln for ln in sink.lines[n0:] if ln.startswith("[kvop] op=lookup")]
    check("E1 THE LOOKUP SERVER: the request_configs frame in the client's "
          "own JSON form -> the server thread makes the keys with the tags "
          "intact (same-tag hit through the RPC, cross-tag miss) and both "
          "[kvop] lookup lines carry cfg=1 tag=2 (the slice from the "
          "pre-server mark: exactly the server's two)",
          got == [1024, 0] and len(sl) == 2
          and all(kv(ln)["cfg"] == "1" and kv(ln)["tag"] == "2"
                  and "eng=r429A" in ln for ln in sl))

    # ---- R: the connector ladder on the r427-marked stub seats
    qi = idx_cls()
    obj = types.SimpleNamespace(
        tensor=torch.zeros(2 * 2 * 3 * 5, dtype=torch.uint8))
    obj.tensor.view(torch.uint8).reshape(-1).copy_(
        ((torch.arange(60, dtype=torch.int32) + 3) % 251 + 1).to(torch.uint8))
    n0 = len(sink.lines)
    qi.from_gpu(obj, 7, 9, slot_mapping=[[1, 2]])
    l1c = [ln for ln in sink.lines[n0:] if ln.startswith("[cap1] tier=idx")]
    l1m = [ln for ln in sink.lines[n0:] if ln.startswith("[r427mx] ")]
    # the blocks field carries a SPACE inside its value ([7, 8]) -- the
    # kv() space-split parser reads it truncated ([7,); slice the field
    # between its delimiters instead
    blocks_field = (l1c[0].split("blocks=")[1].split(" dg=")[0]
                    if l1c else "")
    check("R1 CAP-1 idx: the pool blocks re-gathered AFTER the real "
          "from_gpu equal the object it filled, per layer (eq=2/2, the true "
          "start + blocks list; the r427 vehicle's own line fired beneath)",
          len(l1c) == 1 and kv(l1c[0])["eq"] == "2/2"
          and kv(l1c[0])["start"] == "7" and blocks_field == "[7, 8]"
          and kv(l1c[0])["arm"] == "1" and l1m,
          f"l1c={l1c!r} l1m_n={len(l1m)} blocks_field={blocks_field!r}")
    n0 = len(sink.lines)
    obj2 = types.SimpleNamespace(
        tensor=torch.zeros(2 * 2 * 3 * 5, dtype=torch.uint8))
    qi.to_gpu(obj2, 7, 9, slot_mapping=[[1, 2]])
    l4c = [ln for ln in sink.lines[n0:] if ln.startswith("[cap4] tier=idx")]
    check("R2 CAP-4 idx: the pool blocks read back AFTER the real to_gpu "
          "equal the object it wrote (eq=2/2)",
          len(l4c) == 1 and kv(l4c[0])["eq"] == "2/2"
          and kv(l4c[0])["start"] == "7")
    pre = torch.arange(64, dtype=torch.uint8)
    mi = mam_cls()
    mi._lmc_chunk_pages = {512: [1, 2]}
    mo = types.SimpleNamespace(tensor=torch.zeros(96, dtype=torch.uint8))
    n0 = len(sink.lines)
    mi.batched_from_gpu([mo], [512], [576], lmc_seed_bytes=[pre])
    lm = [ln for ln in sink.lines[n0:] if ln.startswith("[cap1] tier=mam")]
    check("R3 CAP-1 mam: the frozen boundary seed vs the object it filled "
          "(eq=1, the CEIL pad law: pad = the object's zero tail, pages from "
          "the chunk's own page map)",
          len(lm) == 1 and kv(lm[0])["i"] == "0" and kv(lm[0])["start"] == "512"
          and kv(lm[0])["eq"] == "1" and kv(lm[0])["pad"] == "32"
          and kv(lm[0])["pages"] == "2" and kv(lm[0])["arm"] == "1")
    mo2 = types.SimpleNamespace(tensor=torch.zeros(64, dtype=torch.uint8))
    n0 = len(sink.lines)
    mi.batched_to_gpu([mo2], lmc_seed={"bytes": pre, "tokens": 1024})
    lh = [ln for ln in sink.lines[n0:] if ln.startswith("[cap4] tier=mam ")]
    check("R4 CAP-4 mam hold: the holder the connector parked vs the deepest "
          "loaded object (the seed's origin, hold=1)",
          len(lh) == 1 and kv(lh[0])["tokens"] == "1024"
          and kv(lh[0])["nobj"] == "1" and kv(lh[0])["hold"] == "1")
    st_a = torch.arange(0, 32, dtype=torch.uint8)
    st_b = torch.arange(32, 64, dtype=torch.uint8)
    fc = {
        "l0": types.SimpleNamespace(kv_cache=[[None] * 16]),
        "l1": types.SimpleNamespace(kv_cache=[[None] * 16]),
    }
    fc["l0"].kv_cache[0][8] = st_a
    fc["l1"].kv_cache[0][8] = st_b
    n0 = len(sink.lines)
    sys.modules[GLUE]._lmc_seed_write(
        "r429-w", 1024, 1, 512,
        types.SimpleNamespace(block_ids=[[7, 8]]),
        types.SimpleNamespace(kv_cache_groups=[
            types.SimpleNamespace(layer_names=["l0", "l1"])]),
        [0], fc, pre)
    lw = [ln for ln in sink.lines[n0:] if ln.startswith("[cap4] tier=mam write")]
    check("R5 THE MAMBA SEED-WRITE seat: the true placement readback walks the "
          "pages the resume carries FROM (eqp full, the cap-3 term honestly 0 "
          "at this seat -- no mam-tier object was read back in this proof, "
          "eqh=1 against the holder)",
          len(lw) == 1 and kv(lw[0])["req"] == "r429-w"
          and kv(lw[0])["B"] == "1024" and kv(lw[0])["idx"] == "1"
          and kv(lw[0])["bytes"] == "64"
          and kv(lw[0])["eqp"] == "2/2" and kv(lw[0])["eq3"] == "0"
          and kv(lw[0])["eqh"] == "1")
    os.unlink(flag)
    n0 = len(sink.lines)
    mo3 = types.SimpleNamespace(tensor=torch.zeros(96, dtype=torch.uint8))
    mi.batched_from_gpu([mo3], [512], [576], lmc_seed_bytes=[pre])
    check("R6 THE ARMED WINDOW: the flag removed -> the mam store seat stays "
          "silent (the [cap1] mam line is the armed window's own)",
          not [ln for ln in sink.lines[n0:] if ln.startswith("[cap1] tier=mam")])

    # ---- B6: the KEYMAX cap (the per-key lines stop at 60000; the counters
    # never do -- the host harness proved the form; here the real seat). The
    # CAP line is the newest line the moment it fires -- the loop checks the
    # LAST line only (a whole-sink rescan per make would be quadratic).
    made = 0
    while (not sink.lines[-1].startswith("[kvkey] CAP n=")
           and made < 61000):
        tdb._make_key_by_hash(0x10000 + made, {TAG: sig1})
        made += 1
    cap = [ln for ln in sink.lines if ln.startswith("[kvkey] CAP n=")]
    kn = [ln for ln in sink.lines if ln.startswith("[kvkey] n=")]
    n1 = len(sink.lines)
    r_fin = eng.lookup(tokens=T1, lookup_id="r429-fin", pin=False,
                       request_configs={TAG: sig1})
    fl = [ln for ln in sink.lines[n1:] if ln.startswith("[kvop] op=lookup")]
    # THE CAP ARITHMETIC (the block's own bytes): _KV_KN counts every note,
    # the CAP line is the 60001st note (i=60000), printed n= lines are
    # i=0..59999 -- so the final op line reads kn == 60003 (the cap + this
    # lookup's 2 keys), kt can never reach 60000 (the pre-B6 tagged count
    # is ~15; the flood lands in the TAGGED counter), and the conservation
    # kt + ku == kn holds on every op line
    fb = kv(fl[0]) if fl else {}
    fin_kn = int(fb.get("kn", "-1"))
    fin_kt = int(fb.get("kt", "-1"))
    fin_ku = int(fb.get("ku", "-1"))
    check("B6 THE KEYMAX CAP: the per-key lines stop EXACTLY at 60000 (one "
          "CAP line, n=60000) while the counters ride on (the final op line "
          "kn == 60003, the flood in the TAGGED counter, the conservation "
          "kt + ku == kn) and the lookup still answers",
          len(cap) == 1 and kv(cap[0])["n"] == "60000" and len(kn) == 60000
          and fin_kn == 60003 and fin_kt > 59900
          and fin_kt + fin_ku == fin_kn
          and r_fin == 1024 and fb.get("kl") == "0",
          f"made={made} cap={cap!r} kn_lines={len(kn)} "
          f"fin_op={fl[0] if fl else 'NONE'} r_fin={r_fin}")

    # ---- G: the line-form census + THE STREAM LAW
    tagsink = [ln for ln in sink.lines
               if any(ln.startswith(f) for f in LINE_FORMS)]
    bt2 = [ln for ln in boot_sink.lines
           if any(ln.startswith(f) for f in BOOT_FORMS)]
    check("G1 the LINE-FORM census: every registry line the arms printed "
          "starts with a form the runner's census parses (a line it cannot "
          "count is a silent shortfall at the live leg)",
          len(tagsink) > 30 and len(bt2) >= 4
          and all(ln.startswith(LINE_FORMS) for ln in tagsink)
          and all(ln.startswith(BOOT_FORMS) for ln in bt2))
    check("G2 THE STREAM LAW: every [kvwrap]/[kvseedwrap] boot line arrived "
          "on STDERR and every registry line on STDOUT, none crossed (the "
          "r420 proof's P2a fullmatches the overlay exec's stdout over this "
          "same file -- a boot line on stdout fails it)",
          not [ln for ln in sink.lines if ln.startswith(BOOT_FORMS)]
          and not [ln for ln in boot_sink.lines if ln.startswith(LINE_FORMS)])

    # ---- T: ARM T -- THE PREFIX COUPLING (the r427 escape, closed at the
    # source). The authoring pre-check has no runner mounted: skipped.
    if args.runner is not None:
        runner = b""
        with open(args.runner, "rb") as fh:
            runner = fh.read()
        check("T1 the mounted runner is the shipped bytes (md5 == the pin; no CR byte)",
              bool(args.runner_md5) and md5(runner) == args.runner_md5
              and b"\r" not in runner)
        rlines = runner.decode("utf-8", "replace").split("\n")
        seats = [i for i, ln in enumerate(rlines) if ln + "\n" == CENSUS_SEAT]
        census_src = ""
        if len(seats) == 1:
            end = rlines.index("PYEOF", seats[0] + 1)
            census_src = "\n".join(rlines[seats[0] + 1:end]) + "\n"
        check("T2 the kvtag census seat is in the mounted runner EXACTLY "
              "once (the heredoc under kvtag_census_all, its body closed by "
              "the first PYEOF)",
              len(seats) == 1 and len(census_src) > 1000)
        try:
            compile(census_src, "runner_kvtag_census", "exec")  # noqa: S102
            t3 = True
        except SyntaxError:
            t3 = False
        check("T3 the extracted kvtag census compiles", t3)
        wdir = os.path.join(tdir, "win")
        os.mkdir(wdir)
        p2 = os.path.join(wdir, "P2.log")
        p1 = os.path.join(wdir, "P1.log")
        serve = os.path.join(tdir, "serve.log")

        def emit(path, lines, name, pidx, colored):
            """Print lines through the IMAGE'S OWN prefixer on a real file
            (the object decorate_logs installs on stdout AND stderr)."""
            import vllm.utils.system_utils as su  # noqa: PLC0415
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
            """The extracted kvtag census over the temp window dir + serve
            log (python - : the program on stdin, the heredoc's own argv
            form -- the third argv selects the census's kvtag mode)."""
            proc = subprocess.run([sys.executable, "-", wdir, serve, "kvtag"],
                                  input=census_src.encode("utf-8"),
                                  capture_output=True, timeout=300)
            out = proc.stdout.decode("utf-8", "replace").split("\n")
            win = [kv(ln) for ln in out if ln.startswith("kvtag_census P2 ")]
            nat = [kv(ln) for ln in out if ln.startswith("kvtag_census P1 ")]
            boot = [kv(ln) for ln in out if ln.startswith("kvtag_boot ")]
            gate = [kv(ln) for ln in out if ln.startswith("kvtag_gate ")]
            return (proc.returncode,
                    (win[0] if len(win) == 1 else {}),
                    (nat[0] if len(nat) == 1 else {}),
                    (boot[0] if len(boot) == 1 else {}),
                    (gate[0] if len(gate) == 1 else {}))

        n = len(tagsink)
        b = len(bt2)

        # T4 PLAIN: the redirected-stream form the live serve log carries
        emit(p2, tagsink, "Worker_TP0", 4242, False)
        emit(serve, bt2, "EngineCore", 4243, False)
        rc, win, nat, boot, gate = readback()
        check("T4 THE PLAIN FORM: this proof's own registry lines printed "
              "through the image's _add_prefix (Worker_TP0) + its boot lines "
              "(EngineCore) read back by the extracted kvtag census -- pfx "
              "== the lines printed, nopfx = stray = 0, names exact",
              rc == 0 and n >= 30 and b >= 4
              and (win.get("pfx"), win.get("nopfx"), win.get("stray"))
              == (str(n), "0", "0")
              and (boot.get("pfx"), boot.get("nopfx"), boot.get("stray"))
              == (str(b), "0", "0")
              and (gate.get("pfx"), gate.get("nopfx"), gate.get("stray"))
              == (str(n + b), "0", "0")
              and gate.get("names") == f"EngineCore:{b},Worker_TP0:{n}")
        # T5 COLORED: the tty form (CYAN / RESET wrapped), ANSI-stripped first
        emit(p2, tagsink, "Worker_TP1", 5252, True)
        with open(p2, "rb") as fh:
            data = fh.read()
        rc, win, nat, boot, gate = readback()
        check("T5 THE COLORED FORM: the CYAN/RESET-wrapped prefix is stripped "
              "(ANSI first) -- pfx doubles, stray stays 0, the escape bytes "
              "in the file",
              rc == 0 and b"\x1b[0;36m" in data
              and (win.get("pfx"), win.get("nopfx"), win.get("stray"))
              == (str(2 * n), "0", "0")
              and gate.get("names")
              == f"EngineCore:{b},Worker_TP0:{n},Worker_TP1:{n}")
        # T6 BARE: the offline proof's own form (this very run's lines)
        with open(p1, "w", encoding="utf-8", newline="\n") as fh:
            for ln in tagsink:
                print(ln, file=fh)
        rc, win, nat, boot, gate = readback()
        check("T6 THE BARE TWIN: unprefixed lines read as nopfx, never stray "
              "-- the census reads both forms",
              rc == 0 and (nat.get("pfx"), nat.get("nopfx"), nat.get("stray"))
              == ("0", str(n), "0")
              and (gate.get("pfx"), gate.get("nopfx"), gate.get("stray"))
              == (str(2 * n + b), str(n), "0"))
        # T7 THE BLIND CONTROL: the r427 column-0 rule on the same bytes
        ansi = re.compile(rb"\x1b\[[0-9;]*m")
        raws = data.split(b"\n")
        col0 = [r for r in raws if ansi.sub(b"", r).startswith(
            (b"[kvkey]", b"[kvop]", b"[kvhit]", b"[cap1]", b"[cap2]",
             b"[cap3]", b"[cap4]"))]
        anywhere = [r for r in raws if any(
            f in r for f in (b"[kvkey]", b"[kvop]", b"[kvhit]", b"[cap1]",
                             b"[cap2]", b"[cap3]", b"[cap4]"))]
        check("T7 THE BLIND CONTROL: the r427 column-0 rule reads 0 of the "
              "prefixed registry lines (the escape reproduced on these very "
              "bytes) while the stripped rule reads them all",
              len(anywhere) == 2 * n and not col0)
    else:
        # in-image, arm T is the leg's contract: the runner mounts itself at
        # every preflight; --block-only (which returns above) is the only
        # T-less path. A silent skip here would read as green at the gate
        # while the prefix coupling went unproven.
        check("T0 arm T: the runner is mounted (the live leg's contract)",
              False)

    sys.stdout = REAL
    sys.stderr = REAL_ERR
    for nm in FAILS:
        print(f"R429_TAG_FAILED {nm}", flush=True)
    # FAIL-GUARDED MARKERS: the proof-of-record marker prints ONLY on the
    # green path (the r428 pair's gate greps the marker alone -- an
    # unconditional marker would make that gate existence-only; the r429
    # runner hardens its r428 preflight the same way)
    marker = OK if not FAILS else "R429_TAGPROOF_FAIL"
    print(f"{marker} checks={CHECKS} fails={len(FAILS)}", flush=True)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    rc = main()
    REAL.flush()
    REAL_ERR.flush()
    # THE TRANSIENT'S OWN EXIT LAW: lmcache's own threads are NON-DAEMON
    # (the stats logger, the pin monitor, the storage-manager asyncio
    # event loop) -- interpreter _shutdown would join them FOREVER (caught
    # live in-image: every check completed, then the process sat in
    # threading._shutdown at zero CPU until killed).  The live engine
    # never shuts down this way; this proof's process is a transient --
    # it takes its record and goes.
    os._exit(rc)
