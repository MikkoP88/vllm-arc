#!/usr/bin/env python3
"""r422_handoffproof_p74s.py -- THE R421 HANDOFF PROOFS ON THE INSTALLED
BYTES (the p74t build's proof vehicle and the in-image assert's source).

WHAT THIS PROVES -- the r421 fix, convicted offline on the REAL scheduler
(tools/ar/r421_schedproof_p74s.py) and owing its installed-bytes proof,
which the r422 image carries: upstream v0.30.0's
generate_scheduler_kv_cache_config flattens every UniformTypeKVCacheSpecs
wrapper group to its FIRST per-layer spec, so the qwen4 scheduler-role
walk saw group 5 as a bare idx spec and addressed every attention
store/load through the MAMBA group-0 tracker table (the r420
wrong-slot-plan defect). The fix: the wheel hook
vllm_gaudi/xpu/patches/sched_kv_config_handoff.py (one _WHEEL_HOOKS
entry on vllm.v1.engine.core) attaches the ORIGINAL unflattened worker
config to the returned scheduler config, and the lmcint adapter's
scheduler-role walk reads that handoff.

  H0  the carrier contract (the banked LMC env set BEFORE the region)
  H1  P74T_HANDOFF_REG_OK -- registration: the _WHEEL_HOOKS entry once
      and LAST; the hook importable through the platform's own loader
      INSIDE the package namespace
  H2  P74T_HANDOFF_LIVEORDER_OK -- the install routes in FRESH
      processes: the live boot's finder route (hooks installed at
      register()'s position, the target imported after), the in-place
      route (target imported first), and the unhooked control
  H3  P74T_HANDOFF_ROUTE_OK -- the in-process route + the wrap identity
      (wraps the stock function; the wrapper's globals ARE the hook
      module's) + idempotence + the fail-loud on wheel drift
  H4  P74T_HANDOFF_IDENTITY_OK -- the attribute IS the worker config
      object; the flatten itself STANDS (not a backport of upstream
      43c1db8c)
  H5  P74T_HANDOFF_WALK_OK -- the installed adapter's scheduler-role
      walk through the REAL factory and by direct construction: the
      DERIVED line list, the banked worker-form lines BYTE-EXACT +
      source=handoff; THE SINGLETON-MUTATION LAW (the adapter's config
      is the process-wide lmcache singleton and the chunk forcing
      MUTATES it -- a walk is once per process, as in the bank's three
      forcing lines)
  H6  P74T_HANDOFF_LOUD_OK -- the installed adapter on the UNHOOKED
      flatten logs the r420 EngineCore triple and raises the r421
      ValueError
  H7  P74T_HANDOFF_DENSE_OK -- the other lanes (the hook attaches on
      EVERY model): the dense qwen3.8 GDN hybrid in BOTH assembly forms,
      the plain-spec multi-group class, a reversed-order wrapper, the
      idx-first wrapper and the single-group dense class -- every walk
      is the DERIVED line list, and the walk through the handoff equals
      the walk over the worker config; the dense banked lines reproduce
      BYTE-EXACT

THE CARRIER LAW. The region between the ASSERT-SLICE-BEGIN/END marker
lines is ONE text with two carriers: (1) this standalone proof, run on
the rig in a CPU-only transient (docker run --rm --network none on the
base image vllm-arc:v0.30.0-b70-p74s with the THREE overlay files of
the fad813da content commit bind-mounted read-only over their installed
paths -- the exact overlay the r422 build installs); (2) the in-image
assert of tools/ar/r422_build_p74t.sh, which the generator
tools/ar/r422_make_tool_pair.py embeds this region into VERBATIM. The
region is therefore self-contained: it uses only names it defines
itself (the _ho_ / _Ho prefix) or that are live in BOTH carriers before
it (SP, os, sys, importlib, torch), and it never rebinds a carrier name.

HONEST SCOPE. CPU-only: no engine boot, no GPU, no model, no network.
The subprocess children mirror register()'s POSITION (the hooks
installed before the target import) because register() itself returns
early without an XPU device -- the live boot's own PRESENCE line is the
live leg's gate. Every expected line list is DERIVED from the installed
adapter's own format strings plus the geometry (never copied from a
bank and never hand-asserted); the two banked inputs are the walk
numbers themselves: the qwen4 triple (the r420 serve log) and the dense
pair (the r47c serve log: the scheduler walk's own two lines + the args
dump's attention block 64). The dense member dimensions are synthetic
carriers -- the real ones are the live lane's.

NOT EXERCISED, SAID PLAINLY: the WORKER-role construction. Its ctor
builds three real engines and two servers (the attention, mamba and idx
engines, the lookup server, the offload server) -- six more faked seats
for no new walk semantics: the walk is role-agnostic and is proven here
by walking the worker config under the scheduler role (H5f, H7b), and
the handoff attribute never reaches the worker config (H4e). The
worker-role lines are the LIVE leg's gate (the r420 bank: one idx-11 +
forcing + fa_gidx=5 triple in each worker process, no source line).

Final verdict line: R422_HANDOFFPROOF_OK (all seven markers) or a raised
AssertionError naming the failed checks. Env ARC_R422_HANDOFF_UPTO=<k>
stops after marker k (the dev loop; never set in the image).
"""
import hashlib
import importlib
import os
import sys

# The banked serve env chain (serve_arc_b70.sh LMC_ENV): read BEFORE the
# third-party imports so lmcache_get_or_create_config sees the lane's
# posture (chunk 1024 -> the walk forces 1152; save_decode_cache on).
_LMC_ENV = {
    "LMCACHE_USE_EXPERIMENTAL_API": "True",
    "LMCACHE_MAX_LOCAL_CPU_SIZE": "16",
    "LMCACHE_LOCAL_CPU": "True",
    "LMCACHE_EVICT_POLICY": "lr_u",
    "LMCACHE_CHUNK_SIZE": "1024",
    "LMCACHE_SAVE_DECODE_CACHE": "True",
    "LMCACHE_MIN_RETRIEVE_TOKENS": "1024",
    "LMCACHE_LOG_LEVEL": "INFO",
    "LMCACHE_DISABLE_PINNED_MEMORY": "1",
    "LMCACHE_TRACK_USAGE": "false",
}
for _k, _v in _LMC_ENV.items():
    os.environ.setdefault(_k, _v)

import pathlib  # noqa: E402

import torch  # noqa: E402

sys.dont_write_bytecode = True

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")

# ---- CP0: the installed bytes this proof runs on (the standalone      --
# ---- prologue; the image assert has its own byte law + INHERITED list) --
# The r421 content commit fad813da: the THREE overlay files the r422 build
# installs + the EIGHT inherited kit files (the base image's own).
PINS = {
    "xpu/patches/lmcint/vllm_v1_adapter.py":
        "49f4d10b7920539151493044fbaab328",
    "xpu/patches/sched_kv_config_handoff.py":
        "83b4baa183958a4e44618fa0e3c0a062",
    "xpu/platform.py": "6dc9ad4bab035cc5955ba2454011070e",
    "xpu/patches/lmcint/lmc_kvfmt_detector.py":
        "563832177444610436af5d15639ed46c",
    "xpu/patches/lmcint/lmc_twohs_transfer.py":
        "6c4dd9f4372b895a8bfa7811b3ab9619",
    "xpu/patches/lmcache_hma_connector.py":
        "8348b5bbf3d1ea1d318594d2e7740ccf",
    "xpu/patches/mamba_lmcache_glue.py":
        "631473074ec3ac3a4e2ef5c3226f534e",
    "xpu/patches/mamba_hybrid_snap_glue.py":
        "fcfd5db732ca318f8b24ff5a2f82e06c",
    "xpu/patches/lmc_mx_boot_gate.py":
        "04408d2e12cbdd8587cac4633624b7bc",
    "xpu/patches/lmcint/__init__.py":
        "1f3e97d33cc8c0875c68138ff44b2e4b",
    "xpu/patches/lmcint/utils.py":
        "b5300ee017ce5e3c833b0d438372066b",
}
_got = {p: hashlib.md5((SP / "vllm_gaudi" / p).read_bytes()).hexdigest() for p in PINS}
_bad = {p: (_got[p], w) for p, w in PINS.items() if _got[p] != w}
print("[r422proof] {} CP0 the installed bytes are the r421 pins (the 3 overlay"
      " + the 8 inherited) | {}".format("PASS" if not _bad else "FAIL", _bad or len(PINS)),
      flush=True)
assert not _bad, "CP0 refused: the installed bytes are not the r421 pins"

# ---- ASSERT-SLICE-BEGIN ----
# THE R421 HANDOFF PROOFS (r422) -- the wrong-slot-plan fix proven on the
# INSTALLED bytes: the hook registered + importable, BOTH install routes
# (the live boot's finder route in a FRESH process, the in-place route,
# and the unhooked control), the handoff identity + idempotence, the
# installed adapter's scheduler-role walk through the REAL factory (every
# walk = the DERIVED line list; the banked worker-form lines byte-exact +
# source=handoff), the fail-loud on the unhooked flatten, and the other
# lanes' walk identity (the hook attaches on EVERY model). SELF-CONTAINED:
# every name is defined here or already live in BOTH carriers (SP, os, sys,
# importlib, torch) -- this file and the in-image assert the generator
# tools/ar/r422_make_tool_pair.py embeds this region into, VERBATIM
# between the BEGIN/END marker lines. The LMC env block must PRECEDE the
# region in every carrier (H0a refuses a carrier without). CPU-only.
import json  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402

_HO_ATTR = "arc_worker_kv_cache_config"
_HO_HOOK_NAME = "sched_kv_config_handoff"
_HO_HOOK_QUAL = "vllm_gaudi.xpu.patches.sched_kv_config_handoff"
_HO_ENTRY = ("vllm.v1.engine.core", _HO_HOOK_NAME)
_HO_PRESENCE = (
    "arc r421: generate_scheduler_kv_cache_config wrapped -- worker "
    "config handoff attached as arc_worker_kv_cache_config")
_HO_PLAT_OK = "ArcXpuPlatform: wheel hook core <- patches.sched_kv_config_handoff OK"
_HO_PLAT_OK_INPLACE = _HO_PLAT_OK + " (already imported)"
_HO_NB = 301                 # the banked pool (the r420 boot)
_HO_BS = 1152                # the banked block size (sha256@1152)
_HO_FA_GROUP = 5             # the qwen4 wrapper group's index (both configs)
_HO_NUM_SPEC = 3             # MTP k3 (ARC_SPEC=3, the banked args dump)
_HO_MTP_LAYERS = 1
_HO_MAX_TOKENS = 8192        # the banked max_num_batched_tokens
# THE BANKED WALK NUMBERS (the only bank-sourced inputs; every line below
# is the installed adapter's own format string filled with them):
# the qwen4 triple -- the r420 serveC_final.log (worker role x2) ...
_HO_IDX_11 = (
    "LMCache compressed idx layers: 11 (third cache class; block=1152 "
    "head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)")
_HO_CHUNK_FORCE = (
    "Hybrid model: forcing lmcache chunk_size 1024 -> 1152 "
    "(mamba tokens_per_page)")
_HO_HYBRID = (
    "LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 "
    "fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)")
# ... and the r420 EngineCore triple (the defect: idx 22, no fa group)
_HO_IDX_22 = (
    "LMCache compressed idx layers: 22 (third cache class; block=1152 "
    "head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)")
_HO_DEFECT = (
    "LMCache hybrid mode: attn layers=0 mamba layers=31 (fa_gidx=0 "
    "fa_gidxs=[] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)")
# the dense pair -- the r47c serve log's EngineCore (scheduler) walk
_HO_DENSE_PAGE = 851968
_HO_DENSE_TPP = 832
_HO_DENSE_BLOCK = 64         # the args dump's block_size (13 x 64 = 832)
_HO_DENSE_HYBRID = (
    "LMCache hybrid mode: attn layers=17 mamba layers=48 (fa_gidx=3 "
    "fa_gidxs=[3] mamba_gidxs=[0, 1, 2] page_bytes=851968 tpp=832)")
_HO_DENSE_CHUNK = (
    "Hybrid model: forcing lmcache chunk_size 1024 -> 832 "
    "(mamba tokens_per_page)")


def _ho_source(word, fa, groups, idx):
    """the adapter's walk-source line (its one format string)"""
    return "LMCache scheduler walk source={} (fa_gidx={} fa_gidxs={} idx_layers={})".format(
        word, fa, groups, idx)


_HO_SOURCE = _ho_source("handoff", 5, [5], 11)
_HO_SOURCE_CFG = _ho_source("scheduler-config", 5, [5], 11)
_HO_WALK_HOOKED = [_HO_IDX_11, _HO_CHUNK_FORCE, _HO_HYBRID, _HO_SOURCE]
_HO_WALK_WORKER = [_HO_IDX_11, _HO_CHUNK_FORCE, _HO_HYBRID, _HO_SOURCE_CFG]
_HO_DEFECT_TRIPLE = [_HO_IDX_22, _HO_CHUNK_FORCE, _HO_DEFECT]
_HO_DENSE_HOOKED = [
    _HO_DENSE_CHUNK,
    _HO_DENSE_HYBRID,
    _ho_source("handoff", 3, [3], 0),
]
_HO_DENSE_WORKER = [
    _HO_DENSE_CHUNK,
    _HO_DENSE_HYBRID,
    _ho_source("scheduler-config", 3, [3], 0),
]
_HO_PLAIN_MULTI = (
    "LMCache multi-group attention: 6 groups, primary g=0 bs=16 kvh=1 "
    "hs=256 dtype=torch.bfloat16 (4 layers), "
    "extras=[(1, 16), (2, 16), (3, 16), (4, 16), (5, 16)]")
_HO_PLAIN_HOOKED = [_HO_PLAIN_MULTI, _ho_source("handoff", 0, [0, 1, 2, 3, 4, 5], 0)]
_HO_PLAIN_WORKER = [
    _HO_PLAIN_MULTI,
    _ho_source("scheduler-config", 0, [0, 1, 2, 3, 4, 5], 0),
]
# the REVERSED wrapper (attn first, idx second -- synthetic; our lane is
# idx first): the stock flatten turns group 5 into a bare ATTN spec over
# all 22 names, a walk the loud gate cannot see
_HO_REV_22 = (
    "LMCache hybrid mode: attn layers=22 mamba layers=31 (fa_gidx=5 "
    "fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)")
_HO_REVERSED_FLAT = [_HO_CHUNK_FORCE, _HO_REV_22, _ho_source("scheduler-config", 5, [5], 0)]
# the adapter's own walk-time message heads (the walk census)
_HO_LINE_KEYS = (
    "LMCache hybrid mode:",
    "LMCache compressed idx layers:",
    "Hybrid model: forcing",
    "LMCache scheduler walk source=",
    "LMCache multi-group attention:",
    "Hybrid models do not support",
    "Multi-group attention models do not support",
)
_HO_LMC_ENV = {
    "LMCACHE_USE_EXPERIMENTAL_API": "True",
    "LMCACHE_MAX_LOCAL_CPU_SIZE": "16",
    "LMCACHE_LOCAL_CPU": "True",
    "LMCACHE_EVICT_POLICY": "lr_u",
    "LMCACHE_CHUNK_SIZE": "1024",
    "LMCACHE_SAVE_DECODE_CACHE": "True",
    "LMCACHE_MIN_RETRIEVE_TOKENS": "1024",
    "LMCACHE_LOG_LEVEL": "INFO",
    "LMCACHE_DISABLE_PINNED_MEMORY": "1",
    "LMCACHE_TRACK_USAGE": "false",
}
# The UN-WALKED chunk size of the lmcache config singleton (it is built
# from the LMCACHE_* env; this is the "1024" of the banked forcing line).
_HO_CHUNK0 = int(_HO_LMC_ENV["LMCACHE_CHUNK_SIZE"])

_HO_CHECKS = 0
_HO_FAILS = []
_HO_MARKERS = []
_HO_K = 0
_HO_UPTO = int(os.environ.get("ARC_R422_HANDOFF_UPTO") or "99")


def _ho_check(name, ok, detail=""):
    global _HO_CHECKS
    _HO_CHECKS += 1
    if not ok:
        _HO_FAILS.append(name)
    print("[handoff] {} {}{}".format("PASS" if ok else "FAIL", name,
                                     " | " + detail if detail else ""), flush=True)


def _ho_gate(marker, k):
    """assert the group's checks, print the marker, honor the dev --upto."""
    global _HO_K
    _HO_K = k
    assert not _HO_FAILS, marker + " withheld -- failed checks: " + "; ".join(_HO_FAILS)
    _HO_MARKERS.append(marker)
    print(marker, flush=True)
    if k >= _HO_UPTO:
        print("R422_HANDOFFPROOF_UPTO k={} checks={} fails=0".format(k, _HO_CHECKS), flush=True)
        sys.exit(0)


# contextlib reached through the ambient importlib (no new top-level name)
_HO_SUPPRESS = importlib.import_module("contextlib").suppress(Exception)


class _HoCap(logging.Handler):
    """Collect the vllm-tree log lines (the walk logs live under vllm.*)."""

    def __init__(self):
        super().__init__(level=1)
        self.lines = []

    def emit(self, record):
        with _HO_SUPPRESS:  # the capture must never kill the proof
            self.lines.append(record.getMessage())

    def clear(self):
        self.lines.clear()


_HO_CAP = _HoCap()


def _ho_capture(logger_name):
    # THE CAPTURE LAWS (convicted by attempt 1 of this proof: plat_n=0):
    # (1) attach to the EXACT logger name -- lmcache's init_logger(name)
    # clears the handlers of its own logger at each module exec and sets
    # propagate=False, so its records never reach the "vllm" root;
    # (2) attach AFTER vllm is first imported -- vllm.logger applies
    # dictConfig at ITS import, and the config's handler list on the
    # "vllm" logger clears every handler already attached there. Never on
    # both a child and the "vllm" root: a propagating record would be
    # captured twice.
    _lg = logging.getLogger(logger_name)
    _lg.addHandler(_HO_CAP)
    _lg.setLevel(logging.INFO)

# ---- H0: the carrier contract --------------------------------------------
_ho_env_bad = {_ho_k: os.environ.get(_ho_k) for _ho_k, _ho_v in _HO_LMC_ENV.items()
               if os.environ.get(_ho_k) != _ho_v}
_ho_check("H0a the carrier set the banked LMC env before this region (the"
          " walk lines depend on it: chunk 1024 -> the mamba forcing)",
          not _ho_env_bad, f"bad={_ho_env_bad}")

# ---- H1: registration -----------------------------------------------------
import vllm_gaudi.xpu.platform as _ho_plat  # noqa: E402

_ho_capture("vllm.platforms.arc")  # the platform's own logger name (after its exec)
_ho_entries = [tuple(_ho_e) for _ho_e in _ho_plat._WHEEL_HOOKS]
_ho_check("H1a the platform's _WHEEL_HOOKS carries the r421 entry exactly once",
          _ho_entries.count(_HO_ENTRY) == 1,
          f"hooks={len(_ho_entries)}"
          f" named={sum(1 for _ho_e in _ho_entries if _ho_e[1] == _HO_HOOK_NAME)}")
_ho_check("H1b the hook list is the fad813da list (11 entries, the r421 entry LAST)",
          len(_ho_entries) == 11 and _ho_entries[-1] == _HO_ENTRY,
          f"n={len(_ho_entries)} last={_ho_entries[-1] if _ho_entries else None}")
_ho_hook = _ho_plat._load_wheel_patch(_HO_HOOK_NAME)
_ho_check("H1c the platform's own loader resolves the hook INSIDE the package"
          " namespace (the sys.modules identity)",
          _ho_hook.__name__ == _HO_HOOK_QUAL and sys.modules.get(_HO_HOOK_QUAL) is _ho_hook,
          f"module={_ho_hook.__name__}")
_ho_check("H1d the hook module is the INSTALLED file (under site-packages)",
          str(getattr(_ho_hook, "__file__", "")).endswith(
              _HO_HOOK_QUAL.replace(".", "/") + ".py")
          and str(SP) in str(_ho_hook.__file__),
          f"file={getattr(_ho_hook, '__file__', None)}")
_ho_check("H1e the two literals (the adapter reads the same attribute name)",
          _ho_hook.WORKER_CONFIG_ATTR == _HO_ATTR
          and _ho_hook._HOOK_MARKER == "_arc_r421_handoff")
_ho_check("H1f the installed platform is the r421 platform (the loader + the"
          " finder + the installer, the installed file)",
          hasattr(_ho_plat, "_WheelHookFinder") and hasattr(_ho_plat, "_install_wheel_hooks")
          and str(SP) in str(_ho_plat.__file__),
          f"file={_ho_plat.__file__}")
_ho_gate("P74T_HANDOFF_REG_OK", 1)

# ---- H2: the install routes in FRESH processes ----------------------------
# register() returns None without an XPU device (vllm_gaudi/xpu/__init__.py:
# the torch.xpu.is_available() probe precedes the hook install), so a
# CPU-only seat cannot drive register() itself. The children mirror its
# POSITION: the hooks installed, the target imported after (the finder
# route -- the live boot's own), or the target imported first (the
# in-place route), or no install at all (the unhooked control).
_HO_CHILD = r'''
import json
import logging
import sys

MODE = sys.argv[1]
cap = []


class _H(logging.Handler):
    def emit(self, record):
        cap.append(record.getMessage())


import vllm_gaudi.xpu.platform as plat
from vllm_gaudi.xpu.platform import _WheelHookFinder, _install_wheel_hooks

# the capture attaches AFTER the vllm import, to the platform's EXACT
# logger name (vllm.logger's dictConfig clears the handlers attached to
# the "vllm" root before its own import)
lg = logging.getLogger("vllm.platforms.arc")
lg.addHandler(_H())
lg.setLevel(logging.INFO)

pre_any = "vllm.v1.engine.core" in sys.modules
if MODE == "inplace":
    import vllm.v1.engine.core
pre_install = None
if MODE != "control":
    pre_install = "vllm.v1.engine.core" in sys.modules
    _install_wheel_hooks()
finders = [f for f in sys.meta_path if isinstance(f, _WheelHookFinder)]
pending = ["vllm.v1.engine.core" in getattr(f, "_pending", ()) for f in finders]
import vllm.v1.engine.core as ec
import vllm_gaudi.xpu.patches.sched_kv_config_handoff as hook

fn = ec.generate_scheduler_kv_cache_config
finders_after = [f for f in sys.meta_path if isinstance(f, _WheelHookFinder)]
print("CHILD_JSON " + json.dumps({
    "mode": MODE,
    "pre_any": pre_any,
    "pre_install": pre_install,
    "finder_at_install": len(finders),
    "target_pending_at_install": pending,
    "marker": getattr(fn, hook._HOOK_MARKER, False) is True,
    "wraps": getattr(fn, "__wrapped__", None) is not None,
    "finders_after": len(finders_after),
    "hook_lines": [ln for ln in cap if "generate_scheduler_kv_cache_config wrapped" in ln],
    "plat_lines": [ln for ln in cap if "wheel hook" in ln],
    "ok_lines": [ln for ln in cap if "wheel hook" in ln and "sched_kv_config_handoff" in ln],
    "failed": [ln for ln in cap if "wheel hook" in ln and "FAILED" in ln],
}), flush=True)
'''


def _ho_child(mode):
    proc = subprocess.run([sys.executable, "-c", _HO_CHILD, mode], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=2400)
    rows = [ln[len("CHILD_JSON "):] for ln in proc.stdout.splitlines()
            if ln.startswith("CHILD_JSON ")]
    if proc.returncode != 0 or len(rows) != 1:
        tail = (proc.stderr or proc.stdout or "")[-3000:]
        raise AssertionError(
            f"the {mode} child: rc={proc.returncode} json rows={len(rows)}\n{tail}")
    return json.loads(rows[0])


def _ho_brief(row, keys):
    return json.dumps({k: row[k] for k in keys})


_ho_live = _ho_child("live")
_ho_check("H2a the LIVE-ORDER child (hooks installed at register()'s position,"
          " the target imported after): ONE finder installed with the target"
          " pending, and the import fired the hook",
          _ho_live["pre_any"] is False
          and _ho_live["pre_install"] is False
          and _ho_live["finder_at_install"] == 1
          and _ho_live["target_pending_at_install"] == [True]
          and _ho_live["marker"] is True
          and _ho_live["wraps"] is True,
          _ho_brief(_ho_live, ("pre_any", "pre_install", "finder_at_install",
                               "target_pending_at_install", "marker", "wraps",
                               "finders_after")))
_ho_other_hook = sum(1 for _ho_ln in _ho_live["plat_lines"]
                     if "sched_kv_config_handoff" not in _ho_ln)
_ho_check("H2b the live-order child logged the hook's own PRESENCE line exactly"
          " once (the live leg's boot-log needle), ONE finder OK line for the"
          " core target (never the in-place form), and NO failed hook install",
          _ho_live["hook_lines"] == [_HO_PRESENCE]
          and _ho_live["ok_lines"] == [_HO_PLAT_OK]
          and _ho_live["failed"] == [],
          f"hook_lines={_ho_live['hook_lines']}"
          f" ok_lines={_ho_live['ok_lines']} failed={_ho_live['failed']}"
          f" other_hook_lines={_ho_other_hook}")
_ho_inplace = _ho_child("inplace")
_ho_check("H2c the IN-PLACE child (the target imported first, the hooks"
          " installed after): the in-place route wrapped it and said so",
          _ho_inplace["pre_any"] is False
          and _ho_inplace["pre_install"] is True
          and _ho_inplace["marker"] is True
          and _ho_inplace["wraps"] is True
          and _HO_PLAT_OK_INPLACE in _ho_inplace["plat_lines"]
          and _ho_inplace["ok_lines"] == [_HO_PLAT_OK_INPLACE]
          and _ho_inplace["hook_lines"] == [_HO_PRESENCE],
          _ho_brief(_ho_inplace, ("pre_any", "pre_install", "marker", "wraps")))
_ho_control = _ho_child("control")
_ho_check("H2d the CONTROL child (no install): the stock function is NOT"
          " wrapped and no hook line was logged (the unhooked state is"
          " distinguishable)",
          _ho_control["marker"] is False
          and _ho_control["wraps"] is False
          and _ho_control["hook_lines"] == []
          and _ho_control["finder_at_install"] == 0,
          _ho_brief(_ho_control, ("marker", "wraps", "hook_lines", "finder_at_install")))
_ho_gate("P74T_HANDOFF_LIVEORDER_OK", 2)

# ---- H3: the in-process route + the wrap identity ------------------------
from vllm_gaudi.xpu.platform import _WheelHookFinder as _HoFinder  # noqa: E402
from vllm_gaudi.xpu.platform import _install_wheel_hooks as _ho_install  # noqa: E402

# the carrier contract: the hooks are installed in this process before the
# region (the image assert's own seat calls _install_wheel_hooks()). A
# carrier that did not gets register()'s position here -- recorded.
if any(isinstance(_ho_f, _HoFinder) for _ho_f in sys.meta_path):
    _ho_carrier_install = "carrier"
else:
    _ho_install()
    _ho_carrier_install = "slice"
_ho_pre = "vllm.v1.engine.core" in sys.modules
_ho_route = "in-place" if _ho_pre else "finder"
_HO_CAP.clear()
import vllm.v1.engine.core as _ho_ec  # noqa: E402

_ho_fn = _ho_ec.generate_scheduler_kv_cache_config
_ho_gen_lines = [_ho_ln for _ho_ln in _HO_CAP.lines if "generate_scheduler" in _ho_ln]
_ho_check("H3a the in-process route ({}; hooks installed by the {}): the"
          " engine.core NAME is wrapped".format(_ho_route, _ho_carrier_install),
          getattr(_ho_fn, _ho_hook._HOOK_MARKER, False) is True
          and getattr(_ho_fn, "__wrapped__", None) is not None
          and (_HO_PRESENCE in _HO_CAP.lines if _ho_route == "finder" else True),
          f"lines={_ho_gen_lines}")
import vllm.v1.core.kv_cache_utils as _ho_kvu  # noqa: E402

_ho_stock = _ho_kvu.generate_scheduler_kv_cache_config
_ho_check("H3b the wrap identity: the engine.core name wraps the STOCK"
          " kv_cache_utils function and runs in the HOOK MODULE's globals;"
          " the kv_cache_utils name itself stays stock",
          _ho_fn.__wrapped__ is _ho_stock
          and _ho_fn.__globals__ is _ho_hook.__dict__
          and _ho_fn.__name__ == "generate_scheduler_kv_cache_config"
          and _ho_ec.generate_scheduler_kv_cache_config is not _ho_stock
          and getattr(_ho_stock, _ho_hook._HOOK_MARKER, False) is False)
_ho_finders_before = sum(1 for _ho_f in sys.meta_path if isinstance(_ho_f, _HoFinder))
_ho_hook._install(_ho_ec)
_ho_install()
_ho_check("H3c idempotence: a direct re-install and a second"
          " _install_wheel_hooks() change nothing (the same wrapper object,"
          " no second finder)",
          _ho_ec.generate_scheduler_kv_cache_config is _ho_fn
          and sum(1 for _ho_f in sys.meta_path if isinstance(_ho_f, _HoFinder)) == _ho_finders_before)


class _HoDrift:
    """a module WITHOUT the target -- the fail-loud path"""


try:
    _ho_hook._install(_HoDrift())
    _ho_drift_ok = False
except AttributeError:
    _ho_drift_ok = True
_ho_check("H3d the hook is fail-loud on wheel drift (AttributeError on a"
          " target-less module)", _ho_drift_ok)
_ho_gate("P74T_HANDOFF_ROUTE_OK", 3)

# ---- the config builders (lifted from the r421 proof; the stub is the  --
# ---- banked qwen4 serve posture, proven against this adapter's ctor) ----
import vllm.v1.kv_cache_interface as _ho_kv  # noqa: E402


class _HoNode:
    """Minimal attribute carrier for a hand-built config node. FAIL-LOUD:
    a field the wheel reads but the stub lacks raises AttributeError
    naming the field (the run-time census of the read surface)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        raise AttributeError(f"the stub config node carries no {name!r}")


_HO_SPEC_PREDICATES = (
    "use_eagle", "use_eagle_block_drop", "use_multi_module_mtp",
    "max_num_new_slots_for_drafting", "uses_draft_model", "use_dflash",
    "uses_dynamic_speculative_decoding", "uses_draft_kv_cache",
    "uses_extract_hidden_states", "use_ngram_gpu", "use_gemma4_mtp",
    "use_step3p5_mtp",
)


def _ho_spec_config(**fields):
    """The speculative-config carrier: the WHEEL's own predicate bodies
    bound on a plain field carrier (the r421 proof's _make_spec_config)."""
    from vllm.config.speculative import SpeculativeConfig

    carrier = type(
        "_HoSpecCarrier",
        (),
        {
            "__init__": lambda self, **kw: self.__dict__.update(kw),
            "__getattr__": _HoNode.__getattr__,
        },
    )
    for _pred in _HO_SPEC_PREDICATES:
        setattr(carrier, _pred, SpeculativeConfig.__dict__[_pred])
    return carrier(**fields)


def _ho_build_stub(block_size=_HO_BS):
    """The stub VllmConfig the wheel's connector walk drives (the r421
    proof's build_stub_vllm_config, at the banked serve posture). The
    adapter holds no model-type branch, so one stub serves every lane."""
    import types as _types

    from vllm.config.ec_manager_config import EncoderCacheManagerConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.config.scheduler import SchedulerConfig

    cache_config = _HoNode(
        block_size=block_size,
        cache_dtype="fp8_e4m3",
        kv_cache_dtype="fp8_e4m3",
        mamba_ssm_cache_dtype="float16",
        mamba_cache_mode="align",
        enable_prefix_caching=True,
        enable_kv_cache_events=False,
        use_eagle_block_drop=True,
        hash_block_size=block_size,
        num_gpu_blocks=_HO_NB,
        prefix_match_unit=None,
        prefix_caching_hash_algo="sha256",
        enable_mamba_fine_grained_prefix_cache=False,
        prefix_cache_retention_interval=0,
    )

    def _num_layers(parallel_config):
        return 32

    def _num_kv_heads(parallel_config):
        return 2

    def _head_size():
        return 256

    model_config = _HoNode(
        model="Qwen/Qwen4-35B-A3B",
        served_model_name="Qwen/Qwen4-35B-A3B",
        dtype="bfloat16",
        max_model_len=262144,
        use_mla=False,  # mla_enabled() strict form (lmcache_integration.utils)
        is_multimodal_model=False,
        hf_config=_HoNode(model_type="qwen4_moe"),
        is_encoder_decoder=False,
        is_diffusion=False,
        uses_mrope=False,
        enable_return_routed_experts=False,
        return_sampling_mask=False,
        multimodal_config=None,
        runner_type="generate",
        architectures=["Qwen4MoeForCausalLM"],
    )
    model_config.get_num_layers = _num_layers
    model_config.get_num_kv_heads = _num_kv_heads
    model_config.get_head_size = _head_size

    scheduler_config = _HoNode(
        max_num_seqs=64,
        max_num_batched_tokens=_HO_MAX_TOKENS,
        max_num_scheduled_tokens=_HO_MAX_TOKENS,
        max_model_len=262144,
        policy="fcfs",
        scheduler_cls=None,
        async_scheduling=True,
        long_prefill_token_threshold=0,
        scheduler_reserve_full_isl=True,
        watermark=0.0,
        enable_chunked_prefill=True,
        disable_chunked_mm_input=False,
        disable_hybrid_kv_cache_manager=False,
    )
    scheduler_config.get_scheduler_cls = _types.MethodType(
        SchedulerConfig.get_scheduler_cls, scheduler_config)

    parallel_config = _HoNode(
        world_size=2,
        rank=0,
        tensor_parallel_size=2,
        data_parallel_size=1,
        data_parallel_rank_local=0,
        data_parallel_size_local=1,
        data_parallel_index=0,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_elastic_ep=False,
        use_ubatching=False,
    )

    kv_transfer_config = KVTransferConfig(
        kv_connector="LMCacheConnectorV1",
        kv_connector_module_path=None,  # the factory's registry path
        kv_role="kv_both",
        kv_connector_extra_config={
            "use_native": True,
            "lmcache.extra_config": {"mamba_pool_ratio": 2},
        },
        engine_id="arc-p40",
    )

    speculative_config = _ho_spec_config(
        method="mtp",
        num_speculative_tokens=_HO_NUM_SPEC,
        disable_eagle_block_drop=False,
        parallel_drafting=False,
        num_speculative_tokens_per_batch_size=None,
        draft_model_config=_HoNode(
            hf_config=_HoNode(model_type="qwen4_moe",
                              num_nextn_predict_layers=_HO_MTP_LAYERS),
        ),
    )

    observability_config = _HoNode(
        per_request_spec_decode_metrics="none",
        kv_cache_metrics=False,
        kv_cache_metrics_sample=4000.0,
        enable_mfu_metrics=False,
        enable_logging_iteration_details=False,
    )

    return _HoNode(
        cache_config=cache_config,
        model_config=model_config,
        scheduler_config=scheduler_config,
        parallel_config=parallel_config,
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        observability_config=observability_config,
        kv_events_config=None,
        lora_config=None,
        ec_transfer_config=None,
        ec_manager_config=EncoderCacheManagerConfig(),
        max_concurrent_batches=2,
        max_in_flight_tokens=16384,
        num_speculative_tokens=_HO_NUM_SPEC,
        num_lookahead_tokens=_HO_NUM_SPEC,
        use_v2_model_runner=False,
        is_mm_encoder_only=False,
        is_pooling_model=False,
    )


def _ho_kv_cache_config(groups):
    return _ho_kv.KVCacheConfig(
        num_blocks=_HO_NB, kv_cache_tensors=[], kv_cache_groups=groups,
        prefix_cache_retention_interval=0, kv_cache_layout=None,
        hisparse_host_num_blocks=None)


def _ho_build_qwen4(idx_first=True):
    """The hand-built qwen4 worker-form KVCacheConfig (the 6-group NB=301
    geometry of the banked boot lines; the r421 proof's
    build_worker_config). idx_first=False puts the 11 attn specs FIRST in
    the wrapper dict -- a synthetic REVERSED order (our lane is idx
    first): the discriminator for a silently-wrong flattened walk."""
    _gdn = dict(block_size=_HO_BS, shapes=((16, 128, 128), (3072, 4)),
                dtypes=(torch.bfloat16, torch.float32), page_size_padded=589824,
                mamba_cache_mode="align", num_speculative_blocks=3,
                num_prefill_checkpoint_blocks=0, tp_replicated=False)
    groups = []
    for g in range(3):
        names = [f"model.layers.{g * 10 + i}.self_attn.gdn" for i in range(10)]
        groups.append(_ho_kv.KVCacheGroupSpec(
            layer_names=names, kv_cache_spec=_ho_kv.MambaSpec(**_gdn)))
    ple_spec = _ho_kv.MambaSpec(
        block_size=_HO_BS, shapes=((98304,),), dtypes=(torch.bfloat16,),
        page_size_padded=589824, mamba_cache_mode="align",
        num_speculative_blocks=3, num_prefill_checkpoint_blocks=0, tp_replicated=True)
    groups.append(_ho_kv.KVCacheGroupSpec(
        layer_names=["model.layers.0.ple.conv"], kv_cache_spec=ple_spec))
    cb_spec = _ho_kv.CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=256, dtype=torch.bfloat16)
    groups.append(_ho_kv.KVCacheGroupSpec(
        layer_names=[f"model.layers.{i}.self_attn.ring" for i in range(11)],
        kv_cache_spec=cb_spec))
    idx = {f"model.layers.{i}.self_attn.idx": _ho_kv.MLAAttentionSpec(
        block_size=_HO_BS, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn,
        tokens_per_state=4, head_size_v=0) for i in range(11)}
    attn = {f"model.layers.{i}.self_attn.kv": _ho_kv.FullAttentionSpec(
        block_size=_HO_BS, num_kv_heads=1, head_size=256,
        dtype=torch.float8_e4m3fn) for i in range(11)}
    per_layer = {}
    for part in ((idx, attn) if idx_first else (attn, idx)):
        per_layer.update(part)
    groups.append(_ho_kv.KVCacheGroupSpec(
        layer_names=list(per_layer.keys()),
        kv_cache_spec=_ho_kv.UniformTypeKVCacheSpecs(
            block_size=_HO_BS, kv_cache_specs=per_layer)))
    return _ho_kv_cache_config(groups)


def _ho_build_dense(form):
    """The hand-built DENSE qwen3.8 GDN-hybrid worker KVCacheConfig: 3
    mamba groups x 16 layers + 17 full-attention layers as group 3. The
    banked numbers: page 851968, tokens-per-page 832, attention block 64
    (the r47c scheduler walk's own lines + the args dump). form="plain":
    a bare FullAttentionSpec group; form="wrapper": a UNIFORM
    UniformTypeKVCacheSpecs wrapper over the same 17 specs (the two
    assembly classes a hybrid attention group can take)."""
    groups = []
    for g in range(3):
        spec = _ho_kv.MambaSpec(
            block_size=_HO_DENSE_TPP, shapes=((16, 128, 128), (3072, 4)),
            dtypes=(torch.bfloat16, torch.float32), page_size_padded=_HO_DENSE_PAGE,
            mamba_cache_mode="align", num_speculative_blocks=3,
            num_prefill_checkpoint_blocks=0, tp_replicated=False)
        names = [f"model.layers.{g * 16 + i}.self_attn.gdn" for i in range(16)]
        groups.append(_ho_kv.KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec))
    anames = [f"model.layers.{i}.self_attn.attn" for i in range(17)]

    def _fa():
        return _ho_kv.FullAttentionSpec(
            block_size=_HO_DENSE_BLOCK, num_kv_heads=2, head_size=256,
            dtype=torch.float8_e4m3fn)

    if form == "plain":
        spec = _fa()
    else:
        spec = _ho_kv.UniformTypeKVCacheSpecs(
            block_size=_HO_DENSE_BLOCK, kv_cache_specs={n: _fa() for n in anames})
    groups.append(_ho_kv.KVCacheGroupSpec(layer_names=anames, kv_cache_spec=spec))
    return _ho_kv_cache_config(groups)


def _ho_build_plain(n_groups):
    """The plain-spec multi-group class (no mamba, no wrapper -- gemma-4's
    six attention groups assemble this way): n plain attention groups."""
    groups = []
    for g in range(n_groups):
        spec = _ho_kv.FullAttentionSpec(
            block_size=16, num_kv_heads=1 + g, head_size=256, dtype=torch.bfloat16)
        groups.append(_ho_kv.KVCacheGroupSpec(
            layer_names=[f"model.layers.{i}.self_attn.attn" for i in range(4 * g, 4 * g + 4)],
            kv_cache_spec=spec))
    return _ho_kv_cache_config(groups)


def _ho_build_single():
    """The single-group dense class (one plain attention group): the
    adapter's _walk_needed is False -- no walk, no walk lines."""
    spec = _ho_kv.FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    return _ho_kv_cache_config([_ho_kv.KVCacheGroupSpec(
        layer_names=[f"model.layers.{i}.self_attn.attn" for i in range(32)],
        kv_cache_spec=spec)])


def _ho_dump(cfg):
    """The content signature of a KVCacheConfig: per group the spec type,
    the layer names, the block size, the heads/head size/dtype."""
    rows = []
    for grp in cfg.kv_cache_groups:
        s = grp.kv_cache_spec
        rows.append((type(s).__name__, tuple(grp.layer_names), s.block_size,
                     getattr(s, "num_kv_heads", None), getattr(s, "head_size", None),
                     str(getattr(s, "dtype", None))))
    return (cfg.num_blocks, len(cfg.kv_cache_groups), tuple(rows))


# ---- H4: the handoff identity ---------------------------------------------
_ho_worker = _ho_build_qwen4()
_ho_sched = _ho_fn([_ho_worker])
_ho_hand = getattr(_ho_sched, _HO_ATTR, None)
_ho_check("H4a the wrapped call attaches the worker config handoff (the"
          " attribute IS the worker config OBJECT)",
          _ho_hand is _ho_worker and _ho_sched is not _ho_worker,
          f"attr={_HO_ATTR} is_worker_cfg={_ho_hand is _ho_worker}")
_ho_check("H4b the flatten STANDS on the returned scheduler config (group 5 a"
          " bare idx spec -- NOT a backport of upstream 43c1db8c) with the"
          " block count + the group count intact",
          _ho_sched.num_blocks == _HO_NB and len(_ho_sched.kv_cache_groups) == 6
          and type(_ho_sched.kv_cache_groups[_HO_FA_GROUP].kv_cache_spec)
          is _ho_kv.MLAAttentionSpec,
          f"groups={len(_ho_sched.kv_cache_groups)}"
          f" g5={type(_ho_sched.kv_cache_groups[_HO_FA_GROUP].kv_cache_spec).__name__}")
_ho_flat = _ho_stock([_ho_worker])
_ho_check("H4c the stock function (reached through __wrapped__) returns the"
          " same flatten with NO handoff attribute",
          getattr(_ho_flat, _HO_ATTR, None) is None
          and _ho_dump(_ho_flat) == _ho_dump(_ho_sched))
_ho_sched_b = _ho_fn([_ho_worker])
_ho_check("H4d every wrapped call returns a FRESH scheduler config, each"
          " carrying the handoff (the worker config object is never the"
          " returned object)",
          _ho_sched_b is not _ho_sched and _ho_sched_b is not _ho_worker
          and getattr(_ho_sched_b, _HO_ATTR, None) is _ho_worker)
_ho_check("H4e the handoff is SCHEDULER-ONLY by construction: the worker"
          " config object itself NEVER carries the attribute after any"
          " number of wrapped calls (the hook attaches to the RETURNED"
          " scheduler config only -- the worker-role walk cannot read a"
          " handoff, and the adapter's walk guard reads it on the SCHEDULER"
          " role alone)",
          not hasattr(_ho_worker, _HO_ATTR)
          and _ho_worker.__dict__.get(_HO_ATTR) is None,
          f"worker_has_attr={hasattr(_ho_worker, _HO_ATTR)}")
_ho_gate("P74T_HANDOFF_IDENTITY_OK", 4)

# ---- H5: the installed adapter's scheduler-role walk ---------------------
# ORDER LAW (the live boot's own): the lmcache_connector hook target
# execs FIRST (it installs the src-override finder), then the integration
# package execs the KIT bytes.
import vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector as _ho_lmc  # noqa: E402,F401

_ho_kit = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration.vllm_v1_adapter")
_ho_capture(_ho_kit.__name__)
from vllm.distributed.kv_transfer.kv_connector.factory import (  # noqa: E402
    KVConnectorFactory as _HoFactory,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole as _HoRole,
)


class _HoFakeLookup:
    """The fake at the LookupClientFactory seam (the r421 proof's form: a
    lookup answers 0, never None -- the real client's empty-store miss)."""

    def __init__(self, name):
        self.name = name
        self.calls = []

    def lookup(self, token_ids, lookup_id=None, request_configs=None):
        self.calls.append((self.name, len(token_ids or ())))
        return 0

    def clear_lookup_status(self, request_id=None):
        self.calls.append((self.name, "clear"))


class _HoFakeFactory:
    def __init__(self):
        self.clients = []
        self.n = 0

    def create_lookup_client(self, config, metadata, mode=None, *a, **k):
        self.n += 1
        cli = _HoFakeLookup(f"client{self.n}")
        self.clients.append(cli)
        return cli


class _HoParent:
    """the wrapper's hand-off to the impl: the scheduler config attribute"""

    def __init__(self, cfg):
        self._kv_cache_config = cfg


def _ho_walk_lines(lines):
    return [ln for ln in lines if any(key in ln for key in _HO_LINE_KEYS)]


def _ho_book(eng):
    """the walk's bookkeeping signature: the impl's own walk fields of
    simple type (ints/strings/lists thereof), by name -- comparable
    across walks; clients, configs and engines are not simple."""
    def simple(v):
        if isinstance(v, (list, tuple)):
            return all(simple(x) for x in v)
        return v is None or isinstance(v, (int, float, bool, str))
    out = {k: repr(list(v) if isinstance(v, tuple) else v)
           for k, v in sorted(vars(eng).items())
           if k.startswith(("_fa_", "_attn_", "_mamba_", "_idx_")) and simple(v)}
    out["_idx_geom"] = repr(getattr(eng, "_idx_geom", None))
    return out


def _ho_reseed_chunk():
    """Re-arm the process-wide lmcache config SINGLETON's chunk_size to
    the UN-WALKED env value before a construction. THE SINGLETON-MUTATION
    LAW (H5g): the adapter's config is lmcache_get_or_create_config() --
    ONE LMCacheEngineConfig per process -- and the walk's chunk forcing
    MUTATES it in place. After any hybrid walk NO later construction in
    the same process logs the forcing line. A live engine constructs
    once per process (the bank: one forcing line in each of Worker_TP0,
    Worker_TP1 and EngineCore); this proof constructs many times, so
    every construction re-arms the singleton to the state a process of
    its own would have started from."""
    _ho_kit.lmcache_get_or_create_config().chunk_size = _HO_CHUNK0


def _ho_make(make_stub, cfg):
    """the REAL factory route (the scheduler's own construction) over a
    FRESH config carrier with the singleton re-armed (see
    _ho_reseed_chunk)"""
    stub = make_stub()
    _ho_reseed_chunk()
    _ho_kit.LookupClientFactory = _HoFakeFactory()
    _HO_CAP.clear()
    conn = _HoFactory.create_connector(config=stub, role=_HoRole.SCHEDULER, kv_cache_config=cfg)
    return conn._lmcache_engine, _ho_walk_lines(_HO_CAP.lines), _ho_kit.LookupClientFactory.n


_ho_check("H5a the installed adapter module is the KIT bytes and names the"
          " handoff attribute (the r421 bytes)",
          hasattr(_ho_kit, "ARC_LMC_MX_INTEROP")
          and _ho_kit._ARC_WORKER_CONFIG_ATTR == _HO_ATTR,
          f"module={_ho_kit.__name__}")
_ho_eng, _ho_lines, _ho_nclients = _ho_make(lambda: _ho_build_stub(), _ho_sched)
_ho_check("H5b the REAL factory route (the scheduler's own construction): the"
          " installed adapter's walk is the DERIVED line list (idx=11, the"
          " chunk forcing, the hybrid line fa_gidx=5, source=handoff)",
          _ho_lines == _HO_WALK_HOOKED,
          f"lines={_ho_lines}")
_ho_check("H5c the live walk object: the INSTALLED impl class, fa_gidx=5,"
          " attn bs=1152, 11 attn names; the ctor reached its lookup-client"
          " seam",
          type(_ho_eng) is _ho_kit.LMCacheConnectorV1Impl
          and _ho_eng._fa_group_idx == _HO_FA_GROUP
          and _ho_eng._attn_block_size == _HO_BS
          and len(_ho_eng._attn_layer_names) == 11
          and _ho_nclients >= 1,
          f"cls={type(_ho_eng).__name__} fa_gidx={_ho_eng._fa_group_idx}"
          f" attn_bs={_ho_eng._attn_block_size} clients={_ho_nclients}")
_ho_check("H5d the defect lines are ABSENT from the hooked walk (no idx=22,"
          " no attn=0/fa_gidx=0 hybrid line)",
          not any(_HO_IDX_22 in _ho_ln or _HO_DEFECT in _ho_ln for _ho_ln in _ho_lines))
_ho_kit.LookupClientFactory = _HoFakeFactory()
_ho_reseed_chunk()
_HO_CAP.clear()
_ho_eng_direct = _ho_kit.LMCacheConnectorV1Impl(
    _ho_build_stub(), _HoRole.SCHEDULER, _HoParent(_ho_sched))
_ho_lines_direct = _ho_walk_lines(_HO_CAP.lines)
_ho_check("H5e the DIRECT construction (the r421 proof's CP4f form): the same"
          " walk lines and the same bookkeeping",
          _ho_lines_direct == _HO_WALK_HOOKED and _ho_book(_ho_eng_direct) == _ho_book(_ho_eng),
          f"lines={_ho_lines_direct}")
_ho_eng_w, _ho_lines_w, _ho_nc = _ho_make(lambda: _ho_build_stub(), _ho_worker)
_ho_check("H5f the walk through the handoff IS the walk over the worker config"
          " (the pre-r421 'worker-form' semantic, the worker role's own): the"
          " same bookkeeping, the same lines but the source word",
          _ho_book(_ho_eng_w) == _ho_book(_ho_eng)
          and _ho_lines_w == _HO_WALK_WORKER,
          f"lines={_ho_lines_w}")
# THE SINGLETON-MUTATION LAW -- measured, never assumed: a construction
# AFTER a walk (the singleton NOT re-armed) must log no forcing line.
_ho_cfg_s = _ho_kit.lmcache_get_or_create_config()
_ho_kit.LookupClientFactory = _HoFakeFactory()
_HO_CAP.clear()
_ho_eng_again = _ho_kit.LMCacheConnectorV1Impl(
    _ho_build_stub(), _HoRole.SCHEDULER, _HoParent(_ho_sched))
_ho_lines_again = _ho_walk_lines(_HO_CAP.lines)
_ho_check("H5g THE SINGLETON-MUTATION LAW: the adapter's config is the"
          " PROCESS-WIDE lmcache singleton (lmcache_get_or_create_config: one"
          " LMCacheEngineConfig per process, built from the LMCACHE_* env) and"
          " the walk's chunk forcing MUTATES it in place -- every impl holds"
          " the SAME object; after a walk it reads the mamba tokens_per_page"
          " ({}); a construction after a walk (the singleton NOT re-armed)"
          " logs NO forcing line while its walk lines and bookkeeping are"
          " otherwise IDENTICAL -- so a hybrid walk forces once per process"
          " (the bank: one forcing line in each of Worker_TP0, Worker_TP1 and"
          " EngineCore)".format(_HO_BS),
          _ho_eng.config is _ho_cfg_s and _ho_eng_w.config is _ho_cfg_s
          and _ho_eng_direct.config is _ho_cfg_s
          and _ho_eng_again.config is _ho_cfg_s
          and _ho_cfg_s.chunk_size == _HO_BS
          and _ho_lines_again == [_ho_ln for _ho_ln in _HO_WALK_HOOKED
                              if _HO_CHUNK_FORCE not in _ho_ln]
          and _ho_book(_ho_eng_again) == _ho_book(_ho_eng),
          f"same_object={_ho_eng.config is _ho_cfg_s and _ho_eng_again.config is _ho_cfg_s}"
          f" chunk_size={_ho_cfg_s.chunk_size} lines={_ho_lines_again}")
_ho_eng_r, _ho_lines_r, _ho_nc = _ho_make(lambda: _ho_build_stub(), _ho_sched)
_ho_check("H5h the re-arm restores the un-walked state: a construction after"
          " it logs the FULL derived list again (the forcing line back) and"
          " forces the singleton once more",
          _ho_lines_r == _HO_WALK_HOOKED and _ho_cfg_s.chunk_size == _HO_BS
          and _ho_book(_ho_eng_r) == _ho_book(_ho_eng),
          f"chunk_size={_ho_cfg_s.chunk_size} lines={_ho_lines_r}")
_ho_gate("P74T_HANDOFF_WALK_OK", 5)

# ---- H6: the fail-loud on the UNHOOKED flatten ---------------------------
_ho_kit.LookupClientFactory = _HoFakeFactory()
_ho_reseed_chunk()
_HO_CAP.clear()
try:
    _ho_kit.LMCacheConnectorV1Impl(_ho_build_stub(), _HoRole.SCHEDULER, _HoParent(_ho_flat))
    _ho_raised = None
except ValueError as _ho_exc:
    _ho_raised = str(_ho_exc)
_ho_loud_lines = _ho_walk_lines(_HO_CAP.lines)
_ho_check("H6a the installed adapter on the UNHOOKED flatten logs the r420"
          " EngineCore triple BYTE-EXACT (idx=22, the chunk forcing, the"
          " attn=0/fa_gidx=0 hybrid line) -- the convicted state reproduced",
          _ho_loud_lines == _HO_DEFECT_TRIPLE,
          f"lines={_ho_loud_lines}")
_ho_check("H6b ... and FAILS LOUD there (the r421 ValueError; the exact"
          " pre-r421 state refuses at boot, before any store)",
          _ho_raised is not None and "arc r421: LMCache scheduler-role walk" in _ho_raised,
          (_ho_raised or "NO RAISE")[:160])
_ho_gate("P74T_HANDOFF_LOUD_OK", 6)

# ---- H7: the other lanes (the hook attaches on EVERY model) --------------
# THE LAW: for every geometry the scheduler-role walk THROUGH THE HANDOFF
# equals the walk over the worker config (what the worker side holds and
# what a correct scheduler plan must mirror). The pre-r421 walk (the stock
# flatten, no handoff) is walked beside it: identical for the plain-spec
# and uniform classes; silently wrong for the reversed wrapper (no missing
# fa group -> the loud gate cannot see it); the loud refuse for the
# idx-first wrapper (H6).
#      label, worker cfg, stub factory (a FRESH carrier per construction),
#      hooked lines, worker lines, the pre-r421 (stock flatten) VERDICT
#      CLASS, the stock flatten's content == worker's
#      "same"   the flat walk IS the worker-form walk (lines + bookkeeping):
#               the hook changes no plan on this geometry
#      "wrong"  SILENTLY WRONG (the reversed wrapper -- no loud gate fires)
#      "refuse" the loud refuse (the r420 triple + the r421 ValueError)
#      The class is an explicit field, never derived from a line-list
#      equality: the flat walk and the hooked walk can never compare equal
#      as lists -- the source word itself differs.
_ho_cases = (
    ("dense-plain", _ho_build_dense("plain"), lambda: _ho_build_stub(_HO_DENSE_BLOCK),
     _HO_DENSE_HOOKED, _HO_DENSE_WORKER, "same", True),
    ("dense-wrapper", _ho_build_dense("wrapper"), lambda: _ho_build_stub(_HO_DENSE_BLOCK),
     _HO_DENSE_HOOKED, _HO_DENSE_WORKER, "same", False),
    ("plain-6", _ho_build_plain(6), lambda: _ho_build_stub(16),
     _HO_PLAIN_HOOKED, _HO_PLAIN_WORKER, "same", True),
    ("qwen4-reversed", _ho_build_qwen4(idx_first=False), lambda: _ho_build_stub(),
     _HO_WALK_HOOKED, _HO_WALK_WORKER, "wrong", False),
    ("qwen4-idx-first", _ho_build_qwen4(), lambda: _ho_build_stub(),
     _HO_WALK_HOOKED, _HO_WALK_WORKER, "refuse", False),
)
_ho_books = {}
_ho_lines_by = {}
for (_ho_label, _ho_w, _ho_mk, _ho_exp_h, _ho_exp_w, _ho_cls,
     _ho_dump_eq) in _ho_cases:
    _ho_s = _ho_fn([_ho_w])
    _ho_f = _ho_stock([_ho_w])
    _ho_dump_got = _ho_dump(_ho_f) == _ho_dump(_ho_w)
    _ho_check(f"H7a [{_ho_label}] the handoff IS the worker config; the stock"
              f" flatten's content {'==' if _ho_dump_eq else '!='} the worker"
              f" config (the wrapper {'stands' if not _ho_dump_eq else 'is not in play'})",
              getattr(_ho_s, _HO_ATTR, None) is _ho_w and _ho_dump_got == _ho_dump_eq,
              f"handoff={getattr(_ho_s, _HO_ATTR, None) is _ho_w} dump_equal={_ho_dump_got}")
    _ho_e_h, _ho_l_h, _ho_nc = _ho_make(_ho_mk, _ho_s)
    _ho_b_h = _ho_book(_ho_e_h)
    _ho_e_w, _ho_l_w, _ho_nc = _ho_make(_ho_mk, _ho_w)
    _ho_b_w = _ho_book(_ho_e_w)
    _ho_books[_ho_label] = (_ho_b_h, _ho_b_w)
    _ho_lines_by[_ho_label] = (_ho_l_h, _ho_l_w)
    _ho_check(f"H7b [{_ho_label}] THE LAW: the walk through the handoff equals"
              f" the walk over the worker config (bookkeeping + lines but the"
              f" source word), and both are the DERIVED lists"
              f" (fa_gidx={_ho_e_h._fa_group_idx})",
              _ho_l_h == _ho_exp_h and _ho_l_w == _ho_exp_w and _ho_b_h == _ho_b_w,
              f"hooked={_ho_l_h} worker={_ho_l_w}")
    if _ho_cls == "refuse":
        _ho_err = None
        _ho_kit.LookupClientFactory = _HoFakeFactory()
        _ho_reseed_chunk()
        _HO_CAP.clear()
        try:
            _HoFactory.create_connector(
                config=_ho_mk(), role=_HoRole.SCHEDULER, kv_cache_config=_ho_f)
        except ValueError as _ho_exc:
            _ho_err = str(_ho_exc)
        _ho_l_f = _ho_walk_lines(_HO_CAP.lines)
        _ho_check(f"H7c [{_ho_label}] the pre-r421 walk (the stock flatten, no"
                  f" handoff) REFUSES LOUD: the r420 triple, then the r421"
                  f" ValueError",
                  _ho_l_f == _HO_DEFECT_TRIPLE and _ho_err is not None
                  and "arc r421: LMCache scheduler-role walk" in _ho_err,
                  f"lines={_ho_l_f} err={(_ho_err or 'none')[:60]}")
    else:
        _ho_e_f, _ho_l_f, _ho_nc = _ho_make(_ho_mk, _ho_f)
        _ho_b_f = _ho_book(_ho_e_f)
        if _ho_cls == "same":
            _ho_check(f"H7c [{_ho_label}] the pre-r421 walk (the stock flatten,"
                      f" no handoff) is UNCHANGED by the hook: the SAME walk"
                      f" lines as the worker-form walk and the SAME bookkeeping"
                      f" as the hooked walk -- the hook changes no plan on this"
                      f" geometry, it only names the walk's source",
                      _ho_l_f == _ho_exp_w and _ho_b_f == _ho_b_h
                      and _ho_b_f == _ho_b_w,
                      f"lines={_ho_l_f} book_eq={_ho_b_f == _ho_b_h}")
        else:
            _ho_check(f"H7d [{_ho_label}] the DISCRIMINATOR: the pre-r421 walk is"
                      f" SILENTLY WRONG (22 'attention' layers, no idx class -- a"
                      f" bare attn spec over all 22 names) where the hooked walk"
                      f" classifies 11 + 11; the loud gate cannot see it",
                      _ho_l_f == _HO_REVERSED_FLAT and _ho_b_f != _ho_b_h
                      and len(_ho_e_f._attn_layer_names) == 22
                      and len(_ho_e_f._idx_layer_names) == 0
                      and len(_ho_e_h._attn_layer_names) == 11
                      and len(_ho_e_h._idx_layer_names) == 11,
                      f"flat={_ho_l_f}")
_ho_check("H7e the ASSEMBLY FORM does not change the dense scheduler plan: the"
          " plain group and the uniform wrapper give the SAME hooked walk"
          " lines and bookkeeping, and those lines carry the banked r47c"
          " pair BYTE-EXACT",
          _ho_lines_by["dense-plain"] == _ho_lines_by["dense-wrapper"]
          and _ho_books["dense-plain"][0] == _ho_books["dense-wrapper"][0]
          and _ho_lines_by["dense-plain"][0][:2] == [_HO_DENSE_CHUNK, _HO_DENSE_HYBRID],
          f"lines={_ho_lines_by['dense-plain'][0]}")
_ho_single = _ho_build_single()
_ho_s1 = _ho_fn([_ho_single])
_ho_f1 = _ho_stock([_ho_single])
_ho_e_s1, _ho_l_s1, _ho_nc = _ho_make(lambda: _ho_build_stub(16), _ho_s1)
_ho_e_f1, _ho_l_f1, _ho_nc = _ho_make(lambda: _ho_build_stub(16), _ho_f1)
_ho_check("H7f [single-group dense] the walk is NOT taken (the adapter's own"
          " _walk_needed gate): no walk line in either form, the walk"
          " bookkeeping left at its initializers, the lmcache singleton's"
          " chunk size UNTOUCHED (no walk -> no forcing), identical through"
          " the handoff and on the stock flatten -- the hook changes nothing"
          " (the handoff still attached, the content untouched)",
          getattr(_ho_s1, _HO_ATTR, None) is _ho_single
          and _ho_dump(_ho_f1) == _ho_dump(_ho_single)
          and _ho_l_s1 == [] and _ho_l_f1 == []
          and _ho_book(_ho_e_s1) == _ho_book(_ho_e_f1)
          and _ho_cfg_s.chunk_size == _HO_CHUNK0
          and _ho_e_s1._fa_group_idx == 0 and _ho_e_s1._attn_block_size is None
          and _ho_e_s1._attn_layer_names == [] and _ho_e_s1._mamba_group_idx is None,
          f"lines={_ho_l_s1} book_eq={_ho_book(_ho_e_s1) == _ho_book(_ho_e_f1)}"
          f" chunk_size={_ho_cfg_s.chunk_size}")
_ho_gate("P74T_HANDOFF_DENSE_OK", 7)
# ---- ASSERT-SLICE-END ----

assert len(_HO_MARKERS) == 7, _HO_MARKERS
print("R422_HANDOFFPROOF_OK (markers=7 checks={} fails=0 cp0=1)".format(_HO_CHECKS), flush=True)
