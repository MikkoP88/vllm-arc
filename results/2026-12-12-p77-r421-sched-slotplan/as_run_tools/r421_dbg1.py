"""r421 debug 2: drive the proof's OWN Replay object on one small request,
printing the engine state after each step."""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("xproof", "/tmp/x.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["xproof"] = mod
spec.loader.exec_module(mod)

# the proof's own CP0 boot order: the wheel hooks BEFORE any connector
# resolution (the platform registers the patched lmcache_connector module)
from vllm_gaudi.xpu.platform import _install_wheel_hooks
_install_wheel_hooks()
import vllm.distributed.kv_transfer.kv_connector.v1. \
    lmcache_connector as _lmc_connector_mod  # noqa: F401

stub = mod.build_stub_vllm_config()
from vllm.v1.core.single_type_kv_cache_manager import (
    register_all_kvcache_specs,
)
register_all_kvcache_specs(stub)
import vllm.v1.kv_cache_interface as kv_iface
import vllm.v1.core.kv_cache_utils as kv_utils

worker_cfg = mod.build_worker_config(kv_iface)
sched_cfg = kv_utils.generate_scheduler_kv_cache_config([worker_cfg])
sbs, hbs = kv_utils.resolve_kv_cache_block_sizes(sched_cfg, stub)
hasher = mod.make_hasher(stub, hbs)

sched = mod._build_engine("dbg", stub, sched_cfg)
worker = mod._ScriptedWorker()
rep = mod.Replay(sched, worker)

from vllm.sampling_params import SamplingParams
sp = SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True,
                    detokenize=False)
worker.script("dbg-r", 2, None)
req = mod.new_request("dbg-r", 128, hasher, sp)
rep.add(req)

for i in range(8):
    rep.step()
    print(f"DBG step {i}: waiting={len(sched.waiting)} "
          f"skipped={len(sched.skipped_waiting)} running={len(sched.running)} "
          f"computed={req.num_computed_tokens} status={req.status} "
          f"finished={req.is_finished()} queue={len(rep.queue)} "
          f"admissions={rep.admissions} hits={dict(rep.local_hits)} "
          f"events={len(rep.events)} mamba={len(rep.mamba_events)}",
          flush=True)
    if req.is_finished():
        break
