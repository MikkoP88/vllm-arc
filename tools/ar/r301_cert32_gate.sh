#!/bin/bash
# r301_cert32_gate.sh = r280_cert31_gate.sh + the cert32 deltas (P6.49
# r300/r301, 2026-12-01). The section-10 gate on the CANDIDATE
# vllm-arc:v0.30.0-b70-cert32 (r300: cert31 + the TWO-file vllm_gaudi
# delta of the 39302ee1 content commit, PR #260 = the r299 fp8-KV
# continuation override: patches/fp8_cont.py NEW -- the
# Fp8ContAttentionBackend/Fp8ContAttentionImpl subclass of the wheel
# FlashAttention backend gates on the r298-proven continuation shape,
# dequant-gathers the cached paged-fp8 prefix into a fp16 workspace via
# the engine's own view chain, applies the rank-safe _descale forms OUT
# of kernel, concatenates the raw live chunk, and runs the dense-varlen
# flash in the r298 byte-exact form; the first chunk skips the pool
# read; decode and every non-continuation call inherit the wheel -- and
# platform.py with the ARC_FP8_CONT=1 routing hunks ONLY; default =
# pristine wheel routing = cert31 behavior byte-for-byte, so every
# inherited leg keeps its r280 semantics). Validated by the r299
# fast-cycle leg (banked results/2026-12-01-p649-r299-fp8cont, PR #260):
# GREEN on two independent boots -- TTFT gain -23.3%/-23.6% at 131072
# (projected -20..-27% per the r298 1.9x flash-stage bound), b 2.9184e-9
# -> 1.614/1.632e-9 (ratio 0.553/0.559), the codeword corruption face
# proving BOTH override data paths (the cached-prefix dequant-gather +
# the final chunk's live rows). Deltas vs r280:
#   - image = cert32; manifest fork_sha refuse -> cert32_fork_sha ==
#     the r300 content commit (passed as $1); cert31 (e6d87de9, the
#     BASE image's content) and the r299 bank commit (9534a26d -- the
#     bank is evidence, not the landing) are refused.
#   - serve-script pin moves to the r299 build 56b913da: the fpc cell's
#     ARC_FP8_CONT env rides the serve script's new passthrough hook;
#     the r272-era pins lack it and would silently drop the env (the
#     census gate would catch it late -- refuse it here, boot-loud).
#   - image-content markers: + the r299 override census on BOTH delta
#     files (fp8_cont.py read_text: the _descale helper x6, the
#     logger-tree law x2, init_logger x2, fa_version=2 x2, the
#     first-chunk fast path x2, the backend class x1, the one
#     dense-varlen call x1; platform.py: _FP8_CONT_DTYPES x2,
#     _FP8_CONT_BACKEND_PATH x2, ARC_FP8_CONT x3) and the INSTALLED
#     md5s move to the r300 pins (fp8_cont 44f81664, platform c92d5dc2;
#     engine 59ceed49 / native 81e42759 / triton d02d703e inherited).
#   - THE FPC CELL ENTERS THE BATTERY (the cert32 delta's validation):
#     the qwen fp8 lane under ARC_FP8_CONT=1 at FULL battery depth.
#     Gates: BOTH activation census lines (the platform route line +
#     the impl line under vllm.platforms.arc -- the logger-tree law),
#     the codeword corruption face (the r299 probe, md5-pinned: BOTH
#     override data paths, fresh-boot T0 = the r299 leg's conditions),
#     a 131072 TTFT face (n_ok-gated; the TTFT value is BANKED for the
#     record -- single-sample cross-image A/B is never a gate), the
#     absolute qwen suite (text battery + decode battery + suite-13 +
#     suite-14 longprobe/churn), MX-backend-off, LMC-on (ctrl's
#     posture).
#   - battery order keeps r280's (gemma first, then the qwen side) with
#     fpc LAST (the new lane closes the battery).
#   r264b (pre-launch audit, carried): GATE_FAIL is a COUNT; every leg
#   runs inside its LEG_VERDICT line (GREEN = zero failed checks in
#   that leg) and the battery ends with R264_CERT_PRECONDITION: the
#   standing directive 2026-11-27 -- the gemma MX lanes (m8g/m4g/mkg)
#   and the LMCache lane (lmc) MUST be all green before a certificate
#   is cut -> CERT_CUT_ALLOWED only when every leg of the battery is
#   GREEN in this bank and no check failed. The suite-time markers are
#   RE-COUNTED after the suite (*_lines_post); ride completion + zero
#   probe errors gate EVERY leg; a GREEN gemma leg prints its absolute
#   longprobe classes anyway (GEMMA_ABS_CLASSES, bank-only under the
#   comparative law).
# Artifacts -> ${P649_BANK:-/root/build/p649/cert32_r301}/<leg>/.
#
# r280 lineage carried unchanged below (the r278 disc faces on the gemma
# MX legs, the P-C2/P-D/P-H2/P-H4 marker set, the lmc lane's r249
# G-set, the r253 read_text law, the gemma skin law on every gemma
# boot). Leg semantics otherwise unchanged from r280 (qwen absolute,
# gemma comparative vs same-image g0 native control; r170b churn
# amendment + r283 attractor-class amendment carried). trap restores
# W14.
# Launch (ship + launch in SEPARATE ssh calls, md5-verified ship):
#   ARC_RIG=root@<rig> tools/ar/r301_ship_cert32.sh
#   ssh rig: nohup setsid bash /root/build/r301/r301_cert32_gate.sh \
#     39302ee15879b9b2a3c9ab860a22277f82cb751f \
#     > /root/build/p649/cert32_r301/logs/launch.log 2>&1 &
# Rig address from the caller's environment (law 8: never in-tree).

set -uo pipefail
R=/root/build
P=${P649_BANK:-$R/p649/cert32_r301}
IMG=${IMG:-vllm-arc:v0.30.0-b70-cert32}
CNAME=arc-c32
FORK_SHA=${1:?usage: r301_cert32_gate.sh <FORK_SHA> [legs...]}
shift || true
GATE_FAIL=0
mkdir -p "$P"
# the content commit the candidate image MUST carry (the r300 build, the
# PR #260 squash = the r299 override landing), the base commit it
# inherits (cert31 -- refused as THIS gate's sha: the base image's
# content predates the override) and the bank commit (refused: the bank
# is evidence, not the landing)
WANT_SHA=39302ee15879b9b2a3c9ab860a22277f82cb751f
BASE_SHA=e6d87de957b6d6c0eb8d942123b7ac6da619a308
BANK_SHA=9534a26d
ENGINE_MD5=59ceed4965d156f36bca5ab65d28cc90
NATIVE_MD5=81e427590e7ad3482e46bdc25f4a62b2
TRITON_MD5=d02d703edff96f79a4671b0e639bb5c5
FP8CONT_MD5=44f81664be1a5b18ce396c67498ab0bc
PLATFORM_MD5=c92d5dc2d8212f29342364b9b6120604
CW_MD5=ee5ba2eec6d9ca96daffcb92403eee8a
DISC_MD5=272d497887770215cf32e429c0651593
[ "$FORK_SHA" = "$WANT_SHA" ] \
  || { echo "R301_FORK_SHA_REFUSED ($FORK_SHA != the r300 content commit $WANT_SHA)"; exit 1; }
echo "R301_GATE_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG fork_sha=$FORK_SHA bank=$P legs=[${*:-full battery}]"

# ---- kernel health (r264): the crash class of the first cert29 image has a
# kernel signature -- "Engine reset: engine_class=ccs" on both cards + a
# devcoredump, 13-18 s before any python surface. Per leg: every dmesg
# line at/after the leg's kernel mark (uptime seconds) matching the
# fault patterns is banked and MUST number zero. ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {  # $1 = bank dir $2 = kernel mark $3 = label
  local T0=$2 N=""
  dmesg 2>/dev/null | awk -v t0="$T0" \
    '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
    | grep -E 'Engine reset|exec queue reset|devcoredump|GPU HANG|[Dd]evice lost' \
    > "$1/kernel_faults.txt" || true
  N=$(wc -l < "$1/kernel_faults.txt")
  echo "kernel_fault_lines=$N" >> "$1/markers.txt" 2>/dev/null || true
  echo "KERNEL_HEALTH[$3]: $([ "$N" = "0" ] && echo OK || echo FAIL) fault_lines=$N (dmesg since uptime ${T0}s)"
  if [ "$N" != "0" ]; then
    GATE_FAIL=$((GATE_FAIL+1))
    head -6 "$1/kernel_faults.txt" | cut -c1-160
  fi
}
GATE_K0=$(kmark)

# ---- pre-refuses: no second arc leg, serve-script byte pin, probes ----
if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
  echo "R255_BUSY (arc leg in flight)"; exit 2
fi
GOTSS=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d" " -f1)
case "$GOTSS" in
  56b913da04b787ee4a3de87991bf0e6c) ;;
  *) echo "R301_SERVE_SCRIPT_STALE ($GOTSS -- need the r299 build: the ARC_FP8_CONT passthrough hook the fpc cell rides; ship r299)"; exit 1 ;;
esac
for f in $R/p139_conc.py $R/r113_battery.py $R/p618/p618_longprobe.py \
         $R/p647/arc_garbage_probe.py; do
  [ -f "$f" ] || { echo "R255_NO_PROBE $f (ship it first)"; exit 1; }
done
# the disc: shipped by r280_ship.sh, byte-pinned (the r278 leg's own tool)
[ -f $R/p280/p274_mkg_disc.py ] \
  || { echo "R301_NO_DISC $R/p280/p274_mkg_disc.py (run r280_ship.sh)"; exit 1; }
GOTD=$(md5sum $R/p280/p274_mkg_disc.py | cut -d" " -f1)
[ "$GOTD" = "$DISC_MD5" ] \
  || { echo "R301_DISC_MD5_MISMATCH ($GOTD != $DISC_MD5)"; exit 1; }
# the codeword face (r301): the r299 probe, byte-pinned -- the fpc
# cell's corruption face (BOTH override data paths)
[ -f $R/r299/r299_codeword.py ] \
  || { echo "R301_NO_CODEWORD $R/r299/r299_codeword.py (ship it -- tools/ar/r299_ship.sh)"; exit 1; }
GOTC=$(md5sum $R/r299/r299_codeword.py | cut -d" " -f1)
[ "$GOTC" = "$CW_MD5" ] \
  || { echo "R301_CODEWORD_MD5_MISMATCH ($GOTC != $CW_MD5)"; exit 1; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "R255_NO_IMAGE $IMG"; exit 1; }

# ---- image-content markers: refuse a stale cert31 image ----
IMG_OK=$(docker run --rm -i --entrypoint /opt/venv/bin/python "$IMG" - <<'PYEOF' 2>/dev/null
import inspect, pathlib
from vllm_gaudi.xpu.patches.mx_kv import engine
from vllm_gaudi.xpu.patches.mx_kv import native_decode as n
from vllm_gaudi.xpu.patches.mx_kv import triton_mx_decode as t
from vllm_gaudi.xpu.patches import lmc_mx_boot_gate as g
from vllm_xpu_kernels.mx_attn_interface import mx_paged_decode
tsrc = open(t.__file__).read()
esrc = inspect.getsource(engine)
nsrc = inspect.getsource(n)
gsrc = inspect.getsource(g)
# read_text, never import: the adapter path is resolution-ordered (r253)
psrc = pathlib.Path(engine.__file__).parent.parent.parent.joinpath('platform.py').read_text()
vsrc = pathlib.Path(g.__file__).parent.parent.parent.joinpath('envs.py').read_text()
atxt = pathlib.Path(n.__file__).parent.parent.joinpath('lmcint', 'vllm_v1_adapter.py').read_text()
# r301: the cert32 delta files, read_text (never import -- the r253 law)
fsrc = pathlib.Path(engine.__file__).parent.parent.joinpath('fp8_cont.py').read_text()
ok = "tl.maximum(1, n_tiles)" in tsrc          # v3 s_eff 1-tile floor
ok = ok and "query.float()" not in esrc        # native-q decode path (inherited)
ok = ok and "_split_verify_decode" in esrc     # batched MTP-verify decode
ok = ok and "_mx_decode_split_rows" in tsrc    # v4 verify-row kernel
ok = ok and "_mx_decode_split_dot" in tsrc     # v5 XMX tl.dot kernel
ok = ok and "_V5_DEFAULT" in esrc              # v5 default flip
ok = ok and engine._V5_DEFAULT == ("mxfp8", "mxk8v4")
ok = ok and "ARC_MXKV_VERIFY_DECODER" in esrc  # verify-decoder override env
ok = ok and "mx_decode_rows_dot" in esrc       # v5 dispatch
ok = ok and "_f16_scale" in tsrc and "_e2m1_byte" in tsrc  # K2/K3 helpers
ok = ok and 'ARC_MXKV_K2", "1") != "0"' in tsrc           # K2 default-on
ok = ok and 'ARC_MXKV_K3", "1") != "0"' in tsrc           # K3 default-on
ok = ok and 'ARC_MXKV_V5_TFLOOR", "2") or 2' in tsrc      # r195 tf2 default
ok = ok and "_V5_G_MIN" in esrc and engine._V5_G_MIN == 8  # G-adaptive knee
ok = ok and "_mx_decode_split_dot2" in tsrc               # v7 research kernel
ok = ok and 'ARC_MXKV_V7", "0") == "1"' in tsrc           # v7 dormant
# native line (cert26+, inherited)
ok = ok and "from .native_decode import mx_decode_native" in esrc
ok = ok and 'os.environ.get("ARC_MXKV_NATIVE", "") == "1"' in esrc
ok = ok and engine._NATIVE_MINLEN == {"mxfp8": (16384, 16384),
                                      "mxfp4": (12288, 8192),
                                      "mxk8v4": (8192, 8192)}
ok = ok and "ARC_MXKV_NSPLIT" in nsrc         # split-depth instrument retained
ok = ok and "MXKV native call fmt=" in nsrc    # capture telemetry
ok = ok and callable(n.mx_decode_native) and callable(mx_paged_decode)
ok = ok and 'os.environ.get("ARC_MXKV_AB", "") == "1"' in esrc  # r224a AB
ok = ok and "ARC_MXKV_AB_MINSL" in esrc
# P-C2 window plumbing (cert29 delta, inherited)
ok = ok and "flash_attn_varlen_func as _fa_varlen" in esrc  # window shim
ok = ok and "_HAS_FA_VARLEN" in esrc                        # shim posture flag
ok = ok and "requires the native decode lane" in esrc       # boot-loud refusal (SURVIVES r278: the init gate still arms)
ok = ok and "sliding_window: int | None = None" in nsrc      # window param
ok = ok and "_tkey = (fmt, n_rows, _max_sk, int(bt_rows.shape[1]), _w)" in nsrc
# P-D gate + knob (cert29 delta)
ok = ok and '("vllm.distributed.kv_transfer.kv_connector.factory", "lmc_mx_boot_gate")' in psrc
ok = ok and "VLLM_ARC_LMC_MX_GATE: bool = True" in vsrc
# P-H2 packed-row fix + P-H4 posture-aware gate (cert29 delta)
ok = ok and "def _interop_live" in gsrc
ok = ok and "gate=interop-live" in gsrc
ok = ok and "gate=bypassed" in gsrc
ok = ok and "ARC_LMC_MX_REFUSED" in gsrc
ok = ok and 'ARC_LMC_MX_INTEROP = "packed-row/r249"' in atxt
ok = ok and "hidden_dim_size = _tq_hidden if _packed else num_kv_head * head_size" in atxt
ok = ok and callable(g._install)
# build34 wheel pins: page-128 admission + fa2 stub + unrelinked mqa
import hashlib, vllm_xpu_kernels
vp = pathlib.Path(vllm_xpu_kernels.__file__).parent
ok = ok and hashlib.md5((vp / "libattn_kernels_xe_2.so").read_bytes()).hexdigest() == "c20ca75550f29513a0f73b70ebb1243a"
ok = ok and hashlib.md5((vp / "_vllm_fa2_C.abi3.so").read_bytes()).hexdigest() == "046e915ebce0eb33a37832377f8c2aed"
sos = sorted(vp.rglob("libmqa_logits*.so"))
ok = ok and bool(sos) and hashlib.md5(sos[0].read_bytes()).hexdigest() == "190e261edc79b3b497d8d8e801e65757"
# r262 stride fix (inherited): the bridge guard + the materialization +
# its one-line-per-class log + the engine call-site contract comment
ok = ok and "if not bt_rows.is_contiguous():" in nsrc          # the guard
ok = ok and "bt_rows = bt_rows.contiguous()" in nsrc           # the materialization
ok = ok and "MXKV native bt materialized: rows=%d bt_width=%d stride0=%d " in nsrc
ok = ok and "r262 stride law (2026-11-27): this expand VIEW has stride" in esrc
# r269 decode page fix (cert30 delta, inherited): all three entry
# points take block_size None and resolve the cache's OWN page
ok = ok and tsrc.count("block_size: int | None = None") == 3
ok = ok and tsrc.count("block_size = cache.shape[1]") == 3
# r278 window surface + reroute (THE cert31 delta): the census the r279
# build asserted in-image -- the Triton base owns the window (solo/v2/
# v3 kernels only; the rows/dot verify kernels stay windowless) and the
# engine's windowed hot paths ride it; exactly ONE native call site
# remains = the verify/split decoder (spec-off on gemma, windowless on
# qwen)
ok = ok and tsrc.count("WINDOW: tl.constexpr") == 3
ok = ok and tsrc.count("tl.maximum(split_start, seq_len - WINDOW)") == 2
ok = ok and tsrc.count("_start = tl.maximum(seq_len - WINDOW, 0)") == 1
ok = ok and tsrc.count("window: int = 0,") == 2
ok = ok and tsrc.count("int(sliding_window or 0)") == 2
ok = ok and esrc.count("sliding_window=self.sliding_window") == 3
ok = ok and esrc.count("out = mx_decode_native(") == 1
# the INSTALLED bytes == the r279 content commit's blobs (what the
# r279 build asserted; byte-identical to the rig-validated r278 overlay)
emd5 = hashlib.md5(pathlib.Path(engine.__file__).read_bytes()).hexdigest()
nmd5 = hashlib.md5(pathlib.Path(n.__file__).read_bytes()).hexdigest()
tmd5 = hashlib.md5(pathlib.Path(t.__file__).read_bytes()).hexdigest()
ok = ok and emd5 == "59ceed4965d156f36bca5ab65d28cc90"        # engine.py blob @ e6d87de9 (the r278 fix)
ok = ok and nmd5 == "81e427590e7ad3482e46bdc25f4a62b2"        # native_decode.py blob (inherited @ 4dd3a1b9)
ok = ok and tmd5 == "d02d703edff96f79a4671b0e639bb5c5"        # triton_mx_decode.py blob @ e6d87de9
# r299 fp8 continuation override (THE cert32 delta): the census the
# r300 build asserted in-image -- read_text forms, occurrence-verified
ok = ok and fsrc.count('_descale') == 6                       # the rank-safe descale helper + call sites
ok = ok and fsrc.count('vllm.platforms.arc') == 2             # the logger-tree law (code + comment)
ok = ok and fsrc.count('init_logger(') == 2                  # logger init + the house-convention comment
ok = ok and fsrc.count('fa_version=2') == 2                  # the r298 byte-exact flash form
ok = ok and fsrc.count('cached_len == 0') == 2                # the first-chunk fast path
ok = ok and fsrc.count('Fp8ContAttentionBackend') == 1        # the backend class
ok = ok and fsrc.count('xpu_ops.flash_attn_varlen_func') == 1 # the one dense-varlen call
ok = ok and psrc.count('_FP8_CONT_DTYPES') == 2              # dtype tuple + routing gate
ok = ok and psrc.count('_FP8_CONT_BACKEND_PATH') == 2         # the backend path string
ok = ok and psrc.count('ARC_FP8_CONT') == 3                  # the opt-in env gate
# the INSTALLED bytes == the r300 content commit's blobs (what the
# r300 build asserted; byte-identical to the rig-validated r299 overlay)
fmd5 = hashlib.md5(pathlib.Path(engine.__file__).parent.parent.joinpath('fp8_cont.py').read_bytes()).hexdigest()
pmd5 = hashlib.md5(pathlib.Path(engine.__file__).parent.parent.parent.joinpath('platform.py').read_bytes()).hexdigest()
ok = ok and fmd5 == "44f81664be1a5b18ce396c67498ab0bc"        # fp8_cont.py blob @ 39302ee1 (the r299 override)
ok = ok and pmd5 == "c92d5dc2d8212f29342364b9b6120604"        # platform.py blob @ 39302ee1 (the routing hunks)
print("IMG_FP8CONT_MD5", fmd5, "IMG_PLATFORM_MD5", pmd5)
print("IMG_ENGINE_MD5", emd5, "IMG_NATIVE_MD5", nmd5, "IMG_TRITON_MD5", tmd5)
print("IMG_CONTENT_OK" if ok else "IMG_CONTENT_STALE")
PYEOF
) || IMG_OK=""
# vllm's import-time plugin logger writes INFO lines to STDOUT (a stdout
# handler is installed at import), so the capture is multi-line -- match
# the verdict by grep, never by string equality (r161 maiden-run lesson).
echo "$IMG_OK" | grep -q "IMG_CONTENT_OK" \
  || { echo "R301_STALE_IMAGE (missing cert32 content line) IMG=$IMG"; exit 1; }
echo "$IMG_OK" | grep -E "^IMG_(ENGINE|NATIVE|TRITON)_MD5" || echo "IMG_MD5_LINES_MISSING (pre-r300 image?)"
echo "R255_IMAGE_CONTENT_OK $IMG"
# manifest provenance refuse: fork_sha must be the cert32 content commit
MF_SHA=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert32_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null) || MF_SHA=""
echo "$MF_SHA" | grep -q "cert32_fork_sha=$FORK_SHA" \
  || { echo "R301_FORK_SHA_MISMATCH ($MF_SHA vs $FORK_SHA)"; exit 1; }
echo "R301_FORK_SHA_OK $MF_SHA"
# the inherited base must be cert31 built on the r279 content commit
# (both lineage lines from the base manifest survive the r300 append)
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert31_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "cert31_fork_sha=$BASE_SHA" \
  || { echo "R301_BASE_MANIFEST_STALE (no cert31_fork_sha=$BASE_SHA lineage line)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "cert32_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "cert32_built_by=r300" \
  || { echo "R301_NOT_THE_R300_BUILD (no cert32_built_by=r300 manifest line)"; exit 1; }
echo "R301_BASE_MANIFEST_OK (cert31 @ e6d87de9 lineage, r300 build)"

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  # r264 (stale-baton law, r262): the clean recipe -- restart, delete the
  # lock-only JIT build dirs, GPU-free wait, serve, health + ONE REAL
  # generation (health alone is existence-only). The script refuses by
  # itself if an arc container is live; it blocks until healthy or FAIL.
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r301.log 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    $R/logs/w14_restore_r301.log || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$R/logs/w14_restore_r301.log"
}
trap w14_restore EXIT

verify_removed() {
  local i=0
  while [ $i -lt 15 ]; do
    [ -z "$(docker ps -a --filter name=^/"$CNAME"$ -q)" ] && return 0
    sleep 2; i=$((i + 1))
  done
  echo "GATE_FAIL_STALE_CONTAINER $CNAME"; return 1
}

gcount() {
  local c
  c=$(docker exec $CNAME grep -c "$1" /root/serve_full.log 2>/dev/null)
  echo "${c:-0}" | head -1
}

boot_wait() {
  local i=0 ok="" SEEN=0 ABSENT=0
  while [ $i -lt 210 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && { ok=1; break; }
    if ! docker inspect $CNAME >/dev/null 2>&1; then
      ABSENT=$((ABSENT+1)); [ "$ABSENT" -gt 5 ] && { echo "[$1] CONTAINER_ABSENT poll=$i"; break; }
    else ABSENT=0; fi
    if docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then SEEN=1; else
      local tb; tb=$(gcount "Traceback (most recent call last)")
      [ "${tb:-0}" -gt 0 ] && { echo "[$1] TRACEBACK poll=$i"; break; }
      [ "$SEEN" = 1 ] && [ $i -gt 12 ] && { echo "[$1] ENGINE_DEAD poll=$i"; break; }
    fi
    i=$((i + 1)); sleep 10
  done
  [ "$ok" = "1" ]
}

garble_check() {  # $1 = longprobe out file $2 = gate(1|0, default 1) --
  # r98 law: grep -F (r84-era BRE escapes never matched; do not
  # reintroduce). Gemma legs pass 0: bank-only (the gemma baseline
  # trips REP-LOOP on native KV -- r164 g0 evidence 2026-11-12; the
  # gemma verdict is comparative, see gemma_compare).
  local lines empty errs GATE=${2:-1}
  lines=$(grep -cE "^\[(essay|code|multi|simple)\]" "$1" || true)
  empty=$(( $(grep -cF "garble={'cold': [], 'rehit': [], 'rehit2': []}" "$1" || true)
          + $(grep -cF "garble={'r1': [], 'r2': []}" "$1" || true) ))
  errs=$(grep -cE "^\[(essay|code|multi|simple)\] ERROR" "$1" || true)
  echo "GARBLE: class_lines=$lines empty_garble=$empty probe_errors=$errs (gated=$GATE) in $(basename "$1")"
  # r264b: TWO gates hold on every leg, the bank-only ones included --
  # ride completion (a class line per class: a ride that raises prints
  # "[<class>] ERROR <...>" and drops the class -- the first cert29
  # image's m8g/m4g/mkg banks show "[multi] ERROR <HTTPError 500 ...>")
  # and zero probe errors (HTTP 500 / timeout / empty body of any class)
  [ "${lines:-0}" -ge 4 ] || { echo "RIDE-COMPLETION: FAIL ($1 class_lines=$lines of 4)"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${errs:-0}" = 0 ] || { echo "PROBE-ERROR: FAIL ($1 probe_errors=$errs)"; GATE_FAIL=$((GATE_FAIL+1)); }
  if [ "$GATE" = 1 ]; then
    { [ "$lines" -ge 4 ] && [ "$lines" = "$empty" ]; } || { echo "ZERO-GARBLE: FAIL ($1)"; GATE_FAIL=$((GATE_FAIL+1)); }
  fi
}

longreturn_summary() {  # $1 = tag $2 = leg dir $3 = gate(1|0, default 1)
  # -- r99 law: probe writes its jsons to CWD; summary MUST run from the
  # leg dir. Gemma legs pass 0: bank-only (the native g0 baseline trips
  # REP-LOOP + finish=length -- r164 evidence 2026-11-12; the gemma
  # verdict is comparative, see gemma_compare).
  # r304 t1-garble disposition amendment (evidence results/2026-12-01-
  # p649-r303-t1census, classification banked PR #262): a t1_garble
  # REP-LOOP flag on the code class of a qwen fp8-KV-family lane is
  # KNOWN-CLASS -- a coherent-enumeration trip of the deliberately
  # repetitive code prompt at temperature 1.0 (73 template-identical
  # helper_N functions -> stride/slice/multiplier summary lines
  # repeating 25-char windows >= 4x), a per-boot sampling lottery
  # with the cert6-era pre-override precedent on the DEFAULT lane
  # (results/2026-11-03-p618b-repro: diag-fp8 + fp8v3 code t1s both
  # flagged; the same note banks the class boundary -- code/multi
  # cold outputs differ across boots while essay/simple are
  # boot-stable, so the flagged draw's bytes are not cross-boot
  # reproducible; within-boot identities always hold) -- and is
  # dispositioned informational, NOT a failed check, when EVERY
  # condition holds: (a) the same class's T0 face is fully clean (all
  # cold/rehit/rehit2 garble empty, single cross-cycle hash, natural
  # stop finishes) and t1_seed_identical holds; (b) the t1 flag set
  # is exactly REP-LOOP on exactly the code class (any JUNK/BLEED/
  # EMPTY or any second class stays a failed check); (c) the leg's
  # corruption-objective faces are green in THIS bank (qwen fp8-KV
  # family leg env, tracebacks=0, garbage 15/15, LP_NAN 0, empty
  # kernel_faults); (d) the r303 census bank (R303_BANK, default
  # /root/build/p649/r303_t1census) carries the evidence: both
  # postures' 12-draw base rates with the flagged lane NOT elevated
  # vs the default lane, and every flagged default-lane draw present
  # with the coherent-enumeration trip-shape (natural length band
  # 1k-3.5k chars, window count 4-9 -- the degenerate-attractor
  # regime is overlong at 4.6k+ chars with runaway counts). Any
  # missing condition leaves the flag a failed check -- fail-loud,
  # never a silent pass, and the REFUSED line prints the failed
  # condition reasons. T0-path garble flags RED unconditionally,
  # unchanged; the per-class print lines + the FAIL line form stay
  # byte-identical (the replay oracle).
  local GATE=${3:-1}
  ( cd "$2" && python3 - "$1" > longreturn_summary.txt 2>&1 << 'PYEOF' || true
import json, os, re, sys
tag = sys.argv[1]
def load(fn):
    with open(fn) as f:
        return json.load(f)
full = load(f"longprobe_{tag}_full.json")
rehits = [load(f"longprobe_{tag}r{c}_rehit.json") for c in (1, 2, 3)
          if os.path.exists(f"longprobe_{tag}r{c}_rehit.json")]
fail = []
t1_miss = []
disp = []

def leg_faces_ok():  # condition (c): the leg's corruption-objective faces
    try:
        env = open("leg_env.txt").read()
        if ("ARC_MODEL=/models/qwen3.8-27b-fp8" not in env
                or "ARC_FP8=1" not in env):
            return False, "not the qwen fp8-KV family lane"
        if "tracebacks=0" not in open("markers.txt").read():
            return False, "tracebacks in markers"
        if "GARBAGE_SUITE_PASS (probes=15 fails=0)" not in open("garbage.out").read():
            return False, "garbage suite not 15/15"
        if re.search(r"LP_NAN [1-9]", open("probe.out").read()):
            return False, "LP_NAN nonzero"
        if open("kernel_faults.txt").read().strip():
            return False, "kernel faults banked"
    except OSError as e:
        return False, f"leg face unreadable ({e})"
    return True, "leg corruption-objective faces green"

def census_ok():  # condition (d): the r303 census evidence
    bank = os.environ.get("R303_BANK", "/root/build/p649/r303_t1census")
    try:
        fp = load(os.path.join(bank, "fpc", "census_fpc.json"))["base_rate"]
        ct = load(os.path.join(bank, "ctrl", "census_ctrl.json"))["base_rate"]
    except (OSError, KeyError, json.JSONDecodeError):
        return False, f"census bank missing at {bank}"
    if fp.get("n") != 12 or ct.get("n") != 12:
        return False, "census base rates not the 12-draw form"
    hf, hc = fp.get("reploop_hits", 99), ct.get("reploop_hits", -1)
    if hf > hc:
        return False, f"base rate elevated (fpc {hf}/12 vs ctrl {hc}/12)"
    for seed in ct.get("reploop_seeds", []):
        p = os.path.join(bank, "ctrl", f"t1s{seed}.raw")
        try:
            t = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            return False, f"ctrl flagged draw missing (seed {seed})"
        if not 1000 < len(t) < 3500:
            return False, (f"ctrl flagged draw outside the natural band "
                           f"(seed {seed}, {len(t)} ch)")
        wins = {}
        for off in range(0, max(0, len(t) - 25), 5):
            w = t[off:off + 25]
            wins[w] = wins.get(w, 0) + 1
        mx = max(wins.values()) if wins else 0
        if not 4 <= mx <= 9:
            return False, (f"ctrl flagged draw not the enumeration trip-shape "
                           f"(seed {seed}, max={mx})")
    return True, (f"r303 census: base rate fpc {hf}/12 <= ctrl {hc}/12 "
                  f"(not elevated); {len(ct.get('reploop_seeds', []))} ctrl "
                  "flagged draws, coherent-enumeration trip-shape")

for cls in ["essay", "code", "multi", "simple"]:
    v = full.get(cls, {})
    hashes = set(v.get("hashes", []))
    cold_vals = list(v.get("garble", {}).values())
    rehit_vals = []
    for r in rehits:
        rv = r.get(cls, {})
        hashes |= set(rv.get("hashes", []))
        rehit_vals += list(rv.get("garble", {}).values())
    t1_raw = list(v.get("t1_garble") or [])
    # the r301 as-run flat form, byte-exact: the t1 flags ride as ONE
    # nested list element between the cold and rehit entries
    garble_all = cold_vals + [t1_raw] + rehit_vals
    flat = [g for g in garble_all if g]
    t0_flagged = [g for g in cold_vals + rehit_vals if g]
    if len(hashes) != 1:
        fail.append(f"{cls}: cross-cycle hash drift {sorted(hashes)}")
    if t0_flagged:
        fail.append(f"{cls}: garble flags {flat}")  # T0 path: unconditional
    elif flat:  # t1-only flags: the r304 disposition question
        t0_clean = (len(hashes) == 1
                    and all(fin == "stop" for fin in v.get("finish", []))
                    and v.get("t1_seed_identical"))
        lf_ok, lf_why = leg_faces_ok()
        cs_ok, cs_why = census_ok()
        reasons = []
        if cls != "code":
            reasons.append("not the code class")
        if flat != [["REP-LOOP"]]:
            reasons.append(f"flag set {flat}")
        if not t0_clean:
            reasons.append("T0 face not clean")
        if not lf_ok:
            reasons.append(lf_why)
        if not cs_ok:
            reasons.append(cs_why)
        if reasons:
            print(f"[{cls}] T1_GARBLE_DISPOSITION: REFUSED ({'; '.join(reasons)})")
            fail.append(f"{cls}: garble flags {flat}")  # missing condition: the RED stands
        else:
            disp.append(f"[{cls}] T1_GARBLE_DISPOSITION: KNOWN-CLASS "
                        f"({cs_why}; {lf_why}) -- informational, "
                        "not a failed check")
    if any(fin != "stop" for fin in v.get("finish", [])):
        fail.append(f"{cls}: truncation finish={v.get('finish')}")
    if not v.get("t1_seed_identical"):
        t1_miss.append(cls)
    print(f"[{cls}] hashes={sorted(hashes)} finish={v.get('finish')} "
          f"chars={v.get('chars')} t1_seed_identical={v.get('t1_seed_identical')} "
          f"garble_empty={not flat}")
for d in disp:
    print(d)
print("LONGRETURN:", "PASS" if not fail else "FAIL " + "; ".join(fail))
print("T1_SEED:", "PASS" if not t1_miss else "MISS " + ",".join(t1_miss))
PYEOF
  )
  if [ "$GATE" = 1 ]; then
    grep -q "LONGRETURN: PASS" "$2/longreturn_summary.txt" || GATE_FAIL=$((GATE_FAIL+1))
    grep -q "T1_SEED: PASS" "$2/longreturn_summary.txt" || GATE_FAIL=$((GATE_FAIL+1))
  fi
  cat "$2/longreturn_summary.txt"
}

gemma_compare() {  # comparative corruption verdict for the gemma legs vs
  # the same-image native g0 leg (reploop-classifier-baseline law; r164
  # disposition 2026-11-12: gemma4-31b think-spam degeneration -- universal
  # cross-class attractor + P1 newline-spam -- is BASELINE on native fp8
  # KV, so the MX gemma legs gate on NO-NEW-MODES + no window
  # amplification, never vs CLEAN). r170b amendment carried: churn into
  # g0's own class set is KNOWN-CLASS churn, banked for review.
  # r283 attractor-class amendment (evidence results/2026-11-29-p647-
  # r281-ramble, classification banked PR #223): a NEW REP-LOOP mode on
  # a degenerate all-finish=length ride is ATTRACTOR-CLASS -- the same
  # conversational-echo degeneration the native baseline itself runs
  # on the same ride, differing only in cycle period/grid-stability --
  # and is dispositioned informational, NOT a failed check, when every
  # condition holds: (a) the lane's corruption-objective faces are green
  # in THIS bank (disc red=0 + all cells ok + lp_nan=0, longprobe t0 +
  # t1_seed identical on the class); (b) the r281 census bank carries
  # the pinned-bytes capture for the lane's flagged-class hash AND for
  # g0's same-class hash, both deterministic, both with an EMPTY
  # reasoning channel (content-channel loop, not think-spam); (c) both
  # raw rides run the conversational-echo attractor (>= 10 hallucinated
  # <start_of_turn>user turns each) and the baseline flags REP-LOOP on
  # its own classes (the attractor is native). Any missing condition
  # leaves the flag a failed check -- fail-loud, never a silent pass.
  local R281_BANK=${R281_BANK:-/root/build/p647/r281_ramble}
  python3 - "$P" "$R281_BANK" > "$P/gemma_compare.txt" 2>&1 << 'PYEOF' || true
import json, sys
from pathlib import Path
bank = Path(sys.argv[1])
r281 = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/root/build/p647/r281_ramble")
CLASSES = ("essay", "code", "multi", "simple")
def load_full(leg):
    d = bank / leg
    cands = sorted(d.glob("longprobe_*_full.json")) if d.is_dir() else []
    if not cands:
        return None
    with open(cands[0]) as f:
        return json.load(f)
def flags_of(doc):
    out = {}
    for cls in CLASSES:
        v = doc.get(cls, {}) if doc else {}
        fl = set()
        for g in list(v.get("garble", {}).values()) + [v.get("t1_garble", [])]:
            fl |= set(g or [])
        out[cls] = fl
    return out
def topwin_n(doc):
    out = {}
    for cls in CLASSES:
        v = doc.get(cls, {}) if doc else {}
        n = 0
        ws = v.get("win_stats") or {}
        for ph in (ws.values() if isinstance(ws, dict) else []):
            for w in (ph.get("top_windows") or [])[:1]:
                n = max(n, int(w.get("n", 0)))
        out[cls] = n
    return out
def objective_green(leg, cls, doc):
    # (a) the lane's corruption-objective faces in THIS battery bank.
    try:
        disc = json.load(open(bank / leg / "disc.json"))
        if disc.get("n_red") != 0:
            return False
        for c in disc.get("cells", []):
            if not c.get("ok") or c.get("lp_nan"):
                return False
    except Exception:
        return False
    v = doc.get(cls, {}) if doc else {}
    return bool(v.get("t0_identical")) and bool(v.get("t1_seed_identical"))
def r281_ride(tag, sha):
    # (b) the census-bank capture for a given lane+class hash; None when
    # the bank carries no pinned deterministic capture for that hash.
    try:
        j = json.load(open(r281 / tag / f"{tag}.json"))
    except Exception:
        return None
    if j.get("sha") != sha or not j.get("deterministic"):
        return None
    if j.get("census_reason", {}).get("max_count", 0) != 0:
        return None  # think-spam shape -- NOT attractor-class evidence
    try:
        raw = (r281 / tag / f"{tag}.raw").read_text(encoding="utf-8")
    except Exception:
        return None
    if raw.count("<start_of_turn>user") < 10:
        return None  # no conversational-echo attractor on this ride
    return j
def attractor_class(leg, cls, doc, g0doc, g0fl):
    # the r283 rule: every condition (a)(b)(c) or the flag stands.
    if not objective_green(leg, cls, doc):
        return False
    v = doc.get(cls, {}) if doc else {}
    if not all(f == "length" for f in (v.get("finish") or [])):
        return False  # not a degenerate finish=length ride
    hs = v.get("hashes") or []
    g0hs = (g0doc.get(cls, {}) or {}).get("hashes") or []
    if not hs or not g0hs:
        return False
    if r281_ride(leg, hs[0]) is None or r281_ride("g0", g0hs[0]) is None:
        return False  # (b) both captures pinned + deterministic + content-channel
    if not any("REP-LOOP" in g0fl.get(c, set()) for c in CLASSES if c != cls):
        return False  # (c) the attractor is native to the baseline
    return True
g0 = load_full("g0")
if g0 is None:
    print("GEMMA_COMPARE: FAIL (no g0 baseline longprobe banked)")
    sys.exit(0)
g0f, g0n = flags_of(g0), topwin_n(g0)
print(f"[g0] baseline flags={ {c: sorted(g0f[c]) for c in CLASSES} } "
      f"topwin={g0n} (native LONGRETURN fails these same classes)")
fails = []
attractors = []
churn_notes = []
for leg in ("m8g", "m4g", "mkg"):
    doc = load_full(leg)
    if doc is None:
        print(f"[{leg}] no longprobe banked (skipped)")
        continue
    lf, ln = flags_of(doc), topwin_n(doc)
    for cls in CLASSES:
        new = lf[cls] - g0f[cls]
        if new and new == {"REP-LOOP"} and attractor_class(leg, cls, doc, g0, g0f):
            attractors.append(f"{leg}/{cls}: NEW flag modes {sorted(new)} -> "
                              f"ATTRACTOR-CLASS (r281 census evidence, "
                              f"objective faces green; informational)")
        elif new:
            fails.append(f"{leg}/{cls}: NEW flag modes {sorted(new)} (g0 {sorted(g0f[cls])})")
        if ln[cls] > max(2 * max(g0n[cls], 1), 8):
            fails.append(f"{leg}/{cls}: window amplification leg={ln[cls]} vs g0={g0n[cls]}")
        hashes = sorted(set(doc.get(cls, {}).get("hashes", [])))
        if len(hashes) > 1:
            churn_notes.append(f"{leg}/{cls}: KNOWN-CLASS churn {hashes}")
    print(f"[{leg}] flags={ {c: sorted(lf[c]) for c in CLASSES} } "
          f"topwin={ln} (g0 topwin={g0n})")
for note in churn_notes:
    print(f"[churn] {note}")
for note in attractors:
    print(f"[attractor] {note}")
print("GEMMA_COMPARE:", "PASS (no new modes / no amplification; "
      "known-class churn banked for review; attractor-class "
      "dispositions informational)"
      if not fails else "FAIL " + "; ".join(fails))
PYEOF
  cat "$P/gemma_compare.txt"
  grep -q "GEMMA_COMPARE: PASS" "$P/gemma_compare.txt" \
    || { echo "GEMMA_COMPARE: FAIL (MX lane worse than native baseline)"; GATE_FAIL=$((GATE_FAIL+1)); }
}

churn() {  # $1 = seed base $2 = served model -- r105 churn with the model
  # parameterized (gemma legs need their own name). Out banks per-leg
  # (${CD}/churn_$base.out, CD dynamic-scoped from run_leg) -- r159 wrote
  # to the bank root and each leg clobbered the previous leg's evidence.
  local base=$1 mdl=$2
  python3 > "${CD:-$P}/churn_$base.out" 2>&1 << PYEOF || true
import json, threading, time, urllib.request
def one(i, out):
    body = {"model": "$mdl", "stream": False, "temperature": 0.0,
            "max_tokens": 256, "seed": $base + i,
            "messages": [{"role": "user", "content":
                f"Essay {i}: explain cache coherence in distributed systems, 200 words."}]}
    t0 = time.perf_counter()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}), timeout=600))
    out.append((time.perf_counter() - t0, r["usage"]["completion_tokens"]))
res = []
ts = [threading.Thread(target=one, args=(i, res)) for i in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
print("CHURN 4x256 done:", [f"{d:.1f}s/{n}tok" for d, n in res])
PYEOF
  tail -1 "${CD:-$P}/churn_$base.out"
}

text_battery() {  # $1 = leg dir $2 = served model $3 = endpoint
  # (completions|chat) -- the r149 3-prompt temp-0 battery (trace25-28
  # validated set); p1 MUST contain Paris. Gemma is chat-only: the raw
  # /v1/completions endpoint has document-continuation semantics there
  # (m8g run: prompt-echo + further questions, dtype-INDEPENDENT -- an
  # endpoint artifact, not KV corruption), so gemma legs use the chat
  # endpoint with the message content identical. $4 = mode (abs|gemma,
  # default abs): gemma's baseline degenerates into think-spam even on
  # NATIVE fp8 KV (r164 g0 disposition 2026-11-12 -- the native control
  # fails P1_PARIS), so gemma mode gates response SHAPE only (3x
  # PROMPT_OK with non-empty text, no traceback); content quality is
  # the comparative gemma_compare verdict.
  # r271 (r268c law): every request rides logprobs (chat: logprobs=true
  # + top_logprobs=1; completions: logprobs=1 -- the p266 matrix probe's
  # validated forms) and the battery gates LP_NAN == 0 + LP_N >= 1 per
  # prompt. The gemma corruption class read WRONG KV addresses: the
  # engine surfaced nan logprobs -> the API 400s the request (the
  # "400-nan" class, http_err in every r268b RED cell). Without logprobs
  # a silently-wrong-read generation can still be shape-clean, so a
  # shape-only battery is vacuous against exactly this class.
  local CD=$1 mdl=$2 EP=${3:-completions} MODE=${4:-abs}
  : > "$CD/probe.out"
  for q in "What is the capital of France? Answer with just the city name." \
           "Write a Python function that returns the n-th Fibonacci number using iteration." \
           "Name three chemical elements that are gases at room temperature."; do
    if [ "$EP" = chat ]; then
      curl -s -m 180 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
        -d "{\"model\":\"$mdl\",\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"max_tokens\":64,\"temperature\":0,\"logprobs\":true,\"top_logprobs\":1}" \
        | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; m=c.get("message",{})
t=m.get("content") or m.get("reasoning_content") or m.get("reasoning") or ""
lp=(c.get("logprobs") or {}); vals=[d.get("logprob") for d in (lp.get("content") or [])]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)' >> "$CD/probe.out" 2>&1
    else
      curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
        -d "{\"model\":\"$mdl\",\"prompt\":\"$q\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
        | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)' >> "$CD/probe.out" 2>&1
    fi
  done
  cat "$CD/probe.out"
  grep -q "PROMPT_OK" "$CD/probe.out" || { echo "TEXT_BATTERY: FAIL (no PROMPT_OK) $CD"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  [ "$(grep -c PROMPT_OK "$CD/probe.out" || true)" = "3" ] || { echo "TEXT_BATTERY: FAIL (missing answers) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  # logprob gates: nan anywhere = the corruption class; LP_N 0 = the
  # engine refused/omitted the logprobs fields (vacuous check)
  local LPNAN LPN0
  LPNAN=$(grep -cE "LP_NAN [1-9]" "$CD/probe.out" || true)
  LPN0=$(grep -cE "LP_N 0 " "$CD/probe.out" || true)
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs -- the r268c corruption class) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs -- vacuous logprob gate) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  if [ "$MODE" = abs ]; then
    grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  else
    # gemma shape gate: non-empty text on every answer (baseline
    # think-spam still emits reasoning; EMPTY = a lane defect)
    local nonempty
    nonempty=$(grep -cE "^PROMPT_OK [1-9]" "$CD/probe.out" || true)
    [ "$nonempty" = "3" ] || { echo "TEXT_BATTERY: FAIL (empty answers: ${nonempty:-0}/3) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  fi
  # shape errors surface as python tracebacks inside probe.out (2>&1)
  grep -q "Traceback" "$CD/probe.out" && { echo "TEXT_BATTERY: FAIL (traceback) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  sha256sum "$CD/probe.out" > "$CD/probe.sha256"
}

erraudit() {  # $1 = leg dir
  docker exec $CNAME sh -c 'echo ERROR=$(grep -c ERROR /root/serve_full.log); echo TRACEBACK=$(grep -c Traceback /root/serve_full.log)' \
    > "$1/erraudit.txt" 2>/dev/null || echo "ERROR=?" > "$1/erraudit.txt"
  cat "$1/erraudit.txt"
  grep -q "ERROR=0" "$1/erraudit.txt" || { echo "ERRAUDIT: FAIL ($1)"; GATE_FAIL=$((GATE_FAIL+1)); }
}

run_leg() {
  # $1=legname $2=served $3=fullsuite(1|0) $4..=env assignments
  local LEGN=$1 SERVED=$2 FULL=$3; shift 3
  local CD=$P/$LEGN
  local K0; K0=$(kmark)   # r264: the kernel mark every fault line is dated against
  # r280: the disc faces ride the gemma MX legs only (the r278 fix gate
  # + the dtype-axis controls; g0/gref/qwen legs do not)
  local DISC=0
  case $LEGN in m8g|m4g|mkg) DISC=1 ;; esac
  # r301: the fpc cell (the cert32 delta's validation leg) rides the
  # codeword + 131072-TTFT faces inside run_leg, post-warmup in the
  # r299 leg's own order (fresh pool for the codeword's sequence; no
  # boot-first-gen artifact on the TTFT face)
  local FPC=0
  case $LEGN in fpc) FPC=1 ;; esac
  # gemma is chat-only at the probe layer (completions = document-
  # continuation semantics, dtype-independent -- m8g run1 evidence) and
  # gates its quality program comparatively (r164 g0 disposition)
  case $SERVED in gemma*) local EP=chat GMODE=gemma GQ=0 ;; *) local EP=completions GMODE=abs GQ=1 ;; esac
  mkdir -p "$CD"
  { echo "leg=$LEGN image=$IMG served=$SERVED fullsuite=$FULL disc=$DISC"; echo "env=[$*]"; } > "$CD/leg_env.txt"
  echo "=== [$LEGN] boot $(date +%H:%M:%S) env=[$*] ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME "$@" \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait "$LEGN"; then
    echo "GATE_FAIL_BOOT_$LEGN"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    docker exec $CNAME tail -40 /root/serve_full.log 2>/dev/null
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    GATE_FAIL=$((GATE_FAIL+1)); khealth "$CD" "$K0" "$LEGN"; return 1
  fi
  echo "HEALTH_OK_$LEGN $(date +%H:%M:%S)"
  sleep 5
  # MX lane markers + posture evidence (the telemetry decomposition:
  # every lane attribute is banked per leg -- totals never stand alone)
  {
    echo "mx_backend_lines=$(gcount 'Using MX KV attention backend')"
    echo "native_lines=$(gcount 'MXKV native call')"
    echo "native_windowed_lines=$(gcount 'MXKV native call.*window=[0-9]')"
    echo "materialized_lines=$(gcount 'MXKV native bt materialized')"
    echo "device_lost_lines=$(gcount 'UR_RESULT_ERROR_DEVICE_LOST')"
    echo "pc2_windowed_impl=$(gcount 'MXKV P-C2 windowed impl')"
    echo "lmcache_lines=$(gcount 'LMCacheConnector')"
    echo "interop_live=$(gcount 'gate=interop-live')"
    echo "tracebacks=$(gcount 'Traceback (most recent call last)')"
    echo "skin_template_lines=$(gcount 'chat_template_gemma4.jinja')"
    echo "act_route_lines=$(gcount 'Using fp8 continuation-override backend')"
    echo "act_impl_lines=$(gcount 'Using fp8 continuation override')"
    docker exec $CNAME grep -E "GPU KV cache size|Maximum concurrency" /root/serve_full.log 2>/dev/null | head -4
  } > "$CD/markers.txt"
  cat "$CD/markers.txt"
  if [ "$DISC" = 1 ]; then
    # r280: THE DISC FACE -- the byte-exact r274 disc, FIRST on the boot
    # (fresh pool: T0 = the leg's first request, the r278 fix-gate's own
    # conditions, so a red=0 here is the SAME experiment the r278 leg
    # validated, re-run on the cut image). red criteria are corruption-
    # objective (http error / lp_nan / empty) -- immune to the gemma
    # think-spam baseline the comparative verdict owns. The m8g/m4g runs
    # close the r278 VERDICT's open dtype-axis item (their discs never
    # ran; the engine-level reroute protects all lanes -- the battery
    # SHOWS it).
    python3 $R/p280/p274_mkg_disc.py "$CD/disc.json" --host 127.0.0.1:8000 \
      > "$CD/disc.out" 2>&1 || true
    cat "$CD/disc.out"
    grep -Eq "^P274_MKG_DISC cells=8 red=0 t0_clean=True" "$CD/disc.out" \
      || { echo "DISC: FAIL $LEGN (see $CD/disc.out)"; GATE_FAIL=$((GATE_FAIL+1)); }
    echo "DISC[$LEGN]: $(grep -h '^P274_MKG_DISC' "$CD/disc.out" 2>/dev/null || echo 'no verdict line')"
  fi
  curl -s -m 120 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"warmup\",\"max_tokens\":16,\"temperature\":0}" > /dev/null
  sleep 3
  if [ "$FPC" = 1 ]; then
    # the codeword corruption face (BOTH override data paths: ZXQ-7741
    # through the dequant-gathered cached prefix, WR-8829 through the
    # final chunk's live rows -- the r299 probe, md5-pinned at the
    # pre-refuses). The r299 leg's own order: warmup -> sleep -> the
    # codeword -> the 131072 face; the docker cp + exec invocation is
    # the r299 leg's byte-exact form.
    docker cp $R/r299/r299_codeword.py $CNAME:/root/r299_codeword.py >/dev/null 2>&1
    docker exec $CNAME /opt/venv/bin/python /root/r299_codeword.py 127.0.0.1:8000 qwen3.8-27b-fp8 \
      > "$CD/codeword.out" 2>&1 || true
    cat "$CD/codeword.out"
    grep -q "^R299_CODEWORD_OK" "$CD/codeword.out" \
      || { echo "FP8_CONT_CODEWORD: FAIL $LEGN (see $CD/codeword.out)"; GATE_FAIL=$((GATE_FAIL+1)); }
    echo "FP8_CONT_CODEWORD[$LEGN]: $(grep -h '^R299_CODEWORD' "$CD/codeword.out" 2>/dev/null | tail -1)"
    # the 131072 TTFT face: the r299 lever's headline rung on the CUT
    # image. n_ok gates; the TTFT is BANKED for the record (the gain
    # claim stays the r299 bank's -- single-sample cross-image A/B is
    # never a gate; post-warmup = no boot-first-gen artifact, the r287
    # law -- the r299 leg read this face in the same position).
    docker cp $R/p139_conc.py $CNAME:/root/p139_conc.py >/dev/null 2>&1
    docker exec $CNAME rm -f /root/p139_conc_c32fpc.json
    docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py 131072 600 1 c32fpc qwen3.8-27b-fp8 0.0
    local PI=0
    while [ $PI -lt 170 ]; do
      docker exec $CNAME test -f /root/p139_conc_c32fpc.json 2>/dev/null && break
      if ! docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then echo "FPC_P139_ENGINE_DEAD"; break; fi
      sleep 5; PI=$((PI+1))
    done
    docker cp $CNAME:/root/p139_conc_c32fpc.json "$CD/" >/dev/null 2>&1 || true
    local NA TTFT
    NA=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_ok'])" "$CD/p139_conc_c32fpc.json" 2>/dev/null || echo 0)
    TTFT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['ttft_mean_s'])" "$CD/p139_conc_c32fpc.json" 2>/dev/null || echo NA)
    if [ "${NA:-0}" -ge 1 ]; then
      echo "FPC_TTFT131072_OK n_ok=$NA ttft_mean_s=$TTFT (banked for the record; the r290 qf3 base is 98.29 s, the r299 launch-5 read 75.42 s)"
    else
      echo "FPC_TTFT131072_FAIL n_ok=${NA:-?} (see $CD/p139_conc_c32fpc.json)"; GATE_FAIL=$((GATE_FAIL+1))
    fi
  fi
  # text battery (all legs -- the corruption gate; gemma shape-mode)
  text_battery "$CD" "$SERVED" "$EP" "$GMODE"
  # decode battery (all legs)
  python3 $R/r113_battery.py decode "$SERVED" > "$CD/battery.txt" 2>&1 || echo "BATTERY_NONZERO_EXIT $LEGN"
  tail -6 "$CD/battery.txt"
  if [ "$FULL" = 1 ]; then
    # suite-13: malformed-input hardening (host python3, urllib only)
    ARC_PROBE_MODEL="$SERVED" python3 $R/p647/arc_garbage_probe.py > "$CD/garbage.out" 2>&1
    tail -5 "$CD/garbage.out"
    grep -q "GARBAGE_SUITE_PASS" "$CD/garbage.out" || { echo "SUITE13: FAIL $LEGN"; GATE_FAIL=$((GATE_FAIL+1)); }
    # suite-14: long-return full + 3 churn rehits + hash determinism
    ( cd "$CD" && ARC_PROBE_MODEL="$SERVED" python3 $R/p647/p647_longprobe.py c32$LEGN full > longprobe_full.out 2>&1 )
    grep -E "^\[|LONGPROBE" "$CD/longprobe_full.out"
    garble_check "$CD/longprobe_full.out" "$GQ"
    for cyc in 1 2 3; do
      churn $(( 900 * cyc )) "$SERVED"
      ( cd "$CD" && ARC_PROBE_MODEL="$SERVED" python3 $R/p647/p647_longprobe.py c32${LEGN}r$cyc rehit > longprobe_rehit$cyc.out 2>&1 )
      grep -E "^\[|LONGPROBE" "$CD/longprobe_rehit$cyc.out"
      garble_check "$CD/longprobe_rehit$cyc.out" "$GQ"
    done
    longreturn_summary c32$LEGN "$CD" "$GQ"
  fi
  curl -s -m 10 http://127.0.0.1:8000/metrics > "$CD/metrics.txt" || true
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || echo "serve.log MISSING $LEGN"
  # r264b: the suite-time markers, RE-COUNTED after the suite. The
  # boot-time snapshot in markers.txt predates every ride: the r262 line
  # fires at the FIRST multi-row synth continuation and DEVICE_LOST only
  # at a crash, so the snapshot reads 0 for both whatever happened (a
  # vacuous fail for the first, a vacuous pass for the second).
  # native_windowed_lines_post (r280): the split-path windowed native
  # call-key lines -- the init dummy fires 2 (one per worker) on the
  # r278-validated posture itself; more = real q_len<=8 continuation
  # traffic rode the windowed native split kernel (a legal reach: E1/E2
  # rerouted the solo + synth sites, the split decoder still prefers
  # native for windowed impls). BANKED, never gated -- the disc + the
  # content gates own the corruption verdict.
  {
    echo "materialized_lines_post=$(gcount 'MXKV native bt materialized')"
    echo "device_lost_lines_post=$(gcount 'UR_RESULT_ERROR_DEVICE_LOST')"
    echo "tracebacks_post=$(gcount 'Traceback (most recent call last)')"
    echo "native_lines_post=$(gcount 'MXKV native call')"
    echo "native_windowed_lines_post=$(gcount 'MXKV native call.*window=[0-9]')"
    echo "skin_template_lines_post=$(gcount 'chat_template_gemma4.jinja')"
    echo "serve_log_bytes=$(wc -c < "$CD/serve.log" 2>/dev/null || echo 0)"
  } >> "$CD/markers.txt"
  tail -5 "$CD/markers.txt"
  grep -h "MXKV native call" "$CD/serve.log" 2>/dev/null | tail -30 > "$CD/native_telemetry.txt" || true
  docker exec $CNAME grep -c "xcheck3" /root/serve_full.log > "$CD/xcheck3_count.txt" 2>/dev/null || true
  erraudit "$CD"
  docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
  sleep 8
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || { GATE_FAIL=$((GATE_FAIL+1)); return 1; }
  # r264: 22 s of quiet before the kernel verdict -- a crash also logs a
  # bcs engine reset ~20 s after its ccs reset (r257-r262 banks)
  sleep 22
  khealth "$CD" "$K0" "$LEGN"
  # the python surface of the same class (after the kernel reset): zero
  # in the container's log AND in the banked copy (host-side grep -- a
  # docker-exec count reads 0 whenever the exec itself fails)
  DL_HOST=$(grep -c "UR_RESULT_ERROR_DEVICE_LOST" "$CD/serve.log" 2>/dev/null || true)
  grep -q "device_lost_lines_post=0" "$CD/markers.txt" 2>/dev/null \
    && [ "${DL_HOST:-x}" = "0" ] \
    || { echo "DEVICE_LOST: FAIL ($CD) -- post-suite device_lost host_count=${DL_HOST:-none}"; GATE_FAIL=$((GATE_FAIL+1)); }
  echo "=== [$LEGN] done $(date +%H:%M:%S) ==="
}

# derived longprobe with served-model env override (p618 hardcodes the
# qwen name; gemma legs need their own -- one-line edit, provenance kept)
# + the reasoning-field capture: gemma-4 is a thinking model that IGNORES
# enable_thinking:false (kwarg accepted, template unaffected) and vLLM
# 0.30 emits the stream as message.reasoning (NOT reasoning_content --
# run2 m8g live evidence: content null, reasoning carries "The capital
# of France is Paris."). Without this read every gemma longprobe hash
# is EMPTY -> spurious EMPTY/longreturn fails.
mkdir -p $R/p647
python3 - << 'PYEOF'
import re
src = open("/root/build/p618/p618_longprobe.py", encoding="utf-8").read()
if "ARC_PROBE_MODEL" not in src:
    assert src.count('MODEL = "qwen3.8-27b-fp8"') == 1, "p618 model line drifted"
    src = src.replace('MODEL = "qwen3.8-27b-fp8"',
                      'MODEL = os.environ.get("ARC_PROBE_MODEL", "qwen3.8-27b-fp8")')
    src = src.replace("import hashlib\n", "import hashlib\nimport os\n", 1)
if "msg.get(\"reasoning\")" not in src:
    assert src.count('rsn = msg.get("reasoning_content") or ""') == 1, \
        "p618 reasoning line drifted"
    src = src.replace('rsn = msg.get("reasoning_content") or ""',
                      'rsn = msg.get("reasoning_content") or msg.get("reasoning") or ""')
open("/root/build/p647/p647_longprobe.py", "w", encoding="utf-8", newline="\n").write(src)
print("p647_longprobe.py derived OK")
PYEOF

# r264 (stale-baton law, r262): never stop W14 inside a restore boot's
# first minutes -- a boot killed inside its ~27 s JIT build window
# leaves the lock every later boot waits on. Wait for health first (a
# boot takes ~5 min; allow ~17), and if it never comes up, run the
# clean restore BEFORE taking the rig.
if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "R301_W14_NOT_HEALTHY at entry -- waiting for its boot to settle"
  i=0
  while [ $i -lt 100 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
    i=$((i + 1)); sleep 10
  done
  if ! curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "R301_W14_STILL_DOWN -- running the clean restore before the battery"
    bash $R/r262_w14_restore.sh > $R/logs/w14_restore_r301_entry.log 2>&1 || true
  fi
fi
docker stop radiance-test >/dev/null 2>&1
sleep 5

# Postures (cert32):
# - qwen MX legs: ARC_KVDTYPE + ARC_MXKV_NATIVE=1 as certified; ARC_LMC
#   UNSET -> the serve script's Phase-6 auto-off (perf posture r176) --
#   the NOTE + zero LMCacheConnector lines are gated per leg.
# - qwen lmc leg: ARC_LMC=1 over mxfp4 -- LAWFUL since P-H4 (the gate
#   admits it with gate=interop-live); no bypass knob anywhere.
# - gemma legs: native=1 (the P-C2 init gate requires it for windowed
#   impls -- the refusal SURVIVES r278) + the r245-validated native
#   lane for the split/verify decoder; ARC_LMC=0 explicit. PLUS the
#   LAWFUL g3 SKIN (standing directive 2026-11-28): ARC_TEMPLATE=<the g3
#   template> + EMPTY parsers -- gemma is NEVER tested under the qwen
#   skin (r264's gemma legs ran templateless = invalid-by-posture
#   verdicts, superseded since r271). The skin engages per leg via
#   skin_check (the serve-log SKIN assertion). ARC_RPC_TIMEOUT (the
#   correct name -- r271's ARC_RPC was a no-op, so the 1200 s watchdog
#   arms for the first time on a battery's gemma legs).
# - gref: gemma + MX KV with NO native -> the P-C2 boot-loud refusal at
#   INIT (windowed impls still require ARC_MXKV_NATIVE=1 on cert31 --
#   the r278 reroute moved the WINDOWED DECODE to Triton but kept the
#   init gate) under the same lawful g3 skin.
# - fpc: ctrl's qwen fp8 posture + ARC_FP8_CONT=1 -- the ONLY env delta
#   vs ctrl (the r299 launch-5 posture); the platform routes the fp8
#   lane to the override backend ONLY under this env (default = the
#   pristine wheel routing, so every other leg's bytes stay cert31's).
QWEN_FP8="ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1"
GEMMA_NAT="ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_QUANT=fp8 ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 ARC_FP8=0 ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja ARC_RPARSER= ARC_TPARSER="

lmc_autooff_check() {  # $1 = leg dir -- the qwen MX lanes MUST come up with
  # LMCache off: the serve script's auto-off NOTE in boot.txt (a stale
  # rig serve script silently re-enables the double-quant driver) and
  # zero LMCacheConnector lines in the serve log.
  local CD=$1
  grep -q "NOTE: ARC_LMC auto-off" "$CD/boot.txt" \
    || { echo "LMC_POSTURE: FAIL ($CD) -- serve script stale or posture not applied"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "lmcache_lines=0" "$CD/markers.txt" \
    || { echo "LMC_POSTURE: FAIL ($CD) -- LMCache engaged on an MX lane"; GATE_FAIL=$((GATE_FAIL+1)); }
}

native_posture_check() {  # $1 = leg dir -- the qwen native legs MUST show
  # the capture telemetry (>=1 'MXKV native call' per worker) with
  # splits=auto (NSPLIT retired; the C++ chain owns the pick). serve.log
  # is the docker-cp'd copy banked before container removal. The qwen
  # legs' native lane is the MTP-verify/split decoder -- UNCHANGED by
  # the r278 fix (qwen is windowless; the verify-batch native site was
  # deliberately untouched).
  local CD=$1
  grep -Eq "native_lines=[1-9]" "$CD/markers.txt" \
    || { echo "NATIVE_POSTURE: FAIL ($CD) -- no native capture telemetry"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "splits=auto" "$CD/serve.log" 2>/dev/null \
    || { echo "NATIVE_POSTURE: FAIL ($CD) -- no splits=auto evidence"; GATE_FAIL=$((GATE_FAIL+1)); }
}

pc2_window_check() {  # $1 = leg dir -- the gemma native legs MUST show the
  # windowed-impl telemetry (the init line fires once per windowed impl
  # head class -- 100 on gemma4-31b TP2; r271/r278 evidence). The line's
  # "(native masked decode; ...)" tail is STALE TEXT on cert31 -- the
  # windowed DECODE rides the Triton window lane since r278; the bytes
  # are pinned (validated bytes are never restyled), so the tail stays
  # until a future content commit. The marker still proves the windowed
  # impls booted and were admitted.
  local CD=$1
  grep -Eq "pc2_windowed_impl=[1-9]" "$CD/markers.txt" \
    || { echo "PC2_WINDOW: FAIL ($CD) -- no 'MXKV P-C2 windowed impl' telemetry"; GATE_FAIL=$((GATE_FAIL+1)); }
}

windowed_native_bank() {  # $1 = leg dir -- BANK + print the split-path
  # windowed native call-key lines for the gemma MX legs (never gated).
  # Expected >= 2 on every leg: the engine's init dummy run fires the
  # windowed split decoder once per TP worker (the r278-validated
  # posture's own serve.log banked exactly 2 windowed + 2 windowless
  # rows=6 lines, and the disc still read red=0 -- the dummy batch does
  # not trip the content-dependent birth). MORE lines = real q_len<=8
  # continuation traffic rode the windowed native split kernel (a legal
  # reach: the r278 reroute covers the solo + synth sites; the split
  # decoder still prefers native for windowed impls at any walk length,
  # engine.py r279 bytes) -- the disc + the content gates own whether
  # that reach corrupted anything; this print only names the lane.
  local CD=$1
  echo "WINDOWED_NATIVE[$(basename "$CD")]: $(grep -h 'native_windowed_lines_post=' "$CD/markers.txt" 2>/dev/null || echo '?') call-key lines (init-dummy baseline 2; split-path reach banked -- the disc + content gates own the verdict)"
}

leg_ctrl() {
  run_leg ctrl qwen3.8-27b-fp8 0 $QWEN_FP8 || true
  MX_LINES=$(grep -c "mx_backend_lines=0" "$P/ctrl/markers.txt" || true)
  [ "$MX_LINES" = "1" ] || { echo "DEFAULT-OFF: FAIL (MX backend engaged without ARC_KVDTYPE)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # ctrl keeps the LMC-on certified posture (e4m3-V; NOT auto-off)
  grep -Eq "lmcache_lines=[1-9]" "$P/ctrl/markers.txt" \
    || { echo "LMC_POSTURE: FAIL (ctrl lost the certified LMC-on posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
}
leg_m8q() {
  run_leg m8q qwen3.8-27b-fp8 1 $QWEN_FP8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 || true
  grep -Eq "mx_backend_lines=[1-9]" "$P/m8q/markers.txt" || { echo "MX_MARKER: FAIL m8q (expect >=1 worker)"; GATE_FAIL=$((GATE_FAIL+1)); }
  lmc_autooff_check "$P/m8q"
  native_posture_check "$P/m8q"
}
leg_m4q() {
  run_leg m4q qwen3.8-27b-fp8 1 $QWEN_FP8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 || true
  grep -Eq "mx_backend_lines=[1-9]" "$P/m4q/markers.txt" || { echo "MX_MARKER: FAIL m4q (expect >=1 worker)"; GATE_FAIL=$((GATE_FAIL+1)); }
  lmc_autooff_check "$P/m4q"
  native_posture_check "$P/m4q"
}
leg_mkq() {
  run_leg mkq qwen3.8-27b-fp8 1 $QWEN_FP8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 || true
  grep -Eq "mx_backend_lines=[1-9]" "$P/mkq/markers.txt" || { echo "MX_MARKER: FAIL mkq (expect >=1 worker)"; GATE_FAIL=$((GATE_FAIL+1)); }
  lmc_autooff_check "$P/mkq"
  native_posture_check "$P/mkq"
}

leg_lmc() {  # the P-H interop lane, knob-free (the r249 G-set on the
  # certified image: the P-H4 flip admits ARC_LMC=1 over mxfp4 with the
  # gate=interop-live posture line; VLLM_ARC_LMC_MX_GATE is NOT set).
  local CD=$P/lmc FAILED=""
  local K0; K0=$(kmark)
  mkdir -p "$CD"
  echo "=== [lmc] boot $(date +%H:%M:%S) (ARC_LMC=1 + mxfp4 + native, gate default-on) ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME $QWEN_FP8 \
    ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 ARC_LMC=1 \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  if ! boot_wait lmc; then
    echo "GATE_FAIL_BOOT_lmc"
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    docker exec $CNAME tail -40 /root/serve_full.log 2>/dev/null
    docker rm -f $CNAME >/dev/null 2>&1; verify_removed || true
    GATE_FAIL=$((GATE_FAIL+1)); khealth "$CD" "$K0" lmc; return 1
  fi
  echo "HEALTH_OK_lmc $(date +%H:%M:%S)"
  sleep 5
  {
    echo "lmcache_lines=$(gcount 'LMCacheConnector')"
    echo "interop_live=$(gcount 'gate=interop-live')"
    echo "mx_backend_lines=$(gcount 'Using MX KV attention backend')"
    echo "native_lines=$(gcount 'MXKV native call')"
    echo "tracebacks=$(gcount 'Traceback (most recent call last)')"
    docker exec $CNAME grep -E "GPU KV cache size|Maximum concurrency" /root/serve_full.log 2>/dev/null | head -4
  } > "$CD/markers.txt"
  cat "$CD/markers.txt"
  grep -Eq "interop_live=[1-9]" "$CD/markers.txt" \
    || { echo "LMC_INTEROP: FAIL (no gate=interop-live posture line -- the P-H4 flip did not admit)"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED interop_line"; }
  grep -Eq "lmcache_lines=[1-9]" "$CD/markers.txt" \
    || { echo "LMC_INTEROP: FAIL (LMCacheConnector not engaged)"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED lmcache"; }
  grep -q "NOTE: ARC_LMC=1 forced" "$CD/boot.txt" \
    || { echo "LMC_INTEROP: FAIL (forced-on NOTE missing -- serve script stale)"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED note"; }
  # ---- G1: the packed-metadata oracle readout (adapter init log) ----
  docker exec $CNAME grep -im1 "kv shape" /root/serve_full.log > "$CD/kvshape_line.txt" 2>/dev/null || true
  if grep -q "(17, 2, 1600, 1, 272)" "$CD/kvshape_line.txt" 2>/dev/null; then
    echo "G1_PACKED_METADATA_OK"
  elif grep -q "(17, 2, 1600, 2, 256)" "$CD/kvshape_line.txt" 2>/dev/null; then
    echo "G1_FAIL_OLD_STANDARD_GEOMETRY (the packed-row fix not live)"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g1"
  else
    echo "G1_FAIL_UNEXPECTED (see kvshape_line.txt)"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g1"
  fi
  cat "$CD/kvshape_line.txt" 2>/dev/null
  # warmup + decode battery (uniform with the other qwen legs)
  curl -s -m 120 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"qwen3.8-27b-fp8\",\"prompt\":\"warmup\",\"max_tokens\":16,\"temperature\":0}" > /dev/null
  sleep 3
  text_battery "$CD" qwen3.8-27b-fp8 completions abs
  python3 $R/r113_battery.py decode qwen3.8-27b-fp8 > "$CD/battery.txt" 2>&1 || echo "BATTERY_NONZERO_EXIT lmc"
  tail -6 "$CD/battery.txt"
  # ---- G2: the clean face (p139_conc through the interop lane) ----
  docker cp $R/p139_conc.py $CNAME:/root/p139_conc.py >/dev/null 2>&1
  docker exec $CNAME rm -f /root/p139_conc_c32lmc.json
  docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py 8192 64 1 c32lmc qwen3.8-27b-fp8 0.0
  i=0
  while [ $i -lt 90 ]; do
    docker exec $CNAME test -f /root/p139_conc_c32lmc.json 2>/dev/null && break
    if ! docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then echo "LMC_G2_ENGINE_DEAD"; break; fi
    sleep 5; i=$((i+1))
  done
  docker cp $CNAME:/root/p139_conc_c32lmc.json "$CD/" >/dev/null 2>&1 || true
  NA=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_ok'])" "$CD/p139_conc_c32lmc.json" 2>/dev/null || echo 0)
  if [ "${NA:-0}" -ge 1 ]; then
    echo "G2_CLEAN_FACE_OK n_ok=$NA store_lines=$(gcount 'Stored')"
  else
    echo "G2_FAIL n_ok=${NA:-?}"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g2"
  fi
  # ---- G3: the fixed-prompt re-hit A/A (byte-true restore oracle) ----
  PROMPT_JSON="$CD/aaprompt.json"
  python3 - "$PROMPT_JSON" << 'PYEOF'
import json, sys
# a long deterministic prompt (~30K chars / several 1600-token chunks):
# the store path banks full chunks, the re-hit retrieves them above
# min_retrieve_tokens=1024; same bytes both passes, greedy temp 0.
# (identical bytes to the r249 aaprompt -- the G1 chunk-count geometry
# 17 depends on them.)
words = ["alpha","beta","gamma","delta","epsilon","zeta","eta","theta"]
prompt = " ".join(f"({i}) the {words[i % len(words)]} sequence continues {i} * {i+1};" for i in range(700))
json.dump({"model": "qwen3.8-27b-fp8", "prompt": prompt,
           "max_tokens": 64, "temperature": 0, "ignore_eos": True}, open(sys.argv[1], "w"))
PYEOF
  docker cp "$PROMPT_JSON" $CNAME:/root/aaprompt.json >/dev/null 2>&1
  T1=$(curl -s -m 600 -o "$CD/aa1.json" -w '%{time_total}' http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' -d @"$PROMPT_JSON")
  # RET_BASE: retrieval-line count AFTER pass 1 (stores only) -- the
  # delta vs post-pass-2 is the hit
  RET_BASE=$(gcount "etriev")
  sleep 10
  T2=$(curl -s -m 600 -o "$CD/aa2.json" -w '%{time_total}' http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' -d @"$PROMPT_JSON")
  sleep 2
  RET2=$(gcount "etriev")
  X1=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['choices'][0]['text'])" "$CD/aa1.json" 2>/dev/null || echo AA1_EMPTY)
  X2=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['choices'][0]['text'])" "$CD/aa2.json" 2>/dev/null || echo AA2_EMPTY)
  echo "$X1" > "$CD/aa1.text"; echo "$X2" > "$CD/aa2.text"
  echo "t1=$T1 t2=$T2 retrieve_before=$RET_BASE retrieve_after=$RET2" | tee "$CD/aa_times.txt"
  DELTA=$(( ${RET2:-0} - ${RET_BASE:-0} ))
  SPEEDUP=$(python3 -c "print(1 if float('${T2:-999}') < 0.5 * float('${T1:-1}') else 0)" 2>/dev/null || echo 0)
  if [ "$X1" = "$X2" ] && [ "$X1" != "AA1_EMPTY" ]; then
    if [ "$DELTA" -gt 0 ]; then
      echo "G3_REHIT_AA_OK retrieve_delta=$DELTA texts_byte_equal=yes t1=$T1 t2=$T2"
    elif [ "$SPEEDUP" = "1" ]; then
      echo "G3_REHIT_AA_OK_QUIETLOG (texts equal + wall ${T2}s < 50% of ${T1}s = functional hit)"
    else
      echo "G3_FAIL_NO_HIT_PROOF retrieve_delta=$DELTA t1=$T1 t2=$T2"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g3"
    fi
  elif [ "$DELTA" -gt 0 ]; then
    echo "G3_FAIL_TEXT_DRIFT (retrieved but generations differ -- corrupt restore)"
    GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g3_drift"
  else
    echo "G3_FAIL texts_differ_no_retrieve (t1=$T1 t2=$T2 delta=$DELTA)"
    GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g3"
  fi
  # ---- G4: the r240b death sequence (c32768: n1 -> rehit -> n2 -> n4) ----
  G4="G4_OK"
  RUN=0
  for spec in "1 c32lmc_n1" "1 c32lmc_n1" "2 c32lmc_n2" "4 c32lmc_n4"; do
    set -- $spec; NN=$1; TAG=$2; RUN=$((RUN+1))
    docker exec $CNAME rm -f /root/p139_conc_$TAG.json
    docker exec -d $CNAME /opt/venv/bin/python /root/p139_conc.py 32768 600 $NN $TAG qwen3.8-27b-fp8 0.0
    i=0; DONE=0
    while [ $i -lt 170 ]; do
      if docker exec $CNAME test -f /root/p139_conc_$TAG.json 2>/dev/null; then DONE=1; break; fi
      if ! docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
        echo "LMC_G4_ENGINE_DEAD tag=$TAG poll=$i"; DONE=0; break
      fi
      sleep 5; i=$((i+1))
    done
    # same tag twice = the re-hit cell; bank to run-indexed names
    docker cp $CNAME:/root/p139_conc_$TAG.json "$CD/p139_conc_${TAG}_run${RUN}.json" >/dev/null 2>&1 || true
    if [ "$DONE" = "1" ]; then
      NOK=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_ok'])" "$CD/p139_conc_${TAG}_run${RUN}.json" 2>/dev/null || echo 0)
      if [ "${NOK:-0}" -ge "$NN" ]; then
        echo "G4 cell $TAG run$RUN n_ok=$NOK OK"
      else
        echo "G4 cell $TAG run$RUN PARTIAL n_ok=${NOK:-?}/$NN"
        G4="G4_FAIL_partial"
      fi
    else
      echo "G4 cell $TAG run$RUN HUNG (no JSON in $((170*5))s)"
      G4="G4_FAIL_hung_${TAG}_run${RUN}"
      break
    fi
  done
  TO=$(gcount "TimeoutError")
  DL=$(gcount "UR_RESULT_ERROR_DEVICE_LOST")
  if [ "$G4" = "G4_OK" ] && [ "${TO:-0}" = "0" ] && [ "${DL:-0}" = "0" ]; then
    echo "G4_DEATH_SEQUENCE_CLEAN (no wedge, no device-lost, no watchdog)"
  else
    echo "G4_FAIL ($G4 timeouts=$TO device_lost=$DL)"; GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g4"
  fi
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || echo "serve.log MISSING lmc"
  # ---- G5: clean transfers (run-1 law: gates 1-4 can pass while the
  # lagged-store path error-storms -- the catch-all swallows them) ----
  TB=$(gcount "Traceback (most recent call last)")
  LE=$(gcount "LMCache ERROR")
  if [ "${TB:-0}" = "0" ] && [ "${LE:-0}" = "0" ]; then
    echo "G5_CLEAN_TRANSFERS_OK (zero tracebacks, zero LMCache ERROR lines)"
  else
    echo "G5_FAIL tracebacks=$TB lmc_error_lines=$LE (transfer-path exceptions -- see serve.log)"
    GATE_FAIL=$((GATE_FAIL+1)); FAILED="$FAILED g5"
  fi
  {
    echo "store_lines=$(gcount 'Stored')"
    echo "retrieve_lines=$(gcount 'etriev')"
    echo "lmc_error_lines=$(gcount 'LMCache ERROR')"
  } > "$CD/posture.txt"
  cat "$CD/posture.txt"
  curl -s -m 10 http://127.0.0.1:8000/metrics > "$CD/metrics.txt" || true
  docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
  sleep 8
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || { GATE_FAIL=$((GATE_FAIL+1)); return 1; }
  sleep 22
  khealth "$CD" "$K0" lmc
  echo "=== [lmc] done $(date +%H:%M:%S) failed=[$FAILED] ==="
}

leg_fpc() {  # THE cert32 delta cell: the fp8-KV continuation override
  # (ARC_FP8_CONT=1) at FULL battery depth -- the r299 lever's
  # cut-image validation. Posture = ctrl's (qwen fp8 lane, LMC on by
  # default) + ARC_FP8_CONT=1 (the r299 launch-5 posture). Gates: BOTH
  # activation census lines, the codeword + 131072 faces (inside
  # run_leg), the absolute qwen suite, MX-off, LMC-on.
  run_leg fpc qwen3.8-27b-fp8 1 $QWEN_FP8 ARC_FP8_CONT=1 || true
  grep -Eq "act_route_lines=[1-9]" "$P/fpc/markers.txt" \
    || { echo "FP8_CONT_CENSUS: FAIL (no platform route line -- the override did not engage)"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -Eq "act_impl_lines=[1-9]" "$P/fpc/markers.txt" \
    || { echo "FP8_CONT_CENSUS: FAIL (no impl line -- routing or the logger-tree law)"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "mx_backend_lines=0" "$P/fpc/markers.txt" \
    || { echo "FP8_CONT_LANE: FAIL (MX backend engaged on the fp8 lane)"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -Eq "lmcache_lines=[1-9]" "$P/fpc/markers.txt" \
    || { echo "LMC_POSTURE: FAIL (fpc lost the ctrl LMC-on posture)"; GATE_FAIL=$((GATE_FAIL+1)); }
}

leg_gref() {  # the P-C2 boot-loud refusal face: gemma + mxfp8 MX KV with
  # NO native lane MUST die at init ("requires the native decode lane").
  # A healthy boot here is a FAIL (the refusal is the certified guard).
  # CERT31 NOTE: this face KEEPS its r271 semantics -- the r278 reroute
  # moved the windowed DECODE to the Triton window lane but deliberately
  # KEPT the init-time gate (windowed impls still require
  # ARC_MXKV_NATIVE=1 at boot), so the refusal still fires.
  # r255a harness fix (carried): the loop sleeps FIRST, copies the
  # serve log EVERY poll (evidence survives the container), breaks on
  # the refusal line itself, and treats process-death as death only
  # after EngineCore was seen alive at least once.
  local CD=$P/gref
  local K0; K0=$(kmark)
  mkdir -p "$CD"
  echo "=== [gref] expect-boot-death $(date +%H:%M:%S) (gemma + mxfp8 KV, NO native) ==="
  nohup env ARC_IMAGE="$IMG" ARC_NAME=$CNAME $GEMMA_NAT ARC_KVDTYPE=mxfp8 \
    bash $R/serve_arc_b70.sh > "$CD/boot.txt" 2>&1 &
  local i=0 HEALTH=0 rl=0 SEEN=0
  while [ $i -lt 90 ]; do
    sleep 10
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && { HEALTH=1; break; }
    docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
    rl=$(grep -c "requires the native decode lane" "$CD/serve.log" 2>/dev/null || true)
    rl=${rl:-0}
    if [ "$rl" -gt 0 ]; then break; fi
    if docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
      SEEN=1
    elif [ "$SEEN" = 1 ]; then
      sleep 5
      docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
      break
    fi
    i=$((i + 1))
  done
  docker cp $CNAME:/root/serve_full.log "$CD/serve.log" >/dev/null 2>&1 || true
  rl=$(grep -c "requires the native decode lane" "$CD/serve.log" 2>/dev/null || true)
  rl=${rl:-0}
  local skinl=0
  skinl=$(grep -c "chat_template_gemma4.jinja" "$CD/serve.log" 2>/dev/null || true)
  skinl=${skinl:-0}
  if [ "$skinl" -ge 1 ]; then
    echo "SKIN_G3[gref]: template_lines=$skinl (the refusal face rode the lawful skin)"
  else
    echo "SKIN: FAIL (gref) -- the refusal face booted without the g3 template"; GATE_FAIL=$((GATE_FAIL+1))
  fi
  if [ "$HEALTH" = "0" ] && [ "$rl" -gt 0 ]; then
    echo "GREF_PC2_REFUSAL_OK refusal_lines=$rl (boot-loud: windowed impls still refuse off-native at INIT)"
  else
    echo "GREF_PC2_REFUSAL_FAIL health=$HEALTH refusal_lines=$rl (see $CD/serve.log)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
  docker exec $CNAME bash -c "pkill -f 'vllm serve'" >/dev/null 2>&1
  sleep 8
  docker rm -f $CNAME >/dev/null 2>&1
  verify_removed || { GATE_FAIL=$((GATE_FAIL+1)); return 1; }
  sleep 22
  khealth "$CD" "$K0" gref
  echo "=== [gref] done $(date +%H:%M:%S) ==="
}

skin_check() {  # $1 = leg dir -- the gemma-skin directive
  # (2026-11-28, standing law): every gemma boot rides the LAWFUL g3 skin --
  # ARC_TEMPLATE + EMPTY parsers (the full posture banks in
  # leg_env.txt). The SKIN assertion is the serve-log line: the api
  # server's non-default-args carries the mounted template path,
  # proving the engine APPLIED the template (the serve script mounts
  # ARC_TEMPLATE at /root/<basename> and labels arc_skin=). Templateless
  # gemma verdicts are invalid-by-posture (the r264 mkg RED class).
  local CD=$1
  grep -Eq "skin_template_lines_post=[1-9]" "$CD/markers.txt" \
    || { echo "SKIN: FAIL ($CD) -- no serve-log chat_template line; the g3 skin did not engage"; GATE_FAIL=$((GATE_FAIL+1)); }
  echo "SKIN_G3[$(basename "$CD")]: $(grep -h 'skin_template_lines_post=' "$CD/markers.txt" 2>/dev/null || echo 'skin_template_lines_post=?') $(grep -h -o 'tmpl=[^ ]*' "$CD/boot.txt" 2>/dev/null | head -1 || echo 'tmpl=?')"
}

leg_m8g() {
  # r280: the disc stage gates red=0 inside run_leg (fresh-boot, the
  # r278 conditions); native_lines/materialized_lines are BANKED ONLY
  # (the r271 >=1 gates watched the defective windowed-native lane
  # that the r278 reroute removed; the split decoder's init-dummy
  # windowed calls are the expected residue -- see windowed_native_bank)
  run_leg m8g gemma4-31b 1 $GEMMA_NAT ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 || true
  grep -Eq "mx_backend_lines=[1-9]" "$P/m8g/markers.txt" || { echo "MX_MARKER: FAIL m8g (expect >=1 worker)"; GATE_FAIL=$((GATE_FAIL+1)); }
  pc2_window_check "$P/m8g"
  grep -q "lmcache_lines=0" "$P/m8g/markers.txt" || { echo "LMC_POSTURE: FAIL m8g (LMCache engaged)"; GATE_FAIL=$((GATE_FAIL+1)); }
  skin_check "$P/m8g"
  windowed_native_bank "$P/m8g"
}
leg_m4g() {
  run_leg m4g gemma4-31b 1 $GEMMA_NAT ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 || true
  grep -Eq "mx_backend_lines=[1-9]" "$P/m4g/markers.txt" || { echo "MX_MARKER: FAIL m4g (expect >=1 worker)"; GATE_FAIL=$((GATE_FAIL+1)); }
  pc2_window_check "$P/m4g"
  grep -q "lmcache_lines=0" "$P/m4g/markers.txt" || { echo "LMC_POSTURE: FAIL m4g (LMCache engaged)"; GATE_FAIL=$((GATE_FAIL+1)); }
  skin_check "$P/m4g"
  windowed_native_bank "$P/m4g"
}
leg_mkg() {
  run_leg mkg gemma4-31b 1 $GEMMA_NAT ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 || true
  grep -Eq "mx_backend_lines=[1-9]" "$P/mkg/markers.txt" || { echo "MX_MARKER: FAIL mkg (expect >=1 worker)"; GATE_FAIL=$((GATE_FAIL+1)); }
  pc2_window_check "$P/mkg"
  grep -q "lmcache_lines=0" "$P/mkg/markers.txt" || { echo "LMC_POSTURE: FAIL mkg (LMCache engaged)"; GATE_FAIL=$((GATE_FAIL+1)); }
  skin_check "$P/mkg"
  windowed_native_bank "$P/mkg"
}
leg_g0() {  # gemma NATIVE-KV control (same fp8-weights posture as the MX
  # legs -- the comparative law: g0 differs from m8g/m4g/mkg by KV dtype
  # ONLY). FULL=1 (r170): the full suite including 3 churn rehits,
  # UNGATED -- the churn-classification discriminator. mx_backend_lines
  # MUST be 0 here. No disc (the r278 evidence never covered the stock
  # KV path; the comparative gemma_compare verdict owns this leg).
  run_leg g0 gemma4-31b 1 $GEMMA_NAT || true
  grep -q "mx_backend_lines=0" "$P/g0/markers.txt" || { echo "G0_NATIVE: FAIL (MX backend engaged on the control leg)"; GATE_FAIL=$((GATE_FAIL+1)); }
  skin_check "$P/g0"
  echo "G0_FULL_SUITE_BANKED (ungated native baseline + churn classification)"
}

# ---- r264b: per-leg verdicts + the certificate precondition ----
# Standing directive (2026-11-27): the gemma MX lanes and the LMCache lane
# MUST be all green before a certificate is cut from this image. GATE_FAIL
# is a COUNT of failed checks; every leg runs between an entry snapshot
# and a LEG_VERDICT line, and the battery ends with the precondition line:
# CERT_CUT_ALLOWED only when every leg of the battery is GREEN in THIS
# battery's bank (latest verdict line per leg; no line = NOT-RUN =
# blocked) and this invocation added no failed check.
mkdir -p "$P/_battery"
: >> "$P/_battery/leg_verdicts.txt"
leg_verdict() {  # $1 = leg $2 = failed-check count at the leg's entry
  local N=$((GATE_FAIL - $2)) LR="" TS=""
  echo "LEG_VERDICT[$1]: $([ "$N" = 0 ] && echo GREEN || echo "RED failed_checks=$N") $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $1 green=$([ "$N" = 0 ] && echo 1 || echo 0) failed_checks=$N" >> "$P/_battery/leg_verdicts.txt"
  case $1 in m8g|m4g|mkg|g0)
    # the absolute longprobe classes are BANK-ONLY on gemma (comparative
    # law, r164: the native g0 baseline fails the same classes). Printed
    # here so a GREEN gemma leg never hides what the absolute classes said.
    LR=$(grep -o "LONGRETURN: [A-Z]*" "$P/$1/longreturn_summary.txt" 2>/dev/null | head -1)
    TS=$(grep -o "T1_SEED: [A-Z]*" "$P/$1/longreturn_summary.txt" 2>/dev/null | head -1)
    echo "GEMMA_ABS_CLASSES[$1]: ${LR:-LONGRETURN: not-run} | ${TS:-T1_SEED: not-run} (bank-only; the gemma verdict is gemma_compare)" ;;
  esac
  case $1 in m8g|m4g|mkg)
    # the disc face prints its verdict arm on the LEG_VERDICT line too
    # (the r278 fix gate, now a battery stage: red=0 = the windowed
    # Triton lane served the disc's rides clean)
    echo "DISC_FACE[$1]: $(grep -h '^P274_MKG_DISC' "$P/$1/disc.out" 2>/dev/null || echo 'no disc line')" ;;
  esac
  case $1 in fpc)
    # the override faces print their verdict arms too (census + codeword)
    echo "FP8_CONT_FACE[$1]: $(grep -h '^R299_CODEWORD' "$P/$1/codeword.out" 2>/dev/null | tail -1) $(grep -h 'act_' "$P/$1/markers.txt" 2>/dev/null | tr '\n' ' ')" ;;
  esac
}
run_one() {  # $1 = leg name -- one leg inside its verdict lines
  local F0=$GATE_FAIL
  case $1 in
    compare) gemma_compare ;;
    ctrl|m8q|m4q|mkq|lmc|fpc|gref|m8g|m4g|mkg|g0) "leg_$1" ;;
    *) echo "UNKNOWN_LEG $1 (ctrl|m8q|m4q|mkq|lmc|fpc|gref|m8g|m4g|mkg|g0|compare)"; GATE_FAIL=$((GATE_FAIL+1)) ;;
  esac
  leg_verdict "$1" "$F0"
}
state_of() {  # $1 = leg -> GREEN | RED | NOT-RUN (latest verdict line in this battery's bank)
  local line
  line=$(grep -E " $1 green=[01] failed_checks=[0-9]+$" "$P/_battery/leg_verdicts.txt" 2>/dev/null | tail -1)
  case $line in
    *" green=1 "*) echo GREEN ;;
    *" green=0 "*) echo RED ;;
    *) echo NOT-RUN ;;
  esac
}

if [ $# -gt 0 ]; then
  for LEG in "$@"; do run_one "$LEG"; done
else
  # full battery (r264/r271 order: gemma first -- the fix's validation,
  # the disc faces on every gemma MX lane -- then the qwen side, re-
  # certified because the bridge bytes changed): gref gates the P-C2
  # init refusal (kept by r278); the gemma MX legs gate disc red=0 +
  # shape + skin + posture and are bank-only per leg on the longprobe
  # classes + the comparative gemma_compare verdict after the g0 native
  # control; the qwen legs gate ABSOLUTE (clean baseline); the lmc leg
  # gates the P-H interop feature (knob-free).
  run_one gref; run_one m8g; run_one m4g; run_one mkg; run_one g0
  run_one compare
  run_one ctrl; run_one m8q; run_one m4q; run_one mkq; run_one lmc; run_one fpc
fi

# whole-battery kernel health (r264): nothing between/after legs either
: > "$P/_battery/markers.txt"
sleep 22
khealth "$P/_battery" "$GATE_K0" battery

# the certificate precondition (standing directive 2026-11-27): the gemma MX
# lanes + LMCache all green, and with them the rest of the battery.
# The marker NAME R264_CERT_PRECONDITION is law-pinned (CLAUDE.local.md
# Law 11 greps exactly this form) -- do not rename it per-run.
PRE_OK=1
REQ=""; REST=""
for l in m8g m4g mkg lmc; do REQ="$REQ $l:$(state_of $l)"; done
for l in gref g0 compare ctrl m8q m4q mkq fpc; do REST="$REST $l:$(state_of $l)"; done
for l in m8g m4g mkg lmc gref g0 compare ctrl m8q m4q mkq fpc; do
  [ "$(state_of $l)" = GREEN ] || PRE_OK=0
done
[ "$GATE_FAIL" = 0 ] || PRE_OK=0
echo "R264_CERT_PRECONDITION gemma_mx+lmcache=[$REQ ] rest=[$REST ] gate_fail=$GATE_FAIL -> $([ "$PRE_OK" = 1 ] && echo CERT_CUT_ALLOWED || echo CERT_CUT_BLOCKED)"

cd "$P"
find . -type f \( -name "*.out" -o -name "*.txt" -o -name "*.json" -o -name "*.sha256" -o -name "serve.log" -o -name "metrics.txt" -o -name "native_telemetry.txt" -o -name "longreturn_summary.txt" \) -exec sha256sum {} \; > SHA256SUMS
echo "LEG_ARTIFACTS $P"
echo "R301_GATE_END $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG fork_sha=$FORK_SHA bank=$P gate_fail=$GATE_FAIL cert_cut=$([ "$PRE_OK" = 1 ] && echo ALLOWED || echo BLOCKED)"
if [ "$GATE_FAIL" = 0 ] && [ "$PRE_OK" = 1 ]; then
  echo "P649_CERT32_GATE_COMPLETE -- PASS (analysis/bank next)"
else
  echo "P649_CERT32_GATE_COMPLETE -- GATE_FAIL=$GATE_FAIL (fix before cert)"
fi
if [ "$GATE_FAIL" -gt 0 ]; then exit 1; fi
exit 0
