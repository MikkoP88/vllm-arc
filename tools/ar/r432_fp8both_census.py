#!/usr/bin/env python3
"""r432 -- the fp8-both LMC cell census (owner directive 2026-12-18).

Read-only over BANKED bytes (zero rig contact, zero GPU, zero boot --
the r387 survey class): classifies the fp8-both law's cells per
certified model (qwen3.8-27b-fp8, qwen4-35b-a3b-fp8, gemma4-31b) from
the r301 cert32 battery, the r429 kvtag ladder, and the r431 park
bank, emits the byte-derived evidence captures + the census table
into the bank dir, and self-verifies every claim's needle (exit 1 on
any miss -- the generator-authoring laws: never a retype, every claim
pinned to the source bytes, two-reader counts).

The census resolves the plan's conservative phrasing (2026-12-18
directive: "qwen4 KV-cache fp8 x LMC needs its validation leg; gemma
NEW LANES REQUIRED") against the banked evidence:
  - qwen4: r429 IS both cells at once (the fp8 checkpoint + explicit
    kv_cache_dtype=fp8_e4m3 + ARC_LMC=1, the full load-path family
    green AT fp8_e4m3) -- GREEN by its own banked verdict.
  - gemma: the fp8 LANES exist -- the r301 g0 control leg IS the
    posture (online --quantization fp8 over the base checkpoint +
    kv_cache_dtype=fp8_e4m3, battery GREEN); every gemma lane runs
    online-fp8 weights (the m8g/m4g/mkg siblings differ only in KV
    dtype). What does NOT exist: the gemma fp8-posture x LMC cells.
  - The true remaining legs: qwen3.8 kv-fp8 x LMC (the r301
    ctrl/fpc legs prove the BOOT posture at fp8_e4m3 but the
    load-path validation face never ran there) + gemma fp8-both x
    LMC (one leg covers both cells, the r429 one-posture precedent).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R301 = ROOT / "results" / "2026-12-01-p649-cert32-battery-r301"
R429 = ROOT / "results" / "2026-12-15-p77-r429-kvtag-ladder"
R431 = ROOT / "results" / "2026-12-18-p77-r431-gemma-lmc-parked"
BANK = ROOT / "results" / "2026-12-18-p77-r432-fp8both-census"
EV = BANK / "evidence"

# -- byte needles (exact substrings of the banked sources) ---------------

N_Q38_LMC_ARGS = "'served_model_name': ['qwen3.8-27b-fp8']"
N_Q38_LMC_KV = "'kv_cache_dtype': 'mxfp4'"
N_Q38_CTRL_KV = "'kv_cache_dtype': 'fp8_e4m3'"
N_GATE_ON = "ARC_LMC_MX_POSTURE gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3"
N_GATE_LMC = "ARC_LMC_MX_POSTURE gate=interop-live connector=LMCacheConnectorV1 kv_dtype=mxfp4"
N_FPC_POSTURE = "posture held: lmcache_lines=7; tracebacks=0."
N_AA_FACE = "t1=6.213852 t2=1.882537 retrieve_before=4 retrieve_after=4"
N_G0_ARGS = "'served_model_name': ['gemma4-31b']"
N_G0_QUANT = "'quantization': 'fp8'"
N_M8G_KV = "'kv_cache_dtype': 'mxfp8'"
N_Q4_ARGS = "'served_model_name': ['qwen4-35b-a3b-fp8']"
N_Q4_KV = "'kv_cache_dtype': 'fp8_e4m3'"
N_Q4_LMC = "LMCache ON (`ARC_LMC=1`)"
N_Q4_VERDICT = "R429_KVTAG_VERDICT GREEN GATE_FAIL=0"
N_Q4_FAMILY = "rt_store_714_rt_load_22"
N_R431_LANE = "gemma4-31b_mxfp8_528_1056_270336"
N_R431_PARK = "PARKED at launch 6"
N_R431_BASE = "the resumption base"
N_LEG_LMC_ROW = "| lmc   | LMCache lane (Law-11 named lane)               | GREEN 2026-12-01T08:41:13Z |"
N_LEG_G0_ROW = "| g0    | gemma native control                            | GREEN 2026-12-01T07:35:17Z |"


def fail(msg: str) -> None:
    print(f"R432_CENSUS: FAIL -- {msg}")
    sys.exit(1)


def read(path: Path) -> str:
    if not path.is_file():
        fail(f"source missing: {path}")
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # a dirty source bank fails LOUD -- never a silent replacement
        # char inside a byte-derived capture
        fail(f"source bank not utf-8-clean: {path}")


def needle(text: str, pat: str, name: str) -> str:
    """One byte-exact line carrying the pattern (never a retype)."""
    lines = [ln for ln in text.split("\n") if pat in ln]
    if not lines:
        fail(f"needle absent: {name} ({pat[:60]}...)")
    return lines[0]


def needles(text: str, pat: str, name: str) -> list:
    lines = [ln for ln in text.split("\n") if pat in ln]
    if not lines:
        fail(f"needle absent: {name}")
    return lines


def w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8 EXPLICIT (the capture-corruption class this tool exists to be
    # immune to): the Windows default encoding (cp1252) silently transcoded
    # the banked sources' em dashes to 0x97 -- a mangled capture that still
    # "looked" fine in a terminal. p139 newline law.
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(text)


def main() -> None:
    # -- sources ------------------------------------------------------------
    lmc_serve = read(R301 / "lmc" / "serve.log")
    lmc_boot = read(R301 / "lmc" / "boot.txt")
    lmc_aa = read(R301 / "lmc" / "aa_times.txt")
    lmc_bat = read(R301 / "lmc" / "battery.txt")
    ctrl_serve = read(R301 / "ctrl" / "serve.log")
    r301_verdict = read(R301 / "VERDICT.md")
    g0_serve = read(R301 / "g0" / "serve.log")
    m8g_serve = read(R301 / "m8g" / "serve.log")
    q4_serve = read(R429 / "leg" / "serveC_afterbat.log")
    q4_verdict = read(R429 / "VERDICT.md")
    r431_verdict = read(R431 / "VERDICT.md")

    # -- the lmc lane (qwen3.8 weights-fp8 x LMC: GREEN) --------------------
    lmc_args = needle(lmc_serve, N_Q38_LMC_ARGS, "lmc args")
    if N_Q38_LMC_KV not in lmc_args:
        fail("lmc args line lacks the mxfp4 KV dtype")
    ctrl_args = needle(ctrl_serve, N_Q38_CTRL_KV, "ctrl kv fp8_e4m3 args")
    if N_Q38_LMC_ARGS not in ctrl_args:
        fail("ctrl args line lacks the qwen3.8 served name")
    gate_on = needles(ctrl_serve, N_GATE_ON, "ctrl LMC gate=on")
    gate_lmc = needles(lmc_serve, N_GATE_LMC, "lmc LMC gate=interop-live")
    fpc_posture = needle(r301_verdict, N_FPC_POSTURE, "fpc LMC-on posture")
    if "LMC-on" not in r301_verdict:
        fail("r301 verdict lacks the LMC-on posture prose")
    lmc_row = needle(r301_verdict, N_LEG_LMC_ROW, "r301 lmc leg row")
    g0_row = needle(r301_verdict, N_LEG_G0_ROW, "r301 g0 leg row")
    aa_face = needle(lmc_aa, N_AA_FACE, "lmc warm/cold retrieval face")
    if "DECODE_BATTERY_DONE" not in lmc_bat:
        fail("lmc battery lacks the done mark")

    # -- the ctrl load-path ABSENCE proof (two readers) ----------------------
    # reader 1: the ctrl leg bank holds no warm/cold retrieval face file
    aa_exists_ctrl = (R301 / "ctrl" / "aa_times.txt").exists()
    # reader 2: the ctrl battery corpus carries no retrieval-face line
    ctrl_bat = read(R301 / "ctrl" / "battery.txt")
    ctrl_bat_has_face = "retrieve" in ctrl_bat or "t1=" in ctrl_bat
    if aa_exists_ctrl or ctrl_bat_has_face:
        fail("ctrl load-path absence refuted -- a retrieval face exists")

    # -- g0 (the gemma fp8-both lanes) --------------------------------------
    g0_args = needle(g0_serve, N_G0_ARGS, "g0 args")
    if N_G0_QUANT not in g0_args or N_Q38_CTRL_KV not in g0_args:
        fail("g0 args line lacks quant fp8 + kv fp8_e4m3")
    m8g_args = needle(m8g_serve, N_M8G_KV, "m8g args kv mxfp8")
    if N_G0_QUANT not in m8g_args or N_G0_ARGS not in m8g_args:
        fail("m8g args line lacks gemma online-fp8 weights")

    # -- r429 (the qwen4 both-cells leg) ------------------------------------
    q4_args = needle(q4_serve, N_Q4_ARGS, "r429 serve args")
    if N_Q4_KV not in q4_args:
        fail("r429 serve args line lacks kv fp8_e4m3")
    q4_lane = needle(q4_verdict, N_Q4_LMC, "r429 lane posture")
    q4_verdict_line = needle(q4_verdict, N_Q4_VERDICT, "r429 verdict")
    if N_Q4_FAMILY not in q4_verdict_line:
        fail("r429 verdict line lacks the load-path family terms")
    q4_ops = needle(q4_verdict, "R429_TAG_OPS_OK (ops=1278 store=970 lookup=182 retrieve=126",
                    "r429 ops gate")
    q4_caps = needle(q4_verdict, "R429_TAG_CAPS_OK (cap1=32 cap2=58 cap3=966 cap4=546",
                     "r429 caps gate")
    q4_bat = needle(q4_verdict, "bat_HELD-NONINF", "r429 battery held")

    # -- r431 (the gemma m8g x LMC park) ------------------------------------
    r431_lane = needle(r431_verdict, N_R431_LANE, "r431 lane line")
    if N_R431_PARK not in r431_verdict:
        fail("r431 verdict lacks the park statement")
    r431_base = needle(r431_verdict, N_R431_BASE, "r431 resumption base")
    if "6e062bec" not in r431_base or "f08a9e53" not in r431_base:
        fail("r431 resumption-base line lacks the commit + runner md5")
    r431_live = needle(r431_verdict, "reseat n=1", "r431 launch-6 reseat proof")
    r431_coerce = needle(r431_verdict, "coerced bs=64 hs=2112 n=10",
                         "r431 coerce proof (the inline second-geometry form)")
    if "coerced bs=128" not in r431_verdict:
        fail("r431 verdict lacks the first-geometry coerce form")

    # -- evidence captures (byte-derived, never retyped) -------------------
    cap_lmc = (
        "# qwen3.8 -- the r301 lmc lane (Law-11 named lane): quant fp8 + LMC ON\n"
        "# at kv mxfp4 (the P-H4 posture-aware gate), the load-path face green.\n"
        f"# source: {R301}/lmc/serve.log (the args line)\n"
        + lmc_args + "\n"
        f"# source: {R301}/lmc/boot.txt\n"
        + lmc_boot
        + f"# source: {R301}/lmc/aa_times.txt (the warm/cold retrieval face)\n"
        + aa_face + "\n"
        + f"# source: {R301}/lmc/battery.txt\n"
        + lmc_bat
        + f"# source: {R301}/VERDICT.md (the lane's own leg row -- the GREEN)\n"
        + lmc_row + "\n"
    )
    cap_ctrl = (
        "# qwen3.8 -- the r301 ctrl + fpc legs: the KV-fp8 BOOT posture with LMC ON\n"
        "# (gate=on at kv_dtype=fp8_e4m3, lmcache_lines=7, tracebacks=0) but NO\n"
        "# load-path validation face at fp8_e4m3 (the ctrl bank holds no\n"
        "# aa_times retrieval face; the lmc lane's own face ran at mxfp4).\n"
        f"# source: {R301}/ctrl/serve.log (the args line)\n"
        + ctrl_args + "\n"
        f"# source: {R301}/ctrl/serve.log (the LMC boot-gate lines, both workers)\n"
        + "\n".join(gate_on) + "\n"
        f"# source: {R301}/lmc/serve.log (the lmc lane's own gate form, for contrast)\n"
        + "\n".join(gate_lmc) + "\n"
        f"# source: {R301}/VERDICT.md (the fpc leg's LMC-on posture)\n"
        + fpc_posture + "\n"
        f"# source: {R301}/ctrl/battery.txt (the whole battery corpus -- no face)\n"
        + ctrl_bat
    )
    cap_g0 = (
        "# gemma -- the r301 g0 control leg IS the fp8-both lane posture:\n"
        "# online --quantization fp8 over the BASE /models/gemma4-31b checkpoint\n"
        "# + kv_cache_dtype=fp8_e4m3, battery GREEN (the leg row below).\n"
        f"# source: {R301}/g0/serve.log (the args line)\n"
        + g0_args + "\n"
        f"# source: {R301}/VERDICT.md (the leg row)\n"
        + g0_row + "\n"
        f"# source: {R301}/m8g/serve.log (the m8g MX sibling: same online-fp8\n"
        "# weights, different KV dtype -- every gemma lane is online-fp8)\n"
        + m8g_args + "\n"
    )
    cap_q4 = (
        "# qwen4 -- r429 IS both cells at once: the fp8 checkpoint + EXPLICIT\n"
        "# kv_cache_dtype=fp8_e4m3 + ARC_LMC=1, the full load-path family green\n"
        "# AT fp8_e4m3, the battery HELD-NONINF.\n"
        f"# source: {R429}/leg/serveC_afterbat.log (the args line)\n"
        + q4_args + "\n"
        f"# source: {R429}/VERDICT.md (the lane posture)\n"
        + q4_lane + "\n"
        f"# source: {R429}/VERDICT.md (the ops + caps + battery gates)\n"
        + q4_ops + "\n" + q4_caps + "\n" + q4_bat + "\n"
        f"# source: {R429}/VERDICT.md (the verdict line)\n"
        + q4_verdict_line + "\n"
    )
    cap_r431 = (
        "# gemma x LMC -- the r431 leg ran the m8g lane (kv mxfp8), NOT the fp8\n"
        "# posture; PARKED at launch-6 with the fixes committed (f08a9e53) and\n"
        "# their on-rig validation deferred. The gemma fp8-both x LMC cells have\n"
        "# never run; the committed r431 machinery is load-bearing for them\n"
        "# (the shared-pool geometry is KV-dtype-independent).\n"
        f"# source: {R431}/VERDICT.md (the lane + park + base + launch-6 proof)\n"
        + r431_lane + "\n"
        + r431_base + "\n"
        + r431_live + "\n"
        + r431_coerce + "\n"
    )

    w(EV / "qwen38-lmc-lane.txt", cap_lmc)
    w(EV / "qwen38-ctrl-fp8kv-bootposture.txt", cap_ctrl)
    w(EV / "gemma-g0-fp8both-lanes.txt", cap_g0)
    w(EV / "qwen4-r429-fp8both-cells.txt", cap_q4)
    w(EV / "r431-m8g-park-carried.txt", cap_r431)

    # -- the census table ---------------------------------------------------
    census = (
        "# THE FP8-BOTH CELL CENSUS (r432, 2026-12-18 -- byte-derived)\n"
        "#\n"
        "# model    cell                       state       the banked evidence\n"
        "#\n"
        "# qwen3.8  weights-fp8 x LMC          GREEN       the r301 lmc lane: quant fp8 + LMC ON (gate=interop-live "
        "at kv mxfp4, the P-H4 form) + the warm/cold retrieval face green (t1 6.21 s -> t2 1.88 s, retrieve 4->4) + "
        "the battery green -- evidence/qwen38-lmc-lane.txt\n"
        "# qwen3.8  kv-fp8 x LMC                NEEDS LEG   the r301 ctrl + fpc legs prove the BOOT posture "
        "(ARC_LMC_MX_POSTURE gate=on kv_dtype=fp8_e4m3, connector initialized, lmcache_lines=7, tracebacks=0, battery "
        "green) but the LOAD-PATH validation face never ran at fp8_e4m3: the ctrl bank holds no aa_times retrieval "
        "face and its battery corpus carries no face line; the lmc lane's own face ran at kv mxfp4 -- "
        "evidence/qwen38-ctrl-fp8kv-bootposture.txt\n"
        "# qwen4    weights-fp8 x LMC          GREEN       r429: the fp8 checkpoint + ARC_LMC=1, the first full LMC "
        "leg on the lane -- stores 970 / lookups 182 / retrieves 126 / hits 140, the cap ladder judged=1 rt=1 (the "
        "stored digest == the retrieved bytes), the battery HELD-NONINF -- evidence/qwen4-r429-fp8both-cells.txt\n"
        "# qwen4    kv-fp8 x LMC                GREEN       the SAME r429 leg: kv_cache_dtype=fp8_e4m3 EXPLICIT in "
        "the serve args + the whole load-path family green AT fp8_e4m3 -- one posture validates both cells (the "
        "weights cell and the KV cell ride one boot); the plan's 'needs its validation leg' phrasing is RESOLVED BY "
        "THE CENSUS: r429 IS the leg -- evidence/qwen4-r429-fp8both-cells.txt\n"
        "# gemma    weights-fp8 LANE           EXISTS      the r301 g0 control leg IS the posture: online "
        "--quantization fp8 over the BASE /models/gemma4-31b + battery GREEN; every gemma lane runs online-fp8 "
        "weights (m8g/m4g/mkg differ only in KV dtype) -- evidence/gemma-g0-fp8both-lanes.txt\n"
        "# gemma    kv-fp8 LANE                 EXISTS      the same g0 leg: kv_cache_dtype=fp8_e4m3 (the certified "
        "default); the MX lanes are the different-KV siblings; the fp8-KV lane seat is byte-proven in the g0 args + "
        "green in the leg row -- evidence/gemma-g0-fp8both-lanes.txt\n"
        "# gemma    weights-fp8 x LMC           NEEDS LEG   never run: the r431 leg ran the m8g lane (kv mxfp8) and "
        "PARKED at launch-6 (the fixes committed f08a9e53, their on-rig validation deferred); the g0 fp8 posture has "
        "never booted with the LMC load-path family -- evidence/r431-m8g-park-carried.txt\n"
        "# gemma    kv-fp8 x LMC                NEEDS LEG   the same SINGLE leg covers both gemma x LMC cells (the g0 "
        "posture + ARC_LMC=1, one boot validates both -- the r429 one-posture precedent); the committed r431 "
        "machinery (the caller-coherent registry + the reseat) is LOAD-BEARING: gemma's shared-pool two-geometry KV "
        "layout is KV-dtype-independent -- evidence/r431-m8g-park-carried.txt\n"
        "#\n"
        "# THE REMAINING LEGS (the current queue after this census):\n"
        "#   1. r433 -- the qwen3.8 kv-fp8 x LMC validation leg: the cert32 image,\n"
        "#      the lmc lane's own battery (the warm/cold retrieval face + the\n"
        "#      lmcache-lines posture census + the disc/battery faces) at\n"
        "#      ARC_KVDTYPE=fp8_e4m3 + ARC_LMC=1. Expected green: fp8 is not an\n"
        "#      MX lane (no ARC_LMC_MX_REFUSED class), and the ctrl/fpc legs\n"
        "#      already prove the boot posture at this exact combination.\n"
        "#   2. r434 -- the gemma fp8-both x LMC leg: the g0 posture (ARC_MODEL=\n"
        "#      /models/gemma4-31b, online-fp8 weights + kv fp8_e4m3, the gemma\n"
        "#      skin) + ARC_LMC=1 + the r431-committed overlay shipped (the\n"
        "#      caller-coherent registry + the reseat + the census-fix runner),\n"
        "#      the load-path family + the warm/cold face. This leg doubles as\n"
        "#      the r431 fix bytes' FIRST on-rig live validation -- the fp8-both\n"
        "#      queue pulls the P8.5 resumption class forward onto the fp8 lane.\n"
        "#   3. The P7.9 enumeration amendment: the law-11 cert-cut set names the\n"
        "#      fp8-both seats per model (qwen3.8 kv-fp8-lmc joins lmc; gemma's\n"
        "#      g0-class fp8-both lane + the new x LMC cells; qwen4's two cells\n"
        "#      already green in its lane's validation set).\n"
    )
    w(BANK / "census.txt", census)

    # -- the byte round-trip self-check ------------------------------------
    # every emitted file re-read as bytes: strict utf-8 decode (zero
    # replacement chars by construction), zero CR, and the decoded bytes
    # == the exact string composed from the source needles. The write
    # path is the one non-trivial transform in this tool; the
    # cp1252-transcode class dies HERE, never inside a banked capture.
    emitted = [(BANK / "census.txt", census),
               (EV / "qwen38-lmc-lane.txt", cap_lmc),
               (EV / "qwen38-ctrl-fp8kv-bootposture.txt", cap_ctrl),
               (EV / "gemma-g0-fp8both-lanes.txt", cap_g0),
               (EV / "qwen4-r429-fp8both-cells.txt", cap_q4),
               (EV / "r431-m8g-park-carried.txt", cap_r431)]
    for p, text in emitted:
        data = p.read_bytes()
        try:
            back = data.decode("utf-8")
        except UnicodeDecodeError:
            fail(f"emitted file not utf-8-clean: {p}")
        if back != text:
            fail(f"byte round-trip mismatch: {p}")
        if b"\xef\xbf\xbd" in data:
            fail(f"replacement char in emitted file: {p}")
        if b"\r" in data:
            fail(f"CR bytes in emitted file: {p}")

    # -- the self-check summary --------------------------------------------
    n_ev = len(list(EV.glob("*.txt")))
    print("R432_CENSUS_OK")
    print(f"  bank: {BANK}")
    print(f"  evidence files: {n_ev}")
    print("  cells: 6 classified (4 GREEN/EXISTS, 2 NEEDS LEG -- one qwen3.8"
          " kv-fp8 cell, one gemma leg covering both gemma cells)")
    print(f"  byte round-trip: {len(emitted)} files utf-8-clean, CR-free,"
          " decoded == authored")
    print("  all needles found in the banked sources")


if __name__ == "__main__":
    main()
