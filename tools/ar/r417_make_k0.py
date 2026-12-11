"""r417_make_k0.py -- derive the FORK MTP-OFF ablation runner (r417_fork_k0.sh)
from the FORK champion control runner (r417_fork_control.sh).

Transcription-free derivation (the r409b/r413 law): every replacement is a
count-asserted exact-substring edit -- a needle found the wrong number of
times REFUSES (the vacuous-needle refusal), so the derived runner differs
from its parent by exactly the enumerated delta:

  D= leg dir            r417_fork_control -> r417_fork_k0
  restore in-flight flag r417c_ -> r417k_ (3 sites)
  gate prefix           R417C_ -> R417K0_ (32 sites incl. the header list)
  preflight message     "the upstream window's restore" -> "the prior
                        window's restore" (the k0 cell follows the
                        champion window, not the upstream one)
  log prefix            [r417c] -> [r417k]
  THE ABLATION          ARC_SPEC=3 -> ARC_SPEC=0 (MTP off; every other
                        champion knob byte-identical)
  pybench tag           fc -> fk0
  header                the first 4 comment lines re-titled

Usage: python tools/ar/r417_make_k0.py  (writes tools/ar/r417_fork_k0.sh,
prints the delta census; exit 1 on any count mismatch)
"""

import difflib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "r417_fork_control.sh"
DST = HERE / "r417_fork_k0.sh"

OLD_HEAD = (
    "# r417_fork_control.sh -- the FORK side of the r417 same-day A/B values\n"
    "# comparison: the certified champion image (vllm-arc:v0.30.0-b70-cert32)\n"
    "# booted at the champion posture (XPU graphs, MTP k3 probabilistic,\n"
    "# LMCache on, fp8_e4m3 KV, GMU 0.8, maxlen 262144, MNBT 8192, maxseqs 64)\n"
)
NEW_HEAD = (
    "# r417_fork_k0.sh -- the FORK MTP-OFF ablation of the r417 same-day A/B:\n"
    "# the certified champion image (vllm-arc:v0.30.0-b70-cert32) booted at the\n"
    "# champion posture with ONE knob changed (ARC_SPEC=0 -- MTP off; XPU\n"
    "# graphs, LMCache on, fp8_e4m3 KV, GMU 0.8, maxlen 262144, MNBT 8192, maxseqs 64)\n"
)

# (old, new, expected count)
EDITS = [
    (OLD_HEAD, NEW_HEAD, 1),
    ("D=/root/build/r417_fork_control\n", "D=/root/build/r417_fork_k0\n", 1),
    ("r417c_restore_in_flight", "r417k_restore_in_flight", 3),
    ("R417C_", "R417K0_", 32),
    (
        "the upstream window's restore must land first",
        "the prior window's restore must land first",
        1,
    ),
    ("[r417c] ", "[r417k] ", 1),
    ("ARC_SPEC=3 ", "ARC_SPEC=0 ", 1),
    ("arc_pybench.py fc ", "arc_pybench.py fk0 ", 1),
]


def main() -> int:
    src = SRC.read_bytes().decode("utf-8")
    if "\r" in src:
        print("REFUSE: CR byte in the source runner")
        return 1
    out = src
    for old, new, want in EDITS:
        n = out.count(old)
        if n != want:
            print(f"REFUSE: needle {old!r} found {n}x (expected {want})")
            return 1
        out = out.replace(old, new)
    DST.write_bytes(out.encode("utf-8"))
    diff = list(
        difflib.unified_diff(
            src.splitlines(),
            out.splitlines(),
            "r417_fork_control.sh",
            "r417_fork_k0.sh",
            lineterm="",
            n=0,
        )
    )
    changed = [ln for ln in diff if ln[:1] in "-+" and ln[:3] not in ("+++", "---")]
    print("R417_K0_DERIVED", DST.name, "lines", len(out.splitlines()))
    for old, _new, want in EDITS:
        print(f"  EDIT x{want}: {old.splitlines()[0][:78]!r}")
    print(f"R417_K0_DELTA changed_lines={len(changed)}")
    for ln in diff:
        print(ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
