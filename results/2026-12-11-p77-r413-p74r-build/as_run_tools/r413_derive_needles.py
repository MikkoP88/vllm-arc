#!/usr/bin/env python3
"""r413 - the p74r needle-set DERIVATION (the r397 law: the set is
DERIVED against the actual committed bytes, never asserted).

The p74r candidate image = p74q + the 1-FILE lmcint kit overlay (the
detector) of the 166e69b8f10557c14e3796fff67d6f8352dff0e8 content
commit (PR #398, the r412 ninth-defect fix). The r412 commit changed
exactly ONE vllm_gaudi file: lmc_kvfmt_detector.py (md5 bc109e47 ->
ed68d379, 113 -> 155 lines); the adapter is BYTE-IDENTICAL to the p74q
content commit 5b724a4f (verified by this script against the
materialized bytes).

This script mechanically:
  1. parses the r411 ship tool's 236-pin needle set (needA/needD/
     GONEA/GONED lines, shlex-split -- the same parse discipline the
     tool-pair consistency gate rides),
  2. re-derives every needle's count against BOTH detector generations
     (the p74q bytes 5b724a4f and the r412 bytes 166e69b8): the
     carried forms keep their expected counts, the stale forms (the
     r410-era detector forms the r412 fix replaced) become the NEW
     GONED refusal set,
  3. verifies the adapter needles carry at IDENTICAL counts (the file
     is byte-identical -- proven, not assumed),
  4. verifies every GONE form (16 adapter + 4 p74p-era detector, the
     carried set) is STILL absent from the r412 bytes,
  5. proves every NEW r412 detector form: count_new == expected AND
     count_old == 0 -- the r411 derive-defect law (a needle absent from
     BOTH generations discriminates nothing; hand-authored needles are
     proven, never trusted),
  6. proves every NEW GONED form: count_new == 0 AND count_old >= 1
     (present in the era it discriminates),
  7. computes the stale-image refusal arithmetic mechanically: what a
     p74q-bytes tarball fails (missing new + stale-present) and what a
     p74p-bytes tarball fails (worse, across both files),
  8. emits the splice blocks for the r413 tool pair: the bash needD/
     GONED lines and the python FORMS_DE/GONE_FORMS_DE tuples -- the
     tool-pair consistency law (the same set in both tools).

Inputs: five materialized blob files (the adapter + detector at the
p74p, p74q, and r412 content commits -- materialized by git show in the
caller; this script never shells out). Output: the emitted blocks +
the derivation report to the caller's temp dir (banked with the leg as
the derivation records).
"""

import os
import shlex
import sys
import tempfile

# env-derived, never a hard-coded user path (law 8: identities stay out
# of tracked bytes); under the MSYS shell gettempdir() resolves to the
# materialization dir the caller's git show wrote into.
D = os.path.join(tempfile.gettempdir(), "r413derive")
R411_SHIP = r"C:\Projects\vllm-arc\tools\ar\r411_ship_p74q.sh"


def rd(p):
    with open(p, "rb") as fh:
        return fh.read()


def cnt(data, form):
    return data.count(form.encode("utf-8"))


def parse_r411_lines():
    """The 236-pin set from the r411 ship tool, shlex-split: each
    needle line yields (kind, count_or_None, form, label)."""
    out = []
    with open(R411_SHIP, encoding="utf-8", newline="") as fh:
        for raw in fh:
            st = raw.strip()
            for kind in ("needA", "needD", "GONEA", "GONED"):
                if st.startswith(kind + " "):
                    parts = shlex.split(st)
                    if kind.startswith("need"):
                        # parts = [kind, count, form, label]
                        out.append((kind, int(parts[1]), parts[2], parts[3]))
                    else:
                        # parts = [kind, form, label] (no count)
                        out.append((kind, None, parts[1], parts[2]))
                    break
    return out


def main():
    ad_new = rd(D + r"\adapter_r412.py")
    ad_p74q = rd(D + r"\adapter_p74q.py")
    ad_p74p = rd(D + r"\adapter_p74p.py")
    de_new = rd(D + r"\detector_r412.py")
    de_p74q = rd(D + r"\detector_p74q.py")
    de_p74p = rd(D + r"\detector_p74p.py")

    # 0) the byte law: the adapter is byte-identical p74q -> r412
    assert ad_new == ad_p74q, "adapter drifted p74q -> r412 (the overlay is 1 file)"

    # the NEW r412 detector needle candidates (label, form, expected_new_count)
    NEW_DE = [
        ("the r412 ninth-defect comment head",
         "arc r412 (the ninth defect, located live at r394g): the", 1),
        ("the r412 register-time recovery cite",
         "initialize_kvcaches_ptr ->", 1),
        ("the r412 recovery op cite",
         "attempt_permute_to_contiguous_view, gpu_connectors.py:145)", 1),
        ("the r412 recovery law line",
         "re-sorts the strided kit views BEFORE discover() ever sees", 1),
        ("the r412 sort-move line",
         "descending stride sort moves NH dim-2 -> dim-1", 1),
        ("the r412 nh2 flag",
         "_nh2 = int(_s[1]) == 2 * _hs", 1),
        ("the r412 nh1 flag",
         "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1", 1),
        ("the r412 disjunction gate",
         "and (_nh2 or _nh1):", 1),
        ("the r412 metadata-only canonicalization",
         "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]", 1),
        ("the r412 recovered-form tag",
         '_form = "dim1rec"', 1),
        ("the r412 announce form= tail",
         'f"form={_form})",', 1),
        ("the r412 honest-correction note head",
         "(r412 correction: this note originally", 1),
        ("the r412 honest-correction tail",
         "the register-time recovery proved otherwise,", 1),
        ("the r412 header dim-2 line",
         "NH at dim 2 (the view", 1),
        ("the r412 header dim-1 line",
         "NH at dim 1 (the", 1),
        ("the r412 header canonicalization line",
         "dim-1 form back with a metadata-only permute", 1),
        ("the r412 header residual-reshape law",
         "residual reshape canonicalization only ever sees contiguous", 1),
        ("the r412 nh2-keeps-triple law",
         "_nh2 keeps the r410 triple", 1),
        ("the r412 order law line",
         "A contiguous dim-1 form satisfies BOTH flags; _nh2", 1),
    ]

    report = []
    fail = 0

    # 1-3) re-derive the r411 set against both generations
    carried_ad, carried_de, stale_de = [], [], []
    gone_ad, gone_de = [], []
    for kind, n, form, label in parse_r411_lines():
        if kind == "needA":
            got = cnt(ad_new, form)
            if got != n:
                report.append("  - ADAPTER DRIFT: {} count {} != {} ({!r})"
                              .format(label, got, n, form))
                fail += 1
            else:
                carried_ad.append((n, form, label))
        elif kind == "needD":
            got_new = cnt(de_new, form)
            got_old = cnt(de_p74q, form)
            if got_new == n and got_old == n:
                carried_de.append((n, form, label))
            elif got_new == 0 and got_old == n:
                stale_de.append((form, label))
            else:
                report.append("  - DETECTOR UNCLASSIFIED: {} new={} old={} "
                              "expected {} ({!r})".format(
                                  label, got_new, got_old, n, form))
                fail += 1
        elif kind == "GONEA":
            got = cnt(ad_new, form)
            if got != 0:
                report.append("  - STALE ADAPTER FORM RESURFACED: {} count {}"
                              .format(label, got))
                fail += 1
            else:
                gone_ad.append((form, label))
        else:  # GONED
            got = cnt(de_new, form)
            if got != 0:
                report.append("  - STALE DETECTOR FORM RESURFACED: {} count {}"
                              .format(label, got))
                fail += 1
            else:
                gone_de.append((form, label))

    # 5) prove every NEW r412 form: expected count in the new bytes,
    #    ZERO in the p74q bytes (the vacuous-needle refusal)
    new_de_ok = []
    for label, form, want in NEW_DE:
        got_new = cnt(de_new, form)
        got_old = cnt(de_p74q, form)
        if got_new == want and got_old == 0:
            new_de_ok.append((want, form, label))
        else:
            report.append("  - NEW FORM WRONG: {} new={} (want {}) old={} "
                          "-- {!r}".format(label, got_new, want, got_old, form))
            fail += 1

    # 6) every NEW GONED form (the stale_de set derived above): prove it
    #    discriminates (0 in new, >= 1 in p74q)
    for form, label in stale_de:
        assert cnt(de_p74q, form) >= 1

    # 7) the stale-image refusal arithmetic, mechanical
    p74q_missing = sum(1 for _, form, _ in new_de_ok if cnt(de_p74q, form) == 0)
    p74q_stale = len(stale_de)
    # p74p detector failures: the carried+new needD needles missing from
    # the p74p bytes + the GONED forms present in the p74p bytes
    p74p_missing_de = sum(
        1 for _, form, _ in carried_de + new_de_ok if cnt(de_p74p, form) == 0)
    p74p_stale_de = sum(
        1 for form, _ in gone_de + stale_de if cnt(de_p74p, form) >= 1)
    # p74p adapter failures (the r411-proven class, re-proven here)
    p74p_missing_ad = sum(1 for n, form, _ in carried_ad if cnt(ad_p74p, form) != n)
    p74p_stale_ad = sum(1 for form, _ in gone_ad if cnt(ad_p74p, form) >= 1)

    # 8) emit the splice blocks
    def q(s):
        return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'

    bash_lines = []
    for n, form, label in carried_de:
        bash_lines.append("needD {} {} {}".format(n, q(form), q(label)))
    bash_lines.append("# the NEW r412 detector forms (the ninth-defect fix -- "
                      "proven new=expected/old=0 by this derivation)")
    for n, form, label in new_de_ok:
        bash_lines.append("needD {} {} {}".format(n, q(form), q(label)))
    bash_lines.append("# the stale-kit refusals: the p74p-era + the NEW "
                      "p74q-era forms PROVEN GONE (a tarball of the p74p or "
                      "p74q bytes -- or any pre-r412 kit -- fails HERE)")
    for form, label in gone_de:
        bash_lines.append("GONED {} {}".format(q(form), q(label)))
    for form, label in stale_de:
        bash_lines.append("GONED {} {}".format(q(form), q(label)))

    py_lines = ["FORMS_DE = ["]
    for n, form, label in carried_de + new_de_ok:
        py_lines.append("    ({}, {!r}, {}),".format(q(label), form, n))
    py_lines.append("]")
    py_lines.append("GONE_FORMS_DE = [")
    for form, label in gone_de + stale_de:
        py_lines.append("    ({}, {!r}),".format(q(label), form))
    py_lines.append("]")

    with open(D + r"\emitted_detector_bash.txt", "w", newline="\n") as fh:
        fh.write("\n".join(bash_lines) + "\n")
    with open(D + r"\emitted_detector_python.txt", "w", newline="\n") as fh:
        fh.write("\n".join(py_lines) + "\n")

    total_pos = len(carried_ad) + len(carried_de) + len(new_de_ok)
    report.insert(0, "== r413 needle derivation report")
    report.insert(1, "   adapter carried: {} needles at identical counts "
                "(byte-identical file proven)".format(len(carried_ad)))
    report.insert(2, "   detector carried: {} / stale->GONED: {} / new r412: "
                "{}".format(len(carried_de), len(stale_de), len(new_de_ok)))
    report.insert(3, "   GONE carried: {} adapter + {} detector; NEW GONED: "
                "{} (p74q-era)".format(len(gone_ad), len(gone_de), len(stale_de)))
    report.insert(4, "   total positive pins: {} (adapter {} + detector "
                "{}); total GONE: {} (adapter {} + detector {})".format(
                    total_pos, len(carried_ad), len(carried_de) + len(new_de_ok),
                    len(gone_ad) + len(gone_de) + len(stale_de),
                    len(gone_ad), len(gone_de) + len(stale_de)))
    report.insert(5, "   stale-image refusal arithmetic (mechanical):")
    report.insert(6, "     a p74q-bytes tarball fails: {} missing + {} "
                "stale-present (detector)".format(p74q_missing, p74q_stale))
    report.insert(7, "     a p74p-bytes tarball fails: detector {} missing + "
                "{} stale-present; adapter {} missing + {} stale-present".format(
                    p74p_missing_de, p74p_stale_de,
                    p74p_missing_ad, p74p_stale_ad))
    for label, form, want in NEW_DE:
        if (want, form, label) not in new_de_ok:
            pass  # already reported as a failure above
    print("\n".join(report))
    print("R413_DERIVE_{}".format("OK" if fail == 0 else "FAIL ({})".format(fail)))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
