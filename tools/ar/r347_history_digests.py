#!/usr/bin/env python3
"""r347 - the history-corpus value-block freeze + standing drift verify.

The r346 census closed the guide corpus; the ONE fork-owned tracked-markdown
class still never value-censused was the history corpus -- CHANGELOG.md +
docs/history/*.md -- deliberately carved out of r346 as "history records
(the r325 convention)". That convention holds only the CLAIMS direction (a
history mention is not a duplicate-site claim needing registry watch); it
never held DRIFT. What the standing laws do watch on these files is
presence/consistency (phase-ledger rows, entry headings, the
ledger-vs-claim direction -- the r313/r322/r323/r324 family) -- no law pins
a single history VALUE site, so a digit in any CHANGELOG bullet or ledger
row could rot silently (the r318 defect class).

The r347 discovery census (2026-12-04) walked every figure token across the
corpus and anchored every occurrence (see the bank); the open class was
never TRUTH, it was DRIFT -- and unlike the guides, this corpus is LIVING by
design: the newest CHANGELOG bullet, the Standing-state paragraph, and the
P6.52 rows of the three history ledgers are legitimately re-told at every
increment's close-out. So this law pins every figure-bearing block of the
history corpus with the r343 count+sha pattern, and the LEGITIMATE re-tells
happen through the conscious --freeze re-splice, exactly the r342 registry's
per-bank re-freeze convention. The per-increment pin DELTA must be exactly
the named living set (see below); anything else is a drift to disposition
before the push.

The living set (the only pins that may legitimately change at a close-out):
- CHANGELOG.md: +1 prose block WHEN the increment's new bullet itself
  carries a figure token (a figure-free bullet adds no pin -- the r347
  landing's own case: its numbers are integer counts, outside the
  DEC/INT_UNIT census net, so only the outer arms watch it) and the
  Standing-state block's sha+count (it is extended, not rewritten). The
  P6.52 heading span line is a heading -- never a block (the r346
  boundary: headings carry only span/identity, the currency/phase-anchor
  domain).
- STATUS_HISTORY.md: the phase-ledger table block's sha (its last row,
  the P6.52 row, is extended in place -- one line, count unchanged).
- MIGRATION_HISTORY.md / TESTING_HISTORY.md: their single table blocks'
  shas (the P6.52-family rows extended in place).
- On a cert cut only: the STATUS_HISTORY cert table block joins the set.
--diff names the delta vs the frozen pins; run it at every re-freeze and
prove the delta == this set.

Block definition: identical to r346 (fence-aware; table = maximal |-run;
prose = maximal non-blank run bounded by blanks/headings/fences/tables;
headings never blocks; figure-bearing = any line carrying a census token).
The walker is INLINED, not imported from r346: a law tool's bytes govern
its own law -- no cross-tool behavior coupling (r346 stays self-contained
against its own pins, this tool against its own).

Modes: default = gate verify (RC 0 clean / RC 1 with the defect list);
--freeze = emit the frozen blocks as of the current tree (the conscious
re-freeze path); --diff = print the pin deltas vs the frozen block (the
living-set proof at every re-freeze).

r349: this law also cross-pins the GATE's own bytes (FROZEN_GATE below)
- the r348 invocation catch-22 closed (see the FROZEN_GATE comment).
"""

import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# the frozen anchors carry non-ASCII prose bytes; never let the console
# codepage mangle them under a redirect, never let the Windows text layer
# translate newlines -- the --freeze bytes must round-trip spliced into
# this file byte-identical (the r346 lessons)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")

# the census token classes (the r347 discovery run, same as r346):
DEC = re.compile(r"(?<![0-9A-Za-z_.])[0-9]+\.[0-9]+(?![0-9])")
INT_UNIT = re.compile(
    r"(?<![0-9A-Za-z_.])([0-9]{1,3}(?:,[0-9]{3})+|[0-9]{2,})"
    r"(?= ?(?:tok/s|Tok/s|tok|GB|GiB|MB|ms|s\b|%|x\b|×))")


def history_docs():
    """The pinned history set, derived the same way at freeze and verify:
    CHANGELOG.md plus every docs/history/*.md on disk (a new history doc
    enters scan() un-frozen and fires -- the r342 no-unpinned-manifest
    completeness rule)."""
    out = ["CHANGELOG.md"]
    hdir = os.path.join(ROOT, "docs", "history")
    out += sorted(os.path.join("docs", "history", n)
                  for n in os.listdir(hdir) if n.endswith(".md"))
    for rel in out:
        assert os.path.exists(os.path.join(ROOT, rel)), rel
    return out


def figure_line(line):
    return bool(DEC.search(line) or INT_UNIT.search(line))


def walk_blocks(lines):
    """Deterministic block walk. Yields (kind, start, end) 0-based line
    indexes, end exclusive, in file order; figure-bearing blocks only."""
    blocks = []
    in_fence = False
    i, n = 0, len(lines)
    while i < n:
        st = lines[i].lstrip()
        if st.startswith("```") or st.startswith("~~~"):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence:
            i += 1
            continue
        if st.startswith("|"):
            j = i
            while j < n and lines[j].lstrip().startswith("|"):
                j += 1
            blocks.append(("table", i, j))
            i = j
        elif st == "" or st.startswith("#"):
            i += 1  # blank or heading: a boundary, never a block
        else:
            j = i
            while j < n:
                st2 = lines[j].lstrip()
                if (st2 == "" or st2.startswith(("|", "#"))
                        or st2.startswith("```") or st2.startswith("~~~")):
                    break
                j += 1
            blocks.append(("prose", i, j))
            i = j
    out = []
    for kind, a, b in blocks:
        if any(figure_line(lines[k]) for k in range(a, b)):
            out.append((kind, a, b))
    return out


def block_pin(lines, a, b):
    """(anchor, sha, nlines) for one block: the first line's first 48
    chars anchor the block; the sha covers every byte of it."""
    body = "\n".join(lines[a:b])
    return (lines[a][:48],
            hashlib.sha256(body.encode("utf-8")).hexdigest(),
            b - a)


def file_sha(path):
    """The r349 cross-pin helper: sha256 over a standing file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8",
              errors="replace") as fh:
        return fh.read().splitlines()


def scan():
    """The full state: {rel: [(kind, anchor, sha, nlines), ...]}."""
    state = {}
    for rel in history_docs():
        lines = read_lines(rel)
        pins = []
        for kind, a, b in walk_blocks(lines):
            anchor, sha, nl = block_pin(lines, a, b)
            pins.append((kind, anchor, sha, nl))
        state[rel] = pins
    return state


# (generated by --freeze at the r347 landing; see the module docstring)
FROZEN_HISTORY = {
    'CHANGELOG.md': [
        ('prose', '- **the census record** — 1565 mtp tensors re-pr', 'bd78c3b3c74e9792fbdc57dcf05572260fab3c1c7faa19e9df4d8cae193bdefe', 30),
        ('prose', '- **the run-1 RED honest record, and the laws it', 'a256ead991ad06bbf9f03955a9b9582334afc4d682d0b9d873941466cabb3ef8', 65),
        ('prose', '- **the four-run convergence, honestly recorded*', '3328845fdcf254f0d8241d32c6be247da27ced7c1f87369c77d07de05e2ae57c', 38),
        ('prose', '- **a SINGLE-RUN leg under the proven law** — th', '4864f5970637f2e8c866254497e18a4024448833317d175a216078e102cbb111', 58),
        ('prose', '- **run 1 RED GATE_FAIL=8 (2026-12-07T20:32:26Z,', '84b8b39d49157c2aeed34b6abdd9483d1a941bfb9da7a5935e95814106030516', 87),
        ('prose', '- **the source determination (from the artifact ', 'bebcc4f1d4c6e86348ab82ef8de98f638041d7269dc9c09987ff8252d5fe70ea', 50),
        ('prose', '- **the question and the vehicle** — what online', 'f7d0d37762defa1c57359474d3472900e11ae9e08bb2fa732bc983757f436723', 95),
        ('prose', '- **the question and the vehicle** — the max-cap', '77123dad12ee68a4708a5ab078a0fdb6e5272502b51a41796774f7086072d86c', 107),
        ('prose', '- **the question and the vehicle** — the r375 cl', '1a41bf4a766562fd4b2ef0fbf540a5ce188bdf0dcc5bbe9d08e86f8ebde69884', 76),
        ('prose', '- **the question and the vehicle** — the r374 cl', 'bc19d0d1465a9c2be01ddd9fd60215f937825580222f0c15661fbce18e10ca56', 103),
        ('prose', '- **the question and the vehicle** — the r373 cl', '324dc8f1aa00987cc81a773439c413a2c1860089f17138bbb14d4a36330d0f3f', 65),
        ('prose', '- **the question and the vehicle** — can the qwe', 'd51ef85a3fd8787c922437b4418ca57b542f801d4ef5b100f8ae4ac02965e5ec', 57),
        ('prose', '- **the content landing (PR #344 at', 'd04429c544ab8c7b5376428dcac8693ffc12bd41206711e2f1644acb3091b44b', 83),
        ('prose', '- **the form leg (r371, READ-ONLY over the p74d ', '0f244214d7cee8e7bd194e0ad856e29031e556e70802d8de861914ed043001f6', 72),
        ('prose', '- **the A/B leg (r370, no rebuild — the p74d cha', 'aee48a3374887cdc0b264959bc66ecc365aa23f6db197b858eb0e8260813bf21', 61),
        ('prose', '- **the content (PR #339, the `0bb0040a` commit)', '79fb180167becb1f0785a15f2e73fe8310fb6dcabd443e0e8be05dfa9388fd59', 70),
        ('prose', '- **the serve build (r368, PR #337)** — `ARC_PLE', '43dba28a5aaadc0602d4bc3543539fc508178a433b41c683e030d360ad5283ce', 71),
        ('prose', '- **r365** — the fused-kernel scale-differential', 'e9888585f3fe6c64adc5f16ba9d3ad50ee7d8bafd593e0084cfc46d8a981c6c0', 90),
        ('prose', '- **r364** — the P7.4 first serve is GREEN', '154abe4fcf3d5f76fb79329f759c7d2c11c0e04162a465b0631dccf8ecd6a241', 43),
        ('prose', '- **r355** — the P7.2 port landed: **18 donor fi', 'ac0113994a10af91abb41d80bfef7faba24eef7e158a4f873ff7ce3f4ec64f5f', 53),
        ('prose', '- **r354** — every P7.1 question closed by measu', 'b447d1735f19c32dff73362ab52637824246fdbc32a443f06ae5d9e44f6c47fb', 42),
        ('prose', "- **r353** — the owner's second-target-model dir", 'c125418fcb8adaa94872ad4c2a3e63997c9d5294fbc11d7658e891fba46d76fa', 46),
        ('prose', '- **r308/b** — the r293 truth-instrument regress', '7171eb3e6fcc5b33bb8199a209ceb465cac910af00d55835395d227ef573ec13', 169),
        ('prose', '- **r336** — the reports chart/table deep audit ', '2c502e04fef993ea973e384397002ed04b030654c0fbfba5bc2de278baaa3283', 334),
        ('prose', '- **r344** — the residue closure + the skeleton ', 'e2a7bab889064e0aeba218e74b3d5de7cec265b4ddab97f3b8459a933a228791', 54),
        ('prose', '- **r345** — the r325 duplicate-site registry ex', '50ff99453025cb198eb259fccfde0f5ae6406c596b46c987aab40251d5b5a39d', 42),
        ('prose', '- **r346** — the guide-corpus value-block freeze', 'bf75ac6f39d8477ec01aff5deb329f3bbb295693c8e006fa634577ec294c0d96', 57),
        ('prose', 'Standing state: the arc rests — the improvement ', 'a327eaf5bee45895654e35059d567b95154e3cc2f7f4816e9582bfaf1e4b873b', 89),
        ('prose', '- **Phase 4 (the MTP-acceptance × KV-K precision', 'b64561f2714a9e9efa04e76a19a077def1a717ef1356be59c9cfd48df27e548a', 14),
        ('prose', '- **r286 the qwen record-face leg** (PR #228) — ', 'd6f7eb77c3cf7d429702ec1fe1ae791b725327a07893369631d3b4d3a7b83579', 61),
        ('prose', '  `tools/ar/r300_build_cert32.sh`, `cert32_built', '9d29dd1ef6f5200f5ee5ebac099ea9813a927625aba579748b41007b2d61b36a', 61),
        ('prose', 'The fix — all three decode entry points (`mx_dec', 'dfc0ebef06fd9030ec207823482ab1e9f527eeb97c0bb0fa66a85504c0ca6cc1', 13),
        ('prose', 'CORRECTIONS banked with the leg: the r266 note "', '9376b7f5375c4fe988b1baa08d5219a99d5de24e1d478e175615db90dabebd48', 8),
        ('prose', 'The r262 stride fix is proven at the gate: every', '449b38ed60b41182f91051b0e4e592663bbfa81014da3588194580aaf766a1f6', 13),
        ('prose', 'The gate also banked the posture defect that gov', 'dea938e9867c29a20506654bf5a8149557fba1e49abdca2741863aec2c70b79a', 16),
        ('prose', 'Operational: the W14 restore hang is ROOT-CAUSED', 'aeed22d88d71a1fa1484bb6703104e642bf1a9bb1b75cf55bb78801fbd518dde', 8),
        ('prose', 'The decisive leg on `vllm-arc:v0.30.0-b70-cert29', '8e412e238c6b67bc5b1cf2fe9fd3a06bfe87b6f727570910ac4d7d7bb0074dc4', 24),
        ('prose', 'The r255 open-defect repro leg on `vllm-arc:v0.3', '22398fdb0a1cd533b3449a615e18abb1c9ed6143514d6e818a65692379dfcbde', 31),
        ('prose', 'The 10-leg battery on `vllm-arc:v0.30.0-b70-cert', 'a539eda788a33725978de8b20229cf283e028bcb65804ba4fbbffb1282837e81', 30),
        ('prose', 'P-H4, the fix-phase capstone riding the cert29 c', '57b504b624bbbc90ed68aca218254b5b87d1069786f63b85e24a60a2585871bb', 26),
        ('prose', "P-I cycle 3 of 3 — the corrected lever map's las", '1ca4d5a10c432912fcb0c9f4b6078356106ea2eb489232c8549016562a8f629d', 21),
        ('prose', 'P-I cycle 2 of 3. The offline band oracle (cert2', '8fd1fdc0001792f477270775f5dbcea76746aa46fc7d5d08970e2c3647eb3f14', 22),
        ('prose', 'The P-I improve phase opens with cycle 1 of 3. T', 'd7ca10dc7b55eda8b8b7fd7e4d97e3f394056ed2684d91acb33cd23e04731218', 15),
        ('prose', '**P-H2 (r249/r249b)** fixed both classification ', '67d019296ae18aaadeab13609c992c711ee4b11cd3b253d8d4581e5dfa588531', 21),
        ('prose', 'Census facts: torch `2.13.0+xpu` ships every MX ', '360efdbad00cedd4720daa236118fa50563363cfb6a661ce27a48477da76c507', 5),
        ('prose', 'Ranked open candidates (post-cert29, none block ', '3a748317ff33db0972fac02b15dd72bf86b1d2e28eb7e5ed9c02b64b368a9115', 7),
        ('prose', '1. **Runner poll defect (r246b run 1)**: the ref', '3b653b6585b53eef7a8ff317e7c026fbbd5c8475417f10063febec86d3145db1', 17),
        ('prose', '- **r242 (P-C1)**: the hd512 kernel-instantiatio', '1f79e1969c8b7f4cca96312aef9bf3fa9d56847a1d8e2ffc1f3d57bca0fd2953', 47),
        ('prose', '- **Root cause (banked evidence)**: the r240b qw', 'a7ece9d30ce201dce469a6be30fd65b3b045ad4cad9513069176b559cf8ffd64', 33),
        ('prose', '- **Campaign legs r240b/r240c pulled, VERDICTed,', '0f8cf5c58e05e9d176840efd4efd1e3cd87ca112285b3b011ed5ac475c94ddd1', 57),
        ('prose', '- **Revalidation request**: the gemma L1 agg8 ro', '0798bd91c3550b7e2d43b36d82b2c172526093b8f2f8b450347bc87d62ba77ca', 31),
        ('prose', '- **Improvement-vs-history framing removed from ', 'b6225a9897cd109249aab829d7321113730360477e2e9f320ac5c9805b95ae30', 47),
        ('prose', '- **MTP depth presentation unified on k3** — the', '7e26d88c598a2fbb4132e57f0ed6f57fbfc4a5dac21b3e0eae334c45aca58655', 36),
        ('prose', '- **README restructured to GitHub README/DMS bes', 'd7051d1c0e90dff540ab5643ae383e25632e64a0be0b0280ef8adf53e11d4616', 34),
        ('prose', '- Current-facing docs present only the latest', '078bf30bc2fb6512fc23d333585a5a94ea8d94b00feae20e5eb38412d4d61d7d', 41),
        ('prose', "- **Config-parity completion (the deep pass's re", 'f6d8a0eebf98f2504e8f9eee68dd50c7176ce00ef7c3ce50d076ec9b60784fd1', 26),
        ('prose', "- The deep-sweep campaign's first leg (2026-11-2", 'b82ab2b5f6de2b560d5346fd8df61a28522c347f11b4c62a8d5b75f15f80752d', 34),
        ('prose', '- No cert cut, no rig time (analysis-only, r236 ', '48643279df0b720aa2cde9f5f5dd182b48548926e77655c03765e375130e5577', 20),
        ('prose', '- The last un-re-measured face class on cert28: ', 'df83845c6d3b8500a1602e79d80271ca64b8c56c133f75528fba93f75c0e2bee', 22),
        ('prose', '- No cert cut, no rig time (analysis-only leg, r', 'c1bcb9fe57f8f8ddfbed1e0586f793de71eddb9040ce55648a0027540f2cd4b7', 18),
        ('prose', "- No cert cut (measurement only — the record's c", '00c298b042cedcf67b61f42f2218119c47950fbdd0b8ffe06bd58c7d33e2343e', 19),
        ('prose', '- cert28 = cert27 + **the r231d clamp wheel** (a', '4dbf4230aa26d9cff8d0df44fc10ce67ba9c9b05ecffa531f7b7939610def627', 59),
        ('prose', '- No cert cut (engine bytes unchanged — a measur', '8b5c49a7447810acf421017ebedafc259ef059b2ee3077ddea8d7763a0a0a87f', 31),
        ('prose', '- cert27 = cert26 + **the r225-fixed `arc7mx` wh', '382e3ce8ac0617cdbafaa1279616facd887806d476ce5ed5f8aa4b6a1f7c0fc4', 50),
        ('prose', '- cert26 = cert25zc content + **the Phase-8 arc7', 'b61e902b2e93b158aca4ed2048ca7bd5fe73510f362b68891664b3109a82d827', 56),
        ('prose', '- cert25zc = cert25zb content + **the Phase-7 cl', '40297aea549addca3aafaa3a8f27cc9565cfbc379afcc86ebbb1c98d1a0027af', 34),
        ('prose', '- `--kv-cache-dtype {mxfp4,mxfp8,mxk8v4}` on qwe', 'b33649c861254cc1ccf5dc12b8632f0e05289384623684533b79ed1faf083b05', 28),
        ('prose', '- cert22 engine + one patch module, `vllm_gaudi/', '98283a3a63e75be91c03a0dddd4a88dce3bfa8b38f134f2bcc4703cd680c8d65', 22),
        ('prose', '- cert21 engine + the arc6 `vllm_xpu_kernels 0.1', '6180abd7ee71f8627665de598f2e74ea8c83726bf77231789c5e9a05792b6a7f', 20),
        ('prose', '- cert20 engine + the arc5 `vllm_xpu_kernels 0.1', '34528e82bd6682f00e5a0b791d458bf99437b3c9ee7653da282699edc5a60050', 17),
        ('prose', '- cert19 engine + the arc4 `vllm_xpu_kernels 0.1', '6a36378b05388ea69ea76253bd454478bd34a20c1a3c3b7787b4445386e067e2', 21),
        ('prose', '- cert18 engine + `external_patches/vllm/patch_a', 'eaeff3742757f4461bec457f41aa85eac1f776951046e5935c1e0b499f330569', 17),
        ('prose', '- cert17 engine + `external_patches/vllm/patch_a', 'e6b38e8de3bc11824d8f5157c687245a8aaedc7f96046b8b519dc423d42f1784', 15),
        ('prose', '- The cert11 engine + three build-kit fixes that', '0e3a63dcebee6721fce4c7ecc0ad548c60e4ed7cf57cea132845667c7d736c42', 15),
        ('prose', '- cert10 engine + a two-override `ArcXpuPlatform', '8dc8e7d3990da378a58dc3d17825f70ee598bb82364d6a7a4da8c546018f8acb', 12),
        ('prose', '- cert9 engine (exhaustive `vllm_gaudi/` md5 wal', '13e4a11ee6fdfff815ba2ab0c5f7914ded8a967a4fc755b0ea9ffd4c68d7b03c', 13),
        ('prose', '- cert8 engine + `vllm_gaudi/xpu/patches/step_tr', '46bd9e7303fbd0df91f446862cea836c9aa91dc11cec15bfc54da644d9be4d8f', 7),
        ('prose', '- The P6.18 TQ refusal lifted: the corruption re', '02997d18f719e11b3fc15c4cf580627487ab015e429612fd87036571c8647f9b', 14),
        ('prose', '- The TQ-aware store fix (`_arc_attn_pool_view` ', '66798f5073edb1e6fee0809b473ca33da27618363f46e28aaa9043004e52072f', 7),
        ('prose', '- `LMC_STORE_SLICE_TOKENS` (default OFF): the sl', '0da944995bcde080652fab4eb8560131f0ff01b49a5202789d31cd71ae1ccad6', 6),
        ('prose', '- cert3: the tag-built image process (manifest A', 'f90a3428b8895e6fc2d5fb18a831837bb870b00a9c427e4aed44e575ded3ade3', 4),
        ('prose', '- **P6.46 performance-testing context ladder (20', '834fd3e7eafc1f89a5f72bd9e0326996deb353a051418bc0e35d28efca1199ce', 96),
        ('prose', '- **P6.43 canonical rung ladder + no-chord paddi', '73df755435e52f8ed352627e0d4120e24d605f0f0b722e99436a244389dac360', 35),
        ('prose', '- **P6.42 no-jump full-ladder axes + gemma 128K ', '67a4a93e0642c08d1ada3dc844c904dad5b815183708ce7d84cee8a88ff11df6', 140),
    ],
    'docs\\history\\CONFIGURATION_HISTORY.md': [
        ('prose', '> Era note: the default and `MNBT 4096` columns ', 'd6e1b4723f04737ea095bb97d01822c61072ef227c258a3fdb3580dd27d6c010', 9),
        ('prose', '`LMC_STORE_SLICE_TOKENS=4096` — spreads the defe', 'a9504029ff9c23e191f9cd93e2bfa8877e24cdf87d1c924e9ef9fd921e3b1430', 22),
        ('prose', '- Header (superseded): "Generated at P5 hardenin', '4850300c9dde94d7eebc142f97e58c2194db61d84bb21d1c73997c833c40be5a', 25),
    ],
    'docs\\history\\MIGRATION_HISTORY.md': [
        ('table', '| Phase | Evidence (under `results/`) | One-line', 'c1a826879ede32a1b8777f7854de2619595024a3249bd1dc42ef41765196e94f', 100),
    ],
    'docs\\history\\PERFORMANCE_HISTORY.md': [
        ('prose', '**Depth-selection faces (cert-era images — the k', 'dd77bb7853cb698939b7b75f3efb97f6243b017a0f3d7d010c7bf837bcc47879', 6),
        ('table', '| Face | k3 (recommended, r46t) | k4 (r42) | k5 ', 'f65549c7adfaab7c2fa3ce112db42a9ca344030645330c355ecf48828c42cfc6', 5),
        ('prose', 'Cert-era posture-level faces from the same legs:', '326b81ef2021ad35956b536b280c5ef852bad93cd3d2bdec5282ded4f2ef94f5', 5),
        ('prose', '**Real-world faces — the k3 decision (r46t campa', '61f90044caf2fb55cc541696be67f6d86435c4912f0556a95bbe013cc9c2b93a', 5),
        ('table', '| temp | k3 agg | k4 agg | k3 solo | k4 solo | a', '1c64a9d7d0ad73d7cec6e0c8993cf9f78bfb5e3dba4d71e9010468ccb55518f0', 8),
        ('prose', '\\* run #1 = 137.2 (warmup), run #2 = 212.6; k5 m', '1c2d0cf80d9255d353ba9ee6c3e7df32ff401056591132e4368fb89f061c55db', 10),
        ('table', '| Cell | TTFT | TPOT | ITL | req/s | out tok/s |', 'd234a4560ccef6e338d586fcc1e1ed55c5a3f4be4014047fae7f41f35f595159', 14),
        ('prose', '**Speculative decoding detail (64k cell, r46 — c', 'ff57f32477ae56bd7124a0709148e60b0efb4e3dfda75907246bc827c256a957', 4),
        ('prose', '**r46 8 h soak (cert-era — the long-soak record)', '5fce11b58b6e13e2e21ac360601706a029fa73fabc33db4008a6a52474a0275a', 6),
        ('prose', '**Greedy-lane sampled sweep (r70, cert4-native —', 'a12192110cff472620efbe5780ff6cab0367c8f29b03271bb394ce1358dd15be', 6),
        ('prose', '**Gemma history columns (moved from PERFORMANCE-', '02b4bcdda24bc2f154195b94b6012c01755937ed4b8142b10204199088b0a979', 6),
        ('prose', '- **Layer 1 — hd512 full attention**: the shared', 'c527f1f77e6448f278d3b9178a415a43aab6a28f258d00f1522eaf72c71b970f', 28),
        ('prose', 'Solo TTFT sweep (r66a; `--long-prefill-token-thr', 'f8c5155221957eb3adf1eda83f6ec49f84009b353dcbd35844a08422ddf4f4a6', 18),
        ('prose', 'The pre-fix greedy-lane t1.0 collapse: the engin', '28e07ea010a7b72adb51dd718a13de0ad2284637822ea774937a8e1c619bbc0b', 11),
        ('prose', 'P6.16 shipped the posture opt-in under a pre-reg', '18233f3ea38cdd43bce5003500ad7f49d73e5392bf4a00824ccdfd62565af4bd', 7),
    ],
    'docs\\history\\STATUS_HISTORY.md': [
        ('table', '| Cert | Phase | Content (one line) | Evidence |', '700a859d8dfcc18e024066086853409902cb51c1b5236bd4c0afc0def71a59d0', 23),
        ('table', '| Phase | Closed | One-line outcome | Evidence |', '0150e5f213fd56a9fca11b9a7213f6b2eb01d67d27ad0bdeb72d77c5401dfe4a', 96),
    ],
    'docs\\history\\TESTING_HISTORY.md': [
        ('table', '| Gate | Status | Evidence |', 'b2966ae7b3ed0bbbb98022b312f233b5d6b67398a6e80681eb514d0b2cf1ca2f', 111),
    ],
}

# r349 cross-pin: the gate's own bytes frozen inside every OTHER
# gate-invoked law. r348 proved a dropped law call is a silent green --
# but r348's own invocation is the one call it cannot watch: its
# check_currency sha pin is only evaluated when r348 runs, so removing
# that single call silences the whole tool-bytes law (proven live at the
# r348-landed tree: full gate RC 0 with the r348 block commented out).
# With every gate-invoked law holding the gate's bytes, removing ANY
# subset of the four invocations short of all four leaves a survivor
# that fires on the changed gate bytes (the survivor enumeration, the
# r349 controls). Legitimate moves: only at a new law wiring (a
# check_currency edit), taken through --freeze.
FROZEN_GATE = """
1914b99077cc6d504c7210d509c4a5aa94a2f07e2dc9cb9fc00a356b67935f0f
"""


def gate():
    fails = []
    cur = scan()
    for rel in sorted(FROZEN_HISTORY):
        if rel not in cur:
            fails.append(
                "pinned history doc no longer resolves: {}".format(rel))
            continue
        want, have = FROZEN_HISTORY[rel], cur[rel]
        if len(want) != len(have):
            fails.append(
                "{}: figure-bearing block count {} != pinned {} "
                "(a block was added or deleted -- conscious re-freeze)"
                .format(rel, len(have), len(want)))
            continue
        for idx, (w, h) in enumerate(zip(want, have)):
            if w[0] != h[0] or w[1] != h[1]:
                fails.append(
                    "{}: block {} anchor differs (pinned {!r}, found {!r}) -- "
                    "rewritten header, or a block inserted/reordered above"
                    .format(rel, idx, w[1], h[1]))
            elif w[2] != h[2]:
                fails.append(
                    "{}: block {} ({}, anchor {!r}) DRIFT -- sha {} != "
                    "pinned {}".format(rel, idx, w[0], w[1], h[2], w[2]))
            elif w[3] != h[3]:
                fails.append(
                    "{}: block {} ({}) line count {} != pinned {} "
                    "(sha held; re-freeze bookkeeping)"
                    .format(rel, idx, w[0], h[3], w[3]))
    for rel in sorted(cur):
        if rel not in FROZEN_HISTORY:
            fails.append(
                "unpinned history doc carries figure-bearing blocks: {} "
                "(new doc -- conscious re-freeze)".format(rel))
    # r349 cross-pin: the gate's own bytes (the survivor that fires when
    # the r348 invocation itself is the tamper)
    gsha = file_sha(os.path.join(ROOT, "tools", "check_currency.sh"))
    if gsha != FROZEN_GATE.strip():
        fails.append("cross-pin (r349): check_currency.sh bytes drifted "
                     "(pin {}, current {}) - a gate edit not re-frozen "
                     "here; legitimate moves only at a new law wiring, "
                     "taken through --freeze"
                     .format(FROZEN_GATE.strip()[:12], gsha[:12]))
    if fails:
        print("r347 history-block verify: FAIL ({})".format(len(fails)))
        for f in fails:
            print("  - " + f)
        return 1
    nfiles = len(FROZEN_HISTORY)
    nblocks = sum(len(v) for v in FROZEN_HISTORY.values())
    print("r347 history-block verify: clean ({} history docs pinned, "
          "{} figure-bearing blocks frozen)".format(nfiles, nblocks))
    return 0


def cmd_diff():
    """The living-set proof: pin deltas vs the frozen block. Run at every
    re-freeze; the delta must be exactly the named living set. The ends
    are aligned over FULL pins (common prefix + common suffix), so the
    legitimate close-out bullet INSERTION mid-list re-anchors and only
    the true middle delta is reported -- an index-aligned walk would
    cascade every pin after the insertion point as changed/gone."""
    cur = scan()
    for rel in sorted(set(FROZEN_HISTORY) | set(cur)):
        want = FROZEN_HISTORY.get(rel, [])
        have = cur.get(rel, [])
        if want == have:
            continue
        print("{}:".format(rel))
        pre = 0
        while (pre < len(want) and pre < len(have)
               and want[pre] == have[pre]):
            pre += 1
        suf = 0
        while (suf < len(want) - pre and suf < len(have) - pre
               and want[len(want) - 1 - suf] == have[len(have) - 1 - suf]):
            suf += 1
        wmid = list(range(pre, len(want) - suf))
        hmid = list(range(pre, len(have) - suf))
        # a surviving (kind, anchor) in the middle = an in-place re-tell
        # of that same block (the sha/count arm), not gone-and-added
        taken = set()
        match = {}
        for wi in wmid:
            for hi in hmid:
                if hi not in taken and have[hi][:2] == want[wi][:2]:
                    match[wi] = hi
                    taken.add(hi)
                    break
        for wi in wmid:
            hi = match.get(wi)
            if hi is None:
                print("  - block {} changed/gone ({}, {!r})"
                      .format(wi, want[wi][0], want[wi][1]))
            else:
                print("  - block {} ({}, {!r}) pin changed: {}"
                      .format(hi, want[wi][0], want[wi][1][:40],
                              "sha" if want[wi][2] != have[hi][2]
                              else "count"))
        for hi in hmid:
            if hi not in taken:
                print("  + block {} added ({}, {!r})"
                      .format(hi, have[hi][0], have[hi][1]))
    print("r347 diff done")
    return 0


def cmd_freeze():
    state = scan()
    print("FROZEN_HISTORY = {")
    for rel in sorted(state):
        print("    {!r}: [".format(rel))
        for kind, anchor, sha, nl in state[rel]:
            print("        ({!r}, {!r}, {!r}, {}),"
                  .format(kind, anchor, sha, nl))
        print("    ],")
    print("}")
    print()
    print("FROZEN_GATE = \"\"\"")
    print(file_sha(os.path.join(ROOT, "tools", "check_currency.sh")))
    print('"""')
    return 0


def main():
    if "--freeze" in sys.argv:
        return cmd_freeze()
    if "--diff" in sys.argv:
        return cmd_diff()
    return gate()


if __name__ == "__main__":
    sys.exit(main())
