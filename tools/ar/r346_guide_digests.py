#!/usr/bin/env python3
"""r346 - the guide-corpus value-block freeze + standing drift verify.

The r346 discovery census (2026-12-04) walked every figure token across the
41 fork-owned markdown docs OUTSIDE the r293-walked corpus (CONFIGURATION /
PERFORMANCE / TESTING / MIGRATION / MX-RESEARCH / PATCHES / STATUS / envs /
release_notes, the external_patches READMEs, the patches/ per-patch docs,
tools/pcie -- 2017 occurrences): every single one anchors to a walked page, a
banked artifact byte, or a law byte. ZERO unanchored. That closed the TRUTH
question for the last unswept docs surface; what held NOTHING standing was
DRIFT: no law pins a guide-doc value site, so a digit can rot silently (the
r318 defect class -- a re-telling that updates one carrier and forgets its
siblings).

The docs/reports corpus is generator-backed (r293 re-derives every value from
the banks each run). The guide docs are hand-told -- there is no derivation
to extend. So the watch is the r343 count+sha pattern applied to VALUE
BLOCKS: every figure-bearing table block and every figure-bearing prose
paragraph is frozen with (anchor, sha256, line count); the per-file BLOCK
COUNT is the outer pin (the r345 lesson: counts are the pins -- a deleted or
inserted block fires the count arm even when every surviving block still
digests true), and the FILE SET itself is pinned (a fork-owned md doc gaining
its first figure-bearing block, or a new fork-owned doc, fires -- the r342
"no unpinned manifest exists" completeness rule). A rewritten block header
fires the anchor arm. Legitimate re-tellings re-freeze consciously (the
r342 convention).

Block definition (deterministic; identical at freeze and verify):

- Fence-aware (``` / ~~~ toggle; fenced lines are never block content).
- A TABLE block is a maximal run of lines whose lstrip starts with `|`.
  A wrapped-row continuation line (the CONFIGURATION:806 class -- a row so
  long it wraps, so the continuation is not `|`-leading) is NOT table
  content: it forms its own prose block and is still pinned.
- A PROSE block is a maximal run of non-blank lines not starting with `|`,
  `#`, or a fence marker. Headings are block boundaries and never blocks
  themselves: the census showed guide headings carry only version/tag
  identity (0.5.5, v0.30.0-b70-certNN) -- the currency-law domain, not
  measured figures.
- Figure-bearing: any line of the block matches the census token classes --
  a decimal, or an integer carrying a measured unit (tok/s, tok, GB, GiB,
  MB, ms, s, %, x, x-multiply). Bare-integer-only prose lines (rungs, PR
  numbers, years, loop counts, MNBT settings) are the r343 config/identity
  boundary class -- documented, not pinned; integer cells INSIDE a table
  are covered by the block sha like every other byte.

The deliberate overlap: some pinned blocks also carry r325/r345 registry
forms and check_currency anchor bytes. The registries are FORM-level
relation watches (the same figure across files); this tool is the
BLOCK-level freeze (the whole evidence block, every byte). Both fire on
the same tamper, each on its own bytes -- the r343 precedent (skeleton +
section checks co-fire, order-proven), not a duplicate watch.

Modes: default = gate verify (RC 0 clean / RC 1 with the defect list);
--freeze = emit the frozen blocks as of the current tree (the conscious
re-freeze path; splice the emitted block over FROZEN_BLOCKS below).

r349: this law also cross-pins the GATE's own bytes (FROZEN_GATE below)
- the r348 invocation catch-22 closed (see the FROZEN_GATE comment).
"""

import hashlib
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# the frozen anchors carry non-ASCII prose bytes (-, x, <=, ...); never let
# the console codepage (cp1252 under a redirect) mangle or crash the
# output, and never let the Windows text layer translate the newlines --
# the --freeze bytes must round-trip spliced into this file byte-identical
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")

# The census token classes (r346_census, the discovery run):
DEC = re.compile(r"(?<![0-9A-Za-z_.])[0-9]+\.[0-9]+(?![0-9])")
INT_UNIT = re.compile(
    r"(?<![0-9A-Za-z_.])([0-9]{1,3}(?:,[0-9]{3})+|[0-9]{2,})"
    r"(?= ?(?:tok/s|Tok/s|tok|GB|GiB|MB|ms|s\b|%|x\b|×))")

WALKED_EXCLUDE = ("results/", "docs/reports/", "docs/history/")
EXCLUDE_EXACT = {"CHANGELOG.md", "AGENTS.md", "CLAUDE.md", "README.md"}


def fork_owned_mds():
    """The fork-owned md target set, derived the same way at freeze and
    verify: files the fork has touched since v0.30.0, minus the walked
    corpus, the history records, and the never-edit upstream set."""
    p = subprocess.run(
        ["git", "log", "v0.30.0..HEAD", "--format=", "--name-only", "--", "*.md"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    files = sorted({ln for ln in p.stdout.splitlines() if ln.strip()})
    return [f for f in files
            if not f.startswith(WALKED_EXCLUDE) and f not in EXCLUDE_EXACT
            and os.path.exists(os.path.join(ROOT, f))]


def figure_line(line):
    return bool(DEC.search(line) or INT_UNIT.search(line))


def walk_blocks(lines):
    """Deterministic block walk. Yields (kind, start, end) 0-based line
    indexes, end exclusive, in file order."""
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
    # keep only figure-bearing blocks (any line carries a census token)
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
    for rel in fork_owned_mds():
        lines = read_lines(rel)
        pins = []
        for kind, a, b in walk_blocks(lines):
            anchor, sha, nl = block_pin(lines, a, b)
            pins.append((kind, anchor, sha, nl))
        state[rel] = pins
    return state


# (generated by --freeze at the r346 landing; see the module docstring)
FROZEN_BLOCKS = {
    'docs/CONFIGURATION-arc.md': [
        ('table', '| Item | Value |', '1ae420d2ad4ffc7cdfe3adf389a6ccb71adacf47ea9095366b6d0dc2b60561e2', 5),
        ('prose', '**Hardware floor**: the hard floor is the **GPUs', '669cc888ea7345016ba0f9dc3d2d615d734f773257b2dd63e2468be6d2656127', 17),
        ('prose', '1. **`mode` stays `none`** — the 0.30 re-validat', 'a1af9250e653bf5e8b9886d1a303e8f001405bd8cb867af07c6f4e89fdd57d88', 13),
        ('prose', 'Launch and health-check (the rig pattern; first ', '489daefe2a6aa3bd2463e69c01d314049ae7bfb6d3c5e0bd253d11805ddea134', 3),
        ('prose', '**Reading the `External prefix cache hit rate: 0', 'b4294abe634a00b8c6c4d7b337f4b10ea52066cf65daa05e50833f0421543c2d', 11),
        ('table', '| Objective | Recipe (delta on Step 2) | Measure', 'be909d5b1133f38148be60699e442cc30b79a31c3cffffb2129e93ed9be98255', 7),
        ('table', '| Depth | Status | Where it wins |', '6613cf22e9aaed2e7fa33de0422bf9259363f0c6d94b4721918fde82bec9ec3c', 6),
        ('prose', 'Mechanism (measured): speculative acceptance fal', 'bc40fc262dea1ec797f86f4a7e5630763d06fe91a0c1e29dfd4deced82f14dc2', 6),
        ('table', '| fp8 dtype | certified default | `ARC_MNBT=4096', 'dbdb7cd685cd414d62004fece0ec4573d98871a9d82618d57678f5fdfb3f4cd9', 9),
        ('prose', 'Both levers verified natively at a release gate ', '6829f9a8995e629bdc45d248049a19eca0ba2fbf9638c7cf061a890c6843abea', 5),
        ('prose', 'Raw CLI form: add `--max-num-batched-tokens 4096', '843c097df3d9a8454f4e1ff47e75a4aef9469c8531a775d3dddb866950bcb19b', 3),
        ('prose', '**The problem it fixes** (`results/2026-10-31-p6', 'fb5f58f5a947230aa5d858ad798a96cc92495be66f290f5ced4688f4528e2960', 10),
        ('prose', 'Semantics: intermediate prefill-chunk rows keep ', '651f80bfb01465e684100dcd817d2e73a116d0c47613159e671fe2f01d6683cf', 7),
        ('table', '| Face | no-thr baseline | thr2048 no-defer | th', 'f6a9eca88ec6f8107f3fa6d5bb6b6411cfe8bbc65c507db39c7b1ab535b77309', 6),
        ('prose', '**Experimental, NOT certified: `LMC_STORE_SLICE_', '14f7f1c57b1ff14784ead0406eca16decaff5698ff370650fcf18b8d5febea9f', 12),
        ('table', '| checkpoint | quant surface | weights/rank | KV', '6db9e87a04e645016bacad283e5f14d5eb2c2587900c856e53a93e32a7b2bd26', 6),
        ('prose', 'Prefill/TTFT pays 1.6–2.4× (per-call dynamic act', '1d19ef29584ae6f50bc3a328f52653d9ce1d3b0a458c6daca2c8da6e2fd7c803', 6),
        ('prose', 'The **mxfp8** lane (same knobs) inverts that spl', '3496495c57bc8840ae0e9888e5f62fec27933c59a62d20e6495ef7a247201722', 9),
        ('prose', '**mxfp4 runs the W4A16 route** (the root-cause f', '2ec0380cba36a0e2ff89437b19261a8f9b2876c02cb72be60429dfb546d9c513', 24),
        ('prose', '**mxfp8 runs the W8A16 route** (the same act-qua', 'ae05ca9fce92becf4f601c61b8323bc40f749073f245ea6386a78f566a44120f', 23),
        ('prose', '**Gemma online-mxfp8 capacity law**: 8-bit weigh', 'f4a0bc154d1aa8e29eb7961f5bc2fea618cfa46c6bbf2a8f6b68f637c3282988', 8),
        ('prose', 'The wheel ships three GEMV-regime M≤8 weight-onl', 'c8cfa9e33b52bcb8e80e9dd61ad47fa13f366c5e83eaa02189da35584c03fbea', 10),
        ('table', '| dtype (`--kv-cache-dtype`) | KV pool | pool × ', '98b54cd1806501a948a1e8c38c085e107246f48eab003248ff4f16661781af82', 7),
        ('prose', '¹ The TTFT column is the same-harness dtype A/B ', 'ea3d62a47f9c03b18be656b5102cdfd9c2d7aaf66e700e2b5b4f2ce36a634928', 9),
        ('prose', '**Opt-in continuation override (cert32, `ARC_FP8', 'a6eb5cea0ccfc2f9502fb9d556505057517dd0b606ca8d39c4326b1224707161', 14),
        ('prose', '- **`turboquant_k8v4`** — the balanced TQ choice', 'ec3a7507dfe433eb7d999fe8fb4e6c7570a511ee857e8829c09089098e1336c3', 21),
        ('prose', '- **`split` — the certified default** (`VLLM_ARC', '11f7362c2c2ebccc80b7e9a94262b9cc149dfbc506a0e6e592c87a22e8ec05f8', 21),
        ('table', '| dtype | agg | solo pair |', '81a90a6db7111835a367b1b24c156e6d9b8764a763c0cf7426014dd4be4203e9', 5),
        ('prose', 'Menu: **probabilistic is the default — nothing t', '0e1bf42db4344d50d11cc4a4c1d80e8d2912294d3c6a3f96d656fb995b430d2d', 11),
        ('table', '| Fleet priority | Recommended face | Cost |', '94cab8151633853b4163a73a462d73be0b32bf051bd4e8a173780ded17d8fa26', 5),
        ('prose', '**First choice for stall-sensitive fp8 fleets: `', '7d8292600476878e74a5c9f4fd63e196017a7fba5ebb79b99480eb9266e702a1', 5),
        ('table', '| Knob | Recommended | Change only if |', '88b78022593afed468072b09599455302c1663cb1cb8f8b6d169020fd50014dd', 28),
        ('prose', 'Host-script layer (`tools/serve_arc_b70.sh`): `A', '3712e8e2f363b514b576a84c4ec3186ce6b3e6ed6117a47d21704cacc76a65ee', 47),
        ('prose', '1. **align law** — never remove `--mamba-cache-m', '7a747ec38177562d41ddee6cea17c19dbe07e0012151590266c35003b168f275', 16),
    ],
    'docs/MIGRATION-arc.md': [
        ('table', '| item | value |', 'cba888acc7979a6d7e426f6ca9a08e5ba1fb38cd7e57460e76b4f699d4b5b0e9', 11),
        ('prose', 'The image is **self-contained**: no cap `PYTHONP', 'c7142f81d2302920bafd04a162cd586f9fbb9e1db56080366c786dc459cbc751', 5),
        ('prose', '**cert32 migration note**: any existing deployme', '90e3d73fd7dc541e8841a84830bcfbb76cbb6d4856201c2c1ed83aea454e1933', 21),
        ('prose', 'The script boots the certified container (`--pri', 'bb0ab2a272ba260f731de4139ecb435e1021af0688588f2137093a2ede758ebf', 15),
        ('prose', '1. **survival flip-first**: 832-token flip paylo', '95b5d3a000ae7015ab1f0eda7f90d3341a110b3ccaaf5349a5522c27ef679106', 12),
    ],
    'docs/MX-RESEARCH-arc.md': [
        ('prose', 'The complete MX lever map for the target stack (', 'd3cde83c5b35332e6866d8b3d41805d19fb0803241f8d1f58427ee7f4fc18a35', 9),
        ('table', '| fact | value |', '2aeb83dad49ccee22845e7f8a331344171d3807911750484c2afaf3e8e059e7c', 10),
        ('table', '| lever | existence | Xe2 mapping | disposition ', '4dd98398017b5bd3deb733ec6013d0a13d234e782816c5a4e5f9ccaa5f4e6fd7', 11),
        ('table', '| lever | existence | disposition |', '0fb30c41f57e3ec5c3b09acd750cfc4cbba1ee7247c953e09cad8fcf1dd47c64', 7),
        ('prose', 'The acceptance law is asymmetric: **the K operan', '9899f55b3badf54085204454ec05f7d3a63f14f9dded75055b9d6ccb25caa4d9', 4),
        ('table', '| lane | K / V | acceptance | capacity | status ', 'de27e0f935d7473d75eaa1aab43c0164b60f3534a4eec119319305356a43420d', 7),
        ('prose', '1. **mxfp4-W4A8 weights lane — CLOSED-DOMINATED ', 'cef9fce93c9aa40347521916a71b873aab3f37a65b07e4a50cac44bbdb23741d', 49),
        ('prose', '- mxfp4-W4A8 weights lane (P-I r252, 2026-11-26)', '316360b882885d802c6ed64aa17e787cee38061f5e16e21e757a88eedd9488bf', 29),
    ],
    'docs/PATCHES-arc.md': [
        ('prose', 'Every code delta this fork layers over upstream ', '17b9f20f875c419bb5773e658917a3a27483dba2d4d71fe787e9b487519d9c10', 15),
        ('prose', "- **Purpose**: vLLM 0.30's `AsyncOutput` D2H cop", '8a7b92900cece5d7764991d24d96152589247fee3e7ce4b65ea99230f02af8cc', 7),
        ('prose', '- **Purpose**: message-size telemetry for the TP', 'fc7b1823402e804126fea3aa2cc8feb13a6ae52a8a01ac00184003e276ffe4ed', 6),
        ('prose', '- **Purpose**: online `--quantization mxfp4` on ', '4a2531b1bd26dee19e1fa3c2e57b7d8174f0f67221ea640a95238056e421e573', 15),
        ('prose', '- **Purpose**: the same act-quant elimination fo', '5e8191d1754f3f65e6987aa8e2494c326053cd8e841e284d26c025e5a33abb6a', 8),
        ('prose', '- **Purpose**: M≤8 decode GEMMs to the arc6 whee', 'acb5b5797c77f3d18c2d53afdd825446d0ad28a0dc71dd51ec5862c3af63f9ab', 12),
        ('prose', '- **Purpose**: torch 2.13 `XPUGraph.replay()` on', 'ecc2856e1c000902f5c473966fabd50c34e06026103b72966e0e686b398329cd', 11),
        ('prose', '- **Purpose**: single source of truth for the by', 'fcae58147609fd2a7ee33cc8293bbee9fdc113d69344a1eea4ca4fa2c3f12009', 8),
        ('prose', "- **Purpose**: one kernel writes a token's whole", '8121e40de8517eab3e0f82e25ebd73e6feb32db8cf4d094b5ce0f990a60f82b2', 10),
        ('prose', '- **Purpose**: closes the r296 prefill-headroom ', '7e5fd2ad0f89e5708b6bb384bead4ffbfa7a27745ff66a68b272f224ddd38bf1', 31),
        ('prose', '  (p41b/p42)', 'fd787e3231290008f84de8b9bd6abd2626e101cbcaa1f903a5abd6911ae405c6', 7),
        ('prose', '- **Purpose**: MQ spec-verify decode attention o', '7e38ec2d7db4b78e8a7572e36267e57d093d65938a9b50f5acab54931a42a1fb', 5),
        ('prose', '- **Purpose**: head-256/512 keyed launch-config ', '46c982113a6a2e6cc59f72c50cf0893019204b48b560eada0c89f683b2b96f25', 5),
        ('prose', '- **Purpose**: head-512 full-attention calls (ge', 'e5cf2a77669359b239d3baa0b801311234a33127e1ddfca769e3796f1e01a675', 5),
        ('prose', '- **Purpose**: sliding-window head-256 calls (ge', 'ef11534f55b8af874b7826670f75b2586e0032dc8b01a3f9f92ebf76472e5900', 5),
        ('prose', '- **`vllm-xpu-kernels` arc4/arc5/arc6/arc7mx whe', '80e7c0af11da480b856f9674b9c3bfb2ffd68cc161f5e77808431ec3863802b6', 43),
        ('prose', 'Not an engine patch — the audited single entry p', 'd8a8f77d463107b5ac59b3b7c145c082e954c2059b3c8810d55147ce16e95fcb', 9),
    ],
    'docs/PERFORMANCE-arc.md': [
        ('table', '| Layer | Identity |', '972f33b2a01f461b3bae4775ea3eda5c6248054793a4ce6aece05f660d18affc', 7),
        ('table', '| Face | Definition |', 'd897b9806660924214a15cb2dbe5ed10577b6a8aa08f0ed86dec7db593bd88f1', 10),
        ('prose', '1. **Engine APC** (`--enable-prefix-caching`, bl', '2f33e6ed90c12aafa95365943123e805329ba1fa9fbba0f4f3418510eecd3f26', 7),
        ('prose', '**Measured attribution**: during the warm t2 fac', '90865fc18533091bf2953b9a1c251cb14a17f8fa66366656247daa734093bc95', 8),
        ('prose', 'Upstream-0.30 `/metrics` counters: drafts, draft', 'a9e37ab9e40903e61c3ad400c97dc4670843fcf863cb7d9830f685cf852f1e41', 6),
        ('prose', '**Current release = rel/v0.30.0-b70-cert32** (ar', '3ca10d8e8531a9ca4fec3be2a1291052e2054315b705a731c7f97226166ae203', 22),
        ('prose', '**fp8-KV continuation override (P6.49, opt-in `A', 'cf7687738df5dc2109e800a3272357436f3ce2f4a7f42c0fd95088ac55639be7', 19),
        ('prose', '**KV-cache MX-dtype decode line (Phase-8; all th', '9c3c72da38eb31295db6363ec91da14be371b7021e6b562cf9f5e9698503a0cb', 70),
        ('prose', '**MXFP4 checkpoint-lane faces (full certified po', 'e477c1e1d89735df1909a3ba0332f8f0a25013f0954c2fef66931fccbc43b98c', 12),
        ('prose', '**MXFP8 AutoRound checkpoint-lane faces (zero en', '646948b0d181d4d6aec7addb2213412446ef9ff7159d5b53fdbbcbf026fc955c', 11),
        ('table', '| config (qwen3.8-27b) | MTP | peak decode | 8K ', '66ccdbc7fd86844fd60bb0fc71c5513c50cf1aef21d6d1b24361d75cc3557019', 8),
        ('table', '| config (gemma-4-31b, maxlen 40960) | peak deco', '4776501fefba3712636bf336f10b8145f26244d6612b1ccc97bc513dd77ec690', 5),
        ('prose', "The gemma annex rungs (the completion battery's ", 'e8e3d5dcae01ec42ae09ed88e3626b89c465c5b49c18806dbdba3ca1352a2b06', 5),
        ('prose', 'Temperature sweep (qwen fp8 k3 @ 8K, the MTP-acc', 'acc21ac3b481c4db4232b8288d058211da1e64901e6df8f0b053e69c1994307e', 11),
        ('prose', 'Second-model lane: gemma-4-31B (60-layer two-hea', '3db4a08eb7765d6253d64fa495c94f53981315c04a1e7d2b691781b564145568', 9),
        ('table', '| face | L1 fp8 (slide route) |', '754b712ba7e2e64e962f37798ab26b1b5bfbcfe91642afbe0e02d2794651c417', 11),
        ('prose', 'The agg8 accounting (revalidated 2026-11-25): th', '233409b5126aba1aaba48eff35853c895116dd4de54fd1d102c901535f98ae6f', 14),
        ('prose', 'Lane parity analysis vs the qwen3.8-27b fp8 incu', '953dd4a9292c62873d65e829208f7a7131df83a7e6982dbd7964ecbf6215417e', 23),
        ('prose', '**Prefill routes (engine-level, in the certified', '748eb324de50c3ee9f05111b8a0624025c612791277a2d8cc2f88f161a7f0990', 15),
        ('prose', 'Online quantization of BASE bf16 checkpoints: `A', '289842865eba54b125a8f6a033f09143196922f451cbdb40e801ec4cb7075fd4', 10),
        ('table', '| qwen3.8-27b online lane | U8k TTFT | U32k TTFT', 'b9c4a189fb1c07f47eb52b157570b770dad8603655c73e3bc0231227a184cd58', 7),
        ('prose', '**W4A16 is superior to every online lane on ever', '75ff98d7a11bedc5520da3a5b0d462a90ab74d3e90452c0c50b2de93d563426e', 13),
        ('table', '| gemma-4-31b online lane | U8k TTFT | U32k TTFT', '0115f3296b4b9b64845d3c9392fd9b661a9fd20e1f2c9c026a74b8e86ca5b680', 7),
        ('prose', 'Gemma W4A16: 1.90–2.21× over the same-window W4A', 'f3908c45981d43e226bfc2672813acceaffa1b041dd378af47f927298f6bc183', 17),
        ('prose', 'Kernel-level matrix (wheel-exact kbench layouts)', 'b4d0859ce6e5500e84015b6d10874347e0ea9b42e5208648702a4179c103a197', 16),
        ('table', '| Face | prob-lane value | Boots | Evidence |', '972afe80c5542c9bd9682bbb23a8424c44653c2cac8b6bedcd19366fe27187db', 6),
        ('table', '| Face | agg steady (tok/s) | solo (tok/s) | acc', 'abdc609f5d65daac36a191610fa981df4a06f5749e79422bc1a5017f895a3658', 8),
        ('prose', 'Acceptance windows are engine-counter deltas per', '7c49a78e2839cfd34489c505aec2aeb0451592ca78a7a19ab31c4a74c1651a1f', 6),
        ('table', '| Face | prompt tok | TTFT (prob lane) | Family ', 'c24f1a260445b9770e3f25b0f2af14125af194dbb0b77b0b65a0dba6fb261b2f', 6),
        ('prose', '**Default-posture prefill faces (image-native at', 'fa013a9c9c0d2aaa75bcd80c2c1d7ec3514067d41abb19128cee2051e819696c', 10),
        ('table', '| Face | banked baseline | overlay off | **overl', '09f41aa0e351050527675163beb0b9ddcb08aba193222c388cd178e2c2cf7c10', 6),
        ('prose', 'The off phases ran ~4 % above the banked day (da', '67273fa9421d62433e84515c4ebcfa388b0304d64a09e708dc0ec6fa56048b21', 22),
        ('table', '| Face | cold t1 | warm t2 | served by |', 'af9164162c6dcefa1bd8d9df0b03d41a0ec74392dbbd1a510076a529f096d038', 6),
        ('prose', 'Cold/warm provenance (the record campaign): the ', '17f74df058c574f850790f02ffc9195d3125ba0c834617ef77428f72cc796854', 9),
        ('table', '| Condition | acceptance | mean accepted length ', '55ac67634536d1c3a9210d370c2ce20c22b53e2cb394e7686a6a21b6dfabdf3f', 7),
        ('table', '| Face | MTP k3 prob | no-spec | ratio |', '7d91e713c68348dcac02efb21882b3802cf2f59af0978045c7295c9a9cc1b5a3', 8),
        ('prose', '- The record campaign (prob lane, 5 fresh boots ', '9d481e6741ccba0f5c0fe3e599630076fe06d809c6869f7e0693a498f21a83c2', 32),
        ('prose', '- **`mode: none`** — the 0.30 compile re-validat', '19dbe26dc051274911177e0c4d69bfdb35172a0cddaad0c243369d438dbd6aef', 9),
        ('prose', '**Op-class device anatomy (U32k rank0, torch-pro', '085088fc94a97f1054dcddc95e3909e9ed32ec600e7d9a3b9c2636f40829dda8', 2),
        ('table', '| Slice | Share | Verified launch site |', '26f891e6780a7bcb5262d7813dcdebb802084f5fe70325c8282a7d60f43f218c', 8),
        ('prose', '- **GEMM** — runs the fastest on-image route at ', 'af27174a06569b0c980cc41d5fee2a01abe3a7910e266f7ba714c40aa8bebeb2', 21),
        ('prose', '**No remaining lawful lever ≥ 10 %.** Evidence:', '8ac42f6401acd74d33467be140e84825b8f491febd888215a66a7527234f3610', 8),
        ('table', '| Preset | KV capacity | U32k / U64k TTFT | t0 a', '77255f423e4a9c5699e916cf129fcc4f79585ed532e14a847b0f03b7cf82f0e2', 7),
        ('prose', 't1.0 xhigh reading: under the certified probabil', '60f959df94436124cf43b8c9777071b607943440902e7dd227dc59884e785ffb', 11),
        ('prose', '¹ fp8 comparator row as run in the dtype A/B (th', '50d13647237d332cbe1c89b0fb181a2228b3890baf7993cfe61c531cec544f4c', 7),
        ('table', '| dtype | KV pool | pool × | faces |', '260067642b0f2508f2eca6bd2e6095c815b8ca9b9b3e238063b0a02d512830d7', 8),
        ('prose', 'Measured (gate annex, certified k8v4 posture, mo', '425325967a9f599174294d9b6ae8d219ff56bc11097dd9328fae86cc976bb5c9', 12),
        ('prose', '**What improves (dtype-wide):** KV capacity 1.55', '1ecc3a1339baf80c3121275288fce5cf26f1049f896c20450f377e5b5ef37c38', 9),
        ('prose', '**TQ-inherent costs (per preset, probabilistic', '6a7f4a5b749ef04c9d80098fa00e614b7b19c9354915d8f0019e6b350f601540', 6),
        ('prose', '**Dispositions:** the per-preset positioning bel', '7817747d875263a1c23e0bf24750738db6add87e7196545b3bdc66a5278f3d54', 11),
        ('prose', 'Serve-layer, **no image change** (the knob lives', '7713c09e978aa6c955f1da45aee18c311c3f8a579bd99fe15ca16d57fb7a2344', 16),
        ('prose', '**Why it matters**: greedy drafts + sampled veri', 'c3bd3b7d04d00b9867152445d5b9197cc3d05204b75d7c8dd569818cab25c50b', 10),
        ('table', '| dtype | t1.0-xhigh agg greedy → prob | solo pa', '539d14fdc418699519f2d7353c1366aca2e2e74b1abfc7a3f13e459fb6353e59', 7),
        ('prose', 'Every probabilistic solo pair is **uniform — zer', '5ae03de3aa370e8b776fffa2553efa0b1180f9ad44b0b0368bf31ba2a3d0eb78', 8),
        ('prose', '**Collapse status (honest reading)**: the **grad', '3cca0c9d5625395f9bd9c77cb62fc149fa6e408786660702ac91c7d6128cdb8a', 12),
        ('table', '| Face (opt-in) | Chunk | TTFT U32k / U64k | gap', '2e0d0f4a4713484e30aa4b7e321f62046693e60ecc181444706328218c6ffb45', 11),
        ('prose', 'Guidance: stall-sensitive mixed fleets → **TQ4 +', 'e0d215e581ab585b7c6084218a25ae5f198d657d2381d03b3e0e68ffee62fcaa', 15),
        ('prose', 'The comprehensive battery: 12 one-variable legs ', '47134ae4dabcc0349ecd6908efeaad06df5398f209a40ad023ce72a7c059421e', 9),
        ('table', '| Face | Chunk | t0 solo ×2 | t0 4-way | t1.0 so', '6a15522f258bb0235e990108ecef0a2faa9d5046edd8195fa6c45d80e62510b0', 14),
        ('prose', "† fp8-default t0 4-way: the probe's second repea", 'bc15d4be21c390b9706123ce69c7bbe3d9426f0229acdd030bb8d5d73e5cf73d', 3),
        ('table', '| Face | Prefill solo U32k / U64k (tok/s) | TTFT', '6242e56f1337865d83f49fd1a767ac9fc3c4ef460e12c75defc2cab415315c7f', 14),
        ('prose', '- **Decode (t0) is knob-free and dtype-light.** ', '8f7bdf00e095ad64f7e8809725bba7669fe0a7531d05a9a9c7664e76756c5e72', 29),
    ],
    'docs/STATUS-arc.md': [
        ('prose', '- **fp8-KV continuation override (the P6.49 head', 'f25e34a74368aa06565c973668f05423b2be421d9aaa9cc57cb2bc302e018606', 98),
        ('prose', "The improvement plan's remaining phases then clo", '722b03531dd9d6fdadc620140958303431d07f0612b9843385d43d983af699b6', 341),
        ('prose', 'the p74g candidate booted, served, and generated', '32c1070d24d0015d3973fcb87fff65ee90a0eb14a9a5ec28ccd8b727cf9c6cf5', 44),
        ('prose', 'The P7.6(g) MX-QSA mxfp4 wiring is GREEN e2e on ', 'f466ca6b362ce60c2d9e1a4d4c0032fca7f6a0d2be3bae45fbeb22df51c6422e', 46),
        ('prose', 'The P7.6b (the online-quant parity leg) RESEARCH', 'f9b6741768f8dc57df1ca387872f6eccae5e7b40fb8ab992d4fab3351738a2d5', 60),
        ('prose', 'D1 (r379) the BF16-base staging leg is GREEN — t', 'e949ff7a71d624b1c23e63bf8ab637e5cb35fa0d3d3c5ae5cff4fa968a8e7edf', 126),
        ('prose', '**P7.7 r383 — THE FIRST INTEL-GPU qwen4 MTP BOOT', 'b5eae999840d10e654884c89dbe3f56609663c817b60f73f811ebe33efe11355', 52),
        ('prose', '**P7.7 r384 — the P7.7 deep analysis GREEN: THE ', '337d9a028bb08b5537e74d7394fa0ddae7ef692ae296f240780880531fb70e7e', 62),
        ('prose', '**P7.7 r385 — the spec+graph lane pre-leg survey', '32d4e04f1132a56cf663c32f0eac2919c5eac11e8ce8b0f225f143ea1e6559c2', 92),
        ('prose', '**P7.7 r386 — THE FIRST INTEL-GPU SPECULATOR CAP', '03dc54707e93adfab70d9f0b496f546e3a7bb0e99d69c0bcb6b14eaa34aeb9ee', 75),
        ('prose', '**P7.7 r387 — the P7.7b LMCache interop pre-leg ', 'af75bb033a3c1ca2c0f4641b5a4cacfd3e2cdfc936372c0d0cef0776094138f9', 69),
        ('prose', '**P7.7 r388 — the P7.7b LMCache serve leg run 1 ', '32f86d9de330c37e59d29184c4ce838f93cfb19b5f50006edeb378770d0737bd', 87),
        ('prose', '**P7.7 r388b — the P7.7b idx-cache root-issue su', 'a9f5ccb800469b819bc66c308e682a8db168f6ac03bbf8209a0d76eeed9be444', 72),
        ('prose', '**P7.7 r389+r390 — the P7.7b KIT REPAIR WRITTEN ', '99dfe719bbdba77efd0f0ea57eb532f3004f4d767f6f92099e01a17d236bca6d', 83),
        ('prose', '**P7.7 r391+r392+r393 — the P7.7b re-leg: the re', 'f3b75870a24d8481072c8a807e9d7896ffc119f6511ca74c231566f08bc1ea29', 54),
        ('prose', '**P7.7 r395 — the P7.7c all-models LMC master su', 'f1052c482ff655b58636fda567f59d14bea8e5df338f542a7e05cf13c2b1fe22', 81),
        ('prose', '**P7.7 r396 — the P7.7c gemma two-head-size fix ', '4afd26a42c7e4113d99d4bb98659c057a918031e4473664f3a37807415386f42', 88),
        ('prose', '**P7.7 r397 — the p74k CONVERGED image build GRE', 'c7c8fc66cab1fd2d1bd454dd75722da91bc0d05d2611073e1ec1368f88444a7b', 77),
        ('prose', '**P7.7 r394+r398 — the qwen4 churn-cell re-leg H', '5ec6ddec568afe87c1f54e3d5bf52174bdd6149b20a19e50dc023e0942eba06b', 92),
        ('prose', '**P7.7 r399 — the p74l CONVERGED image build GRE', 'b2c519bd252a672a86724080b12429625d8ec1b5066fd85b92283854ddb2ef49', 110),
        ('prose', '**P7.7 r394b+r400 — the qwen4 churn-cell re-leg ', '2fb89629aaa673b43eb6025575dadd4f8c292f4703ebdb16fa24d41b84e7d2e4', 100),
        ('prose', '**P7.7 r401 — the p74m CONVERGED image build GRE', 'fec3e67c0b2014caa5807af27504f163c52666afa59d3474c86f7652aa86b255', 57),
        ('prose', '**P7.7 r394c+r402 — the qwen4 churn-cell re-leg ', 'f958e7bbc4753512a050c912912db61e0fba3af89d23acff3c3c42745926b234', 93),
        ('prose', '**P7.7 r403 — the p74n CONVERGED image build GRE', '97a88305ab7b9a6325f261e7c42cffdc6327a802793223b9c03bad6068788d22', 80),
        ('prose', '**P7.7 r404 — the comprehensive LMCache best-pra', '39d014b043cb306ab7dffab61cb516fc5c865d942f863f7a256e074c137ff39e', 70),
        ('prose', '**P7.7 r394d+r405 — the qwen4 churn-cell re-leg ', '7a2a01f0d783a700f36de2971b34c4c7506632de6a6fafffbba0d6e8856865e9', 62),
        ('prose', '**P7.7 r406 — the p74o CONVERGED image build GRE', '98f75717e9943884a7a8be5edad935be7fa391ed66bed868f31989adf10366fd', 80),
        ('prose', '**P7.7 r394e+r407 — THE LOAD FIRED (the first ac', 'd16b7f5afff70b17445b7b4e5f11c09bdbe416940946b2df1c2b9a93e49f7ba4', 2),
        ('prose', '**P7.7 r408 — the p74p CONVERGED image build GRE', '50f4405899b5e35713aa7fa206aea8517363858cbddf977aca71221f2d948964', 2),
        ('prose', '**P7.7 r394f — THE SEVENTH DEFECT CLOSED LIVE (t', '91ed844fffeaa0f4232f474a9585734d0c2617f0a35ee1197ff5ef52fbdc9664', 2),
        ('prose', "**P7.7 r409 — THE EIGHTH DEFECT'S PRIME SITE LOC", 'c50aab2c99fc0147de99c3f554415e5b47cf1c28cdc96abcb96516656dd0bd1d', 2),
        ('prose', "**P7.7 r409b — THE EIGHTH DEFECT'S TRANSFER ROUT", '9fb1e5d3c1b84aa7c8e5c7629a5432cdb9e44ecd4e03f078a17e1e0ed27ad887', 2),
        ('prose', '**P7.7 r410 — THE EIGHTH DEFECT FIX WRITTEN + CO', 'e0c5cadd9efb1133ffe1c7d8aeedf70eeec7321fbdaad15ce6ab37debd8928f3', 2),
        ('prose', '**P7.7 r411 — THE p74q CONVERGED IMAGE BUILD GRE', '3dbec3e890f30b120801c5c5fee4ae018e69c1d1fd608e70926d97774963ec78', 2),
        ('prose', '**P7.7 r394g — THE NINTH DEFECT LOCATED LIVE (th', 'c73a4a4173f5a2666a62fb639017999dd45e816d8a1b71c0cbc4a97ee8e965e0', 2),
        ('prose', '**P7.7 r412 — THE NINTH-DEFECT FIX CONSTRUCTION-', '729cc2464f407e7c151ea712e9d0b54d377eddef41addc20e6b32c413ff24d63', 2),
        ('prose', '**P7.7 r413 — THE p74r CONVERGED IMAGE BUILD GRE', 'ec2268cd870d86c4f6a55966dbaac6ac463235b74b9850c09b7ebfef3bdc1579', 2),
        ('prose', '**P7.7 r414 — THE ROUND-TRIP TRANSFER PROOF GREE', 'ab9e12cc918f75a7a9a3a9ca31dcf434c74ecc1fa2d2e518b66936f696216d35', 2),
        ('prose', '**P7.7 r394h — THE NINTH DEFECT FIXED LIVE; THE ', '5dc103cc3439fbb51833bc8101e7c3b0ed8026a1e06f3bd68a9a8b3ed0406fa7', 2),
        ('prose', '**P7.7 r415 — THE LMCACHE UPSTREAM DEEP-RESEARCH', 'd812d0a767b9fe0f3aff8a737cb134da81db02986ab756f873fab00cc70f37ad', 2),
        ('prose', '**P7.7 r417 — THE FORK-VS-UPSTREAM-VLLM MEASURED', '195cb74fa0f6da2f11aa4132b09b71525440a8c899d3a21fcd79944d7b72103c', 2),
        ('prose', '**P7.7 r394i — THE CELL-C FM2/FM3 LIVE SEAM PROO', 'd273007b8c4533d57bb39ddc2900281cd04844c26e9e771880b6dc1fdc8d914b', 2),
        ('prose', '**P7.7 r418 — THE TENTH DEFECT CONVICTED IN BYTE', 'd4a810f1284f8f8a4f4af5c1cd889dc757f39f614d6506754fba670cc563b27d', 2),
        ('prose', '**P7.7 r420 — THE LIVE CELL-C REGISTERED-READBAC', '22c651fb45c3e8fd3ba91b4987606153aadec560b4299a10343d762aa756e0e8', 2),
        ('prose', '**P7.7 r422 — THE p74t R421-FIX CANDIDATE IMAGE ', 'dd4ba5d0834f4737ed33ddf032f5591f59ed21e9ab86e5aa1988795119431994', 2),
        ('prose', 'Prefill: the in-scope ledger was CLOSED at P6.4x', 'a3999e19e086e0fc021b168958a64e5dc65cd84c90faa2538ec459adaf2921c0', 47),
        ('prose', '**P7.7 r423 — THE LIVE CELL-C RE-LEG ON p74t WIT', 'f71a2174fd4efde80cee842ed8ea58d79e2416abc3a1477b865714b3feff481b', 2),
        ('prose', '**P7.7 r424 — THE CONTENT ROUND-TRIP IDENTITY GA', '9e58f556725e20204a8774a096800cef15ef1520a734c80c0dc18bd22fbc572c', 2),
        ('prose', '**P7.7 r425 — THE THREE-CELL VEHICLE ON p74t: TH', 'beb6eb581e808e5ea94cf5fab9a5646d04446f4cf866faca5e36ae4ef31bcef0', 2),
        ('prose', '**P7.7 r426 — THE ORACLE-STABILITY ROUND: THE OR', '469affa17cdeb3bc852f328e3d048f55584e6f3c01a01bb758702fe00e0251dc', 2),
        ('prose', '**P7.7 r427 — THE DEGENERATE-RATE RESOLUTION BAT', '5972c4e397e6bce03e5957faeeccd23f34326e34ca467814eeffa62d81fd35da', 2),
        ('prose', '**P7.7 r428 — THE GENERATOR FIX ROUND + THE MX C', '40650b8711981ba1fa74c399ab90897192d50133362f50a822018bbe78a6f4dd', 2),
        ('prose', '**P7.7 r429 — THE ENGINE KV-DTYPE IDENTITY TAG L', '17a59431b8799d5360b4d66e957351e069886960b85a0e315916ee80d6f5f33a', 2),
    ],
    'docs/TESTING-arc.md': [
        ('table', '| Component | Specification |', '6076dc3df04c977ae961bf327486823b75f8bf976cea42e61745270b1a0ed056', 7),
        ('prose', 'Every battery runs **first-traffic** on a fresh ', '04fc6a95ff5f2226f9a83b6f5477e3b3103c4dffccc171d83fe69d6bd8d461c6', 12),
        ('prose', 'First request after boot ("survival flip"): engi', 'f10338f035ca8226afb51d145f13f712531f9e0b9d93794e086e2aa87e785a40', 4),
        ('prose', '- **solo200**: single request, `max_tokens=200`,', 'da08c1dd6ed14b09687104879aed70ce1cb04f65d85010844eb73577d46f6e17', 8),
        ('prose', '- **t1 (cold turn)**: fresh document of N tokens', 'd7baccecc7088f58f4b198f7c1225f7a6a952566cd17810ffffa583259c282d1', 12),
        ('prose', '`bench_prefix.py`: external churn sequence, then', '8bce11e99078af9c5099154b8ebad4cfe0abd8a64a9b5baddacf3af3490b81e2', 10),
        ('prose', '`ruff` (0.11.7) whole-tree pass, `yapf` (0.43.0)', 'eec826696ee1e6f1cda005ebbd61cec2c1f45de83940ce7d1e4f0fac886f19c0', 5),
        ('prose', '`tools/bench_run7n.py` with flags (`--temperatur', 'af168d7164ab091ec32276990cfdcc7d8036628d63e8cfcdd08d3215540cfdc4', 16),
        ('prose', '15 probes against the live server: well-formed-b', '6583b0b2c91c26e027c402a66b6b3245ad7b7348b1d5d618a125b3634cfbab73', 13),
        ('prose', '- **Feasibility wall** per rung: `n_max = pool /', 'e1587d1eb694aeda8a89d6b1bc2a0acf4b6b4e37e478e8ec61c91ca667f5da7e', 22),
        ('prose', '- **align law**: never remove `--mamba-cache-mod', '9b898c849771f0c6f605ad11c388fe442448b6cd9bdae3ae7049b5e1f00df60d', 19),
    ],
    'docs/envs.md': [
        ('table', '| var | value |', '1acb5b3e1fec1e67d1a5bd54e47329d08eeb31a6743a1f3c741e4a34f54d6ada', 12),
        ('table', '| knob | default | consumer (site) | patch | dis', 'fe337fcafe01e4086fe4493dfc6aaff308ff4ecf9b78502b47de6b6fc770b1c7', 16),
        ('table', '| knob | default | semantics | consumer |', 'a5316ae8970da22bdd166bbd1e41b0a1a1b26bc06e37af0ced57cd96259477f0', 12),
        ('table', '| knob | default | semantics | consumer |', 'dfe47fd20ddad87cea4ec28d7e89ed7281b12a86b8f22af42de9b02f5cba7709', 8),
        ('table', '| knob | default | semantics | consumer |', '477bbd4a29cee73701e5da7b026443d644f387e0e3637e921e7d3c26b4f7e27a', 3),
        ('table', '| var | default | semantics |', '5e9064ac3fb8fccb781bd392df5bb0c78fff1d5696ba8c19e4dae9092b8bf3ee', 5),
        ('prose', 'Dropped at r45d (no-unevidenced law — declared, ', '989cd22b4a2e334b3732641d04228ef034fec29de2c9e4b50609f5d472e9b913', 5),
    ],
    'docs/release_notes.md': [
        ('prose', 'Every release below is based on upstream vllm-ga', 'e6af7d21549302c2a611fc6f81d8dfb8b8272977b1cfbfca85d3e7131c35a65b', 7),
        ('prose', '**For the user**: `ARC_KVDTYPE=fp8_e4m3` (the ce', '069c554a6fb1e2b13b2797f3d6723509e185122e01f13ad064c0ad3296727637', 18),
        ('prose', 'Superseded by cert31 (2026-11-29). The arc7mx bu', '0556189395f793df4cb070857db603f1f81fa024b887515fbb390e7d36502811', 21),
        ('prose', 'cert26 + the r225-fixed `arc7mx` build25', 'efff72b5b163bcaa20d5409fe9b79a39811c20921b4b20d2114039ef973a1f72', 20),
        ('prose', 'Superseded by cert27 (2026-11-23). cert25zc cont', '5c8bf9f295f3bc246fc0485376a2914c8d95145dd2e073f8b4d57890d7a7cab5', 16),
        ('prose', 'cert25zb engine + the Phase-7 closing rung of', '295f5c26d2cdc21e25fe5bab79ff723080284115158ac529bbbdd0961afc2250', 14),
        ('prose', 'cert23-lineage engine + the P6.47 lane:', '45f799190de916cc6df26d394db1ddb1aab66541323be4d2bdc173e3272085b4', 15),
        ('prose', 'cert22 engine + one patch module: every XPU', 'b8610aee466e6633dd7bcc26402b0f47417d84431a1f48e9b594dbbb30209b73', 7),
        ('prose', 'arc5 wheel: `_xpu_C.fp8_gemm_w8a16_mxfp8` keeps ', 'e0a443bc758dba3ee86a52a4ee6b7a32d8f62cf8063774ccf65c717ac3d73e7d', 4),
        ('prose', 'arc4 wheel: `_xpu_C.fp4_gemm_w4a16` — online mxf', '7261cd03f50b6be530054e1d0eb7643a8db3cb9a73e76a68659b060b83e663fd', 5),
        ('prose', "Wrapper dispatch of gemma-4's sliding-window hd2", '189e92e3b1888c1744329774f63bfb642024ed2add26099bdd110a8796f90a4e', 5),
        ('prose', "Wrapper dispatch of gemma-4's full-attention hd5", '47b8a305eefc68a8378f20e4e7c7d5d897018b1f2416b6f36efef30fb7bd7330', 3),
        ('prose', 'Two-override `ArcXpuPlatform` patch (quark in `s', '34cf4d072e41b0dd7ba9e1d56ad53a5446d26288b7a53378b5e884305477b751', 6),
        ('prose', 'Patched-`libccl` overlay: `CCL_SYCL_ALLREDUCE_FP', '828728420eed24f2f40a335d9f7e41fc51e5d95761e897a17e7158fc2ed2f65f', 4),
        ('prose', 'LMCache off-thread store (`VLLM_ARC_LMC_ASYNC_ST', 'ac9e3e1cae762331a2496825be2ae138e2d912ed2d5552e50653c769b497ceb3', 3),
        ('prose', 'Root-caused the TurboQuant corruption to three s', 'e788140436045f05f86d120e314230b48d4796e0cc96ad5ce041639b8329ccd1', 7),
    ],
    'external_patches/lmcache/README.md': [
        ('prose', 'off 0.5.5+arc1 = P3 / p40)', '7c236b28297c02848a6e47ea4a6370326351c7653acc0be840383bf35016f8d9', 1),
        ('prose', '**Framing (plan §6): C-base + D-deltas.** The ba', 'b1a49494756bddc916a18e133ad2ba21000d263372ddfa25a31ef3f62ce6f1d5', 6),
        ('table', '| check | C champion (llm-scaler-exp:v1.2.35) | ', '43906ed6f6c7121bce54fde1290f5540a73428f262fc4078b4241a09a2804d43', 6),
        ('prose', 'D is therefore NOT an alternative implementation', '8ac97eaa4e0c70c0ac28d072896c1edb341c42d78f4e02e1a80e797f4adc789d', 5),
        ('prose', '§12.6 backlog ACTIVATED)', '4c1fc211a1d8de3f154bceda5b087f72407ce012746ea05113a278f7f87a428d', 1),
        ('prose', 'The wheel base moved 0.5.5 → **upstream 0.5.6** ', '1a49b3121f307689f1e8d49e758c8dad7f9eec3fe9b70c63614bb3bfa786d253', 3),
        ('prose', '**0.5.6 platform restructure (why e01 changed sh', '1c0d696337956dd0c05dc749d30ad8c52e62168c77294e2c662c89d37975838b', 9),
        ('prose', '**Current patch set** (all `patches/`; apply ord', 'b3b65ab885305cbe6bd42877db27d6efdbbadff348b135052a5edea7a98a57ca', 2),
        ('table', '| patch | replaces / lineage | content |', 'f9247e8edea08d81431c68d9339b68b8f6616b9da9c12fb841af293d1fff9700', 6),
        ('prose', '**Kit survival audit (r43 wraps, 2026-10-30):** ', '59e4541141b6a115059fc81a09469247b4b51e901794091b2bcbf3baae3335c8', 9),
        ('prose', '**Identity reference:** OFFICIAL lmcache 0.5.6 c', '5c9858037c485fa58d024104510786d35d286cb8c7e8a4ad69cab69249ec74c1', 4),
        ('table', '| artifact | md5 | source |', 'a3da09886165294af36fd384ceb30e97e631aaab099b8ff51b8a217ccf14526f', 4),
        ('prose', 'Base = upstream lmcache **0.5.5** (commit g05a01', '4c59909dcda1021944df6ee5baeb47606f55a76c2fdb4e7c8e4937f788b8823d', 6),
        ('table', '| patch | file | e-slot (plan §6) | provenance |', 'c000fe0b07a4466d8da2a91774dd5bc1aaff639d79b690d25da79099c1d612f4', 5),
        ('prose', 'The SYCL XPU ops backend (`lmcache.xpu_ops`, pla', 'c2f8121e4b1d169f74d7ec26f0d3d0e065a3f3f74e1baf4e202d1e7f870410c3', 5),
        ('prose', 'The r30 first leg exposed three vllm-side incomp', '56d26b353e96a6a6e75a5fef6217be6795c4ecdb7bee1b1d7c77f3038514092a', 4),
        ('table', '| patch | target | provenance | content |', 'ab737e7a461512ccee1f238b43aa9f50906c0d19668ee0a8ba0cfac35cc3779f', 5),
        ('prose', 'Also discovered en route: lmcache-0.5.5 runtime ', '3f36639f4a2ddfc740cc0ba29f74a9c26bdd9c2a713dd4689d299cd8d54d1329', 7),
        ('prose', '- **The 256-byte floor bug family (4 sites, floo', 'e78066a151a372776e90928174e5c9e36f7a53c5f557bb5ed7dd71bdb3634a90', 24),
        ('prose', '**r32 clean-boot battery** (full evidence', '476b375b0da97db0270036cc5afc10ee4a147d0f0b9904e703a56f43f3a52bf9', 9),
        ('prose', '`build_lmcache_arc.sh` (rig host): fresh sdist e', 'c6075e154094becaf49e447a0f366140e78db1fd55a93c0067cb2a2ec517c13f', 8),
        ('prose', '- `unpin` (D cache_engine v141) → **e03 present ', '09d0bb0834bb534ca6c340028471e053e37cf8c1731550fff1ad11efec2bf4af', 31),
    ],
    'external_patches/oneccl/README.md': [
        ('prose', '<!-- SPDX-License-Identifier: Apache-2.0 -->', '080fb1fd451421d2c171aa9cd52cae388cbe7cff5523287b4a3546f9700437ed', 1),
        ('prose', 'Pinned base + patch + build law for the fp8-wire', 'dc2b2cdd39e24f2b51b4f168b54c32c10f1cc02798b792555b21d49146474ec4', 6),
        ('prose', '- P6.22 r94/r95: the dominant prefill AR is 76,6', '3bfaf86c473815ad18b08052ae63069650ce1dccbf29da52939faf88f4f7059e', 9),
        ('table', '| artifact | value | verify |', 'e61bc854f60ffd93eac9919c8bd92be59084f44ebb74beb3d902d1b1ac4200c7', 5),
        ('table', '| patch | content |', 'd98d01c45371a09af84000ca3de5893771e2bc1c78158cfda0c399a09986b133', 3),
        ('prose', '**r97 verdict (2026-11-05): GATE PASS — 1.65× at', '38bfe048bb20a55816d204cdd8a45d076458a48ef511368ea09e5ae59458f943', 16),
        ('prose', '1. **Cross-rank agreement (the load-bearing one)', '93cc60dde2ffbe186ef44a9b2933ba23aaa44441d954ea0351c7be269effe548', 17),
        ('prose', '`tools/build_oneccl_arc.sh <mode>` (rig host): p', '96d93950424102b591a57791ff4cc31522829eeb865380a612cbf411b17e0138', 11),
        ('prose', 'Overlay target on the certified image: `/opt/ven', '517db1faf451cacefbaf0391d430b4c0dc92867aa90b63ba01cdd28e972620dd', 15),
        ('prose', '1. engine — existing ARC_AR_TRACE census + ARC_S', '99020ecf6ea16fdf63a3b25dcb63c67895536c0d8d101185b07efa08161b14c4', 6),
        ('prose', '- r96 phase 0: stock rebuild races the 7.78 ms a', 'b04ca0a9bf6fa643d463e56df35f26a2f2198deab8f81a5792726f379c3b0dfc', 15),
    ],
    'external_patches/vllm-xpu-kernels/README.md': [
        ('prose', '`patch_vxk_int64fix.py` widens the 6 bare `state', '88d4aa68a723b872cfc41045a74abba7656b0561301072d144e0c8df78fe2a1c', 6),
        ('prose', 'The arc image venv runtime is `intel_sycl_rt 202', 'ff29f02fe75d7925dce52cb76a96af5078bdc94b4c872363d445f8b3f6c7cc16', 3),
        ('prose', '- **arc1** (omix 0.1.0-devel = oneAPI 2025.3): w', '12f105aa8cac2f2c0287f712b1bb96558b2c68906369a806e29dee4ec0b35fa1', 9),
        ('prose', 'arc3 = the D-lineage v78/v88 recipe shape (rig `', 'a0d2d6c81b1c40add08d3446f61edf716b4ab7dd7e5b36926f671cd4f9fcc0b8', 8),
        ('prose', '- image pins `vllm-xpu-kernels==0.1.14.1` (PyPI,', '3781120627ecd7769cbdeae57fc6e0d9014d1730278a7bde795f6602e22562ee', 8),
        ('prose', 'Overflow condition: stride(0)=524,288 × id in in', '66c7d1a8abbd05a42861910ee3fbb319fef148d95390d3bdcf057ff308de91ec', 4),
        ('prose', 'Port of donor kit `C:\\Projects\\vllm-iexperimenta', '4c51a333fe0e7f8e76ff8456e6ab8ca46eb916f5a36c0b0c14c2bc843376ca4d', 8),
        ('prose', 'Wheel `0.1.14.1+arc4` = arc3 tree + these 5 file', '4ca305cc42e8403e386ea6dde3b52277b4c495e6207e9ab702590933020a2ed5', 4),
        ('prose', '`jit:gemm` where stock W4A4 lands `matmul:ref`. ', '5c4a9f583d1b5f4b7fa578a8c5415560e5d1b205c1c5073d86f8d9d779ac2ee1', 5),
        ('prose', '- **≤24 jobs with W14 live**: 52-job icpx build ', 'fca59c5882ead057aeeab4de38b35f45beaf517d4bc68ebc0d1e352978ef6287', 12),
        ('prose', 'r120c window (arc4test = cert19 + arc4 wheel + o', '1bd28dfaaef4a2ea0e72c15463a256d8a77ca12b0a2c6da82c7d9e586e46589b', 5),
    ],
    'external_patches/vllm-xpu-kernels/arc6_skinny_v017bp/README.md': [
        ('prose', 'Sixth arc section of the `vllm-xpu-kernels` whee', 'e9bf8f1cd6a68b1dbfb9ddc2c764d2791a5221f645d4b7165aa58afa35685d93', 5),
        ('prose', '3. **v0.1.17 Option-B backports** (`patches/`, c', 'eea233f5bf4c0ca95632847151e1a59d56223b7017ba1e143e37893a8b4bcae1', 18),
    ],
    'external_patches/vllm-xpu-kernels/arc7_jm_gemm/README.md': [
        ('prose', 'stock f8 big shapes 490-530 GB/s; small L2-resid', '38b032b2f48822a5d997a8427964e365df55bd7b9f0fe35815aef32f5d6dcfe8', 4),
        ('prose', 'Cut-10 verdict (arc9 wheel, sha256 `54aa858f…d18', '578a0a13cefa8ed1f46d52731717f9d38992d4bfc42c433b60f06ce1ccaff0b8', 9),
        ('prose', "Any future custom-GEMM lane must beat stock's 60", 'dc5dfc6e63d3bcc1a4b0cfac838808f312689dd72c48a7d9d54748d9851acb69', 7),
    ],
    'external_patches/vllm-xpu-kernels/arc7_mx_attn/README.md': [
        ('prose', 'Wheel section for `vllm-xpu-kernels` 0.1.14.1+ar', '8fe9f5141ef0dacb553496d949ee0fd5b1cbbfccd3bd48267d016b2d5e9faa9a', 3),
        ('prose', "The ctrl lane's kernel is `cutlass_paged_decode_", 'a82a7faaa1238098efa6108e872930f12cedaa3990764c78619fe9009742002c', 10),
        ('prose', 'The tv_layout fix cleared bitwise to 0/1024 on A', '8dc6cef7666532a9482138eb151baf0c1a353f2aac55e14c9a2ecd104664878b', 8),
        ('prose', '- max|dp| == max|p - bf16(p)| exactly (1.71e-3 m', 'ee1719bebd886c0a35a7186ef12555d260162c51ebd6e4ea22b7f817b07d6947', 8),
        ('prose', 'The tf32 PV atom (interim fix, run 9-12) shrank ', '06a1258c6577d7ec30f4fe677632357c1ac7ddb5694f60c4c925b70e8d95f033', 12),
        ('prose', 'Final fix (deviation from stock, documented in-t', 'aa5212164a9ba39b6c03c3a5b64eebb6b232d4ba491ca44ef5c2296c3aa1494c', 11),
        ('prose', 'oneAPI 2026.0.0 toolchain, `vxk-arc3-builder` ho', 'bdaeae20324746e4ae04e757eaf09b1c24b1f4e5d03c632dd36f3da036dff60b', 4),
    ],
    'external_patches/vllm/README.md': [
        ('prose', '- **patch #1 `patch_arc_xpu_attn_launcher.py`** ', '8614363ecb5c125da871a468b5171bd92dac0b18f40852a6d1b3d512100b32ae', 37),
        ('prose', 'r108ab closed the launch-config lane at the ceil', '6d43817d5878141ba09b61938070ee7e1ff328daf09d1d5526516d5024f85a8a', 14),
        ('prose', '- `softmax_segm_output` `(16, nqh, 16, head_pow2', 'b3fa81e293476d467ea15a21184f251c9bd551e539e62cb36f0c4af221b95c07', 15),
        ('prose', "cert12's table makes each tuned config a kernel ", 'b5794c625d38ce344ee8bc0b7f65d61ea0b9dc03e4cfd9fa72372420179df352', 7),
        ('prose', 'cert13 proved the warm mechanics in-engine — boo', 'a4055449452d43f1e5522ed066bbc2ef92c5b77d21b6cc3c4fc9af2b64aa5a01', 12),
        ('prose', 'r108u (cert15dbg, banked `phaseC/cert15dbg_boot/', '5dc30471670a86950039a72d290da898750bbf9cf8b7c9c1a775f99fd4f038bf', 19),
        ('prose', 'P6.28 gemma-4 serving "froze" on any real prompt', '38bf3ba337dae47be813f3592b260dab576b0eac182ceab07b2ba1810fbcbc72', 10),
        ('prose', 'Headline sweep numbers (per-rank GQA 16Q:8KV, fp', '351193a3fafdff7c122a0ef8b0d1a3e72ba7536647d234acf7c5c5918bacbecf', 4),
        ('prose', '- **vLLM PR#60418** `[ROCm][RDNA][Perf] Add tune', 'e7a6b012c7a99b65e0e51c8acf07216950b897e12ad061751c7d3eddbfbe8d78', 12),
        ('prose', '1. patcher: `--audit` PATCHABLE → patch → `ALREA', 'f7a0fa5ad8e81ed907486f13054060fe8b519ffc05191b38800422991c306256', 10),
        ('prose', '1. patcher: `--audit` → patch → idempotent re-ru', '72282f632b1b7b5fa8c5e169ecde1ea7bb6214fc319944c6466f0f50b4033328', 16),
    ],
    'patches/00-platform/p01-fork-bootstrap/README.md': [
        ('prose', '- `vllm_gaudi/__init__.py`: `_HPU_AVAILABLE` run', '3a516a6ee12925ba5b5e93f67cb876ad37fbd331b05d43e9e8b417eea4037dc2', 17),
        ('prose', '- Dormant-HPU pattern + gated `_register_hpu_ove', '2a6e93f714cd3f941670d506796c237f750cbfcf5f65d1c2ab5dc0835ccd5079', 8),
    ],
    'patches/00-platform/p01-fork-bootstrap/TEST.md': [
    ],
    'patches/00-platform/p02-xe2-device-detect/README.md': [
    ],
    'patches/00-platform/p02-xe2-device-detect/TEST.md': [
    ],
    'patches/00-platform/p03-mem-info-monkeypatch/README.md': [
        ('prose', 'On Arc B70 the accelerator-level query flips to ', '99df81dbe6e257230bbd843e92e3c3e56d930d4049650e8231de28c0ca61b35d', 9),
        ('prose', 'Radiance `patches.py:patch_xpu_accelerator_memor', '16e07080075a33a496e05b45c51bc283384e963da56297f145695a9387a73c1b', 3),
    ],
    'patches/00-platform/p03-mem-info-monkeypatch/TEST.md': [
    ],
    'patches/00-platform/p04-xpu-graph-posture/README.md': [
    ],
    'patches/00-platform/p04-xpu-graph-posture/TEST.md': [
    ],
    'patches/00-platform/p05-gmu-conditional-relax/README.md': [
        ('prose', '`ArcXpuPlatform.check_and_update_config`: when `', 'f77a67156a6f37526fb607800f0aac5140bd71575c6e3c0e4c433cabb15a5c82', 4),
        ('prose', "The D champion's certified B70 posture runs `--g", '9e30c54e1f780f9b8abb08e2141d9c57d6ebd1d8feca799443dc10f0c8e8e8d9', 4),
        ('prose', 'results/2026-10-27-p1-platform/ — serve posture ', '2e481714a78622c19e2a69ed50d99c0e0c2980b9e74e4f8e853f30602a1a4259', 2),
    ],
    'patches/00-platform/p05-gmu-conditional-relax/TEST.md': [
    ],
    'patches/00-platform/p06-xgrammar-posture/README.md': [
        ('prose', "Port of D-champion's `V1227_XGCOMPACT` serve app", 'bba3ec37ef6d93f03f4bbbf5cd4efe9718a1fad4699a900193ec3d42e559e5dd', 6),
    ],
    'patches/00-platform/p06-xgrammar-posture/TEST.md': [
    ],
    'patches/10-attention/p10-gdn-attention-port/README.md': [
        ('prose', '- Core 0.30 `gdn_attn.py` (548 L) is an evolved ', '7e7094436634bad15b7f1a69b9d3a5c4557f99d43fe2e278769a5785d1756b82', 10),
        ('prose', '**Delivered on this item** (r23, results/2026-10', '1f13ac466b39806d87575f49fa2622c6711ee209bc9662897cd46edeb6228cad', 5),
    ],
    'patches/10-attention/p11-qsa-esimd/README.md': [
        ('prose', '1. **Checkpoint ground truth** (`/models/target/', '6e599ff278d1a70d65ca0f5fd8b3476f46f3d0ddcfdc337bed5bc52b04f10830', 24),
        ('prose', '- **p11**: closed as VOID-for-target (this asses', '1c8e5dbe1673523498823e9396307032dd140d979a7a18dade7726571404b9df', 14),
    ],
    'patches/10-attention/p12-gdn-spec-state-fix/README.md': [
        ('prose', "0.30's async output path kills the engine on the", '41db9f71dfadb11822ec7aa3e2a87c1401a68ded8aecaaa79d0d3763e5012c6b', 11),
        ('prose', 'Part 2 (GDN builder persistent-buffer spec_state', 'd99b2f77cbff0292238bb1787c3c4e0dc9ff91ca2921c85cb53287f324e7c9f3', 15),
    ],
    'patches/30-speculative/p30-mtp-drafter/README.md': [
        ('prose', '1. `ARC_GRAPH=1 ARC_SPEC=1` boot — expect: `Qwen', '2575a642e1140ebe0abce2bec9cddf94d6d6b30615281aabde003cae6493d7b2', 7),
    ],
    'patches/30-speculative/p31-acceptance-gate/README.md': [
        ('prose', '- `tools/arc_spec_gate.py` — bench-side gate rea', '8721cbe6e6873273bb7e7510cc26ba4a00e98c741b2fac25d48f65191ea756f6', 23),
        ('prose', '- Parser unit (rig, synthetic exposition with la', '59e1ad639b2b09a4eb3bed68fd221e1d1a1fd39ae1410a868e4bddda6b58cb55', 8),
    ],
    'patches/30-speculative/p32-speculator-graph-fix/README.md': [
        ('prose', "v1's default mode is FULL_AND_PIECEWISE — a spec", '6085f21fbfa9326db3cbe3e00bfdea937f9c121a284c7fc6ae60647db46308a5', 10),
        ('prose', '1. boot: spec leg with default mode (no cudagrap', 'f3914c019f71545692e22588168da1310d5d6ea117798dd02e4be11574a95ce2', 7),
    ],
    'patches/40-cache/p40-lmcache-connector/README.md': [
        ('prose', '- **Wheel** `lmcache-0.5.5+arc1` — kit, build la', '0f6b84e43d174962dca2f87fa8007778f78d72f4829a43e37c58ecb1392a94a2', 36),
        ('prose', 'Rig battery (first-traffic, timers-off): Stored/', '8122b8d03bf3fd589130d099a43b98ef9de704c15cf20c16ae457e28e01057a7', 5),
        ('prose', '- r30 first leg: boot chain of 5 defects found+f', '3ca6f3abf1848919c902d0139e34c2f5cf685ba9dcaf5b1e937cf6af8f6635ea', 6),
    ],
    'patches/40-cache/p41-hybrid-gdn-state/README.md': [
        ('prose', '- **Worker glue** `vllm_gaudi/xpu/patches/mamba_', 'e953336820edff40143d4d1f3500a69193badeba02c02235289b0601125f6110', 24),
    ],
    'patches/40-cache/p42-lookup-elide/README.md': [
    ],
    'patches/40-cache/p43-warm-t2-adder/README.md': [
        ('prose', 'Close the warm second-hit (t2) adder that kept w', 'fd3fa053c52421f39707b75e78811e5be8f4043c773938ac8133bb6fc8149a78', 2),
        ('prose', '- **TWO_HS KV transfer** `vllm_gaudi/xpu/patches', '35d8ca2a1ef441eb994586b26f92e55db11b4c02b8fb209e27771383300cc510', 17),
        ('prose', '- r33: N2/N4 integrity FIXED (fa08c36e); r34: v3', 'fd1e3b1e79dd75f87582f7224161ac136eac7951e69b6d5ec2592b0c5d0fa292', 5),
    ],
    'patches/44-runtime/p44-fp8-w8a16-route/README.md': [
        ('prose', '`vllm_gaudi/xpu/patches/fp8_block_w8a16.py` — re', '649472bff47e414320ca3cf445fa3b23c5ce238681128d2f4354bc1f6ee20112', 8),
        ('prose', '- r39: PARD lane CLOSED (architecture-gated); D-', '1d0079c977f5e21b72e48da7eb5bdad0f3e5edb1e16f3f6199f5916d9347832c', 11),
        ('prose', '- r41 (3e340999): solo **86.31–86.64** vs bar 79', '96efe03b1166337d2e1ae6d795c8e45121b085b3943e49902d8dcf7336e71e02', 10),
    ],
    'patches/44-runtime/p45-wheel-hook-registry/README.md': [
    ],
    'tools/pcie/README.md': [
        ('prose', '- Dell PowerEdge 16th-generation guidance: manua', '7022bccd844ee66f65b88d2efe0ead064ad01377d11c9fda8e34c282cbe6b202', 7),
        ('prose', '- B70s at `b1:00.0` + `da:00.0`; board is dual-s', '2c94a4329af10acf79f37e12d21c95be763beffdb904058557d61fab4116146a', 10),
        ('prose', '1. **IOMMU blocking P2P — RULED OUT (dead)**. Re', '65ed97c14967edadcb5eb6a31ed1970b5ccc3186b9b4912e1c8ed2d185e66494', 37),
        ('prose', 'Bottom line: traffic moves like the **P2P (direc', 'b1dd089bb708599a61d0ea27d8b272fc5aba4e8485bc31c809cee68c059bc688', 5),
        ('prose', '- Never run the D2D probe or flip host state whi', 'a023ea63a31ee0f881ff8a4dc361470b15a5f397a56d2b62c4111619cca8b17e', 15),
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
    for rel in sorted(FROZEN_BLOCKS):
        if rel not in cur:
            fails.append(
                "pinned fork-owned doc no longer resolves: {}".format(rel))
            continue
        want, have = FROZEN_BLOCKS[rel], cur[rel]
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
        if rel not in FROZEN_BLOCKS:
            fails.append(
                "unpinned fork-owned doc carries figure-bearing blocks: {} "
                "(new doc or first figure -- conscious re-freeze)".format(rel))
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
        print("r346 guide-block verify: FAIL ({})".format(len(fails)))
        for f in fails:
            print("  - " + f)
        return 1
    nfiles = len(FROZEN_BLOCKS)
    nblocks = sum(len(v) for v in FROZEN_BLOCKS.values())
    print("r346 guide-block verify: clean ({} fork-owned docs pinned, "
          "{} figure-bearing blocks frozen)".format(nfiles, nblocks))
    return 0


def cmd_freeze():
    state = scan()
    print("FROZEN_BLOCKS = {")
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
    return gate()


if __name__ == "__main__":
    sys.exit(main())
