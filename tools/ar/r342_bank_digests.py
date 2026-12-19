#!/usr/bin/env python3
"""r342 - the bank-digest census + standing bank-integrity verify.

The deep-truth sweep names the evidence chain "results/ banks + SHA256SUMS +
rig artifacts" - but before r342 NOTHING standing verified a single banked
digest. This tool closes that hole and is wired into tools/check_currency.sh
(the r342 law): every push re-derives the whole bank-digest state.

What it enforces (gate mode, default):

1. Every line of every results/ SHA256SUMS resolves to a file under one of
   the lawful anchors (bank-dir relative; parent-of-bank for sub-banks cut
   from their parent; repo-root for results/-prefixed and bank-name-prefixed
   cuts; bank-dir basename and bank-dir/logs/ for the early cut forms;
   /root/... absolutes are the rig-homed class and never resolve locally -
   the 100 MB / ship law: digest banked, artifact rig-homed) and digests to
   the listed value - OR carries a frozen expected-mismatch pin (the
   r342-classified census below) whose digest equals the CURRENT bytes.
2. Every unresolved line carries a frozen expected-missing pin.
3. Every VERDICT-bearing bank dated on/after the law-10 convention
   (2026-11-11, "banks with VERDICT + SHA256SUMS") holds a SHA256SUMS.
4. The pre-convention VERDICT banks are exactly the pinned 102 (the
   convention post-dates them; they stay complete without SUMS by design).
5. Every SUMS file's own bytes carry a frozen digest pin (a dropped,
   added, or edited LISTED line is drift even when every surviving line
   still verifies - the manifest itself is evidence), no unpinned SUMS
   file exists (a new bank's manifest joins the registry by a conscious
   re-freeze), and a manifest frozen as recursively complete still covers
   every file under its bank (completeness derived mechanically at freeze
   time: walked files must be a subset of listed resolutions - never
   hand-asserted).

The frozen pins exist because the corpus carries five EXPLAINED classes of
listed lines whose listed digest no longer equals the tree bytes - each
pinned with its CURRENT digest so any further drift fails loudly (a pin
going stale means someone changed an excepted file: conscious re-freeze):

- BORN-REDACTED (163): the SUMS was cut on the rig, then the lawful
  host-address redaction pass (the one sanctioned bank-byte exception, law
  8) ran before landing - proven per line by zero byte drift since the
  first commit + the in-file REDACTED marker + the results/REDACTION-*.md
  note series. Thirty of these were additionally never force-added
  (the missed `git add -f` of gitignored banked logs); r342 force-added
  them: 10 already-redacted files from their banks' original landing
  passes, plus 20 logs that still held raw addresses at discovery
  (cert24-gate raws + r212a-dispatch ctl) and took the byte-exact
  r281/r287 pass at add time (results/REDACTION-2026-12-03-r342.md +
  the r342 bank's redaction_20.txt divergence record: listed digest =
  pre-redaction bytes, pin = post-redaction bytes).
- EDITED-POST-SUMS (5): the 1090ce0e close-out amendment (S1 annotations +
  the documented professional-language sweep over ~95 banked documents)
  edited banked bytes after the SUMS was cut.
- SUPERSEDED-BY-RERUN (3): the r140c re-run overwrote the r140 gemma
  c131072 faces after the bank's SUMS was cut (the bank ships both eras'
  run logs).
- PRE-FINAL-VERDICT-CUT (2): the SUMS was cut before the bank's final
  VERDICT edit landed (r304's own title is "amended-verdict replay").
- SELF-LISTING-PRE-APPEND (3): a SUMS listing its own pre-append digest.

Banks are immutable (evidence law): no listed digest was edited to make
these verify - the pins carry the classification instead, and the original
digests remain in git history.

Modes: default = gate (exit 1 on any failure); --census = full report;
--freeze = emit the frozen blocks as of the current tree (conscious
re-freeze only, with the change recorded in the r342 bank).

r349: this law also cross-pins the GATE's own bytes (FROZEN_GATE below)
- the r348 invocation catch-22 closed (see the FROZEN_GATE comment).

r350: the results-corpus residue freeze - the always-loop question after
r349 (is every tracked byte under results/ watched?) censused the whole
tracked universe against the manifest layer and found 4371 uncovered
bytes in four classes: B (2600, under the 102 pre-convention VERDICT
banks - set-pinned, digest-less BY DESIGN, the disclosed class), C
(1205, under the 24 unpinned pre-convention non-VERDICT working dirs -
pinned below as a frozen DIR SET, B-parity: membership without digests,
the working-dir class ranks below the VERDICT class it mirrors), D
(64, the results/-root REDACTION-*.md notes) and E (502, uncovered
bytes under pinned-manifest banks - including 40 VERDICTs of record
and 31 companion manifests: the manifest layer proved every LISTED
line and the manifest's own bytes, but nothing demanded the SUMS be
the WHOLE bank for flag-0 manifests, and these banks predate the
born-complete discipline; a tampered verdict of record or a tampered
companion rode silently). D+E are pinned per-file by digest in
FROZEN_RESIDUE below; the no-growth arm demands every uncovered
non-exempt tracked byte be a pinned residue file (a new bank must be
born complete - the banking chain already cuts flag-1 manifests - or
consciously re-frozen); the C dir set is equality-checked both
directions. Banks are immutable: every pin lives in this tool, no bank
byte was edited to make anything verify. (The discovery census ran
five revisions; its raw-name coverage matcher over-counted the residue
by 81 files - the early-cut bare-name manifest forms, listed and
digest-verified every gate run through the anchor resolution - and the
law derives coverage through this tool's own resolution semantics, the
only form whose coverage claim equals what law 1 actually verifies.)
"""

import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

CONVENTION_DATE = "2026-11-11"

# ---------------------------------------------------------------------------
# frozen expected-mismatch pins: sums_dir | listed rel | current digest | class
# (generated by --freeze at the r342 landing; see the module docstring)
# ---------------------------------------------------------------------------

FROZEN_MISMATCH = """
results/2026-11-10-p636-legA|./ANALYSIS.md|11b3bfdb50a3ec7c356924de61e6d05947f1bdb51dec534f09d10cfc90b20aee|EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)
results/2026-11-10-p637-reports|./gf8/serve.log|c009597542b6134265f941833c5f37d556d821405716cf792205ee534fbc667e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./gm4/serve.log|e1e5c36df36a7927a92ca82b57b67f6693da6e10fac698e011d8d0211f31a847|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./gm8/serve.log|a72ac5ca8d80bc2f6dacebd4247bf1d90d69bbe3b156363664f03955b49b303d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./kvauto/serve.log|85439dc4ca5c06712b4abf07e22bc32aeb346e652b87fad70ba2dcc054cb156a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./kve5m2/serve.log|d70cbdf9b0e6354ab80d8eae20a7991297f7e5deed5dfa99ad61ac873426d878|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./kvfp8/serve.log|251037605d3f8b054d89cf9064d018854c33261d28f3d3c0835bdbbdef9370a2|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./q40/serve.log|4f052c3b9604ecfe08a5c568a09a0ac6b24a8b401825c767df270a2e802bf308|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./q43/serve.log|857cc2b745ef462b14716425a24f11dc8c9d14699e2c9d1d85d67acbeb0ecc24|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./q80/serve.log|5f37b96d097cbfca6dc8ab4a821ebeecf4e1602cb0f75508d9297e5fca0e61cc|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./q83/serve.log|b9215363a3baa48ced33b2ed0337b32686555706454ad93cb9aa5eccf9d0f3a3|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./qf0/serve.log|4d123e3f2e8a508a7d90142c554b9bd2e5db9b95efaa3cc1cfb083ad4eb3be3a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-10-p637-reports|./qf3/serve.log|c409e818e41bc1a162c8ec8789515ae3211888c602b28fcf49e5def22a05a4be|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./gf8/serve.log|62eb259e32e288126b7fe9579150b3a5eb45ee097696ba7f7ced6eb357e97fac|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./gkv_auto/serve.log|2e238222df99f79abc88ec967b4481322f1975f161caab1f97a78d712b527926|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./gkv_auto16/serve.log|60446b52d59830961c75323e89fca629f6ae012deed1c200789f1dd9ec943ab1|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./gm4/serve.log|2d8a17a71fe9d5488e829560161a5debb197777087d8d053d114f029bbd2f121|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./gm8/serve.log|0fef5fb15bb5b9ab6f3b1e38a8c2c0fa9b542d121f87043f0f430c66cc97dcce|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./q40/serve.log|ba923992eba5300373e77b1246b005e5eb86cb95f0d6ed28d97308a04fa68fa4|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./q43/serve.log|a9c24b98e5fe117b126cb4186fa23de980819502cae41bbe2de51081235a9a93|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./q80/serve.log|672fe889f56f91375d62225055e728b8142c68ecb58cc47c035a49d898abe093|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./q83/serve.log|aba5917bbb92aeae5f9e7283f3238a4d68ddef5393d798d3c93f1596cc0d8313|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./qf0/serve.log|1e927198d3dfcc5c0f2f6f2c9bbc485274fdc6a09dac6a907ab7c66fd8c2c51c|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./qf3/serve.log|a0ad373e126dc399b4cab28a8845d8dc1dfaa897e13472f72ce3d71d72f832fa|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./tq_3bit/serve.log|7627746a08ca1e4b75089d80350f98ec01bda1ff37b155fd51fd581a1c79e36f|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./tq_4bit/serve.log|c8dbb7114d814ca659d98140a62943a47355f310d0092296e0c8e6b9730a78ad|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./tq_k3v4/serve.log|2449a3905c5b19bb9255a70a7c4bd89575aa8dcd127e4c31c670ea48a999a0fa|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p637b-conc|./tq_k8v4/serve.log|3fcf2cf8d4b22cdb55f4528f31a9cca97e455342a7ba185a7b25fc8e6d1ed8e5|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-p647-mxkv-research|./VERDICT.md|323d2e8a6a2c2798fe7b08c1778fe1222c092a64660f3eaa196629fa67fe71f9|EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)
results/2026-11-11-p647-mxkv-research|./survey/WHEEL-KVDTYPE-SURVEY.md|51113e6bba816c1ceb6065591583713e8cac8d83bdd1cc539d71086117c9dda7|EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)
results/2026-11-11-p647-r147-mxkv-lega|./VERDICT.md|c850ce000ac492e9cfe2dafef6fe81c409d5dbb874b218ff0ae9312a6289a9bf|EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)
results/2026-11-11-p647-r148-mxkv-admission|VERDICT.md|faa5d7a6c84032d2c6762c45d2ae5bad82e6e0f30fdfea5f2d92568c8135cab5|EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)
results/2026-11-11-r140-gemma128k|./gm4x/p139_conc_gm4x_c131072_n1.json|bc8a27ca6c1b40a98968fe7180201728fbf41ec5e3b209c1a80e151eded86f80|SUPERSEDED-BY-RERUN (r140c re-run overwrote the SUMS-era face)
results/2026-11-11-r140-gemma128k|./gm4x/p139_conc_gm4x_c131072_n1_t1.0.json|0772cbd1308030d03f36acfb8a37ca133bf65cdfcb30e844a35ca32c11d02d98|SUPERSEDED-BY-RERUN (r140c re-run overwrote the SUMS-era face)
results/2026-11-11-r140-gemma128k|./gm4x/p139_conc_gm4x_c131072_n2.json|2fbe6608ebb9333abf3e90fd7f97f3a041420e92347c9419b6ad0ae67df18c5d|SUPERSEDED-BY-RERUN (r140c re-run overwrote the SUMS-era face)
results/2026-11-11-r140-gemma128k|./gm4x/serve.log|fad5de7226d9e6f2a5936bb578eb03a41db98322f08fca661f00c3df46bf7f00|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-11-r140-gemma128k|./gm8x/serve.log|de91bc5c7068f01242514c3879f1eb4e67d9994fa31dda938b431e662dcf8dde|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-12-p647-cert24-gate|raw/cert24/ctrl/serve.log|da5f6d9dbe5b81ca42a1414494feeedcb8a448001880951f413b6d38198a2e9d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-12-p647-cert24-gate|raw/cert24/m4g/serve.log|9a090ca874ebc039e390d63a3c124748484361bd62d95d479c2c9d9dc07cec2b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-12-p647-cert24-gate|raw/cert24/m4q/serve.log|1e1682fe0d2a869b9049b22d72f0fef3b31f362b06c65ea4cb17cbf46585ebe4|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-12-p647-cert24-gate|raw/cert24/m8g.run1/serve.log|c44145fffa026d3ed3aee87e4aae223ed06691ba904e12be2afafc44dac3acf7|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-12-p647-cert24-gate|raw/cert24/m8q/serve.log|2a2f6ad4f83ae94907ac3266a8cc65861e377f35367b133bd5e1a49d3e68c018|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./ctrl/serve.log|b88df7ea7eb17c335436893044e039776cc5e832e26d91f8de7811a2e63c20eb|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./g0/serve.log|fb000d4904c4550455b68a4100e64b2c6fabcfd373a0479fb0ad40ec2b3b407e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./m4g/serve.log|6af0f393b90db328b645ab81fd01e42d092069ec9cc8bae99652d142c309704b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./m4q/serve.log|4e97b9dc7f362c16c93a0cde64d19e18046f19f7cecb80d2f3067546380a5da6|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./m8g/serve.log|d7a069ebddcf715e615204c644ffa53a42bf9336792a13c6c8fec46374a9ddb5|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./m8q/serve.log|f4734a82fb3874685bfe3d54cd3ac21ec5113cc698bb22a4bbc886d4d36e4d05|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./mkg/serve.log|11e4e9f296abf503441a9889ef291628c2194161ed22d348c299293b5dbd969e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|./mkq/serve.log|4b670bbbc82b3c5f3aaa25653eee6a42ad10eda210f8f40e7ae20dd196bd1514|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./m4q/serve.log|bbb5825d51be9279dad7e33f9ffe6f28082a87621eb31362f236cca9b5a8b94d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./m8q/serve.log|f3648364c4a947dcf42b77eec5c454b7a33bb0b905b0b4f476fe9d8033157a80|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c16384_n1/serve_snapshot.log|da091fa422a57c885888510024de984dc2c50537cd082c96b4acf4c7597625c7|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c16384_n8/serve_snapshot.log|0be084ad617d574e4ab1ece4ae7690a2c0ab157f8f87aa65d6cefb26155cbc72|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c32768_n1/serve_snapshot.log|f413a4e94c88a0e40c7f146f5c0b4b9cb59d4a78ac0080a0c044af6278830e70|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c32768_n8/serve_snapshot.log|b332d75d2df04a7da165ef407d29604b3bec4fa573511ab104a1258cca23c000|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c4096_n1/serve_snapshot.log|3d4c61480602e02e0257b42afa6dbb13be2a184a8e4d67c4037d439565047082|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c4096_n8/serve_snapshot.log|ed6a69f58ed4dd8781ebbf750b607ac88de67259b2a1379ca8d5d4db5156884d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c8192_n1/serve_snapshot.log|9ccfe4cd5d4dbbb3a90ec9394970b464ff264cfa1bb75826c8a068f83f876a4c|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/c8192_n8/serve_snapshot.log|93cb3810e1488e54812d06a6c97e6414eaadf5cd56957160a3e8ef11ed3413b9|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq/serve.log|e4f5076455a4bc8365dcd7cf3c24b848906189189865852dcc48f397e63fb8c2|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/acceptA23|./mkq_bootfail_gpuconflict/serve.log|4bef0296d8eb23b2da09a76ba490bcbe4ae0923607666c567088b24f32b91189|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c16384_n1/serve_snapshot.log|f883c38c6679ea700fd3e279490fc1db72bf021bcd290b0fa281a8bd99762071|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c16384_n8/serve_snapshot.log|5d81d7c9c4cf69a29b210853e90e71224fafce2fb5a12dc8fa90cdc45b05d6d7|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c32768_n1/serve_snapshot.log|97f6c7a95785d5ee113fca25e41c1c538b0123e68b87b3c1c644a5f756da575a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c32768_n8/serve_snapshot.log|732a6fbda8e1a2b84591eab8656559b78d1114bbfaca544af28be8ec7297f7a1|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c4096_n1/serve_snapshot.log|09eec144024865de2f3e7da5dc8e733992ecf25febb5573957dab94ebc139cad|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c4096_n8/serve_snapshot.log|285fc44ea51182a657e769fb7fc2e4092206d8752c5a6917a8fc0ee11c2caa5f|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c8192_n1/serve_snapshot.log|3c0015b39155a98de655e02c8da7f97fc3192c1867a3e9f426895252b1193060|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/c8192_n8/serve_snapshot.log|90e541ca236446eb3e896076428ee74df4d53a816b1787322711475517e121d3|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-14-p647-s1-acceptknee/ctrlA24|./ctrlq/serve.log|f3de5527324e337058f82e82a9d4acf4bf8029a1c9faa88243501769f38c1783|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c16384_n1/serve_snapshot.log|1ea8568ff501b5c6fbc02a3e5e59194ff3bab977f331e7dfd61e0517896c38f4|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c16384_n8/serve_snapshot.log|59b31860e88d60cae09ac62ec344a5fb6664b04e195811eebc6755698ddebd9e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c32768_n1/serve_snapshot.log|49a68ed7d83e699e8b793423fe2610c041263553b96ed8e483fa31bf7dd6cd37|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c32768_n8/serve_snapshot.log|393e7448b3a368ff48ce49119dd500829c56a0ec792fcecb0d3258de6e115b31|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c4096_n1/serve_snapshot.log|aba705b68de9a15c40eb3804921ed65a65db476d7de37f957a2ec84b75fd1d1a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c4096_n8/serve_snapshot.log|d19890bab62d09156b60f96b41586b93750277dcffc82c45d15ffcaa0982feb5|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c8192_n1/serve_snapshot.log|771f02b99f0ec6ab3552a77c4a9508347f5c0070b013eed48a9bc848ec0f7829|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/c8192_n8/serve_snapshot.log|7c31b8d966ae2761fbc4ffe640660dcd4b8b7344c18d21e8dd1c96c5b518b3cd|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-b1-v5flip/flipA25|./m4qv5/serve.log|2c47447d976fe534bf4ba7baf6b5b9e01394cf44a64b250a5327aa5ca942d20b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-18-p647-t1-attribution/t1A26|./SHA256SUMS|89e2a61aaed043eb8a4c0e4bcc4c96172fb8ca100a9451b97e33d7bb99e0523b|SELF-LISTING-PRE-APPEND (SUMS lists its own pre-append digest)
results/2026-11-19-p647-cert25zc-battery|./ctrl/serve.log|4ceb8f5469f3e68db2ad5d91e1777f9cff062dbc7760c61e05bedf9d9109e183|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-cert25zc-battery|./g0/serve.log|60d03d0f0c119ae98eca63260aa34320f70ee167e472904533d74803a0cc8026|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-cert25zc-battery|./m4g/serve.log|81d5f3f8f85b4cb5b8a33a9a9a16fa64834725432229128a757af70d2fe9f4d9|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-cert25zc-battery|./m4q/serve.log|2f62c09c6bece92fbee466d73c7ceb2faf024ae2d0fe55f873df22e8d51b5293|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-cert25zc-battery|./m8g/serve.log|4a7fdcf296e0a57ed7ed1426b942b2bc2019f16ec2cbe64f6be7648caa45887c|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-cert25zc-battery|./m8q/serve.log|1caa07775fd79d1c81d4ec19a814dff85b03b40e50cbfcd7d38a67940bc75381|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-cert25zc-battery|./mkg/serve.log|25074b592736104b3dedf4a4e648dd1db7571467a7fc991da53f9dd0cce7aa8f|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-cert25zc-battery|./mkq/serve.log|51612612bdc45bcb568317d605fdce8e99b9d06b81866b8fd18c7d29486e3f8b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c16384_n1/serve_snapshot.log|0f86e6cee64082691b3735ee0db8884ed40cfa177cabddc26c61bd756f51b214|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c16384_n8/serve_snapshot.log|b432ec71548a74b9fe8bacee845a8fefc8d84a1fd0d177638b606f4b17ab3bd6|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c32768_n1/serve_snapshot.log|9e81b35c6f868265252d7e9de3e113ac196e02feaa6dba9578b8841dd00266bf|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c32768_n8/serve_snapshot.log|4de9e6171bd85b7153004cc57787cd8763067850d225e862a43cdb03984c72f8|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c4096_n1/serve_snapshot.log|cfa497031c92c6a8e3257785799ce353d3ddcf1a6463859e276d58611cbb0620|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c4096_n8/serve_snapshot.log|a5e4c0f80735f34d63f2760b6d388107aa010625ea1ef86ca531c22afd21f93b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c8192_n1/serve_snapshot.log|f66341ea630f802ba3dadc69540fb359049cff2f09930a68862be7a019a5d725|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/c8192_n8/serve_snapshot.log|4ad9b5dd7f5eac15e5685154d2a7f91f4d609d8884a5105e8873571f47a527c6|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m4qtf2/serve.log|d5d8ace03e9d579f12096dd607da66ab06487c7eb36b55d275ab7146e61c814d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c16384_n1/serve_snapshot.log|6cc4745f5b1dc6896b34ddf6c5b3044aafd5f334a9879b7733764abe0930ee72|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c16384_n8/serve_snapshot.log|3de61394899b1e68ed1eca020c7383939072a4a732dcd1dcecfa85b0446e1de2|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c32768_n1/serve_snapshot.log|fe11e0dba6a78c70410ecae732c443ede40680df4f109e10a19588d54ccaf80b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c32768_n8/serve_snapshot.log|3b3b7dc00bc162882c160685c536f2e8657764b4f7aff684e32430d66058dbde|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c4096_n1/serve_snapshot.log|b8789ac95240c4bd99f1120a96fc2f6a5b066b8f07784413c3e9d08f2a091c96|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c4096_n8/serve_snapshot.log|699db5b46f96bf4d930c857dd30909b040a29e521835a6eeaa0db76bacaeb106|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c8192_n1/serve_snapshot.log|82cafdf0d3d118852347a71d634cdffe6de2fc98fd9993ba0cd596e5c8261493|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/c8192_n8/serve_snapshot.log|705552f831c05c6e7c2bbb12ee88140d2d8e709bc7ec014e2f9d6249ca82ad4e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./m8qtf2/serve.log|4fcab9fd2e87c8ea2b34316c4b9b2c35021d7c04153a7188a636b0de74027d6b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c16384_n1/serve_snapshot.log|aff3df62a6e78ace46de9eeca3a5499e921824774c308c61eb289c8b23acd6c8|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c16384_n8/serve_snapshot.log|a6eb56c22a981a93af8396cdc45ce2d735146e921ddac2ed4c0e8edcaa724c4a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c32768_n1/serve_snapshot.log|7aa2d89fa1240cd1d7947ee936214695a0e7756e5f88a34d862b402420f72ba8|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c32768_n8/serve_snapshot.log|1f77a2bdd48c9a9ea9bcf9873060e22e3c5c10928bdee1fb9c22012e9880b235|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c4096_n1/serve_snapshot.log|b02175d1efb789f41f4c047d14e3e218c5e6bf899f2ee5a0e51b82787baf0d38|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c4096_n8/serve_snapshot.log|827f23bc751da23fe632f24417d87efdbd99e4455fb519b626f0c4884dbaa551|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c8192_n1/serve_snapshot.log|15780e22010cf12755c41cd349799116c96477adf54430f445de89de685d8777|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/c8192_n8/serve_snapshot.log|ed12a16c41218ea56865c5ff0209b76671986319673552fa0194b4c584d805af|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-tf2-e2e/tfe2A26|./mkqtf2/serve.log|a9c152da34f8c76f3648e0b8174cb98a40c0492987b31fb0d0468ce484cf3419|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c16384_n1/serve_snapshot.log|9c0ea0529a48b150bf35d855a268ce14c79c9976d642167334195de1e1ec1626|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c16384_n8/serve_snapshot.log|9e20fc1e0080907220200f997cf1d84496b6f46823ba6cdf7ce168dee48d5ae9|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c32768_n1/serve_snapshot.log|3e6405ba81c9c41cd9782b04eb3646a8d9df673ceeff9716e1771954e9370173|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c32768_n8/serve_snapshot.log|54975fd528fe822c5aad47d1106a616800bdbb3de980493247c4613663ee2087|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c4096_n1/serve_snapshot.log|13dc8a7c1a8c3735bb14a2e42d39db02d95e1d1661d6d895f39156928ded7e99|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c4096_n8/serve_snapshot.log|01b45e580669ed3189f7576a8909499bf1d8dc151646d848e3a07a6fafb39424|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c8192_n1/serve_snapshot.log|1896b8fa80eca68042c6f6330f8b8e3bb5c66f545c530732f09886efab72765c|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/c8192_n8/serve_snapshot.log|d49076875f04234357815fdb258eab140769adea571e511c937e2d193c52ed5a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m4qzc/serve.log|027dc83342318587af959adc5f099c0ec5db05a6b93095fcdbc128e9bdc48c5a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c16384_n1/serve_snapshot.log|913c87aff2326e8863db70f1a25cb84b606ab5210f467124ed5d3ead82fe239a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c16384_n8/serve_snapshot.log|87b2bfd6b0e8e8c23edb10576aedd574ff6ccec4806db19a7195aec8f1d67f81|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c32768_n1/serve_snapshot.log|6b18b8b367d94bce65e9323d004d2a749b0718ca98bfafad8400a960033fd92e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c32768_n8/serve_snapshot.log|b02f555b9f741c0f97d1dd3d48d041852b1aaea70eb5feb3119227ae602877d4|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c4096_n1/serve_snapshot.log|1884eb81001b51c1310decae0c22ff6d7db67ff43226f403d30bbc060d0943e0|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c4096_n8/serve_snapshot.log|77d1f3b4fecc61b4440b6204aeee086764ad8128a88257d55f99c388fd32487e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c8192_n1/serve_snapshot.log|c11bf9b4143e2e162e29e268863ce68392f0c4d7bb4a5d3f97edfc748cdd0d0b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/c8192_n8/serve_snapshot.log|5e3e643ea403ecdcee29ed808024fce8f66f04101488cfef0a224e4a770a211f|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./m8qzc/serve.log|8a05633ef87bc5007cae2c6e089e7f8985fe1bdee2bfa750feab1aa4bc5c492e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c16384_n1/serve_snapshot.log|a8455f6392163877b80abddcc9a42e6d109c5193822a199146db9b6fa118b9a0|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c16384_n8/serve_snapshot.log|711766c82802e435787edb0dbf171f846362eab8a8f1dbd5d6f4d3373e7fe028|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c32768_n1/serve_snapshot.log|b868d9d6859b8bc5ab984e714caf407f7d807c73956e6d87549acf932a0a582d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c32768_n8/serve_snapshot.log|e6d024cf8c3eb5c1bc7baf6c5df7b8b76e1d72394757cbbe0f0fc74ec1aaf58a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c4096_n1/serve_snapshot.log|929f37750f27951feed1d03101f3c2d293ee0edb6c406e62efdd92dd543758b1|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c4096_n8/serve_snapshot.log|a68fdad34a93cbb408bc2f1d108486883a46b06a4a12fc62393125f455785ba5|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c8192_n1/serve_snapshot.log|33804403b604e40246d5fb7e2c34e5d50dfa551235fc063b6a99c34456548632|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/c8192_n8/serve_snapshot.log|26509d4eaa1786fad8a5a148d77466dbdc10c44a5dd7afde6c4aa3bc165fad01|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-19-p647-zc-fastcycle/zcA27|./mkqzc/serve.log|6b1740a2757b0e6ec23ee6aaed119e8892d46b2f895ba692371e68ab3addc777|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m4qa/c1024_n1/serve_snapshot.log|19a13be8928ce75c55a3a8c87622fcfed752d676176958d8c4afb77227dc9f9a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m4qa/c32768_n1/serve_snapshot.log|7de8b67648b8541c6909ca8057ebe8c535a226a9b2689ca82e0a96a0ec824a23|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m4qa/c4096_n1/serve_snapshot.log|5f28c30805e764c4bd9a05e30e0b93068e50b599a977515d1724dfa866ec28f2|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m4qa/c8192_n1/serve_snapshot.log|e848827a061ea6da8a73b21308e5531c0cb006436a34dedb223fa5b25fb9163c|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m4qa/serve.log|4fe3d478437094105cf6ad79c7c5a3ff60d8377a1c777736d3aadfd9d9bbd84e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m8qa/c1024_n1/serve_snapshot.log|773a574bdf168be92de336c31ba06dc74db15ce344c2eb038fe942bfff750d32|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m8qa/c32768_n1/serve_snapshot.log|ca52002cc220f943890fd389b6e4e061e3f6263ab0c6307058e06d4ae19b2e4d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m8qa/c4096_n1/serve_snapshot.log|018b99c46af5590ff93ed1fb057fe503b7d504a67a5d4a1a09cf28a406e52a8d|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m8qa/c8192_n1/serve_snapshot.log|2315ca5e9240df61c65c413272b10ef93857b5ab40a7524471064e7ae278d1da|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./m8qa/serve.log|a5be330c7d44f3461f4f4404ab477549f2531ffb83ae4b3ad3bb36815090e514|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./mkqa/c1024_n1/serve_snapshot.log|5f22f2e5b2d50e0d0634c8516706ad32ca1959c9d58d055178042763bd535612|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./mkqa/c32768_n1/serve_snapshot.log|df8b02c14f4fdc9afacd550ee4653babb0dd1137f5b2d1ea5d620350857fd9d2|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./mkqa/c4096_n1/serve_snapshot.log|f702f55cbcd68f2255b63824d1458d9a55d112c62c55ce4a851bbd48fdff8c5c|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./mkqa/c8192_n1/serve_snapshot.log|7216530d2ba7e41e21dc719acafe12c0d777656fc616d1ea2447f913b94f41f2|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|./mkqa/serve.log|caee58c070fcc6026a79c5f143d9ef766175a22d5807d94efdd8d6d6e9e45765|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-21-p647-arc7-r212b-lane-isolator|VERDICT.md|ee741d35fb4867f95ca7498f4e6beb39397f4d652ae6bf95422cf4898ebaaf17|PRE-FINAL-VERDICT-CUT (SUMS cut before the final VERDICT bytes)
results/2026-11-21-p647-arc7-r212e-insitu-trace|serve.log|82f3940f2701198c88e991e9841e6f74c172b2abebf21901f4d51b48afba1de0|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-23-p647-r229-format-replay|2026-11-23-p647-r229-format-replay/SHA256SUMS|e861627c972194e767eb5c50a9d5e52bf4ca1ba650ba1d5861fdc887814d6cb5|SELF-LISTING-PRE-APPEND (SUMS lists its own pre-append digest)
results/2026-11-24-p647-r234-cert28-itl/bank|./SHA256SUMS|358d4afde8de6ac4cebc5f977786da59a5977d21458af5b1761cb1d0565a507a|SELF-LISTING-PRE-APPEND (SUMS lists its own pre-append digest)
results/2026-11-27-p647-r256-devicelost-repro/r256|./control/serve.log|8c3b278a4f5f7bed2c0a73d533f7b658874d86f2814e86d7334d17b396eb6ff3|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r256-devicelost-repro/r256|./ladder/serve.log|675ae93c9e22be9a7b09e06182ebea1559689a0c078ccc95579d55e8e312a32f|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r256-devicelost-repro/r256|./repro/serve.log|a766cf6cab46a616d8ed6f2bc07d989cc541a14e83815dd771f5d84884d99fed|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r257-faithful-replay/r257|./faithful/serve.log|78b6b28350a67582b7106b526388c9023c2ce09159af01b223a0a5f3906d1108|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r257-faithful-replay/r257|./replay/serve.log|c3989e8abe557b404df2e6bc8ca5608e3dee3eefa751ae0df1c04e5aa9ec9c6a|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r259-eager-suite/r259|./serve.log|b6b297c59ad110f8963a35dfdf0ed417a731a9e159fdb8c9b4de7d12293d447e|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r260-face-bisect/r260|./v1_essay_multi/serve.log|70ef051ac9ad07b17515463c1cbfe138a3aabc53719cc45209e4b9f3daa1800b|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r260-face-bisect/r260|./v2_code_multi/serve.log|e52a7d747ef0db96ad337c0bfd5a8f81ac24537bb02bb5334c03ab653993ffed|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r260-face-bisect/r260|./v3_multi_multi/serve.log|0aa99c8e9eea0f2424a6610e85037c4d2cd3360c729f7edf70f1142050de1f03|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r260-face-bisect/r260|./v4_simple_multi/serve.log|768dd89701081c756d4cd459361eb56b47a7e4950ebe9c62c3b21596259a35a8|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r262-expandview-ab/r262|./a_probe_fixon/serve.log|b1df34637af11d0d9c1c2c2b7abc88041394f5c3bbaa190fcd08667980649a57|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r262-expandview-ab/r262|./b_ctrl_fixoff/serve.log|9cd2936acb73a5cb0ef6f9d514e2a7aa9c1701c5f5530bb84b51b6e023ba26b7|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-11-27-p647-r262-expandview-ab/r262|./c_suite_fixon/serve.log|ca6e6599e7a4d4536353d0864940fd7f01ba6125e413c285e20fa4468abfab31|BORN-REDACTED (lawful host-address pass post-SUMS-cut)
results/2026-12-01-p649-r304-amended-replay|./VERDICT.md|b0587c278ab6f8be2add476a697c7058cb7b0c8f13895b8c0210106fdba565ad|PRE-FINAL-VERDICT-CUT (SUMS cut before the final VERDICT bytes)
"""

FROZEN_MISSING = """
results/2026-11-10-p635-telemetry/legF|p135_prof_spec0_rank0.json|RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)
results/2026-11-10-p635-telemetry/legF|p135_prof_spec0_rank1.json|RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)
results/2026-11-10-p635-telemetry/legF|p135_prof_spec3_rank0.json|RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)
results/2026-11-10-p635-telemetry/legF|p135_prof_spec3_rank1.json|RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)
results/2026-11-10-p635-telemetry/legJ|p135_prof_spec3_rank0.json|RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)
results/2026-11-10-p635-telemetry/legJ|p135_prof_spec3_rank1.json|RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)
results/2026-11-11-p647-r147-mxkv-lega/rig|/root/build/p147/logs/legA.out|RIG-HOMED (absolute rig path; digest banked, artifact rig-homed)
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace24spec|serve_full.log|RIG-HOMED (excerpts shipped; the full log stayed on the rig)
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace25fix|serve_full.log|RIG-HOMED (excerpts shipped; the full log stayed on the rig)
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace26fixeager|serve_full.log|RIG-HOMED (excerpts shipped; the full log stayed on the rig)
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace27fp4spec|serve_full.log|RIG-HOMED (excerpts shipped; the full log stayed on the rig)
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace28fp4eager|serve_full.log|RIG-HOMED (excerpts shipped; the full log stayed on the rig)
results/2026-11-23-p647-cert27-battery|./SHA256SUMS.new|STALE-TEMP-LISTING (cut-time temp file never shipped)
results/2026-11-26-p647-r242-hd512/out|/root/build/p242/logs/r242.out|RIG-HOMED (absolute rig path; digest banked, artifact rig-homed)
results/2026-11-26-p647-r243-window/out|/root/build/p243/logs/r243.out|RIG-HOMED (absolute rig path; digest banked, artifact rig-homed)
results/2026-11-26-p647-r243-window/pre-r243a-failrun|/root/build/p243/logs/r243.out|RIG-HOMED (absolute rig path; digest banked, artifact rig-homed)
results/2026-11-26-p647-r244-tq-window/out|/root/build/p244/logs/r244.out|RIG-HOMED (absolute rig path; digest banked, artifact rig-homed)
"""

# frozen SUMS-manifest pins: sums_dir | sha256 of the SUMS file itself |
# recursive-completeness flag (1 = every file under the bank dir is
# listed; derived mechanically at freeze time, never hand-asserted)
FROZEN_SUMS = """
results/2026-11-10-p635-telemetry/cert23|922e13a0bd48b4965fa2a284ac16a893085f61642d3a3dbae8b4ba4c4fe3f8c9|0
results/2026-11-10-p635-telemetry/legF|aaaa1693e7ecff1e91b4396f83b8c993a15c92c24b948c9e114881c95d4c6d44|0
results/2026-11-10-p635-telemetry/legJ|17fa61e731334f43022ead57b75c059e01e61dbb94b1e486df346c911a1082e7|1
results/2026-11-10-p635-telemetry/legK|1dc6884b9bbc4b6745b802f89320e5c5d66d7592e0e7fa3b8055dd76535aee57|0
results/2026-11-10-p635-telemetry/sweep|09ca7db7b5e90417690212386e5cd4206adc4d838182aa51f20686ac1185c334|0
results/2026-11-10-p635-telemetry/vmatrix|fe0cde5b11078acdee5237cb21ae8665d8ce1505d8d21d89ef6f634c9ac153c3|0
results/2026-11-10-p636-legA|c0843cc19b2c5cbff791af485bb006712aa7c88a243db27ae4c5ad74ffe489ec|0
results/2026-11-10-p637-reports|7074441ca9362baddcc93bc02121236e548a5eef05fbe250e85d86e3c55ee7d0|0
results/2026-11-11-p637b-conc|931379eb2178ddf76e03a112f29c3404e4ec199c4731d271ed7f93208c8a46f8|0
results/2026-11-11-p647-mxkv-research|4ce7f81a46c118e2194faa5afedcffcb81b69a75dfe7a22851a3402a866efe28|1
results/2026-11-11-p647-r147-mxkv-lega|7dc40cf402a0cc87c414fcd2d9142124fc13136189c3f11669fde79f85bd613d|1
results/2026-11-11-p647-r147-mxkv-lega/rig|9436ea959477bb819c12d25a1f97fca1486af22ec468ffcc1acf3445336eff02|0
results/2026-11-11-p647-r148-mxkv-admission|921e285dba078058e8e5b01f469163ca9d38aa9eb1942697b9bd8b761b44752d|0
results/2026-11-11-r140-gemma128k|edc3b52f7b5b090ad00d014193d58a6eb5c28be0a71827ab8e289f538c1f4baa|0
results/2026-11-12-p647-cert24-gate|f4ca62974fc458446642a1da9c4decab2adc61b564a4183b4724c3a673c15681|0
results/2026-11-12-p647-decode-perf-research|0d247bcd1cbc7e43bc5f3dbf0e96a38f2384a370e3d696463dc668639ad600da|1
results/2026-11-12-p647-decode-perf-research/legA10|1b8cf9cecc2ccc06b9f18bda31f71b3939ff5c9ce0bcf77a05370b259a85dabf|0
results/2026-11-12-p647-decode-perf-research/legA6|6e7d2e252d7ccfbda0d7d08e9d018e33a6b117bb0552c42b2c2836da4dd30af1|1
results/2026-11-12-p647-decode-perf-research/legA8|45b07014cc1d594f8e22b944c45fb2bb6268d78ccca13293c7c2fd042cd95007|1
results/2026-11-12-p647-mxkv-vstride-fix|f76f80d0160711b568141f3000ca4912eb865d30900b08ec6e055f9d24f5dff2|1
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace24spec|c6970eb88763d5914b76605f0f8eb8db8a731ed377118202171386f6d784170a|0
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace25fix|befe365e42397e46dc7e6f4478c2ecba67dfd5dcf8d4c7afd393eb9e89c2740a|0
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace26fixeager|97602f9fe320331825d959f4bd44f418612ef5ade416faaa7b64e13a090fbbe0|0
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace27fp4spec|7e51c92325fed1cf950a2e4f95b1746b68ab9b1e759b1200e0602ab4ccde84b7|0
results/2026-11-12-p647-mxkv-vstride-fix/raw/trace28fp4eager|2b808cef9513cfe1bf47690c8a582a1b4d1025bf0e5443dbee1eeb2d70dadb8e|0
results/2026-11-13-p647-cert25zb-certification|e984630c6ee6de8c646e2dc18a1730dea7e081753f0fb71a5f7e803f54cd6ec3|0
results/2026-11-13-p647-cert25zb-certification/raw/cert25zb|ba1a7d4c6ae54eb2addf49a3352de57f873ba2bebe65a2de611609748a377565|0
results/2026-11-14-p647-s1-acceptknee/acceptA23|49aa59d06d20e52cdf86ca3b5d00e62c9332b56265d1930b9d4259a3d3cb6110|0
results/2026-11-14-p647-s1-acceptknee/ctrlA24|e60e81ae09d7d435ffb7b715fbb29162bafa84da7d9b2194418a28a8c5d12227|0
results/2026-11-14-p647-s1-acceptknee/deqv2A26|dba335d2074f7c56906aba927208a3c142c3b10817686af17c97086fac5c139d|0
results/2026-11-18-p647-b1-v5flip|5146cac480895c7ecaae50297da2bbaa786279facf6bedb262d0ce4cb94826f6|1
results/2026-11-18-p647-b1-v5flip/flipA25|cc8e1fce62634add2ae61c1833d1e48771570085276128fe1b8d907ea3d5ac29|0
results/2026-11-18-p647-t1-attribution/t1A26|89e2a61aaed043eb8a4c0e4bcc4c96172fb8ca100a9451b97e33d7bb99e0523b|0
results/2026-11-19-p647-cert25zc-battery|98babc199821e1e6d122b8cd18d0d8d3540627c450eccac7b7b3bf25377cabbf|0
results/2026-11-19-p647-tf2-e2e|42e0e508c2cb93647548f91d80e92f1ea3eff1e06478e93f45fc40ae93b17ede|1
results/2026-11-19-p647-tf2-e2e/tfe2A26|43d1a2c2799aa302c11a0b480337a0eb3615c8d0a5cde3d9ccd7d46bed3d4461|0
results/2026-11-19-p647-v7a-attempt1|b571e5340fa52dd59924d7f781f02a02d582fe97177ae6aec1ab4554b802d710|1
results/2026-11-19-p647-v7a-attempt1/v7A26|8ab9117c0de5fc7f6f3f79dac9fa19c593f64aefab1ac4c92e71605c29bf3519|1
results/2026-11-19-p647-v7a-attempt2-tfloor|80f229c0b70aca240a2d5927f2ef4cb302fd92bd39a1a27c829a27e077a48f97|1
results/2026-11-19-p647-v7a-attempt2-tfloor/tflA26|c4e34b6d229fa33da46bf76127187685353a1d9b25224fd08333a17ad3733561|1
results/2026-11-19-p647-v7a-attempt3-bnsweep|9b6cc6ff7e7d3cd0c2e7183b84cd171905ad516cf2f4777c00594490e0e8d6a4|1
results/2026-11-19-p647-v7a-attempt3-bnsweep/bnsA26|6975304d8b7064f12aa62f71e23fe0b00aac136e8c5bf61e2a8dbf34b2d9f554|1
results/2026-11-19-p647-zc-fastcycle|8ea799ff35d6b770603406792096453b02049b3da5f6c7943255b563742d973b|1
results/2026-11-19-p647-zc-fastcycle/zcA27|d9c1bc76faecc6669aebe10d3aad22d29f6675784577e968abf4fc66f8697026|0
results/2026-11-20-p647-arc7-r200f-synth2-faces-pass|cf459fdb533125dfb7fa4563961733aa14a994068898dda37f13d1f0d4b2aa06|1
results/2026-11-20-p647-arc7-r200g-scalevector|53293a4d0e6bf72cad85d6abf230af5dc010373f34b06bfa927ed425619da5d7|1
results/2026-11-20-p647-arc7-r200h-floor-decomposition|91d1b887a76c4ee53c68d1a59937328c897f48c4f8f92982b9e5c6bffab6e2ca|1
results/2026-11-20-p647-arc7-r201b-scale-vector|c67f5c3b95940b030534bc9f5b0cf67b3f3b9b466665a121ff5cd8f09051f268|1
results/2026-11-20-p647-arc7-r202-vwalk-law|c952c92d32159d1df53ede60dac92f4cd5fddcc97b4a256f0890fc3a3e970da1|1
results/2026-11-20-p647-arc7-r203b-permuted-vframe|09130487c3a8697461adc5dc4c474b483e00adf9ddd73148b2a523cb77541b5c|0
results/2026-11-20-p647-arc7-r204-lean-e2m1|3f167c773c27e9ed93163e819f9291b40313c8eb270ae9fc5eda9e45033cafee|1
results/2026-11-20-p647-arc7-r205-copyform-law|a78503221f0f6e4fc34f917edba35cb97cecc36d55ff9212c336a8249f9003d1|1
results/2026-11-20-p647-arc7-r206-splitbench-r204|8ab29cb2ad154889a4d8157ae9ddf7e117cb6c166f1f8b111fa050918fbc1224|1
results/2026-11-20-p647-arc7-r207-splits-artifact|8d18e12bd17a023533e7c0432a4ba9aad1079406de19c3d87d14c82f97af0d94|1
results/2026-11-20-p647-arc7-r208-fork-reduce-splits64|40579116d04a30f885425eac50952322e9fe95863b2294c0e0330cd61ee245e8|1
results/2026-11-20-p647-arc7-r209-auto-heuristic-tune|5c2e8277001fec868ccf2763b2b2c28cb93ec2aeef44ee85c2f317a3fabcfe32|1
results/2026-11-20-p647-arc7-r210-auto-heuristic-calibrated|f5807c41b1af01b24e22cc8f30744d4ae90c44379924fbf9c28ba378789fa0c8|1
results/2026-11-20-p647-r198-arc7mx-offline|5b38f180f984636946aa7727c2f7bcde7686ed216d3b968b0dcdf8713092904e|1
results/2026-11-20-p647-r199b-loadpath|bdc6bce592a8186c0453c171d24a3455c11805aefc8845e7607ca3836f7d5a89|1
results/2026-11-21-p647-arc7-r211-e1-timeline|b472cbb77591c55e9566b861bafce6981affc00fc94a4f41ac9beb6191c4af08|1
results/2026-11-21-p647-arc7-r211-e2-hostab|4c2967774ead9a005d6d8a6cc410f9ce311fcd8eb55b0bb24991ceab53ed311e|1
results/2026-11-21-p647-arc7-r211-e3-graphtime|76c6f9ae53a6060008b42403fae6cdd102f31397b06295f5ee5ef959e4aa8d33|1
results/2026-11-21-p647-arc7-r211-e4-graphfloors|67e69c14dd45245589c6bcb7e48477b351a2e3b0dc0f057dbe59f3d9d060b20f|1
results/2026-11-21-p647-arc7-r212-e5-crossover|ce07834b16ca4194159d688b32c4bf9240c1bf0013b388719029c0194b37494d|1
results/2026-11-21-p647-arc7-r212-e5b-eshape|b92e1771c9d808827dc6184c6875eea9f47f62400d7f1c2cd533de2c86d5d366|1
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/ctl|24b0d235d6a2e9acee64879069799a03683adbb5a8340c2eff419d32c62eeb11|0
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4|e78550ef0f1ca77799be4e36658b90ac01280500f7ed116b6b2ba10d09b234ce|0
results/2026-11-21-p647-arc7-r212b-lane-isolator|2ece8e8fdae66c5e3039fe9aecd55ea9bddd48a87e64ec084127085b8ed867d2|0
results/2026-11-21-p647-arc7-r212c-geometry-recal|752f887b7adb92bbe8ecf34b4e51254df9600b5152d00c8e42c1ded97741f745|1
results/2026-11-21-p647-arc7-r212c-geometry-recal/r212c2_run2|4ce34dd994e279aacc348da511acae2d4b1ddf50e3536f63c587ffd79d56fc71|1
results/2026-11-21-p647-arc7-r212d-knob-neutrality|218f7d183335a97e272f22f6bf6b21a63478d8acfd0fd6563908413798903db8|0
results/2026-11-21-p647-arc7-r212e-insitu-trace|6d77ba9d6d9d28370ec880a1586952700c0d4926557f434802377bc3aa6e46c5|0
results/2026-11-21-p647-arc7-r212f-mseq-ladder|d415c005c40bb6783c26071f4875c9e45a68f2ef14c155d3d7791cad2ff86af6|0
results/2026-11-21-p647-arc7-r212g-fix-e2e|8f7603dd1c2e06419b789100a49ec5e2f7272edd635df7994128bc99e0eb8ea8|0
results/2026-11-21-p647-arc7-r212h-formats-e2e|ea78fc762878b6bb43a4731b1894d955087aeb9b913b267f67f3422ed36a29d3|0
results/2026-11-21-p647-arc7-r212i-splitcurve|6434361dc9aa62758b5d517de46e3dc008565f04b12105a3450197dcfbfa1421|1
results/2026-11-21-p647-arc7-r212j-plan-abi|6281ad587458b05e51c13065ff0f2169786a5f19a40a21d7986dd973f5690d8b|1
results/2026-11-21-p647-arc7-r212l-invarhoist|826543a2a720a9456974270f0f0936c37cbb5fe7c02658ac2cf3f55eeb7862cb|1
results/2026-11-21-p647-arc7-r212m-directbf16|e3f65e90ab099629e4165aa7abd438a33e580fc08634c6228159fa34f3c97979|1
results/2026-11-21-p647-arc7-r212m3-e2m1gate|f4d1429fa19ffa7804993033978365408209ba49dab3af9ca7fbe07778511826|1
results/2026-11-21-p647-arc7-r212m4-e2e-faces|e9c9ebebf81f23f3eb2a49798e20fdd651226af48889af221b3b1156016b3048|1
results/2026-11-21-p647-arc7-r212n-decomp|5232ed995e79fc074fd2f2561336bff5f927bd33a88266b06de1f01fcc3e7319|1
results/2026-11-21-p647-arc7-r212o-loopsplit|12d053d16e4121d9ae01a52d38fa5e6ac78783db67e12e6b277cedbe8b682a90|1
results/2026-11-21-p647-arc7-r212p-lightprobe|b2016c1569ee26c1a8ead0839ec879fe342bedc83b5fa7e6cc1310cc6ff2c421|1
results/2026-11-21-p647-arc7-r212q-u32domain|7db2037a2a83dd5a2e59f5d3465d2279cae9552c198c36f0c8058d5f3c7e4d67|1
results/2026-11-21-p647-arc7-r212r-nounroll|a638dcc41ccd36897636bb3f1f23d0b8cc424258d9140d7d7d2d8a18f6c186a9|1
results/2026-11-21-p647-arc7-r212s-ladder|12d7c925395f2f02cc99d647ac290738c77f0d51ac36e95102cae66fadb1cdf3|1
results/2026-11-21-p647-arc7-r212t-shapes|48825a4cf02c09d9009f3f0765861f64918b562a04fe953ea22c1e730d8f43ef|1
results/2026-11-21-p647-arc7-r212u-verbatim|890dd4c4aa444d4cd865e3141591f05d5d144afd94107d0622bb86b44e221c28|1
results/2026-11-21-p647-arc7-r212v-krestore|71edeeb09b33494e82b5ad06c64f7973cc8849d59d1002cc3c130090dee8c8d0|1
results/2026-11-21-p647-arc7-r212w-kdecomp|640acd9d2a560906ea9ab602eb9fbe0bdc584f894640a79961e72d67f77eadf6|1
results/2026-11-21-p647-arc7-r212x-kreorder-del|6c588cdde138ff08f94a4d9d8aa1141ea44c00eb1e69453dde4f3b13af5d740e|1
results/2026-11-21-p647-arc7-r212y-attractor-reroll|615eea9961dde213ad36b4bcfad593709e3e437155a249ed39b3952a2f169d3f|1
results/2026-11-21-p647-arc7-r212z-kpipeline|425486a5c2041d71fc8b47e8b4559c0296b3659250bb6852f692cd8b036ced5e|1
results/2026-11-22-p647-arc7-r212aa-tsplit|c855c9041465816dc7adfad07441566c9546b60476c6e3dc8f53d46f062b6332|1
results/2026-11-22-p647-arc7-r212ab-peel|05d3079ec734211813a3f64607344386b49841537c4997407b85429ee0f6b2c7|1
results/2026-11-22-p647-arc7-r213-e2e-faces|7f7542659b1a60e8129f274bb1a5d3ea4940daa119299753a019ac1b95068d27|1
results/2026-11-22-p647-arc7-r214-k8v4-lane-split|18848c8d0cc30d0927cdcdcf2189f997dd2646daaf92b6c295fe17f5eaf93d33|1
results/2026-11-22-p647-arc7-r215-engine-decomp|4aecdc6e49a3ed3b81fdcc56bef8bc6c2ae32fc54d8d0e1e7d1e30d54fce0c34|1
results/2026-11-22-p647-arc7-r216-nsplit-sweep|d99e28e58375d61120a76442c402ea06e3292c3dace766948044be3047ac14f1|1
results/2026-11-22-p647-arc7-r216b-nsplit-aa|61aef04074cceeaf93d7d16178d2613378bf776a1d5dad19b86330a452abf161|1
results/2026-11-22-p647-arc7-r217-nsplit-ceiling-lift|5d366e4dc821c5ea7307d0c676deb9a02f76a622a0ef36cb40bf948678ddc6e4|1
results/2026-11-22-p647-arc7-r217b-ns128-aa|ef5c4f93a3856bd0f9e901b7d2d0d3d0ef1b665911ee3e549b2206a28ae03569|1
results/2026-11-22-p647-arc7-r218-decomp-ns128|027a671b10a4f93195ffc9fb30ed5ed9fd34f615b6352acdc8d563ddba15e3fc|1
results/2026-11-22-p647-arc7-r219-auto-tail|678a87b3a68932250eeec0d2211c9f07790a2dab996a9b12784dfccdc59b40fc|1
results/2026-11-22-p647-arc7-r219b-auto-confirmed|6f86b07ed7b3b7657614171b9ba7f24f90c7c2e3ad906422b6f881d1cf1f4a48|1
results/2026-11-22-p647-cert26-battery|33b853377a43f91206b01475b42ae984f2c33d50337a6e3579e5327408e829da|0
results/2026-11-22-p647-r220a-offline-tile|ab149f71592cb9d1e2be61e5235fc86d7d3c4cb3e52dc860d73a3e1d6b8d06e5|1
results/2026-11-22-p647-r220b-e2e-AA|33eb8a2f86e8f6b720a377156a383dd094b0f6983ade49d47eccbc6ac78db86a|1
results/2026-11-22-p647-r220c-value-gate|26ca5d935b7a7ee7d49ac778bb86695cdf388277f018b3878609d540a25e4f72|1
results/2026-11-22-p647-r220d-split-bracket|06069e1f125777e3a18f27a6687253daf931a78eeab793c1736dd4ab6f64f1de|1
results/2026-11-22-p647-r221a-engshape-probe|f763e1002568e1787c07debff9b8aee12f467dddf79fbc29a4d81c5d30202a92|1
results/2026-11-22-p647-r221b-cold-graph|0cd957bd23ce6b538a6c827a43d51fe4c0cd210259455c1a7a59c91ee76905ad|1
results/2026-11-22-p647-r221d-knob-isolation|f88f8207cebcf74ef96d0df14c4a5307c8973056cc962c2153f16360524945da|1
results/2026-11-22-p647-r224a-mkq-ab|59d50e5c6d4b37346ef18ca7bb21e5a05e4a08e8250eed7ef7858061b6b58880|1
results/2026-11-23-p647-cert27-battery|b19d66414f1be632c4c3892d183213f4bfab0fb99d6b103abf0d95323aafb76a|1
results/2026-11-23-p647-r225a-replay-bisect|43ac6e938a53ea6d1b8ea42a2f909a508039b8bb157ab2cbb7786cea19a3f2fa|1
results/2026-11-23-p647-r226a-e2e-reentry|27038092c029986bf6ef0f50415d49ef187570dcbd57e30b90508917183da8b9|1
results/2026-11-23-p647-r229-format-replay|e861627c972194e767eb5c50a9d5e52bf4ca1ba650ba1d5861fdc887814d6cb5|0
results/2026-11-23-p647-r230-itl-redisc|ae4dc3252f8ce4678dd7a195b54503d2baf4353cf1eca4b9922af00b0e190a4f|1
results/2026-11-23-p647-r231a-splitladder|7b1c1fdde0b8a753a7c9aad6ca2c5f04b8dc260a479df5a35692c4dd3bc4b954|1
results/2026-11-23-p647-r231b-qprestage|a1536fe98c3e9b7a974346bbfba6411b5b810ac4a02ad5212454014031c15786|1
results/2026-11-23-p647-r231c-fixedterm|a66897e537ebafa144da7969462e9c0a90eb83b462c2e99b08e568d99990d93f|1
results/2026-11-23-p647-r231d-splitclamp|c2266f40bfa46343ab093a14ce1fa33a4df0d940dcbe9ed27d1e672630478936|1
results/2026-11-24-p647-cert28-battery|1834291f74a3198d1146de586b82599d8b2611442aae572f9b3535b615073404|1
results/2026-11-24-p647-cert28-battery/bank|aafe0cbc8e9728dcc3d3c323e332c517e239663c53e4866f02d205ae25d733b9|1
results/2026-11-24-p647-r231de-e2e-faces|0ce59e239cdc6a2cb49d38271889564542d2bda503ec5e620782acf7af5ff6f3|1
results/2026-11-24-p647-r234-cert28-itl|cd3e90aa41c4fb80201d473655521e5b6114edd698aef0e7e2a13962143ccc1f|1
results/2026-11-24-p647-r234-cert28-itl/bank|358d4afde8de6ac4cebc5f977786da59a5977d21458af5b1761cb1d0565a507a|1
results/2026-11-24-p647-r235-ctrl-shallow|8b318b54f9e9d71b904c90d63c494b36a7025c097c5cbd4cb804bb16598e114d|1
results/2026-11-24-p647-r235-ctrl-shallow/bank|c2c5fdec83742707bab5c5fbc48fced98cdd5e82b683ee45ab57a95f8981161e|1
results/2026-11-24-p647-r236-agg8-mining|5d704938a2c3bbbc01d33a2b94a11e61f80e491732e2ddf2aaad3c69322d0a46|1
results/2026-11-24-p647-r237-n8ss-cert28|df0bbc8d5f48338ad5a9deee7f04b95cf79ee889488960741c93c0bbec8cd5be|1
results/2026-11-24-p647-r237-n8ss-cert28/bank|36f98f8711ee8d69cd6454ac768af9d9fd5ffae0656f3e3e1bf1d72d8c167b12|1
results/2026-11-24-p647-r238-n8-accept-mining|6673983870fd23e3a843038de382d055bdfab3b2a4db0d215434e350327cfdfa|1
results/2026-11-24-p647-r239-record-lanes|b19f92740b87d1b5e2348f7557fb0daf01c6825061f4aab1cc4e4a025414b89d|0
results/2026-11-24-p647-r240-reports|e82db87022e06e988367e5bb4d1cd09b3226dc7878224d521892a1f78276249e|0
results/2026-11-24-p647-r240b-conc|9595a6dd19cc86c03cd15752db1929b8529eac29df4211a4868a33d08e65cd5e|0
results/2026-11-24-p647-r240c-gemma128k|9b9f64a9c35349f350bd7f2caa138071483692c2138114a24f7893fbabf5816a|0
results/2026-11-25-p647-r241-mxkv-lmcfree|f0db224894e8116408fc35e6d837bee63d7c6e2ef4c25063434ac0560ac2aa8c|0
results/2026-11-26-p647-cert29-build|33ac31a531d3852e6a46ec99b76fbdf3b3b342509316628800d8f05c09404d02|1
results/2026-11-26-p647-cert29-gate|bd02dbf758a0cec75858b06bb116f86f173621ffd563e684a7371ce4b991b9ab|0
results/2026-11-26-p647-pd-lmc-mx-boot-gate|5406eb8884389662173275c9294f8468d43924411a39a72d8e3a9dc58f2a78b1|0
results/2026-11-26-p647-ph1-r248-lmc-mx-triage|facef0adc8ad90b52b6cf0c7255d755dab9e1bf513eacaa3b7493fada1616eae|1
results/2026-11-26-p647-ph2-r249-lmc-mx-interop|6af66f26329d62913834ec78bdcb02bee9524a9f8f2af32a4a0ef48d660de80e|0
results/2026-11-26-p647-ph2-r249-lmc-mx-interop/run1|b5b19d36b4800a11ca3b761ec4d5893ed6baa1a5378f61e5f143758679ece36c|1
results/2026-11-26-p647-ph4-r253-gate-flip|0ca632a809601ae8c41f264db3c0d4223d99c121c8a88115b4b1d18c93e0ad48|1
results/2026-11-26-p647-pi-r250-k4v8-disposition|91105f54c7abb362c44d1f64f0d2da4616da555e296afa297fe94e9b7c688c31|1
results/2026-11-26-p647-pi-r251-group64-band|f679e5b541ff3d545369776e03e1da41f1167381ba0f074fee8a0e16bdc7204c|1
results/2026-11-26-p647-pi-r252-w4a8-ab|d72ede48eaec481f383c4cc972f12b60d20c4251ee9178f24ea770bdc1868c43|1
results/2026-11-26-p647-r242-hd512|87484af8e2c0301651316975e1a6df85ed06c91a761120661771c35f095b6edd|1
results/2026-11-26-p647-r242-hd512/out|9e01b3aa724733c013c309ca455defde5864fc55342d9a24b7be42116e85a275|1
results/2026-11-26-p647-r243-window|1a612f56ff4a797e92fb513bf65c2c13308b4e4e4ff65ebf40494c8b4a401cf3|1
results/2026-11-26-p647-r243-window/out|baa04e231151a12c473a5f8f993e3f6b2dec7c39e1bb0068a57e2a7fd4050f76|1
results/2026-11-26-p647-r243-window/pre-r243a-failrun|263ee7f032d0a3d394c40b56b7ff54966fc67113eed84b5da6f3c41c354f53d5|0
results/2026-11-26-p647-r244-tq-window|d5f5727f75b667345a0e4ab739d1ea1e0f8766c73e2284b334aa6176dee54732|1
results/2026-11-26-p647-r244-tq-window/out|c8c768ec4da29fb73c460848c643e5ee7f0cd7e8dcef36a20914c6787e300a9d|1
results/2026-11-26-p647-r245-page128|9fb068938a02b22b3dc0c0ce74ad78f0f1596c7b35b3a083d4e79d446ab90af9|0
results/2026-11-26-p647-r245-page128/e2e|43d7e9b9b2488156ceb5bf6fe12da8c9e097acaa0f2a9aae4fd89f39992588f6|0
results/2026-11-26-p647-r247-mx-surface|7a2884110e78b950216991de650435742be62ed6ae953827c6aec869d3bf755a|0
results/2026-11-27-p647-cert29-gate-r264|1071788429ea7c78bfecffdcdfe96e9618b04ec9fb26bdc08866e062fb290f89|0
results/2026-11-27-p647-r256-devicelost-repro|89ca5a91489ffa03b1332bd618975990cfe38692dce7f89c99bc6da90d74d777|0
results/2026-11-27-p647-r256-devicelost-repro/r256|833ec9c2054127e99988a528991240407b3f79c884402c9e074379a0fb1d9ed0|0
results/2026-11-27-p647-r257-faithful-replay|63ea17aef815fbbfcabec99fd0929f8201c31a4cd9b04a1973c40c51a6a872d7|0
results/2026-11-27-p647-r257-faithful-replay/r257|5de326f8980b959ac7c299b08bd980463d95ef907ed6cf9acfd7aa2961651bb2|0
results/2026-11-27-p647-r258b-frag-replay|8719849ff1686d56791cf88eb263a44db7be6e2ec86f77beee9ba469328a059d|0
results/2026-11-27-p647-r258b-frag-replay/run1|990a6a76e49e19ba7fc705d4ed617ba3f89fb10a065e6c4ab42a93b2e896096c|0
results/2026-11-27-p647-r258b-frag-replay/run2|3a34be0bf21db9996bc71604df0b8b182cf7c34cfcd68fd7d7ee627637a715cc|0
results/2026-11-27-p647-r259-eager-suite|d5362438c70c45242800d3a535ed33f532c5f853706ea2845876a3d30c8699be|0
results/2026-11-27-p647-r259-eager-suite/r259|636bbce050d808688aacb8542d9bad8b6bb01053d91c3e988144a94b32377052|0
results/2026-11-27-p647-r260-face-bisect|8ff7f9ebbafeef1da4dcbfbc98428b15146764fdb23d498afc48c814f4d69c26|0
results/2026-11-27-p647-r260-face-bisect/r260|d2a82a767123bbecf9505428cd60bc011cf265224dd1706d9b9d3b3287ff6466|0
results/2026-11-27-p647-r261-realwalk-replay|8931083075e04bc70d0f3c0c24afe063d6af0fcf196543fc529d542693907659|0
results/2026-11-27-p647-r261-realwalk-replay/r261|e200f30e0b9ae2ae2f566df295016b3bb25e7fd3b9a284eeedaf5e992f41e40e|0
results/2026-11-27-p647-r262-expandview-ab|35be2b7848e842841af25be152f57f64ca503539cdb7368922178c3cd2e79c5f|0
results/2026-11-27-p647-r262-expandview-ab/r262|63c1e78edfb8add4ca5949e21a22b33ae3efc7e409f6049209b497ea569fafa1|0
results/2026-11-27-p647-r263-cert29-rebuild|54ffe6316e76e8513034324da4eabeebb8007527556639496592dbca5906a6d5|0
results/2026-11-28-p647-cert30-gate-r271|196a491835ff312d8d7404f8ff17b70f3047216c61ab147ac0066668d95ba5f7|0
results/2026-11-28-p647-r266-gemma-analysis|6ff3dda4d63a0f9cb58c95495a7e84fc8a44f0c8e1b28124710507d7d646c7de|0
results/2026-11-28-p647-r266b-gemma-batch2|25bd41f11d5e99a42f514beddba1804edf45193e939a6b91be67bc3383d3af6a|0
results/2026-11-28-p647-r267-nan-canary|b0b9c32e6dc8063d63ba7370dc76f6dc1b33792c65b5791ec9db6ec0e6cd4004|0
results/2026-11-28-p647-r268-trace-nonrepro|09e927665988e7b62375625fbe29d8d327894f2acf9752f3b0fc8c9343d2752f|0
results/2026-11-28-p647-r268b-bisect|e933b974e9b6d02b586c8a11a9cd049fd21f5d5815393c7d9c4d430c1a061bca|0
results/2026-11-28-p647-r268c-trace|c0d03f1a1193d9c7c2ca49f514a8f4d1dc341253de79a86b481efa38eb69d4c9|0
results/2026-11-28-p647-r269-fixgate|144e72f22876a90740de00dcb059157388caf01cdd0bce396d7fb11ff560717a|0
results/2026-11-28-p647-r273-voracle|fd67e2ddc306c6bde4cbda5a8dffc6e8227a10837e0595f71d608bbde35fe011|0
results/2026-11-28-p647-r274-mkg-trace|4b8ad19cf6dd9bc2781b263ed8240b18c983fd2acc11106805c1db3145ee7572|1
results/2026-11-29-p647-cert31-battery-r280|8254c3dffc420f6dc2d2011285c710d5ef239b43eebc5c8b5472cff60831fe48|0
results/2026-11-29-p647-r275-e2m1v|66bbe21e5c2757780be1d3186b1ef2892ab1d45bef16aa9795b12e5dc1327512|1
results/2026-11-29-p647-r276-decxchk|15c2f71cee65bc1a39ce1fbf13b84589764ea497fc21e5b781bf7ac0e2f74358|1
results/2026-11-29-p647-r277-prefill|d7a83767ae663bc7ffbc6a08ce9c9dfcf2ef6afa1ff3de6c9018cfee11a69735|1
results/2026-11-29-p647-r278-fix|a0eae61a1e96f37adebbbada26df2fc886a6990a22bb50433498a83534b852bb|1
results/2026-11-29-p647-r281-ramble|4f9f1f6d76978c0709e07cdd9133567ffcfe58eba12bb9969f3b5df58bfe5dd5|0
results/2026-11-29-p647-r283-amended|e4db6e45366f1a11950710023b56aff223858f87cd4dd7fd8e5a5abc0a20a104|0
results/2026-11-29-p649-r285-code-audit|e4acf7cadd4b8def05c5b18fd3444e0e0ccebf5699f20d9c23295cd089b7f6f5|1
results/2026-11-29-p649-r285b-p138-lint-oracle|19018204840dbe46bf9309a67cd7c8a5b2745f7274b423d9c6ac92c04a30131d|1
results/2026-11-29-p649-r286-qwen-record|67ec1ecfa1d4e67a1a04321e2dc7e85c125f889c140c34cf537d6f42e498c18b|0
results/2026-11-29-p649-r287-complete|987c44358563411d3f967dc1bb670af098f441776a7448ae73bbcbe671f505c8|0
results/2026-11-30-p649-r288-conc-gemma|c3e3836f3a3fc26e9f262c93909274288d902fceeb60823129eab56e12cecffc|0
results/2026-11-30-p649-r290-conc-qwen|8957f2aac0d7158999d91e529a494a5975717ed2a66c6c958f65a87d3dea7307|0
results/2026-11-30-p649-r295-truthsweep|74af2976aee9b825194668c55058a29fe424c2d40605f5ffb4b14193c0006b73|1
results/2026-11-30-p649-r296-burst-analysis|505e11ff31fde5b0bd145eb98d925e2c941a7c88915ff20ae74d2d38ccb7cfb7|1
results/2026-11-30-p649-r297-prefill-path-read|99459e6190f19b29befb7931ce3480d93cb4dd1bcdc298c344648cae3ab21f6e|1
results/2026-11-30-p649-r298-kernel-probe|61c2f9a4984aec1b6045cf4d3d8ab75766465ee17f748801b6b96a51caba25d8|1
results/2026-11-30-p650-r289-accept-analysis|18c7bdf66da135ec55ac36d8b8543ed37ba03864132a685eb6988379f2e07236|1
results/2026-11-30-p650-r291-accept-probe|f5a2dbee52ea1ca3760f39af44a8f9b382208133af324b38ce9be7930282e511|0
results/2026-11-30-p650-r292-w4a8-analysis|21527095be6bd1e2ef9323c05024818f6774613ca1a51e289137aad0a220e2ad|1
results/2026-12-01-p649-cert32-battery-r301|9dc4d8c7633b6dc0c038fea575007807da4470b4c70226d179a931ae3c1bf3dc|0
results/2026-12-01-p649-r299-fp8cont|c7f4b8b0637b4cc86c3cecd659bf8bbaac6128f18624f97aae4bbcf449744e83|0
results/2026-12-01-p649-r303-t1census|b66ca42e219dd86e71537edf70f07e0f37e9e5e6ac70e06993196d1384b60e44|0
results/2026-12-01-p649-r304-amended-replay|d04a1ca62ef6880844cb2aef59b272e969275c21256361f5fd2244718474ef47|1
results/2026-12-01-p649-r308-truthfix|ca08f053e8d51109484a95b5374747808dbeb1f5384a201c9438d129d16e0050|1
results/2026-12-01-p652-r312-docsweep|f259c00620ad55c09723defb4b4395579da369fc330abf999b2e831f3f63a51d|1
results/2026-12-02-p652-r315-kvladders|b1737de186703db9a7dd073199dd25ff026aa1116f1facbb5bc35b9d78124476|1
results/2026-12-02-p652-r316-tutorial-deps|136542f9ec809654e232c076bc95c4fb4633ce7b48d7b1492c872e648d84f5ee|1
results/2026-12-02-p652-r317-docsweep-pass1|de662e60482b96a2a10bd4617474671067d897a78ecdffb0f7877dfeb8980aca|1
results/2026-12-02-p652-r318-docsweep-pass2|329a4505da8907a68cb875ba07209d04e5bcb1598d18b473676195f911161d76|1
results/2026-12-02-p652-r319-docsweep-pass3|016d1dc22d0fc108614fea526c4299b36229dee298219bce1d98350408ee6a02|1
results/2026-12-02-p652-r320-holding-instruments|f86e4efc3b3f3586e92fb1265b3afb6df85ce810cdc0a62b11a3fcf10fc7b1bd|1
results/2026-12-02-p652-r321-instruments-doc|6b75c40ea8c2c689cdee95976c0ccc96bed0dc14af5dec3104fae5a024a00e74|1
results/2026-12-02-p652-r322-changelog-unfreeze|cca8db759916716668f038091b35add8a7bcd4a84f4a6e5e0aec2d14870d6873|1
results/2026-12-02-p652-r323-status-unfreeze|fa969253315b3ba235d53d78b16477b38ec9cf1f7cbe120e9bc4530a1145d0e6|1
results/2026-12-02-p652-r324-gate-family|55b5e605954ebc394de92531f2e78acf73e1337345019bfce03cddb439694233|1
results/2026-12-02-p652-r325-duplicate-claims|207d6110e8858b4686212527ca30444e42619b7e9a8345cd45b8ec7ed54dbdfc|1
results/2026-12-02-p652-r326-gate-corpus-controls|2e13b21f736c11c6cdb15c69ce20193e4d048c1aa34f8176ddd3803990df82f4|1
results/2026-12-02-p652-r327-instrument-controls|0b269e820352b600c91595c026a855647de197b5bb715ea4ac1d196959fd5ed6|1
results/2026-12-02-p652-r328-current-state-sweep|840c287bb5d0563df4e43cac90c78d7ca6c77e0d5c416883b65d354aac271f4e|1
results/2026-12-02-p652-r329-record-span-sync|2b6f737609b6c3f465d8046f341588797866465c2eac3b8b7bd046288a196a34|1
results/2026-12-02-p652-r330-count-correction|902f171148d9736afaf1004329bfc26b2d35759daa6b511e4bda8c2b3f174bb4|1
results/2026-12-02-p652-r331-era-residue-sweep|623a4fa2e0ca564f2476ba0942e85d4e9cd11688e584ceb5012f685b73379f89|1
results/2026-12-02-p652-r332-patches-era-residue|171729ab4df6a34cb6c09677ae5e7418f6b1c0b8133e3d076c79fd486adcbf63|1
results/2026-12-02-p652-r333-reports-current-state|079a8f041e02c81e4b36c6a97190cd23f3e1e77ada377d0375040ad04fbbf5cf|1
results/2026-12-02-p652-r334-nine-doc-full-net|9445256dc2fc10a51fe7297e3c075b2ef5cfbecef1c8ad4cd01d986e7516db9e|1
results/2026-12-02-p652-r335-release-notes-laws|a87be6fbdd54ebe29a65356fc28102a3e42ec170baa978fd17e2aa9a6dd351cd|1
results/2026-12-03-p652-r336-chart-table-audit|576cdd7bf176a632accfc3c4a923345859f863897d8addd4349cb9264ff9d88f|1
results/2026-12-03-p652-r337-readme-carrier|7f70ae7ee1cfa49ecfc07de870e7dec0d4f0491c43d8baa248a8d45d6d5d0f06|1
results/2026-12-03-p652-r338-summary-bankward|203823d951486528fc99163ecfc8bb4de35e471fbd86633b81a018cdaff33072|1
results/2026-12-03-p652-r339-capacity-mirror|b98d7a6c49b798f5b41a805f2137649a8a4f6459a88e46b098b94277f34010d8|1
results/2026-12-03-p652-r340-page-tables|c666074bb25abe8574d87f0807d42ba24f4f404a7d2daeb555a1e6c27235715b|1
results/2026-12-03-p652-r341-config-constants|f6a8b2fb82e7aa4f67ebc3f84a1c338b0bdd5d481c11a2c33925359761f4a155|1
results/2026-12-03-p652-r342-bank-digests|821c54be6f564a35b4f4b81788eac0af781c2c571474b2c9f58325c7a25c5adf|1
results/2026-12-03-p652-r343-lane-prose|adb0cad46ba167bd91d19aa3b896973316aad06589f2a42f7b58b0cc09ca9137|1
results/2026-12-03-p652-r344-residue-prose|fa7c685473ffb7bd0669fcab7f3efeb19d11198e48f62a727cf269d66a6cf1c2|1
results/2026-12-04-p652-r345-registry-ext|e565d2ff819570124c46368c1fc7ef92c59ee033237441cc6e7980eddaaa3333|1
results/2026-12-04-p652-r346-guide-blocks|bcf5ec0e726ec678ac8f86d2f599179d1e083c6f52403fda163206c91b0570c1|1
results/2026-12-04-p652-r347-history-blocks|c1758b4f6a3a03c2943071de7230e699f6c4eea3d3aa47dfe23195217721de9b|1
results/2026-12-04-p652-r348-gate-wiring|6bfe34b17fb2c5b23c71732d92a66075c96d07325b9aaf06015bfc7aee2298cc|1
results/2026-12-04-p652-r349-crosspin|548a9daa3e2a103737ed15528b6ba03d9e742240525511b48394b159ff714240|1
results/2026-12-04-p652-r350-residue-freeze|824b69eeae4506fc68c3148a4c1baf4fe9f8c672b296942156fbc10127a13603|1
results/2026-12-04-p652-r351-sigpipe-census|df39dcaa38a1c88515227a2072c12688ac1c2669ea498e54f6f6ec9d86aaec62|1
results/2026-12-04-p652-r352-manual-triage|2ef24688f2c0623bd00b144f71678d3fad46472da938d21dbaa57c3617c8b524|1
results/2026-12-04-p70-r353-qwen4moe-analysis|eefd6726f281094d4b6fda9657e609d8ad327fb9b490acf3a0c132b32396ca29|1
results/2026-12-05-p71-r354-qwen4-reference-extraction|0b2a1e836cd924ca57f8ed37de2083d751e1b0800315e4f9f1cfd02b51cd1b15|1
results/2026-12-05-p72-r355-qwen4-radiance-port|8e579aded37d72e564e38863487151a092447ac1bc08e753474ff0b034b10d03|1
results/2026-12-05-p73-r356-qwen4-moe-wiring|2ec4aafdb78a6830e380bf0f608e30df31dafba2e05721880ba244703ab0df7c|1
results/2026-12-05-p74-r364-firstserve-green|871641b54e993f406d7937e02a76da950c03de8ed6d37b44a5baaa550d33db4b|1
results/2026-12-06-p74-r367-fusedtopk-green|673428a6a6f1a54b322ac1a6a12d9eecd5d378e81768b7499f01f788dae68886|1
results/2026-12-06-p75-r368-plefullcache-green|120209ffa24c4d0c35248a22ae4ce177a9c2444f5f5e753b406ba311418ff1b6|1
results/2026-12-06-p75b-r369-plelayerlog-green|2e0ab5bd113abbebfc9993cf30c18d95edf5edf21906eb2146e2547078348358|1
results/2026-12-06-p76-r370-kvdtype-green|6d19cd6510647d170ea40fcb7cb54e4fa4202b6a7094e42e87d22c4bf4ea2163|1
results/2026-12-06-p76-r372-idxdtype-green|021df5fa39079f7513e758c09fd296c445cbc5c0d426100cd01c829eee0858c0|1
results/2026-12-06-p76a-r371-fp8qsa-form-green|b2c80137b49c4078c9d3b21281529f963f3a08a984d145de4117f9f51b0fcc4e|1
results/2026-12-06-p76c-r373-mxqsa-research|e4b23b2e8caa75dd545aef25771b41c159dc2c571e2d3e25ba60e18ae81df539|1
results/2026-12-06-p76d-r374-mxqsa-form-green|36e17d28809d9107b9a5d026f1d3230fdf6c1b496f175a29afba5f944ce836f9|1
results/2026-12-06-r366-residue-freeze|0c1a0075b5cd1bdd5441bb47d84efa6a40c0e2e443113d7407e23479bcbf9fab|1
results/2026-12-07-p76b-r378-onlineq-research|493280c1f5897265f137daedd84524a0c7ad1fc976423ab43bcbb232dabb700e|1
results/2026-12-07-p76b-r379-bf16-staging|6e9926ea1f129bf44a4c8b588e31c1e2a2c194abec41c18265a2843a8dce016c|1
results/2026-12-07-p76b-r380-onlineq-green|3da72dda59bdfa5ab60f66286635c38da79980fd816270f06e0bbfe769b1bc3b|1
results/2026-12-07-p76e-r375-mxqsa-wiring-green|620df091d5dbe1bec5db921e59b0c278c5fef205309f335579ebb470d588e0e0|1
results/2026-12-07-p76f-r376-mxk8v4-green|13a548b377382266d66cde69ea83eb9e95de982e86e26b64ed1bbd8a944a6d41|1
results/2026-12-07-p76g-r377-mxfp4-green|d411f06e61d4ae2924cdeab899fb0f41b231b063b33d6b5cd4442c57eac73d5c|1
results/2026-12-08-p76b-r381-onlineq-green|03285d5a7f6dbbc4bd45d39c7da3ad08ad543760f6f58d1d328638ed654ae078|1
results/2026-12-08-p77-r382-mtpsurvey|26ada1a36878cf9cdedb9fe2d8cbab797a41ed1806952d00e35389694b6ba984|1
results/2026-12-08-p77-r383-mtpk3-green|9d6e4361022b86892a7dcff00834b92923529beebb6c6f4a2f177868c36d9106|1
results/2026-12-08-p77-r384-accept-analysis|70f7d6f9b9a19affd13a5f3b59ead0f65a76f8a3efacfbdab348bc4b9aba504f|1
results/2026-12-08-p77-r385-graphsurvey|10299ae5e0c0b8cae47f16ddb89016d4d900d88a4d95e820b7d02c21f569abe7|1
results/2026-12-08-p77-r386-specgraph|c47dc06eadea3d7d9f10e0cc8b67007ab6c3728db8585314632464dba15434aa|1
results/2026-12-08-p77-r387-lmcsurvey|c35ff534bbb52f5ac4383587cd5e2ae1734e2ee8af2a9674d78ed95b47f6f6a2|1
results/2026-12-08-p77-r388-lmc-red|1057bd8173df41ade8fc10ea9cb0b5730bc774dd29a0026034e1476ca15c1930|1
results/2026-12-08-p77-r388b-idxsurvey|0a4f020d6da61d00df23ad3f3ea21c69560f672bfeaa80a1f477bc0c80bec7ab|1
results/2026-12-08-p77-r389-r390-kitrepair|da0072b905ad6eeff93a7cd98b9dfbae5879dfa2a37b0c7578dbbd67cd84626d|1
results/2026-12-08-p77-r392-lmc-releg|3ff35f54339765e70296c37b8207c83b2d8e0051d8cb43b9620e07327dbebcd5|1
results/2026-12-08-p77-r393-itemsize-fix|a63b4db12064f098c67fb0b4602149efb273533307e13d3c1406b7d97940bccd|1
results/2026-12-08-p77-r395-lmc-master-survey|e7d76c3f2c0263633b364d7b5f19d28bc97f017a32de3694eda31b7ba117c5b3|1
results/2026-12-09-p77-r394-lmc-releg|256721edaf440141ca3052b75b1c5cf44fd365b83edcab5042662365cccceb42|1
results/2026-12-09-p77-r394b-lmc-releg|8e1f483cfce2684451374415414c263da696aecb1d588d5a3843506d6b89fb71|1
results/2026-12-09-p77-r394c-lmc-releg|79cd6be3278645ef5aef084e0f738333ee8da712b34f3b014bd5a01b19e44e02|1
results/2026-12-09-p77-r394d-lmc-releg|4f61e4b47a971cdb60c47de356b055692b88624f8265483dd7c42eb279dff759|1
results/2026-12-09-p77-r396-gemma-twohead-fix|53d40608b88738eb89a60a4380fc8bac16704aa98a8149d74df3477a0415abdb|1
results/2026-12-09-p77-r397-p74k-build|759dbaf26e5737d3af596ed1c1c2a3055b6b700557008356ea8a0e5a9411815f|1
results/2026-12-09-p77-r398-mamba-pool-view|3b141225da7366b13da0842e50bd9e7668a5462c08c89f42fb44848c6a4a1366|1
results/2026-12-09-p77-r399-p74l-build|e8250a24967b5f741a3501412b9ba6f5bd89a45de70d32d454a390f857fab327|1
results/2026-12-09-p77-r400-block-outermost-stride|26c490f4738ea98c69655e1761ba67b981ce80d48b5694be5de3261ca05b4ed6|1
results/2026-12-09-p77-r401-p74m-build|b2e8d1fb5269556ae0ff8abcd78ce1c35683bf5b926e1193cb302a63d3360fb7|1
results/2026-12-09-p77-r402-seed-sizing|22e5070a72ea7503e1246ae340c65ca7689ec423e449766911ed36a791c56cca|1
results/2026-12-09-p77-r403-p74n-build|a62dd9c22aa46fc637df0fb0ecd7b00eff1a0e33bbe48994238f1c9f8e577dea|1
results/2026-12-09-p77-r404-lmc-audit|e74cf06a0fc4ac995a51b78a46697e9f991d61340791fe2f0d68f86fbf84b9bf|1
results/2026-12-09-p77-r405-byte-view|8bc38ffdf67c12571a94c0cb1ce39b269003f85d557ef448a41f255f4605a382|1
results/2026-12-10-p77-r394e-lmc-releg|a17a5688159f97b529358ffeffffc8e1ced7e811ce7e6ea814b7120a3562bdea|1
results/2026-12-10-p77-r394f-lmc-releg|f8fab9d753fbf0a0378a4849fc3cf5106d4d7712913e3a571d5e467d89a730f9|1
results/2026-12-10-p77-r406-p74o-build|7b070edd28e9b43c5df95da062d35840aebff8da80b60f9466d7551bfc89571a|1
results/2026-12-10-p77-r407-seed-expect|0aefb7b81d72a8cfbc3909bfaae70fe0af7211403d4a5672a862c37e8caa1c70|1
results/2026-12-10-p77-r408-p74p-build|adb15f5313375bc2984eb2d5cae7d1989025dcd642f2ff5b960bec5e8de366ed|1
results/2026-12-10-p77-r409-xferpath-analysis|9845572ce1bd84e185035e09289ccd5f53504c4fb66e59fd16c25cc1afd12a09|1
results/2026-12-10-p77-r409b-lmc-probe|3cea43a99c2bc2fcdab0b544bb6323abce3096268be970e5d951079da37a13f0|1
results/2026-12-10-p77-r410-fa2-view-fix|5052de58244bdb495682e1d160813dd2cc4937c76d6efaafafcc4bdc457e898f|1
results/2026-12-10-p77-r411-p74q-build|0f8b0690bba008ebf613bd382af778ceb226a66f7a00db028135692ce884a084|1
results/2026-12-11-p77-r394g-lmc-releg|23934e3ca0b3a57c3592de5cd451a976e8031a97e7fedac77a869bc7ba6669e8|1
results/2026-12-11-p77-r394h-lmc-releg|3e3bae9572bbc4fc6c01aa783bd2d454bfd6ddf0575cedbc1cd934ad70bd7ec1|1
results/2026-12-11-p77-r394i-lmc-cellc|0d80fe6483c04e0957aaf9c3cdb5065a02a19463c8853d4d0a3067610e611435|1
results/2026-12-11-p77-r412-strideproof|522804cc002ca63ad9637d47c6d590af874a07b7058fbac94254a716d2880f65|1
results/2026-12-11-p77-r413-p74r-build|aec3c16cd80a3b979d7226b3ea3a615bc561d34608deb257cc03ee87511d2029|1
results/2026-12-11-p77-r414-xferproof|dd7f55827c54744ebe3cd714a4e9adb925394670c81b181d38c8b983595f9b4c|1
results/2026-12-11-p77-r415-lmc-upstream-research|5c234cb2febce93c28c42cecf7780932ee75d1846ef1dd0965a7d85cc5a35269|1
results/2026-12-11-p77-r417-upstream-comparison|86eb1d1ff34e6b0e957749acb7bb78001c9c2c82454c6e3f8ee1d9c0e6981980|1
results/2026-12-12-p77-r418-ptrs-stride-loss|a3d379990ecc484809a5fef01eac9745a74fef071f150d044519e3b4849246c4|1
results/2026-12-12-p77-r419-p74s-build|5aa6573dd875d5250b669eb1ea244f79eecdb69a9227a3a2abe0fb655ecb0246|1
results/2026-12-12-p77-r420-lmc-cellc|a25e27c98e64edc3c29b993d5de560a7a4841434f39d7db3e68d658468fedd90|1
results/2026-12-12-p77-r421-sched-slotplan|eb6e5092c58699561b905ab4f236128ae04945c9eb462e0b574ad91f1af3cf11|1
results/2026-12-12-p77-r422-p74t-build|f13af7dfd81050e0d6f09718be6cbc9baf11211ef4c3ccf7aea37cb71a4e1e47|1
results/2026-12-13-p77-r423-lmc-cellc|c2fded66c88f5065e91ceb28c3db09fb7e98ab01697bfd74cb55fe185ce9bc14|1
results/2026-12-13-p77-r424-lmc-cellc|a8880649c1feec77762c57017235a0745aacfbe0a596537583c30f75df2780e0|1
results/2026-12-13-p77-r425-lmc-cells|495c8cbdc7805b12489870fa47857dc6f28d7910f9e96522b1ed1c804d5ca54c|1
results/2026-12-14-p77-r426-oracle-stab|2aea5c1b20736e7b26a7be900de5a6df4cab892a5d933d8a52133c42927c7e0b|1
results/2026-12-14-p77-r427-degrate-mxrt|e8f7605c170da67db999ce138f01758cc3f77903e177b24dd1bff515565ee349|1
results/2026-12-14-p77-r428-genfix-mxrt|65ff4c951c9a7251f645c1f1afe7e3d19869d28bd5fb07305f8648c5f3c9064f|1
results/2026-12-15-p77-r429-kvtag-ladder|8e7b24c78d36dfa9dc9fa821cd01f5a0650628a5e26ae4a35616121f76a482b2|1
results/2026-12-15-p77-r429-preflight|a1524a131924a25fad5b3b340f795d0539f5dbe5144f2ad447147e74bd508f72|1
results/2026-12-15-p77-r430-fixround|c89e3fbb40cdf44362de3cd45efccf992e5536d2a95fc7db44c5339317e35b52|1
results/2026-12-15-p77-r430-lmc-mxfp8|3c715ab4a6643bb2a44a86c83b97373c038b8bf41b2e7ac42ac8e158e35a5cf6|1
results/2026-12-15-p77-r430-lmc-mxfp8-releg|8a1a0f5e00b55139bf1a3f97c42186ed223ef3296a21c16f2a29e327624f0ffd|1
results/2026-12-15-p77-r430-lmc-mxk8v4|0444b58b2a262fa4ba54efe28c2d1532ce4b3600bda798385a1775c06848a1a3|1
results/2026-12-16-p77-r430-fixround2|e4af67f2e21e311f46ef8511450294322040e604efef63849e952382d78cc5f5|1
results/2026-12-16-p77-r430-lmc-mxfp4|22fead2dda2c7ed38745b734ff05b4741c8f120cde1e3fde3aa61e0ad99297b2|1
results/2026-12-16-p77-r430-lmc-mxk8v4-releg|61ce49f9094decb9c686fe88ed057b059a77ec7e94daeca813a69779d8dd4a29|1
results/2026-12-18-p77-r431-gemma-lmc-parked|919597e25567cec47f2d183fbc97b0e0c8345b50ce103faf864815263ff5220e|1
results/2026-12-18-p77-r432-fp8both-census|dd9625364cce62063fb42903a1dffee667faf9649333cad4782e8726a44eb10b|1
results/2026-12-18-p77-r433-kvfp8-lmc|0a97f26144753bee1fff5b67642d9b3d4716397ddc7f6c7bb6901130a0d5e6cf|1
results/2026-12-18-p77-r434-gemma-fp8both-lmc|21d64192aa23aa82897b3766543cd5cba6bf00ef3f7c9b97b251806979d48b98|1
results/2026-12-19-p77-r435-evict-exthr|3a72d6a36469f9f78efb26729f85c7e385a532f1de2fab163a1783428c619808|1
"""

PRE_CONVENTION = """
2026-10-27-p0-venv-groundtruth
2026-10-27-p1-platform
2026-10-27-p1-vxk-wedge-audit
2026-10-27-p13-vxk-wheel
2026-10-27-p2-graph-defectb-answer
2026-10-27-p2r3b-graph-safe-v2
2026-10-27-p2r3c-capture-origin
2026-10-27-p2r3d-stream-scope
2026-10-27-p2r3e-zombie-noshow
2026-10-27-p30-mtp-resolution
2026-10-28-p1-vxk-wheel-provenance
2026-10-28-p2-async-ab-r22a
2026-10-28-p2-closeout
2026-10-28-p2-compile-ab-r24
2026-10-28-p2-eager-pivot
2026-10-28-p2-graph-champion-control
2026-10-28-p2-graph-p12b-r10-icl0
2026-10-28-p2-graph-p12b-r11-async
2026-10-28-p2-graph-p12b-r12-trace
2026-10-28-p2-graph-p12b-r12b-trace2
2026-10-28-p2-graph-p12b-r12c-trace3
2026-10-28-p2-graph-p12b-r13-nocompile
2026-10-28-p2-graph-p12b-r14-w14posture
2026-10-28-p2-graph-p12b-r15-opprobe
2026-10-28-p2-graph-p12b-r16-kwcapture
2026-10-28-p2-graph-p12b-r17-warmupfix
2026-10-28-p2-graph-p12b-r18-p2gates
2026-10-28-p2-graph-p12b-r19-step-profile
2026-10-28-p2-graph-p12b-r1r2
2026-10-28-p2-graph-p12b-r3
2026-10-28-p2-graph-p12b-r4r5
2026-10-28-p2-graph-p12b-r6
2026-10-28-p2-graph-p12b-r7
2026-10-28-p2-graph-p12b-r8
2026-10-28-p2-graph-p12b-r9
2026-10-28-p2-graph-prefixoff
2026-10-28-p2-p10-gdn-fastpath-r23
2026-10-28-p2-p14-prefill-r29
2026-10-28-p2-p33-draft-structure-r26
2026-10-28-p2-phase-split-r25
2026-10-28-p2-r27-draft-ar-attribution
2026-10-28-p2-r28-local-argmax-ab
2026-10-28-p2-s1-compile-posture-p32
2026-10-28-p2-spec-eager
2026-10-29-p3-r31-mamba-live
2026-10-29-p3-r32-integrity-fixed
2026-10-29-p3-r33-attn-kv-twohs
2026-10-29-p3-r34-eagle-block-drop-falsified
2026-10-29-p3-r35-tail-split-v4
2026-10-29-p3-r36-warm-gate-face
2026-10-29-p4-r37-throughput-baseline
2026-10-29-p4-r38-acceptance-k-sweep
2026-10-29-p4-r39-pard-closure-forward-reattribution
2026-10-29-p4-r40-forward-gemm-capture
2026-10-29-p4-r41-fp8-w8a16-route
2026-10-30-p4-r42-certified-image
2026-10-30-p4-r43-k5-adoption
2026-10-30-p4-r44-matrix-certified
2026-10-30-p5-r45-env-log-audit
2026-10-30-p5-r46-soak
2026-10-30-p5-r46t-temps
2026-10-30-p5-r46u-glue-alias
2026-10-30-p5-r46v-build-revalidation
2026-10-30-p5-r46y-cert2-nospec
2026-10-31-p6-r47c-p48-056gates
2026-10-31-p6-r47e-cert3
2026-10-31-p65-cert4
2026-10-31-p65-r48a-stall-capture
2026-10-31-p66-r66a-prefill-capture
2026-10-31-p66-r66b-step-decomposition
2026-10-31-p66-r66c-mnbt16k
2026-10-31-p67-r67a-compile-ab
2026-10-31-p70-r70-cert4-comprehensive
2026-10-31-p71-r71-p2p-analysis
2026-11-01-p65-cert5
2026-11-01-p65-rung3-slice
2026-11-02-p614-cert6
2026-11-02-p614-dbg
2026-11-02-p614-l1v1
2026-11-02-p614-l1v2
2026-11-02-p614-l2
2026-11-02-p614-l3
2026-11-02-p614-preflight
2026-11-02-p615-b1-fp8-default
2026-11-02-p615-b2-tq4-thr2048
2026-11-02-p615-b3-tq4-mnbt4096
2026-11-02-p615-b4-fp8-mnbt4096
2026-11-02-p615-b5-tq4-mnbt2048
2026-11-02-p615-b6-tqk8v4-mnbt4096
2026-11-02-p615-b7-tqk3v4-mnbt4096
2026-11-02-p615-b8-tq3bit-mnbt4096
2026-11-02-p615-probes
2026-11-02-p615-stall-analysis
2026-11-02-p65-tq4-ab
2026-11-03-p615c-t10collapse
2026-11-03-p616a-probsmoke
2026-11-03-p616b-probmatrix
2026-11-03-p616c-spechook
2026-11-03-p617a-probcert
2026-11-03-p618-cert7
2026-11-04-p619-tqverify
2026-11-05-p624-fp8-ar
"""

# r350 residue freeze: every tracked byte under results/ not covered by
# any manifest listing, not itself a pinned manifest, and not under a
# disclosed exemption (the 102 pre-convention VERDICT banks above; the
# C-class working dirs below) - pinned here by digest. Includes the
# VERDICTs of record and companion manifests of flag-0 banks whose SUMS
# predates the born-complete discipline. Legitimate moves: a new
# uncovered byte NEVER (banks are born complete); a pin's sha move only
# by conscious re-freeze recorded in the bank.
FROZEN_RESIDUE = """
results/2026-11-10-p635-telemetry/cert23/SHA256SUMS.redacted|464981d3f735d7c023c789aa1c885f15e47dd30ce6941017214862a46fa922ec
results/2026-11-10-p635-telemetry/cert23/dboff/battery.txt|d665fa5811cd40afb09e73c9a6600195e4f8b13d15709a63cdf21e782d4f766e
results/2026-11-10-p635-telemetry/cert23/dboff/boot.txt|75ded0b9b43bde7b60f437889b6ddabe5376cc1ebffa876d50c41d1b2845e08c
results/2026-11-10-p635-telemetry/cert23/dboff/db_markers.txt|fd02f6c7642d27fc686459d1690e84b64abdc08d814a7f7f53d626588237128c
results/2026-11-10-p635-telemetry/cert23/dboff/metrics.txt|4c5f83d7c038e2fd9fb74411599acea8f9434b1497ace2b1f76a4db1e8f95eb7
results/2026-11-10-p635-telemetry/cert23/dboff/serve.log|dd07fda418b95f8184f9319265e62809bfe2fa654b21383ab82926f4a26860e3
results/2026-11-10-p635-telemetry/cert23/dboff2/battery.txt|ed6703cc77c66de675de0203fd93ed578e33dfd0c7a1b4ae80f3a0bfce2ff4b1
results/2026-11-10-p635-telemetry/cert23/dboff2/boot.txt|d9ab9c789c4af9cf31049cc686c3f52bf6a6a6ebda002db868190e1094dad1f4
results/2026-11-10-p635-telemetry/cert23/dboff2/db_markers.txt|072dde7e5f269c9e92039ca2d41e60a7969d3c4b68085ef9d73b217996b3c9be
results/2026-11-10-p635-telemetry/cert23/dboff2/metrics.txt|d3fadb848dd709cde4f74c6a6d93c7037aff0d08926bc46d746f74c4f5eeb07e
results/2026-11-10-p635-telemetry/cert23/dboff2/serve.log|b371996c46bb701b6b555501779664070e83ae11554d99c902c71d538a712e97
results/2026-11-10-p635-telemetry/cert23/dbon/battery.txt|2394d3639de42e185627bf56159c33f932844e458c8ea0eb345b17401b87e3ae
results/2026-11-10-p635-telemetry/cert23/dbon/boot.txt|727c9111c97238589d6239aaa573d1a01314038940956f8f5dca5b5c5b87097e
results/2026-11-10-p635-telemetry/cert23/dbon/db_markers.txt|08174705a886a31d41ea0f9e1fe8bc1b8e5a66e540b7b506908d4e4dfae91e23
results/2026-11-10-p635-telemetry/cert23/dbon/metrics.txt|1d4d9de7f93fcf2a99ffee72c1fc1377e0265265285c453f80906428d08c6533
results/2026-11-10-p635-telemetry/cert23/dbon/serve.log|a852b5f29384170eecc8f4a88283fec1d23f0e30f0b7729b3318b007be129b4d
results/2026-11-10-p635-telemetry/cert23/gemmam8/battery.txt|ab3d4450b34687285417a25336a3f83ed3ee3dce3010194daa5e98b55eeca3a2
results/2026-11-10-p635-telemetry/cert23/gemmam8/boot.txt|8ca217db59d9aef4fa1cd6cf5d2d741b62ea5b3d590dd11329adbd56e877fa4c
results/2026-11-10-p635-telemetry/cert23/gemmam8/db_markers.txt|b01fda52c4f7a36f4f6af13fed495e919623c2fcc30743f4fa8c8b838885ca68
results/2026-11-10-p635-telemetry/cert23/gemmam8/metrics.txt|74585623bb1109fea0562324dc1b77179450b229cab71ddc03ec1d85c5e038e5
results/2026-11-10-p635-telemetry/cert23/gemmam8/serve.log|e56474ed446b1e12170b8ebf98bb25e56acd7b58883b74fffc8de2bf046c5cc4
results/2026-11-10-p635-telemetry/cert23/mx4k5db/battery.txt|fc0e30fbcdffdbab3edd33c9368db96078199a9ec9acc7a37db4b578fe962a8e
results/2026-11-10-p635-telemetry/cert23/mx4k5db/boot.txt|256b841ef8577860c8fa9961300f9018d72c315a30862b0304c0789b79f13d1e
results/2026-11-10-p635-telemetry/cert23/mx4k5db/db_markers.txt|435abdc95168661b65ae5615764e450bbe69645cf9eae4af02271076afb4c83e
results/2026-11-10-p635-telemetry/cert23/mx4k5db/metrics.txt|641e7468b87991b63f24adf434ae4909c7099544296d624ac605750246f0569e
results/2026-11-10-p635-telemetry/cert23/mx4k5db/serve.log|f736475171843480e8b65de3a6af5d30c0eec9fdf6bd1381ed6d8fc05c4e1124
results/2026-11-10-p635-telemetry/legF/metrics_spec0.txt|cc619ad87d269da24a9655f7cbbaffeafa0a545f94b7327b46d80c0aad94e11c
results/2026-11-10-p635-telemetry/legF/metrics_spec3.txt|abd6d76b15961b509f5053a3cf9e226f627c3df822946dd5c2408a3b9089e518
results/2026-11-10-p635-telemetry/legF/patch.txt|18de0821787abac1908339a0348338d7e606840aada9746c3eb0fcdcddd80de1
results/2026-11-10-p635-telemetry/legF/tok.txt|9f5bd632dfb9b621c744f2e91022ca97cdb3b99a39611dc1b54a8d3d49cdcc08
results/2026-11-10-p635-telemetry/legK/boot_busy.txt|27ca4753fb21992a3b9133327342b3451d5425fe2134c4f344f6a5989ad96d29
results/2026-11-10-p635-telemetry/legK/boot_stream.txt|e5419ac83cd37ccf40fe8c4e91b459fbdb875ccd0945c96d65c6c68ea3de80b5
results/2026-11-10-p635-telemetry/legK/metrics_busy.txt|3893d0379972714905bd82cf21ec20ade8e4a55af9d02e090be9b692806b8b93
results/2026-11-10-p635-telemetry/legK/metrics_stream.txt|b33a13216392bbcae5d5735ec5b42903380a1296374ca4744aaf9e10f8564414
results/2026-11-10-p635-telemetry/legK/patch_busy.txt|85fa1dcf6c544fb66ce97b0bd431076c625abd647cb4248068bf339fc9463146
results/2026-11-10-p635-telemetry/legK/patch_stream.txt|89677387970d23503d61d8dd496b5fcd3239959701f9764d97aa77f334bdc5bd
results/2026-11-10-p635-telemetry/sweep/SHA256SUMS.redacted|228f708297c74dba206b202cb98a45e11351143fa26c0c4d1138492fff624e79
results/2026-11-10-p635-telemetry/sweep/fp8k4/boot.txt|a8d0cdcd06685d828d00f15946ce40efdca696a8517146e4dc49f146e6c8f2b1
results/2026-11-10-p635-telemetry/sweep/fp8k4/cell_config.txt|c6d49e03f27acf326e32d691b7019727171f18b986ff9d7f85b800a48423cc7f
results/2026-11-10-p635-telemetry/sweep/fp8k4/dispatch.txt|ec513c0ed9e089de552e60776ebfb25d8cc08af6f73f656c5bf9a53d4ee186a0
results/2026-11-10-p635-telemetry/sweep/fp8k4/metrics.txt|6b7d024efc9635e5cf60fc1e48278e1b449c2717e1537eaa05e27e5a1398cd3a
results/2026-11-10-p635-telemetry/sweep/fp8k4/serve.log|4fbbcaca311b7c2f614023b5333f1d625a7486ef1eed944b6f33cf6e52678ddf
results/2026-11-10-p635-telemetry/sweep/fp8k5/boot.txt|02d411273318f3a81b96da2e36190d2bea2629fdc7c7d4b459b73752e6244ad9
results/2026-11-10-p635-telemetry/sweep/fp8k5/cell_config.txt|d5d2a33ecb46d5f4747c3bdcf172dd7107a6f5dc5ff75c3350414d240c85571a
results/2026-11-10-p635-telemetry/sweep/fp8k5/dispatch.txt|f5df5f8238540eb13db10a58ff9893263d8121b68c5e06fb31bb06d1a2bb6053
results/2026-11-10-p635-telemetry/sweep/fp8k5/metrics.txt|1631dc0aa5b5f66f2d66fec8a26a239b58174ddb7edefdbf6cac7b4a14af457a
results/2026-11-10-p635-telemetry/sweep/fp8k5/serve.log|15da7b3e95f8bc1c7b36ab2e9480c36f69b9010faf35a672f59f3956e88e0232
results/2026-11-10-p635-telemetry/sweep/mx4k3/boot.txt|e3b99c8912759d3a1aaf91d4ad30fb04450af7352a494e113dc4c1ec06552780
results/2026-11-10-p635-telemetry/sweep/mx4k3/cell_config.txt|a39e7c0e1860b2f07156c4f8ad24a8e1866cfba421f2a7cb4b6bacc273af9867
results/2026-11-10-p635-telemetry/sweep/mx4k3/dispatch.txt|eed621be591910d1f73e23e1b75c28bc311278409ac09f15e6bdcd6a7f672971
results/2026-11-10-p635-telemetry/sweep/mx4k3/metrics.txt|3452848e985e0fbc66a5392347bbb7867ead6de19d9b4719e3193ec7107df61e
results/2026-11-10-p635-telemetry/sweep/mx4k3/serve.log|6b65bc33f2b74c214c24c0f106446bae29624767141a662b6cc31d85425cde0e
results/2026-11-10-p635-telemetry/sweep/mx4k4/boot.txt|efe094a1bee2b1409f25d1f559fdd0ef3e627d3f043125de90fdfce74c252003
results/2026-11-10-p635-telemetry/sweep/mx4k4/cell_config.txt|fccebed5c5a6f950f9b6799a4181329706431c5b345d004630c5aa62559fc3ec
results/2026-11-10-p635-telemetry/sweep/mx4k4/dispatch.txt|12c6c41f40f0acc82132e29ff690e10890170c02e53c236abf66ccad8f353aab
results/2026-11-10-p635-telemetry/sweep/mx4k4/metrics.txt|28ec51ccecdf262477aa6b45bbff27705ffd18fcc89daf51c73b7a032d12c3d3
results/2026-11-10-p635-telemetry/sweep/mx4k4/serve.log|76a4d98795e63169a44a5955acb48a8dabd966619be33565a44a31d233cb636f
results/2026-11-10-p635-telemetry/sweep/mx4k5/boot.txt|b4b7dc222036ee1f4483324995959d16ef71a062f811a51b63e5cdea570e1005
results/2026-11-10-p635-telemetry/sweep/mx4k5/cell_config.txt|4f1532f7b5d45dc67233c193c9d15b6029b53eea719e09588e01b77535ed6c98
results/2026-11-10-p635-telemetry/sweep/mx4k5/dispatch.txt|b538d94128019af1381a475ca5ee5c0d1526d808e38f80e47ee0d768613e064f
results/2026-11-10-p635-telemetry/sweep/mx4k5/metrics.txt|d4fe3565db0b510408533c18d84595d6671a8e7e6a558eb018edf2e22a0679d4
results/2026-11-10-p635-telemetry/sweep/mx4k5/serve.log|735b59f4bb820d357b11b0d2e05b778917d4e7c7cba4d930b28d9c9fd9847f5c
results/2026-11-10-p635-telemetry/sweep/mx8k3/boot.txt|d995c593089a8c27dc0928832626d771186570575702beb0bc85107ba511cfbb
results/2026-11-10-p635-telemetry/sweep/mx8k3/cell_config.txt|5396bc00aeded151857b25f1d9456bfd66d066e84b95e5f5b6263b4f2ee5316b
results/2026-11-10-p635-telemetry/sweep/mx8k3/dispatch.txt|ce5a4c267288e890c957670c0c81b07567315e96a8027628cb3bb4a2a8c9012b
results/2026-11-10-p635-telemetry/sweep/mx8k3/metrics.txt|a9a5dc8cf3706b3ab4794e58280f9de36eca2aedb7218803d180ade17cf4099c
results/2026-11-10-p635-telemetry/sweep/mx8k3/serve.log|91c9400d95b7a624eb7f602e94927cfd749f3cc1896a168837898c72e60b5b65
results/2026-11-10-p635-telemetry/vmatrix/README.md|2aa1d094ea4f0688c07724cc502f8ddf726d58fc3f77572fd5bf9e86f4fbbd56
results/2026-11-10-p635-telemetry/vmatrix/SHA256SUMS.redacted|3da8e9f3c95eff0e90b8a51886ddd7dcacb4bf18a177509f74e452d36d2c9ee4
results/2026-11-10-p635-telemetry/vmatrix/gf8/battery.txt|56976b5043f9190bf657c4dbbf06dce090f869c6f9e823bd9c9956f57c003d19
results/2026-11-10-p635-telemetry/vmatrix/gf8/boot.txt|26c3a055a02f389a146552f055e4afa38bf48418f891ec1bf4900503610bdae6
results/2026-11-10-p635-telemetry/vmatrix/gf8/db_markers.txt|51980a2a34c63e79bd9782dfbc53ffe2efeb213ea518c96f724e35b44105d46f
results/2026-11-10-p635-telemetry/vmatrix/gf8/metrics.txt|9fe507b5e53131b9bc0a1ad6ba74d35bd28a97504afc5f11be7cc53298e0a006
results/2026-11-10-p635-telemetry/vmatrix/gf8/posture.txt|1b0bae683f4f52f1159201800186f240353026a1970ccd743123387efa3f3397
results/2026-11-10-p635-telemetry/vmatrix/gm4/battery.txt|5b63843378c30c2b70bb7096b7630e3f5694049c2775dd1951a3d110f33c353f
results/2026-11-10-p635-telemetry/vmatrix/gm4/boot.txt|19cc698cfb754185a78a948ae2e5abd354619b570d579c6e6a4075cf67d40798
results/2026-11-10-p635-telemetry/vmatrix/gm4/db_markers.txt|51980a2a34c63e79bd9782dfbc53ffe2efeb213ea518c96f724e35b44105d46f
results/2026-11-10-p635-telemetry/vmatrix/gm4/metrics.txt|8ab7861bb3d437e6f3a86cefcd97ee359d5474752b613c8376f7d84a97e33bd1
results/2026-11-10-p635-telemetry/vmatrix/gm4/posture.txt|a7e097f6696d6389df0eb9532a02e68a3806f501c76898a0bc7c9d24c8bb24ed
results/2026-11-10-p635-telemetry/vmatrix/gm8/battery.txt|5f6a3fc5405fe84692df3a29cfa8ec85f961b24bfa871ab9391e76501806001c
results/2026-11-10-p635-telemetry/vmatrix/gm8/boot.txt|941fe3226577bebde32d29195643d70696de2075e4a3b606f7f934d5bdfe6900
results/2026-11-10-p635-telemetry/vmatrix/gm8/db_markers.txt|51980a2a34c63e79bd9782dfbc53ffe2efeb213ea518c96f724e35b44105d46f
results/2026-11-10-p635-telemetry/vmatrix/gm8/metrics.txt|6011262ad721c35f948df884d09deb8d7eee3fb4aab6e563bace17cbfd5a81b7
results/2026-11-10-p635-telemetry/vmatrix/gm8/p135_face_gm8.json|f26fcd85f532b346c79aed2d6ee3f15f3d08d74170319a313e660e3851f22dcd
results/2026-11-10-p635-telemetry/vmatrix/gm8/posture.txt|5abb77acb53de376a1639d03e3ed883ceca34c48f96fea39a1b4e2962b9f42c0
results/2026-11-10-p635-telemetry/vmatrix/q4_0/battery.txt|f7db869991641ff4d062c5d22ef6628ecccb0ef2c4ff9612d116b865b360fb4a
results/2026-11-10-p635-telemetry/vmatrix/q4_0/boot.txt|c8697c7555733558a5621bf78c67ecfca9e8725169641c01447fbdfeb2911d82
results/2026-11-10-p635-telemetry/vmatrix/q4_0/db_markers.txt|29f3dfccfe1abb063cdf1ee833310950d3c11678c8fa785e323469cbe4773f55
results/2026-11-10-p635-telemetry/vmatrix/q4_0/metrics.txt|5581a299c6d22aba4041ef742c856f788b4f9e303557600bb56c440b652e1119
results/2026-11-10-p635-telemetry/vmatrix/q4_0/p135_face_q4_0.json|89b3400f01bb448331353e035635f522b3d33b7f10c7890f8c53f904702ab8ac
results/2026-11-10-p635-telemetry/vmatrix/q4_0/posture.txt|312135279c0ca7f36ed91308f84204d25e2f3fa694355bc86cd2dcc215c0a406
results/2026-11-10-p635-telemetry/vmatrix/q4_3/battery.txt|a5a8a2a552ee00e611974b2fdf334a35a51eb2bbdfc1837d9e9aee864308553a
results/2026-11-10-p635-telemetry/vmatrix/q4_3/boot.txt|f8a664dc133d425bdfe7c9ab9d0484fbd952ad59d582031bba21705fffce22d6
results/2026-11-10-p635-telemetry/vmatrix/q4_3/db_markers.txt|bdc308f01dba1d111ef5fba2431cfb5cd69e3b69ba49d6be0f223d9066678cea
results/2026-11-10-p635-telemetry/vmatrix/q4_3/metrics.txt|5821eff64a18028ab9eab880d646ff9b788bfe53589bac8ecf451958a3dac31c
results/2026-11-10-p635-telemetry/vmatrix/q4_3/posture.txt|e0566316c4e482fa935f515fd998b02c750167a5a10524473a2b2c0ed870f232
results/2026-11-10-p635-telemetry/vmatrix/q4_5/battery.txt|d01949729783bae06d965068c562a6146c80faa4a1a3d6c0582f35c59a0269fd
results/2026-11-10-p635-telemetry/vmatrix/q4_5/boot.txt|40aba0f50e68efde3ae263c7c7d23f5b018e80c8d87f73a61b6d0b685f321fd1
results/2026-11-10-p635-telemetry/vmatrix/q4_5/db_markers.txt|bdc308f01dba1d111ef5fba2431cfb5cd69e3b69ba49d6be0f223d9066678cea
results/2026-11-10-p635-telemetry/vmatrix/q4_5/metrics.txt|92d4c829bed07a6d5765fe773824e956c6378dc654a7a244a68a184913307793
results/2026-11-10-p635-telemetry/vmatrix/q4_5/posture.txt|06d4eb626f0ebbd3c586043681ba1d71d776fc7e01de96878fa2c45937e7c547
results/2026-11-10-p635-telemetry/vmatrix/q8_0/battery.txt|d3959c4ac69162000e54fe908e321b80a4a18d85bd253df2d7567ce1f255b9de
results/2026-11-10-p635-telemetry/vmatrix/q8_0/boot.txt|10aaa20859b0baaf1a886558208fdac830ddadf95941ebb2d42af0865b07ed42
results/2026-11-10-p635-telemetry/vmatrix/q8_0/db_markers.txt|29f3dfccfe1abb063cdf1ee833310950d3c11678c8fa785e323469cbe4773f55
results/2026-11-10-p635-telemetry/vmatrix/q8_0/metrics.txt|9deb804bf1ed34fca351cd1608b146f311617dac11d9fc47d59ab3d13d6e7fdf
results/2026-11-10-p635-telemetry/vmatrix/q8_0/posture.txt|c27dc828fd02b01625dd791330fd0842f1ad2e1fec38fab2ce2d25e98a5056a0
results/2026-11-10-p635-telemetry/vmatrix/q8_3/battery.txt|529ef8a2ae791dd5b797d7a53c0a97883cbfdd4758decd4a84e5cfaaa96ae198
results/2026-11-10-p635-telemetry/vmatrix/q8_3/boot.txt|259ff95a1aae24170da0cd75e482089cac3362e34580ede1ae34ecf340e51a6d
results/2026-11-10-p635-telemetry/vmatrix/q8_3/db_markers.txt|e1d9f9e496ee3e17ba49305b5d7529cdee9ad5e035aeaa2f9a9e28b6b492ebc0
results/2026-11-10-p635-telemetry/vmatrix/q8_3/metrics.txt|23d855d77f266ea5d65f79911f9c55295efbcfcc2f9b16369bc93b7e657cc364
results/2026-11-10-p635-telemetry/vmatrix/q8_3/p135_face_q8_3.json|2a843457f660200a4f2a38b237f82f6d74901cdd45f2dbf1ceec5ff916c87708
results/2026-11-10-p635-telemetry/vmatrix/q8_3/posture.txt|5836c752a6750f7f3b422461738204ce87b9cf52b67bf2c4dfb67fce2639c305
results/2026-11-10-p635-telemetry/vmatrix/q8_5/battery.txt|0564aa3b04eb1304862bcdd7e8879eaf90d970d9a9af416d48712ca97caab4e9
results/2026-11-10-p635-telemetry/vmatrix/q8_5/boot.txt|f0de31a93313965c887de887987ffdc514e275e7309aa172d056e9e10a1c7344
results/2026-11-10-p635-telemetry/vmatrix/q8_5/db_markers.txt|e1d9f9e496ee3e17ba49305b5d7529cdee9ad5e035aeaa2f9a9e28b6b492ebc0
results/2026-11-10-p635-telemetry/vmatrix/q8_5/metrics.txt|f21871c3bf8aa07792d14714b139327ca187d549136d77c64d96a7fa8a05faec
results/2026-11-10-p635-telemetry/vmatrix/q8_5/posture.txt|d7d61a62193d4e28228df8ba3e2e1f15a838ec81d67113a98a42b1083bc4cc7c
results/2026-11-10-p635-telemetry/vmatrix/qf0/battery.txt|ca3257b2f2fa9735e639d2c02b3de7e32e1da1b108862a49312622ffc813298e
results/2026-11-10-p635-telemetry/vmatrix/qf0/boot.txt|222e5b31b5407b55ccf2b3452a18ca2fff0b38232abec6d5e7e0ebd7e7d3d2bd
results/2026-11-10-p635-telemetry/vmatrix/qf0/db_markers.txt|51980a2a34c63e79bd9782dfbc53ffe2efeb213ea518c96f724e35b44105d46f
results/2026-11-10-p635-telemetry/vmatrix/qf0/metrics.txt|949bd99e84b24583b1d5257917e0681e340cc68a3995c5ba5a4fad734d06d42b
results/2026-11-10-p635-telemetry/vmatrix/qf0/posture.txt|065e989fc30cc1b2364e7032ea3aad1faebcd9591491574fb845679171614926
results/2026-11-10-p635-telemetry/vmatrix/qf5/battery.txt|01efc18152743a98983d09c96f13d8cef8de34537d63a83955cc7f728c5f077b
results/2026-11-10-p635-telemetry/vmatrix/qf5/boot.txt|ed0b6c69f653dbdfb69d9b4cb821a55ad656f679669b0419f2069d72193094e5
results/2026-11-10-p635-telemetry/vmatrix/qf5/db_markers.txt|805462bb62602661ef78b7b3dbdaac8de8c711a4c9c85dc651c7341f149a15f4
results/2026-11-10-p635-telemetry/vmatrix/qf5/metrics.txt|0bf20629b19a3eeb1c148eacd7f80c6bd6be5fb0d66796518525633c3ce4621f
results/2026-11-10-p635-telemetry/vmatrix/qf5/posture.txt|c780b63e786100bc7763cb792f4f753ce17c7b0f4ce5bdaa335a59236f062126
results/2026-11-10-p636-legA/SHA256SUMS.redacted|c0843cc19b2c5cbff791af485bb006712aa7c88a243db27ae4c5ad74ffe489ec
results/2026-11-10-p637-reports/README.md|adbb592cad8622695691a6355b79218a831f3578eeb95186e3897bdac4243b97
results/2026-11-10-p637-reports/SHA256SUMS.b|ef5abaf35cf4c36ccb0cc1938d206f34d8a15de50d57e9379e02942e2ce36262
results/2026-11-10-p637-reports/SHA256SUMS.redacted|c3116e3a9a4767441e1cf3239787bf9f62cfe3416177dce1f83575201d5b3a22
results/2026-11-10-p637-reports/gf8/boot.txt|5aad216b8b20da2af4342610d079b477d668ff9779f54b782f6f7a0849f46af0
results/2026-11-10-p637-reports/gf8/faces.log|891b0a0b00769acb67ede86de2f81b3e95287af7afef49d51f7aa668c60c5cfe
results/2026-11-10-p637-reports/gf8/metrics.txt|87e86af616ed868291c06673b533c0d5bf77fed976bf83bcb01a02da9259f809
results/2026-11-10-p637-reports/gf8/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/gf8/posture.txt|35fe2171400199e8a0e4f9da1fc98403befb7bb7d116b0bb4d2a8cd412a7c85c
results/2026-11-10-p637-reports/gm4/boot.txt|2046aafe36d12a9b842facf1f268bc51013013c5aab5ec6f9f4624327308db11
results/2026-11-10-p637-reports/gm4/faces.log|738efd8186fd50f371c5d325deaf5194a309b61b95691eabf4adf2b41b037033
results/2026-11-10-p637-reports/gm4/metrics.txt|3dbbaddd4fc61b1574acfc5b1b3a1020c8fda68e04f9c25fa75f4533b1690040
results/2026-11-10-p637-reports/gm4/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/gm4/posture.txt|84a4119cbefca91e24d2c3414df793590b3b75c94e4c2b890d0e9300daec79e0
results/2026-11-10-p637-reports/gm8/boot.txt|4770a9b439ca267893abb09f3f591f95ea51a66433e3143416a4f24e958a51a1
results/2026-11-10-p637-reports/gm8/faces.log|f6ac8f54379bf1a5d5fcfeb6dcbc504bf6dba5eceaf1d35767750605965439ba
results/2026-11-10-p637-reports/gm8/metrics.txt|382e0c6de25e5bac15b1fdebf6494f022841c36433e4ec464e4d893165cd4032
results/2026-11-10-p637-reports/gm8/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/gm8/posture.txt|c7f5d94c2a4b1a5eab3de76978bfa2baa56396e610caa1c2c34808124efc4744
results/2026-11-10-p637-reports/kvauto/boot.txt|57ff5adae5f929abc9c791d7f4aa244f9d4667a9103f2104e92c097e6e616a24
results/2026-11-10-p637-reports/kvauto/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-10-p637-reports/kvauto131/boot.txt|3962a21a0e9b1544602198c509d8503fb65fc0399fe7e94c55aa4d54b8c80bfd
results/2026-11-10-p637-reports/kvauto131/faces.log|9a7b95b95796a1d7f4236c785e981b09d0db863480fc341d27da05339734a138
results/2026-11-10-p637-reports/kvauto131/metrics.txt|93a2a1fed05edb176dafa5738179e722755dc28a5dbeb07f033499b985fa4d0e
results/2026-11-10-p637-reports/kvauto131/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/kvauto131/p138_face_kvauto131_c32768_t0.0.json|83b4bbd01da294749fe17cb93fd40781b0550db5b654f7e29d344d5600425d12
results/2026-11-10-p637-reports/kvauto131/p138_face_kvauto131_c8192_t0.0.json|675575fc7af03eeb3d8e0d5b0701076512ae716b3d29b11ef36b2ddc08260566
results/2026-11-10-p637-reports/kvauto131/posture.txt|fee535fd54f6a055eb92d260511e426e9004646accc0dba62e97b168437b9b78
results/2026-11-10-p637-reports/kvauto131/serve.log|ae65a0769aa48074d3c55497efb5aeb2479e20892391e7c3a8025831b44384ab
results/2026-11-10-p637-reports/kve5m2/boot.txt|772282051c8c93f618f7316164f5f63e6269bed8eccafecd20e8b5cc337f7cc6
results/2026-11-10-p637-reports/kve5m2/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-10-p637-reports/kvfp8/boot.txt|d29b388f9e9658c4158a54cdb245120d3cb74dc2906771c65fe50e8ddadfbebe
results/2026-11-10-p637-reports/kvfp8/faces.log|5f323220c45d1d140029ff60685127faa6665482ff7534e2d3efd345eca4e68a
results/2026-11-10-p637-reports/kvfp8/metrics.txt|75c8c2b325117910a42ae4d7fcd7cb840bf94296e9900132b3815d1e6686239b
results/2026-11-10-p637-reports/kvfp8/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/kvfp8/posture.txt|e64de29fc7aa703a0d8bde15e3d6c53f6c0470c2efbf0ef6eacfc96f91c37e09
results/2026-11-10-p637-reports/p138_face.py|7129b81339b173bf8d29b829b1cbc9209d65960422e7216e540e2c044f36efad
results/2026-11-10-p637-reports/q40/boot.txt|50da9e5b7f5ef362da01a21962a258821b765c06b5b2844a211e92a1db1488b4
results/2026-11-10-p637-reports/q40/faces.log|20e8bac694e7f6f47f1e8a69dd2e27f4dc3bc42e555932372b7cc71c92e64d78
results/2026-11-10-p637-reports/q40/metrics.txt|9c4d0ab7e893bf9dca689197075de052f7fbe1e165c4b7f7315b7da35348a657
results/2026-11-10-p637-reports/q40/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/q40/posture.txt|71b2bee7722089fd2f845eba0f9fed9bdf1e6bb391a494e160f0b7d7972a3d62
results/2026-11-10-p637-reports/q43/boot.txt|6983e54253a1fdc5c6980499aa9bb64a200b4db1f889fb4777f5eac4932c65e9
results/2026-11-10-p637-reports/q43/faces.log|a194fcbcf3efa436e897db56839e9963fa3e0b2b586cf3979b76f2009fcf6cef
results/2026-11-10-p637-reports/q43/metrics.txt|2207ced3f2b0c8290709be2c51832fd112985fe0e591db73e40061abf97c2fd1
results/2026-11-10-p637-reports/q43/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/q43/posture.txt|c32b4932b8551844b42cac181de2cc338ad5e390080eb82cdfce3fe568a99cba
results/2026-11-10-p637-reports/q80/boot.txt|571c7633236c664cad8275069071cc9c941470163aceb521fd9cb56c037da0ff
results/2026-11-10-p637-reports/q80/faces.log|4a7f87115a0ae8e338251bcce8f7c6994ae063f2fa51fff2fbcb450b593f8fbe
results/2026-11-10-p637-reports/q80/metrics.txt|8eb6cceaf22ee49f6ae54183c416f273694ef09a890c9f2eccffca0855e29f04
results/2026-11-10-p637-reports/q80/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/q80/posture.txt|a966c117279c07d67d597b47e313a3142ce3cd7d99bd940ec808377c15f5c0e5
results/2026-11-10-p637-reports/q83/boot.txt|9d8edd685f3902d0819a96e9b627d529bf656a5d35d4fc0878c0bdbea966055c
results/2026-11-10-p637-reports/q83/faces.log|b5708dc4d34aea4e9828f5bbf14f02312dc65685f794cea24eebba7f714d25bb
results/2026-11-10-p637-reports/q83/metrics.txt|f49cc20a575fbe2af32edd2591b4dd4e7e8b4ac8e80b0400111f2114abb1db69
results/2026-11-10-p637-reports/q83/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/q83/posture.txt|54b19bc7f032956ecfef2038d1c68f348bd74d14c69b835a1c6a0f310309ac7e
results/2026-11-10-p637-reports/qf0/boot.txt|6f2ee1c886d8dee7e6365cc4f4bed81636a0aa711480798b7d1fb89901adb8fb
results/2026-11-10-p637-reports/qf0/faces.log|64f6f82c4237a5a0c7c559ca9909587186250bffee4233719d41c845554c0375
results/2026-11-10-p637-reports/qf0/metrics.txt|e5e8a4e193342a496c2e540730cdefe68c5938d2e4fe915f919b2fa93a6ef68f
results/2026-11-10-p637-reports/qf0/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/qf0/posture.txt|084845926ac1c5b3145010c32bb15c5b52801e6d8c9eeab9ca6531f06884fdfd
results/2026-11-10-p637-reports/qf3/boot.txt|d8a18c03299bb95af8a4372ff6332f2624177b28614e4291c152cbcdaa24a88f
results/2026-11-10-p637-reports/qf3/faces.log|4423152018452c4e4465cf62d60b659d98561798e26c671c07b9ae484d615db4
results/2026-11-10-p637-reports/qf3/metrics.txt|50c5de17752d011e6c8e27f63391fae3c488ccb05c214dcba6eab63e9d688745
results/2026-11-10-p637-reports/qf3/outcome.txt|88ccaf266c4b42563fccdb52ebcadde8228046f143368247faa35484ae7a6260
results/2026-11-10-p637-reports/qf3/posture.txt|4e31ef001aeacab0764231cf7097a7b019ea14f161040192740e3ac03324c1c9
results/2026-11-11-p637b-conc/README.md|ffb8c1c0bb8125339517a898ab07eaa5e890e5c406cd04802d3a996ef8db6f8e
results/2026-11-11-p637b-conc/SHA256SUMS.redacted|5ef439b7f5f71e3bdb8454414efad91915f5489eda35819a645b1d0e07e49129
results/2026-11-11-p637b-conc/gf8/boot.txt|f7688230b20b21ae5712d437afa8a2500dd69fdf47cb31cf19dbc6f55f10d506
results/2026-11-11-p637b-conc/gf8/conc.log|405247e1840e4d1f96fd8c8ebffe871bf3cdf406b8ca8304404aecca9ee418a6
results/2026-11-11-p637b-conc/gf8/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/gf8/posture.txt|9d32f55c13401ed6b5c5d9a8ef3613f1b11548dc8f57b9c9bedf8e624f0ee8f9
results/2026-11-11-p637b-conc/gkv_auto/boot.txt|e4691c3110a1926aebd6301677a21004bf1cba2d294ab72873f7cd5c3492c7b3
results/2026-11-11-p637b-conc/gkv_auto/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-11-p637b-conc/gkv_auto16/boot.txt|99c377e0daf4cea7ecbf3feab95ce388cc62e589c82fd7cf85b3ea8db17f5f4c
results/2026-11-11-p637b-conc/gkv_auto16/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-11-p637b-conc/gm4/boot.txt|2b81df4a4bce2f9722c7f75c1ff4cebab28a19f58ffbad81a803585fea79a848
results/2026-11-11-p637b-conc/gm4/conc.log|1ce0cabe231879a6e6bb3f0ba7f6105ec6f9947f789bff3c1f66ddeea478e328
results/2026-11-11-p637b-conc/gm4/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/gm4/posture.txt|fe03b3ce0bf092144afc0aad6a8f765d24016128067beaba1c936dab6aec1c47
results/2026-11-11-p637b-conc/gm8/boot.txt|f4e7fc74e573867864de507bec92dca4659b342198b8dcec7cf301a117bd7315
results/2026-11-11-p637b-conc/gm8/conc.log|f812723c265db6f62680cd86320005d3738d84ebcfe010955e0daa39ec708306
results/2026-11-11-p637b-conc/gm8/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/gm8/posture.txt|8e44f1f5c1925318d467ca1c3ac230191f4a764165b10e4b930494c558c4c113
results/2026-11-11-p637b-conc/p139_conc.py|79039a778e031396a3f46f20bc4fd233082ca25e2fd7c7d2d3223e8c9d7a17b8
results/2026-11-11-p637b-conc/q40/boot.txt|6aee6290a22158bd6d27f079f045eb9f8830049fc5d595a252052a47a143e1aa
results/2026-11-11-p637b-conc/q40/conc.log|0b5dc64177df273a7204ca39d696fbded5c266e1fe22966b662d01336ebc195d
results/2026-11-11-p637b-conc/q40/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/q40/posture.txt|776b7f98b39961459ee953a2b102cfbea864621f7c32ce4ced53ddd79b498656
results/2026-11-11-p637b-conc/q43/boot.txt|e16f0835e3c5968922788a3ce3552cda229bbc9feb18b3bafbc8fc53b440f464
results/2026-11-11-p637b-conc/q43/conc.log|6733ec8fcf6f8bae2ebec0eb2cef18b05e902d359ae2e5ffd9fe7a4556df6003
results/2026-11-11-p637b-conc/q43/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/q43/posture.txt|b5939eef5a74a4a9140511dbd5644d53df5d94de9bea9989c26e459fcecca06e
results/2026-11-11-p637b-conc/q80/boot.txt|b7a31140f32c3b4a595966059b17bde2ae0c3ec31c6f048cdc9ebede7cf8a729
results/2026-11-11-p637b-conc/q80/conc.log|79be67e204eecb89948feaf4aad93969f3654cd8f50625d8ed05891f3a42165b
results/2026-11-11-p637b-conc/q80/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/q80/posture.txt|0c36b160de793880104b80ce816b10818782c7ff9df6c063be4f519c1563c755
results/2026-11-11-p637b-conc/q83/boot.txt|f630ea9c51cdf835d7252218e7e921ac94565d2fed8e416a27bb4c374f05e176
results/2026-11-11-p637b-conc/q83/conc.log|fee5a9c06693d7344f8f660d9be584605149def64cf269dfe3e2ba54d693d76a
results/2026-11-11-p637b-conc/q83/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/q83/posture.txt|9e09d2ca1d4195a818d6d641b308836cde41e84fb8bb4a6c4baf4cab8def554e
results/2026-11-11-p637b-conc/qf0/boot.txt|12471b02bc6536a004ead0c259cfb30933787a607e63fe40cd8d27e262cccdce
results/2026-11-11-p637b-conc/qf0/conc.log|2f461ae38e1acc5a8c5323945753f240dd871ca7d223a38ed9b78b9b68e1f24b
results/2026-11-11-p637b-conc/qf0/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/qf0/posture.txt|c6f4d9e19141bf38a97c6f258bf83c1e5ce5c422ad471e916d23befb5aab8e3a
results/2026-11-11-p637b-conc/qf3/boot.txt|d640e33c6212e46de51eb6ee9fb27dd42f9f5658db3ea7d56d803d9a4c7f3de8
results/2026-11-11-p637b-conc/qf3/conc.log|425f4ff35a964df0eac86b91a3c4ccf646c32eec36acd932dc7949b559d9a8a7
results/2026-11-11-p637b-conc/qf3/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/qf3/posture.txt|cb4df0d1b026bbd2f0c5e68502bb4edc1764677fb4666b86094f249dcb67ddfa
results/2026-11-11-p637b-conc/tq_3bit/boot.txt|4bedc2d8f23134fc6b59e2688fadb1595f2a8bdff68790ae8f55c66afb30b8c2
results/2026-11-11-p637b-conc/tq_3bit/conc.log|aafc847d0f96732f4fa11d58b9f8cd35a00e78b6f2045fac9a77e956480edd7b
results/2026-11-11-p637b-conc/tq_3bit/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/tq_3bit/posture.txt|4414ccc9f85c82b7860b60b17b84f88a017babbe1e55af70dca26308472211d8
results/2026-11-11-p637b-conc/tq_4bit/boot.txt|e9de68f1f1f2baf78a2621c8798690f86eb85967cf38862ea97501880b20f500
results/2026-11-11-p637b-conc/tq_4bit/conc.log|61bcc9fd707d1902ac35921fb904425abf5588a90d1783201c863d9f9b23cbad
results/2026-11-11-p637b-conc/tq_4bit/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/tq_4bit/posture.txt|c8cdbf066b058506e7510eed542eaa755b458965439f0ae07a1f5d3dde5205b1
results/2026-11-11-p637b-conc/tq_k3v4/boot.txt|80c87adb14063587a71639a6c76ab80012030a402b701aed8cc9972d289f61ef
results/2026-11-11-p637b-conc/tq_k3v4/conc.log|44ed2488d9fb0a731b77d9db40b31477cb25aaf66f43d2eb88cbcac176dbba0a
results/2026-11-11-p637b-conc/tq_k3v4/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/tq_k3v4/posture.txt|069f3f362c6d901fdd2856f76e002d1d2c85a7fc470c668176be9deda24da2e3
results/2026-11-11-p637b-conc/tq_k8v4/boot.txt|18383513ee8fa24de9a9e1bd06df6e602a242e49afe3e58c47bbb29bf0e4382a
results/2026-11-11-p637b-conc/tq_k8v4/conc.log|ca503e20cccd2f46be2a80cabd7f2b8618c1114ded27dee44b017eba27f8d563
results/2026-11-11-p637b-conc/tq_k8v4/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-p637b-conc/tq_k8v4/posture.txt|d877069d86ba67b8b8b8ce2b0f489b204ea1a49b4e3a592b3714418a5732153c
results/2026-11-11-p647-r148-mxkv-admission/VLLM-ARC-MASTER-PLAN.md|6ab402820befad5bed778355e088d6a1a2ecd1f5a69b93c5c56874bb2df03c19
results/2026-11-11-r140-gemma128k/README.md|52797d4a59c508d1e2f14e3f61e52e51455efaba81eba6c25f0d83c12b8f2cee
results/2026-11-11-r140-gemma128k/SHA256SUMS.r140c|b46f50cd2bd8bf23b75b1238995337c525ef00dba0e81b9b77ffb435cd9ba2bb
results/2026-11-11-r140-gemma128k/SHA256SUMS.redacted|e1248c57a8aed1406ff465b5f96134f1f4c7feb3654234a3acbc54cf1ef921f0
results/2026-11-11-r140-gemma128k/gm4x/boot.txt|da04a678a929aa06c86d4643aead051c308fec31ccb26ff9bf92c14959464c8b
results/2026-11-11-r140-gemma128k/gm4x/boot_r140c.txt|a569abf5865204492247e257d2e220ebb059d20dfd5db77eb53e72bccd2c1684
results/2026-11-11-r140-gemma128k/gm4x/outcome.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-r140-gemma128k/gm4x/outcome_r140c.txt|cc722fe867564367fdf78c895a5dbf36d9e4fd1c118eca4c7f707935949e80bc
results/2026-11-11-r140-gemma128k/gm4x/p140_probe_gm4x_probe_b130300.json|95d943728d2bbc4bb9895e59fc77ff4fba295602a2c334cb0486bdbfcd240678
results/2026-11-11-r140-gemma128k/gm4x/p140_probe_gm4x_probe_b131000.json|ea90084687337c2e9dc01256b3113057fa1ec0bb9c2403ac273be9dedfa1e8fa
results/2026-11-11-r140-gemma128k/gm4x/posture.txt|00570e9ee18e97f6dc66f139de9cc89a112a1f674c7cc01c425deca3be8dd26b
results/2026-11-11-r140-gemma128k/gm4x/posture_r140c.txt|fc05e1858418fee8a70725ccdcbac7e392fd41db541691175787e5f703f6f2f9
results/2026-11-11-r140-gemma128k/gm8x/boot.txt|46663d024e27f22bfa087e85361c4d9a5c1b0f063a9948fc4ba175467170894b
results/2026-11-11-r140-gemma128k/gm8x/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-11-r140-gemma128k/p139_conc.py|79039a778e031396a3f46f20bc4fd233082ca25e2fd7c7d2d3223e8c9d7a17b8
results/2026-11-12-p647-cert24-gate/VERDICT.md|58fbcd8d58f1d1472cd8d6d4cd15d4cecbd59eaf4bcd433b912dd718a3dff9b4
results/2026-11-14-p647-s1-acceptknee/ANALYSIS.md|cade2f0ebb65f179671192e32687a162b173dcd0890189170a4a9a4c7565cf28
results/2026-11-14-p647-s1-acceptknee/INTERFERENCE-TIMELINE.md|7cc62bf2b6b4796e424fb9b30a2ed648e2f21b7d5e19d062155a4d9c38c24a93
results/2026-11-14-p647-s1-acceptknee/acceptA23/m4q/conc.log|a0c3059a2fc343ee8a4f6a593b503336427b7e0ccb364c2ead8104007215c53a
results/2026-11-14-p647-s1-acceptknee/acceptA23/m8q/conc.log|a0c3059a2fc343ee8a4f6a593b503336427b7e0ccb364c2ead8104007215c53a
results/2026-11-14-p647-s1-acceptknee/acceptA23/mkq/conc.log|a0c3059a2fc343ee8a4f6a593b503336427b7e0ccb364c2ead8104007215c53a
results/2026-11-14-p647-s1-acceptknee/acceptA23/mkq/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-14-p647-s1-acceptknee/acceptA23/mkq_interfered/conc.log|4613b769b997d0023989dc8fd2109fc0391a35b0d1216554a828673841ec0cba
results/2026-11-14-p647-s1-acceptknee/chain-logs/r185b.log|7bb63e36ebb97fc2e865f971e4b0251c6478e95fdd215b81b14e291ac11754ec
results/2026-11-14-p647-s1-acceptknee/chain-logs/r186.log|13570ed5755c8d38edf0f9ae1bf103a4e5e28d30d50e181b54511e05b6dc2120
results/2026-11-14-p647-s1-acceptknee/chain-logs/r190_quietwait.log|e8a22a16b1bc6208a173595e5ade10cb1f71bc4ac95d5443f2d3512003e053ef
results/2026-11-14-p647-s1-acceptknee/ctrlA24/ctrlq/conc.log|a0c3059a2fc343ee8a4f6a593b503336427b7e0ccb364c2ead8104007215c53a
results/2026-11-14-p647-s1-acceptknee/deqv2A26/deqv2_run1_nanartifact.txt|1d6b8c3c40c9c13cfd4230349785fdca3c31004a2e5bf81792030988cdea6e3a
results/2026-11-18-p647-t1-attribution/ANALYSIS.md|69756111a1247028098df3e60c655225113b16e107a32ea96bd5741de6c38010
results/2026-11-18-p647-t1-attribution/t1A26/kbench_diag/bench_kernel.txt|b7580867ee3b48e48b42cccf11934c2f01e5c3abb10705b501a452e10f549380
results/2026-11-19-p647-cert25zc-battery/VERDICT.md|2c60115ec329ca4b206faa1b11a5922591b76deb30e1e81a67a8d8e5bf5ba463
results/2026-11-19-p647-cert25zc-battery/verdict_recompute.out|47380575e9aba92a1d9928a99b5cde83aab335fd6b3cb409dcf92c54ef6bb839
results/2026-11-19-p647-cert25zc-battery/verdict_recompute.sh|0c3a7ccfc98911ca84d5abe2fc2487bcea07e1076dc2dd9954a9530a3565a1a1
results/2026-11-20-p647-arc7-r203b-permuted-vframe/r203b_faces_summary.txt|762e9d44508020258cc13768cb46a405eb49ad67475d1f91e878c4abff695dbc
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/fail1/EVIDENCE.md|317047a8a6f074d3acd4d0587b60e1cdc7120daac90690919a81e48723945ac8
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/fail2/EVIDENCE.md|48346ebcafd2b44b298d1823037dc430e3e6126d26922be54e78027980323571
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/boot.txt|7c9afe17777594b2d94b6b0840e8a444ba3b97b87c46c01ad78a3c1889a43102
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c1024_n1/metrics_after.txt|dfd4300dd89e3bc0f17d5792e4aebe99dcc9be07bb1147aa9f6040dea53ce2f6
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c1024_n1/metrics_before.txt|39931ce7bce7e6f45c34e362481d71e2e5dbbb7a572c205fa46158f1bccb2a49
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c16384_n1/metrics_after.txt|53346937f0c3d98973a8c2af1139f8e346841774d2324e2f91e8d158913c274f
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c16384_n1/metrics_before.txt|f6c49561f918e6d8958345aec2abbf6e57b70700cfb4f20f9d1a6c61430c1fd5
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c16384_n8/metrics_after.txt|9b5f11e60041ee5dedf328198ff6a5767d8dbc02353f0aeb0add6b8536fc1633
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c16384_n8/metrics_before.txt|385e25a4d94a78ff80312c5ec823126340dcff41c2660ed4cfc235cc58c4c329
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c32768_n1/metrics_after.txt|29c1a30d449d8ca4b84d426e8df9eb7dfb5dd4307be001efd985b606211a8f5e
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c32768_n1/metrics_before.txt|51a9575ded4049ecd4726a5d5755a67e8dd5a3e06242af026bf370d0064fddf9
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c32768_n8/metrics_after.txt|ed31f1b18491375fb9ddc6fd5cde77e4088d00c9205911214de23e1ee9acf9d8
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c32768_n8/metrics_before.txt|c01ece09019173e937f515f755e8ff33b8d1b9b54ef9fe1f5598c5f4b5293b66
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c4096_n1/metrics_after.txt|789e3ffc8bdff3ef68dbefcbed06dbf16c9a2b101f9571dd01575d3b0e18e92f
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c4096_n1/metrics_before.txt|0fc2aaff2d79498df4ec8eb32fd2222364b7fcb688952df60f7649452de71363
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c4096_n8/metrics_after.txt|7075d9bb95a11239b357f3acbd8675c0d4d8e9b69b76c91056ab2572f359352b
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c4096_n8/metrics_before.txt|7d8475fc240e0871f0f1ad0b51d53d78ad66b358eb39fee74b1bf6e519ccd879
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c8192_n1/metrics_after.txt|e9713b7c7edb382b9eead784fbcfdc7e6358ebece296a1cf84351376795e202d
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c8192_n1/metrics_before.txt|238b6361d7780e56db92d9d14341544b16fd4cd1f0dea80791a4792aada0ab9a
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c8192_n8/metrics_after.txt|0f35aebbafb9e334a4439629e9ddb49ecb857d93870d088d99949a38d98badb2
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/c8192_n8/metrics_before.txt|f0e5ad82ff75e3cc0851cb020623a92846122fbd289d6f99ff85722b1623e0fd
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/decoder.txt|85e3db5c27a0f1d39a5a44e6a1e1b5f82d44be2ff8ed596c740de78e2c03390c
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/dispatch.txt|1d51a97bf39becb2400204f1f58098206a641bb6f6ba06d82a63c80493ae23c5
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/erraudit.txt|bd0be98380f7324f22ca949df80f0ae58415c7c61ead4308d9189dbba658c533
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/markers.txt|37b74d154fbb6bcb6546a9f5c1ef7eafd888b506c2ad2655d2659daa55c4fd2f
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m4qa/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/boot.txt|b0ceed4ae2486ba70693c46ea947eff0325b9172ad0cd7947d9b85e6bb5243ac
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c1024_n1/metrics_after.txt|479d705e4818ad77b0229b8af2c639096087af997711e13db27815ed0d0dc7f8
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c1024_n1/metrics_before.txt|9ac910c1aa4378e534a9af28de769410cd6b585a2b85e5f40a8042085de5e6a5
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c16384_n1/metrics_after.txt|ecfd502e395ba9f36ec40eaec129f8a2d7932bbde960f9f999fb50c5f8c501fd
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c16384_n1/metrics_before.txt|eef5497be1a931f3e14c045f2e293285fdc7da9b1f933501fec6f5883e5f0dc8
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c16384_n8/metrics_after.txt|094ce3b8cf8b5910fccf942081f5e222e4406b153333cfce365bba9573c5cd79
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c16384_n8/metrics_before.txt|885c4b753dce3235cb4dd8986dc3f964ca91478bd1b58a5750132aebd7cf8678
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c32768_n1/metrics_after.txt|98edaf8c27332f1c050401846d5d54c2c6a230801fe134020bbc51a741539f20
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c32768_n1/metrics_before.txt|d637889e0a86ebb6d0291329ad3c62f41d617c9225f6ef3de5b969af4439b1a9
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c32768_n8/metrics_after.txt|60f58c51948160dc5128dcf17b570675290f0c5209e6753c34b66ffa9029649d
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c32768_n8/metrics_before.txt|b488959d2d592489cbaa82d82397ce16214a16dea3d4027f27f72de7c7f8162c
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c4096_n1/metrics_after.txt|c406a5bb110977cec0b3ac3fdf46701d204d0a47043b471e467915e7fd740eb9
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c4096_n1/metrics_before.txt|ea61dbfb9b56ac9d6a23858ec665d8210b4fb52434df309e6544e89edc5e2333
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c4096_n8/metrics_after.txt|def931ebea9bdd6572a3122e0388baa9df1d0e1b44b87394a909618c1e5c11ec
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c4096_n8/metrics_before.txt|80fff4f24341f7f4139a6be615f8896da6f886141739d5df25d0154d9ff943d5
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c8192_n1/metrics_after.txt|bbd2b7a0b005583fcc3e1d1b36fa018075b02e97a4329ab424c9e5feef9ceadf
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c8192_n1/metrics_before.txt|4a9aebc511d547c76042e0e4e60814572a15a14329f9ac563860756e855e3033
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c8192_n8/metrics_after.txt|1f51c3945eb716bb046d61354d286ae91df8fd21496eadf6f1498b4899f62c94
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/c8192_n8/metrics_before.txt|89b7c7ba47b629d91ec78d639ad51614306828d2aaa153209dba42e5ee9e7339
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/decoder.txt|93c9c6595c43dfa0dcd54bb2b0ffe19d58ed3c372eca2291fd99d79a6265e024
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/dispatch.txt|1444f2bdca6b5b30c0f9e437473b1b30f34b6dae3bf10ce2f4234ae8dfed0e97
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/erraudit.txt|bd0be98380f7324f22ca949df80f0ae58415c7c61ead4308d9189dbba658c533
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/markers.txt|2c8f4d606e9a61fd625b14b8db139e73b1c1ca6b996a0710b68ac2680f9a0d10
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/m8qa/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/boot.txt|64a5d1208b9c86fcb10f31d88c91a180f04d7516d0b02f95ba9bc0a86ed32e79
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c1024_n1/metrics_after.txt|537cd9f9665ff5cb9d4789828006ac334b828ee87d9e8b2f94ce4fba1c28df10
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c1024_n1/metrics_before.txt|cfee85380f6f1f72ecc9ee8f481e711a319226d7503fb4732427fb6ac9ecd981
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c16384_n1/metrics_after.txt|b317c7c481fd6b048166cdff81be691ecb691fefba38f3d2533398a9df5a1e4b
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c16384_n1/metrics_before.txt|b97f5c6b1f8970ffd674665574d82c35186e02f52fb69de95774750b25d5b3f7
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c16384_n8/metrics_after.txt|7f129edd927108c7e7c07f463697c24017bb9c157ae8a2c911f554197f32df65
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c16384_n8/metrics_before.txt|0b2e4e7017b3c730b6692896220a9768b66e55a189df9748441467c4e2d17393
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c32768_n1/metrics_after.txt|3e85c28c5afd438f7266a007b273388b1a543a82cb02e75e64298f4cea9882c6
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c32768_n1/metrics_before.txt|53edda556336c22cb5c153dbf746e2281ecb7bd933e01ac220998514e7f72909
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c32768_n8/metrics_after.txt|931883e6e55126d36233080b585dc0b2847d01c0cbe7ef8406e1617f04c7ec5a
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c32768_n8/metrics_before.txt|93d621c2c0ab3f42746763f0685ffdbfd1492c3994ada62b70aef5a73a9adbed
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c4096_n1/metrics_after.txt|19d24240971cb434b55b03b3401eb348f6bca60a971b6fc90863ec1a2e71abe0
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c4096_n1/metrics_before.txt|7dab0b5e5ccb9ca6693a1ad4dc5e3abf2e0151c2d4b7946f664a3368fbc40c78
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c4096_n8/metrics_after.txt|2c72bb8342222ba894a5029ecbd340eb4734ed7286fc08cf8d2f7900b1bf5c26
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c4096_n8/metrics_before.txt|ab28526cd9f01e9d95dc7ba50f1d8b7cfa24e1c94068e0dc815c79b27585fd27
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c8192_n1/metrics_after.txt|e2b33d23f65f0f8fe86b24ebebc36dad107d516d8a56e23304badd378d5d42d0
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c8192_n1/metrics_before.txt|a7efc9ee4359ba22de919909a5ccaa07d6125c3552e3de8c9461fa534049b6be
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c8192_n8/metrics_after.txt|645ddf38984893d62461c7ad914f5a979d9e2a38a8577b59d552fa4b8f26881d
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/c8192_n8/metrics_before.txt|ef5470d18fd6608dc8fc665c00f3354eaffb7c8d6efdb89e3968a5ba6717eb2b
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/decoder.txt|772dea3a08ac9971999a9138d00ca65e0329e771bb4678d6b1db0ffca028ddba
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/dispatch.txt|4832ad17dcbac27360cffd01561685154d24bcfbf18f26d73361e248e14fa5f4
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/erraudit.txt|bd0be98380f7324f22ca949df80f0ae58415c7c61ead4308d9189dbba658c533
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/markers.txt|359b91f90c63ad06e40893bbaf0fd29137257c90838e486cb5375f35808df732
results/2026-11-21-p647-arc7-r212a-dispatch-e2e/launch4/mkqa/outcome.txt|7af720d2987c1a4eb2c745d909026edc2778cfd85d4f80b523beecc9d7d9b28d
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/boot.txt|d5dfa5d5b6014b6c423b4be490d264917957758f2cba4cb4c6f5b9d9cf609362
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/c16384_n1/metrics_after.txt|b9bf64f608d6fd2a5663324771e0aeab9a71ae7c8190ff9be219dfefba85b461
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/c16384_n1/metrics_before.txt|5a143435e5e75bf21f7a145a28e09b6fefba17fc4fe332e9eae508bfa04e83fd
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/c16384_n8/metrics_after.txt|640c5abc4e5595b0ec4d244a9386df8db2917bebd0f4f89129c7751bacac5239
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/c16384_n8/metrics_before.txt|5de1001e9e131683a1cf53b2694b2086c557066588b7143b703e29fca0c97096
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/c32768_n1/metrics_after.txt|2208f5dc0be7b06695bb577d9ab5f63f17c737003de6a5f935db42adbcd2fdd3
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/c32768_n1/metrics_before.txt|d1be30c9e5a36cd44e408de80f5bb8ea8efe6cba996f89992b856111db46f9aa
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/decoder.txt|938018d09f03192b632863ea07d3ff1b23fb1e776078c76c60b0b91ab9064fb3
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/dispatch.txt|980eb439fbb47ea4944d4145b2d32875bffa668ec02ea621535eea037e48b541
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/erraudit.txt|bd0be98380f7324f22ca949df80f0ae58415c7c61ead4308d9189dbba658c533
results/2026-11-21-p647-arc7-r212b-lane-isolator/A_triton/telemetry.txt|e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/boot.txt|965df82a9a8b2791d7b2e3cfa78510d90e24bf885142ef7180b527f599545599
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/c16384_n1/metrics_after.txt|b41da5dccf076152e1a3fb70791b36cf0c6bfb23b4e1e163b20b22db8495f7f1
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/c16384_n1/metrics_before.txt|0b2ed5abab54e386c27515fddd4be47dc85909568a2dfe2f3ef415683bf91659
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/c16384_n8/metrics_after.txt|6f36e664733113dfd54edeb49a70f49bd74d6c8ff565a8274dac84ded4a53694
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/c16384_n8/metrics_before.txt|8c0934e509088e59e35eb064cd0917868c383239a1fbbd445523018d9f1be85c
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/c32768_n1/metrics_after.txt|90e4104545810d75e39344c6c7adad31a323db974a12f95ebb78f27966eedb84
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/c32768_n1/metrics_before.txt|44042cd292be3d03514b73844a9590ef35ed43e14433c1b3b1f982b8eae08045
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/decoder.txt|3f1b8c363b9bbcb4de0d7b6441f455d1fe0e5e5088b99f139efd63189216a14b
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/dispatch.txt|727c1369c24422c83604ea9e12664cd21b58bb8de2be00dc510b1c3280522760
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/erraudit.txt|bd0be98380f7324f22ca949df80f0ae58415c7c61ead4308d9189dbba658c533
results/2026-11-21-p647-arc7-r212b-lane-isolator/B_native/telemetry.txt|6288c792a469cb155db8062cd0c3fec558d4bf55fbeac0ef932b336d9fe75cd7
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/boot.txt|7b15d148003417cd62f7e88e05f8a6c7221aeae8eb2c304b7ee77043a2a5c954
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/c16384_n1/metrics_after.txt|5e36e5401969c8cbbf7b0ef865dbbe078d3dc13ca7ec81e2dbf61c740722295c
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/c16384_n1/metrics_before.txt|d3dcf1d0c9ce947cfdf127e7a6e9db8b8dfe85a8eb167b868982b9f603228b8a
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/c16384_n8/metrics_after.txt|68616102856523d9cfb6aaea25df26e5004ff932ade458a80b81d16e1bb5ac0f
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/c16384_n8/metrics_before.txt|6058fcc81edee3135d57f953804963dcc5e371a30240fac7c93a7d8f9886ce0b
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/c32768_n1/metrics_after.txt|1b6e0589ebe861a5f70dfe102b327014851357cc8fa3771aa6144de522191173
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/c32768_n1/metrics_before.txt|45e6f4f20aaa7823f29159acf32b513a86bb7a7e11c0299b8c8388117adce0f4
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/decoder.txt|8b2bc3e5ecffeeba6a0c225d743a443252e7eaf4561ef7947368bc521d85aed6
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/dispatch.txt|e6cce85f818b6eb7ae61f034811d0e8e3790869bd2af56d4928096136f498545
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/erraudit.txt|bd0be98380f7324f22ca949df80f0ae58415c7c61ead4308d9189dbba658c533
results/2026-11-21-p647-arc7-r212b-lane-isolator/r212c_falsified/B_native/telemetry.txt|f223b2a9fa616719906ddc9aa592ba0568514a250e7ddceb45259051a17529b0
results/2026-11-21-p647-arc7-r212d-knob-neutrality/VERDICT.md|16e33582c119e817622b8b21fc095583dd76ecac9dbe1f7c09a6c52edd0b5515
results/2026-11-21-p647-arc7-r212e-insitu-trace/VERDICT.md|75f9b0de55a4ed1fd34bce4aac9b173981c7c4b4a6d2fe9a887430bbd61996b4
results/2026-11-21-p647-arc7-r212f-mseq-ladder/VERDICT.md|374dfff31d863750cbed6e1cd6e7c346a949c50ab9b3c6bdb6665d6efcdeca46
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c16384_n1/metrics_after.txt|86dc33bbe546cda1674a06c68eeb97c1ad5c8fca6c2f65245574118f83930f97
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c16384_n1/metrics_before.txt|32de28bcbfef4895b66e5da20b192fe396924f8aafa5bdfb8ed22bc04ed9c602
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c16384_n1/serve_snapshot.log|73cd53963538eb02373749c413449b9d803120edc963a6766b20620201bca856
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c16384_n8/metrics_after.txt|4b5bc52145125a23e61cf65b4eff521e4431d4e3159c116ada257c74f8b7b8bd
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c16384_n8/metrics_before.txt|feb827ac6b4536d9666193f9344ae35d92484cd5b336abedac947db79d1bd21f
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c16384_n8/serve_snapshot.log|018896739570fe9a252125998efa0d2bdb85f400feb871072823569906d73a7d
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c32768_n1/metrics_after.txt|ed2932842dcf677c58c7d9e142106ce69765b69deee01bfb584c90602aa49dc1
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c32768_n1/metrics_before.txt|aa13408baa9ba301c03a39a945a4cdba0bb936a0d9effcdee5e6b2ca818b2130
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/c32768_n1/serve_snapshot.log|522005435da3fd995c69ae8788506dd28a31a7d06119ca14cc2efc1de4e862d7
results/2026-11-21-p647-arc7-r212g-fix-e2e/B_native_fixed/serve.log|28708fb20550bee177530fce41c3f77050cd736910a0c4a21ec074da7ce6cfa2
results/2026-11-21-p647-arc7-r212g-fix-e2e/VERDICT.md|fdf7df176996e189aac6b26a159b75be377ceba35934ee21d75c9558fc4482c4
results/2026-11-21-p647-arc7-r212h-formats-e2e/VERDICT.md|20f4ccf7224b2e48a9b8c0397d06ce0b746af30482d4aea393018cc83d4d4238
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c16384_n1/metrics_after.txt|c802c15f615172752f64edb90423c6c625b81840a89d0d5404d2baa589410ec4
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c16384_n1/metrics_before.txt|a471d07935bea7d92e61c7c25d9921f90c4a1fbb28e5a1b8cc0e3db02a2a300d
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c16384_n1/serve_snapshot.log|f35157566695c79eb1224d3dc81037109baffc3092ecc09a849338612ef701a5
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c32768_n1/metrics_after.txt|a4e9e3993ce47ebef8a5dd1263aa9148afe3730ba980d7832d4c8e1756f05778
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c32768_n1/metrics_before.txt|5da83e0bfbcc7794a47b0f286450942001b41956a978938e9a39f19255c52efe
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c32768_n1/serve_snapshot.log|66e3c8e9a18eec515aab135945698a77b7c61039fc1451cdb671add266fd828a
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c8192_n1/metrics_after.txt|72d99d1087dcc5fd3f356bce296e65accc4eca1ce9352dca002956bd03f3505c
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c8192_n1/metrics_before.txt|b0198a48494e2760e4f57bfbc09c95259b486df18608609971cc5efae6130d65
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/c8192_n1/serve_snapshot.log|02698504eea55663b002fd2c5a653e221b975e42ec6da8494bd214b74b4f037a
results/2026-11-21-p647-arc7-r212h-formats-e2e/m8qa/serve.log|8bd5bd2edc99bd209dbf1c44386e300f95e899be965e7fb1050e660a0a8700ca
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c16384_n1/metrics_after.txt|04db99e55e4cf87efbfcfccb160060558079a4e9d747c290489e57155972300a
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c16384_n1/metrics_before.txt|d25da05f53f1c83d10d645a2c3c12c7d8f6a9c55e6422ffee9230b36dd907e2c
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c16384_n1/serve_snapshot.log|6306ceb8ed0958d480bd301b1834df79b36d3e0bda7f54fb820ff00b3d648810
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c32768_n1/metrics_after.txt|04e89908d8d88dfbe9ff38c41a550661b3b15d42c7c3362032862b75f7ba4670
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c32768_n1/metrics_before.txt|e54acaf456cfbcc0c72f35b89eb7ddf851078bb94f2366e3410c1c6307ffe0ab
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c32768_n1/serve_snapshot.log|3014b64c0f2811e03d65d5026e3696e92ebcf9a56a31fd140172d3767fe1be93
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c8192_n1/metrics_after.txt|8da79ee9c73861ac0ea9bf396901ec4fa247b0c36f8bb1151500c3bbff9b85f6
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c8192_n1/metrics_before.txt|ad51ba5c417d740d7214298c582ecb7ce2cce75c0a706497565ce45817d55675
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/c8192_n1/serve_snapshot.log|18b46ff119c8164a528c7654eb81256c8e0454bf946312956d3af458dfcbf7e3
results/2026-11-21-p647-arc7-r212h-formats-e2e/mkqa/serve.log|0e1f91a3cbf261a869d75c4287d4b180883934df67464eb2abc5c94d76600d28
results/2026-11-22-p647-cert26-battery/VERDICT.md|b1200f49250975d600f70ef7b9eb5d4a1c41f46e6670484a1a73e7f489e10808
results/2026-11-23-p647-r229-format-replay/VERDICT.md|a3042844124e5b74fba57e88b96d36af60725ba761a2c77379539e395366f7a2
results/2026-11-24-p647-r239-record-lanes/VERDICT.md|17d7bb6d4ba48afdbdba12b02b5e38067f39ebc2e70e86547f1cac2b22a2a680
results/2026-11-24-p647-r239-record-lanes/reval_agg8.py|1528d71fdd460ec82221bcff548e262a9f48a12ba102d543f55a78e5089cf2ba
results/2026-11-24-p647-r240-reports/VERDICT.md|b14309b8628159b3ca333d9a1190362c49ec5be145118b651c04df06ce49276c
results/2026-11-24-p647-r240b-conc/VERDICT.md|57d6607a6db2505a13f159438d254b60a2272f7d7ae95c901dccc56eaaa46f6f
results/2026-11-24-p647-r240c-gemma128k/VERDICT.md|9b241fd28983b4488903d79e0d00133f2636ef6b367371d1fb8312bca1871398
results/2026-11-25-p647-r241-mxkv-lmcfree/VERDICT.md|2e31b994a852964235bb932dc860f083ee967360e64774929bd6be2ad13caf43
results/2026-11-26-p647-cert29-gate/VERDICT.md|3e98bbce7852750b0dc50a41da0187d4d19631e7c86e4f68fb6ed9cdcdc737dc
results/2026-11-26-p647-pd-lmc-mx-boot-gate/VERDICT.md|ffaf30967f0a8177269aaf060e66c2cdebd601ad9716ff49defde7ed356cc810
results/2026-11-26-p647-ph2-r249-lmc-mx-interop/SHA256SUMS.rig|692caa0376663a8dd1c97ac929ba1fbb9f7c528a3e7c356dc6d44f46f027fb6d
results/2026-11-26-p647-r245-page128/e2e/VERDICT.md|e21d206120a77f7eba759fd82ed6a818a77709c574b73fff443eb2d4d07783af
results/2026-11-26-p647-r247-mx-surface/VERDICT.md|88f10d7f1a772b1f45af693c5a2ab8a90e9816bc5ebe9b8b678a9ee881f9ac19
results/2026-11-27-p647-cert29-gate-r264/SHA256SUMS.rig|b2c997b8094726324f89bc50fbc19b2b4868bf457be7a60f82fb2d35a8c84980
results/2026-11-27-p647-cert29-gate-r264/VERDICT.md|47e2aad9160a45dd797079983d122de9f3747596e1b6ccb8cbc7f394224b4110
results/2026-11-27-p647-r256-devicelost-repro/VERDICT.md|c7bdeb31b3efb1eb92f3715d3c4951c61d405a7ccc9c660fa480f46dcf85a85e
results/2026-11-27-p647-r257-faithful-replay/VERDICT.md|a2e233e0806d7b8876212bb515c4552cb73e91628d3e06727041ac1c5ba1d113
results/2026-11-27-p647-r258b-frag-replay/VERDICT.md|5f6365f09ff7487191d9c9e9938364faf8929f59ff7fbb2b871b678e605753cb
results/2026-11-27-p647-r259-eager-suite/VERDICT.md|2623d8f6325da3128c8f19f74c3f62df26e9eab3aee5a55d208f96c95a450bee
results/2026-11-27-p647-r260-face-bisect/VERDICT.md|96c922ef6058d4becfeed08fa021a331d101e042c4559c1db85ed8f3e2c8a0e0
results/2026-11-27-p647-r261-realwalk-replay/VERDICT.md|06e560408432780cf6ccbd608d821b07a97a3e4122fd50ff60f4d32c3272d6f0
results/2026-11-27-p647-r262-expandview-ab/VERDICT.md|e1fe13d9acc8f6f7df8afbb1a3bd4d57618acf77df3cca0ad8b9f53937c8292a
results/2026-11-27-p647-r263-cert29-rebuild/VERDICT.md|020aecb9f73a6c6ad77b6fb60a16de998f021b52e938a152c951ddac9d885061
results/2026-11-28-p647-cert30-gate-r271/SHA256SUMS.leg|1fbb70236948e8ad2b3fab853ada169c35cec88c89c9f94c9e71434bb0e2ccea
results/2026-11-28-p647-cert30-gate-r271/SHA256SUMS.rig|87d3fb7ee15ba8406155636550c322ad1019d778675e2a0ef75b1233c166ad03
results/2026-11-28-p647-cert30-gate-r271/VERDICT.md|e4a0d2c23becc8d7a9b34b0494ac66a9501465620ff4e5440b3b5b3aef8c9068
results/2026-11-28-p647-r266-gemma-analysis/SHA256SUMS.rig|7024266261c1845a8495295aee73bc94b02eda6dc98d7adeab14fc02a24ef950
results/2026-11-28-p647-r266-gemma-analysis/VERDICT.md|b50d5a55962d34ba86c4aa458ce263f023420671bed2872a406e6689c4a93f84
results/2026-11-28-p647-r266-gemma-analysis/VLLM-ARC-MASTER-PLAN.md|b5e6e66540026cc42cd1b815f1451100200455263e17350f49be98bec378b383
results/2026-11-28-p647-r266-gemma-analysis/facts.md|ddf5ba00ebf74ea2e67f1190b6e946ba17cedfb7697a73d2948990171ab67e06
results/2026-11-28-p647-r266b-gemma-batch2/SHA256SUMS.rig|80b9d0c30246307bb6777afd4141487c56c69c89e1edd9afcbd8ad41c051f3f8
results/2026-11-28-p647-r266b-gemma-batch2/VERDICT.md|281388ffdd4a6cf563965a618cd0eda4d0eb32e33f61ade276db343f72e5a434
results/2026-11-28-p647-r266b-gemma-batch2/facts.md|740c202d0ff765c308d8f007cb03ceb02e545e3cafc15441930f274354b230f2
results/2026-11-28-p647-r266b-gemma-batch2/skin_audit.md|c6fd4bb953a23d3eebdd76de3739a5d245b6ac1e264da94434b24696c1e9bfd7
results/2026-11-28-p647-r267-nan-canary/SHA256SUMS.rig|2190311a14f3b9212a4bcd07a97361cd97c86c9b783bbfb1346bcadfa2b89700
results/2026-11-28-p647-r267-nan-canary/VERDICT.md|0820e6f8bc6d29a516267e2f8fe58c03912de737d1ee7b28d0d88553069d2ab9
results/2026-11-28-p647-r268-trace-nonrepro/SHA256SUMS.rig|7f9dd05ca786736d0a801c92dcd4dac7711e64db6acd78fece1a234e2de56453
results/2026-11-28-p647-r268-trace-nonrepro/VERDICT.md|0733777f94a08dadd69b52e7f22f0041acd256d63d27a0df6a692884f4c4d66c
results/2026-11-28-p647-r268b-bisect/SHA256SUMS.rig|441e885425531dee49ac86c770ce3cf414e6a00f2db8561f13821a57810abe12
results/2026-11-28-p647-r268b-bisect/VERDICT.md|4266046b51f1fddf0d93ea95e11cf6b6c66b416e1c8d38b986b86db1a56b374e
results/2026-11-28-p647-r268c-trace/SHA256SUMS.rig|87e9b2b84781c2961ff3bc34ad15cbc1ac05c8f5a6c4b235a6e0a4675abf91f2
results/2026-11-28-p647-r268c-trace/VERDICT.md|1a28f6a413427bcbbf689e078461aceaee4fb078690634770433d80953d1c98d
results/2026-11-28-p647-r269-fixgate/SHA256SUMS.rig|9ca482583653a94c637c4a91ba4a06e8cd45e334ae16cecd4c6e939e1976d377
results/2026-11-28-p647-r269-fixgate/VERDICT.md|40ce161e81eb955d00b6fed0fe68c959cf5a18c0a65aa15b627a539638692c2e
results/2026-11-28-p647-r273-voracle/SHA256SUMS.rig|9b034c28705a8b4249b0494f79dc669dc24f9c5ed48bfce6b050fcf8c626aad5
results/2026-11-28-p647-r273-voracle/VERDICT.md|48e0604436f77fe17bbf9daeacff6cdbd2f48059a4bd57e6e4cd6750bc652d01
results/2026-11-29-p647-cert31-battery-r280/SHA256SUMS.rig|54ea6b2abf2d7c3063400c094f51ba900b0b3eaf83dd1e1dc0f328ccdb278d40
results/2026-11-29-p647-cert31-battery-r280/VERDICT.md|4052cf5861ce06195f6b1de990cd6f66ce4d1982e86b6a01edcce2fea789a29c
results/2026-11-29-p647-cert31-battery-r280/lmc/aa1.text|319b98633fa77b206ce099c297c1e20091f90ffcfb805b94e9e4723acc6899cc
results/2026-11-29-p647-cert31-battery-r280/lmc/aa2.text|319b98633fa77b206ce099c297c1e20091f90ffcfb805b94e9e4723acc6899cc
results/2026-11-29-p647-cert31-battery-r280/logs/launch.log|87b0d7c144ad0534b0e3f510895cb3ef97bc9396b1444e2460d27cee93c80e6d
results/2026-11-29-p647-r281-ramble/SHA256SUMS.rig|47bbcd724d2919dffa6ad8ea398df8b27c7899a7bb23ed555b84545fc9715c34
results/2026-11-29-p647-r281-ramble/VERDICT.md|a52773aa03908965530928d8d9d56932315e27a90fdbcc7dc8570df3bd193cf5
results/2026-11-29-p647-r281-ramble/logs/launch.log|56990608ee337a4a857e81086f3d3c4dfc416ef04c2b5dc7f34f60d25557e159
results/2026-11-29-p647-r283-amended/VERDICT.md|8377b01f947a51dd9a4b5e92b73b148160245f98c7152a456cf895b45ab1f27e
results/2026-11-29-p647-r283-amended/launch.log|41eb15f0fc076d17c9e28df6f70f1d549c74b2621d31fa6bc2a89ddaf33872e5
results/2026-11-29-p649-r286-qwen-record/SHA256SUMS.rig|98bb5fcca29bf434cdef23468ee23acf15b6dee956e269e48cb6c6c59b6a7c66
results/2026-11-29-p649-r286-qwen-record/VERDICT.md|e77995ea32c4865ac6343680d74143666be64b61897c5be9e96e5e378de2708f
results/2026-11-29-p649-r287-complete/SHA256SUMS.rig|ddc5877ea299ea00a2dbbd9dd79c963f6cdd7fb4b0ab2018a78f5eec8aae8a0c
results/2026-11-29-p649-r287-complete/SHA256SUMS.serve-post|a9dba12b51d12583c5326f5c91145b20224481f42f4cfb456f729b38d213db0b
results/2026-11-30-p649-r288-conc-gemma/SHA256SUMS.rig|a87d0ad2b4799fe58f27d6f26345d0613150ab9af30b273f19a04e441d0dc0d9
results/2026-11-30-p649-r288-conc-gemma/SHA256SUMS.serve-post|fd4d0c2a17b27eabde5552acd510a67ff777f25dd27ae26e7afb381296e55996
results/2026-11-30-p649-r290-conc-qwen/SHA256SUMS.rig|227df8517d590cf05c918d318885afbdcd89b487d9e8edf35d3d15688b6806e0
results/2026-11-30-p649-r290-conc-qwen/SHA256SUMS.serve-post|c3dadb15e12bfcea33e819678a9f6e6d949e1f4fda70aa5412d3e0f81b59ee30
results/2026-11-30-p650-r291-accept-probe/SHA256SUMS.rig|7a29177020ff65ac01c0c4ceb758780c7e52a024781a0a8194b5e74111085ff0
results/2026-11-30-p650-r291-accept-probe/SHA256SUMS.serve-post|121806a5de1dec42054bd57f8b40dc990282423dd2f37e537d2b6599b31c0288
results/2026-12-01-p649-cert32-battery-r301/SHA256SUMS.rig|bea047ecc7de538569fdc9fa136bfab60de4cefafdfbac8dd334a73a965414bc
results/2026-12-01-p649-cert32-battery-r301/lmc/aa1.text|319b98633fa77b206ce099c297c1e20091f90ffcfb805b94e9e4723acc6899cc
results/2026-12-01-p649-cert32-battery-r301/lmc/aa2.text|319b98633fa77b206ce099c297c1e20091f90ffcfb805b94e9e4723acc6899cc
results/2026-12-01-p649-cert32-battery-r301/logs/launch.log|8ee2af780358575484cf691eb3a243bf64f248fd5cf200b12580cd1511a7c95b
results/2026-12-01-p649-r299-fp8cont/SHA256SUMS.rig|6c3003445cb17bd611a438892b11d705570a1ac98d1b6f12ca5403623817e1b0
results/2026-12-01-p649-r299-fp8cont/SHA256SUMS.serve-post|2332d19ac67ec5401bb64d68df7c4df3a72c5e8d9bbd3f8fede629c52a598ed7
results/2026-12-01-p649-r303-t1census/SHA256SUMS.rig|160e615f356ce065b4c651c8e2ee3942db90e49531da6c4dd0b3c2a786ad8927
results/REDACTION-2026-10-31.md|33b935305c662cd29d6a7c09777d30385e92ad26a6e697f158144e6b419ea227
results/REDACTION-2026-11-01.md|e756f2e2de05bdb2717487e506de08432ad4207427812650a8957d3601393007
results/REDACTION-2026-11-02-p614.md|a25f64d72971a2228de4655926b458ce758fb77908eae1681eac03d0ee312182
results/REDACTION-2026-11-02-p615.md|64d0b17ac48a0194e0c6581a4ceef0042549c079ceaa1bb78224bb55f20e6c47
results/REDACTION-2026-11-02.md|0061c6db8f193e299752949e106d8293483da6b4cf35d1a1bcfeab7a67386779
results/REDACTION-2026-11-03-p615c.md|b7d2cf584c533c51742f1777d60b8027e7f7651b219c0c41cf8d6f336b8cbac5
results/REDACTION-2026-11-03-p616a.md|446fe2a59422cb53719b49e660f75a89a2930f131808df79cf6819edcb5c010c
results/REDACTION-2026-11-03-p616b.md|c9fdf9cc49a640d3150b286e965a5138e3bbe9289ab282b06cc9aebb8cab775d
results/REDACTION-2026-11-03-p616c.md|4020346a4308fdd57d9d1593972f7eff01411b6e017359b55f1e85e5cb2fec51
results/REDACTION-2026-11-03-p618b.md|d9839eb6701be4ea28f2875aaf200a9c64e7350644bbd6f821f01b01e6f07867
results/REDACTION-2026-11-04-p618-cert7.md|005420d91275523158913a21df5b6999316c7546816ee17ccc53a5be7b3c1f2d
results/REDACTION-2026-11-04-p619-tqverify.md|90bc95727ee4b062609f2f398a01a74accf4e2a79a22dac6b15b502e4f55b369
results/REDACTION-2026-11-04-p620-prefill-opt.md|97c66fb8dd020292ac7f8a49e60d1b372e3ae289a3a0e6db276b5837648e9102
results/REDACTION-2026-11-05-p621-arquant.md|cf1f1c969811745a3efc52f2e830bbbaa4307698beca1c497c0cd0c39579b022
results/REDACTION-2026-11-05-p622.md|4f4cb99a3d141d4da68a34912795a54b96be3ac82c793721582a049f9178cd3f
results/REDACTION-2026-11-06-p626.md|54f519ada9a8f8a22d16c8a59fd8ba3a88976692e2eef5c13e657dde18593a4c
results/REDACTION-2026-11-06-p627.md|f46e884e25b4437c5d580a1921611e8cebf92679783c321b2a14a451bba7db07
results/REDACTION-2026-11-07-p628.md|e64ba12b3058a25ae7e9d367617cd380365de4a76d3087d48922f32c938ce872
results/REDACTION-2026-11-08-p630.md|d0b114a12800014e5eac7bbff33cf6079ba1594f45daf196ca4327757ec7f9c8
results/REDACTION-2026-11-08-p631.md|336ce61118d6fa81bde25339dda2b977102e653de7545314e862d3650a517b91
results/REDACTION-2026-11-09-p633.md|83000c1482efb863ddbbd69a71d00280f483417987c0643990f4682749a8376e
results/REDACTION-2026-11-10-p635.md|f2495963b9e04533306e6c2e325e9f570eb4d480116447332ed476f7d159d763
results/REDACTION-2026-11-11-p637b-conc.md|1783c0cf6f1ef45be6c8dcbf1f6d350fa5e8051898ae442e4fa614e0da49ffbb
results/REDACTION-2026-11-11-r140-gemma128k.md|703c19354a95a0e16726b1da5ef12b4d31d88e846ee8b646ed55d6237968dc17
results/REDACTION-2026-11-13-p647-cert25zb.md|4ab260fc03edb12ef6009613fc17956f630931ec5d9e22b6ff6288ebb93c0117
results/REDACTION-2026-11-14-p647-s1.md|91d7abb998d58232fdc0c0bb2694a88aa9b489e49a74fd3742bbad5b0ae12f24
results/REDACTION-2026-11-18-p647-b1.md|179702fc0bbadf35b5ce5850cdacd380e84b71c6e1b1de09ea3bcc09807ffaf7
results/REDACTION-2026-11-19-p647-cert25zc-battery.md|84a0e4e6ddf83d5c6772d9c044fcb0cb26bb5340b0009f0d7cb672784b48eb0f
results/REDACTION-2026-11-19-p647-tfe2.md|2548ced8c01b0fd94de67c8422162d4486974fce72ba589637323c96fc3aff49
results/REDACTION-2026-11-19-p647-zc.md|9496ba30d6770830eaad9df9bafa1e2069a0bf87addf79fdccaff66267c69f38
results/REDACTION-2026-11-21-p647-r212i.md|20e8c78b6971b917092049ff8dcf55f9c90fe29cee3929f18338ed01bc6f7954
results/REDACTION-2026-11-21-p647-r212m4.md|b5df5da125eaed7d484c485c349abb27e7ec56d07f0dec10a0da2d854d34bec7
results/REDACTION-2026-11-22-p647-cert26-battery.md|400ede316545a521931574787042c01b72255007b383184bb17ae7fe056c6ed0
results/REDACTION-2026-11-22-p647-r213.md|ee2a1cd490b254b3e63a91d8912e2606c9aaabb8ea51c8e31f2c4b8b9472aad8
results/REDACTION-2026-11-22-p647-r214.md|10d9f490a599e15055dc48ee0823b9240beaeb23a78bf87e88ee40d8a21890de
results/REDACTION-2026-11-22-p647-r215.md|73135b7c32e0f2a78d319ba64d7e609d827d6234331293d723723ee19126af9d
results/REDACTION-2026-11-22-p647-r216.md|b4d54a443324755b826c9e8243c67e42eeded47c1b514ae330e0a9a7a842a7bd
results/REDACTION-2026-11-22-p647-r216b.md|750c6a478c318c3fda4134deabc42427f8919cd7acd827f28ea3c45c9b98ebad
results/REDACTION-2026-11-22-p647-r217.md|f2ccdfeb37123965301108cc5c5ecefc716ab59e557b63f4a7c54e8f88c0f13c
results/REDACTION-2026-11-22-p647-r217b.md|863709d7ee147ab651cdc05288898de747b4368126be9cf11a00d0a26be32e84
results/REDACTION-2026-11-22-p647-r218.md|c73ab0282fe4f8cc441e7137e28b8a36a8e83e3d0f165fcdcd762a5837b6cb50
results/REDACTION-2026-11-22-p647-r219.md|f7e726a9448dc60cb54860134d53b21ad016bd749ea09e4dc525ac6067f22fb4
results/REDACTION-2026-11-22-p647-r219b.md|cd31c11e882cab997cb7f71ae5b3c2d346c968efed908bc09dcfb4fb07ad80e7
results/REDACTION-2026-11-22-p647-r220b.md|64673c841fd9ea3bae2f5ceb43644758805f1a7d5132884124f524aac21992bf
results/REDACTION-2026-11-24-r240a.md|a7fb10dcbe0d8b99b61dc06307c161a762efb2b25dc9658bc7ec7d513cadc155
results/REDACTION-2026-11-24.md|9d05eea04bccade70221862b2ed8ecf07b1fefac5c33ae1139b74145ea985d86
results/REDACTION-2026-11-25-p647-r241.md|e58d056535efb932c0125c9b17839809735c880b62643e658d43d56c1eff8bd1
results/REDACTION-2026-11-26-r248-r249.md|b3ca24cfa4d835c8cc63f15f47d06847acaf9f00153e2942b5b92696236f44b0
results/REDACTION-2026-11-27-p647-cert29-gate-r264.md|6c26bddbe3df29be1a7f8dc2be4690f827ac5bbe5d81b0d244d0c656e4708729
results/REDACTION-2026-11-29-owner-notes.md|39c997a8639db43c9f31f272d1fa1136c902c972c91024d5357b91b4ae7c1038
results/REDACTION-2026-11-29-r274.md|2e5eafe665269ce0352e6e71fc1039438b09b36b4118fe48fa973fea7cf16c9f
results/REDACTION-2026-11-29-r277.md|d7f77606868b365cdd1a2fc6e0c8ae9eda21d7b631a9f5851396ce09d37fdb71
results/REDACTION-2026-11-29-r278.md|0f5e9cc64e10b800737de0cdfdad865140a809bf5e94459e7cec98ac6c2a471b
results/REDACTION-2026-11-29-r280-battery.md|fabb6380a6670e11f029fda85fdb21e8c619301c5858f63070e2f087e15a76a2
results/REDACTION-2026-11-29-r281-ramble.md|5dad9a03a8a62a9782020a88fd8e49b4cce8e31579d3f978f9c2daef0652075c
results/REDACTION-2026-11-29-r286-qwen-record.md|e4a5e5d5e99bc8adc80679c2af9172135e2e822f27914a462a939d2fe0041253
results/REDACTION-2026-11-29-r287-complete.md|8a90d48f4f1dd20e34f34c1543e44d8f183a4965614cb190030c44e2ad2c3033
results/REDACTION-2026-11-30-r288-conc-gemma.md|fffd64939b968b996709b482e8fe1a90604fb0593e7822a0dceaa66c16ff387e
results/REDACTION-2026-11-30-r290-conc-qwen.md|c4bc8098d4c58b2d5b1eeb793465bf86d80c44f7dfb9c84112b37d0194d192e6
results/REDACTION-2026-11-30-r291-accept-probe.md|d35a16d64b1037222feddaf03b25bc9d55738389f0d0283ccf026f84a96d0d54
results/REDACTION-2026-12-01-r299-fp8cont.md|550bbb4e24d5f68c9b19dabcfe394e0b7da488bd887edf10ac84abe2a88d44d9
results/REDACTION-2026-12-01-r301-battery.md|27f320171dbd878514c514f197c9148d9f02ed423fce651c97676cad09545938
results/REDACTION-2026-12-01-r303-census.md|2bcf136b0ea3b37646a6ba3542c147262cb0a2242d0fa0af41dce66986f37043
results/REDACTION-2026-12-03-r342.md|0986020636c5391b92ca1a9d53a015d4629ca6b52da0fac7f6a8577f77320331
results/REDACTION-2026-12-05-p74.md|b7540ac5ea30075be8a7f32ba26b1fda2dc1acb4f88762180010958fb19ed755
results/REDACTION-2026-12-06-p74.md|492dafc3e328ea70f1004fb3a544a7d34e9970c2456fb76691525c8e72318850
results/REDACTION-2026-12-06-p75.md|dbf0c9f22494c6e9cae551c435774c0a702b6c27bf4a367b708e4031f00da59b
results/REDACTION-2026-12-06-p75b.md|d930374d718300acde14e2cde7c1885bfd49f3f8c7bfde525cdada00ea1225e5
results/REDACTION-2026-12-06-p76.md|7790423eed40ea24535be73b5b38b64a27a673799f32f8b020e3c0b411127e5e
results/REDACTION-2026-12-06-p76b.md|daf5fdbc8f8df42f3b4092d8af4a0bd9388745e2e2f05b9dc71721006e942e2f
results/REDACTION-2026-12-07-p76b-r380.md|07cdf8d4491a99e1a2a33c59b96ecfa084976719d9a0b14e96e6fb2d4ea3a526
results/REDACTION-2026-12-07-p76e.md|57783f2234ad380601350708306808d1da16908970d781737ab6a9ee4b8d5e6b
results/REDACTION-2026-12-07-p76f.md|a100f3640a7554050d6c4f97dec2f0004e0902b7866eec4a1663ca86a9b6c4ac
results/REDACTION-2026-12-07-p76g.md|e09c718fd62937255e12dfae8b066837af8d6fcc10843a18634d11c15d9fc366
results/REDACTION-2026-12-08-p76b-r381.md|03898c6a00b9428492d283fa4f68578ee9446cbdbdfb54a58bf2bb075f0209bf
results/REDACTION-2026-12-08-p77-r383.md|1c557b616d2ce6727ef51960e48f92ec971ffd3903ed3a17afd983ccad4643a8
results/REDACTION-2026-12-08-p77-r386.md|4b258f1646ef3de4fc02ec4329a5a4ee0fb7062fb6c7e805741e72e36e8d5d9f
results/REDACTION-2026-12-08-p77-r388.md|071d90c5fd669192a1a95186d80dc561d3c030926c6856787f74334cf4b14b77
results/REDACTION-2026-12-08-p77-r392.md|3ce82891817f69b12f95c14f40f6f3b04c426af5d1528b713b52041bdf6c100e
results/REDACTION-2026-12-09-p77-r394.md|c290373487a63a165a28672cf0e0b8de024db2132faa50cd8b24218a792d424d
results/REDACTION-2026-12-09-p77-r394b.md|46c7ae6af67b522c4ee05fc92ead7677e87f0e81e3979ee45adb60723b686c41
results/REDACTION-2026-12-09-p77-r394c.md|0619f8a075cc3b83b97173c5bddf636c5db054c515960e85abfbeb53fc1685d2
results/REDACTION-2026-12-09-p77-r394d.md|c9e6fcea39c572cf2713ed451e6628bfd0daedfea04df9950ea0dd4a1380433b
results/REDACTION-2026-12-10-p77-r394e.md|d1d46ec891a812731fab86e7645edaf619c48f93ba68614c06477d6a319c05d1
results/REDACTION-2026-12-10-p77-r394f.md|31f438e85faa3717014b1a100dfb29654a2547e958e2fc80694940195ef9f9d6
results/REDACTION-2026-12-10-p77-r409b.md|e48308ea65deb29dc44fe1ce84d6eff0ea7d1692e5a026b05b0c92c949924a4c
results/REDACTION-2026-12-11-p77-r394g.md|5cc597e72be96483630e55d0dcba571e0e2094bce9569f430a07cd8147774be0
results/REDACTION-2026-12-11-p77-r394h.md|9ca046b9ceb73107b98469b221347b5200aab9ac00b285abc8349a056ffbf46f
results/REDACTION-2026-12-11-p77-r394i.md|ad3e7d86bbcdb73aff9856f6b2895296e1a0ccabdcd090c2ca9c1a1389ae5782
results/REDACTION-2026-12-11-p77-r417.md|49b0ceabc421195d6a5894b70a1c8c3ab873df0a27ff4731cad416b0c1d310d8
results/REDACTION-2026-12-12-p77-r420.md|10e14a2ca2cf1657af33b211371efe97eb28d0f36db527934d5bf9b5c2f9c715
results/REDACTION-2026-12-12-p77-r422.md|c24bf592d6bc4e567d1dd1fa29578443bff078bdeec99f4ac94a2a3510a8a26c
results/REDACTION-2026-12-13-p77-r423.md|1612dc24dd39e877462a6dfba02db130d1298f69cbb416f01fdb4841675302df
results/REDACTION-2026-12-13-p77-r424.md|4c86bfb19e2a1aa5a14af466aa16d2af98280ec62aeb32aefc8e51b1a884a81c
results/REDACTION-2026-12-13-p77-r425.md|62c3e686e82e98d7d68f13fad19d03b1553e99e62e0ed34ad6fa330c0c1a24f0
results/REDACTION-2026-12-14-p77-r426.md|ea4a64e03d57915a7a1bc39fa7ca693faa8acd1d771eb98bc2d0919e2612e874
results/REDACTION-2026-12-14-p77-r427.md|07b605db0a18235fb7de1f806884d61dfd287fb73ef066d719a0f95381737137
results/REDACTION-2026-12-14-p77-r428.md|e8c99fe0eba0e04b3fbb8da80d11a48f27e4bb59bf27a2eb1b87257e6cbcd723
results/REDACTION-2026-12-15-p77-r429.md|e1aaf9ac6eedccda2f3fd8c8d04f78952df3cf832a84cc52c1446acb008186e0
results/REDACTION-2026-12-15-p77-r430-mxk8v4.md|855a1fb91493986b4006cbda310e0860f223aad6cea700a502bd5a532e6fc7fe
results/REDACTION-2026-12-15-p77-r430-releg.md|2806fb2f0cf69eade97a3a6990dafa35aa43471753b6251faeae017fdd2f6c62
results/REDACTION-2026-12-15-p77-r430.md|74ca35ad156bdc73a399508f65dee9a075360ec9420e0bb42aed0aad0ad99ef6
results/REDACTION-2026-12-16-p77-r430-mxfp4.md|505688c3aedb3dae8e3f42991164794e855133e9f9a0ca3e71669817fe6e56f6
results/REDACTION-2026-12-16-p77-r430-mxk8v4-releg.md|c6a9b425129559802043449e4557003fec2ae4300cf05a1c4e15a8f66c2cc8b6
results/REDACTION-2026-12-18-p77-r431-gemma-lmc-parked.md|82ee725ee8402156814b5f604eab53976de9fd8ff9636735da5fa0b376aeaf6d
results/REDACTION-2026-12-18-p77-r433-kvfp8-lmc.md|0c4ebd63465f5079f7167a211cd01b20d1695d5054ef059780e31d529261b1ed
results/REDACTION-2026-12-18-p77-r434-gemma-fp8both-lmc.md|c6d5a553240c92bc26828cb979d97fe3514ffc9933394dccf45908da32d5d430
results/REDACTION-2026-12-19-p77-r435-evict-exthr.md|44d010fe7c5259688fba2efd2964cf6f4d268831886d472def0e11162ab5a3e3
"""

# r350: the unpinned pre-convention non-VERDICT working dirs (the C
# class) - membership-pinned as a set, digest-less by the same design
# decision as the 102 PRE_CONVENTION VERDICT banks (working scratch
# ranks below verdicts). Equality-checked both directions: a new dir,
# a vanished dir, or a VERDICT planted under one all fire.
FROZEN_NONVERDICT_PRE = """
2026-10-28-defect-b-deep-analysis
2026-10-28-p2-step-decomposition-r22b
2026-10-28-p3-r30-lmcache-first-leg
2026-10-30-p6-r47a-ext-hitrate
2026-11-01-p65-end-stall-analysis
2026-11-03-p618b-repro
2026-11-03-p618c-roundtest
2026-11-04-p620-prefill-opt
2026-11-05-p621-arquant
2026-11-05-p621b-fa-headroom
2026-11-05-p621c-fa-esimd-v2
2026-11-05-p622-ar-lane
2026-11-05-p623-docs-audit
2026-11-06-p625-overlap-door
2026-11-06-p626-mxfp4
2026-11-06-p627-mxfp8
2026-11-06-p628-gemma4
2026-11-07-p629
2026-11-08-p630-mxfp4-perf
2026-11-08-p631-mxfp8-w8a16
2026-11-08-p633-skinny-m
2026-11-09-p632-v017-probe
2026-11-09-p634-jm-ladder
2026-11-10-p635-telemetry
"""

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

# Classes for lines the marker test cannot self-identify (no REDACTED bytes
# in the file); keyed (sums_dir, listed rel) exactly as the SUMS spells it.
_SPECIAL_MISMATCH = {
    ("results/2026-11-10-p636-legA", "./ANALYSIS.md"):
        "EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)",
    ("results/2026-11-11-p647-mxkv-research", "./VERDICT.md"):
        "EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)",
    ("results/2026-11-11-p647-mxkv-research", "./survey/WHEEL-KVDTYPE-SURVEY.md"):
        "EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)",
    ("results/2026-11-11-p647-r147-mxkv-lega", "./VERDICT.md"):
        "EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)",
    ("results/2026-11-11-p647-r148-mxkv-admission", "VERDICT.md"):
        "EDITED-POST-SUMS (1090ce0e professional-language-sweep amendment)",
    ("results/2026-11-11-r140-gemma128k", "./gm4x/p139_conc_gm4x_c131072_n1.json"):
        "SUPERSEDED-BY-RERUN (r140c re-run overwrote the SUMS-era face)",
    ("results/2026-11-11-r140-gemma128k", "./gm4x/p139_conc_gm4x_c131072_n1_t1.0.json"):
        "SUPERSEDED-BY-RERUN (r140c re-run overwrote the SUMS-era face)",
    ("results/2026-11-11-r140-gemma128k", "./gm4x/p139_conc_gm4x_c131072_n2.json"):
        "SUPERSEDED-BY-RERUN (r140c re-run overwrote the SUMS-era face)",
    ("results/2026-11-21-p647-arc7-r212b-lane-isolator", "VERDICT.md"):
        "PRE-FINAL-VERDICT-CUT (SUMS cut before the final VERDICT bytes)",
    ("results/2026-12-01-p649-r304-amended-replay", "./VERDICT.md"):
        "PRE-FINAL-VERDICT-CUT (SUMS cut before the final VERDICT bytes)",
    ("results/2026-11-18-p647-t1-attribution/t1A26", "./SHA256SUMS"):
        "SELF-LISTING-PRE-APPEND (SUMS lists its own pre-append digest)",
    ("results/2026-11-23-p647-r229-format-replay",
     "2026-11-23-p647-r229-format-replay/SHA256SUMS"):
        "SELF-LISTING-PRE-APPEND (SUMS lists its own pre-append digest)",
    ("results/2026-11-24-p647-r234-cert28-itl/bank", "./SHA256SUMS"):
        "SELF-LISTING-PRE-APPEND (SUMS lists its own pre-append digest)",
}

_SPECIAL_MISSING = {
    ("results/2026-11-10-p635-telemetry/legF", "p135_prof_spec0_rank0.json"):
        "RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)",
    ("results/2026-11-10-p635-telemetry/legF", "p135_prof_spec0_rank1.json"):
        "RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)",
    ("results/2026-11-10-p635-telemetry/legF", "p135_prof_spec3_rank0.json"):
        "RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)",
    ("results/2026-11-10-p635-telemetry/legF", "p135_prof_spec3_rank1.json"):
        "RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)",
    ("results/2026-11-10-p635-telemetry/legJ", "p135_prof_spec3_rank0.json"):
        "RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)",
    ("results/2026-11-10-p635-telemetry/legJ", "p135_prof_spec3_rank1.json"):
        "RIG-HOMED (profiling dump; digest banked, artifact stayed on the rig)",
    ("results/2026-11-12-p647-mxkv-vstride-fix/raw/trace24spec", "serve_full.log"):
        "RIG-HOMED (excerpts shipped; the full log stayed on the rig)",
    ("results/2026-11-12-p647-mxkv-vstride-fix/raw/trace25fix", "serve_full.log"):
        "RIG-HOMED (excerpts shipped; the full log stayed on the rig)",
    ("results/2026-11-12-p647-mxkv-vstride-fix/raw/trace26fixeager", "serve_full.log"):
        "RIG-HOMED (excerpts shipped; the full log stayed on the rig)",
    ("results/2026-11-12-p647-mxkv-vstride-fix/raw/trace27fp4spec", "serve_full.log"):
        "RIG-HOMED (excerpts shipped; the full log stayed on the rig)",
    ("results/2026-11-12-p647-mxkv-vstride-fix/raw/trace28fp4eager", "serve_full.log"):
        "RIG-HOMED (excerpts shipped; the full log stayed on the rig)",
    ("results/2026-11-23-p647-cert27-battery", "./SHA256SUMS.new"):
        "STALE-TEMP-LISTING (cut-time temp file never shipped)",
}


def _p(*parts):
    return "/".join(parts).replace("\\", "/")


def _anchors(dirpath, rel):
    """Ordered candidate paths for one SUMS line.

    Resolution semantics: the FIRST EXISTING candidate is the file (never
    scan past an existing candidate - a self-listing line must not reach a
    sibling anchor).  Absolute /root/... paths are the rig-homed class and
    return no candidates.
    """
    rp = rel.replace("\\", "/").strip()
    if rp.startswith("./"):
        rp = rp[2:]
    if rp.startswith("/"):
        return []
    if rp.startswith("results/"):
        # repo-root-relative cut (the r212z/r212aa/r212ab form): the line
        # already spells results/<bank>/... - never prepend results/ again
        return [rp, _p(dirpath, os.path.basename(rp))]
    cands = [_p(dirpath, rp)]
    if "/" in rp:
        cands.append(_p(os.path.dirname(dirpath), rp))
        cands.append("results/" + rp)
        cands.append(_p(dirpath, os.path.basename(rp)))
    cands.append(_p(dirpath, "logs", os.path.basename(rp)))
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sums_lines(dirpath):
    out = []
    path = os.path.join(dirpath, "SHA256SUMS")
    with open(path, encoding="utf8", errors="replace") as fh:
        for raw in fh:
            ln = raw.rstrip("\r\n")
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue  # blank/comment line: sha256sum -c skips these too
            m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", ln)
            if m is None:
                out.append((None, ln))  # unparsable non-comment line
                continue
            out.append((m.group(1).lower(), m.group(2).strip()))
    return out


def _has_redaction_marker(path):
    try:
        with open(path, encoding="utf8", errors="ignore") as fh:
            head = fh.read(1 << 22)
        return ("10.20.3.REDACTED" in head) or ("10.100.8.REDACTED" in head)
    except OSError:
        return False


def _load_frozen(block, fields):
    out = {}
    for ln in block.strip().splitlines():
        if not ln.strip():
            continue
        parts = ln.split("|")
        if len(parts) != fields:
            raise SystemExit(
                "r342: malformed frozen block line: {!r}".format(ln))
        if fields == 1:
            out[(parts[0],)] = []
        else:
            out[(parts[0], parts[1])] = parts[2:]
    return out


def _load_sums_pins():
    """The FROZEN_SUMS block is dir-keyed (one pin per manifest file)."""
    out = {}
    for ln in FROZEN_SUMS.strip().splitlines():
        if not ln.strip():
            continue
        parts = ln.split("|")
        if len(parts) != 3 or len(parts[1]) != 64 or parts[2] not in ("0", "1"):
            raise SystemExit(
                "r342: malformed frozen SUMS pin: {!r}".format(ln))
        out[parts[0]] = (parts[1], parts[2])
    return out


def _load_residue_pins():
    """The FROZEN_RESIDUE block is file-keyed: results/-rel | digest."""
    out = {}
    for ln in FROZEN_RESIDUE.strip().splitlines():
        if not ln.strip():
            continue
        parts = ln.split("|")
        if len(parts) != 2 or len(parts[1]) != 64:
            raise SystemExit(
                "r342: malformed residue pin: {!r}".format(ln))
        out[parts[0]] = parts[1]
    return out


def _tracked():
    """The tracked universe under results/ -- the pushable-evidence law:
    only tracked bytes can ride a bank path (untracked scratch is not
    evidence and never lands)."""
    out = subprocess.run(["git", "ls-files", "results/"], cwd=REPO,
                          capture_output=True)
    if out.returncode != 0:
        sys.exit("r342: git ls-files failed:\n"
                 + out.stderr.decode("utf-8", "replace"))
    return [ln.replace("\\", "/").strip()
            for ln in out.stdout.decode("utf-8").splitlines() if ln.strip()]


def _c_dir_candidates(c, pre_set, tracked):
    """The C-class working dirs, derived mechanically from the tracked
    universe (a working dir with zero tracked bytes is scratch, not
    evidence): a top-level results/ dir holding tracked files, itself
    carrying no SHA256SUMS at the top, not pinned as a pre-convention
    VERDICT bank, dated before the convention, holding no VERDICT.md
    anywhere under it. The frozen set is equality-checked against this
    derivation at verify time."""
    cand = set()
    for rel in tracked:
        cand.add(rel.split("/")[1])
    out = []
    for name in sorted(cand):
        top = _p(REPO, "results", name)
        if not os.path.isdir(top) or "REDACTION" in name:
            continue  # root files are the D class, never working dirs
        if "results/" + name in c["sums_meta"] or name in pre_set:
            continue  # own manifest at top / disclosed B class
        if name >= CONVENTION_DATE:
            continue
        has_v = any(f == "VERDICT.md"
                    for _r, _ds, fs in os.walk(top) for f in fs)
        if not has_v:
            out.append(name)
    return out


def _residue_census(c, pre_dirs, c_dirs):
    """The uncovered tracked universe, classified. Covered = listed by
    some on-disk manifest resolution, or itself a manifest file (its
    bytes belong to the manifest layer: an unpinned manifest fires law
    5, so no silent hole). Exempt = under a pre-convention VERDICT bank
    (B) or under a frozen C working dir. Pinned-ancestry takes
    precedence over the C exemption: a file under a manifest-bearing
    sub-bank of an unpinned parent is residue, not C-covered (the
    p635-telemetry lesson). Returns (residue, c_covered)."""
    covered = set()
    for _sha_v, listed, _walked in c["sums_meta"].values():
        covered |= listed
    covered |= {d + "/SHA256SUMS" for d in c["sums_meta"]}
    b_pref = sorted("results/" + p for p in pre_dirs)
    c_pref = sorted("results/" + p for p in c_dirs)
    residue = []
    c_cov = 0
    for rel in _tracked():
        if rel in covered:
            continue
        if any(rel.startswith(p + "/") for p in b_pref):
            continue
        if any(rel.startswith(d + "/") for d in c["sums_meta"]):
            residue.append(rel)
            continue
        if any(rel.startswith(p + "/") for p in c_pref):
            c_cov += 1
            continue
        residue.append(rel)
    return residue, c_cov


def census():
    """Walk every SUMS; return per-line outcomes + the coverage census."""
    ok, mism, miss, badlines = [], [], [], []
    sums_dirs = []
    sums_meta = {}
    for dirpath, _dirs, files in os.walk(os.path.join(REPO, "results")):
        # repo-relative forward-slash form: the frozen blocks key on it
        d = os.path.relpath(dirpath, REPO).replace("\\", "/")
        if "SHA256SUMS" in files:
            sums_dirs.append(d)
            listed = set()
            for digest, rel in _sums_lines(dirpath):
                if digest is None:
                    badlines.append((d, rel))
                    continue
                hit = None
                for cand in _anchors(d, rel):
                    if os.path.isfile(os.path.join(REPO, cand)):
                        hit = cand
                        break
                if hit is None:
                    miss.append((d, rel))
                    continue
                listed.add(hit)
                if _sha(os.path.join(REPO, hit)) == digest:
                    ok.append((d, rel))
                else:
                    mism.append((d, rel, digest, hit))
            # walked = every file under the bank dir (SUMS itself excluded):
            # the recursive-completeness denominator
            walked = set()
            for dp, _dn, fns in os.walk(dirpath):
                for fn in fns:
                    if fn == "SHA256SUMS":
                        continue
                    walked.add(os.path.relpath(
                        os.path.join(dp, fn), REPO).replace("\\", "/"))
            sums_meta[d] = (_sha(os.path.join(dirpath, "SHA256SUMS")),
                            listed, walked)
    # coverage census over top-level banks
    pre_conv, post_conv, with_sums = [], [], []
    for name in sorted(os.listdir(_p(REPO, "results"))):
        top = _p(REPO, "results", name)
        if not os.path.isdir(top) or "REDACTION" in name:
            continue
        has_v = os.path.isfile(_p(top, "VERDICT.md"))
        has_s = os.path.isfile(_p(top, "SHA256SUMS"))
        if has_v and has_s:
            with_sums.append(name)
        elif has_v:
            if name < CONVENTION_DATE:
                pre_conv.append(name)
            else:
                post_conv.append(name)
        elif has_s:
            pass  # sub-bank / evidence-only bank: no gate role, info class
    return dict(ok=ok, mism=mism, miss=miss, badlines=badlines,
                sums=sums_dirs, sums_meta=sums_meta, with_sums=with_sums,
                pre=pre_conv, post=post_conv)


def _classify_mismatch(sums_dir, rel, resolved):
    if _has_redaction_marker(os.path.join(REPO, resolved)):
        return "BORN-REDACTED (lawful host-address pass post-SUMS-cut)"
    key = (sums_dir, rel)
    if key in _SPECIAL_MISMATCH:
        return _SPECIAL_MISMATCH[key]
    return None


def cmd_freeze():
    c = census()
    for d, rel, _listed, hit in c["mism"]:
        cls = _classify_mismatch(d, rel, hit)
        if cls is None:
            sys.exit("r342 freeze: UNCLASSIFIED mismatch {} :: {} - classify "
                     "it in _SPECIAL_MISMATCH before freezing".format(d, rel))
    print("FROZEN_MISMATCH = \"\"\"")
    for d, rel, _listed, hit in sorted(c["mism"]):
        print("{}|{}|{}|{}".format(d, rel, _sha(os.path.join(REPO, hit)),
                                   _classify_mismatch(d, rel, hit)))
    print('"""')
    print()
    print("FROZEN_MISSING = \"\"\"")
    for d, rel in sorted(c["miss"]):
        if rel.startswith("/"):
            cls = "RIG-HOMED (absolute rig path; digest banked, artifact rig-homed)"
        elif (d, rel) in _SPECIAL_MISSING:
            cls = _SPECIAL_MISSING[(d, rel)]
        else:
            sys.exit("r342 freeze: UNCLASSIFIED missing {} :: {} - classify "
                     "it in _SPECIAL_MISSING before freezing".format(d, rel))
        print("{}|{}|{}".format(d, rel, cls))
    print('"""')
    print()
    print("FROZEN_SUMS = \"\"\"")
    for d in sorted(c["sums_meta"]):
        sha, listed, walked = c["sums_meta"][d]
        print("{}|{}|{}".format(d, sha, "1" if walked <= listed else "0"))
    print('"""')
    print()
    print("PRE_CONVENTION = \"\"\"")
    for name in c["pre"]:
        print(name)
    print('"""')
    print()
    tracked = _tracked()
    pre_set = {k[0] for k in _load_frozen(PRE_CONVENTION, 1)}
    c_dirs = _c_dir_candidates(c, pre_set, tracked)
    residue, _ccov = _residue_census(c, pre_set, c_dirs)
    print("FROZEN_RESIDUE = \"\"\"")
    for rel in residue:
        print("{}|{}".format(rel, _sha(os.path.join(
            REPO, rel.replace("/", os.sep)))))
    print('"""')
    print()
    print("FROZEN_NONVERDICT_PRE = \"\"\"")
    for name in c_dirs:
        print(name)
    print('"""')
    print()
    print("FROZEN_GATE = \"\"\"")
    print(_sha(os.path.join(REPO, "tools", "check_currency.sh")))
    print('"""')


def cmd_census():
    c = census()
    fm = _load_frozen(FROZEN_MISMATCH, 4)
    print("bank-digest census (r342)")
    print("  SUMS files: {} | lines verified: {} | expected-mismatch (frozen): {}"
          .format(len(c["sums"]), len(c["ok"]), len(fm)))
    print("  mismatches: {} | unresolved: {} | unparsable lines: {}"
          .format(len(c["mism"]), len(c["miss"]), len(c["badlines"])))
    for d, rel, listed, hit in sorted(c["mism"]):
        cur = _sha(os.path.join(REPO, hit))
        pinned = (d, rel) in fm and fm[(d, rel)][0] == cur
        print("   [{}] {} :: {}".format(
            "PINNED" if pinned else "UNPINNED", d, rel))
    for d, rel in sorted(c["miss"]):
        print("   [MISSING] {} :: {}".format(d, rel))
    print("  coverage: VERDICT banks with SUMS: {} | pre-convention without: {} "
          "(pinned {}) | post-convention without: {}"
          .format(len(c["with_sums"]), len(c["pre"]),
                  len(_load_frozen(PRE_CONVENTION, 1)), len(c["post"])))
    for name in c["post"]:
        print("   [NO-SUMS POST-CONVENTION] {}".format(name))
    fsums = _load_sums_pins()
    ncomp = sum(1 for v in fsums.values() if v[1] == "1")
    unpinned = sorted(set(c["sums_meta"]) - set(fsums))
    print("  manifests: {} pinned / {} complete / {} unpinned"
          .format(len(fsums), ncomp, len(unpinned)))
    for d in unpinned:
        print("   [UNPINNED SUMS] {}".format(d))
    # r350 residue census
    fres = _load_residue_pins()
    fnv = {k[0] for k in _load_frozen(FROZEN_NONVERDICT_PRE, 1)}
    tracked = _tracked()
    pre_set = {k[0] for k in _load_frozen(PRE_CONVENTION, 1)}
    c_dirs = _c_dir_candidates(c, pre_set, tracked)
    res, ccov = _residue_census(c, pre_set, c_dirs)
    print("  residue (r350): {} pins frozen / {} derived / {} working-dir "
          "bytes / {} frozen working dirs ({} derived)"
          .format(len(fres), len(res), ccov, len(fnv), len(c_dirs)))
    for rel in res:
        if rel not in fres:
            print("   [UNPINNED RESIDUE] {}".format(rel))
    for name in sorted(set(c_dirs) ^ fnv):
        print("   [WORKING-DIR SET DRIFT] {}".format(name))


def gate():
    c = census()
    fm = _load_frozen(FROZEN_MISMATCH, 4)
    fmiss = _load_frozen(FROZEN_MISSING, 3)
    pre = _load_frozen(PRE_CONVENTION, 1)
    fails = []

    for d, rel in c["badlines"]:
        fails.append("{} :: unparsable SUMS line {!r}".format(d, rel))
    for d, rel, listed, hit in c["mism"]:
        key = (d, rel)
        cur = _sha(os.path.join(REPO, hit))
        if key not in fm:
            fails.append("{} :: {} NEW DIGEST MISMATCH (listed {}, current {}) - "
                         "bank bytes drifted with no classified exception"
                         .format(d, rel, listed, cur))
        elif fm[key][0] != cur:
            fails.append("{} :: {} frozen pin STALE (pin {}, current {}) - the "
                         "excepted file changed since the freeze; re-freeze "
                         "consciously and record the change"
                         .format(d, rel, fm[key][0], cur))
    for d, rel in c["miss"]:
        if (d, rel) not in fmiss:
            fails.append("{} :: {} LISTED FILE GONE (no anchor, not classified "
                         "rig-homed) - banked evidence is missing"
                         .format(d, rel))
    # coverage: post-convention VERDICT banks must have SUMS
    for name in c["post"]:
        fails.append("{} :: VERDICT bank dated >= {} has NO SHA256SUMS"
                     .format(name, CONVENTION_DATE))
    # pre-convention set must equal the pin exactly (both directions)
    pre_set = {k[0] for k in pre}
    if set(c["pre"]) != pre_set:
        extra = set(c["pre"]) - pre_set
        gone = pre_set - set(c["pre"])
        if extra:
            fails.append("pre-convention set grew: {}".format(sorted(extra)))
        if gone:
            fails.append("pinned pre-convention bank vanished: {}"
                         .format(sorted(gone)))

    # manifest layer: every SUMS file's own bytes are pinned; a pinned
    # complete manifest must still cover its bank
    fsums = _load_sums_pins()
    meta = c["sums_meta"]
    for d in sorted(set(meta) - set(fsums)):
        fails.append("{} :: unpinned SUMS file - a new manifest must join "
                     "the registry by a conscious re-freeze".format(d))
    for d in sorted(set(fsums) - set(meta)):
        fails.append("{} :: pinned SUMS file vanished".format(d))
    for d in sorted(fsums):
        if d not in meta:
            continue
        sha, listed, walked = meta[d]
        psha, flag = fsums[d]
        if sha != psha:
            fails.append("{} :: SUMS MANIFEST DRIFTED (pin {}, current {}) - "
                         "a listed line was dropped, added, or edited; "
                         "re-freeze consciously and record the change"
                         .format(d, psha, sha))
        elif flag == "1" and not walked <= listed:
            fails.append("{} :: complete manifest stopped covering its bank, "
                         "unlisted: {}".format(d, sorted(walked - listed)[:5]))

    # r350 residue freeze: every tracked byte under results/ is watched.
    # The C working-dir set is equality-checked both directions against
    # the frozen pin; every uncovered non-exempt tracked byte must be a
    # pinned residue file (no-growth: a new bank is born complete); every
    # pinned residue file must still exist and digest to its pin.
    fres = _load_residue_pins()
    fnv = {k[0] for k in _load_frozen(FROZEN_NONVERDICT_PRE, 1)}
    tracked = _tracked()
    c_now = set(_c_dir_candidates(c, pre_set, tracked))
    if c_now != fnv:
        grown = sorted(c_now - fnv)
        gone = sorted(fnv - c_now)
        if grown:
            fails.append("r350: non-verdict working-dir set grew {} - a new "
                         "pre-convention working dir must join the frozen "
                         "set by a conscious re-freeze".format(grown))
        if gone:
            fails.append("r350: frozen working dir vanished {} - or a "
                         "VERDICT.md was planted under one (the dir leaves "
                         "the derivation when it gains a verdict)"
                         .format(gone))
    res_now, _ccov = _residue_census(c, pre_set, fnv)
    for rel in res_now:
        if rel not in fres:
            fails.append("{} :: NEW UNCOVERED TRACKED BYTE (r350) - not "
                         "listed by any manifest, not a pinned residue "
                         "file: a bank must be born complete (every file "
                         "under it listed in its SHA256SUMS) or the byte "
                         "consciously re-frozen into FROZEN_RESIDUE"
                         .format(rel))
    for rel in sorted(fres):
        rp = os.path.join(REPO, rel.replace("/", os.sep))
        if not os.path.isfile(rp):
            fails.append("{} :: pinned residue file vanished (r350)"
                         .format(rel))
        else:
            cur = _sha(rp)
            if cur != fres[rel]:
                fails.append("{} :: RESIDUE DRIFT (r350) (pin {}, current "
                             "{}) - banked bytes drifted with no classified "
                             "exception; re-freeze consciously and record "
                             "the change".format(rel, fres[rel][:12],
                                                 cur[:12]))

    # r349 cross-pin: the gate's own bytes (the survivor that fires when
    # the r348 invocation itself is the tamper)
    gsha = _sha(os.path.join(REPO, "tools", "check_currency.sh"))
    if gsha != FROZEN_GATE.strip():
        fails.append("cross-pin (r349): check_currency.sh bytes drifted "
                     "(pin {}, current {}) - a gate edit not re-frozen "
                     "here; legitimate moves only at a new law wiring, "
                     "taken through --freeze"
                     .format(FROZEN_GATE.strip()[:12], gsha[:12]))

    if fails:
        print("r342 bank-digest verify: FAIL ({})".format(len(fails)))
        for f in fails:
            print("  - " + f)
        return 1
    ncomp = sum(1 for v in fsums.values() if v[1] == "1")
    print("r342 bank-digest verify: clean ({} SUMS files, {} lines verified, "
          "{} classified exceptions, {} rig-homed/stale lines, {} "
          "pre-convention banks pinned, {} manifests pinned / {} complete, "
          "{} residue files pinned / {} working dirs)"
          .format(len(c["sums"]), len(c["ok"]), len(fm), len(fmiss), len(pre),
                  len(fsums), ncomp, len(fres), len(fnv)))
    return 0


def main():
    if "--census" in sys.argv:
        cmd_census()
        return 0
    if "--freeze" in sys.argv:
        cmd_freeze()
        return 0
    return gate()


if __name__ == "__main__":
    sys.exit(main())
