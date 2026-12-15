# r429 — THE PRE-SHIP RIG TRANSIENT: ALL FOUR OFFLINE PROOFS GREEN IN-IMAGE ON THE FIRST CORRECTED RUN (`R429_PREFLIGHT_PF=0` — THE KVTAG TAGPROOF AT ITS FULL IN-IMAGE FORM 53/0, THE BLIND CONTROL REPRODUCED ON THE IMAGE'S OWN REGISTRY BYTES), THE COMPOSITION LAW HELD (EVERY BLOCK SPAN-EXTRACTED FROM THE RUNNER'S OWN BYTES, NEVER RETYPED), AND ONE TRANSIENT-TOOL DEFECT FOUND AND FIXED BEFORE IT COULD COST A LIVE LEG (R429_PREFLIGHT_VERDICT GREEN 2026-12-15T03:35:00Z)

The pre-ship validation for the r429 kvtag ladder: the runner's four
offline proof blocks — E2 the probe registry, E3 the rt registry, E4 the
mx registry, E5 THE KVTAG TAGPROOF — span-extracted from
`tools/ar/r429_kvtag_ladder_p74t.sh`'s own bytes (md5
`217e9b1ca22d8dfdc266e0547e250a4e`, the tracked runner) into a single
transient, run on the rig against the real `vllm-arc:v0.30.0-b70-p74t`
image with **NO arc container, NO W14 outage, and the serve build
untouched** (verified before and after: the r386 build
`c02fa7a2ea0b999eb6c74b3316e53ecc` still in place). The purpose: prove
the shipped vehicle set + the composition reach GREEN on the image's own
bytes BEFORE the live leg — the live leg costs a W14 outage and a full
boot, and `NO live leg on an unproven tag funnel` is the runner's own
law.

## The run

The transient (`r429_preflight.sh`, md5
`4d1b24a7b479ebe8d7d496377bac7706`, the as-run bytes banked here) carries
the runner's own variable definitions + the nine md5 pins in its prelude,
then each block wrapped in a subshell `( … ) || PF=$((PF+1))` so one
refusal never hides the rest. Run on the rig host against the image
(`docker run --rm --network none -v …`), outputs banked at
`/root/build/p77_r429_preflight/` and pulled to this bank:

```text
R420_PROBEPROOF_OK checks=42 fails=0
R424_RTPROOF_OK checks=33 fails=0
R428_MXPROOF_OK checks=52 fails=0
R429_TAGPROOF_OK checks=53 fails=0
R429_PREFLIGHT_PF=0
```

The tagproof's full in-image form is **53 checks** — the offline 47 plus
the T-arm checks that need the runner mounted. The closing pair, the
law's own words on the image's own bytes:

```text
R429_TAG_CHECK PASS T6 THE BARE TWIN: unprefixed lines read as nopfx, never stray
R429_TAG_CHECK PASS T7 THE BLIND CONTROL: the r427 column-0 rule reads 0 of the
  prefixed registry lines (the escape reproduced on these very bytes) while the
  stripped rule reads them all
```

## The one transient-tool defect, found and fixed before it cost anything

The first run (`preflight.log`, banked as the honest record) came back
`R429_PREFLIGHT_PF=1`: E5's `tag.py` refused with
`error: argument --runner-md5: expected one argument`. Root cause: the
subshell wrappers that isolate one block's refusal from the rest also
isolate a block's top-level computations — E3 computes `RSMD` at top
level and E4 inherits it in the real runner (both blocks run in the same
shell there), but in the transient E3's `RSMD` never crossed the
subshell boundary, so E5's `--runner-md5` seat was empty. The fix: hoist
`RSMD=$(md5sum "$RUNNER_SH" …)` into the transient's prelude — the exact
computation from the runner's own bytes, carried once. The second run
(`preflight2.log`) is the green bank above. This class is recorded as a
composition law: **span-extraction into subshells severs the top-level
variable handoffs between adjacent blocks — every cross-block handoff
must be hoisted into the prelude, exactly as the r429 gates selftest's
own proof-vars prelude already models it.**

## The identity law, held on the rig

- Every block byte in the transient is the runner's own span — extracted
  by `span(first, last)` over the tracked file, never retyped.
- The four proofs ran on the image's own `vllm_gaudi` bytes + the ten
  shipped vehicles at their committed md5s — the same set the live leg
  will mount.
- The rig state after the transient: W14 `radiance-test` healthy at
  identity `qwen3.8-flashnext` throughout, no arc container, the serve
  script still the r386 build `c02fa7a2ea0b999eb6c74b3316e53ecc` —
  the r429 serve delta had NOT been applied at preflight time (it
  applies at the live leg's step 1, wrapper
  `tools/ar/r429_serve_delta.sh`).

## Files

| File | Bytes | What |
|---|---|---|
| preflight.log | 3047 | the first run — the RSMD subshell refusal, the honest record |
| preflight2.log | 3808 | the green run — `R429_PREFLIGHT_PF=0` |
| probeproof.txt | 13268 | E2 in-image, 42/0 |
| rtproof.txt | 5007 | E3 in-image, 33/0 |
| mxproof.txt | 7480 | E4 in-image, 52/0 |
| tagproof.txt | 18827 | E5 in-image, 53/0, the T-arm + the blind control |
| r429_preflight.sh | 11960 | the as-run transient (md5 4d1b24a7b479ebe8d7d496377bac7706) |

GREEN — the live r429 sequence (serve delta → ten-file ship → launch)
may proceed on this evidence.
