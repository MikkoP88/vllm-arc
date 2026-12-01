# VERDICT — r316: the build-tutorial / dependency-validity sweep (P6.52)

**Date:** 2026-12-02
**Phase:** P6.52 (the owner's docs-superiority MAJOR DIRECTIVE — the beyond-docs/reports half: "build tutorial and quides has to be valid last certificated image with all debencys")
**Scope:** `README.md` (quickstart + dependency table + the fork-presentation table + repository model), `docs/CONFIGURATION-arc.md`, `docs/MIGRATION-arc.md`, `docs/STATUS-arc.md`, `docs/PERFORMANCE-arc.md`, `docs/release_notes.md` — 6 files, 13 insertions / 12 deletions. No engine bytes, no generator-owned surfaces (the `docs/reports/` corpus cites the override by backend-class name, no path form — verified), no banked-data re-derivations.

## The four defects (found against the cert32 artifacts)

1. **False wheel identity in the README — two claim sites.** The README named the certified kernel wheel "build28" while cert32 ships the **build34 r245a page-128 wheel** (the superseding lineage in `external_patches/wheels.pins.md5`: build25 cert27 → build28 cert28 → **build34 cert29–cert32**, live pin md5 `95451e40…`; every sibling doc — MIGRATION, CONFIGURATION, PERFORMANCE, STATUS — already said build34). Fixed at both sites (the dependency table row + the "What this fork adds" Wheels row) to build34 with the accurate content description: the build28 lineage + the r245a page-128 gemma full-attention admission. The README carried **zero** build34 mentions before this fix (`wheel_lineage.txt`).
2. **The quickstart serve block was NOT byte-identical.** The block's own claim — "byte-identical to `docs/CONFIGURATION-arc.md` Step 2 (that file is canonical)" — was false at one comment line (the RPC-watchdog parenthetical had drifted: "only the gemma-4 lanes override: 1200 s for long-prefill faces, r108y" vs the canonical "gemma-4 lanes override: 1200 s, r108y"; the CONFIGURATION file is internally consistent — its 25-var reference view carries the same bytes as its Step-2 block). Fixed to the canonical bytes; `serve_block_parity.txt` banks the pre-fix one-line diff and the post-fix `diff` exit 0 / zero output — the byte-identity claim is true again.
3. **The cert32-defining patch was missing from the fork's patch-presentation table.** The "What this fork adds" table lists every certified module (even the banked-OFF skinny-M row) but had **no row for the fp8-KV continuation override** (`ARC_FP8_CONT=1`, TTFT −23.3 % at 131072 — the release's headline feature, load-bearing on the r301 fpc cell; documented in PATCHES-arc.md:297). Row added between the MX-native-KV and Hybrid-KV rows, with the full-path Where cell.
4. **Unresolvable cert32-delta path forms — 8 claim sites across 7 docs.** The delta was cited as `patches/fp8_cont.py` (+ `platform.py`), forms that resolve from repo root into the **root `patches/` Dockerfile-overlay tree** (`00-platform/`, `10-attention/`, `30-speculative/`, `40-cache/`, `44-runtime/` — no `fp8_cont.py` there); the real files are `vllm_gaudi/xpu/patches/fp8_cont.py` + `vllm_gaudi/xpu/platform.py`. `envs.md:65-67` itself documents the collision hazard ("the root `patches/`…"). All 8 sites (README ×2, CONFIGURATION, MIGRATION, STATUS, PERFORMANCE, release_notes) now carry the full resolvable paths — the same full-path form STATUS's own neighboring sentence already used for the MX family. **Classification kept:** `envs.md` and `PATCHES-arc.md` retain their in-doc relative locator convention (`envs.md:65` defines `patches/<m>.py` = `vllm_gaudi/xpu/patches/<m>.py`; `PATCHES-arc.md:176` names the full dir) — the only two docs where the convention is established, so no internal inconsistency was introduced (`path_resolution.txt`).

## Audited and verified current (no defect — no change)

- The README quickstart **build path**: `git archive` at the cert32 tag → `build_image.sh <archive> <sha> [tag]` — argv verified against `tools/build_image.sh:8-12`.
- The README dependency-table stack pins: vllm `0.30.0+xpu`, PyTorch `2.13.0+xpu`, Triton `3.7.2+xpu`, LMCache `0.5.6+arc1`, oneCCL `2022.0.0` — all verified against `external_patches/wheels.pins.md5`.
- `MIGRATION-arc.md` end-to-end (identities, the cert32 migration note, boot / post-boot verification / rollback) — current at cert32, already carried build34.
- `PATCHES-arc.md` census completeness (fp8_cont documented with provenance / knob / evidence).
- The serve script ↔ doc-block parity (the 25-var chain resolution, the CLI flags, the `ARC_FP8_CONT` passthrough at `tools/serve_arc_b70.sh:543`).

## Oracles

- Serve-block byte-identity: post-fix `diff` exit 0, zero output (`serve_block_parity.txt`).
- Stale-form sweeps: build28 in README 2 → **0**; bare `patches/fp8_cont` outside envs/PATCHES 8 → **0**; bare `platform.py` routing mentions in the seven user-facing docs → **0** (all greps in `path_resolution.txt` / `wheel_lineage.txt`).

## Files

`serve_block_parity.txt`, `wheel_lineage.txt`, `path_resolution.txt`, `changed_files.txt`, `SHA256SUMS`.

## Verdict

**FIXED — CLOSED.** The build tutorial and dependency presentation now carry the certified build34 wheel identity, byte-identical canonical serve bytes, the complete certified-patch census, and resolvable paths for the cert32 delta; every dependency claim traces to the pin manifest or the image lineage of record.
