# MIGRATION history — the phase evidence table

Archived from `docs/MIGRATION-arc.md` §6 in the P6.38d docs
restructure (2026-11-11). Append-only archive; the living doc
([`../MIGRATION-arc.md`](../MIGRATION-arc.md)) carries current
identities and procedures. One row per phase/leg-group; the "what it
proved" details live in the cited banks.

| Phase | Evidence (under `results/`) | One-line verdict |
|---|---|---|
| P4 r42–r44 | `2026-10-30-p4-r42-certified-image/` … `-r44-matrix-certified/` | certified-image boot + battery; self-contained image (Fix A/B); 12-cell regression baseline |
| P5 r45/r46/r46t | `2026-10-30-p5-r45-env-log-audit/`, `-r46-soak/`, `-r46t-temps/` | env/log audit + migration addendum; 8 h soak GREEN; real-world campaign — k3 recommended |
| P6.1–P6.7 | `2026-10-30-p6-r47a-ext-hitrate/` … `2026-10-31-p67-r67a-compile-ab/` | external hit-rate artifact; lmcache gates + comparator law; cert3 process; p65 stall capture + cert4; prefill anatomy; compile REVAL rejected |
| P6.10 / P2P | `2026-10-31-p70-r70-cert4-comprehensive/`, `-p71-r71-p2p-analysis/` | cert4-native comprehensive re-measurement + 4 h soak; TP2 transport proven clean (direct P2P 10.23 GB/s) |
| P6.13 | `2026-11-01-p65-end-stall-analysis/`, `-p65-rung3-slice/`, `-p65-cert5/` | END-stall analysis; sliced final-span store default-OFF; cert5 |
| P6.14/P6.15 | `2026-11-02-p614-*`, `2026-11-02-p615-*`, `2026-11-03-p615c-*` | cert6 TQ presets + store fix; bystander-stall taxonomy; t1.0-xhigh collapse mechanism pinned |
| P6.16/P6.17 | `2026-11-03-p616a-c*/`, `-p617a-probcert/` | probabilistic drafting measured then certified as the serve default |
| P6.18 (cert7) | `2026-11-03-p618b-repro/`, `-p618c-roundtest/`, `-p618-cert7/` | TQ corruption reproduced/split; interim dtype refusal; reproducibility audit |
| P6.19 (cert8) | `2026-11-04-p619-tqverify/` | TQ fixed — three spec-verify defects; all-dtype long-return gate zero garble |
| P6.20 (cert9) | `2026-11-04-p620-prefill-opt/` | L3 off-thread store default-ON + L6; prefill proven device-bound |
| P6.21/P6.22 | `2026-11-05-p621*/`, `-p622-ar-lane/` | device-compute residue closed NEGATIVE; AR census instrument banked |
| P6.24 (cert10) | `2026-11-05-p624-fp8-ar/` | oneCCL fp8-wire overlay certified default-OFF; + b/d/e audits |
| P6.25 | `2026-11-06-p625-overlap-door/` | cross-stream AR∥GEMM closed MEASURED — the in-scope improvement ledger is CLOSED |
| P6.26 (cert11) | `2026-11-06-p626-mxfp4/` | quark/MXFP4 lane certified; fp8 default byte-identical |
| P6.27 | `2026-11-06-p627-mxfp8/` | MXFP8 AutoRound checkpoint validated zero-change (no cert) |
| P6.28 (cert12/16/17/18) | `2026-11-06-p628-gemma4/` | gemma-4 chain: G2 freeze closed 3 layers; hd512 FA2 route 34× |
| P6.29 (cert19) | `2026-11-07-p629/` | sliding-window FA2 route; gemma decode +45 %; spec parity closed |
| P6.30 (cert20) | `2026-11-08-p630-mxfp4-perf/` | online mxfp4 W4A16 route — superior online lane |
| P6.31 (cert21) | `2026-11-08-p631-mxfp8-w8a16/` | online mxfp8 W8A16 route 1.37–1.85×; gemma 8-bit capacity law |
| P6.32 | (analysis, in-tree notes) | Xe2 FP8-nativeity verdict + kernel-feasibility map |
| P6.33 (cert22) | `2026-11-08-p633-skinny-m/` | skinny-M kernels banked OFF, serve ≡ cert21 |
| P6.34 | `2026-11-09-p634-jm-ladder/` | joint-matrix ladder laws; research lane closed |
| P6.35 (cert23) | `2026-11-10-p635-telemetry/` | graph-exec double-buffer certified |
| P6.35-V | `2026-11-10-p635-telemetry/vmatrix/` | 11-cell matrix green; project best 128.3 tok/s |
| P6.36 | `2026-11-10-p636-legA/` | prefill = device drain; no remaining lawful lever ≥ 10 % |
| P6.37 | `2026-11-10-p637-reports/` | per-config reports + 64 GB-RAM defaults + `ARC_KVDTYPE` knob |
| P6.38–P6.46 | `2026-11-11-p637b-conc/`, `2026-11-11-r140-gemma128k/` | docs restructure + concurrency reports + the gemma 128K annex + the chart-law ladder; the standing 5-rung context rule |
| P6.47 (cert25zb–cert31) | `2026-11-29-p647-cert31-battery-r280/` (per-leg `…-p647-*/`) | the MX KV decode arc — all three MX lanes native-certified on both models |
| P6.49 (cert32) | `2026-11-29-p649-r286-qwen-record/`, `2026-11-29-p649-r287-complete/`, `2026-11-30-p649-r288-conc-gemma/`, `2026-11-30-p649-r290-conc-qwen/`, `2026-12-01-p649-r299-fp8cont/`, `2026-12-01-p649-cert32-battery-r301/` | reports-completion law closed; the opt-in fp8-KV continuation override = cert32 |
| P6.50/P6.51 | `2026-11-30-p650-r289-accept-analysis/`, `2026-11-30-p650-r291-accept-probe/`, `2026-11-30-p650-r292-w4a8-analysis/` | phase 4 closed empty; phase 5 arithmetically closed on Xe2 |
| P6.52 | `2026-12-01-p649-r308-truthfix/`, `2026-12-01-p652-r312-docsweep/`, `2026-12-02-p652-r315-kvladders/`, `2026-12-02-p652-r316-tutorial-deps/`, `2026-12-02-p652-r317-docsweep-pass1/`, `2026-12-02-p652-r318-docsweep-pass2/`, `2026-12-02-p652-r319-docsweep-pass3/`, `2026-12-02-p652-r320-holding-instruments/`, `2026-12-02-p652-r321-instruments-doc/`, `2026-12-02-p652-r322-changelog-unfreeze/`, `2026-12-02-p652-r323-status-unfreeze/`, `2026-12-02-p652-r324-gate-family/`, `2026-12-02-p652-r325-duplicate-claims/`, `2026-12-02-p652-r326-gate-corpus-controls/`, `2026-12-02-p652-r327-instrument-controls/`, `2026-12-02-p652-r328-current-state-sweep/`, `2026-12-02-p652-r329-record-span-sync/`, `2026-12-02-p652-r330-count-correction/`, `2026-12-02-p652-r331-era-residue-sweep/`, `2026-12-02-p652-r332-patches-era-residue/`, `2026-12-02-p652-r333-reports-current-state/`, `2026-12-02-p652-r334-nine-doc-full-net/`, `2026-12-02-p652-r335-release-notes-laws/`, `2026-12-03-p652-r336-chart-table-audit/`, `2026-12-03-p652-r337-readme-carrier/`, `2026-12-03-p652-r338-summary-bankward/` | the post-cert32 docs/gates arc (r308–r338), incl. the owner's three-pass total-document re-sweep, the gate/instrument control banks, the current-state sweep, the count correction, the era-residue sweeps (the census-truncation eight + the PATCHES full-token-net fourteen), the reports-corpus current-state sweep (the eleven generated data pages restated generator-side under the flag-off oracle, held by five currency laws), and the nine-doc full-net carrier sweep (the curated-net gap closed on the last unswept main-doc surface; the one origin-cert carrier-less paren fixed + the carrier law gated), and the release-notes index laws (the sweep-coverage census: the one living never-swept doc — the per-release index — found, its 4-of-22 superseded-marker convention completed with 18 backfills, gated by three tag-derived laws), and the reports chart/table deep audit (the owner MAJOR DIRECTIVE: the mechanical census over the full chart corpus — 200 SVGs / 1571 markers / 1571 value labels — found 21 real defects in the directive's own classes: 11 markers rendered below the x-axis, 12 chart-label sets without a same-page table, and the +- malformed signed cell; all fixed generator-side under the law-10 oracle with post-fix census 32 to 9, held by five derivable gate laws + the 11-page/200-SVG corpus pin, and the r293 queue mirror re-fixed with the two new tables traced bank-ward), and the README leaderboard carrier closure (the index page the r336 walk excluded — the orphan census found the eight *_all_* charts referenced only by docs/reports/README.md — censused at 59 unc carried labels, fixed generator-side with the four companion ladder tables + the bars-sentence carrier statement under the law-10 oracle, post-fix census 59 to 0 over 94 labels, gated by the README existence guard + the two ladder-header pins + the walk extension, and the r293 truthcheck extended with check_readme_ladders re-deriving the four ladders cell-by-cell), and the README summary-table bank-ward trace (the r337 landing claim audited and found overreached: the two summary tables held zero bank-ward trace while their c8 columns carry the @ c8 bars -- closed to 84/93 cells by check_readme_summary with the Chat-capacity recommendation column untraced by design, both tables tracing first-run, the instrument now 13 reports, the two summary headers pinned byte-exact by the r338 gate law with seven controls firing incl. the C4b rounded-cell-trap tamper) |
