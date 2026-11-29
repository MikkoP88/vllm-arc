# REDACTION — 2026-11-29: the repo-wide attribution-note pass

Scope: the standing attribution-note residue law (CHANGELOG r240-docs5)
was extended on 2026-11-29 from current-facing docs to the entire tracked
tree, results/ banks included: every private-process attribution note
("Owner directive", "(owner ...)", "the owner's ...", "Owner asked",
"owner-approved", etc.) is reworded to neutral project language
("standing directive", "the approved call", "the ask" — dates and
substance preserved). This is the byte-exact-redaction pattern of the
earlier host-address passes, applied to a different string class: only
the person-attribution wording changed.

What changed:

- 123 files: comment/prose rewording only. No measurement value, no
  verdict outcome, no gate logic, no numeric content changed.
- The enforcement-core FATAL strings keep every assertion phrase; the
  r272 skin selftest passes 8/8 on the swept bytes
  (`tools/ar/r272_skin_selftest.sh`).
- The SHA256SUMS files of the two banks whose edited files are listed
  (`2026-11-21-p647-arc7-r212m4-e2e-faces`, `2026-11-23-p647-r231c-
  fixedterm`) were regenerated for those entries; every entry verifies.
- The technical "owner" senses are deliberately untouched: cell/block
  ownership (p139 `cell_owner`/`owner_banks`, the r276/r277 ownership
  registry), the port-owner check + `PORT_8000_OWNER` variable, the
  "owner of the defect" attribution in the p618c audit, upstream files
  (LICENSE, .github workflows, examples/nixl, release notes, upstream
  vllm_gaudi code), and the oneCCL ring-arithmetic comment.

Original bytes: preserved in git history at the pre-pass commit
(f7b88d0b) — the pass is fully auditable there.
