#!/bin/bash
# check_currency.sh — main-currency gate (plan §11 rule 10).
#
# "All main information is always up to date based on the latest certified
# image" (2026-10-31). Fails when any current-pointer on main
# names a certified tag older than the newest rel/v0.30.0-b70-* tag, or
# when one of the anchor points is missing. Run (with leak_sweep.sh)
# before every push of main.
#
# Anchor points a certification close-out MUST repoint (this file is the
# checklist): README certified-release headline + releases bullet,
# CONFIGURATION-arc image-table head, MIGRATION-arc identities table,
# PERFORMANCE-arc "Current certified image" section, envs.md chain
# currency note, STATUS-arc currency line, PATCHES-arc image-in-currency
# pin (the 2026-11-24 deep-sweep audit found STATUS/PATCHES five certs
# stale — the drift class closes here: every current-pointer doc gets
# an anchor), README release badge (URL-encoded form) + MX-RESEARCH
# currency line + CONFIGURATION superseded-images boundary (r312).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 2

latest=$(git tag -l 'rel/v0.30.0-b70-*' | sort -V | tail -1)
img="vllm-arc:${latest#rel/}"   # rel/v0.30.0-b70-cert4 -> vllm-arc:v0.30.0-b70-cert4
fail=0

ck() {  # ck <file> <fixed-string> <what>
  grep -qF "$2" "$1" || { echo "HIT [currency] $1: missing $3"; fail=1; }
}

ck README.md            "Certified release: **\`$latest\`**"  "certified-release headline"
ck README.md            "current: \`$latest\`"                 "releases bullet"
# Row-value anchors (2026-11-11, P6.38): an anywhere-in-file grep let a stale
# table row pass while the cert string appeared elsewhere in the same doc
# (MIGRATION S1 image row said cert22 for two certs). Anchor the actual
# current-pointer ROWS, not file-wide presence.
ck docs/CONFIGURATION-arc.md "| Image | \`$img\`"                "image-table row"
ck docs/MIGRATION-arc.md     "| image | \`$img\`"               "identities image row"
ck docs/MIGRATION-arc.md     "ARC_IMAGE=$img"                    "S2 boot block image"
ck docs/PERFORMANCE-arc.md   "## Current certified image"      "current-record heading"
ck docs/PERFORMANCE-arc.md   "**Current release = $latest**"  "current-release statement"
# 2026-11-24 doc sweep: the identity-table engine row itself drifted to
# cert25zc for three certs while both anchors above stayed green — the
# same row-value class as MIGRATION S1 (P6.38). Anchor the row.
ck docs/PERFORMANCE-arc.md   "| Engine image | **current**: \`$img\`" "identity-table engine row"
ck docs/envs.md              "current certified image \`$img\`" "env chain currency note"
ck docs/STATUS-arc.md        "**Currency: \`$latest\`**"          "status currency line"
ck docs/PATCHES-arc.md       "**\`$img\`**"                       "patches image-in-currency pin"

# 2026-12-01 (r310): the counted evidence totals join the anchor set.
# The r240-docs3 "counted, not carried" law drifted for the third time
# (r240-docs3 -> r307 -> r308: the r308 bank landed the day after the
# r307 count-sweep, and nothing owned the two current-facing claims).
# Deriving the tree's own counts and requiring the claims to carry
# exactly them closes the class for good: any push whose banked dirs
# outpace the docs fails here until the counts are re-told.
nd=$(find results -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
nv=$(find results -name VERDICT.md | wc -l | tr -d ' ')
ck README.md            "**$nd evidence dirs, $nv VERDICTs of record**" "evidence-count claim (README)"
ck docs/TESTING-arc.md "$nd dirs / $nv VERDICTs of record to date"      "evidence-count claim (TESTING-arc)"

# 2026-12-01 (r311): STATUS_HISTORY joins the anchor set — the LAST
# ungated member of the drift class. The append-only archive froze at
# cert22/P6.37 for nine certs because nothing gated it (the r306
# un-drift). The archive's newest cert row must be the cert the
# latest tag supersedes = the second-newest tag (never-tagged interim
# certs fold into the tagged cert's row per the cert17/cert25zb/r306
# precedent, so the tagged lineage is the derivable member). A cert
# cut that does not append the superseded cert's row fails here.
prev=$(git tag -l 'rel/v0.30.0-b70-*' | sort -V | tail -2 | head -1)
prev_cert=${prev##*-}   # rel/v0.30.0-b70-cert31 -> cert31
ck docs/history/STATUS_HISTORY.md "| $prev_cert |" "superseded-cert row (STATUS_HISTORY)"

# 2026-12-01 (r312): three more current-pointers join the anchor set.
# The P6.52 deep docs sweep found each one stale by one cert with no
# gate owning it — the same silence that froze STATUS_HISTORY for
# nine certs: (a) the README release badge, whose URL-encoded byte
# form (rel%2Fv0.30.0--b70--certNN — hyphens doubled, slash %2F)
# escaped every existing anchor and stayed cert31 through the whole
# cert32 cut; (b) MX-RESEARCH's "Currency:" line (read cert31); (c)
# CONFIGURATION's superseded-images boundary ("superseded by
# certNN" — read cert31; r312 reflowed the sentence so the phrase
# sits contiguous on one line per the byte-form law). Each anchor is
# byte-delimited against cert-number prefix collisions (cert32 is
# never a substring of cert320 + its following char).
cur_cert=${latest##*-}  # rel/v0.30.0-b70-cert32 -> cert32
badge=${latest//-/--}   # rel/v0.30.0-b70-cert32 -> rel/v0.30.0--b70--cert32
badge=${badge//\//%2F}  #                           -> rel%2Fv0.30.0--b70--cert32
ck README.md                "release-$badge-blue"                  "release badge (URL-encoded form)"
ck docs/MX-RESEARCH-arc.md  "Currency: $cur_cert ("                "MX-research currency line"
ck docs/CONFIGURATION-arc.md "superseded by $cur_cert and must never" "superseded-images boundary"

# 2026-12-01 (r313): the phase-ledger member joins the anchor set.
# The P6.52 close-out landed with the archive header still reading
# "P0–P6.51" and no P6.52 row -- the exact r306 freeze class (nine
# certs / fourteen days of closed phases unrecorded, found 2026-11-30).
# The derivable source is the README's own phase claim ("P0 through
# P6.NN"): the archive's ledger header must claim through the same
# phase (en-dash byte form), and the phase must have a ledger row --
# dedicated "| P6.NN |" or folded "| P6.NN/" / "/P6.NN |" per the
# P6.50/P6.51 precedent. A phase close-out that bumps the README
# claim without appending the archive row fails here.
#
# 2026-12-01 (r314): the block is hardened against its own vacuity
# states (the never-a-vacuous-green law applied to the gate itself).
# The r313 regex hardcoded "P6" -- a P7-era README claim derived an
# EMPTY phase, and with ph="" the header anchor degraded to the
# trivial substring "Phase ledger P0–" (matching ANY header, silently
# dead -- defect proven empirically before this fix: a P7.1-form claim
# left the header anchor green while the row half fired with a
# malformed empty-phase message). Two fixes: the derivation accepts
# any P<N>.<NN> phase form, and an empty derivation fails LOUD
# ("phase claim not found") instead of degrading the anchors.
ph=$(grep -oE 'P0 through P[0-9]+\.[0-9]+' README.md | grep -oE 'P[0-9]+\.[0-9]+' | head -1)
if [ -z "$ph" ]; then
  echo "HIT [currency] README.md: phase claim not found (expected 'P0 through P<N>.<NN>')"
  fail=1
else
  ck docs/history/STATUS_HISTORY.md "Phase ledger P0–$ph" "phase-ledger header (STATUS_HISTORY)"
  if ! grep -qFe "| $ph |" -e "| $ph/" -e "/$ph |" docs/history/STATUS_HISTORY.md; then
    echo "HIT [currency] docs/history/STATUS_HISTORY.md: missing phase-ledger row for $ph"
    fail=1
  fi
fi

# 2026-12-02 (r318): the two evidence-index archives join the phase-ledger
# anchor set. The r313 block gated STATUS_HISTORY's ledger, but
# TESTING_HISTORY (the per-phase validation record) and MIGRATION_HISTORY
# (the phase evidence table) each froze at the P6.37 era through NINE
# later phases (P6.38-P6.52, fourteen days: certs 25zb-32) with nothing
# firing -- the same r306 freeze class the r313 block was cut from, left
# half-closed because its other two members were never anchored. The
# living docs keep claiming them as complete archives (TESTING-arc: "The
# per-phase validation ledger archive"; MIGRATION-arc §6: "Every
# phase's evidence bank ... is archived"), so a frozen archive is a
# false claim on main. Same derivation as r313 (the README phase claim);
# the row patterns cover every form the archive conventions produce:
# a dedicated cell ("| P6.NN |"), a cell with descriptor ("| P6.NN ..."),
# and both fold directions ("| P6.NN/P6.MM ...", ".../P6.NN ...").
# The trailing-space forms are byte-safe against phase-number prefix
# collisions ("P6.5 " never matches "| P6.52 |": the next byte is a
# digit, not a space).
if [ -n "$ph" ]; then
  for arc in docs/history/TESTING_HISTORY.md docs/history/MIGRATION_HISTORY.md; do
    if ! grep -qFe "| $ph |" -e "| $ph " -e "| $ph/" -e "/$ph |" -e "/$ph " "$arc"; then
      echo "HIT [currency] $arc: no row for phase $ph (the evidence index froze behind the README phase claim)"
      fail=1
    fi
  done
fi

# 2026-12-02 (r322): the changelog joins the phase-anchor set -- the
# LAST ungated member of the r306 freeze class. CHANGELOG.md froze at
# the cert32 cut with its only phase entry P6.49 while the ledger moved
# on: P6.50/P6.51 (phase 4 closed EMPTY, phase 5 arithmetically closed,
# r289-r292) and P6.52 (fourteen close-out increments, r308-r321) had
# zero mentions -- while its own header promises "Every certified
# release and closed phase, newest first" and the README map claims
# "per-cert and per-phase entries", so a frozen changelog is a false
# claim on main. Same derivation as r313/r318 (the README phase
# claim); the entry pattern covers every heading form the changelog
# conventions produce: a phase entry ("## P6.NN ..."), a fold
# ("## P6.NN/P6.MM ..."), and the cert/leg heading forms that embed
# the phase ("## rel/... -- P6.NN: ...", "## rNNN -- P6.NN: ...").
# The [^0-9] boundary is byte-safe against phase-number prefix
# collisions ("P6.5" never matches "P6.52": the next byte is a digit).
if [ -n "$ph" ]; then
  ph_re=$(printf '%s' "$ph" | sed 's/[.]/\\./g')
  if ! grep -qE "^## .*${ph_re}([^0-9]|$)" CHANGELOG.md; then
    echo "HIT [currency] CHANGELOG.md: no entry heading for phase $ph (the changelog froze behind the README phase claim)"
    fail=1
  fi
fi

# 2026-12-02 (r323): the current-state doc joins the phase-anchor set.
# STATUS-arc.md froze at the cert32 cut through TWO closed phases and
# the whole P6.52 arc (zero P6.50/51/52 mentions) while its own
# header claims cert32 currency and the Project-status section
# presented P6.49 as the last delivery -- the same r306 freeze class
# on the LIVING headline doc a reader checks first (the r318
# content-truth pass could not catch it: every claim the doc made was
# true against its artifacts; the defect is missing record, not false
# value). A prose doc takes the prose anchor: the current phase
# derived from the README claim must be MENTIONED in the doc. A
# current-state doc current through phase N names phase N; a doc
# frozen behind it does not.
if [ -n "$ph" ]; then
  if ! grep -qF "$ph" docs/STATUS-arc.md; then
    echo "HIT [currency] docs/STATUS-arc.md: current phase $ph not mentioned (the current-state doc froze behind the README phase claim)"
    fail=1
  fi
fi

# 2026-12-02 (r324): the phase-anchor family's LAST uncovered direction --
# the ledger running AHEAD of the claim. The r313 block catches a claim
# with no ledger row (claim ahead, row missing); nothing caught the
# inversion -- a ledger row for a phase BEYOND the README claim (row
# appended, claim never bumped): the advertised span "P0 through
# P6.52" would be false while every r313-family anchor stays green,
# because they all derive FROM the claim. The ledger's row-leading
# phase cells are its span of record (row prose may legitimately
# mention hypothetical future phases -- the r322/r323 control
# descriptions say "bumped P6.53" -- so only the leading cells count;
# the fold second member is included: a P6.53/P6.54 fold is a P6.54
# row). The maximum row phase must not exceed the claim.
if [ -n "$ph" ]; then
  maxrow=$(sed -n 's/^| \(P[0-9][0-9./P]*\).*/\1/p' docs/history/STATUS_HISTORY.md \
    | grep -oE 'P[0-9]+\.[0-9]+' | sed 's/^P//' | sort -t. -k1,1n -k2,2n | tail -1)
  if [ -n "$maxrow" ]; then
    mmaj=${maxrow%%.*}; mmin=${maxrow##*.}
    cmaj=${ph#P}; cmaj=${cmaj%%.*}; cmin=${ph##*.}
    if [ "$mmaj" -gt "$cmaj" ] || { [ "$mmaj" -eq "$cmaj" ] && [ "$mmin" -gt "$cmin" ]; }; then
      echo "HIT [currency] docs/history/STATUS_HISTORY.md: ledger row for phase P$mmaj.$mmin runs AHEAD of the README claim ($ph) -- the advertised phase span is false"
      fail=1
    fi
  fi
fi

# 2026-12-02 (r324): the duplicate-claim-site byte-parity anchor. The
# README quickstart serves the exact canonical CONFIGURATION Step-2
# script (r316 restored the byte-identity and banked a one-time diff --
# but a one-time proof holds nothing; the docs-class-sweep law:
# duplicate claim sites drift unwatched). Both blocks are 61 bytes-
# identical lines (README heredoc body vs the CONFIGURATION fence
# body); a future edit to either side without the other is a
# duplicate-site drift that no structural gate sees. The extraction
# guards against its own vacuity: a renamed/deleted marker on either
# side makes an extraction empty and FAILS (never a silent equal).
qs_r=$(sed -n "/^cat > serve_k3\.sh <<'EOF'$/,/^EOF$/p" README.md | sed '1d;$d')
qs_c=$(sed -n '/^#!\/bin\/bash$/,/> \/root\/serve_full\.log 2>&1$/p' docs/CONFIGURATION-arc.md)
if [ -z "$qs_r" ] || [ -z "$qs_c" ] || [ "$qs_r" != "$qs_c" ]; then
  echo "HIT [currency] README.md: quickstart serve block no longer byte-identical to the canonical CONFIGURATION Step-2 block"
  fail=1
fi

# 2026-12-02 (r325): the duplicate-claim-site parity registry. The
# r318 pass proved the class live: the TQ TTFT-edge band was FALSE at
# all three of its duplicate sites at once -- and the class law
# (docs-class-sweep: duplicate claim sites drift unwatched) says the
# fixed copies are not held together by anything. The registry pins
# the canonical byte form of each multi-site claim at every site
# where it is stated; a later edit that changes one copy without the
# others fails here. Registered claims: the TQ band (3 sites), the
# 103.4 record (4 sites), the fp8-cont TTFT gain (4 sites).
# The TQ derivation members are checked per-number: each site wraps
# the eight-member tuple across different line breaks (byte-parity on
# the full tuple is wrap-fragile), so every signed member must be
# present at every site -- and the band must still DERIVE from the
# members (floor of min/max), so a future re-derivation that updates
# the numbers but forgets the band (the exact r318 defect) fires.
dc_registry='−7…−17 %|README.md docs/CONFIGURATION-arc.md docs/PERFORMANCE-arc.md
103.4 tok/s @ 8K|README.md docs/CONFIGURATION-arc.md docs/PERFORMANCE-arc.md docs/STATUS-arc.md
TTFT −23.3 % at 131072|README.md docs/CONFIGURATION-arc.md docs/STATUS-arc.md docs/PATCHES-arc.md'
while IFS='|' read -r dc_form dc_files; do
  [ -z "$dc_form" ] && continue
  for f in $dc_files; do
    if ! grep -qF "$dc_form" "$f"; then
      echo "HIT [currency] $f: duplicate-claim site no longer carries the canonical byte form '$dc_form' (single-site drift)"
      fail=1
    fi
  done
done <<EOF
$dc_registry
EOF
tq_files="README.md docs/CONFIGURATION-arc.md docs/PERFORMANCE-arc.md"
tq_members="−11.4 −17.0 −7.8 −14.5 −10.3 −15.1 −7.1 −10.1"
tq_plain="11.4 17.0 7.8 14.5 10.3 15.1 7.1 10.1"
for f in $tq_files; do
  for n in $tq_members; do
    if ! grep -qF "$n" "$f"; then
      echo "HIT [currency] $f: TQ TTFT-edge derivation member $n missing (duplicate-site drift)"
      fail=1
    fi
  done
done
tq_sorted=$(printf '%s\n' $tq_plain | sort -n)
tq_min=$(printf '%s\n' "$tq_sorted" | head -1); tq_min=${tq_min%%.*}
tq_max=$(printf '%s\n' "$tq_sorted" | tail -1); tq_max=${tq_max%%.*}
tq_band_ints=$(printf '%s\n' "−7…−17 %" | grep -oE '[0-9]+')
tq_band_min=$(printf '%s\n' "$tq_band_ints" | head -1)
tq_band_max=$(printf '%s\n' "$tq_band_ints" | tail -1)
if [ "$tq_band_min" != "$tq_min" ] || [ "$tq_band_max" != "$tq_max" ]; then
  echo "HIT [currency] this gate: the registered TQ band (−$tq_band_min…−$tq_band_max %) no longer derives from the registered members (floor(min)=$tq_min, floor(max)=$tq_max)"
  fail=1
fi

# 2026-12-04 (r345): the r325 registry extension -- the six unregistered
# root-README duplicate-site figures (the r344 residue census's
# BOUNDARY class), re-censused FULL-TOKEN before registration (the
# curated-net gap law: the walk-era carrier lists MISSED
# release_notes.md:298, external_patches/oneccl/README.md:47,
# PERFORMANCE-arc.md:879/882, CONFIGURATION-arc.md:610/:806 and
# envs.md:113, and named a STATUS-arc 51.16 carrier that holds no
# 51.16 -- the registry is built from the mechanical census, not the
# narrative). Six figures, fourteen byte-stable forms, pinned PER-FILE
# LINE-COUNT, not mere presence: CONFIGURATION carries the defer
# regression at three sites and the MNBT band at three, so a
# presence-only row is blind to intra-file single-site drift (the
# carrier-collision law); the census counts are the pins, and a
# legitimate re-telling that adds or moves a site re-freezes the
# counts consciously. Registered figures: the fp8-default TTFT pair
# (17.25/39.77 s, 6 sites / 3 files); the FP8-AR posture faces (the
# shipped forms differ per site -- "-13 %" at README:294 +
# CONFIGURATION:272/:899 + release_notes:298, "-13.0 %" at the
# oneccl patch README + PERFORMANCE:510 -- so each form is pinned at
# its own censused files) plus the README:108 band, which must still
# DERIVE from the face members (min/max, the r325 TQ derivation
# precedent); the MNBT figures (+8-13 % TTFT / +6.8 % KV); the
# long-context defer figure (51.16 s + 1580/1599 ms); the defer
# regression (+4.2 s -- the reports-corpus "+4.2 s" at mxfp8-k0:226 is
# a DIFFERENT measured figure with a coincident value, bank-ward
# traced by r293's decomposition check, never a registry site); and
# the boot-day-free pool concept (README:132-133, CONFIG:69/:610 --
# the third site, the kv guide's pinned sentence, is held by r293's
# PROSE_PINS and is NOT re-pinned here: the no-duplicate law; the
# relation is held across all three files by r293 + this registry
# together). CHANGELOG narrative mentions are history records, not
# claim sites (the r325 convention); docs/history/* era notes
# likewise.
dc_registry2='17.25|README.md:1 docs/CONFIGURATION-arc.md:2 docs/PERFORMANCE-arc.md:3
39.77|README.md:1 docs/CONFIGURATION-arc.md:2 docs/PERFORMANCE-arc.md:3
−13 %|README.md:2 docs/CONFIGURATION-arc.md:2 docs/release_notes.md:1
−8.2 %|README.md:1 docs/CONFIGURATION-arc.md:2 docs/release_notes.md:1 external_patches/oneccl/README.md:1 docs/PERFORMANCE-arc.md:1
−3.8 %|README.md:1 docs/CONFIGURATION-arc.md:2 external_patches/oneccl/README.md:1 docs/PERFORMANCE-arc.md:1
−4.6 %|README.md:1 docs/CONFIGURATION-arc.md:1 external_patches/oneccl/README.md:1 docs/PERFORMANCE-arc.md:1
−13.0 %|external_patches/oneccl/README.md:1 docs/PERFORMANCE-arc.md:1
−3.8…−13 %|README.md:1
+8–13 %|README.md:1 docs/CONFIGURATION-arc.md:3 docs/PERFORMANCE-arc.md:1
+6.8 %|README.md:1 docs/CONFIGURATION-arc.md:3 docs/PERFORMANCE-arc.md:2
51.16|README.md:1 docs/CONFIGURATION-arc.md:2 docs/PERFORMANCE-arc.md:1
1580/1599|README.md:1 docs/CONFIGURATION-arc.md:2
+4.2 s|README.md:1 docs/CONFIGURATION-arc.md:3 docs/envs.md:1
boot-day free|README.md:1 docs/CONFIGURATION-arc.md:2'
while IFS='|' read -r dc2_form dc2_specs; do
  [ -z "$dc2_form" ] && continue
  for dc2_spec in $dc2_specs; do
    dc2_f=${dc2_spec%:*}
    dc2_want=${dc2_spec##*:}
    dc2_have=$(grep -cF -- "$dc2_form" "$dc2_f" || true)
    if [ "$dc2_have" != "$dc2_want" ]; then
      echo "HIT [currency] $dc2_f: r345 registry form '$dc2_form' line-count $dc2_have != pinned $dc2_want (duplicate-site drift on a multi-site figure)"
      fail=1
    fi
  done
done <<EOF
$dc_registry2
EOF
# the README FP8-AR band must still derive from the face members
# (min/max over the four shipped faces; a member re-telling that
# forgets the band -- the exact r318 defect class -- fails here).
# The extraction anchors on the stable prose around the band and
# FAILS LOUD on an empty extraction (never a silent equal).
ar_members='13 8.2 3.8 4.6'
ar_sorted=$(printf '%s\n' $ar_members | sort -n)
ar_min=$(printf '%s\n' "$ar_sorted" | head -1)
ar_max=$(printf '%s\n' "$ar_sorted" | tail -1)
ar_line=$(grep -F 'every face' README.md | head -1)
# the band form is "min…−max" -- a U+2212 rides between the ellipsis
# and the max, so the first-cut pattern '[0-9.]+…[0-9.]+' (digits
# demanded adjacent to the ellipsis) could never match; strip the
# segment after the anchor, then take its number tokens
ar_seg=$(printf '%s' "$ar_line" | sed -n 's/^.*every face //; s/).*$//p')
ar_count=$(printf '%s' "$ar_seg" | grep -oE '[0-9.]+' | wc -l)
if [ -z "$ar_line" ] || [ -z "$ar_seg" ] || [ "$ar_count" -ne 2 ]; then
  echo "HIT [currency] README.md: the FP8-AR band extraction came up empty or malformed (the 'every face' anchor or the band form was edited)"
  fail=1
else
  ar_band_min=$(printf '%s' "$ar_seg" | grep -oE '[0-9.]+' | head -1)
  ar_band_max=$(printf '%s' "$ar_seg" | grep -oE '[0-9.]+' | tail -1)
  if [ "$ar_band_min" != "$ar_min" ] || [ "$ar_band_max" != "$ar_max" ]; then
    echo "HIT [currency] README.md: the FP8-AR band ($ar_band_min…$ar_band_max) no longer derives from the face members (min=$ar_min, max=$ar_max)"
    fail=1
  fi
fi

# 2026-12-02 (r329): the record-span sync. The three follower records
# froze behind the canonical ledger: r322-r328 extended the
# STATUS_HISTORY row seven times while the CHANGELOG P6.52 entry kept
# its "(r308–r321)" heading span and both evidence-index archive rows
# kept "(r308–r318)" -- the r306 freeze class INSIDE the history
# docs: the r313/r318/r322 anchors pin row/entry EXISTENCE for the
# current phase, nothing pins the SPAN, so the followers drift
# silently behind the canonical record. The canonical is the ledger
# row (extended every increment by convention); the span of record
# is the max rNNN among that row's BANK PATHS -- prose mentions are
# immune (the row's own control descriptions may legitimately name
# hypothetical future legs, the r324a leading-cell lesson applied
# here: the first cut of this block derived from all prose rNNN
# tokens and the clean state false-fired on the row's own "r330"
# control description) -- and every follower record must carry that
# increment: the CHANGELOG phase entry (the whole section under its
# heading), the TESTING_HISTORY row, and the MIGRATION_HISTORY row.
# An increment that extends the canonical row without re-telling all
# three followers fails here; a ledger row with no bank-path rNNN
# fails LOUD (the naming law gives every leg an rNNN bank).
if [ -n "$ph" ]; then
  ph_re2=$(printf '%s' "$ph" | sed 's/[.]/\\./g')
  ledger_row=$(grep -Fe "| $ph |" -e "| $ph " -e "| $ph/" -e "/$ph |" -e "/$ph " docs/history/STATUS_HISTORY.md || true)
  span_max=$(printf '%s\n' "$ledger_row" | grep -oE 'results/[0-9]{4}-[0-9]{2}-[0-9]{2}-p[0-9]+[a-z0-9]*-r[0-9]{3}-[a-z0-9-]+/' | grep -oE 'r[0-9]{3}' | cut -c2- | sort -n | tail -1)
  if [ -z "$span_max" ]; then
    echo "HIT [currency] docs/history/STATUS_HISTORY.md: phase $ph ledger row carries no rNNN bank paths (span derivation empty)"
    fail=1
  else
    cl_head=$(grep -nE "^## .*${ph_re2}([^0-9]|$)" CHANGELOG.md | head -1 | cut -d: -f1)
    cl_span=""
    [ -n "$cl_head" ] && cl_span=$(tail -n +"$cl_head" CHANGELOG.md | awk 'NR > 1 && /^## / {exit} {print}')
    # here-string, NOT a pipe: grep -q exits at the first match and a
    # piped printf then takes SIGPIPE on the unread remainder, which
    # pipefail surfaces as 141 -- a false HIT the r350 close-out
    # caught live once the section outgrew the 64KiB pipe buffer
    # (68,860 bytes; ~63.6KiB at r349). The here-string hands grep a
    # fully-written temp file: no pipe, no SIGPIPE, grep's own status.
    if ! grep -qF "r$span_max" <<< "$cl_span"; then
      echo "HIT [currency] CHANGELOG.md: phase $ph entry does not carry the ledger's max increment r$span_max (the changelog span froze behind the canonical ledger)"
      fail=1
    fi
    for arc in docs/history/TESTING_HISTORY.md docs/history/MIGRATION_HISTORY.md; do
      arc_row=$(grep -Fe "| $ph |" -e "| $ph " -e "| $ph/" -e "/$ph |" -e "/$ph " "$arc" || true)
      # the same here-string form (the rows grow every increment; the
      # r350 SIGPIPE law applies to both arms before they outgrow the
      # pipe buffer too -- the STATUS row is already at ~55KiB)
      if ! grep -qF "r$span_max" <<< "$arc_row"; then
        echo "HIT [currency] $arc: phase $ph row does not carry the ledger's max increment r$span_max (the evidence index froze behind the canonical ledger)"
        fail=1
      fi
    done
  fi
fi

# 2026-12-02 (r331): the era-phrase ban list. The r328 current-state sweep
# claimed "the twelve main docs carry era tokens ONLY in the three
# legitimate residue classes" -- but that claim was held by nothing, and
# the r328 sweep's own census display truncated hit lines at ~120 chars,
# hiding the matching token behind a visible cert32 prefix: EIGHT
# era-framing sites survived the sweep misclassified as current-cert
# mentions (found by the r331 match-token re-census). This block holds
# the class: each banned byte form is an era-framing phrase this corpus
# has fixed at a real site (cited); any reappearance in the twelve main
# docs fails here. The residue classes (bank paths, tool file names, the
# gated superseded-boundary section, cert32 itself, the post-cert32 arc
# name) do not contain any banned form -- verified at write time.
r331_docs="README.md docs/CONFIGURATION-arc.md docs/PERFORMANCE-arc.md docs/TESTING-arc.md docs/STATUS-arc.md docs/PATCHES-arc.md docs/MIGRATION-arc.md docs/MX-RESEARCH-arc.md docs/envs.md docs/README.md docs/reports/README.md docs/reports/METHODOLOGY.md"
r331_bans='behavior byte-for-byte|the equivalence phrase (README/CONFIGURATION/MIGRATION, 4 sites fixed r331)
= cert31 +|the content lineage chain (MIGRATION, fixed r331)
on cert28 |the wheel-era attribution (MX-RESEARCH, fixed r331)
cert29 freezes|the freeze attribution (MX-RESEARCH, fixed r331)
shipped cert2|the era ship stamps (README, fixed r331)
cert30 page-64|the fix-attribution era stamp (MIGRATION, fixed r331)
cert31 reroute|the fix-attribution era stamp (MIGRATION, fixed r331)
for cert29|the wheel-span era range (CONFIGURATION, fixed r331)'
while IFS='|' read -r ban_form ban_why; do
  [ -z "$ban_form" ] && continue
  for f in $r331_docs; do
    if grep -qF "$ban_form" "$f"; then
      echo "HIT [currency] $f: banned era-phrase '$ban_form' present ($ban_why)"
      fail=1
    fi
  done
done <<EOF
$r331_bans
EOF

# --- 2026-12-02 (r332): the PATCHES stamp/heading/prose current-state laws.
# Defect class: the r328 PATCHES restatement stopped at the fp8_cont entry --
# six origin-cert stamps (cert8 x2, cert12+, cert16+, cert18, cert19), five
# heading origin-cert parens, and three prose origin-cert mentions survived
# in the tq / Layer-3 / oneCCL entries while the r328 record claimed every
# stamp restated. The r331 census net (cert5/cert6/cert2x/cert3x only) never
# covered cert3-cert19, so they survived that sweep too -- a curated token
# net repeats the display-truncation trap one level up. Three derivable
# laws, immune to future forms no byte-ban list can enumerate:
#   (a) every '- **Cert**:' stamp states **cert32** or is the '---'
#       probe/tooling form; an empty stamp derivation fails LOUD (r314);
#   (b) no PATCHES heading carries an origin-cert paren -- '(cert32)' and
#       the r328 prose paren are the allowed forms;
#   (c) every other certNN token (NN != 32) in PATCHES must sit on a
#       legitimate residue-class line: a results/ bank path, a CHANGELOG
#       provenance pointer, or a *_certNN.sh tool name.
r332_patches="docs/PATCHES-arc.md"
r332_stamp_n=$(grep -cE '^- \*\*Cert\*\*:' "$r332_patches" || true)
if [ "$r332_stamp_n" -eq 0 ]; then
  echo "HIT [currency] $r332_patches: zero Cert stamp lines derived (vacuous -- r314 family)"
  fail=1
fi
while IFS= read -r sline; do
  echo "HIT [currency] $r332_patches: Cert stamp does not state the current release:"
  echo "    $sline"
  fail=1
done < <(grep -E '^- \*\*Cert\*\*:' "$r332_patches" | grep -vE '(\*\*cert32\*\*|^- \*\*Cert\*\*: —)' || true)
while IFS= read -r hparen; do
  echo "HIT [currency] $r332_patches: heading carries an origin-cert paren: ($hparen)"
  fail=1
done < <(grep -E '^#' "$r332_patches" | grep -oE '\(cert[0-9]+(/[a-z0-9]+)*\)' | grep -v '^(cert32)$' || true)
while IFS= read -r pline; do
  echo "HIT [currency] $r332_patches: origin-cert token outside the residue classes:"
  echo "    $pline"
  fail=1
done < <(grep -nE 'cert(3[01]|[12][0-9]|[1-9])\b' "$r332_patches" | grep -vE '(results/|CHANGELOG|_cert[0-9]+\.sh)' || true)

# --- 2026-12-02 (r333): the reports-corpus current-state laws. The eleven
# generated data pages (docs/reports/*.md minus README/METHODOLOGY -- the
# p139_report.py corpus) were the last main-doc surface still leading with
# cert31 as the image of record: the r331/r332 sweeps covered the twelve
# main docs (reports/README + METHODOLOGY among them) but never the data
# pages, and the data pages are generator-owned, so the fix is
# generator-side (P139_CURRENT=1 emits the current-release forms; the
# flag-off regen is byte-identical to the pre-r333 tree, the law-10 oracle
# banked with r333). These laws hold the REGENERATED bytes; four derivable
# laws plus the eliminated-class bans, immune to future forms no byte list
# can enumerate:
#   (a) every '| Engine |' identity row states the current release image
#       (cert32), exactly one row per data page -- an empty or short
#       derivation fails LOUD (the r314 vacuity family);
#   (b) no markdown heading (## and deeper) carries an origin-cert token;
#   (c) no bold segment carries an origin-cert token (the headline and
#       fix-attribution stamp class);
#   (d) no '(rN, certNN)' provenance paren names an origin cert;
#   (e) zero '-era ' suffix tokens and zero 'Era note' labels (the two
#       eliminated era classes -- byte bans, zero tolerance).
r333_pages=$(ls docs/reports/*.md | grep -vE '(README|METHODOLOGY)\.md$')
r333_page_n=$(printf '%s\n' "$r333_pages" | wc -l)
r333_engine_n=$(grep -h '^| Engine |' $r333_pages | wc -l)
if [ "$r333_page_n" -eq 0 ] || [ "$r333_engine_n" -ne "$r333_page_n" ]; then
  echo "HIT [currency] docs/reports: Engine-row derivation $r333_engine_n vs $r333_page_n data pages (vacuous -- r314 family)"
  fail=1
fi
while IFS= read -r eline; do
  echo "HIT [currency] docs/reports: Engine row does not state the current release:"
  echo "    $eline"
  fail=1
done < <(grep -h '^| Engine |' $r333_pages | grep -v 'v0.30.0-b70-cert32' || true)
while IFS= read -r hline; do
  echo "HIT [currency] ${hline%%:*}: heading carries an origin-cert token:"
  echo "    $hline"
  fail=1
done < <(grep -nE '^##' $r333_pages | grep -E 'cert(3[01]|[12][0-9]|[1-9])\b' || true)
while IFS= read -r bline; do
  echo "HIT [currency] ${bline%%:*}: bold segment carries an origin-cert token:"
  echo "    $bline"
  fail=1
done < <(grep -nE '\*\*[^*]*cert(3[01]|[12][0-9]|[1-9])\b[^*]*\*\*' $r333_pages || true)
while IFS= read -r rline; do
  echo "HIT [currency] ${rline%%:*}: provenance paren names an origin cert:"
  echo "    $rline"
  fail=1
done < <(grep -nE '\(r[0-9]+, cert(3[01]|[12][0-9]|[1-9])\b' $r333_pages || true)
while IFS= read -r xline; do
  echo "HIT [currency] ${xline%%:*}: eliminated era class reintroduced ('-era ' / 'Era note'):"
  echo "    $xline"
  fail=1
done < <(grep -nE '(-era |Era note)' $r333_pages || true)

# --- 2026-12-02 (r334): the nine-doc full-net certNN carrier law. The
# r331 sweep covered these nine main docs with a CURATED cert net
# (cert5/cert6/cert2x/cert3x + the era words); the r332 lesson -- a
# curated token net repeats the display-truncation trap one level up --
# left every other certNN token unswept on the docs outside PATCHES
# (r332) and the reports corpus (r333). The r334 full-net census over
# the nine found one survivor of the r331 fix-attribution class: the
# CONFIGURATION deferral paren naming its proof by origin certs
# ("cert4 gate: ... byte-class-identical to cert3") with no evidence
# carrier on its lines -- fixed with the technical fact + the gate bank
# (byte-for-byte the pre-hunk posture, DEFER_ENV_ABSENT=0; evidence
# results/2026-10-31-p65-cert4/), lossless (that bank's VERDICT + the
# CHANGELOG cert4 entry hold the origin). The law: every origin-cert
# token in the nine docs must sit on a line carrying a legitimate
# evidence carrier -- a results/ bank path (literal or the established
# `…-pNNN` shorthand cite), a CHANGELOG pointer, or a *_certNN.sh tool
# name -- or inside the superseded-boundary paragraph (the do-not-serve
# warning + lineage-pointer section, extracted by its anchor; anchor
# loss drops the exemption and fails loud on the boundary's own
# tokens). Doc-set members must exist; a missing member fails loud
# (the r314 vacuity family).
r334_docs="README.md docs/CONFIGURATION-arc.md docs/PERFORMANCE-arc.md docs/TESTING-arc.md docs/STATUS-arc.md docs/MIGRATION-arc.md docs/MX-RESEARCH-arc.md docs/envs.md docs/README.md"
for r334_d in $r334_docs; do
  if [ ! -f "$r334_d" ]; then
    echo "HIT [currency] r334: doc-set member missing: $r334_d (vacuous -- r314 family)"
    fail=1
  fi
done
r334_exempt=$(awk '/^Superseded images:/{f=1} f{print} f&&/^$/{exit}' docs/CONFIGURATION-arc.md 2>/dev/null || true)
while IFS= read -r cline; do
  r334_txt=${cline#*:*:}
  case "$r334_exempt" in
    *"$r334_txt"*) ;; # the superseded-boundary paragraph -- legitimate
    *)
      echo "HIT [currency] ${cline%%:*}: origin-cert token with no evidence carrier on its line:"
      echo "    $cline"
      fail=1
      ;;
  esac
done < <(grep -nE 'cert(3[01]|[12][0-9]|[1-9])\b' $r334_docs 2>/dev/null | grep -vE '(results/|CHANGELOG|_cert[0-9]+\.sh|…-p[0-9])' || true)

# --- 2026-12-02 (r335): the release-notes index laws. docs/release_notes.md,
# the per-release index, was never in any census doc set (r331 twelve,
# r332 PATCHES, r333 reports, r334 nine) and carried no gate anchor at
# all (zero check_currency mentions; the generic "Certified release:"
# block does not match its header phrasing). The r335 audit found the
# doc's own superseded-marker convention applied to only 4 of its 22
# superseded entries -- the marker-adding had stopped at the cert26
# boundary, so a reader scanning an old entry could not tell superseded
# from current except by position. All 18 backfilled (the standalone
# marker form, each naming its immediate successor + the successor's
# ship date), and the class is held by three derivable laws over the
# doc, all keyed to the tag-derived $latest so a future cert cut that
# forgets the doc fails loud:
#   (a) the currency header names the latest tag;
#   (b) the first (newest) release heading names the latest tag, its
#       section carries the Current marker, and carries NO Superseded
#       marker (current + superseded = self-contradiction);
#   (c) every other release section carries a Superseded marker
#       (section-scoped: heading to next heading). A missing file or
#       zero release headings fails LOUD (the r314 vacuity family).
r335_rn=docs/release_notes.md
if [ ! -f "$r335_rn" ]; then
  echo "HIT [currency] $r335_rn: the release-notes index is missing (vacuous -- r314 family)"
  fail=1
else
  if ! grep -qF "release is **\`$latest\`**" "$r335_rn"; then
    echo "HIT [currency] $r335_rn: the currency header does not name $latest"
    fail=1
  fi
  r335_n=$(grep -c '^## rel/' "$r335_rn" || true)
  if [ "$r335_n" -eq 0 ]; then
    echo "HIT [currency] $r335_rn: zero release headings (vacuous -- r314 family)"
    fail=1
  else
    r335_first=$(grep '^## rel/' "$r335_rn" | head -1)
    case "$r335_first" in
      "## $latest "*) ;;
      *)
        echo "HIT [currency] $r335_rn: the newest release heading is not the current release:"
        echo "    $r335_first"
        fail=1 ;;
    esac
    while IFS= read -r mline; do
      echo "HIT [currency] $r335_rn: release section violates the marker convention:"
      echo "    $mline"
      fail=1
    done < <(awk '
      /^## rel\// {
        if (sect != "") {
          if (in_first) {
            if (sup) print "current section carries a Superseded marker: " sect
            if (!cur) print "current section lacks the Current marker: " sect
          } else if (!sup) {
            print "superseded section lacks its Superseded marker: " sect
          }
        }
        in_first = (sect == "")
        sect = $0; sup = 0; cur = 0
      }
      /Superseded by/ { sup = 1 }
      /Current certified release/ { cur = 1 }
      END {
        if (sect != "") {
          if (in_first) {
            if (sup) print "current section carries a Superseded marker: " sect
            if (!cur) print "current section lacks the Current marker: " sect
          } else if (!sup) {
            print "superseded section lacks its Superseded marker: " sect
          }
        }
      }
    ' "$r335_rn")
  fi
fi

# --- 2026-12-03 (r336): the reports chart+table laws. The owner's chart/table
# MAJOR DIRECTIVE (deep analysis of all line graphs and table values in
# docs/reports) found three real defect classes the structure gates
# never see: (1) 11 markers rendered BELOW the x-axis in 4 queue charts
# -- the derived added-wait goes negative at the 1K rung and the
# zero-anchored axis cut them out of the plot ("broken line graphs");
# (2) the queue companion table signed its cells with a literal '+'
# OUTSIDE the format spec, so negative deltas rendered "+-0.3 s"
# (malformed table values); (3) two comparison sections drew charts
# whose labeled values existed in NO table on the same page -- the
# gemma FP8-vs-W4A16 section had charts + interpretation and no table
# at all, and the qwen overlay charts' qf3 control series was tabulated
# only on the incumbent's own page ("line graphs without table
# values"). All three fixed generator-side (p139_report.py: the signed
# axis floor + y_from_zero=False on the queue charts, the in-spec
# signed cell + the n3 column, the comparison and control tables),
# proven by the law-10 oracle (old-vs-new regen delta = exactly the
# intended 20 files; the HEAD regen byte-identical to the shipped tree)
# and the full-corpus audit (32 findings -> 9 by-design subtable rows;
# 1571/1571 marker<->label bijection). The laws, all derivable so a
# future regen that reintroduces any class fails loud:
#   (a) no "+-" cell bytes anywhere in the reports pages;
#   (b) no chart marker renders below the plot-box bottom axis line;
#   (c) EVERY value label on EVERY chart SVG referenced by a data page
#       traces to a numeric cell in a table on the same page
#       (sign-aware, the label-format tolerance) -- no whitelist: the
#       METHODOLOGY table+chart convention is enforced, a new chart
#       class must ship its table;
#   (d) every page with a queue chart carries the n2/n3/n4/n8
#       companion-table header;
#   (e) the two r336 tables exist (the comparison + control headers).
# The corpus is pinned: 11 data pages, 200 chart SVGs -- a regen that
# changes either count fails loud until the gate is consciously
# repinned (the r314 vacuity family).
r336_pages=$(ls docs/reports/*.md 2>/dev/null | grep -vE '(README|METHODOLOGY)\.md$' | sort)
r336_np=$(printf '%s\n' "$r336_pages" | grep -c . || true)
if [ "$r336_np" -ne 11 ]; then
  echo "HIT [currency] r336: data-page derivation is $r336_np, expected 11 (vacuous -- r314 family)"
  fail=1
fi
r336_nsvg=$(ls docs/reports/charts/*.svg 2>/dev/null | wc -l)
if [ "$r336_nsvg" -ne 200 ]; then
  echo "HIT [currency] r336: chart corpus is $r336_nsvg SVGs, expected 200"
  fail=1
fi
# --- r337: the README index page displays 8 leaderboard charts the
# r336 walk never reached (it walked the data pages only; the census
# found 59 unc carried labels there -- solo decode/TTFT ladders whose
# values no same-page table held). Fixed generator-side (the ladder
# tables); the walk now includes the README and its absence is LOUD.
r336_rdme=docs/reports/README.md
if [ ! -f "$r336_rdme" ]; then
  echo "HIT [currency] r337: $r336_rdme missing -- the leaderboard carrier walk is vacuous (r314 family)"
  fail=1
fi
for h in "| Config | 1K | 8K | 32K | 64K | 128K |" \
         "| Config | 1K | 8K | 32K | 128K |"; do
  if ! grep -qF "$h" "$r336_rdme" 2>/dev/null; then
    echo "HIT [currency] r337: $r336_rdme: leaderboard ladder-table header absent: $h"
    fail=1
  fi
done
# --- r338: the two summary tables ARE the @ c8 bar charts' carrier
# (the bars sentence names their columns); a regen that drops or
# rewords a summary header would strand every bar label's provenance
# prose while law (c) still passes (it checks cells, not headers).
# Both header rows pinned byte-exact -- the qwen form and the gemma
# form (qwen + " 128K annex |").
r338_hdr="| Report | Precision | MTP | Peak decode (solo) | Per-user @ c8, 8K | Agg @ c8, 8K | Tokens/hr @ c8 | TTFT max @ c8 (s) | Chat capacity (8K) | Outcome |"
# -x: WHOLE-line match -- the gemma header line is the qwen form + a
# suffix, so a plain substring grep would stay green when only the
# qwen header is gone (the r337 C2 collision class, fixed pre-run)
if ! grep -qx -F "$r338_hdr" "$r336_rdme" 2>/dev/null; then
  echo "HIT [currency] r338: $r336_rdme: summary-table header absent (qwen form): $r338_hdr"
  fail=1
fi
if ! grep -qx -F "$r338_hdr 128K annex |" "$r336_rdme" 2>/dev/null; then
  echo "HIT [currency] r338: $r336_rdme: summary-table header absent (gemma form): $r338_hdr 128K annex |"
  fail=1
fi
r337_walk=$(printf '%s\n%s\n' "$r336_pages" "$r336_rdme")
while IFS= read -r m; do
  while IFS= read -r h; do
    echo "HIT [currency] $m: malformed signed table cell ('+-' bytes):"
    echo "    $h"
    fail=1
  done < <(grep -n -- '+-' "$m" 2>/dev/null || true)
done <<< "$r337_walk"
if ! python - "$r337_walk" <<'PYR336'
import glob
import os
import re
import sys

pages = [p.strip().replace("\\", "/") for p in sys.argv[1].split() if p.strip()]
fail = []
AXIS = re.compile(r'<line x1="84" y1="([\d.]+)" x2="816" '
                  r'y2="[\d.]+" stroke="#d0d5dd"')
NUM = re.compile(r"^[+-]?\d+(?:\.\d+)?")
LBL = re.compile(r'<text x="[\d.]+" y="[\d.]+" font-size="10" '
                 r'fill="#[0-9a-f]{6}" text-anchor="middle" '
                 r'font-weight="600">([^<]*)</text>')
REF = re.compile(r"!\[[^\]]*\]\(charts/([^)]+)\)")

# (b) no marker below the plot-box bottom axis line, any chart class
for q in sorted(glob.glob("docs/reports/charts/*.svg")):
    s = open(q, encoding="utf8").read()
    m = AXIS.search(s)
    if not m:
        continue          # categorical bar chart: no line-series markers
    ybot = float(m.group(1))
    for cm in re.finditer(r'<circle cx="[\d.]+" cy="([\d.]+)" r="4\.[24]"', s):
        if float(cm.group(1)) > ybot:
            fail.append(q + ": circle marker below the bottom axis line "
                        "(y=" + cm.group(1) + " > " + m.group(1) + ")")
    for rm in re.finditer(r'<rect x="[\d.]+" y="([\d.]+)" width="9"', s):
        if float(rm.group(1)) + 4.5 > ybot:
            fail.append(q + ": square marker below the bottom axis line")
    for pm in re.finditer(r'<polygon points="([^"]+)"', s):
        ys = [float(t.split(",")[1]) for t in pm.group(1).split()]
        cy = ((ys[0] + ys[1]) / 2 + 0.5 if len(ys) == 3
              else (min(ys) + max(ys)) / 2)
        if cy > ybot:
            fail.append(q + ": polygon marker below the bottom axis line")

for pg in pages:
    if not os.path.isfile(pg):
        fail.append(pg + ": page missing from the carrier walk "
                    "(vacuous -- r314 family)")
        continue
    md = open(pg, encoding="utf8").read()
    # (c) every chart label traces to a same-page table cell
    uni = set()
    for ln in md.splitlines():
        if not ln.startswith("|"):
            continue
        for cell in ln.split("|")[1:-1]:
            mm = NUM.match(cell.strip().replace(",", ""))
            if mm:
                uni.add(round(float(mm.group(0)), 3))
    for ref in REF.finditer(md):
        ch = ref.group(1)
        p = "docs/reports/charts/" + ch
        if not os.path.isfile(p):
            fail.append(pg + ": referenced chart missing: " + ch)
            continue
        s = open(p, encoding="utf8").read()
        for lm in LBL.finditer(s):
            lab = lm.group(1).replace(",", "")
            mm = NUM.match(lab)
            if not mm:
                fail.append(pg + ": chart " + ch + ": unparseable label " + lab)
                continue
            v = float(mm.group(0))
            tol = 0.051 if "." in lab else 0.51
            if not any(abs(t - v) <= tol for t in uni):
                fail.append(pg + ": chart " + ch + ": label " + lab +
                            " absent from every table on the page")
    # (d) the queue companion-table columns cover every chart line
    if re.search(r"charts/[a-z0-9.-]*_queue_ctx\.svg", md) and \
            "| Context | added wait @ n2 | @ n3 | @ n4 | @ n8 |" not in md:
        fail.append(pg + ": queue chart present but the n2/n3/n4/n8 "
                    "companion-table header is absent")

# (e) the two r336 tables exist
for p, hdr, what in [
        ("docs/reports/gemma-4-31b-kv-cache-dtype.md",
         "| Lane | Context (K) | TTFT solo (s) | Speed solo (tok/s) |",
         "the FP8-vs-W4A16 comparison table"),
        ("docs/reports/qwen3.8-27b-fp8-kv-cache-dtype.md",
         "| Context (K) | Solo speed n1 (tok/s) | TTFT solo n1 (s) | "
         "Agg @ c8 (tok/s) | Worst-user TTFT @ c8 (s) |",
         "the qf3 control table")]:
    if not os.path.isfile(p):
        fail.append("r336: " + p + " missing (vacuous -- r314 family)")
    elif hdr not in open(p, encoding="utf8").read():
        fail.append(p + ": " + what + " header absent")

for f in fail:
    print("HIT [currency] " + f)
sys.exit(1 if fail else 0)
PYR336
then
  fail=1
fi

# 2026-12-03 (r342): the bank-digest law. The deep-truth sweep names the
# evidence chain "results/ banks + SHA256SUMS + rig artifacts" -- but at
# the r342 discovery NOTHING standing verified a single banked digest
# (no gate or instrument touched SHA256SUMS; the census found 156
# listed lines whose digest no longer equals the tree bytes plus 17
# unresolvable ones, every one since classified). The standing verifier
# re-derives the whole state every push: every listed line digests to
# its listed value (or carries a frozen classified-exception pin whose
# CURRENT bytes must not drift -- redaction-born, the one documented
# post-SUMS amendment, rerun overwrites, pre-final cuts, self-listing
# SUMS), every unresolvable line is the classified rig-homed/stale
# class, and every VERDICT bank dated >= the 2026-11-11 law-10
# convention carries a SHA256SUMS (the 16 coverage gaps r342 closed).
# Bank bytes are immutable: the tool never edits a digest to pass --
# it compares against the frozen classification and fails loudly on
# anything new.
if ! python tools/ar/r342_bank_digests.py; then
  echo "HIT [currency] r342: bank-digest verify FAILED (details above)"
  fail=1
fi

# 2026-12-04 (r346): the guide-corpus value-block freeze. The r346 discovery
# census walked every figure token across the 41 fork-owned md docs OUTSIDE
# the r293-walked corpus (2017 occurrences): every one anchors to a walked
# page, a banked artifact byte, or a law byte -- the guide corpus is fully
# evidence-anchored. But NOTHING standing watched a single guide-doc value
# site: docs/reports is generator-backed (r293 re-derives each run), the
# guides are hand-told -- a digit could rot silently (the r318 defect
# class). The standing law freezes every figure-bearing table block and
# prose paragraph (anchor + sha256 + count; the per-file BLOCK COUNT and
# the pinned file set are the outer arms): any edit inside a block, any
# block added/removed, any rewritten header, any new fork-owned doc
# carrying figures fires. Re-tellings re-freeze consciously (r342
# convention). Deliberate overlap with the r325/r345 registries (form-level
# relation watches) and the anchor laws: both fire on the same tamper, each
# on its own bytes (the r343 co-fire precedent).
if ! python tools/ar/r346_guide_digests.py; then
  echo "HIT [currency] r346: guide-block verify FAILED (details above)"
  fail=1
fi

# 2026-12-04 (r347): the history-corpus value-block freeze. The one
# fork-owned tracked-markdown class still never value-censused after
# r346: CHANGELOG.md + docs/history/*.md, carved out of r346 as history
# records. The r325 convention holds only the CLAIMS direction (a
# history mention is not a duplicate-site claim); the standing laws on
# these files are presence/consistency watches (phase-ledger rows,
# entry headings, ledger-vs-claim -- the r313/r322/r323/r324 family)
# and pin no VALUE site: a digit in any CHANGELOG bullet or ledger row
# could rot silently (the r318 defect class). The r347 census anchored
# every occurrence; the law freezes every figure-bearing block
# (anchor + sha256 + count; per-file block count and the pinned file
# set as the outer arms). Unlike r346 this corpus is LIVING: the
# newest CHANGELOG bullet, the Standing-state paragraph, and the
# P6.52 rows of the three ledgers are legitimately re-told at every
# close-out -- those re-tells go through the conscious --freeze
# re-splice (the r342 per-bank convention), and --diff proves the pin
# delta is exactly the named living set (the tool's module docstring);
# anything else is a drift to disposition before the push.
if ! python tools/ar/r347_history_digests.py; then
  echo "HIT [currency] r347: history-block verify FAILED (details above)"
  fail=1
fi

# 2026-12-04 (r348): the tool-bytes freeze + the gate-wiring
# decomposition. The r347 close-out census found the last unwatched
# byte surfaces: the gate's own invocation set (a dropped `if !` law
# block is a silent green -- dropping one call defeats that entire law
# forever) and the standing tool bytes themselves (check_currency's
# inline ck() laws, the trio files, the allowlist, the standing
# instruments, the gate-invoked digest tools -- all weakeanable in a
# landed PR with no firing check, the r318 ungated-drift class on the
# most load-bearing bytes in the system). The r348 law sha-freezes the
# standing set and mechanically derives the wiring from check_currency's
# own bytes; legitimate re-freezes go through --freeze with --diff
# naming exactly the docstring's legitimate-move set (r342's sha moves
# at every bank landing -- the chained re-freeze; r347's at every
# records re-tell; check_currency's at every new law wiring).
if ! python tools/ar/r348_gate_wiring.py; then
  echo "HIT [currency] r348: gate-wiring verify FAILED (details above)"
  fail=1
fi

# No doc may present an older tag AS THE certified release:
while IFS= read -r line; do
  f=${line%%:*}
  case "$line" in
    *"Certified release: **\`$latest\`"*) ;;  # the one true mention
    *"Certified release:"*)
      echo "HIT [currency] ${line%%:*}: older tag presented as THE certified release:"
      echo "    $line"
      fail=1 ;;
  esac
done < <(grep -rn "Certified release:" README.md docs/*.md || true)

if [ "$fail" -ne 0 ]; then
  echo "check_currency: STALE — latest certified tag is $latest ($img). Repoint the anchors above."
  exit 1
fi
echo "check_currency: clean ($latest / $img)."
