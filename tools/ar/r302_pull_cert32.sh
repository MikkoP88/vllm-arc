#!/usr/bin/env bash
# r302_pull_cert32.sh -- the r301 cert32 battery bank close-out PULL +
# the law-8 redaction pass (local; runs against the rig read-only).
# Pulls /root/build/p649/cert32_r301 -> results/2026-12-01-p649-cert32-battery-r301/
# under the 100 MB law (size-checked first), verifies the bank against
# its own pre-redaction SHA256SUMS BOTH sides of the wire, then runs the
# byte-exact host-address redaction (the r280/r291 convention: the
# banked serve.logs + any other file carrying the literals gets
# first-three-octets.REDACTED replacements, MSYS-sed-proof because it
# is python bytes-in/bytes-out, newline count asserted per file), and
# finishes with the r280 SHA256SUMS split:
#   SHA256SUMS.rig  = the bank's own manifest, as banked on the rig
#                     (pre-redaction hashes -- the pull anchor)
#   SHA256SUMS     = the same manifest with ONLY the changed files'
#                     entries regenerated post-redaction (order kept)
# then re-verifies every entry (sha256sum -c must be all-OK).
# The per-file occurrence counts print for the REDACTION-*.md note.
#
# Literals: the rig address comes from ARC_RIG (the ssh target; its
# host part IS the rig literal -- law 8: never in tracked bytes, and
# never echoed to a file: this tool prints counts and REDACTED forms,
# never an address). The client literal (the proxy-client source the
# host-side probes' request-origin lines log) is AUTO-DISCOVERED from
# the pre-redaction bank bytes: the one distinct non-rig 10/8 literal.
# Ambiguity (multiple distinct non-rig 10/8) or any unexpected
# 172.16-31/192.168 class REFUSES boot-loud -- nothing is redacted on a
# guess (the cert27 lesson: address classes are found by pattern, and
# ARC_CLIENT_ADDR pins the client explicitly when a refusal says to).
# Refuses while the battery is live: the rig launch log must carry
# R301_GATE_END (R302_ALLOW_PARTIAL=1 overrides -- a failed battery is
# pulled for its failure evidence with the same redaction law).
# Refuses to overwrite an existing local bank dir (banks immutable).
set -euo pipefail
export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0
RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}
CLIENT=${ARC_CLIENT_ADDR:-}
RIGHOST=${RIG#*@}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RBANK=/root/build/p649/cert32_r301
LOG=$RBANK/logs/launch.log
DEST=$REPO/results/2026-12-01-p649-cert32-battery-r301

[ -d "$DEST" ] && { echo "R302_REFUSED ($DEST exists -- banks immutable; move it first)"; exit 1; }

echo "== r302: the cert32 battery bank pull + law-8 redaction"
if [ "${R302_ALLOW_PARTIAL:-0}" != 1 ]; then
  ssh "$RIG" "grep -q '^R301_GATE_END ' '$LOG'" < /dev/null \
    || { echo "R302_REFUSED (no R301_GATE_END in $LOG -- the battery is still live; a failed battery pulls with R302_ALLOW_PARTIAL=1)"; exit 1; }
  echo "R302_GATE_LANDED (R301_GATE_END present)"
fi

echo "== pre-pull integrity (the bank against its own manifest, rig-side)"
COUNTS=$(ssh "$RIG" "cd '$RBANK' && OKN=\$(sha256sum -c SHA256SUMS 2>/dev/null | grep -c ': OK\$' || true); ENT=\$(grep -c . SHA256SUMS || true); echo \"\$OKN/\$ENT\"" < /dev/null)
OKN=${COUNTS%/*}; ENT=${COUNTS#*/}
[ "$OKN" = "$ENT" ] && [ "$ENT" -gt 0 ] \
  || { echo "R302_BANK_VERIFY_FAILED (rig-side: $OKN OK of $ENT entries)"; exit 1; }
echo "R302_BANK_VERIFIED_RIG ($OKN/$ENT entries OK)"

echo "== 100 MB law: size check"
KB=$(ssh "$RIG" "du -sk '$RBANK' | cut -f1" < /dev/null)
echo "R302_BANK_SIZE ${KB}KB"
[ "$KB" -lt 92160 ] || { echo "R302_REFUSED (bank ${KB}KB >= 90MB -- selective pull needed)"; exit 1; }

echo "== pull (tar over ssh)"
mkdir -p "$DEST"
ssh "$RIG" "cd '$RBANK' && tar czf - ." | tar xzf - -C "$DEST"
N=$(find "$DEST" -type f | wc -l)
echo "R302_PULLED $N files -> $DEST"

echo "== post-pull verify (local bytes vs the rig manifest)"
( cd "$DEST" && mv SHA256SUMS SHA256SUMS.rig )
OKN=$( cd "$DEST" && sha256sum -c SHA256SUMS.rig 2>/dev/null | grep -c ': OK$' || true )
ENT=$( grep -c . "$DEST/SHA256SUMS.rig" || true )
[ "$OKN" = "$ENT" ] && [ "$ENT" -gt 0 ] \
  || { echo "R302_PULL_VERIFY_FAILED (post-transport: $OKN OK of $ENT entries)"; exit 1; }
echo "R302_PULL_VERIFIED ($OKN/$ENT entries OK post-transport)"

echo "== law-8 redaction (byte-exact, python bytes; newline count asserted)"
DEST="$DEST" RIG_LIT="$RIGHOST" CLIENT_LIT="${CLIENT:-}" python - <<'PYEOF'
import os
import re
from collections import Counter
from pathlib import Path

rig = os.environ["RIG_LIT"].encode()
explicit = os.environ.get("CLIENT_LIT", "").encode()
dest = Path(os.environ["DEST"])
os.environ.pop("DEST", None)

# Discovery (the cert27 lesson: address classes are found by PATTERN,
# never assumed): scan every banked byte for RFC1918 literals. The rig
# literal is known (env); the client is AUTO-DISCOVERED as the one
# distinct 10/8 address that is not the rig -- more than one distinct
# non-rig 10/8, or any 172.16-31/192.168 class, REFUSES (pin it with
# ARC_CLIENT_ADDR after inspecting). Loopback/zero/link-local are safe
# and never touched. Model-generated text is protected by the
# fail-loud refuses: nothing is redacted on a guess.
IP_RE = re.compile(rb"\b(10\.(?:\d{1,3})|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")
SAFE = (b"127.", b"0.0.0.0", b"169.254.")

files = [p for p in sorted(dest.rglob("*"))
         if p.is_file() and p.name not in ("SHA256SUMS", "SHA256SUMS.rig")]
c10 = Counter()   # distinct non-rig 10/8 candidates
cother = Counter()  # 172.16-31 / 192.168 (always refused)
for p in files:
    b = p.read_bytes()
    for m in IP_RE.finditer(b):
        a = m.group(0)
        if a.startswith(SAFE):
            continue
        if a == rig:
            continue
        (c10 if a.startswith(b"10.") else cother)[a] += 1
if cother:
    cls = ".".join(cother.most_common(1)[0][0].decode().split(".")[:2])
    raise SystemExit(f"R302_REDACT_REFUSED: unexpected address class {cls}.x "
                     f"({sum(cother.values())} occurrences) -- inspect, then pin ARC_CLIENT_ADDR")
if explicit:
    client = explicit
    if c10 and client not in c10:
        raise SystemExit("R302_REDACT_REFUSED: pinned client not found in the bank "
                         "(and other 10/8 literals are: "
                         f"{len(c10)} distinct) -- check ARC_CLIENT_ADDR")
    unknown = [a for a in c10 if a != client]
    if unknown:
        raise SystemExit(f"R302_REDACT_REFUSED: {len(unknown)} distinct 10/8 "
                         "literal(s) besides the pinned client -- pin or inspect")
else:
    if len(c10) > 1:
        raise SystemExit(f"R302_REDACT_REFUSED: {len(c10)} distinct non-rig 10/8 "
                         "literals -- ambiguous client; inspect, then pin ARC_CLIENT_ADDR")
    client = next(iter(c10), b"")  # empty = no client class in this bank

rig_red = (".".join(rig.decode().split(".")[:3]) + ".REDACTED").encode()
client_red = (".".join(client.decode().split(".")[:3]) + ".REDACTED").encode() if client else b""

changed = []
tot_rig = tot_client = 0
for p in files:
    b = p.read_bytes()
    if rig not in b and (not client or client not in b):
        continue
    n_rig = b.count(rig)
    n_client = b.count(client) if client else 0
    nb = b.replace(rig, rig_red)
    if client:
        nb = nb.replace(client, client_red)
    assert nb.count(b"\n") == b.count(b"\n"), f"newline count changed: {p}"
    p.write_bytes(nb)
    changed.append((p.relative_to(dest).as_posix(), n_rig, n_client))
    tot_rig += n_rig
    tot_client += n_client

print(f"R302_REDACTED files={len(changed)} rig_occurrences={tot_rig} "
      f"client_occurrences={tot_client} client_class={client_red.decode() or 'none'}")
for rel, nr, nc in changed:
    print(f"R302_REDACT_COUNT {rel} rig={nr} client={nc}")
PYEOF

echo "== manifest split (the r280 convention)"
DEST="$DEST" python - <<'PYEOF'
import hashlib
import os
from pathlib import Path

dest = Path(os.environ["DEST"])
# the .rig manifest is the pre-redaction anchor; regenerate ONLY the
# entries of files whose bytes changed, keep every other line + order
lines_out = []
n_regen = 0
for line in (dest / "SHA256SUMS.rig").read_text().splitlines():
    h, path = line.split("  ", 1)
    fp = dest / path  # pathlib drops the leading ./ itself
    if fp.is_file():
        b = fp.read_bytes()
        # changed-test: the redacted bytes differ from the pre-redaction hash
        new_h = hashlib.sha256(b).hexdigest()
        if new_h != h:
            h = new_h
            n_regen += 1
    lines_out.append(f"{h}  {path}")
(dest / "SHA256SUMS").write_text("\n".join(lines_out) + "\n", newline="\n")
print(f"R302_MANIFEST_REGEN {n_regen} entries regenerated post-redaction")
PYEOF

echo "== final verify (the working manifest, all-OK)"
OKN=$( cd "$DEST" && sha256sum -c SHA256SUMS 2>/dev/null | grep -c ': OK$' || true )
ENT=$( grep -c . "$DEST/SHA256SUMS" || true )
[ "$OKN" = "$ENT" ] && [ "$ENT" -gt 0 ] \
  || { echo "R302_FINAL_VERIFY_FAILED ($OKN OK of $ENT entries)"; exit 1; }
echo "R302_FINAL_VERIFIED ($OKN/$ENT entries OK)"

echo "R302_DONE -- bank pulled, redacted, verified; NEXT: VERDICT.md from the leg"
echo "  verdicts + the REDACTION note (counts above), then the gates trio"
echo "  (leak_sweep full set AFTER staging), docs, PR (law 9), tag"
echo "  rel/v0.30.0-b70-cert32, release + cert31 retitle, currency pass."
