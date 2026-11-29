#!/usr/bin/env bash
# r283_ship.sh -- ships the two r283 files to the rig (the amended
# cert31 gate + the amended-verdict replay), md5-verified in SEPARATE
# ssh calls (the ssh-ship-race law: ship and launch never share a
# call; backgrounded cat-chains produce empty remote files). The
# amended gate ships to /root/build/p283/r280_cert31_gate.sh -- the
# p280 original stays untouched as the as-run record (bank
# immutability). Refuses dirty bytes.
set -euo pipefail

SRC_GATE="C:/Projects/vllm-arc/tools/ar/r280_cert31_gate.sh"
SRC_REPLAY="C:/Projects/vllm-arc/tools/ar/r283_amended_verdict.sh"
WANT_GATE="9fe5f09e7b68601ebf03700172cc88d2"
WANT_REPLAY="cceab6088de77d444c6bf272b4072515"

GOT_GATE=$(md5sum "$SRC_GATE" | cut -d' ' -f1)
[ "$GOT_GATE" = "$WANT_GATE" ] || { echo "R283_SHIP_REFUSE local gate md5 drift: got=$GOT_GATE want=$WANT_GATE"; exit 1; }
GOT_REPLAY=$(md5sum "$SRC_REPLAY" | cut -d' ' -f1)
[ "$GOT_REPLAY" = "$WANT_REPLAY" ] || { echo "R283_SHIP_REFUSE local replay md5 drift: got=$GOT_REPLAY want=$WANT_REPLAY"; exit 1; }

export SSH_ASKPASS=${SSH_ASKPASS:-/tmp/askpass.sh} SSH_ASKPASS_REQUIRE=force DISPLAY=:0

echo "== ship 1/2: the amended gate =="
ssh -o StrictHostKeyChecking=no ${ARC_RIG} 'mkdir -p /root/build/p283'
scp -o StrictHostKeyChecking=no "$SRC_GATE" ${ARC_RIG}:/root/build/p283/r280_cert31_gate.sh
GOT=$(ssh -o StrictHostKeyChecking=no ${ARC_RIG} 'md5sum /root/build/p283/r280_cert31_gate.sh' | cut -d' ' -f1)
[ "$GOT" = "$WANT_GATE" ] || { echo "R283_SHIP_REFUSE remote gate md5 mismatch: got=$GOT"; exit 1; }
echo "SHIP1_OK $WANT_GATE"

echo "== ship 2/2: the replay =="
scp -o StrictHostKeyChecking=no "$SRC_REPLAY" ${ARC_RIG}:/root/build/p283/r283_amended_verdict.sh
GOT=$(ssh -o StrictHostKeyChecking=no ${ARC_RIG} 'md5sum /root/build/p283/r283_amended_verdict.sh' | cut -d' ' -f1)
[ "$GOT" = "$WANT_REPLAY" ] || { echo "R283_SHIP_REFUSE remote replay md5 mismatch: got=$GOT"; exit 1; }
echo "SHIP2_OK $WANT_REPLAY"

echo "R283_SHIPPED -- run recipe (separate call):"
echo "  ssh ${ARC_RIG} 'bash /root/build/p283/r283_amended_verdict.sh; rc=\$?; tail -6 /root/build/p647/r283_amended/launch.log; echo R283_LAUNCH_RC=\$rc'"
