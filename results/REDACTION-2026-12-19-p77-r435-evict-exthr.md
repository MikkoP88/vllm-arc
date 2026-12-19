# REDACTION — results/2026-12-19-p77-r435-evict-exthr (law 8)

The r435 eviction+lookup instrument leg bank (launches 1–4) was born
redacted BEFORE the first commit (the bankchain freeze order: the
redaction extension precedes SUMS, so the manifest pins the masked
bytes only).

## The census method (the r433/r434 lesson applied)

Every file in the bank swept for EVERY address class separately —
never inferring one class's cleanliness from another's — plus the
broader RFC1918 sweep (10.x/192.168.x/172.16–31.x). The sweep
(2026-12-19, pre-mask; the literal forms live only in this note's
downstream scrubbed classes, never inline):

| File                        | rig-form bytes | pool-form bytes | other 10.x/192.168.x/172.x |
|-----------------------------|----------------|-----------------|----------------------------|
| launch3-red/serve_final.log | 15             | 14              | none                       |
| launch4-red/serve_final.log | 15             | 14              | none                       |
| all other 543 bank files    | 0              | 0               | none                       |

Both classes are APIServer access-log self-references + the runner's
own curl probes (the pool-form from real client-pool
`GET /v1/models` probes that reached the arc server during the two
full-battery launch windows — the r423–r434 class; the rig-form from
the runner's curls and the engine's own access-log lines).

## The pass (perl byte-exact — MSYS sed injects CRLF)

- the rig-form bytes → `<rig-addr>` (10→10 chars, length-neutral)
- the pool-form bytes → `10.100.8.<client>` (8→15 chars, +7 each)

## The byte-delta + integrity proof

| File                       | pre     | post    | delta | expected              |
|----------------------------|---------|---------|-------|-----------------------|
| launch3-red/serve_final.log | 1875573 | 1875671 | +98   | 14×(+7)+15×0 = +98 ✓  |
| launch4-red/serve_final.log | 1965630 | 1965728 | +98   | 14×(+7)+15×0 = +98 ✓  |

Post-mask verify: zero bare addresses of either class remain in the
whole bank; masked counts 15 + 14 per serve.log; the native CR census
PRESERVED at 222 (launch 3) / 220 (launch 4) per file (the tqdm
cursor — a redaction that perturbs line endings is a corrupt
redaction); the broader RFC1918 sweep reads clean. The masked
literals in this note follow the swept-bytes law: `<rig-addr>` /
`10.100.8.<client>` forms only, never the bare literals.

The launch-3 transfer lists (`launch3-rig-md5.txt` /
`launch3-local-md5.txt`) were taken pre-mask on the rig side; the
bank's only md5 delta vs the rig list is `serve_final.log` itself
(this pass), as the VERDICT documents. The launch-4 lists
(`launch4-rig-md5.txt` / `launch4-local-md5.txt`) were taken pre-mask
on the rig side identically.
