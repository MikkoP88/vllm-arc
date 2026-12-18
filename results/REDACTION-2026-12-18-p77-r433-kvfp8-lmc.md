# REDACTION 2026-12-18 — the r433 kv-fp8 x LMC validation leg (GREEN)

## Scope

ONE banked file in `results/2026-12-18-p77-r433-kvfp8-lmc/` was born with
real host-address bytes in BOTH service classes (law 8: tracked ==
pushable; the literals live only in the untracked local layer),
redacted byte-exact BEFORE the bank's first commit:

- `<rig-addr>` — the main-LAN rig form, in TWO line classes: the
  `mq_connect_ip` token in the engine's DP-group leader banner (the
  service class every arc-leg serve log carries), AND seven APIServer
  access-log request-source lines. The access-log source class is honest
  about what it is: the r433 runner executes every face ON the rig host,
  so the API server sees those connections coming FROM the rig itself —
  the source literal is the rig's own main-LAN address; masked to the
  `<rig-addr>` rig form, never the `10.100.8.<client>` pool form, which
  would falsely claim a client source.
- `10.100.8.<client>` — the request-source docker-pool form: seven MORE
  APIServer access-log lines whose source is a real client-pool host
  (`GET /v1/models` probes that reached the arc server during the leg
  window), the same service class as the r423-r430 banks; masked to the
  pool form.

The pass is byte-exact on the address classes only: the CR census is
untouched — `serve.log` natively carries 225 CR bytes (the tqdm-style
progress-bar cursor returns of the graph-capture lines), preserved at
225 before and after both passes.

Per-file byte-occurrence census:

| Bank member | rig form (banner) | rig form (access-log source) | pool form |
|---|---:|---:|---:|
| `serve.log` | 1 | 7 | 7 |

Post-pass sweep: zero real host-address bytes anywhere in the bank; the
`leak_sweep` rfc1918 class is the sweep that caught the pool-form
population (the first census pass under-counted it — the lesson is in
the method: count EVERY address class separately, never infer one
class's cleanliness from another's). `VERDICT.md` mentions the masked
forms (the record speaking the convention) and is not a redaction
target.
