# Architecture

[简体中文](zh-CN/ARCHITECTURE.md)

Common Vision Studio is a single-process edge runtime. Cameras and serial devices
are exclusive resources, so scaling uses internal workers rather than multiple
WSGI processes.

```mermaid
flowchart TB
  Inputs[Local camera / file / stream / synthetic] --> Manager[VideoSourceManager]
  Manager --> Latest[Read-only latest-frame contract]
  Latest --> Calibration
  Latest --> Preprocess
  Latest --> Recognition
  Latest --> Tasks[Navigation / tracking / aiming / measurement]
  Tasks --> Gate[Freshness, calibration, authorization, E-stop]
  Gate --> Gimbal[Gimbal client and transport]
  Latest --> Session[Record and replay]
  Calibration --> Session
  Preprocess --> Session
  Recognition --> Session
```

## Ownership and failure boundaries

- `VideoSourceManager` owns source switching, reconnects, leases, and preview work.
- Feature services consume immutable latest-frame snapshots and stop independently.
- Runtime configuration is validated before hardware services are constructed.
- Gimbal commands expire; stale or invalid results produce disabled control frames.
- Recording uses bounded queues and drops old work instead of blocking capture.
- `/healthz` proves process liveness; `/readyz` proves platform registration, not
  physical hardware acceptance.

## Package organization

The v1.x release preserves existing top-level Python imports. `main_page` assembles
the runtime, `*_page` packages own browser features, reusable algorithms live in
`vision_core`, `recognition_core`, and `world_geometry_core`, and `session_core`
owns reproducibility primitives. A future major release may adopt a `src/`
namespace with compatibility shims.
