# Operations API

[简体中文](zh-CN/API.md)

| Method | Path | Authentication | Purpose |
| --- | --- | --- | --- |
| GET | `/healthz` | No | Minimal process liveness |
| GET | `/readyz` | No | Runtime registration and shutdown state |
| GET | `/api/system/version` | When configured | Version, environment and request limits |
| GET | `/api/system/status` | When configured | Compact status for all registered modules |
| GET | `/api/system/metrics` | When configured | Uptime, request totals, failures and latency |

Authentication accepts HTTP Basic with the configured username and token, or:

```http
Authorization: Bearer <token>
```

Errors contain a stable code, readable message, and request ID. The same request ID
is returned in `X-Request-ID`. Video-source credentials and tokens are redacted
from public status and configuration snapshots.

Feature-specific endpoints are documented by each package README and remain under
their existing URL prefixes.
