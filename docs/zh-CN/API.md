# 运维 API（中文）

所有业务页面继续使用各自 README 中的 API。以下接口由统一平台提供。

| 方法 | 路径 | 认证 | 用途 |
| --- | --- | --- | --- |
| GET | `/healthz` | 否 | 最小进程存活探针 |
| GET | `/readyz` | 否 | 服务注册与关闭状态探针 |
| GET | `/api/system/version` | 配置令牌后需要 | 版本、环境、认证与上传限制 |
| GET | `/api/system/status` | 配置令牌后需要 | 11 个模块的紧凑状态与请求指标 |
| GET | `/api/system/metrics` | 配置令牌后需要 | 运行时间、请求、5xx、在途与平均耗时 |

认证支持：

```http
Authorization: Basic base64(admin:<token>)
```

或：

```http
Authorization: Bearer <token>
```

API 错误统一包含错误码、可读消息和 `request_id`。同一编号也会写入 `X-Request-ID` 响应头和结构化访问日志。

```json
{
  "ok": false,
  "error": {
    "code": "payload_too_large",
    "message": "上传内容不能超过 64 MiB",
    "request_id": "..."
  }
}
```
