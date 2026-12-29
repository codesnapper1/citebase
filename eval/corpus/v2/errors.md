# Error Handling and Status Codes (v2)

All v2 API errors return RFC 7807 `application/problem+json` payloads containing `type`, `title`, `status`, and `trace_id`.

## Retryable Status Codes

| Status | Meaning | Retryable |
|---|---|---|
| 429 | Rate limit exceeded by `SlidingWindowLimiter` | Yes (honor `Retry-After`) |
| 502 | Upstream gateway error | Yes (exponential backoff) |
| 503 | Temporary overload or circuit open | Yes (exponential backoff) |
| 409 | Idempotency key conflict on payload mismatch | No |

## Client Exception Class

Catch `CiteBaseApiError` and inspect `err.trace_id` when filing support tickets.
