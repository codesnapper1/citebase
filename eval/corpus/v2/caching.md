# Caching and Retry Policy (v2)

`ResponseCache` supports tag-based invalidation via `cache.invalidate_tag("user:42")`. Default TTL is `300` seconds.

## Retry Backoff

HTTP clients retry idempotent `GET` and `HEAD` requests up to `3` times using exponential backoff with full jitter (`base_ms=100`, `cap_ms=2000`). Non-idempotent `POST` requests are never retried automatically unless an `Idempotency-Key` header is supplied.
