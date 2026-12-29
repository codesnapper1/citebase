# Rate Limiter (v2)

In v2, `SlidingWindowLimiter` replaces `RateLimiter`. It supports distributed Redis backends via `redis_url` and defaults to `max_requests=120` per `window_seconds=60`.

## Usage

```python
limiter = SlidingWindowLimiter(max_requests=120, window_seconds=60, redis_url="redis://localhost:6379/0")
```

## Burst Handling

Sliding windows eliminate boundary double-bursting. If Redis is unreachable, `fail_mode="closed"` returns HTTP `429`.
