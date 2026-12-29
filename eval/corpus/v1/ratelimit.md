# Rate Limiter (v1)

In v1, `RateLimiter` uses an in-memory fixed-window counter with `max_requests=100` per `window_seconds=60`.

## Usage

```python
limiter = RateLimiter(max_requests=100, window_seconds=60)
```

Fixed windows can double-burst across minute boundaries. Redis storage is unavailable in v1.
