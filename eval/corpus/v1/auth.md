# Authentication Middleware (v1)

In v1, authentication uses the legacy `AuthMiddleware` class configured via `secret_key` and HS256 cookies.

## Configuration

```python
from framework.v1 import AuthMiddleware
app.add_middleware(AuthMiddleware, secret_key="env-secret", cookie_name="session_id")
```

## Token Expiry

Default session expiry in v1 is `3600` seconds (1 hour). Refresh tokens are not supported in v1.

## Error Codes

| Status | Meaning |
|---|---|
| 401 | Missing or invalid `session_id` cookie |
| 403 | Role mismatch on route handler |
