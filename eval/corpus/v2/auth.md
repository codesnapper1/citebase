# Authentication Middleware (v2)

In v2, `AuthMiddleware` was replaced by `SessionGuard`. Cookies default to `cb_session` with `HttpOnly`, `SameSite=Lax`, and Ed25519 signed tokens.

## Configuration

```python
from framework.v2 import SessionGuard
app.add_middleware(SessionGuard, signing_key_env="SESSION_ED25519_KEY", cookie_name="cb_session", rotate_refresh=True)
```

## Token Expiry and Refresh

Default access token expiry in v2 is `900` seconds (15 minutes). Refresh tokens expire after `604800` seconds (7 days) and rotate on every exchange.

## Breaking Changes from v1

| Setting | v1 | v2 |
|---|---|---|
| Middleware class | `AuthMiddleware` | `SessionGuard` |
| Cookie name | `session_id` | `cb_session` |
| Signing algorithm | HS256 | Ed25519 |
| Access TTL | 3600s | 900s |
