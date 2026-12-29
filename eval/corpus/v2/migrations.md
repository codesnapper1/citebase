# Database Migrations (v2)

In v2, run migrations via `cb migrate apply` and roll back with `cb migrate rollback --steps 1`. Checksums are verified automatically before execution.

## Connection Pooling

Default pool size in v2 is `20` connections with `pool_timeout=10` and `statement_timeout_ms=5000`.
