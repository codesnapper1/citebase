# Database Migrations (v1)

Run migrations in v1 with `migrate.py --up`. Rollbacks are manual SQL files placed under `migrations/down/`.

## Connection Pooling

Default pool size in v1 is `5` connections with `pool_timeout=30`.
