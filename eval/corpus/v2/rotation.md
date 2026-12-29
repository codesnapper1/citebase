# Secret Rotation (v2)

Rotate `SESSION_ED25519_KEY` with zero downtime using dual-key verification via `SessionGuard(signing_key_env="SESSION_ED25519_KEY", previous_key_env="SESSION_ED25519_KEY_PREV")`.

## Maintenance Window

Keep the previous public key active for at least `604800` seconds so unexpired refresh tokens remain valid during rollout.
