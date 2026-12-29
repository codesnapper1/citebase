# Webhook Delivery (v1)

In v1, webhooks are unsigned JSON POST requests sent with a single retry after `30` seconds.

## Payload Headers

Only `X-CB-Event` and `X-CB-Delivery-Id` headers are attached in v1. Signature verification is not available in v1.
