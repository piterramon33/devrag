---
title: Payment webhook failures runbook
service: checkout-api
tags: [runbook, payments, webhooks]
---

# Payment webhook failures runbook

Alert: `PayGateWebhookRejected` (more than 5% of PayGate webhooks rejected for 10 minutes).

PayGate calls `POST /webhooks/paygate` on Checkout API to confirm captures and refunds. Each
request is signed with HMAC-SHA256 using the shared webhook secret.

## Symptoms

- Orders stay in `payment_pending` and never move to `paid`.
- Checkout API logs show `WebhookSignatureError: signature mismatch`.

## Diagnosis

1. Compare the secret version Checkout API loaded at startup (logged as
   `paygate_webhook_secret_version`) with the active version in the PayGate dashboard.
2. Check whether the secret was rotated recently. Checkout API reads the secret once at
   startup, so pods started before a rotation keep verifying with the old secret.

## Mitigation

- After a secret rotation, restart Checkout API: `acmectl restart checkout-api --rolling`.
- Replay the rejected webhooks from the PayGate dashboard (Developers > Webhooks > Replay).
  Replays are safe because webhook handling is idempotent on `paygate_event_id`.

## Prevention

Rotate the secret with `acmectl secrets rotate paygate-webhook`, which accepts both the old
and the new secret for 24 hours.
