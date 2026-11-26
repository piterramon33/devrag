# INC-1131: PayGate webhooks rejected after secret rotation

**Severity:** SEV2
**Service:** checkout-api
**Date:** 2026-09-09
**Status:** resolved

## Summary

For 2 hours and 10 minutes Checkout API rejected every PayGate webhook with
`WebhookSignatureError: signature mismatch`. About 3,100 orders stayed in `payment_pending`
even though the customers had been charged.

## Timeline

- 09:02 The webhook secret is rotated in the PayGate dashboard as part of quarterly rotation.
- 09:05 `PayGateWebhookRejected` fires. The on-call engineer suspects a PayGate outage.
- 10:40 An engineer notices `paygate_webhook_secret_version` in the logs is one behind.
- 11:12 Checkout API is restarted and webhooks are accepted again.
- 11:30 Rejected webhooks are replayed from the PayGate dashboard.

## Root cause

Checkout API reads the webhook secret once at startup. The rotation changed the secret in
PayGate and in the secret store, but running pods kept verifying signatures with the old
value. Nothing in the rotation procedure said to restart the service.

## Resolution

A rolling restart of Checkout API (`acmectl restart checkout-api --rolling`) loaded the new
secret. The 3,100 rejected webhooks were replayed from the PayGate dashboard, which is safe
because webhook handling is idempotent.

## Action items

- `acmectl secrets rotate paygate-webhook` now accepts the old and new secret for 24 hours.
- The webhook runbook describes the rotation case.
- Checkout API reloads the secret when verification fails.
