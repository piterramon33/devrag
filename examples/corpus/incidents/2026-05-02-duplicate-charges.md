---
id: INC-1077
title: Customers charged twice when payment retries used a new idempotency key
severity: SEV1
service: checkout-api
date: 2026-05-02
status: resolved
tags: [payments, retries, idempotency]
---

# INC-1077: Customers charged twice when payment retries used a new idempotency key

## Summary

312 customers were charged twice for one order. All duplicate charges were refunded within
24 hours.

## Impact

312 duplicate authorisations worth 41,870 EUR over three days. Support handled 190 tickets.

## Detection

A finance reconciliation job flagged orders with two PayGate authorisations. No alert fired,
because both authorisations succeeded.

## Root cause

A refactor of `PayGateClient.authorise` moved the call to `new_idempotency_key()` inside the
retried function. Each retry after a timeout therefore sent a different `Idempotency-Key`
header, so PayGate treated the retry as a new payment. A timeout does not mean the first
attempt failed: PayGate had often authorised it already.

## Resolution

The idempotency key is now created once in `create_order` and passed into
`PayGateClient.authorise`, so every attempt for an order sends the same key. Duplicate
authorisations were found with the reconciliation query and voided through PayGate.

## Action items

- Added a test that fails if two attempts for one order send different idempotency keys.
- Added an alert on more than one authorisation per order.

## Lessons learned

Retries are only safe when the operation is idempotent. Review any change that touches
`retry_with_backoff` for what is created inside the retried function.
