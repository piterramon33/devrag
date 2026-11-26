---
title: Checkout latency runbook
service: checkout-api
tags: [runbook, latency, database]
---

# Checkout latency runbook

Alert: `CheckoutP99LatencyHigh` (p99 of `POST /orders` above 2 seconds for 5 minutes).

## Symptoms

- Customers see a spinner on the payment page, then "Something went wrong".
- Checkout API logs show `PoolTimeoutError: timed out waiting for a database connection`.
- The API Gateway returns `504 Gateway Timeout` for `/orders`.

## Diagnosis

1. Check the connection pool dashboard. If `db_pool_in_use` is flat at `DB_POOL_SIZE`, the
   pool is exhausted.
2. Look for long transactions:

   ```sql
   SELECT pid, now() - xact_start AS age, query
   FROM pg_stat_activity
   WHERE state <> 'idle' ORDER BY age DESC LIMIT 10;
   ```

3. Check PayGate latency. Checkout API holds a database connection while it waits for
   PayGate only if `HOLD_CONNECTION_DURING_PAYMENT` is true. It must be false in production.
4. Check whether a deploy happened in the last hour: `acmectl history checkout-api`.

## Mitigation

- If a deploy preceded the alert, roll back first: `acmectl rollback checkout-api`.
- If the pool is exhausted and there was no deploy, restart the pods one at a time:
  `acmectl restart checkout-api --rolling`.
- Do not raise `DB_POOL_SIZE` above 40 per pod. Postgres allows 400 connections in total and
  there are 8 pods.

## Escalation

Page the Checkout API owner if latency has not recovered 15 minutes after a rollback.
