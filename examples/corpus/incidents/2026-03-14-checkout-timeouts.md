---
id: INC-1042
title: Checkout timeouts from database connection pool exhaustion
severity: SEV1
service: checkout-api
date: 2026-03-14
status: resolved
tags: [database, connection-pool, latency]
---

# INC-1042: Checkout timeouts from database connection pool exhaustion

## Summary

For 47 minutes most checkout attempts failed with `504 Gateway Timeout`. Checkout API logged
`PoolTimeoutError: timed out waiting for a database connection` on every pod.

## Impact

About 62% of `POST /orders` requests failed between 14:05 and 14:52 UTC. Roughly 4,800
orders were lost. No payments were captured for failed orders.

## Timeline

- 13:58 Deploy of Checkout API v2.31.0, which moved the PayGate call inside the order
  transaction.
- 14:05 PayGate p99 latency rises from 300 ms to 6 seconds during a provider slowdown.
- 14:07 `CheckoutP99LatencyHigh` fires. All 20 connections per pod are in use.
- 14:21 On-call raises `DB_POOL_SIZE` to 60. Postgres hits its 400 connection limit and
  starts refusing connections, which makes the outage worse.
- 14:44 The deploy is identified as the trigger and rolled back.
- 14:52 Error rate returns to normal.

## Root cause

Version 2.31.0 called PayGate while holding a database connection. When PayGate slowed down,
each request held its connection for the full PayGate timeout, the pool of 20 connections
per pod was exhausted, and every other request waited and then failed with
`PoolTimeoutError`. Raising the pool size could not help because Postgres caps total
connections at 400 across 8 pods.

## Resolution

Rolled back to v2.30.4 with `acmectl rollback checkout-api`. The follow-up fix authorises
the payment before borrowing a connection, so slow PayGate calls no longer hold connections.

## Action items

- Added a lint rule that forbids network calls inside `pool.connection()` blocks.
- Capped `DB_POOL_SIZE` at 40 and documented why in the checkout latency runbook.
- Added an alert on `db_pool_in_use` at 90% of the pool size.
