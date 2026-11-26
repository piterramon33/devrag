---
id: INC-1103
title: Oversold products after Inventory Service fell behind on Kafka
severity: SEV2
services: [inventory-service]
date: 2026-07-21
status: resolved
tags: [kafka, consumer-lag, rebalance]
---

# INC-1103: Oversold products after Inventory Service fell behind on Kafka

## Summary

During a flash sale the `inventory-reservations` consumer group fell 90,000 messages behind
on `orders.placed`. Stock levels were stale for 38 minutes and 540 units were sold that were
not in stock.

## Impact

540 oversold units across 23 products. Affected customers were refunded and offered a
voucher.

## Root cause

Reserving stock for large orders took longer than `max.poll.interval.ms` (30 seconds)
because `Reserve` made one database round trip per order line. The broker considered the
consumers dead and triggered a rebalance. After each rebalance the consumers restarted the
same slow batch, so the group rebalanced in a loop and made no progress.

## Resolution

Scaled Inventory Service from 4 to 6 replicas and lowered `max.poll.records` from 500 to 50,
which let each poll finish in time and broke the rebalance loop. The backlog cleared in 11
minutes.

## Action items

- Batch the stock checks in `Reserve` into one query per order.
- Alert on consumer group rebalances, not only on lag.
- Load test the consumer before the next sale.
