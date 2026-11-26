---
title: Kafka consumer lag runbook
services: [inventory-service, notification-worker]
tags: [runbook, kafka]
---

# Kafka consumer lag runbook

Alert: `OrdersPlacedConsumerLagHigh` (lag on `orders.placed` above 5,000 messages).

## Symptoms

- Stock levels on product pages are stale; items sell after they are out of stock.
- Order confirmation emails arrive late.

## Diagnosis

1. Find which consumer group is behind:

   ```bash
   acmectl kafka lag --topic orders.placed
   ```

2. `inventory-reservations` behind: check Inventory Service logs for
   `rebalance in progress`. Frequent rebalances mean handlers exceed `max.poll.interval.ms`.
3. `notification-emails` behind: check the mail relay. Notification Worker retries a failed
   send with backoff and blocks the partition while it does.

## Mitigation

- Scale the lagging consumer: `acmectl scale inventory-service --replicas 6`. The topic has
  12 partitions, so more than 12 replicas does not help.
- If one message keeps failing, move it to the dead-letter topic:
  `acmectl kafka skip --group <group> --to-dlq`.
