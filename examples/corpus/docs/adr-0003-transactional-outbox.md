# ADR 0003: Publish order events through a transactional outbox

Status: accepted (2026-01-20)

## Context

Checkout API used to write the order row and then publish `OrderPlaced` to Kafka in two
separate steps. When the broker was slow or the process crashed between the two steps, an
order existed in the database with no event, so Inventory Service never reserved stock and
Notification Worker never sent the confirmation email.

## Decision

Checkout API writes the event to an `outbox` table in the same database transaction as the
order. A background relay (`outbox.py`, `relay_pending_events`) reads unsent rows, publishes
them to the `orders.placed` topic and marks them as sent.

## Consequences

- An event is published at least once. Consumers must be idempotent and deduplicate on
  `event_id`.
- Events can be delayed by up to the relay interval (`OUTBOX_POLL_SECONDS`, 2 seconds).
- The outbox table needs pruning; rows older than 7 days are deleted by a nightly job.
