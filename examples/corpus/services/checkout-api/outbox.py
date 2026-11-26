"""Transactional outbox: order events are stored with the order, then relayed to Kafka."""

import json
import os
import uuid

ORDERS_TOPIC = "orders.placed"
OUTBOX_POLL_SECONDS = float(os.environ.get("OUTBOX_POLL_SECONDS", "2"))
OUTBOX_BATCH_SIZE = 100


def enqueue_order_placed(connection, order: dict) -> str:
    """Insert an OrderPlaced event in the caller's transaction and return its event ID."""
    event_id = str(uuid.uuid4())
    payload = {"event_id": event_id, "order_id": order["id"], "lines": order["lines"]}
    connection.execute(
        "INSERT INTO outbox (event_id, topic, payload) VALUES (%s, %s, %s)",
        (event_id, ORDERS_TOPIC, json.dumps(payload)),
    )
    return event_id


def relay_pending_events(connection, producer) -> int:
    """Publish unsent outbox rows to Kafka. Returns how many were published.

    Delivery is at least once: a crash after ``producer.send`` and before the
    UPDATE publishes the event again on the next run, so consumers deduplicate
    on ``event_id``.
    """
    rows = connection.execute(
        "SELECT event_id, topic, payload FROM outbox WHERE sent_at IS NULL "
        "ORDER BY created_at LIMIT %s FOR UPDATE SKIP LOCKED",
        (OUTBOX_BATCH_SIZE,),
    ).fetchall()
    for event_id, topic, payload in rows:
        producer.send(topic, key=event_id, value=payload)
        connection.execute("UPDATE outbox SET sent_at = now() WHERE event_id = %s", (event_id,))
    return len(rows)
