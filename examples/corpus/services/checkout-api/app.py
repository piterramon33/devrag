"""HTTP handlers for Checkout API."""

import hashlib
import hmac

from db import ConnectionPool
from outbox import enqueue_order_placed
from payments_client import PayGateClient, PaymentDeclinedError, new_idempotency_key


class WebhookSignatureError(Exception):
    """The PayGate webhook signature did not match the shared secret."""


def create_order(request, pool: ConnectionPool, paygate: PayGateClient):
    """Handle POST /orders.

    The payment is authorised before a database connection is borrowed, so a
    slow PayGate cannot exhaust the connection pool.
    """
    order = request.json
    idempotency_key = order.get("idempotency_key") or new_idempotency_key()
    try:
        authorisation_id = paygate.authorise(
            order["id"], order["amount_cents"], order["payment_token"], idempotency_key
        )
    except PaymentDeclinedError as declined:
        return {"error": "payment_declined", "reason": str(declined)}, 402

    with pool.connection() as connection, connection.transaction():
        connection.execute(
            "INSERT INTO orders (id, amount_cents, authorisation_id, status) VALUES (%s, %s, %s, 'paid')",
            (order["id"], order["amount_cents"], authorisation_id),
        )
        enqueue_order_placed(connection, order)
    return {"id": order["id"], "status": "paid"}, 201


def verify_webhook_signature(body: bytes, signature: str, secret: bytes) -> None:
    expected = hmac.new(secret, body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        raise WebhookSignatureError("signature mismatch")


def handle_paygate_webhook(request, pool: ConnectionPool, secret: bytes):
    """Handle POST /webhooks/paygate. Idempotent on ``paygate_event_id``."""
    verify_webhook_signature(request.body, request.headers["PayGate-Signature"], secret)
    event = request.json
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO webhook_events (paygate_event_id, type) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            (event["id"], event["type"]),
        )
    return {"received": True}, 200
