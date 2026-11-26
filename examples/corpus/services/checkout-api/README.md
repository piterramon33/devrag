# Checkout API

Owns orders and payment authorisation. Python 3.13, Postgres, Kafka.

- Owner: the Payments team.
- Run locally: `make dev-checkout`, then `curl localhost:8081/health`.
- Tests: `pytest services/checkout-api`.

## Entry points

- `app.py`: `create_order` handles `POST /orders`; `handle_paygate_webhook` handles
  `POST /webhooks/paygate`.
- `payments_client.py`: `PayGateClient.authorise` calls PayGate with retries and an
  idempotency key.
- `db.py`: the connection pool. `DB_POOL_SIZE` and `DB_POOL_TIMEOUT_SECONDS` are set here.
- `outbox.py`: `relay_pending_events` publishes `OrderPlaced` events to Kafka.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `DB_POOL_SIZE` | 20 | Connections per pod. Never above 40. |
| `DB_POOL_TIMEOUT_SECONDS` | 3 | How long a request waits for a connection. |
| `PAYGATE_TIMEOUT_SECONDS` | 5 | Per-attempt timeout for PayGate calls. |
| `PAYGATE_MAX_ATTEMPTS` | 3 | Attempts per authorisation, with exponential backoff. |
| `OUTBOX_POLL_SECONDS` | 2 | How often the outbox relay runs. |
