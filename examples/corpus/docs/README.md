# Acme Shop platform overview

Acme Shop is a fictional online store used as devrag's sample corpus. Everything here is
invented: the services, the people and the incidents.

## Services

| Service | Language | Owns | Depends on |
| --- | --- | --- | --- |
| Checkout API | Python | Orders, payment authorisation | Orders DB (Postgres), PayGate, Kafka |
| Inventory Service | Go | Stock levels and reservations | Inventory DB, Kafka |
| Notification Worker | TypeScript | Order confirmation emails | Kafka, Mail relay |

Checkout API is the only service that talks to PayGate, the external payment provider.
Inventory Service and Notification Worker never call Checkout API directly; they react to
`OrderPlaced` events on the `orders.placed` Kafka topic.

## How an order flows

1. The web app sends `POST /orders` through the API Gateway to Checkout API.
2. Checkout API authorises the payment with PayGate, using an idempotency key so a retried
   request can never charge a card twice.
3. Checkout API stores the order and an outbox row in one database transaction.
4. The outbox relay publishes `OrderPlaced` to Kafka. See
   [ADR 0003](adr-0003-transactional-outbox.md).
5. Inventory Service reserves stock and Notification Worker emails the customer.

```mermaid
flowchart LR
    WEB[Web app] --> GW[API Gateway]
    GW --> CO[Checkout API]
    CO -->|authorise payment| PG[PayGate]
    CO -->|orders + outbox| DB[(Orders DB)]
    CO -->|OrderPlaced| K[(Kafka)]
    K --> INV[Inventory Service]
    K --> NW[Notification Worker]
```

## Where to go next

- New to the team: read [onboarding.md](onboarding.md).
- On call: the runbooks in this folder cover the alerts that page most often.
- Past incidents live in `incidents/`; each has a root cause and the fix that worked.
