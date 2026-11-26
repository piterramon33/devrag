# Notification Worker

Sends order confirmation emails. TypeScript on Node 24.

- Owner: the Growth team.
- Run locally: `make dev-worker`. Emails land in the mail catcher at http://localhost:8025.
- Tests: `npm test --workspace notification-worker`.

It consumes `OrderPlaced` events from the `orders.placed` topic as consumer group
`notification-emails`. `consumer.ts` holds the handler and `retry.ts` the backoff helper.

This is the smallest service and the best place for a first change.
