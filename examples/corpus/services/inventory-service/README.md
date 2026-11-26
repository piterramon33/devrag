# Inventory Service

Owns stock levels and reservations. Go 1.25, Postgres.

- Owner: the Fulfilment team.
- Run locally: `make dev-inventory`, then `curl localhost:8082/stock/SKU-1`.
- Tests: `go test ./services/inventory-service/...`.

It consumes `OrderPlaced` events from `orders.placed` as consumer group
`inventory-reservations` and holds stock for 15 minutes (`ReservationTTL` in
`reservation.go`). A reservation that is not confirmed in that time is released.
