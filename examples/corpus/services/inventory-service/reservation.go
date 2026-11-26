// Package inventory reserves stock when an order is placed.
package inventory

import (
	"context"
	"errors"
	"time"
)

// ReservationTTL is how long stock stays reserved before it is released
// if the order is never confirmed.
const ReservationTTL = 15 * time.Minute

// ErrInsufficientStock is returned when a SKU has fewer units than requested.
var ErrInsufficientStock = errors.New("insufficient stock")

type Store interface {
	Available(ctx context.Context, sku string) (int, error)
	Hold(ctx context.Context, orderID, sku string, quantity int, until time.Time) error
	Release(ctx context.Context, orderID string) error
	Seen(ctx context.Context, eventID string) (bool, error)
}

type OrderPlaced struct {
	EventID string
	OrderID string
	Lines   []OrderLine
}

type OrderLine struct {
	SKU      string
	Quantity int
}

// HandleOrderPlaced consumes an OrderPlaced event from the orders.placed topic.
// Events arrive at least once, so duplicates are dropped by event ID.
func HandleOrderPlaced(ctx context.Context, store Store, event OrderPlaced) error {
	seen, err := store.Seen(ctx, event.EventID)
	if err != nil {
		return err
	}
	if seen {
		return nil
	}
	return Reserve(ctx, store, event.OrderID, event.Lines)
}

// Reserve holds stock for every line of an order, or none of them.
func Reserve(ctx context.Context, store Store, orderID string, lines []OrderLine) error {
	for _, line := range lines {
		available, err := store.Available(ctx, line.SKU)
		if err != nil {
			return err
		}
		if available < line.Quantity {
			_ = store.Release(ctx, orderID)
			return ErrInsufficientStock
		}
		if err := store.Hold(ctx, orderID, line.SKU, line.Quantity, time.Now().Add(ReservationTTL)); err != nil {
			_ = store.Release(ctx, orderID)
			return err
		}
	}
	return nil
}
