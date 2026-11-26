import { retryWithBackoff } from "./retry";

export interface OrderPlacedEvent {
  event_id: string;
  order_id: string;
  customer_email: string;
}

export interface Mailer {
  send(to: string, template: string, data: Record<string, string>): Promise<void>;
}

export interface SeenStore {
  has(eventId: string): Promise<boolean>;
  add(eventId: string): Promise<void>;
}

/**
 * Handle one OrderPlaced event from the orders.placed topic
 * (consumer group notification-emails).
 *
 * Events are delivered at least once, so an event that was already handled is skipped.
 * A failed send is retried with backoff; the partition is blocked while it retries.
 */
export async function handleOrderPlaced(
  event: OrderPlacedEvent,
  mailer: Mailer,
  seen: SeenStore,
): Promise<void> {
  if (await seen.has(event.event_id)) {
    return;
  }
  await retryWithBackoff(() =>
    mailer.send(event.customer_email, "order-confirmation", { orderId: event.order_id }),
  );
  await seen.add(event.event_id);
}
