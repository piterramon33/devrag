"""Client for PayGate, the external payment provider."""

import os
import random
import time
import uuid

PAYGATE_TIMEOUT_SECONDS = float(os.environ.get("PAYGATE_TIMEOUT_SECONDS", "5"))
PAYGATE_MAX_ATTEMPTS = int(os.environ.get("PAYGATE_MAX_ATTEMPTS", "3"))


class PaymentDeclinedError(Exception):
    """PayGate declined the card. Not retryable."""


class PayGateUnavailableError(Exception):
    """PayGate timed out or returned a 5xx response on every attempt."""


def new_idempotency_key() -> str:
    """One key per order. It must be created once and reused on every retry."""
    return str(uuid.uuid4())


def retry_with_backoff(operation, attempts: int = PAYGATE_MAX_ATTEMPTS, base_delay: float = 0.2):
    """Retry a callable on TimeoutError or ConnectionError with exponential backoff and jitter."""
    for attempt in range(attempts):
        try:
            return operation()
        except (TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2**attempt) * (0.5 + random.random()))


class PayGateClient:
    def __init__(self, http, api_base: str) -> None:
        self._http = http
        self._api_base = api_base

    def authorise(self, order_id: str, amount_cents: int, token: str, idempotency_key: str) -> str:
        """Authorise a payment and return the PayGate authorisation ID.

        The same ``idempotency_key`` is sent on every attempt, so a retry after a
        timeout returns the original authorisation instead of charging again.
        """

        def attempt() -> str:
            response = self._http.post(
                f"{self._api_base}/v1/authorisations",
                json={"order_id": order_id, "amount": amount_cents, "token": token},
                headers={"Idempotency-Key": idempotency_key},
                timeout=PAYGATE_TIMEOUT_SECONDS,
            )
            if response.status_code == 402:
                raise PaymentDeclinedError(response.json()["reason"])
            if response.status_code >= 500:
                raise ConnectionError(f"PayGate returned {response.status_code}")
            return response.json()["authorisation_id"]

        try:
            return retry_with_backoff(attempt)
        except (TimeoutError, ConnectionError) as error:
            raise PayGateUnavailableError(str(error)) from error
