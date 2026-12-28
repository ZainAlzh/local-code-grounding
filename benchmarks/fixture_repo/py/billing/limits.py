from __future__ import annotations

MAX_DAILY_SETTLEMENT_CENTS = 5_000_000


class DailyCapExceeded(RuntimeError):
    """Raised when settling an invoice would exceed the daily account limit."""


def check_daily_cap(account_id: str, settled_today_cents: int, amount_cents: int) -> None:
    if amount_cents <= 0:
        raise ValueError("invoice amount must be positive")
    if settled_today_cents + amount_cents > MAX_DAILY_SETTLEMENT_CENTS:
        raise DailyCapExceeded(
            f"account {account_id} would exceed daily cap {MAX_DAILY_SETTLEMENT_CENTS}"
        )
