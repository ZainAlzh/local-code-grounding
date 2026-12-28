from __future__ import annotations

from dataclasses import dataclass

from .limits import check_daily_cap


@dataclass(frozen=True)
class Invoice:
    invoice_id: str
    account_id: str
    amount_cents: int
    currency: str = "USD"


def compute_fee(amount_cents: int, basis_points: int = 25) -> int:
    """Compute a deterministic basis-point settlement fee rounded up."""
    if amount_cents < 0 or basis_points < 0:
        raise ValueError("amount and basis_points must be non-negative")
    return (amount_cents * basis_points + 9_999) // 10_000


def settle_invoice(invoice: Invoice, settled_today_cents: int) -> dict[str, int | str]:
    """Validate daily cap, apply settlement fee, and return a ledger receipt."""
    check_daily_cap(invoice.account_id, settled_today_cents, invoice.amount_cents)
    fee = compute_fee(invoice.amount_cents)
    return {
        "invoice_id": invoice.invoice_id,
        "net_cents": invoice.amount_cents - fee,
        "fee_cents": fee,
    }
