from __future__ import annotations

import pytest

from billing.ledger import Invoice, settle_invoice
from billing.limits import DailyCapExceeded, MAX_DAILY_SETTLEMENT_CENTS


def test_settle_invoice_deducts_fee() -> None:
    receipt = settle_invoice(Invoice("inv-1", "acct-9", 100_000), settled_today_cents=0)
    assert receipt["fee_cents"] == 250
    assert receipt["net_cents"] == 99_750


def test_settle_invoice_blocks_over_daily_cap() -> None:
    with pytest.raises(DailyCapExceeded):
        settle_invoice(
            Invoice("inv-2", "acct-9", 10_000),
            settled_today_cents=MAX_DAILY_SETTLEMENT_CENTS,
        )
