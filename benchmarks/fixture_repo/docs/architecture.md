# Settlement Architecture

## Daily Cap Enforcement

Every settlement checks `MAX_DAILY_SETTLEMENT_CENTS` in `py/billing/limits.py` before computing basis-point fees in `py/billing/ledger.py`. Exceeding the daily limit raises `DailyCapExceeded` without mutating balances.

## Client Retries

TypeScript clients call `submitSettlement` with bounded exponential backoff from `computeBackoffMs` (`ts/client/retryPolicy.ts`), matching the `[retry]` caps in `config/settlement.toml`.
