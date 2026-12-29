"""Settle only documented statement income, using the holdings before each ex-date."""

from collections import defaultdict
from dataclasses import dataclass
from math import isclose, isfinite

import pandas as pd

from transactions import PortfolioError


@dataclass(frozen=True)
class Payment:
    line: int
    kind: str
    ticker: str
    paid: pd.Timestamp
    ex_date: pd.Timestamp | None
    booked: float
    amount: float
    original_shares: float | None
    shares: float | None
    limitation: str = ""

    @property
    def change(self):
        return self.amount - self.booked

    @property
    def net_per_share(self):
        if self.limitation or not self.original_shares:
            return None
        return self.booked / self.original_shares


def eligible_shares(events, dividends, skipped):
    """Snapshot beginning-of-day quantities without inserting valuation dates.

    Payment order can differ from ex-date order. Process splits and fills once,
    in the replay's order, even for a trade moved to the end of another day.
    """
    shares = defaultdict(float)
    result = {}
    cursor = 0
    for payment in sorted(dividends, key=lambda f: f.ex_date):
        while cursor < len(events) and events[cursor].day < payment.ex_date:
            fill = events[cursor]
            cursor += 1
            if fill.line in skipped:
                continue
            if fill.action == "Split":
                shares[fill.ticker] *= fill.quantity
            elif fill.action in ("Buy", "Sell"):
                shares[fill.ticker] += fill.quantity if fill.action == "Buy" else -fill.quantity
                if abs(shares[fill.ticker]) < 1e-10:
                    shares[fill.ticker] = 0.
        result[payment.line] = shares[payment.ticker]
    return result


def settle_income(timeline, skipped, recorded=None):
    """Use original net payments as the baseline, never the hypothetical share count."""
    events = [f for _, fills, _ in timeline for f in fills]
    payments = [f for f in events if f.action in ("Dividend", "Interest")]
    if not payments:
        return {}
    dated = [f for f in payments if f.ticker and f.ex_date is not None]
    eligible = eligible_shares(events, dated, skipped)
    if recorded is not None:  # The Lab may have already moved, resized or omitted a fill.
        original = {line: p.original_shares for line, p in recorded.items()}
    elif skipped:
        original = eligible_shares(events, dated, ())
    else:
        original = eligible

    result = {}
    for f in payments:
        amount = f.amount
        base = original.get(f.line)
        count = eligible.get(f.line)
        kind, limitation = f.action, ""
        if f.action == "Dividend":
            if not f.ticker:
                # Older imports used Dividend for both interest and dividends.
                kind = "Unclassified income"
                limitation = "No ticker. Older files can include interest here."
            elif f.ex_date is None:
                limitation = "Missing ex-date."
            elif not base or base < 0:
                limitation = "No eligible shares in the original history."
            elif f.quantity and not isclose(f.quantity, base, abs_tol=1e-8, rel_tol=0):
                limitation = f"Reported quantity {f.quantity:g} differs from the replay."
            elif count != base:
                amount = f.amount * (count / base)
                if not isfinite(amount) or amount < 0:
                    raise PortfolioError(f"Activity line {f.line} has invalid eligible shares for {f.ticker}.")
        result[f.line] = Payment(f.line, kind, f.ticker, f.day, f.ex_date, f.amount, amount, base, count, limitation)
    return result


def income_note(payments):
    if any(p.limitation for p in payments.values()):
        return "Some cash income stays fixed because dividend eligibility could not be verified."
    if any(p.change for p in payments.values()):
        return "Dividend amounts reflect the change in shares held before each ex-date."
    return ""


def uncertain_income(payments, trades):
    """An unidentified payment can affect earlier trades, never unrelated tickers or later orders."""
    for p in payments.values():
        if not p.limitation:
            continue
        for trade in trades:
            if p.ticker and p.ticker != trade.ticker:
                continue
            if trade.day < (p.ex_date if p.ex_date is not None else p.paid):
                return True
    return False
