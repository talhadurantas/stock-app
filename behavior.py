"""Describe executed trades, later prices and observed periods below average entry cost."""

from collections import defaultdict
from dataclasses import dataclass
from math import isclose, isfinite

import pandas as pd

from statements import split_adjusted_closes


@dataclass(frozen=True)
class Execution:
    day: pd.Timestamp
    ref: int
    ticker: str
    before: float
    after: float
    price: float


@dataclass
class Behavior:
    trades: pd.DataFrame
    periods: pd.DataFrame
    prices: pd.DataFrame
    fees: float
    notes: tuple[str, ...]

    def busiest_months(self):
        """Count each instruction once, in the month of its first visible execution."""
        orders = self.trades.drop_duplicates("Reference")
        if orders.empty:
            return pd.Series(dtype=int)
        dates = orders.Date.dt.to_period("M")
        return dates.value_counts(sort=False).sort_index()

    def sale_timing(self, horizon):
        """Choose exactly N subsequent observed closes, or the actual final date."""
        sales = self.trades.loc[self.trades.Side == "Sell"].copy()
        marks = {}
        rows = []
        for trade in sales.itertuples():
            if trade.Ticker not in marks:
                marks[trade.Ticker] = self.prices[trade.Ticker].dropna()
            series = marks[trade.Ticker]
            if horizon is None:
                end = self.prices.index[-1]
                valid = end > trade.Date and end in series.index
            else:
                i = series.index.searchsorted(trade.Date, side="right") + horizon - 1
                valid = i < len(series)
                end = series.index[i] if valid else pd.NaT
            if not valid:
                rows.append((pd.NaT, None, None, None, "Unavailable"))
                continue
            later = series.at[end]
            move = 100 * (later / trade.Price - 1)
            outcome = "Flat" if abs(move) < .005 else "Higher" if move > 0 else "Lower"
            rows.append((end, later, move, trade.Quantity * (later - trade.Price), outcome))
        columns = ["Later date", "Later price", "Later move (%)", "Change on sold quantity", "Later result"]
        return sales.join(pd.DataFrame(rows, columns=columns, index=sales.index))


def log_behavior(view):
    """Use actual order quantities and execution prices, including the pre-chart cost history."""
    prices = view.inputs.quotes.mul(view.inputs.report_fx, axis=0)
    start = view.ledger.index[0]
    actions = []
    for (day, row), changes in view.unit_changes.items():
        for ticker, (old, new) in changes.items():
            if not isclose(old, new, rel_tol=1e-12):
                actions.append(Execution(day, row, ticker, old, new, prices.at[day, ticker]))
    history = view.executions
    charged = history["Account sold"].gt(0) | history["Account bought"].gt(0)
    fees = history.loc[charged, "Fee"].sum()
    notes = []
    if start > prices.index[0]:
        notes.append("Earlier trades establish entry cost and position age. Counts start at the first chart date.")
    if view.pending:
        notes.append("Only completed trades and executed parts of pending orders are included.")
    return analyze(actions, prices, start, fees, notes)


def statement_behavior(view, fills, closes, skipped=()):
    """Normalize both booked fills and observed closes to the same split-adjusted units."""
    dates = view.daily.index
    records = [f for f in fills if f.day <= dates[-1] and f.line not in skipped]
    symbols = sorted({f.ticker for f in records if f.action in ("Buy", "Sell")})
    prices = split_adjusted_closes(closes, records, dates, symbols)
    # A split and a trade can share a UTC date. Preserve their exact booking order.
    factors = defaultdict(lambda: 1.)
    adjusted = []
    for fill in reversed(records):
        if fill.action == "Split":
            factors[fill.ticker] *= fill.quantity
        elif fill.action in ("Buy", "Sell"):
            adjusted.append((fill, factors[fill.ticker]))
    holdings = defaultdict(float)
    actions = []
    fees = 0.
    for fill, scale in reversed(adjusted):
        old = holdings[fill.ticker]
        quantity = fill.quantity * scale
        new = old + (quantity if fill.action == "Buy" else -quantity)
        if abs(new) < 1e-10 * scale:  # Same zero-position tolerance as statement replay.
            new = 0.
        holdings[fill.ticker] = new
        actions.append(Execution(fill.day, fill.line, fill.ticker, old, new, fill.price * fill.fx / scale))
        fees += fill.fee
    return analyze(actions, prices, dates[0], fees, [])


TRADE_FIELDS = ["Date", "Reference", "Ticker", "Side", "Quantity", "Price", "Average entry",
                "Position age (days)", "Sale vs entry (%)", "Sale result", "Previous side",
                "Days since previous trade", "Reversal within 7 days"]
PERIOD_FIELDS = ["Ticker", "First below", "Last below", "Closes below", "Worst vs entry (%)", "Status", "Resolution date"]


def analyze(executions, prices, start, fees, notes):
    """Carry a pooled entry price until exit. Measure loss runs at observed, post-trade closes."""
    by_day = defaultdict(list)
    for event in executions:
        by_day[event.day].append(event)
    trades, periods = [], []
    positions, previous, below = {}, {}, {}
    columns = {name: i for i, name in enumerate(prices.columns)}

    def finish(ticker, status, when=pd.NaT):
        if ticker in below:
            periods.append((ticker, *below.pop(ticker), status, when))

    for today, quotes in zip(prices.index, prices.to_numpy(), strict=True):
        for event in by_day.get(today, ()):
            t, price = event.ticker, event.price
            quantity = abs(event.after - event.before)
            cost, opened = positions.get(t, (price, today))
            result, gain = "", None
            if event.after > event.before:
                side = "Buy"
                cost = (event.before * cost + quantity * price) / event.after
                positions[t] = cost, opened
            else:
                side = "Sell"
                gain = 100 * (price / cost - 1)
                result = "Flat" if abs(gain) < .005 else "Gain" if gain > 0 else "Loss"
                if not event.after:
                    finish(t, "Position closed", today)
                    positions.pop(t, None)
            if today >= start:
                prior, prior_day, prior_ref = previous.get(t, ("", None, None))
                gap = (today - prior_day).days if prior_day is not None else None
                reversal = gap is not None and gap <= 7 and prior != side and prior_ref != event.ref
                trades.append((today, event.ref, t, side, quantity, price, cost, (today - opened).days,
                               gain, result, prior, gap, reversal))
                previous[t] = side, today, event.ref
        if today < start:
            continue
        for t, (cost, _) in positions.items():
            price = quotes[columns[t]]
            if not isfinite(price):
                continue
            gap = 100 * (price / cost - 1)
            if gap <= -.005:
                first, _, count, worst = below.get(t, (today, today, 0, gap))
                below[t] = first, today, count + 1, min(worst, gap)
            else:
                finish(t, "Back at cost", today)

    stale = {t for t in positions if pd.isna(prices[t].iloc[-1])}
    for ticker in list(below):
        finish(ticker, "No final close" if ticker in stale else "Still below")
    if stale:
        notes.append("No final close for " + ", ".join(sorted(stale)) + ". Current loss status is unknown.")
    data = pd.DataFrame(trades, columns=TRADE_FIELDS)
    runs = pd.DataFrame(periods, columns=PERIOD_FIELDS)
    runs = runs.sort_values("Closes below", ascending=False, kind="stable", ignore_index=True)
    return Behavior(data, runs, prices.loc[start:], float(fees), tuple(notes))
