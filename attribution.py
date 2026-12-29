"""Attribute a replay's investment gain and additive return points over the chart window."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from currencies import exchange_factor


PRICE, FX, INCOME, FEES = SOURCES = ("Share prices", "Currency moves", "Cash income", "Fees")
AMOUNT, POINTS = "Amount", "Return (pp)"


@dataclass
class Attribution:
    detail: pd.DataFrame  # Indexed by (holding, source), with one column per measure.
    money: pd.DataFrame   # Daily money by source, in reporting currency.
    points: pd.DataFrame  # Daily additive return points by source.
    gain: float
    total_points: float
    cropped: bool
    opening: float
    net_flows: float
    ending: float
    funded: bool
    notes: tuple[str, ...] = ()
    verified: bool = True

    def grouped(self, level):
        rows = self.detail.groupby(level=level, sort=False).sum()
        if level == "Source":
            return rows.reindex(SOURCES, fill_value=0.)
        return rows

    def difference(self, original):
        """Change in investment gain, excluding any change in principal."""
        return Attribution(
            self.detail.subtract(original.detail, fill_value=0.), self.money - original.money,
            self.points - original.points, self.gain - original.gain, self.total_points - original.total_points,
            self.cropped, self.opening - original.opening, self.net_flows - original.net_flows,
            self.ending - original.ending, self.funded and original.funded,
            tuple(dict.fromkeys(original.notes + self.notes)), self.verified and original.verified,
        )

    def daily_export(self, currency):
        return self.money.add_suffix(f" ({currency})").join(self.points.add_suffix(" (pp)"))


def finish(rows, money, points, balance, curve, opening, flows, cropped=False, notes=()):
    """Verify the independently calculated effects against both paths before displaying them."""
    detail = pd.DataFrame.from_dict(rows, orient="index", columns=[AMOUNT, POINTS], dtype=float)
    detail.index = pd.MultiIndex.from_tuples(list(rows), names=["Holding", "Source"])
    gain = balance - opening - flows.cumsum()
    total = float(gain.iloc[-1])
    change = float(curve.iloc[-1] - 100)
    valid = (np.isfinite(detail.to_numpy()).all() and
             np.isfinite(money.to_numpy()).all() and np.isfinite(points.to_numpy()).all() and
             np.allclose(money.sum(axis=1).cumsum(), gain, rtol=1e-9, atol=1e-6) and
             np.allclose(points.sum(axis=1).cumsum(), curve - 100, rtol=1e-9, atol=1e-7) and
             np.allclose(detail.sum(), [total, change], rtol=1e-9, atol=1e-6))
    funded = bool(balance.gt(0).any() or curve.ne(100).any() or opening > 0)
    return Attribution(detail, money, points, total, change, cropped, float(opening), float(flows.sum()),
                       float(balance.iloc[-1]), funded, tuple(notes), bool(valid))


def log_attribution(view):
    """Split existing daily points using yesterday's exposure and today's exchange rate.

    In a modeled log, price changes and interest occur before the close's orders
    and external flows. Direct fees use the actual fund units at their execution.
    """
    inputs, ledger, account = view.inputs, view.ledger, view.account
    index = ledger.index
    cropped = index[0] > view.returns.start
    flows = account.Deposits - account.Withdrawals
    opening = inputs.initial_cash * inputs.report_fx.iloc[0]
    fees = -account.Fees
    if cropped:
        opening = account.Balance.iloc[0]
        flows.iloc[0] = 0.
        fees.iloc[0] = 0.

    # After rebasing a cropped chart the ratio also converts its rescaled points.
    units = account.Balance.div(ledger.Portfolio).shift(fill_value=0.)
    prior = view.positions.shift(fill_value=0.)
    rates = inputs.exchange_rates.reindex(index)
    security_points = view.contributions[view.positions.columns]
    currency = pd.DataFrame(0., index=index, columns=prior.columns)
    for ticker in prior:
        quote = inputs.currencies.quote(ticker)
        if quote != view.currency:
            factor = exchange_factor(quote, view.currency, rates)
            # FX may be absent before the first position in this currency.
            currency[ticker] = (prior[ticker] * factor.pct_change(fill_method=None)).where(prior[ticker] != 0, 0.)
    local = security_points - currency
    cash_fx = ledger.Cash.shift(fill_value=0.) * inputs.report_fx.reindex(index).pct_change(fill_method=None).fillna(0.)
    income = view.contributions.Cash - cash_fx
    points = pd.DataFrame({PRICE: local.sum(axis=1), FX: currency.sum(axis=1) + cash_fx,
                           INCOME: income, FEES: view.contributions.Fees}, index=index)
    money = points.mul(units, axis=0)
    money[FEES] = fees  # A deposit or withdrawal may have changed units before a fee.

    rows = {}
    for ticker in prior:
        if (view.positions[ticker] != 0).any() or (security_points[ticker] != 0).any():
            for source, frame in ((PRICE, local), (FX, currency)):
                rows[ticker, source] = (frame[ticker].dot(units), frame[ticker].sum())
    rows["Cash", INCOME] = (income.dot(units), income.sum())
    rows["Cash", FX] = (cash_fx.dot(units), cash_fx.sum())
    rows["Fees", FEES] = (fees.sum(), points[FEES].sum())
    notes = []
    if (view.positions.iloc[-1].gt(0) & inputs.quotes.loc[index[-1]].isna()).any():
        notes.append("Estimated ending value. A holding uses an earlier close.")
    elif view.carried:
        notes.append("Earlier share prices were used on some dates.")
    if view.pending:
        notes.append("Only executed orders and completed legs are included.")
    return finish(rows, money, points, account.Balance, ledger.Portfolio, opening, flows, cropped, notes)


class StatementEffects:
    """Record value changes at the same instants as the statement replay.

    At a fill we mark the quantity owned just before execution. At the close
    we mark only what remains. Trading principal simply changes hands.
    """

    def __init__(self, close_fx):
        self.close_fx = close_fx
        self.last_fx = {}
        self.rows = defaultdict(lambda: [0., 0.])
        self.money = {}
        self.points = {}

    def begin(self, day):
        self.day = day
        self.money[day] = dict.fromkeys(SOURCES, 0.)
        self.points[day] = dict.fromkeys(SOURCES, 0.)

    def add(self, holding, source, amount, units):
        points = amount / units if units else 0.
        row = self.rows[holding, source]
        row[0] += amount
        row[1] += points
        self.money[self.day][source] += amount
        self.points[self.day][source] += points

    def mark(self, ticker, quantity, old, new, rate, units):
        if quantity:
            # Both marks are converted. Reprice the old native mark at the
            # new FX first, then value the local price move at that same FX.
            translated = old * (rate / self.last_fx[ticker])
            self.add(ticker, FX, quantity * (translated - old), units)
            self.add(ticker, PRICE, quantity * (new - translated), units)
        self.last_fx[ticker] = rate

    def activity(self, fill, holdings, marks, units):
        if fill.action in ("Buy", "Sell"):
            self.mark(fill.ticker, holdings.get(fill.ticker, 0.), marks.get(fill.ticker),
                      fill.price * fill.fx, fill.fx, units)
            if fill.fee:
                self.add("Fees", FEES, -fill.fee, units)
        elif fill.action == "Fee":
            self.add("Fees", FEES, -fill.amount, units)
        elif fill.action in ("Dividend", "Interest"):
            self.add(fill.ticker or "Cash", INCOME, fill.amount, units)

    def close(self, holdings, marks, observed, units):
        # Split events already changed the previous per-share mark and quantity
        # in the replay. A carried converted price creates no new FX effect.
        for ticker, qty in holdings.items():
            if ticker in observed:
                self.mark(ticker, qty, marks[ticker], observed[ticker], self.close_fx[self.day, ticker], units)

    def report(self, daily, opening):
        self.rows.setdefault(("Cash", INCOME), [0., 0.])
        self.rows.setdefault(("Fees", FEES), [0., 0.])
        notes = []
        if daily["Carried closes"].iloc[-1]:
            notes.append("Estimated ending value. A holding uses an earlier close.")
        elif daily["Carried closes"].astype(bool).any():
            notes.append("Earlier share prices were used on some dates.")
        return finish(self.rows, pd.DataFrame.from_dict(self.money, orient="index"),
                      pd.DataFrame.from_dict(self.points, orient="index"), daily.Balance,
                      daily["Performance per 100"], opening, daily["External flow"], notes=notes)
