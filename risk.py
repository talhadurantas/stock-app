"""Risk of a closing allocation and drawdowns of the actual, unitized replay."""

from dataclasses import dataclass
from itertools import combinations
from math import isclose

import numpy as np
import pandas as pd


CASH = "Cash"
MIN_RETURNS = 5
SHORT_SAMPLE = 30


@dataclass
class RiskHistory:
    curve: pd.Series         # Performance per 100 in the chart window.
    balances: pd.Series      # Account money, including external flows.
    amounts: pd.Series       # Final holdings in reporting currency, including cash.
    prices: pd.DataFrame     # Observed marks for those assets, never carried stock prices.
    notes: tuple[str, ...]

    @property
    def stocks(self):
        return self.amounts.drop(CASH)

    @property
    def balance(self):
        return float(self.balances.iloc[-1])

    @property
    def funded(self):
        return bool(self.balances.gt(0).any() or self.curve.ne(100).any())

    def concentration(self):
        """Account weights include cash. Effective count describes only the invested portion."""
        weights = self.amounts / self.balance if self.balance else self.amounts * np.nan
        stock_weights = self.stocks / self.stocks.sum() if len(self.stocks) else self.stocks
        count = 1 / stock_weights.pow(2).sum() if len(stock_weights) else np.nan
        return pd.DataFrame({"Amount": self.amounts, "Account (%)": 100 * weights,
                             "Invested (%)": 100 * stock_weights}, index=self.amounts.index), count


def risk_history(view, *, closes=None, fills=()):
    """Extract aligned paths without changing the replay or requesting more prices."""
    if closes is None:
        curve = view.ledger.Portfolio
        account = view.account
        # A log stores per-unit positions, possibly rebased at the first chart close.
        ending = view.positions.iloc[-1]
        units = account.Balance.iloc[-1] / curve.iloc[-1] if curve.iloc[-1] > 0 else 0.
        stocks = ending[ending > 0] * units
        cash_rate = view.inputs.report_fx.reindex(curve.index)
        quotes = view.inputs.quotes.reindex(index=curve.index, columns=stocks.index).mul(cash_rate, axis=0)
        carried = bool(view.carried)
        pending = bool(view.pending)
    else:
        curve = view.daily["Performance per 100"]
        account = view.daily
        stocks = pd.Series(view.positions[-1], dtype=float)
        quotes = closes.reindex(index=curve.index, columns=stocks.index).astype(float)
        # Statement closes are unadjusted. Express past prices in ending share units.
        # An effective-date close already uses the new quantity.
        for fill in fills:
            if fill.action == "Split" and fill.ticker in quotes and curve.index[0] < fill.day <= curve.index[-1]:
                quotes.loc[quotes.index < fill.day, fill.ticker] /= fill.quantity
        cash_rate = 1.
        carried = account["Carried closes"].astype(bool).any()
        pending = False

    notes = []
    stale = quotes.columns[quotes.iloc[-1].isna()].tolist()
    if stale:
        notes.append("Estimated closing allocation. Earlier prices were used for " + ", ".join(stale) + ".")
    elif carried:
        notes.append("The account replay used earlier closes on some dates.")
    if pending:
        notes.append("Pending orders are excluded. Partially filled orders include executed legs only.")
    amounts = stocks.sort_values(ascending=False, kind="stable")
    amounts.loc[CASH] = float(account.Cash.iloc[-1])
    quotes[CASH] = cash_rate
    return RiskHistory(curve, account.Balance, amounts, quotes[amounts.index], tuple(notes))


def correlations(prices):
    """Pearson correlation of matching close-to-close returns, with pair-specific coverage."""
    rows = []
    for a, b in combinations(prices.columns.drop(CASH, errors="ignore"), 2):
        pair = prices[[a, b]].dropna()
        n = max(0, len(pair) - 1)
        coefficient = np.nan
        if n < MIN_RETURNS:
            note = f"Need {MIN_RETURNS} returns"
        else:
            changes = pair.pct_change(fill_method=None).iloc[1:].to_numpy()
            if (np.ptp(changes, axis=0) <= 1e-12).any():
                note = "Constant returns"
            else:
                coefficient = np.corrcoef(changes.T)[0, 1]
                note = "Short sample" if n < SHORT_SAMPLE else ""
        rows.append((a, b, coefficient, n, pair.index.min(), pair.index.max(), note))
    data = pd.DataFrame(rows, columns=["First", "Second", "Correlation", "Shared returns", "Start", "End", "Note"])
    return data.sort_values("Correlation", key=lambda col: col.abs(), ascending=False, kind="stable", ignore_index=True)


def recovery_periods(curve):
    """One row per decline, from the last high through its first full recovery."""
    peak = low = 100.
    start = trough = curve.index[0]
    opening = True
    rows = []

    def record(end, recovered):
        depth = (low / peak - 1) * 100
        if depth <= -.005:  # Same display threshold as Portfolio insights.
            rows.append((start, opening, trough, end if recovered else pd.NaT, depth,
                         (trough - start).days, (end - trough).days if recovered else np.nan,
                         (end - start).days, peak, low))

    for date, value in curve.items():
        if value >= peak or isclose(value, peak, rel_tol=1e-12):
            if low < peak:
                record(date, True)
            start, peak, low, opening = date, value, value, False
        elif value < low:
            trough, low = date, value
    if low < peak:
        record(curve.index[-1], False)
    data = pd.DataFrame(rows, columns=["Peak", "Opening peak", "Low", "Recovered", "Decline (%)",
                                      "Days to low", "Days to recover from low", "Days from peak",
                                      "Peak level", "Low level"])
    return data.sort_values("Decline (%)", kind="stable", ignore_index=True)


def stress_windows(history, common, periods):
    """Find worst start-to-end returns of the closing mix across shared observations."""
    windows = {}
    if history.balance <= 0 or len(common) < 2:
        return windows
    for steps in (1, 5, 21, 63):
        if steps >= len(common):
            break
        moves = common.pct_change(steps, fill_method=None).iloc[steps:]
        losses = moves.dot(history.amounts)
        start = int(losses.argmin())
        name = "Worst single move" if steps == 1 else f"Worst {steps} moves"
        windows[name] = common.index[start], common.index[start + steps]
    if not periods.empty:
        worst = periods.iloc[0]
        if not worst["Opening peak"] and worst.Peak in common.index and worst.Low in common.index:
            windows["Deepest account decline"] = worst.Peak, worst.Low
    windows["All shared closes"] = common.index[0], common.index[-1]
    return windows


def stress_test(history, start, end):
    """Invest closing amounts once at the selected start and mark the same units at the end."""
    if history.balance <= 0 or start >= end:
        return None
    prices = history.prices.reindex([start, end])
    if prices.isna().any().any():
        return None
    changes = prices.iloc[-1] / prices.iloc[0] - 1
    effects = history.amounts * changes
    result = pd.DataFrame({"Amount": history.amounts, "Market move (%)": 100 * changes,
                           "Effect": effects, "Contribution (pp)": 100 * effects / history.balance},
                          index=history.amounts.index)
    base = history.curve.at[start]
    actual = np.nan
    if base > 0 and (history.balances.loc[start:end].gt(0).any() or history.curve.at[end] != base):
        actual = (history.curve.at[end] / base - 1) * 100
    return result, actual
