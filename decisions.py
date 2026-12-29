"""Explain ending money and compare the original with one omitted trade at a time."""

from collections import defaultdict
from math import fsum

import pandas as pd

from analytics import drawdown
from income import income_note, uncertain_income
from portfolio import replay
from statements import replay_timeline, statement_timeline
from transactions import CASH_ACTIONS, PortfolioError


def balance_changes(original, alternative):
    """All changes are alternative minus original, with fees valued on their payment dates."""
    delta = alternative.balance - original.balance
    funding = alternative.contributed - original.contributed
    saved = original.fees - alternative.fees
    return {"Net funding change": funding, "Investment change before direct fees": delta - funding - saved,
            "Fees saved": saved, "Ending balance change": delta}


def statement_breakdown(fills, skipped, closes, original, alternative):
    """Group fixed fills by ticker. Ending quantities already reflect any later splits."""
    groups = defaultdict(list)
    for fill in fills:
        if fill.line in skipped and fill.action in ("Buy", "Sell") and fill.day <= original.returns.end:
            groups[fill.ticker].append(fill)
    rows = []
    for ticker, trades in groups.items():
        shares = alternative.holdings.get(ticker, 0) - original.holdings.get(ticker, 0)
        date = original.last_close_dates.get(ticker, alternative.last_close_dates.get(ticker))
        price = closes.at[date, ticker] if date is not None else None
        # Skipping a buy frees cash. Skipping a sale gives up the proceeds.
        cash = fsum((1 if f.action == "Buy" else -1) * f.quantity * f.price * f.fx for f in trades)
        dividends = fsum(p.change for p in alternative.income.values() if p.ticker == ticker)
        move = cash + (shares * price if shares else 0) + dividends
        fees = fsum(f.fee for f in trades)
        rows.append({"Ticker": ticker, "Lines": ", ".join(str(f.line) for f in trades),
                     "Share change": shares,
                     "Fill price": trades[0].price * trades[0].fx if len(trades) == 1 else None,
                     "Closing price": price, "Dividend change": dividends, "Change before fees": move, "Fees saved": fees,
                     "Ending balance change": move + fees})
    return pd.DataFrame(rows)


def _result(base, other, base_drawdown, curve, carried, note=""):
    changes = balance_changes(base, other)
    impact = -changes["Ending balance change"]
    # Avoid classifying machine noise as a winning or losing decision.
    if abs(impact) < 1e-9:
        impact = 0.0
    if carried:
        prior = ", ".join(f"{t} ({d.date()})" for t, d in sorted(carried.items()))
        note = f"Earlier closing prices used for {prior}. {note}".strip()
    return {"Impact": impact, "Opportunity cost": max(0.0, -impact),
            "Balance if skipped": other.balance,
            "Before fees if skipped": changes["Investment change before direct fees"],
            "Fees saved if skipped": changes["Fees saved"],
            "Drawdown change if skipped (pp)": 100 * (drawdown(curve, 100)[0].min() - base_drawdown),
            "XIRR if skipped (%)": 100 * other.xirr,
            "Status": "Estimate" if carried else "Ranked", "Notes": note}


def _ranked(rows):
    # Estimates and unavailable comparisons stay outside the leaderboard.
    priority = {"Ranked": 0, "Estimate": 1, "Unavailable": 2}
    rows.sort(key=lambda r: (priority[r["Status"]], -r.get("Impact", 0)))
    return pd.DataFrame(rows)


def statement_decisions(fills, closes, opening_cash, original):
    """Remove one fill and its fee. Recalculate eligible dividends at the original net rate."""
    end = original.returns.end
    timeline = statement_timeline(fills, closes, end)
    worst = drawdown(original.daily["Performance per 100"], 100)[0].min()
    rows = []
    for fill in fills:
        if fill.action not in ("Buy", "Sell") or fill.day > end:
            continue
        row = {"Line": fill.line, "Date": fill.day.date(),
               "Trade": f"{fill.action} {fill.quantity:g} {fill.ticker} at {fill.price:g} {fill.currency}"}
        try:
            other = replay_timeline(timeline, opening_cash, skipped=(fill.line,), recorded_income=original.income)
        except PortfolioError as exc:
            row.update(Status="Unavailable", Notes=str(exc))
        else:
            dates = original.last_close_dates | other.last_close_dates
            carried = {t: d for t, d in dates.items() if d < end}
            row.update(_result(original.returns, other.returns, worst, other.daily["Performance per 100"], carried,
                               income_note(other.income)))
            row["Dividend change if skipped"] = fsum(p.change for p in other.income.values())
            if uncertain_income(other.income, [fill]):
                row["Status"] = "Estimate"
        rows.append(row)
    return _ranked(rows)


def prior_closes(view):
    quotes = view.inputs.quotes
    return {t: quotes[t].last_valid_index() for t, value in view.positions.iloc[-1].items()
            if value > 0 and pd.isna(quotes[t].iloc[-1])}


def executed_orders(original):
    history = original.history
    return set(history.loc[(history["Account sold"] > 0) | (history["Account bought"] > 0), "Log row"])


def replay_without_order(original, row, executed=None):
    """Omit the entire instruction, including legs filled at different exchange closes."""
    if row in original.pending:
        raise PortfolioError("The order is still pending or only partially executed.")
    if row not in (executed if executed is not None else executed_orders(original)):
        raise PortfolioError("This instruction placed no orders.")
    other = replay(original.inputs, [trade for trade in original.trades if trade.row != row])
    pending = sorted(set(other.pending) - set(original.pending))
    if pending:
        raise PortfolioError(f"Skipping this trade leaves rows {pending} pending.")
    return other


def decision_orders(original):
    """A cash-only opening row funds the account without placing a trade."""
    return [t for t in original.trades
            if t.date <= original.returns.end and t.action not in CASH_ACTIONS
            and (t.action != "Initial" or t.buys)]


def portfolio_decisions(original):
    """Drop one original instruction, including all execution legs, and rerun later rules."""
    worst = drawdown(original.ledger.Portfolio, 100)[0].min()
    executed = executed_orders(original)
    carried = prior_closes(original)
    rows = []
    for trade in decision_orders(original):
        tickers = " → ".join(filter(None, (", ".join(trade.sells), ", ".join(trade.buys))))
        row = {"Row": trade.row, "Date": trade.date.date(), "Trade": f"{trade.action} {tickers}".strip()}
        try:
            other = replay_without_order(original, trade.row, executed)
        except PortfolioError as exc:
            row.update(Status="Unavailable", Notes=str(exc))
        else:
            idle = sorted(set(other.no_orders["Log row"]) - set(original.no_orders["Log row"]))
            note = f"Rows {idle} now place no orders." if idle else ""
            row.update(_result(original.returns, other.returns, worst, other.ledger.Portfolio,
                               carried | prior_closes(other), note))
        rows.append(row)
    return _ranked(rows)
