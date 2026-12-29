"""Single-instruction experiments on the same funded history and prices as the original."""

from dataclasses import dataclass, replace
from math import fsum, isfinite

import pandas as pd

from analytics import drawdown
from decisions import decision_orders, executed_orders, prior_closes
from income import income_note
from portfolio import replay
from statements import replay_timeline, statement_timeline
from transactions import PortfolioError


@dataclass(frozen=True)
class Experiment:
    row: int
    kind: str  # move, size or hold
    date: pd.Timestamp | None = None
    size: float | None = None
    leg: tuple[str, str] | None = None  # Side and ticker within a modeled instruction.


@dataclass
class Trial:
    change: str
    execution: str
    balance: pd.Series
    performance: pd.Series
    fees: float
    estimated: bool
    notes: str = ""

    @property
    def drop(self):
        return max(0., -100 * drawdown(self.performance, opening=100)[0].min())

    def summary(self, currency):
        return {"Experiment": self.change, "Execution": self.execution,
                f"Ending balance ({currency})": self.balance.iloc[-1],
                "Return (%)": self.performance.iloc[-1] - 100, "Biggest drop (%)": self.drop,
                f"Fees ({currency})": self.fees, "Estimated close": self.estimated, "Notes": self.notes,
                "Chart start": self.balance.index[0].date(), "Chart end": self.balance.index[-1].date()}


def trial(result, change="Original", execution="As recorded", notes=""):
    if hasattr(result, "daily"):
        balance = result.daily.Balance
        performance = result.daily["Performance per 100"]
        estimated = bool(result.daily["Carried closes"].iloc[-1])
    else:
        balance = result.account.Balance
        performance = result.ledger.Portfolio
        estimated = bool(prior_closes(result))
    if not isfinite(balance.iloc[-1]) or not isfinite(performance.iloc[-1]):
        raise PortfolioError("The replay has no finite closing value. Check the prices and order size.")
    return Trial(change, execution, balance, performance, result.returns.fees, estimated, notes)


def date_text(day):
    return day.strftime("%d %b %Y").lstrip("0")


def shares(quantity):
    return f"{quantity:g} " + ("share" if quantity == 1 else "shares")


def statement_dates(original, closes, fill):
    """Only explicit account-currency marks inside the original funding window."""
    if fill.ticker not in closes:
        return pd.DatetimeIndex([])
    prices = closes.loc[original.returns.start:original.returns.end, fill.ticker].dropna()
    return prices.index[prices.index != fill.day]


def moved_fill(fills, fill, when, price, currency):
    # A new order goes after all booked events on the target UTC day. Translate
    # the original number of shares into the share units at that precise point.
    quantity = fill.quantity
    before_original = True
    for event in fills:
        if event.line == fill.line:
            before_original = False
        if event.action == "Split" and event.ticker == fill.ticker:
            if before_original and event.day > when:
                quantity /= event.quantity
            elif not before_original and event.day <= when:
                quantity *= event.quantity
    if not isfinite(quantity * price) or quantity <= 0:
        raise PortfolioError("Check the split ratio, share count and closing price.")
    # read_closes has already applied this day's FX.
    return replace(fill, stamp=when.tz_localize("UTC"), quantity=quantity, price=price, currency=currency, fx=1.)


def statement_trial(original, fills, closes, opening, currency, edit):
    target = next((f for f in fills if f.line == edit.row and f.action in ("Buy", "Sell")
                   and f.day <= original.returns.end), None)
    if target is None:
        raise PortfolioError("Choose a filled purchase or sale from this statement.")
    label = f"Line {edit.row} · {target.action} {target.ticker}"
    if edit.kind == "hold" and target.action == "Sell":
        updated = None
        change = f"Line {edit.row} · Hold {target.ticker} instead of selling"
        execution = f"Skipped the {date_text(target.day)} sale and its fee."
    elif edit.kind == "size":
        qty = edit.size
        if qty is None or not isfinite(qty * target.price * target.fx) or qty <= 0 or qty == target.quantity:
            raise PortfolioError("Enter a positive share count different from the original.")
        updated = replace(target, quantity=qty)
        change = f"{label} · {shares(target.quantity)} → {shares(qty)}"
        execution = f"{date_text(target.day)} at the booked {target.price * target.fx:,.4f} {currency} per share."
    elif edit.kind == "move":
        if edit.date not in statement_dates(original, closes, target):
            raise PortfolioError("Choose a different date with a supplied close for this ticker.")
        updated = moved_fill(fills, target, edit.date, closes.at[edit.date, target.ticker], currency)
        change = f"{label} · {date_text(target.day)} → {date_text(edit.date)}"
        execution = (f"{shares(updated.quantity)} at the supplied close of {updated.price:,.4f} {currency} "
                     f"per share, after that day's activity.")
        if updated.quantity != target.quantity:
            execution += " Shares adjusted for splits."
    else:
        raise PortfolioError("Choose a supported change for this trade.")

    # Retain the original valuation dates even if we move the first or only fill.
    timeline = []
    for day, activity, quotes in statement_timeline(fills, closes, original.returns.end):
        events = [updated if f.line == edit.row else f for f in activity
                  if f.line != edit.row or edit.kind == "size"]
        if edit.kind == "move" and day == edit.date:
            events.append(updated)
        timeline.append((day, events, quotes))
    result = replay_timeline(timeline, opening, recorded_income=original.income)
    return trial(result, change, execution, notes=income_note(result.income))


def eligible_orders(original):
    executed = executed_orders(original) - set(original.pending)
    return {t.row: t for t in decision_orders(original) if t.row in executed}


def sizes(order):
    """Sale fractions refer to holdings. Buy fractions share a single budget."""
    sales = order.sell_fractions or (1.,) * len(order.sells)
    return {**{("Sell", t): w for t, w in zip(order.sells, sales)},
            **{("Buy", t): w for t, w in zip(order.buys, order.fractions)}}


def resize(order, edit):
    legs = sizes(order)
    if edit.leg not in legs or edit.size is None or not isfinite(edit.size) or not 0 < edit.size <= 100:
        raise PortfolioError("Choose a ticker and a percentage above zero and up to 100.")
    side, ticker = edit.leg
    if abs(legs[edit.leg] * 100 - edit.size) < 1e-10:
        raise PortfolioError("Choose a percentage different from the original.")
    legs[edit.leg] = edit.size / 100
    if side == "Sell":
        return replace(order, sell_fractions=tuple(legs["Sell", t] for t in order.sells))
    weights = tuple(legs["Buy", t] for t in order.buys)
    if fsum(weights) > 1 + 1e-12:
        raise PortfolioError("The combined buy weights exceed 100%. Reduce this weight or edit the full scenario.")
    return replace(order, fractions=weights)


def traded_days(view, row):
    history = view.history
    mask = (history["Log row"] == row) & ((history["Account sold"] > 0) | (history["Account bought"] > 0))
    return tuple(history.loc[mask, "Executed"].drop_duplicates())


def log_trial(original, edit):
    order = eligible_orders(original).get(edit.row)
    if order is None:
        raise PortfolioError("Choose a fully executed order.")
    label = f"Row {edit.row} · {order.action}"
    notes = []
    if edit.kind == "hold" and order.action in ("Sell", "Sell & Buy", "Rebalance"):
        updated = None
        change = f"Row {edit.row} · Hold instead · {order.action} on {date_text(order.date)}"
    elif edit.kind == "size":
        updated = resize(order, edit)
        side, ticker = edit.leg
        old = sizes(order)[edit.leg] * 100
        change = f"Row {edit.row} · {side} {ticker} · {old:g}% → {edit.size:g}%"
    elif edit.kind == "move":
        if edit.date is None or not original.returns.start <= edit.date <= original.returns.end:
            raise PortfolioError("Choose a date inside the funded history.")
        # Once delayed, an opening purchase may follow other trades. Only spend free cash.
        updated = replace(order, date=edit.date, action="Buy" if order.action == "Initial" else order.action)
        change = f"{label} · {date_text(order.date)} → {date_text(edit.date)}"
        if order.action == "Initial":
            notes.append("The opening allocation buys from available cash on the new date.")
    else:
        raise PortfolioError("Choose a supported change for this order.")
    orders = [t for t in original.trades if t.row != edit.row]
    if updated is not None:
        orders.append(updated)
    orders.sort(key=lambda t: (t.date, t.row))
    result = replay(original.inputs, orders)
    pending = sorted(set(result.pending) - set(original.pending))
    if pending:
        raise PortfolioError(f"This would leave rows {pending} pending. Choose an earlier date.")
    if updated is None:
        execution = "Skipped the entire order and its fee, including any linked purchases."
    else:
        days = traded_days(result, edit.row)
        if not days:
            raise PortfolioError("The changed order placed no trades. Check its cash and holdings.")
        if edit.kind == "move" and days == traded_days(original, edit.row):
            raise PortfolioError("That date gives the same execution close. Choose another session.")
        events = result.history[result.history["Log row"] == edit.row]
        amounts = [f"{action} {events[col].sum():,.2f} {original.currency}" for action, col in
                   (("sold", "Account sold"), ("bought", "Account bought")) if events[col].sum() > 0]
        execution = f"Executed {', '.join(map(date_text, days))} · {', '.join(amounts)}."
    idle = sorted(executed_orders(original) - executed_orders(result) - {edit.row})
    if idle:
        notes.append(f"Rows {idle} no longer place orders.")
    return trial(result, change, execution, " ".join(notes))
