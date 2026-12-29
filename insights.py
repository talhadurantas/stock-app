"""Deterministic explanations of the original account and one-trade replays."""

from dataclasses import dataclass
from math import isfinite

from analytics import drawdown


@dataclass(frozen=True)
class Insight:
    title: str
    headline: str
    detail: str


@dataclass(frozen=True)
class Report:
    period: str
    outcome: Insight
    risk: Insight
    decision: Insight
    evidence: tuple[tuple[str, str], ...]
    warning: str = ""

    def as_text(self):
        lines = ["Portfolio insights", self.period, self.warning]
        for item in (self.outcome, self.risk, self.decision):
            lines.extend(["", item.title, item.headline, item.detail])
        lines.extend(["", "How the numbers were calculated"])
        lines.extend(f"{title} — {detail}" for title, detail in self.evidence)
        return "\n".join(lines)


def number(value):
    # Keep direction and displayed precision consistent, including near-zero changes.
    return f"{0 if abs(value) < .005 else value:,.2f}"


def day(stamp):
    return stamp.strftime("%d %b %Y").lstrip("0")


def risk_insight(curve, funded):
    declines, peak, trough = drawdown(curve, opening=100)
    depth = max(0., -100 * declines.min())
    high = max(100., curve.at[peak])
    low = curve.at[trough]
    if not funded:
        return Insight("Biggest drop", "No funded close", "The balance was zero at every close in this window."), depth, ""
    if depth < .005:
        detail = ("Only one closing value is available." if len(curve) == 1 else
                  "There was no decline from a prior high at the displayed precision.")
        return Insight("Biggest drop", "0.00%", detail), depth, "No measurable decline from a peak or the opening 100."
    start = "the opening level" if curve.at[peak] < 100 else f"the {day(peak)} high"
    recovery = curve.loc[trough:]
    recovered = recovery[recovery >= high]
    rebound = (f"It recovered by {day(recovered.index[0])}." if not recovered.empty
               else "It had not recovered by the last close.")
    text = f"Performance fell from {start} to a low on {day(trough)}. {rebound}"
    proof = (f"Performance per 100 fell from {high:,.4f} to {low:,.4f}. "
             f"The decline is 1 minus the low divided by the peak. Recovery is the first close back at that peak or higher.")
    return Insight("Biggest drop", f"{number(depth)}%", text), depth, proof


def price_context(line, fills, closes, end, currency):
    """Compare booked and closing prices in account money only when share units match."""
    position = next(i for i, fill in enumerate(fills) if fill.line == line)
    trade = fills[position]
    if any(f.action == "Split" and f.ticker == trade.ticker and f.day <= end for f in fills[position+1:]):
        return ""
    if end not in closes.index or trade.ticker not in closes:
        return ""
    price = closes.at[end, trade.ticker]
    booked = trade.price * trade.fx
    if not isfinite(price) or number(price) == number(booked):
        return ""
    direction = "above" if price > booked else "below"
    action = "sale" if trade.action == "Sell" else "purchase"
    return (f"{trade.ticker} closed at {number(price)} {currency}, {direction} the {action} price of "
            f"{number(booked)} {currency}. ")


def trade_insight(table, depth, currency, blocked, price_note=None):
    """Impact is original minus skipped. The drawdown delta uses the reverse convention."""
    title = "Trade comparisons"
    if blocked:
        return Insight(title, "Check the account first", "Trade highlights are paused until the original values are verified."), []
    if table is None:
        return Insight(title, "Long history", "Select Rank trades under Decision impact to compare every trade."), []
    if table.empty:
        return Insight(title, "No trades to compare", "Cash movements and standalone fees are excluded."), []

    ranked = table[table.Status == "Ranked"]
    coverage = (f"{len(ranked)} of {len(table)} trades qualified. "
                f"{(table.Status == 'Estimate').sum()} estimated and {(table.Status == 'Unavailable').sum()} unavailable. "
                "We compare each omission separately and never add the effects together.")
    evidence = [("Comparison coverage", coverage)]
    if ranked.empty:
        return Insight(title, "No reliable comparison", "All replays needed estimates or could not be completed."), evidence

    # Select the largest absolute change, not the first row in the signed ranking.
    impacts = ranked.Impact.abs()
    item = ranked.loc[impacts.idxmax()]
    if abs(item.Impact) < .005:
        return Insight(title, "No material balance change",
                       "No eligible trade changed the ending balance at the displayed precision."), evidence

    field = "Line" if "Line" in table else "Row"
    when = day(item.Date) if field == "Line" else f"ordered {day(item.Date)}"
    label = f"{field} {item[field]} · {when} · {item.Trade}"
    amount = f"{number(abs(item.Impact))} {currency}"
    direction = "more" if item.Impact < 0 else "less"
    change = -item["Drawdown change if skipped (pp)"]
    skipped_depth = max(0., depth + change)
    context = price_note(item.Line) if price_note and field == "Line" else ""
    message = context + f"Skipping this trade would have left you with {amount} {direction} at the end."
    if abs(change) < .005:
        message += " The biggest drop would have been about the same."
    else:
        adjective = "deeper" if change > 0 else "shallower"
        message += (f" The biggest drop would have been {adjective} at {number(skipped_depth)}% "
                    f"instead of {number(depth)}%.")
    if not context and item.Impact < 0 and change >= .005:
        message += " The trade softened the decline but reduced the final balance."
    elif not context and item.Impact > 0 and change <= -.005:
        message += " The trade increased the final balance at the cost of a deeper decline."

    title = "Largest trade effect"
    ties = sum(number(value) == number(abs(item.Impact)) for value in impacts)
    if ties > 1:
        title = "Joint largest trade effect"
    evidence.append(("Without this trade",
                     f"Ending balance {number(item['Balance if skipped'])} {currency}. "
                     f"Change before direct fees {number(item['Before fees if skipped'])} {currency}, "
                     f"fees saved {number(item['Fees saved if skipped'])} {currency}. "
                     f"Change in the size of the worst drop {number(change)} percentage points."))
    logic = ("Later fills, currency conversions and interest stay as booked. Eligible dividends follow the shares."
             if field == "Line" else
             "The replay removes all legs of the instruction and recalculates later orders using the same prices.")
    evidence.append(("Replay rules", f"{logic} {item.Notes}".strip()))
    return Insight(title, label, message), evidence


def build_report(account, curve, currency, table, *, funded=True, benchmark=None, stale=False,
                 reconciled=True, pending=(), carried=False, price_note=None):
    """Money covers funding to date. Performance and risk use only the plotted period."""
    start, end = curve.index[0], curve.index[-1]
    period = f"Original history · {day(start)} – {day(end)}"
    gain = account.balance - account.contributed
    outcome_title = "Gain or loss since funding"
    if abs(gain) < .005:
        headline = "Break-even"
    else:
        headline = f"{number(abs(gain))} {currency} " + ("gain" if gain > 0 else "loss")
    funding = (f"net contributions of {number(account.contributed)} {currency}" if account.contributed >= 0
               else f"net withdrawals of {number(-account.contributed)} {currency}")
    detail = f"The account ended at {number(account.balance)} {currency} after {funding}."
    total = 100 * (curve.iloc[-1] / 100 - 1)
    if not funded and abs(gain) < .005:
        headline = "No gain or loss"
    if funded:
        detail += f" The return adjusted for cash flows was {number(total)}%."
    if account.start < start:
        detail += f" The gain or loss includes activity since {day(account.start)}, before this chart starts."

    risk, depth, risk_proof = risk_insight(curve, funded)
    evidence = [("Investment result",
                 f"Since {day(account.start)}, ending balance ({number(account.balance)} {currency}) minus net "
                 f"contributions ({number(account.contributed)} {currency}) equals {number(gain)} {currency}. "
                 "Net contributions are opening cash plus deposits minus withdrawals. "
                 f"Fees of {number(account.fees)} {currency} are already included in the balance.")]
    if funded:
        evidence.append(("Return in the chart window",
                         f"An opening 100 ended at {curve.iloc[-1]:,.4f} after adjusting for deposits and withdrawals. "
                         "The return is the ending value divided by 100, minus one."))
        if benchmark is not None:
            symbol, reference, observed = benchmark
            gap = total - reference
            relative = ("in line with" if abs(gap) < .005 else
                        f"{number(abs(gap))} percentage points " + ("above" if gap > 0 else "below"))
            if observed and isfinite(reference):
                detail += f" That was {relative} {symbol}."
                evidence.append(("Benchmark", f"{symbol} returned {number(reference)}% over the same window."))
            else:
                evidence.append(("Benchmark", f"{symbol} lacks a fresh close at one or both ends of this window."))
        evidence.append(("Peak to low", risk_proof))
    if carried:
        evidence.append(("Price coverage", "At least one holding used an earlier close during this window."))

    warnings = []
    if stale:
        warnings.append("Estimated values. The last valuation uses earlier closing prices.")
    if not reconciled:
        warnings.append("Unverified replay. Cash or holdings differ from the closing statement.")
    if pending:
        warnings.append("Some instructions are pending or partially filled. The report uses executed activity only.")
    decision, facts = trade_insight(table, depth, currency, stale or not reconciled, price_note)
    evidence.extend(facts)
    return Report(period, Insight(outcome_title, headline, detail), risk, decision, tuple(evidence), " ".join(warnings))
