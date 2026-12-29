"""Link the same closing valuation to the chart, allocation and executed orders."""

from hashlib import sha256
import json
from math import fsum
from pathlib import Path

import streamlit as st

from analytics import drawdown
from decisions import replay_without_order
from statements import replay_statement
from transactions import PortfolioError


ASSETS = Path(__file__).with_name("replay_ui")
_player = st.components.v2.component(
    "portfolio_replay",
    html=(ASSETS / "player.html").read_text(encoding="utf-8"),
    css=(ASSETS / "player.css").read_text(encoding="utf-8"),
    js=(ASSETS / "player.js").read_text(encoding="utf-8"),
)


def allocation(book, cash):
    """Bound the number of slices per close, keeping uninvested cash distinct."""
    assets = sorted(((t, value) for t, value in book.items() if value > 0),
                    key=lambda pair: (-pair[1], pair[0]))
    slices = assets[:5]
    if len(assets) > 5:
        slices.append(("Other", fsum(value for _, value in assets[5:])))
    if cash > 0:
        slices.append(("Cash", cash))
    return slices


def path_data(view, measure):
    if hasattr(view, "ledger"):
        performance = view.ledger.Portfolio
        account = view.account
        # The ledger is unitized and may have been rebased at the start of the window.
        scale = account.Balance.div(performance.where(performance > 0)).fillna(0)
        books = view.positions.mul(scale, axis=0).to_dict("records")
        quotes = view.inputs.quotes.reindex_like(view.positions)
        carried = (view.positions.gt(0) & quotes.isna()).any(axis=1)
    else:
        account = view.daily
        performance = account["Performance per 100"]
        books = view.positions
        carried = account["Carried closes"].astype(bool)
    return {
        "values": (account.Balance if measure == "Balance" else performance).tolist(),
        "books": [allocation(book, cash) for book, cash in zip(books, account.Cash, strict=True)],
        "carried": carried.tolist(),
        "ending": float(account.Balance.iloc[-1]),
        "fees": float(view.returns.fees),
        "drawdown": float(100 * drawdown(performance, 100)[0].min()),
    }


def statement_events(fills, end, currency):
    events = []
    for fill in fills:
        if fill.day > end:
            continue
        trade = fill.action in ("Buy", "Sell")
        if trade:
            title = f"{fill.action} {fill.quantity:g} {fill.ticker} at {fill.price:g} {fill.currency}"
        elif fill.action == "Split":
            title = f"{fill.ticker} split × {fill.quantity:g}"
        elif fill.action == "Dividend":
            name = f"{fill.ticker} dividend" if fill.ticker else "Unclassified income"
            title = f"{name} · booked {fill.amount:,.2f} {currency}"
        else:
            title = f"{fill.action} {fill.amount:,.2f} {currency}"
        detail = f"{fill.stamp:%H:%M} UTC"
        if fill.fee:
            detail += f" · Fee {fill.fee:,.2f} {currency}"
        events.append(dict(day=str(fill.day.date()), title=title, detail=detail, row=fill.line, trade=trade))
    return events


def log_events(view):
    events = []
    for event in view.executions.to_dict("records"):
        sold, bought = event["Account sold"], event["Account bought"]
        tickers = " → ".join(filter(None, (event["Sell order"], event["Buy tickers"])))
        title = f"{event['Action']} {tickers}".strip()
        amounts = [("Sold", sold), ("Bought", bought), ("Flow", event["External flow"]), ("Fee", event["Fee"])]
        details = [f"{name} {value:,.2f} {view.currency}" for name, value in amounts if value]
        if event["Note"]:
            details.append(event["Note"])
        row = event["Log row"]
        if row in view.pending:
            details.append("Partially executed")
        events.append(dict(day=str(event["Executed"].date()), title=title, detail=" · ".join(details),
                           row=row, trade=bool(sold or bought) and row not in view.pending))
    return events


def with_preview(data, row, calculate):
    """Resolve only a known, executed trade. The configured scenario stays untouched."""
    if type(row) is not int or not any(e["row"] == row and e["trade"] for e in data["events"]):
        return data
    try:
        other = path_data(calculate(row), data["measure"])
    except PortfolioError as exc:
        return dict(data, omit=row, error=str(exc))
    return dict(data, omit=row, other=other)


@st.fragment
def _render(data, key, calculate):
    # Selecting a trade reruns this fragment. Scrubbing and playback stay in the browser.
    row = st.session_state.get(key, {}).get("omit", 0)
    _player(data=with_preview(data, row, calculate), key=key,
            default={"omit": 0}, on_omit_change=lambda: None)


def show_player(index, original, other, events, currency, measure, source, calculate, markers=True):
    data = dict(days=index.strftime("%Y-%m-%d").tolist(), events=events, currency=currency,
                measure=measure, source=source, markers=markers, original=path_data(original, measure),
                other=path_data(other, measure) if other is not None else None)
    fingerprint = sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()[:20]
    _render(data, "replay_" + fingerprint, calculate)


def statement_player(views, fills, closes, opening, end, currency, measure):
    original = views["Original"]
    show_player(original.daily.index, original, views.get("What-if"), statement_events(fills, end, currency),
                currency, measure, "Line", lambda row: replay_statement(fills, closes, opening, end, skipped=[row]))


def log_player(original, other, markers):
    show_player(original.ledger.index, original, other, log_events(original), original.currency,
                "Performance per 100", "Row", lambda row: replay_without_order(original, row), markers)
