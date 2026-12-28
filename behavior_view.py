"""An evidence-first view of the trades actually executed in each history."""

from html import escape

import pandas as pd
import streamlit as st

from behavior import log_behavior, statement_behavior
from insights import day


TOPICS = ("Sale timing", "Below cost", "Trading pace")
HORIZONS = {"5 closes later": 5, "20 closes later": 20, "60 closes later": 60, "Final close": None}


def signed(value):
    return f"{value:+.2f}%" if abs(value) >= .005 else "0.00%"


def counted(n, label):
    return f"{n:,} {label}" + ("" if n == 1 else "s")


def panel(title, items=(), text="", note=""):
    tiles = "".join(f"<div><span>{escape(label)}</span><b>{escape(value)}</b><small>{escape(detail)}</small></div>"
                    for label, value, detail in items)
    grid = f'<div class="pv-behavior-tiles">{tiles}</div>' if tiles else ""
    caption = f'<p class="pv-behavior-note">{escape(note)}</p>' if note else ""
    detail = f"<p>{escape(text)}</p>" if text else ""
    st.html(f'<section class="pv-behavior" aria-label="Trading behavior"><strong>{escape(title)}</strong>'
            f'{grid}{detail}{caption}</section>')


def timing(report, ref, prefix, currency):
    trades = report.trades
    if not trades.Side.eq("Sell").any():
        panel("No sales in this window.", text="Open Trading pace to review purchases and trading fees.")
        return trades

    with st.grid(columns=2, min_column_width=275):
        horizon = st.selectbox("Check the price", list(HORIZONS), key=prefix + "_horizon")
        sales = report.sale_timing(HORIZONS[horizon])
        # The selection uses a display index. Preserve original order and line IDs in the CSV.
        choices = [f"{r.Ticker} · {ref} {r.Reference} · {day(r.Date)}" for r in sales.itertuples()]
        selected = st.selectbox("Inspect sale", choices, index=len(choices)-1, key=prefix + "_sale") if len(choices) > 1 else choices[0]
    sale = sales.iloc[choices.index(selected)]
    checked = sales.loc[sales["Later result"] != "Unavailable"]
    winners = checked.loc[checked["Sale result"] == "Gain"]
    higher = winners["Later result"].eq("Higher").sum()
    if len(winners) == 1:
        movement = {"Higher": "rose further", "Lower": "fell", "Flat": "stayed flat"}
        trade = winners.iloc[0]
        title = f"{trade.Ticker} {movement[trade['Later result']]} after the sale above cost."
    elif len(winners):
        title = f"The price rose further after {higher} of {len(winners)} sales above cost."
    elif len(checked):
        title = "None of the sales with a later price were above cost."
    else:
        title = "No sale has a later price for this interval."
    ready = pd.notna(sale["Later date"])
    follow = (f"{sale['Later price']:,.2f}", day(sale["Later date"])) if ready else ("—", "No later price")
    items = [("Average entry", f"{sale['Average entry']:,.2f}", currency + " per share"),
             ("Sale price", f"{sale.Price:,.2f}", day(sale.Date)), (horizon, *follow)]
    text = f"{sale.Ticker} · {ref} {sale.Reference} · Sale versus entry {signed(sale['Sale vs entry (%)'])}."
    if ready:
        text += f" The subsequent price change was {signed(sale['Later move (%)'])}."
    else:
        text += " This sale is excluded from the follow-up count."
    note = f"Later prices available for {len(checked)} of {len(sales)} sales." if len(sales) > 1 else ""
    if len(winners) == 1:
        note = (note + " One sale above cost is too little evidence to establish a habit.").strip()
    panel(title, items, text, note)
    st.caption("Only observed closes after the sale date count. A later price describes the stock’s move. "
               "It ignores how you used the proceeds. Decision impact replays the account without the trade.")
    return sales.assign(Interval=horizon)


def below_cost(report):
    table = report.periods
    sales = report.trades
    count = len(table)
    still = table.Status.eq("Still below").sum()
    title = f"{counted(count, 'period')} below average entry" if count else "No observed close below average entry."

    gains = sales.loc[sales["Sale result"] == "Gain", "Position age (days)"]
    losses = sales.loc[sales["Sale result"] == "Loss", "Position age (days)"]

    def age(values):
        if values.empty:
            return "—", "No matching sales"
        median = values.median()
        return f"{median:g} " + ("day" if median == 1 else "days"), counted(len(values), "sale")

    longest = counted(table.iloc[0]["Closes below"], "close") if count else "—"
    items = [("Longest stretch", longest, f"{still} still below at the end"),
             ("Age at a gain", *age(gains)), ("Age at a loss", *age(losses))]
    text = ""
    if count:
        run = table.iloc[0]
        when = day(run["First below"])
        if run["First below"] != run["Last below"]:
            when += " – " + day(run["Last below"])
        text = (f"{run.Ticker} · {when} · Deepest gap {signed(run['Worst vs entry (%)'])}. "
                f"{run.Status}")
        if pd.notna(run["Resolution date"]):
            text += " on " + day(run["Resolution date"])
        text += "."
    if len(gains) and len(losses):
        gap = losses.median() - gains.median()
        if gap:
            direction = "longer" if gap > 0 else "shorter"
            unit = "day" if abs(gap) == 1 else "days"
            text += f" The median holding period was {abs(gap):g} {unit} {direction} for sales at a loss."
    panel(title, items, text.strip(), "Age is the median number of calendar days from opening a position to each sale. "
          "Partial sales keep the original opening date.")
    st.caption("Each stretch counts observed closes after trades. Missing quotes add no days. "
               "Buying more can change average entry. Fully selling ends the stretch.")
    return table


def pace(report, ref, currency):
    trades = report.trades
    reversals = trades.loc[trades["Reversal within 7 days"].eq(True)]
    count = trades.Reference.nunique()
    units = "fill" if ref == "Line" else "order"
    title = f"{counted(count, units)} across {counted(trades.Date.nunique(), 'trading day')}"
    items = [("Buys · sells", f"{trades.Side.eq('Buy').sum()} · {trades.Side.eq('Sell').sum()}", "By security"),
             ("Quick reversals", str(len(reversals)), "Within 7 days"),
             ("Trading fees", f"{report.fees:,.2f} {currency}", "Charged once")]
    if len(reversals):
        last = reversals.iloc[-1]
        gap = last["Days since previous trade"]
        when = "on the same date" if gap == 0 else counted(int(gap), "day") + " apart"
        text = (f"Latest reversal · {last.Ticker} · {last['Previous side']} → {last.Side}, {when}. "
                f"{ref} {last.Reference} on {day(last.Date)}.")
    else:
        text = "No change of direction within seven calendar days."
    panel(title, items, text, "A quick reversal means switching between buying and selling the same security "
          "on separate instructions. Planned rebalancing can also cause reversals.")
    if count:
        months = report.busiest_months()
        if len(months) > 1:
            top = months.sort_values(ascending=False, kind="stable").head(5)
            bars = "".join(f'<div><span>{month:%b %Y}</span><i style="width:{n/top.max()*100:.4f}%"></i>'
                           f'<b>{n}</b></div>' for month, n in top.items())
            st.html(f'<section class="pv-trading-months" aria-label="Most active months">'
                    f'<strong>Most active months · {units}s</strong>{bars}</section>')
    st.caption("Counts include opening purchases. Cash transfers, standalone fees, splits and unfilled orders are excluded. "
               "Several securities can trade under one order.")
    return trades


def export_table(table, report, topic, name, currency, ref):
    data = table.rename(columns={"Reference": ref}).copy()
    data["Ticker"] = data.Ticker.map(lambda t: "'" + t if t.startswith(("=", "+", "-", "@")) else t)
    data["History"] = name
    data["Analysis"] = topic
    data["Currency"] = currency
    data["Start"] = report.prices.index[0]
    data["End"] = report.prices.index[-1]
    data["Notes"] = " ".join(report.notes)
    return data


@st.fragment
def behavior_panel(original, other, currency, fills, closes, skipped):
    statement = closes is not None
    prefix = "behavior_fills" if statement else "behavior_log"
    ref = "Line" if statement else "Row"
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        topic = st.radio("Behavior analysis", TOPICS, horizontal=True, label_visibility="collapsed", key=prefix + "_topic")
        use_other = other is not None and st.toggle("Use what-if trades", key=prefix + "_alternative")
    view = other if use_other else original
    name = "What-if" if use_other else "Original"
    report = (statement_behavior(view, fills, closes, skipped if use_other else ()) if statement
              else log_behavior(view))
    start, end = report.prices.index[[0, -1]]
    st.caption(f"{name} · {day(start)} – {day(end)} · {currency} · Price comparisons exclude fees and cash income.")
    if report.notes:
        st.html(f'<p class="pv-risk-note">{escape(" ".join(report.notes))}</p>')
    if report.trades.empty and report.periods.empty:
        panel("No trades or below-cost periods in this window.", text="Only executed changes in holdings count.")
        return
    if topic == "Sale timing":
        data = timing(report, ref, prefix + ("_other" if use_other else "_original"), currency)
    elif topic == "Below cost":
        data = below_cost(report)
    else:
        data = pace(report, ref, currency)
    with st.expander("Behavior details and CSV"):
        st.caption("Average entry weights purchases by quantity in the reporting currency. Selling part of a position "
                   "leaves the average unchanged. Changes below 0.005% are treated as flat.")
        st.caption("Fills and prices use each date’s exchange rate and the final share units after recorded splits."
                   if statement else
                   "Log prices include provider adjustments for dividends and splits. Each row counts once. "
                   "Changes to one ticker in a row at the same close are netted.")
        if not data.empty:
            table = export_table(data, report, topic, name, currency, ref)
            st.dataframe(data.rename(columns={"Reference": ref}), hide_index=True, width="stretch")
            st.download_button("Behavior CSV", table.to_csv(index=False), "investor_behavior.csv", "text/csv",
                               key=prefix + "_csv", on_click="ignore")


def show_behavior(original, other, currency, *, fills=(), closes=None, skipped=(), reconciled=True):
    with st.container(key="behavior_panel", border=True):
        st.subheader("Investor behavior", anchor="investor-behavior")
        if not reconciled:
            st.info("Reconcile the closing cash and shares before reviewing trading behavior.")
            return
        behavior_panel(original, other, currency, fills, closes, skipped)
