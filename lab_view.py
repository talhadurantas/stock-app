"""Interactive, session-local experiments. The saved scenario and replay are independent."""

from html import escape

import pandas as pd
import streamlit as st

from appearance import loading
from charts import comparison_chart
from lab import (Experiment, date_text, eligible_orders, log_trial, shares, sizes, statement_dates,
                 statement_trial, traded_days, trial)
from transactions import PortfolioError


def controls(original, currency, prefix, statement):
    if statement:
        fills, closes, _ = statement
        orders = {f.line: f for f in fills if f.action in ("Buy", "Sell") and f.day <= original.returns.end}

        def label(line):
            f = orders[line]
            return f"Line {line} · {date_text(f.day)} · {f.action} {f.quantity:g} {f.ticker} at {f.price:g} {f.currency}"
    else:
        orders = eligible_orders(original)

        def label(row):
            t = orders[row]
            names = " → ".join(filter(None, (", ".join(t.sells), ", ".join(t.buys))))
            return f"Row {row} · {date_text(t.date)} · {t.action} {names}".strip()

    if not orders:
        st.caption("The lab needs a completed purchase or sale. Cash movements and pending orders stay in the original.")
        return None
    default = next((i for i, order in enumerate(orders.values()) if order.action in ("Sell", "Sell & Buy")), 0)
    with st.grid(columns=2, min_column_width=310):
        row = st.selectbox("Original trade", list(orders), index=default, format_func=label, key=prefix + "_trade")
        order = orders[row]
        key = f"{prefix}_{row}"
        sale = order.action in ("Sell", "Sell & Buy", "Rebalance")
        linked = order.action in ("Sell & Buy", "Rebalance")
        verb = "Move" if linked else "Sell" if sale else "Buy"
        dates = statement_dates(original, closes, order) if statement else original.inputs.sessions.days
        day = order.day if statement else traded_days(original, row)[0]
        earlier, later = dates[dates < day], dates[dates > day]
        moves = [(verb + " earlier", earlier), (verb + " later", later)]
        if not sale:
            moves.reverse()
        choices = {name: days for name, days in moves if len(days)}
        options = list(choices)
        if statement or sizes(order):
            options.append("Change size")
        if sale:
            options.append("Hold instead")
        action = st.radio("Experiment", options, horizontal=True, key=key + "_action")
    if action == "Hold instead":
        st.caption("Keep the position by skipping the entire order and its fee. Linked purchases are skipped too."
                   if linked else "Keep the shares by skipping this sale and its fee. Later activity still applies.")
        return Experiment(row, "hold")
    if action == "Change size":
        if statement:
            size = st.number_input("New share count", min_value=0., value=order.quantity / 2,
                                   step=1., format="%.6f", key=key + "_size")
            st.caption(f"Original order · {shares(order.quantity)}. The booked price, FX and flat fee stay fixed.")
            return Experiment(row, "size", size=size)
        legs = sizes(order)
        with st.grid(columns=2, min_column_width=230):
            leg = st.selectbox("Position", list(legs), format_func=lambda pair: " ".join(pair), key=key + "_leg")
            weight = legs[leg] * 100
            size = st.number_input("New percentage", min_value=0., max_value=100., value=float(weight / 2),
                                   step=1., format="%.4f", key=key + f"_size_{list(legs).index(leg)}")
        budget = {"Sell & Buy": "sale proceeds", "Rebalance": "rebalanced portfolio"}.get(order.action, "available cash")
        basis = "shares held" if leg[0] == "Sell" else budget + " after fees"
        st.caption(f"Original allocation · {weight:g}% of {basis}. Other percentages stay fixed.")
        return Experiment(row, "size", size=size, leg=leg)
    available = choices[action]
    nearest = available[-1] if action.endswith("earlier") else available[0]
    if statement:
        def price_label(d):
            return f"{date_text(d)} · {closes.at[d, order.ticker]:,.4f} {currency} per share"

        when = st.selectbox("New closing date", list(available), index=available.get_loc(nearest),
                            format_func=price_label, key=key + "_" + action)
        st.caption("Only supplied closes are available. The order uses that day's price and FX after recorded activity. "
                   "Share counts adjust for splits. Later fills and flat fees stay fixed. Eligible dividends follow the shares.")
    else:
        requested = st.date_input("New order date", value=nearest.date(), min_value=available[0].date(),
                                  max_value=available[-1].date(), key=key + "_" + action)
        if not requested:
            return None
        when = pd.Timestamp(requested)
        st.caption("Move the whole order. Each leg uses its next eligible exchange close. Later orders are recalculated "
                   "with the same prices, funding, cash interest and fee rules.")
    return Experiment(row, "move", date=when)


def show_result(base, result, currency):
    diff = result.balance.iloc[-1] - base.balance.iloc[-1]
    risk = result.drop - base.drop
    risk_text = ("About the same" if abs(risk) < .005 else
                 f"{abs(risk):.2f} pp " + ("deeper" if risk > 0 else "shallower"))
    if base.estimated or result.estimated:
        st.warning("Estimated comparison. At least one ending position uses an earlier closing price.")
    if result.notes:
        st.info(result.notes)
    if abs(diff) < .005:
        diff = 0.
    unit = escape(currency)
    st.html(f"""
        <section class="pv-lab-result" aria-label="Experiment result">
          <strong>{escape(result.change)}</strong><p>{escape(result.execution)}</p>
          <div class="pv-lab-numbers">
            <div>Ending balance<b>{result.balance.iloc[-1]:,.2f} {unit}</b>
              <span>Original {base.balance.iloc[-1]:,.2f} {unit}</span></div>
            <div>Change in balance<b>{diff:+,.2f} {unit}</b>
              <span>Fees {result.fees:,.2f} vs {base.fees:,.2f} {unit}</span></div>
            <div>Biggest drop<b>{result.drop:.2f}% vs {base.drop:.2f}%</b>
              <span>{risk_text}</span></div>
          </div>
        </section>""")
    series = pd.DataFrame({"Original": base.balance, "Experiment": result.balance})
    st.altair_chart(comparison_chart(series, f"Balance ({currency})").properties(height=220), width="stretch",
                    alt="Original and experimental account balances at each close.")
    st.caption("Balance includes cash flows. The biggest drop uses performance adjusted for deposits and withdrawals. "
               "The difference in drop size is in percentage points (pp).")


def history_html(rows, currency):
    body = []
    for result in rows:
        diff = result.balance.iloc[-1] - rows[0].balance.iloc[-1]
        change = f"{diff:+,.2f}" if abs(diff) >= .005 else "0.00"
        estimate = " · Estimate" if result.estimated else ""
        body.append(f'<div><strong>{escape(result.change)}{estimate}</strong>'
                    f'<span>Balance <b>{result.balance.iloc[-1]:,.2f}</b></span>'
                    f'<span>Change <b>{change}</b></span><span>Drop <b>{result.drop:.2f}%</b></span></div>')
    return (f'<section class="pv-lab-history" aria-label="Recent experiments">'
            f'<h4>Recent experiments · {escape(currency)}</h4>{"".join(body)}</section>')


@st.fragment
def lab_controls(original, currency, prefix, snapshot, statement):
    # Preserve results across unrelated reruns. A new price file or analysis starts a clean lab.
    state = st.session_state
    history_key = prefix + "_history"
    if state.get(prefix + "_source") != snapshot:
        for name in list(state):
            if name.startswith(prefix + "_"):
                del state[name]
        state[prefix + "_source"] = snapshot
    runs = state.setdefault(history_key, {})
    edit = controls(original, currency, prefix, statement)
    if edit is None:
        return
    with st.container(horizontal=True):
        run = st.button("Run experiment", type="primary", icon=":material/science:", key=prefix + "_run")
        if st.button("Clear experiments", key=prefix + "_clear"):
            runs.clear()
    if run:
        try:
            with loading("Replaying the changed trade…"):
                if statement:
                    result = statement_trial(original, *statement, currency, edit)
                else:
                    result = log_trial(original, edit)
        except PortfolioError as exc:
            st.warning(f"Experiment unavailable. {exc}")
        else:
            runs.pop(edit, None)
            runs[edit] = result
            if len(runs) > 5:
                runs.pop(next(iter(runs)))
    if not runs:
        return
    base = trial(original)
    if edit in runs:
        show_result(base, runs[edit], currency)
    else:
        st.caption("Run the new selection to compare it with your previous experiments.")
    rows = [base, *reversed(runs.values())]
    table = pd.DataFrame([r.summary(currency) for r in rows])
    table.insert(1, f"Change ({currency})", [r.balance.iloc[-1] - base.balance.iloc[-1] for r in rows])
    table.insert(2, "Biggest drop (%)", table.pop("Biggest drop (%)"))
    if len(runs) > 1 or edit not in runs:
        st.html(history_html(rows, currency))
    st.download_button("Download experiments", table.to_csv(index=False), "what_if_lab.csv",
                       "text/csv", key=prefix + "_download", on_click="ignore")
    st.caption("The last five experiments stay in this session until you clear them or change the source analysis. "
               "They are separate from the saved project.")


def show_lab(original, currency, *, statement=None, snapshot=None, reconciled=True):
    with st.container(key="what_if_lab", border=True):
        st.subheader("Advanced What-If Lab", anchor="what-if-lab")
        st.caption("Change one trade at a time. Each experiment starts from your original history and leaves your "
                   "what-if selection untouched.")
        if not reconciled:
            st.warning("The original account does not match the statement. Check the balances before running experiments.")
            return
        lab_controls(original, currency, "lab_fills" if statement else "lab_log", snapshot, statement)
