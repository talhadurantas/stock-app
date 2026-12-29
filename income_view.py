"""Explain statement income, the assumptions behind a replay and any balance differences."""

from html import escape
from math import fsum

import pandas as pd
import streamlit as st


def show_mismatch(notices, matched, account):
    differences = matched[~matched.Match]
    if differences.empty:
        return
    notices.warning("The original replay differs from the closing statement. Check the discrepancies below.")
    cash = differences[differences.Type == "Cash"]
    if not cash.empty:
        gap = cash.Difference.iloc[0]
        direction = "above" if gap > 0 else "below"
        checks = ("a missing fee, tax or withdrawal, or a duplicated credit" if gap > 0 else
                  "a missing deposit, dividend or interest payment, or a duplicated charge")
        notices.write(f"Cash is **{abs(gap):,.2f} {account} {direction}** the statement. "
                      f"Check opening cash, booked FX and trade amounts. Also look for {checks}.")
    holdings = differences[differences.Type == "Holding"]
    if not holdings.empty:
        notices.write("Check missing or repeated purchases and sales, opening holdings and split ratios. "
                      "A positive difference means the replay holds more shares.")
        notices.dataframe(holdings[["Ticker", "Statement", "Replay", "Difference"]], width="stretch", hide_index=True)
    notices.caption("These are checks to make. The app has left your recorded quantities and cash unchanged.")


def payment_table(payments, account, compare):
    rows = []
    for p in payments:
        # Preserve text labels when the file is opened in a spreadsheet.
        ticker = "'" + p.ticker if p.ticker.startswith(("=", "+", "-", "@")) else p.ticker
        rule = p.limitation or ("Fixed interest" if p.kind == "Interest" else "Net per eligible share")
        row = {"Line": p.line, "Payment date": p.paid.date(), "Type": p.kind, "Ticker": ticker,
               f"Booked ({account})": p.booked}
        if compare:
            row.update({f"What-if ({account})": p.amount, f"Change ({account})": p.change})
        row.update({"Ex-date": p.ex_date.date() if p.ex_date is not None else None,
                    "Original eligible shares": p.original_shares, f"Net per share ({account})": p.net_per_share})
        if compare:
            row["What-if eligible shares"] = p.shares
        row["Calculation"] = rule
        rows.append(row)
    return pd.DataFrame(rows)


def show_income(views, account):
    compare = "What-if" in views
    payments = list(views.get("What-if", views["Original"]).income.values())
    if not payments:
        return
    cards = []
    for label, kind in (("Dividends", "Dividend"), ("Interest", "Interest"), ("Unclassified income", "Unclassified income")):
        entries = [p for p in payments if p.kind == kind]
        if entries:
            booked = fsum(p.booked for p in entries)
            cards.append(f"<div>{label}<strong>{booked:,.2f} {account}</strong></div>")
    if compare:
        total = fsum(p.amount for p in payments)
        change = fsum(p.change for p in payments)
        cards.append(f'<div>What-if income<strong>{total:,.2f} {account}</strong></div>')
        cards.append(f'<div>Income change<strong>{change:+,.2f} {account}</strong></div>')

    linked = [p for p in payments if p.net_per_share is not None]
    detail = ""
    if linked:
        example = next((p for p in linked if p.change), linked[0])
        shares = f"{example.original_shares:g}" + (f" → {example.shares:g}" if compare else "")
        rate = f"{example.net_per_share:,.6f}".rstrip("0").rstrip(".")
        detail = (f"<p><b>{escape(example.ticker)}</b> · {example.ex_date:%d %b %Y} ex-date · "
                  f"{shares} eligible shares · {rate} {account} net per share · paid {example.paid:%d %b %Y}</p>")
    st.html(f'<section class="pv-income" aria-label="Statement income"><h3>Cash income</h3>'
            f'<div class="pv-income-totals">{"".join(cards)}</div>{detail}</section>')
    if linked:
        st.caption("The original uses the recorded net payment. Each what-if uses the same net amount per share "
                   "held before the ex-date, credited on the recorded payment date. Interest stays fixed.")
    limited = [p for p in payments if p.limitation]
    if limited:
        first = limited[0]
        st.warning(f"Line {first.line} · {first.limitation} The replay keeps the recorded amount. "
                   "Check Payment details for all fixed amounts. The payment date never substitutes for an ex-date.")
    table = payment_table(payments, account, compare)
    with st.expander("Payment details", expanded=bool(limited)):
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Only recorded payments are included. A dividend absent from the statement cannot be reconstructed. "
                   "Figures use net cash in account currency and UTC dates. Rates shown above are rounded.")
        st.download_button("Download income CSV", table.to_csv(index=False), "statement_income.csv", "text/csv",
                           key="income_csv", on_click="ignore")
