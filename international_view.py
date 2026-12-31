"""Reporting currencies and the market observations behind a replay."""

from html import escape

import streamlit as st

from currencies import EXCHANGES, LISTINGS, SUPPORTED
from international import compare_histories
from sessions import venue


def market_help():
    st.caption("Regular US symbols use USD. Check these defaults against each listing, especially funds "
               "with multiple trading currencies. A quote override changes the currency only.")
    rows = [{"Suffix": "." + suffix if suffix else "No suffix", "Market": name, "Quote": currency}
            for suffix, (currency, _, name) in LISTINGS.items()]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Other suffixes require an explicit supported currency and use observed trading dates. "
               "Quotes in pounds or pence need conversion before import.")


def comparison_html(report, source):
    cards = []
    for code in SUPPORTED:
        if code in report.missing:
            cards.append(f'<div><b>{code}</b><strong>—</strong><small>Check {escape(report.missing[code])}</small></div>')
            continue
        row = report.summary.loc[code]
        value = row["Return (%)"]
        value = 0. if abs(value) < .005 else value
        label = " · Report" if code == source else ""
        active = ' class="pv-fx-active"' if code == source else ""
        cards.append(f'<div{active}><b>{code}{label}</b><strong>{value:+,.2f}%</strong>'
                     f'<small>{row["Ending balance"]:,.2f} {code}</small></div>')
    return (f'<section class="pv-fx" aria-label="Currency comparison"><h3>One portfolio in four currencies</h3>'
            f'<div class="pv-fx-summary">{"".join(cards)}</div></section>')


def show_currencies(views, source, prices, *, compare, key):
    report = compare_histories(views, source, prices)
    example = next(iter(views.values()))
    if compare:
        st.html(comparison_html(report, source))
        st.caption("Each card shows the original time-weighted return and ending balance. Daily conversion "
                   "keeps the same trades and adjusts for cash flows. The reporting currency changes the result.")
        if report.missing:
            need = sorted(set(report.missing.values()))
            st.info(f"Unavailable comparisons need positive FX history starting on or before "
                    f"{report.daily.index[0].date()}. Check {' · '.join(need)}.")
    audit = report.audit
    if not audit.empty:
        stale = audit[audit["Age at end (days)"] > 0]
        if not stale.empty:
            details = ", ".join(f"{row['Pair']} from {row['Last observation']}" for _, row in stale.iterrows())
            st.warning(f"Earlier exchange rates at the final valuation · {details}. "
                       "Values using these rates are estimates.")
    with st.expander("Exchange rates and currency details"):
        if compare:
            st.dataframe(report.summary.round(2), width="stretch")
            st.caption("Percentages cover the selected window. A fully withdrawn account earns no currency "
                       "return until it is funded again.")
        if hasattr(example, "inputs"):
            cfg = example.inputs.currencies
            market = EXCHANGES[example.inputs.sessions.cash_market]
            st.caption(f"Cash and fees in {cfg.account} · Cash market {market} · Report in {source}")
            symbols = sorted({symbol for view in views.values() for symbol in view.positions})
            if symbols:
                st.dataframe([{"Holding": symbol, "Quote": cfg.quote(symbol),
                               "Market": EXCHANGES.get(venue(symbol), "Observed sessions")}
                              for symbol in symbols], hide_index=True, width="stretch")
        else:
            st.caption(f"Booked cash, trades and closing values stay in {source}. These rates only translate the comparison.")
        if not audit.empty:
            st.dataframe(audit, hide_index=True, width="stretch")
            st.caption("Rates are units of each currency per US dollar. We divide the target rate by the source rate. "
                       "Each rate carries forward independently from its last observation. Dates are in the download.")
        if compare:
            st.download_button("Download currency comparison", report.daily.to_csv(index_label="Date"),
                               "currency_comparison.csv", "text/csv", key="currency_csv_" + key, on_click="ignore")
    return report
