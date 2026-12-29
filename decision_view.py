"""Shared explanations for cash returns and single-trade comparisons."""

from dataclasses import dataclass
from math import isfinite

import pandas as pd
import streamlit as st

from appearance import loading


def rate_text(rate):
    if not isfinite(rate):
        return "—"
    return f"{rate:.2%}" if abs(rate) < 10_000 else f"{100 * rate:.2e}%"


def return_note(account):
    text = (f"XIRR is your annualized, money-weighted return from {account.start.date()} to {account.end.date()}. "
            "It uses starting cash, dated deposits and withdrawals, and the final balance after fees. "
            "A dash means a unique rate could not be verified.")
    if (account.end - account.start).days < 365:
        text += " Annualizing less than a year can magnify short-term changes."
    return text


@dataclass
class DecisionAnalysis:
    snapshot: tuple | None
    expanded: bool
    table: pd.DataFrame | None = None


def auto_compare(trades, dates, symbols, entries):
    """Bound full replays by both count and work. Never rank a sample as if it were complete."""
    steps = trades * (dates + entries)
    return trades <= 40 and steps <= 30_000 and steps * max(1, symbols) <= 250_000


def prepare_decisions(key, calculate, *, automatic, snapshot=None, demo=False):
    """Share one session-local set of comparisons between the report and the full ranking."""
    cache = "ranking_" + key
    analysis = st.session_state.get(cache)
    if not isinstance(analysis, DecisionAnalysis) or analysis.snapshot != snapshot:
        analysis = DecisionAnalysis(snapshot, demo)
        st.session_state[cache] = analysis
    if analysis.table is None and (analysis.expanded or automatic):
        with loading("Comparing each trade with the original history…"):
            analysis.table = calculate()
    return analysis


def expand_ranking(key):
    st.session_state["ranking_" + key].expanded = True


def show_decisions(currency, key, analysis):
    st.subheader("Decision impact")
    st.caption("Each replay skips one original trade and its fee. Positive impact means the trade helped. "
               "Opportunity cost is the extra money you would have kept by skipping it. "
               "The effects can overlap, so don’t add the rows together.")
    if key == "log":
        st.caption("The replay includes earlier rows that set up your holdings. It recalculates later orders "
                   "using the same prices and funding. Drawdowns cover the selected chart window.")
    else:
        st.caption("Later fills and interest stay fixed. Eligible dividends follow the shares held before each ex-date. "
                   "The ranking is independent of your selected skips.")

    if not analysis.expanded:
        st.button("Rank trades", key="rank_" + key, on_click=expand_ranking, args=(key,))
        return
    table = analysis.table
    if table.empty:
        st.caption("There are no trades to compare through this date.")
        return

    reference = "Row" if key == "log" else "Line"
    ranked = table[table.Status == "Ranked"]
    default_index = 0
    if not ranked.empty:
        best, worst = ranked.iloc[0], ranked.iloc[-1]
        if best.Impact > 0:
            st.write(f"**Largest benefit** · {reference} {best[reference]} · {best.Trade} "
                     f"added **{best.Impact:,.2f} {currency}** to the ending balance.")
        if worst.Impact < 0:
            default_index = int(worst.name)
            st.write(f"**Largest opportunity cost** · {reference} {worst[reference]} · {worst.Trade} "
                     f"left **{worst['Opportunity cost']:,.2f} {currency}** less at the end.")
    available = table[table.Status != "Unavailable"]
    if not available.empty:
        columns = [reference, "Date", "Trade", "Status", "Impact", "Opportunity cost", "Balance if skipped",
                   "Fees saved if skipped", "Drawdown change if skipped (pp)"]
        names = {"Fees saved if skipped": "Fees saved", "Drawdown change if skipped (pp)": "Drawdown Δ (pp)"}
        formats = {col: st.column_config.NumberColumn(names.get(col, col), format="%.2f") for col in columns[4:]}
        st.dataframe(available[columns], column_config=formats, hide_index=True, width="stretch")
        st.caption(f"Amounts in {currency}. A negative drawdown change means a deeper loss if skipped. "
                   "Estimates can reflect earlier prices or incomplete income records. They are excluded from highlights.")
        with st.expander("Inspect a trade"):
            choices = available.set_index(reference)
            selected = st.selectbox(f"{reference} to inspect", choices.index.tolist(), index=default_index,
                                    format_func=lambda n: f"{reference} {n} · {choices.at[n, 'Trade']}",
                                    key="inspect_" + key)
            item = choices.loc[selected]
            if item.Status == "Estimate":
                st.caption("Estimate. " + item.Notes)
            st.write(f"Skipping this trade would change investment gain before direct fees by "
                     f"**{item['Before fees if skipped']:+,.2f} {currency}** and save "
                     f"**{item['Fees saved if skipped']:,.2f} {currency}** in fees. "
                     f"Ending balance would be **{item['Balance if skipped']:,.2f} {currency}**, "
                     f"with an XIRR of **{rate_text(item['XIRR if skipped (%)'] / 100)}**. "
                     f"Worst drawdown would change by **{item['Drawdown change if skipped (pp)']:+.2f} pp**.")
    notes = table[table.Notes != ""]
    if not notes.empty:
        st.caption("Replay details and reasons for exclusions")
        st.dataframe(notes[[reference, "Trade", "Status", "Notes"]], hide_index=True, width="stretch")
    st.download_button("Decision analysis CSV", table.assign(Currency=currency).to_csv(index=False),
                       f"{key}_decisions.csv", "text/csv", key="decisions_" + key, on_click="ignore")
