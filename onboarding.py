"""Local sample and validated first transaction for the home workspace."""

from datetime import date
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from charts import statement_chart
from currencies import SUPPORTED
from offline import LogProject
from projects import duplicate_log
from sessions import exchange_closes
from statement_view import EXAMPLE, open_demo
from statements import read_balances, read_closes, read_fills, replay_statement
from transactions import LOG_COLUMNS, PortfolioError, parse_log
from uploads import forget_upload


def open_broker():
    st.session_state.workspace = "Brokerage statement"
    st.session_state.statement_source = "Broker CSV"


def international_example():
    """Show one funded basket under four reporting currencies, always with bundled prices."""
    start, end = date(2024, 7, 30), date(2024, 8, 5)
    original = initial_row(start, 9000., "DEMOUS,DEMOTR.IS,DEMOEU.DE,DEMOCH.SW", "25,25,25,25")
    scenario = duplicate_log(original)
    scenario.loc[1] = {**dict.fromkeys(LOG_COLUMNS, ""), "Skip": False, "Date": "2024-08-01",
                       "Action": "Sell", "Sell": "DEMOCH.SW"}
    settings = dict(start_date=start, end_date=end, benchmark="DEMOINDEX", cash_rate=0., starting_cash=9000.,
                    account_currency="CHF", report_currency="CHF", currency_overrides="", risk_free_rate=0.,
                    price_source="Adjusted-close CSV", compare_currencies=True)
    prices = (Path(__file__).parent / "examples" / "international" / "prices.csv").read_bytes()
    charts = dict(markers=True, shade=True, rolling_benchmark=True, log_chart=False)
    return LogProject(original, scenario, settings, prices, charts, pd.Timestamp(end), synthetic=True)


def purchasing_example():
    """Fictional daily prices and FX. The app uses published monthly reference data."""
    start, end = date(2023, 12, 29), date(2024, 12, 31)
    days = exchange_closes("XIST", 2023, 2024).loc[str(start):str(end)].index
    t = np.linspace(0, 1, len(days))
    prices = pd.DataFrame({"DEMO.IS": 1000 + 300 * t + 55 * np.sin(t * 6 * np.pi),
                           "BASE.IS": 100 + 40 * t + 3 * np.sin(t * 4 * np.pi),
                           "TRY=X": 30 + 5 * t, "EUR=X": .9 + .05 * t, "CHF=X": .85 + .05 * t}, index=days)
    csv = prices.round(6).rename_axis(index="Date", columns="Ticker").stack().rename("Adjusted close")
    original = initial_row(start, 100000., "DEMO.IS", "100")
    scenario = duplicate_log(original)
    scenario.loc[1] = {**dict.fromkeys(LOG_COLUMNS, ""), "Skip": False, "Date": "2024-06-28",
                       "Action": "Sell", "Sell": "DEMO.IS"}
    settings = dict(start_date=start, end_date=end, benchmark="BASE.IS", cash_rate=0., starting_cash=100000.,
                    account_currency="TRY", report_currency="TRY", currency_overrides="", risk_free_rate=0.,
                    price_source="Adjusted-close CSV", compare_currencies=True)
    charts = dict(markers=True, shade=True, rolling_benchmark=True, log_chart=False)
    return LogProject(original, scenario, settings, csv.to_csv(date_format="%Y-%m-%d").encode(),
                      charts, pd.Timestamp(end), synthetic=True)


def set_setup(active):
    st.session_state.setup = active
    st.session_state.pop("setup_error", None)


def initial_row(start, amount, tickers, weights):
    if start is None or start > date.today():
        raise PortfolioError("Choose a funding date on or before today.")
    if amount is None or not isfinite(amount) or amount <= 0:
        raise PortfolioError("Enter a starting amount above zero.")
    row = dict.fromkeys(LOG_COLUMNS, "")
    row.update(Date=start.isoformat(), Action="Initial", Buy=tickers.strip().upper(), Weights=weights.strip())
    frame = pd.DataFrame([row], dtype="string")
    trade = parse_log(frame)[0]
    if any(any(c.isspace() for c in symbol) for symbol in trade.buys):
        raise PortfolioError("Separate ticker symbols with commas, for example AAPL, MSFT.")
    return frame


def create_log():
    state = st.session_state
    if "editor_seed" in state and not state.get("replace_portfolio"):
        state.setup_error = "Confirm replacement or go back to keep your existing draft."
        return
    try:
        frame = initial_row(state.new_date, state.new_amount, state.new_symbols, state.new_weights)
    except PortfolioError as exc:
        state.setup_error = str(exc)
        return

    # Replace the log only after validation. Statement uploads belong to the other workspace.
    for key in ("analysis", "ranking_log", "scenario_seed", "scenario_draft", "scenario_was_open",
                "editor_draft", "replay_offline", "last_opened_project", "project_error"):
        state.pop(key, None)
    forget_upload(f"prices_{state.get('price_upload_version', 0)}")
    forget_upload("csv_file")
    state.price_upload_version = state.get("price_upload_version", 0) + 1
    state.editor_version = state.get("editor_version", 0) + 1
    state.editor_seed = frame
    state.compare_scenario = False
    state.update(start_date=state.new_date, end_date=date.today(), starting_cash=state.new_amount,
                 account_currency=state.new_currency, report_currency=state.new_currency,
                 cash_rate=0., price_source="Yahoo Finance", currency_overrides="", benchmark="SPY",
                 compare_currencies=False)
    state[f"hurdle_{state.new_currency}"] = 0.
    state.workspace = "Transaction log"
    state.editor_message = "Your opening position is ready. Add any later trades or run the analysis."
    set_setup(False)


def setup_form():
    st.header("Build a portfolio")
    st.caption("Start with your opening balance. You can add trades, deposits and withdrawals on the next screen.")
    with st.form("new_portfolio", enter_to_submit=False):
        with st.grid(columns=3, min_column_width=190):
            st.date_input("Funding date", value=date(date.today().year, 1, 1),
                          min_value=date(1900, 1, 1), max_value=date.today(), key="new_date")
            st.number_input("Starting amount", min_value=0., value=None, placeholder="1,000", key="new_amount")
            st.selectbox("Currency", SUPPORTED, key="new_currency")
        st.text_input("Opening tickers (optional)", placeholder="AAPL, THYAO.IS, NESN.SW, SAP.DE", key="new_symbols",
                      help="Separate symbols with commas. Leave blank to start entirely in cash.")
        st.text_input("Allocation percentages (optional)", placeholder="50, 30, 10, 10", key="new_weights")
        st.caption("Enter one percentage per ticker. Anything left stays in cash. "
                   "Blank percentages split the full amount equally among the tickers.")
        if "editor_seed" in st.session_state:
            st.checkbox("Replace my current log and what-if draft. I’ve saved anything I need.",
                        key="replace_portfolio")
        if "setup_error" in st.session_state:
            st.error(st.session_state.setup_error)
        with st.container(horizontal=True):
            st.form_submit_button("Create portfolio", type="primary", on_click=create_log, key="create_log")
            st.form_submit_button("Cancel", on_click=set_setup, args=(False,), key="cancel_setup")
    st.caption("New logs use SPY as the benchmark with 0% cash interest and a 0% risk-free rate. "
               "Review these settings before running. Yahoo Finance is contacted only when you run an online analysis.")


def example_paths():
    """Use the bundled fixtures for the welcome chart, never a visitor's account."""
    fills = read_fills((EXAMPLE / "fills.csv").read_bytes(), "USD")
    closes = read_closes((EXAMPLE / "closes.csv").read_bytes(), fills, "USD")
    end, _ = read_balances((EXAMPLE / "balances.csv").read_bytes())
    return {"Original": replay_statement(fills, closes, 0., end),
            "What-if": replay_statement(fills, closes, 0., end, skipped=[5])}


def welcome():
    with st.container(key="welcome", border=True):
        intro, chart = st.columns([1, 1.1], vertical_alignment="center", gap="medium")
        with intro:
            st.badge("Fictional demo  ·  US & Istanbul", color="blue")
            st.html('<h2 class="pv-question">What if you’d kept<br>those shares?</h2>')
            st.write("Replay each day, then open the What-If Lab to try an earlier sale, a later purchase or a different trade size.")
            st.button("Try the offline statement demo", type="primary", icon=":material/play_circle:",
                      on_click=open_demo, key="offline_demo")
        with chart:
            paths = example_paths()
            original, variant = [path.daily.Balance.iloc[-1] for path in paths.values()]
            st.caption("Ending balance  ·  July 2–16, 2024  ·  USD")
            st.html(f'<div class="pv-comparison"><div>Original<b>${original:,.2f}</b></div>'
                    f'<div>If held<b>${variant:,.2f}</b></div></div>')
            st.altair_chart(statement_chart(paths, "Balance", "USD", compact=True), width="stretch",
                            alt="The demo compares selling two shares on July 8 with holding them until July 16.")
    with st.grid(columns=2, min_column_width=260):
        with st.container(border=True):
            st.markdown("**Start with your own trades**")
            st.caption("Set your opening balance and choose your first holdings.")
            st.button("Build a portfolio", icon=":material/add:", key="start_setup",
                      on_click=set_setup, args=(True,), width="stretch")
        with st.container(border=True):
            st.markdown("**Use a broker export**")
            st.caption("Load an English or Turkish CSV and check it against your statement.")
            st.button("Import broker CSV", icon=":material/upload_file:", key="start_broker",
                      on_click=open_broker, width="stretch")
