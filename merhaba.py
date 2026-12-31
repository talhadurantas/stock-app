from datetime import date
from hashlib import sha256

import pandas as pd
import streamlit as st

from accounts import portfolio_library
from appearance import footer, loading, navigation, shortcuts
from onboarding import international_example, purchasing_example, welcome, setup_form, set_setup
from international_view import market_help
from results import show_results
from statement_view import FILES, open_demo, show_statement, skip_key, statement_key
from uploads import attach_upload, forget_upload, session_upload
from currencies import NATIVE, SUPPORTED, currency_settings
from market_data import analyze_scenarios, load_prices, read_price_history
from offline import PRIVACY, StatementProject, open_project, save_log_snapshot
from projects import SKIP, duplicate_log, save_project, skipped_rows
from release import build_id
from portfolio import (
    ACTIONS, COLUMNS, LOG_COLUMNS, SELL_PERCENT, PortfolioError,
    export_log, import_log, parse_log, symbol,
)


st.set_page_config(page_title="Portfolio Visualizer", page_icon=":material/monitoring:", layout="wide")
get_prices = st.cache_data(ttl=3600, show_spinner=False)(load_prices)
EXAMPLES = {
    "Tech growth": [
        ("2013-01-01", "Initial", "", "AAPL, NVDA, MSFT", "35, 35, 20"),
        ("2017-02-05", "Sell & Buy", "MSFT", "INTC", "100"),
        ("2020-03-15", "Buy", "", "GOOGL", "50"),
        ("2022-01-10", "Rebalance", "", "AAPL, NVDA, GOOGL, TSLA", "25, 25, 25, 25"),
    ],
    "Value play": [
        ("2013-01-01", "Initial", "", "BRK.B, JPM, JNJ", "40, 25, 25"),
        ("2018-06-15", "Buy", "", "V", "100"),
        ("2021-09-20", "Sell & Buy", "BRK.B", "META", "80"),
    ],
}


def table(rows):
    frame = pd.DataFrame(rows, columns=COLUMNS, dtype="string")
    return frame.reindex(columns=LOG_COLUMNS, fill_value="")


def replace_draft(frame, message):
    st.session_state.editor_seed = frame.reset_index(drop=True)
    st.session_state.editor_version += 1
    st.session_state.editor_message = message
    st.rerun()


def edit_log(frame, key, scenario=False):
    order = ["Date", "Action", "Sell", SELL_PERCENT, "Buy", "Weights", "Amount", "Fee"]
    return st.data_editor(
        frame, key=key, num_rows="dynamic", hide_index=True, width="stretch",
        column_order=[SKIP, *order] if scenario else order,
        column_config={
            SKIP: st.column_config.CheckboxColumn("Skip", default=False),
            "Date": st.column_config.TextColumn("Date", help="YYYY-MM-DD or YYYYMMDD"),
            "Action": st.column_config.SelectboxColumn("Action", options=ACTIONS),
            "Sell": st.column_config.TextColumn("Sell tickers"),
            SELL_PERCENT: st.column_config.TextColumn("Sell % of position", help="Blank sells the whole position."),
            "Buy": st.column_config.TextColumn("Buy tickers"),
            "Weights": st.column_config.TextColumn("Buy weights %"),
            "Amount": st.column_config.TextColumn("Amount", help="Deposit, withdrawal or standalone fee in account currency."),
            "Fee": st.column_config.TextColumn("Fee", help="Flat fee for this row, in account currency."),
        },
    )


def transaction_form(edited):
    """Append through the same validator as spreadsheet edits, without scrolling across columns."""
    version = st.session_state.editor_version
    action = st.selectbox("Transaction type", ACTIONS, index=1, key="entry_action")
    prefix = f"entry_{version}_{action}"
    row = dict.fromkeys(LOG_COLUMNS, "")
    row["Action"] = action
    with st.form(prefix, enter_to_submit=False):
        day = st.date_input("Transaction date", value=st.session_state.end_date or date.today(),
                            min_value=date(1900, 1, 1), max_value=date.today(), key=prefix + "_date")
        if action in ("Sell", "Sell & Buy"):
            row["Sell"] = st.text_input("Tickers to sell", placeholder="MSFT", key=prefix + "_sell").strip().upper()
            row[SELL_PERCENT] = st.text_input("Sell percentages", placeholder="Blank sells all",
                                              key=prefix + "_fractions").strip()
        if action in ("Initial", "Buy", "Sell & Buy", "Rebalance"):
            row["Buy"] = st.text_input("Tickers to buy", placeholder="AAPL, NVDA", key=prefix + "_buy").strip().upper()
            row["Weights"] = st.text_input("Buy percentages", placeholder="Blank splits equally",
                                            key=prefix + "_weights").strip()
            st.caption("Use commas between tickers and enter percentages in the same order.")
        if action in ("Deposit", "Withdrawal", "Fee"):
            amount = st.number_input("Transaction amount", min_value=0., value=None, key=prefix + "_amount")
            row["Amount"] = str(amount) if amount is not None else ""
        if action != "Fee":
            fee = st.number_input("Transaction fee (optional)", min_value=0., value=None, key=prefix + "_fee")
            row["Fee"] = str(fee) if fee is not None else ""
        if st.form_submit_button("Add to log", key="submit_transaction", width="stretch"):
            if day is None:
                st.error("Choose the transaction date.")
                return
            row["Date"] = day.isoformat()
            updated = pd.concat([edited, pd.DataFrame([row], dtype="string")], ignore_index=True)
            try:
                parse_log(updated)
            except PortfolioError as exc:
                st.error(str(exc))
            else:
                replace_draft(updated, f"{action} added for {day:%d %b %Y}.")


def editor():
    state = st.session_state
    if "editor_seed" not in state:
        state.editor_seed = table(EXAMPLES["Tech growth"])
        state.editor_version = 0
    st.subheader("Transactions", anchor="transaction-log")
    message = st.empty()
    if "editor_message" in state:
        message.success(state.pop("editor_message"))
    with st.expander("Transaction rules", icon=":material/help_outline:"):
        st.markdown(
            "**Initial** and **Rebalance** allocate percentages of total value. "
            "Leave Buy empty to hold everything in cash. **Buy** spends percentages of available cash. "
            "**Sell** and **Sell & Buy** use the Sell % of each named position. "
            "Enter 25 to sell one quarter, or leave the field blank to sell in full. "
            "**Sell & Buy** applies the buy weights to those sale proceeds. "
            "List percentages in ticker order. Blank buy weights split the available budget equally. "
            "**Deposit**, **Withdrawal** and **Fee** take a positive Amount in account currency. "
            "An optional flat Fee on a trade is reserved before purchases. Withdrawals use available cash."
        )
    entry = st.container()
    edited = edit_log(state.editor_seed.reindex(columns=LOG_COLUMNS, fill_value=""), f"log_{state.editor_version}")
    with entry:
        with st.expander("Add a transaction", icon=":material/edit_note:", key="quick_entry"):
            transaction_form(edited)
    with st.container(key="log_actions"):
        add, clear, tech, value = st.columns(4)
    if add.button("Add row", width="stretch"):
        row = table([(date.today().isoformat(), "Buy", "", "", "")])
        replace_draft(pd.concat([edited, row], ignore_index=True), "Added a row.")
    if clear.button("Clear log", width="stretch"):
        replace_draft(table([]), "Cleared the transaction log.")
    for control, name in ((tech, "Tech growth"), (value, "Value play")):
        if control.button(name + " example", width="stretch"):
            replace_draft(table(EXAMPLES[name]), f"Loaded the {name.lower()} example.")
    with st.expander("Import or export transaction CSV", icon=":material/swap_vert:"):
        uploaded = session_upload("Transaction CSV", "csv_file",
                                  help="Use a transaction CSV exported by this or the previous app.")
        use_file, download = st.columns(2)
        if use_file.button("Replace log with CSV", disabled=uploaded is None, key="import_log"):
            try:
                imported = import_log(uploaded.getvalue())
            except PortfolioError as exc:
                st.error(str(exc))
            else:
                replace_draft(imported, f"Imported {len(imported)} transaction rows.")
        download.download_button("Download transaction CSV", export_log(edited),
                                 "portfolio_transactions.csv", "text/csv", on_click="ignore", key="log_csv")
    state.editor_draft = edited.copy()
    return edited


def preserve_scenario_draft():
    state = st.session_state
    if state.pop("scenario_was_open", False) and "scenario_draft" in state:
        state.scenario_seed = state.scenario_draft.copy()
        state.scenario_version += 1


def scenario_editor(original):
    state = st.session_state
    enabled = st.toggle("Compare a what-if scenario", key="compare_scenario", persist_state="session")
    if not enabled:
        preserve_scenario_draft()
        return None
    if "scenario_seed" not in state:
        state.scenario_seed = duplicate_log(original)
        state.scenario_version = 0
    state.scenario_was_open = True
    st.subheader("What-if scenario")
    st.caption("Skip a row or change its details. Both logs use the original funding date, prices and settings.")
    if st.button("Copy current original into scenario", key="duplicate"):
        state.scenario_seed = duplicate_log(original)
        state.scenario_version += 1
    draft = edit_log(state.scenario_seed, f"variant_{state.scenario_version}", scenario=True)
    state.scenario_draft = draft.copy()
    return draft


def restore_project(filename, content, *, snapshot_only=False):
    state = st.session_state
    try:
        project = open_project(content, snapshot_only=snapshot_only)
    except PortfolioError as exc:
        state.project_error = str(exc)
        return
    apply_project(filename, project)


def apply_project(filename, project):
    state = st.session_state
    state.pop("project_error", None)
    state.last_opened_project = filename
    if isinstance(project, StatementProject):
        version = state.get("statement_version", 0)
        for name in (*FILES, "fx.csv"):
            forget_upload(statement_key(name, version))
            if name in project.files:
                attach_upload(statement_key(name, version + 1), name, project.files[name])
        state.statement_version = version + 1
        state[f"power_statement_{state.statement_version}_snapshot"] = project.power
        state.statement_currency = project.account
        state.statement_opening = project.opening
        state.statement_source = "Upload my CSVs"
        state[skip_key(project.files["fills.csv"], project.end)] = project.skipped
        state.statement_example = project.files["fills.csv"] if project.synthetic else None
        state.pop("ranking_fills", None)
        state.workspace = "Brokerage statement"
        return
    state.workspace = "Transaction log"
    original, alternate, settings = project.original, project.scenario, project.settings
    if settings["report_currency"] == NATIVE:
        settings["report_currency"] = "USD"
    hurdle = settings.pop("risk_free_rate", 2.0)
    report = NATIVE if settings["account_currency"] == NATIVE else settings["report_currency"]
    state[f"hurdle_{report}"] = hurdle
    settings.setdefault("price_source", "Yahoo Finance")
    settings.setdefault("compare_currencies", False)
    forget_upload(f"prices_{state.get('price_upload_version', 0)}")
    state.price_upload_version = state.get("price_upload_version", 0) + 1
    state[f"power_log_{state.price_upload_version}_snapshot"] = project.power
    if project.prices is not None:
        attach_upload(f"prices_{state.price_upload_version}", "project_prices.csv", project.prices,
                      last_session=project.last_session.date(), synthetic=project.synthetic)
        state.update(project.charts)
        state.replay_offline = True
    state.update(settings)
    state.editor_seed = original
    state.editor_version = state.get("editor_version", 0) + 1
    state.compare_scenario = alternate is not None
    state.scenario_seed = alternate if alternate is not None else duplicate_log(original)
    state.scenario_draft = state.scenario_seed.copy()
    state.scenario_version = state.get("scenario_version", 0) + 1
    state.scenario_was_open = alternate is not None
    state.pop("analysis", None)
    state.pop("ranking_log", None)


def project_controls(original=None, alternate=None, settings=None):
    state = st.session_state
    home = state.workspace == "Home"
    # A file selection reruns the script and may move this panel when a
    # temporary editor message disappears. Keep the explicit Open action in view.
    expanded = bool(state.get("project_error")) or state.get("project_file") is not None
    with st.expander("Open a saved project" if home else "Save and reopen comparisons",
                     icon=":material/folder_open:", key="project_panel", expanded=expanded):
        st.caption("Choose a project or comparison JSON file. "
                   "Save an offline project after running an analysis to include its prices.")
        uploaded = session_upload("Saved comparison JSON", "project_file", kind="json")
        filename, content = (uploaded.name, uploaded.getvalue()) if uploaded is not None else ("", b"")
        st.button(f"Open {filename}" if filename else "Open saved comparison", disabled=not filename,
                  on_click=restore_project, args=(filename, content), key="open_project")
        if "last_opened_project" in st.session_state:
            st.caption(f"Last opened {st.session_state.last_opened_project}")
        if "project_error" in st.session_state:
            st.error(st.session_state.project_error)
        if alternate is not None:
            st.download_button("Save both logs and settings", save_project(original, alternate, settings),
                               "portfolio_comparison.json", "application/json", key="save_project", on_click="ignore")


def open_international():
    apply_project("International example", international_example())


def open_purchasing():
    apply_project("Purchasing power example", purchasing_example())
    st.session_state[f"power_log_{st.session_state.price_upload_version}"] = True


def main():
    state = st.session_state
    if "workspace" not in state:
        demo = st.query_params.get("demo")
        state.workspace = "Brokerage statement" if demo in ("statement", "import", "income") else "Home"
        if demo == "income":
            state.statement_source = "Income example"
        if demo == "international":
            open_international()
        if demo == "purchasing-power":
            open_purchasing()
        if demo == "import":
            state.statement_source = "Broker CSV"
            state.broker_demo = True
    workspace = navigation()
    library = st.container()
    project = None
    if workspace != "Transaction log":
        # The editors store deltas. Remount from the most recent edited frame exactly once.
        if "editor_draft" in state:
            state.editor_seed = state.pop("editor_draft")
            state.editor_version += 1
            state.remount_log = True
        preserve_scenario_draft()
    if workspace == "Home":
        if state.get("setup"):
            setup_form()
        else:
            welcome()
            ready = "editor_seed" not in state or st.checkbox("Replace my current transaction log and scenario with the example",
                                                              key="replace_international")
            with st.grid(columns=2, min_column_width=260):
                with st.container(border=True):
                    st.markdown("**Did a 30% gain beat inflation?**")
                    st.caption("Compare a fictional lira portfolio with consumer prices and grams of gold.")
                    st.button("Try the purchasing power example", icon=":material/monitoring:", key="power_demo",
                              on_click=open_purchasing, disabled=not ready, width="stretch")
                with st.container(border=True):
                    st.markdown("**What changes across currencies?**")
                    st.caption("Explore four markets and a Swiss market holiday with fictional prices.")
                    st.button("Try the international example", icon=":material/public:", key="international_demo",
                              on_click=open_international, disabled=not ready, width="stretch")
            project_controls()
    else:
        set_setup(False)
        jump = st.empty()
        if workspace == "Brokerage statement":
            project = show_statement()
            if project is not None:
                shortcuts(jump, [("Insights", "portfolio-insights"), ("Attribution", "performance-attribution"),
                                 ("Risk", "risk-intelligence"), ("Behavior", "investor-behavior"),
                                 ("What-If Lab", "what-if-lab"),
                                 ("Skip trades", "skip-trades"), ("Replay", "portfolio-replay"),
                                 ("Trade ranking", "decision-impact"), ("Activity", "statement-reconciliation"),
                                 ("Price check", "price-freshness")])
            project_controls()
        else:
            project = transaction_workspace(jump)
    with library:
        portfolio_library(workspace, project, restore_project)
    footer(build_id())


def transaction_workspace(jump):
    state = st.session_state
    for key, default in dict(start_date=date(2013, 1, 1), end_date=date.today(), benchmark="SPY",
                             cash_rate=4.5, starting_cash=100.0).items():
        state.setdefault(key, default)
    # Explicitly send saved inputs back to the browser after the controls
    # unmount. A fast workspace switch can leave a field at its minimum even
    # while the server is correctly replaying the retained amount.
    if state.pop("remount_log", False):
        for key in ("starting_cash", "cash_rate", "start_date", "end_date", "benchmark",
                    "price_source", "account_currency", "report_currency", "currency_overrides",
                    "compare_currencies", *(f"hurdle_{code}" for code in (*SUPPORTED, NATIVE))):
            if key in state:
                state[key] = state[key]
    # Fill this area after validation so a completed analysis appears above the editor.
    action = st.empty()
    report_area = st.container()
    st.header("Portfolio settings", anchor="portfolio-settings")
    with st.grid(columns=4, min_column_width=190):
        initial_cash = st.number_input("Starting cash", min_value=0.0, step=100.0,
                                       key="starting_cash", persist_state="session")
        account_ccy = st.selectbox("Account currency", [*SUPPORTED, NATIVE], key="account_currency", persist_state="session",
                                   help="Currency of cash, deposits, withdrawals and fees. As quoted replays a single-currency log.")
        start = st.date_input("Start date", min_value=date(1900, 1, 1),
                              max_value=date.today(), key="start_date", persist_state="session")
        end = st.date_input("End date", min_value=date(1900, 1, 1),
                            max_value=date.today(), key="end_date", persist_state="session")
    with st.grid(columns=2, min_column_width=225):
        report_ccy = st.selectbox("Report in", SUPPORTED, disabled=account_ccy == NATIVE, key="report_currency",
                                  persist_state="session", help="Revalue the same trades, fees, flows and benchmark.")
        compare_fx = st.toggle("Compare all four currencies", key="compare_currencies", persist_state="session",
                               disabled=account_ccy == NATIVE,
                               help="Include the three USD exchange rates in the same price request or uploaded history.")
    report = NATIVE if account_ccy == NATIVE else report_ccy
    compare_fx = compare_fx and account_ccy != NATIVE
    with st.expander("Advanced settings", icon=":material/tune:", expanded=state.get("price_source") == "Adjusted-close CSV"):
        source = st.selectbox("Price history", ["Yahoo Finance", "Adjusted-close CSV"],
                              key="price_source", persist_state="session")
        uploaded_prices = None
        valuation_end = end
        if source == "Adjusted-close CSV":
            uploaded_prices = session_upload("Price history CSV", f"prices_{state.get('price_upload_version', 0)}")
            cutoff = getattr(uploaded_prices, "last_session", None)
            if cutoff is not None and end is not None:
                valuation_end = min(end, cutoff)
                st.caption(f"Offline prices through {cutoff}. Replace the CSV or switch to Yahoo Finance for later prices.")
            else:
                st.caption("Use Date, Ticker, Adjusted close. Include native prices for the holdings and benchmark, "
                           "plus TRY=X, EUR=X or CHF=X as needed. Each FX quote gives units per US dollar.")
        bench = symbol(st.text_input("Benchmark ticker", key="benchmark", persist_state="session"))
        rate = st.number_input("Annual cash interest (%)", min_value=0.0, max_value=100.0,
                               step=0.25, key="cash_rate", persist_state="session")
        key = f"hurdle_{report}"
        state.setdefault(key, rate if account_ccy == report else 0.0)
        hurdle = st.number_input(f"Annual risk-free rate (%) · {report}", min_value=-99.99, step=0.25,
                                 key=key, persist_state="session",
                                 help="Annual assumption for Sharpe and Sortino in the reporting currency.")
        with st.expander("Ticker currencies"):
            market_help()
            overrides = st.text_input("Quote currency overrides", key="currency_overrides",
                                      placeholder="ABC.SW=EUR, XYZ.DE=USD", persist_state="session")
        st.subheader("Chart settings")
        state.setdefault("markers", True)
        state.setdefault("rolling_benchmark", True)
        markers = st.checkbox("Mark trades", key="markers", persist_state="session")
        shade = st.checkbox("Highlight portfolio max drawdown", key="shade", persist_state="session")
        compare = st.checkbox("Show benchmark on rolling charts", key="rolling_benchmark", persist_state="session")
        logarithmic = st.checkbox("Logarithmic growth chart", key="log_chart", persist_state="session")
        with st.expander("Valuation assumptions"):
            st.write("Each trade executes at the next close of its own exchange. "
                     "Sales fund purchases at the same or a later exchange close. Ties follow log order. "
                     "Prices include split and dividend adjustments. Cash compounds once per account-market session, "
                     "using 252 sessions per year. FX uses the last available daily rate for each currency "
                     "on or before each valuation date. Cross rates use USD. Trades use fractional positions. "
                     "Fees are charged as entered. Deposits and withdrawals change the account balance at the execution close.")
    synthetic = getattr(uploaded_prices, "synthetic", False)
    if synthetic and bench == "BASE.IS":
        st.info("Fictional portfolio, benchmark and FX · The what-if sells in June 2024. "
                "The example uses published inflation and gold data unless you supply your own.")
    elif synthetic:
        st.info("Fictional international example · The Swiss market closed for August 1. A sale requested that day "
                "waits for the next session. The four returns use the same trades and different reporting currencies.")
    st.caption(f"Benchmark {bench} · {source} · Adjusted closes · Report in {report} · Cash interest {rate:g}% · Risk-free rate {hurdle:g}%")
    edited = editor()
    alternate = scenario_editor(edited)
    settings = dict(start_date=start, end_date=end, benchmark=bench, cash_rate=rate, starting_cash=initial_cash,
                    account_currency=account_ccy, report_currency=report_ccy, currency_overrides=overrides, risk_free_rate=hurdle,
                    price_source=source, compare_currencies=compare_fx)
    scenario_trades = None
    scenario_error = None
    if alternate is not None:
        try:
            scenario_trades = parse_log(alternate, skip_rows=skipped_rows(alternate), allow_empty=True)
        except PortfolioError as exc:
            scenario_error = str(exc)
            st.warning("What-if scenario: " + scenario_error)
    error = None
    try:
        trades = parse_log(edited)
        if source == "Adjusted-close CSV" and uploaded_prices is None:
            raise PortfolioError("Attach a price history CSV for this analysis.")
        currencies = currency_settings(account_ccy, report_ccy, overrides)
        if not bench or "," in bench or any(c.isspace() for c in bench):
            raise PortfolioError("Enter one benchmark ticker.")
        if start is None or end is None or start > end:
            raise PortfolioError("Choose an end date on or after the start date.")
        if trades[0].date > pd.Timestamp(end):
            raise PortfolioError("The first transaction is after the end date.")
    except PortfolioError as exc:
        error = str(exc)
        report_area.warning(error)
    variant_signature = None if alternate is None else (export_log(alternate), tuple(sorted(skipped_rows(alternate))))
    price_bytes = uploaded_prices.getvalue() if uploaded_prices is not None else None
    price_digest = sha256(price_bytes).digest() if price_bytes is not None else None
    signature = (7, export_log(edited), variant_signature, price_digest, valuation_end, *settings.values())
    reopen = state.pop("replay_offline", False)
    run = action.button("Run analysis", key="run", type="primary", disabled=error is not None)
    if run or (reopen and error is None and price_bytes is not None):
        st.session_state.pop("analysis", None)
        st.session_state.pop("ranking_log", None)
        st.session_state.pop("lab_log_source", None)
        try:
            message = "Reading saved prices…" if price_bytes is not None else "Loading adjusted prices…"
            with report_area, loading(message + " Replaying transactions…"):
                snapshot = read_price_history(price_bytes) if price_bytes is not None else None
                results = analyze_scenarios(trades, scenario_trades, bench, start, valuation_end, rate, initial_cash, currencies,
                                            cached_download=get_prices, clear_cache=get_prices.clear, price_history=snapshot,
                                            compare_currencies=compare_fx)
            original, variant, replay_error = results
            st.session_state.analysis = (signature, (original, variant, scenario_error or replay_error))
        except PortfolioError as exc:
            report_area.error(str(exc))
    project = None
    previous = st.session_state.get("analysis")
    if previous is not None:
        previous_signature, results = previous
        if previous_signature == signature:
            shortcuts(jump, [("Performance", "performance"), ("Insights", "portfolio-insights"),
                             ("Attribution", "performance-attribution"), ("Risk", "risk-intelligence"),
                             ("Behavior", "investor-behavior"), ("What-If Lab", "what-if-lab"),
                             ("Replay", "portfolio-replay"),
                             ("Account", "account-value-and-investment-gain"), ("Trade ranking", "decision-impact"),
                             ("Exports", "exports"), ("Settings", "portfolio-settings"), ("Edit log", "transaction-log")])
            with report_area:
                power = show_results(*results, bench, rate, hurdle / 100, markers, shade, compare, logarithmic, edited,
                                     "Fictional example" if synthetic else source, compare_fx=compare_fx, end=end)
                project = save_log_snapshot(edited, alternate, settings, state, results[0],
                                            synthetic=synthetic, power=power)
                st.download_button("Save offline project", project,
                                   "portfolio_project.json", "application/json", key="offline_log", on_click="ignore",
                                   help="Includes logs, charts, benchmark, prices, FX and active monthly reference data. " + PRIVACY)
                st.divider()
        else:
            report_area.info("Inputs changed. Run analysis to update your results.")
    if start is not None and end is not None:
        project_controls(edited, alternate, settings)
    st.button("Try the offline statement demo", icon=":material/play_circle:", on_click=open_demo, key="offline_demo")
    return project


if __name__ == "__main__":
    main()
