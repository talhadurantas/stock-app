"""The offline example and the user-supplied brokerage statement workflow."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from analytics import drawdown
from appearance import loading, replay_anchor
from attribution_view import reports_for, show_attribution
from behavior_view import show_behavior
from broker_view import broker_activity, broker_prices
from currencies import SUPPORTED
from decision_view import auto_compare, prepare_decisions, rate_text, return_note, show_decisions
from decisions import statement_breakdown, statement_decisions
from income import uncertain_income
from income_view import show_income, show_mismatch
from insight_view import show_insights
from insights import build_report, price_context
from international import read_fx_history
from international_view import show_currencies
from lab_view import show_lab
from offline import PRIVACY, save_statement_snapshot
from power_view import show_power
from replay_view import statement_player
from risk_view import show_risk
from statements import read_balances, read_close_data, read_fills, reconcile, replay_statement
from transactions import PortfolioError
from uploads import session_upload


EXAMPLE = Path(__file__).parent / "examples" / "statement"
INCOME = EXAMPLE.parent / "income"
FILES = {"fills.csv": "Activity CSV", "closes.csv": "Unadjusted closes CSV", "balances.csv": "Closing balances CSV"}


def open_demo():
    st.session_state.workspace = "Brokerage statement"
    st.session_state.statement_source = "Synthetic example"


def statement_key(name, version):
    return "statement_" + name + (f"_{version}" if version else "")


def skip_key(activity, end, sample=False):
    selection = "demo" if sample else f"{sha256(activity).hexdigest()[:20]}_{end.date()}"
    return "skip_fills_" + selection


def show_price_freshness(views, closes, end, account, notices):
    """Compare the dates of the actual closing marks, including scenario-only holdings."""
    st.subheader("Price freshness")
    dates = {t: day for view in views.values() for t, day in view.last_close_dates.items()}
    stale = [f"{t} ({day.date()})" for t, day in sorted(dates.items()) if day < end]
    if stale:
        notices.warning(f"Ending values are estimates. Earlier closes were used for {', '.join(stale)}. "
                   f"Check the prices and FX for {end.date()} before relying on the comparison. "
                   "Matching cash and shares alone cannot verify the valuation.")
    elif dates:
        st.caption(f"All ending positions have a supplied close for {end.date()}.")
    else:
        st.caption("No open positions at the statement date.")
    if dates:
        rows = [{"Ticker": t, "Held in": ", ".join(k for k, v in views.items() if t in v.holdings),
                 "Last close (UTC)": day.date(), "Days old": (end - day).days,
                 f"Price per share ({account})": closes.at[day, t]} for t, day in sorted(dates.items())]
        with st.expander("Closing prices by holding", expanded=bool(stale)):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    carried = {day for view in views.values() for day, text in view.daily["Carried closes"].items() if text}
    if carried:
        count = "one valuation date" if len(carried) == 1 else f"{len(carried)} valuation dates"
        st.caption(f"At least one position used a prior close on {count}. "
                   "This can happen on market holidays. The replay CSV lists the affected tickers and dates.")
    return bool(stale)


def select_demo_trade(key, line):
    st.session_state[key] = [line]


def income_example():
    st.badge("Fictional income · USD · July 2024", color="blue")
    st.write("You sold two of four DEMO shares on July 8. You received a 2 USD dividend on July 15 and 1.50 USD "
             "in interest on July 16. Change the ex-date to see what keeping the shares would have earned.")
    dates = {"July 9": b"2024-07-09", "July 5": b"2024-07-05", "Unknown": b""}
    choice = st.radio("DEMO ex-dividend date", list(dates), horizontal=True, key="income_date")
    activity = (INCOME / "fills.csv").read_bytes().replace(b"2024-07-09", dates[choice])
    files = activity, (EXAMPLE / "closes.csv").read_bytes(), (INCOME / "balances.csv").read_bytes()
    with st.expander("Download the example statement"):
        for name, data in zip(FILES, files, strict=True):
            st.download_button(FILES[name], data, name, "text/csv", key="income_" + name, on_click="ignore")
    return files


def comparison_rates(version):
    """Optional reporting data is independent of the broker's booked exchange rates."""
    with st.expander("Compare currencies with your own rates"):
        st.write("Optional · Supply daily rates in units per US dollar. Include a rate on or before the "
                 "first activity for each currency you want to compare, including your account currency "
                 "if it is outside USD. Earlier rates carry forward on missing dates.")
        st.caption("The comparison uses these rates only after reconciliation. Fills and daily closes still "
                   "need the broker's FX in account currency per unit of the quote currency.")
        st.download_button("FX history template", (EXAMPLE.parent / "international" / "fx.csv").read_bytes(),
                           "fx.csv", "text/csv", key="template_fx", on_click="ignore")
        file = session_upload("FX history CSV", statement_key("fx.csv", version),
                              help="Date, Ticker, Rate · TRY=X, EUR=X and CHF=X. Template rates are fictional.")
        if file is not None:
            try:
                return read_fx_history(file.getvalue())
            except PortfolioError as exc:
                st.warning(f"Currency comparison paused. {exc} The invalid FX file will be excluded from saves.")
    return None


def show_statement():
    rates = None
    source = st.radio("Statement source", ["Synthetic example", "Upload my CSVs", "Broker CSV", "Income example"],
                      horizontal=True, key="statement_source", persist_state="session")
    sample = source in ("Synthetic example", "Income example")
    broker = source == "Broker CSV"
    guided = broker and st.toggle("Try a sample import", key="broker_demo", persist_state="session")
    if not sample and not guided:
        st.header("Import a statement")
        st.caption("1. Check your account currency.  2. Add trades and prices.  3. Verify closing balances.")
        with st.expander("CSV templates and conventions"):
            st.write("Activity timestamps include a UTC offset. Enter each fill separately. Use the booked price and actual "
                     "share count, and enter fees in account currency. FX is account currency per unit of quote currency. "
                     "Deposit, Withdrawal, Interest, Dividend and Fee use Amount in account currency. Split uses Quantity "
                     "as new shares per old share.")
            st.write("For ordinary cash dividends, use Dividend with the net Amount, payment Timestamp, Ticker and "
                     "ExDate (YYYY-MM-DD). Quantity can confirm the eligible share count. Leave ExDate blank if unknown. "
                     "Enter bank interest separately as Interest. Try Income example for downloadable files.")
            st.write("Daily marks use unadjusted closes and UTC dates. Supply an unadjusted close on each day a fill or "
                     "split leaves a position open. Other dates carry the latest supplied mark. For positions carried "
                     "across an FX move, supply the carried native close and that day's FX. The closing balances file "
                     "lists all shares and cash on one date. Both the original and the scenario stop on that date.")
            for column, (name, label) in zip(st.columns(3), FILES.items()):
                folder = EXAMPLE if name == "closes.csv" else INCOME
                column.download_button(label + " template", (folder / name).read_bytes(), name,
                                       "text/csv", key="template_" + name, on_click="ignore")
    if source == "Income example":
        account, opening = "USD", 0.0
        activity, prices, balances = income_example()
    elif sample:
        st.badge("Fictional demo  ·  US & Istanbul  ·  July 2024", color="blue")
        account, opening = "USD", 0.0
        activity, prices, balances = [(EXAMPLE / name).read_bytes() for name in FILES]
    elif guided:
        account, opening = "USD", 0.0
        activity = broker_activity(account, guided=True)
        if activity is None:
            return
        balances = (EXAMPLE / "balances.csv").read_bytes()
        prices = b"".join(row for row in (EXAMPLE / "closes.csv").read_bytes().splitlines(keepends=True)
                          if not row.startswith(b"2024-07-08,DEMO,"))
    else:
        account = st.selectbox("Statement account currency", SUPPORTED, key="statement_currency", persist_state="session")
        opening = st.number_input("Cash before the first activity", min_value=0.0,
                                  key="statement_opening", persist_state="session")
        st.caption("Start with an all-cash account or include activity from inception. Supply a single cash "
                   "balance and the FX actually booked for foreign trades.")
        version = st.session_state.get("statement_version", 0)
        if broker:
            activity = broker_activity(account)
            st.subheader("Prices and closing balances")
            st.caption("Add your closing balances. Upload unadjusted prices or enter missing closes below.")
        else:
            file = session_upload(FILES["fills.csv"], statement_key("fills.csv", version))
            activity = file.getvalue() if file is not None else None
        uploads = [session_upload(FILES[name], statement_key(name, version)) for name in ("closes.csv", "balances.csv")]
        prices, balances = [file.getvalue() if file is not None else None for file in uploads]
        rates = comparison_rates(version)
    if broker and activity is not None:
        try:
            prices = broker_prices(activity, account, prices, balances, guided=guided)
        except PortfolioError as exc:
            st.error(str(exc))
            return
    if activity is None or prices is None or balances is None:
        st.session_state.pop("ranking_fills", None)
        if not broker:
            st.info("Upload activity, daily closes and closing balances to check the original account.")
        return
    synthetic = sample or guided or activity == st.session_state.get("statement_example")
    if synthetic and not sample and not guided:
        st.info("This saved project uses fictional activity from the offline example.")
    try:
        with loading("Matching activity to closing prices…"):
            fills = read_fills(activity, account)
            closes, close_fx = read_close_data(prices, fills, account)
            end, expected = read_balances(balances)
            original = replay_statement(fills, closes, opening, end, close_fx=close_fx)
    except PortfolioError as exc:
        st.error(str(exc))
        return
    matched = reconcile(original, expected)
    st.caption("Price basis · Unadjusted closes with separate income and split events")
    notices = st.container()
    show_mismatch(notices, matched, account)
    choices = {f.line: f for f in fills if f.day <= end and f.action in ("Buy", "Sell")}
    snapshot = (account, opening, end, sha256(activity).digest(), sha256(prices).digest(), sample)
    automatic = auto_compare(len(choices), len(original.daily), len(closes.columns), len(fills))
    decisions = prepare_decisions("fills", lambda: statement_decisions(fills, closes, opening, original),
                                  snapshot=snapshot, automatic=automatic, demo=sample)
    curve = original.daily["Performance per 100"]
    insights = build_report(original.returns, curve, account, decisions.table,
                            funded=original.daily.Balance.gt(0).any() or curve.ne(100).any(),
                            reconciled=matched["Match"].all(), stale=bool(original.daily["Carried closes"].iloc[-1]),
                            carried=original.daily["Carried closes"].astype(bool).any(),
                            price_note=lambda line: price_context(line, fills, closes, end, account))
    show_insights(insights, statement=True)

    def label(line):
        fill = choices[line]
        return f"Line {line} · {fill.stamp:%Y-%m-%d %H:%M} UTC · {fill.action} {fill.quantity:g} {fill.ticker} at {fill.price:g} {fill.currency}"
    st.subheader("What if I skipped a trade?", anchor="skip-trades")
    # Only the built-in demo gets quick picks. Uploading identical rows must not skip any trade.
    key = "skip_fills_income" if source == "Income example" else skip_key(activity, end, sample)
    if sample:
        selected = st.session_state.get(key, [5])
        with st.grid(columns=3, min_column_width=198, key="demo_picks"):
            for line in (5, 4, 6):
                fill = choices[line]
                text = f"{fill.stamp:%b %d} · {fill.action} {fill.quantity:g} {fill.ticker}"
                st.button(text, key=f"demo_trade_{line}", width="stretch",
                          type="primary" if selected == [line] else "secondary",
                          on_click=select_demo_trade, args=(key, line))
        more = st.expander("Choose multiple trades or clear the selection", expanded=len(selected) != 1)
    else:
        more = st.container()
    with more:
        skipped = st.multiselect("Skip filled trades", list(choices), default=[5] if sample else None,
                                 format_func=label, key=key, persist_state="session")
        st.caption("Skipping a trade also skips its fee. Later trades keep their booked quantities, prices and FX. "
                   "Only recorded dividends can follow the shares. Daily performance adjusts for deposits and withdrawals.")
    views = {"Original": original}
    try:
        if skipped:
            with loading("Replaying the selected scenario…"):
                views["What-if"] = replay_statement(fills, closes, opening, end, skipped=skipped, close_fx=close_fx)
    except PortfolioError as exc:
        st.warning(f"What-if scenario: {exc}")
    comparison = st.container()
    estimated = show_price_freshness(views, closes, end, account, notices)
    incomplete = uncertain_income(original.income, [choices[line] for line in skipped])
    with comparison:
        summary = pd.DataFrame([{"History": name, f"Ending balance ({account})": view.daily.Balance.iloc[-1],
                                 "Ending value per 100": view.daily["Performance per 100"].iloc[-1],
                                 "Worst drawdown (%)": 100 * drawdown(view.daily["Performance per 100"], 100)[0].min()}
                                for name, view in views.items()]).set_index("History")
        with st.grid(columns=4 if "What-if" in views else 2, min_column_width=193, key="statement_metrics"):
            if "What-if" in views:
                diff = summary.loc["What-if"] - summary.loc["Original"]
                st.metric("Estimated change in ending balance" if estimated or incomplete else "Change in ending balance",
                          f"{diff.iloc[0]:+,.2f} {account}", border=True)
                st.metric("Change in worst drawdown", f"{diff.iloc[2]:+.2f} pp", border=True)
            for name, row in summary.iterrows():
                qualifier = " (estimate)" if estimated or (name == "What-if" and incomplete) else ""
                st.metric(f"{name} balance{qualifier}", f"{row.iloc[0]:,.2f} {account}", border=True)
            if "What-if" not in views:
                st.metric("Worst drawdown", f"{summary.iloc[0, 2]:.2f}%", border=True)
        if "What-if" in views:
            decline = diff.iloc[2]
            if abs(decline) >= 0.005:
                change = "deeper" if decline < 0 else "shallower"
                st.caption(f"The biggest drop from a previous high was {abs(decline):.2f} percentage points {change} "
                           f"in the what-if portfolio ({-summary.iloc[1, 2]:.2f}% versus {-summary.iloc[0, 2]:.2f}%).")
        show_income(views, account)
        power = None
        if matched["Match"].all():
            currencies = show_currencies(views, account, rates, compare=True, key="statement") if rates is not None else None
            if not (sample or guided):
                power = show_power(views, account, rates, workspace="statement", currencies=currencies)
        elif rates is not None:
            st.info("Match the closing statement to unlock currency comparisons.")
        with st.container(border=True):
            replay_anchor()
            measure = st.radio("Chart measure", ["Balance", "Performance per 100"], horizontal=True,
                               key="statement_measure", persist_state="session")
            statement_player(views, fills, closes, opening, end, account, measure)
            st.caption("Balance includes cash flows. Performance per 100 adjusts for deposits and withdrawals.")
        if "What-if" in views:
            detail = statement_breakdown(fills, skipped, closes, original, views["What-if"])
            st.markdown(f"**Why the balance changed** · {account}")
            if len(skipped) == 1 and pd.notna(detail.iloc[0]["Closing price"]):
                row = detail.iloc[0]
                st.write(f"{row['Ticker']} · The fill was {row['Fill price']:,.2f} {account} per share. "
                         f"The last close was {row['Closing price']:,.2f} {account}. "
                         f"Skipping it changes the ending share count by {row['Share change']:+g}.")
            st.write(f"Change before fees **{detail['Change before fees'].sum():+,.2f} {account}** "
                     f"· Fees saved **{detail['Fees saved'].sum():,.2f} {account}**")
            if detail["Dividend change"].abs().sum():
                st.caption(f"The change before fees includes {detail['Dividend change'].sum():+,.2f} {account} "
                           "from dividends.")
            with st.expander("Breakdown by ticker", expanded=len(skipped) > 1):
                st.dataframe(detail.round(4), hide_index=True, width="stretch")
                st.caption("Fill and closing prices use their own FX rates. Share changes include splits. "
                           "Multiple fills in the same ticker are grouped together.")
        summary[f"Fees ({account})"] = [v.returns.fees for v in views.values()]
        summary["XIRR since funding"] = [rate_text(v.returns.xirr) for v in views.values()]
        st.dataframe(summary.round(3), width="stretch")
        st.caption(return_note(original.returns))
    reports = reports_for(original.attribution, views["What-if"].attribution if "What-if" in views else None)
    show_attribution(reports, account, "fills", skipped=skipped, reconciled=matched["Match"].all())
    show_risk(original, views.get("What-if"), account, closes=closes, fills=fills, reconciled=matched["Match"].all())
    show_behavior(original, views.get("What-if"), account, fills=fills, closes=closes, skipped=skipped,
                  reconciled=matched["Match"].all())
    show_lab(original, account, statement=(fills, closes, opening),
             snapshot=(*snapshot, sha256(balances).digest()), reconciled=matched["Match"].all())
    fx_history = None
    if rates is not None:
        fx_history = rates.stack().dropna().rename("Rate").to_csv(date_format="%Y-%m-%d").encode()
    project = save_statement_snapshot(account, opening, activity, prices, balances, skipped, synthetic,
                                      fx_history=fx_history, power=power)
    st.download_button("Save offline project", project,
                       "statement_project.json", "application/json", key="offline_statement", on_click="ignore",
                       help="Includes activity, closes, balances, opening cash, skips, FX and active monthly prices. " + PRIVACY)
    st.subheader("Statement reconciliation")
    st.caption(f"Closing cash in {account} and shares as of {end.date()}.")
    if matched["Match"].all():
        st.success("Original cash and all share quantities match the closing statement.")
    st.dataframe(matched, hide_index=True, width="stretch")
    with st.expander("Recorded activity"):
        st.dataframe(pd.DataFrame([asdict(f) for f in fills if f.day <= end]), hide_index=True)
    ledger = pd.concat({k: v.daily for k, v in views.items()}, axis=1)
    ledger.columns = [" ".join(column) for column in ledger.columns]
    for name, view in views.items():
        ledger.loc[end, f"{name} XIRR since funding (%)"] = 100 * view.returns.xirr
        if view.attribution.verified and matched["Match"].all():
            ledger = ledger.join(view.attribution.daily_export(account).add_prefix(name + " attribution: "))
    st.download_button("Download statement replay", ledger.to_csv(index_label="Date"), "statement_replay.csv",
                       "text/csv", key="statement_ledger", on_click="ignore")
    show_decisions(account, "fills", decisions)
    # Keep shortcuts and offline export available while investigating a mismatch.
    return project if matched["Match"].all() else b""
