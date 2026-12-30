"""Review a broker export, its mappings and possible repeats before using it."""

from hashlib import sha256
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from brokers import (ACTIONS, ACTION_NAMES, AUTO, FLEX, GENERIC, IBKR, T212, ZONES, broker_rows, column_matches,
                     decimal_hint, detect_profile, import_broker, normalized, suggest_columns)
from price_guide import EMPTY_CLOSES, plan_prices
from statements import read_balances, read_fills
from transactions import PortfolioError
from uploads import session_upload


EXAMPLES = Path(__file__).parent / "examples" / "broker"
FORMATS = {GENERIC: "turkish.csv", IBKR: "flex.csv", T212: "trading212.csv"}


def example_files():
    with st.expander("Sample exports and supported formats"):
        st.caption("Use a UTF-8 CSV with commas, semicolons or tabs. Remove personal columns before upload.")
        for profile, name in FORMATS.items():
            st.download_button(profile, (EXAMPLES / name).read_bytes(), name, "text/csv",
                               key="example_" + name, on_click="ignore", icon=":material/download:")
        st.caption("Flex needs one Trades section at execution level. Charges have negative commissions. "
                   "Trading 212 supports same-currency fills and cash activity without separate fees or taxes. "
                   "Include opening cash above when a file omits deposits.")
        st.text("Flex columns · " + ", ".join(FLEX.values()))


def setup_spreadsheet(headers, rows, digest):
    suggested = suggest_columns(headers, rows)
    matches = column_matches(headers)
    conflicts = [k for k, values in matches.items() if len(values) > 1 and not suggested[k]]
    with st.expander("Match spreadsheet columns", expanded=bool(conflicts) or not all(
            suggested[k] for k in ("Timestamp", "Action"))):
        st.caption("Map Timestamp to the full timestamp or date. Add Time only for a separate time column. "
                   "Use Amount for cash and FX for account currency per unit of quote currency.")
        st.caption("For ordinary dividends, map the payment timestamp, ticker and net amount. Map ExDate only to "
                   "a confirmed ex-dividend date. Leave it unused if unknown. Interest is a separate transaction type.")
        if conflicts:
            st.warning("Several columns match " + ", ".join(conflicts) + ". Choose which to use.")
        mapping = {}
        with st.grid(columns=3, min_column_width=185):
            for key, default in suggested.items():
                options = headers if key in conflicts else [None, *headers]
                idx = None if key in conflicts else options.index(default)
                selection = st.selectbox(key, options, index=idx, format_func=lambda h: h or "Unused",
                                         key=f"column_{digest}_{key}", persist_state="session")
                mapping[key] = selection
    if any(mapping[k] is None for k in conflicts):
        raise PortfolioError("Choose the correct column for " + ", ".join(k for k in conflicts if not mapping[k]) + ".")
    if not mapping["Action"] or not mapping["Timestamp"]:
        raise PortfolioError("Map the timestamp and action columns above.")
    source = digest + "_" + sha256(repr(mapping).encode()).hexdigest()[:10]
    hint = decimal_hint(rows, mapping)
    fmt = st.radio("Number format", ["1,234.56", "1.234,56"], horizontal=True,
                   index=None if hint is None else int(hint), key="broker_decimal_" + source, persist_state="session")
    if fmt is None:
        raise PortfolioError("These separators could indicate thousands or decimals. Choose the number format above.")
    if not mapping["Fee"]:
        st.caption("No trade fee column selected. The replay will use zero trade fees.")
    labels = {}
    for line, row in rows:
        label = row[mapping["Action"]]
        if label and normalized(label) not in ACTION_NAMES:
            labels.setdefault(label, []).append(line)
    actions = {}
    if labels:
        if len(labels) > 25:
            raise PortfolioError("More than 25 unrecognized actions. Check the action column or standardize the export.")
        st.markdown("**Match transaction types**")
        st.caption("Each choice applies to every occurrence of the exact label. Only map completed transactions.")
        for i, (label, lines) in enumerate(labels.items()):
            left, right = st.columns(2, vertical_alignment="center")
            left.text(label)
            actions[label] = right.selectbox(f"Line {lines[0]} · {len(lines)} rows" if len(lines) > 1 else f"Line {lines[0]}",
                                             list(ACTIONS), index=None, key=f"broker_action_{source}_{i}",
                                             persist_state="session")
        if not all(actions.values()):
            raise PortfolioError("Choose a transaction type for each label before continuing.")
    return mapping, actions, fmt == "1.234,56"


def review_repeats(result, token):
    if not result.repeated:
        return result
    st.warning("Repeated execution IDs" if result.has_ids else "Possible duplicate activity")
    st.caption("Compare the source lines below. No rows have been removed.")
    entries = {row["Source line"]: row for row in result.rows}
    pairs = [{"First line": first, "Repeat": line, **{k: v for k, v in entries[line].items() if k != "Source line"}}
             for line, first in result.matches.items()]
    st.dataframe(pd.DataFrame(pairs), hide_index=True, width="stretch")
    if result.has_ids and len(result.repeated) == 1:
        line = result.repeated[0]
        exclude = st.checkbox(f"Exclude repeated line {line}", key="exclude_" + token, persist_state="session")
        excluded = [line] if exclude else []
    else:
        excluded = st.multiselect("Exclude repeated source lines", result.repeated, key="exclude_" + token,
                                  persist_state="session", placeholder="Choose only confirmed duplicates")
    kept = result.excluding(excluded)
    if kept.repeated and result.has_ids:
        st.info("Each execution ID must be unique. Exclude the repeated copies or correct the export.")
        return None
    if kept.repeated and not st.checkbox("The remaining matches are separate transactions",
                                         key=f"keep_{token}_{sorted(excluded)}", persist_state="session"):
        st.info("Exclude duplicates or confirm that the matching transactions are separate.")
        return None
    if excluded:
        st.caption("Excluded source lines · " + ", ".join(map(str, sorted(excluded))))
    return kept


def broker_activity(account, guided=False):
    st.subheader("Import broker activity")
    if guided:
        st.badge("Fictional import · USD · July 2024", color="blue")
        st.info("Line 7 repeats the sale on line 5. Exclude line 7 and confirm the activity. "
                "Then enter 111 for DEMO’s missing July 8 close and apply the prices.")
        content = (EXAMPLES / "review.csv").read_bytes()
        st.download_button("View sample CSV", content, "review.csv", "text/csv", key="broker_sample", on_click="ignore")
    else:
        st.caption("Upload one account’s completed transactions. Remove personal details first.")
        example_files()
        file = session_upload("Broker activity CSV", "broker_activity")
        if file is None:
            return None
        content = file.getvalue()
    digest = ("sample_" if guided else "") + sha256(content).hexdigest()[:16]
    try:
        headers, rows = broker_rows(content)
        detected = detect_profile(headers)
        label = "Spreadsheet" if detected == GENERIC else detected
        st.html(f'<section class="pv-import" aria-label="Detected format"><div><small>Detected format</small>'
                f'<strong>{escape(label)}</strong></div><div><small>Source rows</small><strong>{len(rows):,}</strong></div>'
                f'<div><small>Account</small><strong>{escape(account)}</strong></div></section>')
        with st.grid(columns=2, min_column_width=255):
            selected = st.selectbox("Broker format", [AUTO, *FORMATS], key="broker_format_" + digest, persist_state="session")
            profile = detected if selected == AUTO else selected
            zone = st.selectbox("Time zone for timestamps without an offset", ZONES,
                                index={GENERIC: 0, IBKR: 1, T212: 2}[profile],
                                key=f"broker_zone_{digest}_{profile}", persist_state="session")
        st.caption("Check the suggested time zone against the source file. Explicit UTC offsets take priority.")
        mapping = actions = None
        comma = False
        if profile == GENERIC:
            mapping, actions, comma = setup_spreadsheet(headers, rows, digest)
        elif profile == IBKR:
            st.caption("Stock executions only. A trades-only export omits deposits and withdrawals.")
        else:
            st.caption("Single-currency trades and cash entries only. Separate fees, taxes and conversions require review.")
        result = import_broker(content, account, profile, zone, comma=comma, mapping=mapping, actions=actions, review=True)
        choices = (digest, account, profile, zone, comma, mapping, actions)
        token = sha256(repr(choices).encode()).hexdigest()[:20]
        result = review_repeats(result, token)
        if result is None:
            return None
        activity = result.activity
    except PortfolioError as exc:
        st.error(str(exc))
        return None
    frame = pd.DataFrame(result.rows)
    if frame.Action.isin(["Interest", "Dividend"]).any():
        st.caption("Income uses net cash in account currency. Confirm the ex-date and any eligible share count "
                   "on dividend rows. Missing eligibility keeps the payment fixed in what-if comparisons.")
    st.markdown(f"**Preview** · {len(frame):,} activity rows · times in UTC")
    st.caption("  ·  ".join(f"{action} × {n}" for action, n in frame.Action.value_counts(sort=False).items()))
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button("Download converted activity", activity, "fills.csv", "text/csv",
                       key="converted_csv", on_click="ignore")
    revision = sha256(token.encode() + activity).hexdigest()[:20]
    if st.checkbox("Use this activity for the replay", key="broker_confirm_" + revision, persist_state="session"):
        return activity
    return None


def broker_prices(activity, account, uploaded, balances, *, guided=False):
    """Keep manual additions scoped to the confirmed trades, source history and statement."""
    fills = read_fills(activity, account)
    end = read_balances(balances)[0] if balances is not None else fills[-1].day
    version = sha256(b"".join(sha256(v).digest() for v in (
        activity, account.encode(), uploaded or b"", balances or b""))).hexdigest()[:20]
    slot = "sample_prices" if guided else "broker_prices"
    saved = st.session_state.get(slot)
    if saved and saved[0] != version:
        st.session_state.pop(slot)
        saved = None
    prices = saved[1] if saved else uploaded
    plan = plan_prices(fills, account, end, prices)
    with st.container(key="broker_history", border=True):
        st.subheader("Price history assistant", anchor="import-prices")
        if not plan.first:
            st.caption("No stock trades through this date. Cash activity needs no closing prices.")
            return prices if prices is not None else EMPTY_CLOSES
        missing = len(plan.missing)
        total = len(plan.required)
        st.markdown(f"**{total - missing} of {total} required closes supplied** · {len(plan.first)} "
                    f"{'symbol' if len(plan.first) == 1 else 'symbols'} · through {end:%d %b %Y}")
        st.caption("A close is required when you still hold shares after a trade or split that day. "
                   "Daily closes improve the chart and risk report. Use unadjusted prices and the FX for each close.")
        if balances is None:
            st.info("This worksheet runs through the last transaction. Add closing balances to set the statement date.")
        if saved:
            st.download_button("Download completed closes", prices, "closes.csv", "text/csv",
                               key="broker_completed", on_click="ignore")
            if st.button("Discard entered prices", key="undo_prices"):
                st.session_state.pop(slot, None)
                st.rerun()
        with st.expander("Build a closing price worksheet", expanded=bool(missing)):
            full = st.checkbox("Include daily market sessions", key="broker_daily_" + version)
            if full:
                st.caption("Suggested dates use the listing’s exchange, including SIX (.SW), Xetra (.DE), Istanbul "
                           "(.IS) and New York. Check the market calendar. Full exits stay on the sheet for what-if analysis.")
            try:
                sheet = plan.worksheet(full)
            except PortfolioError as exc:
                st.warning(str(exc))
            else:
                st.download_button("Download price worksheet", sheet, "closes.csv", "text/csv",
                                   key="broker_worksheet", on_click="ignore")
                st.caption("The sheet includes supplied prices for these symbols. Fill or remove blank rows before "
                           "uploading it as Unadjusted closes CSV above. Leave out dates without an actual close.")
        gaps = plan.gaps()
        if gaps and balances is not None and not saved:
            with st.expander("Enter missing closes here", expanded=bool(missing)):
                st.caption("Enter the unadjusted close in its quote currency. FX is the account currency per unit of "
                           "quote currency. A missing optional closing-date price carries the prior mark.")
                edited = price_entries(plan, version)
                if st.button("Apply entered prices", key="apply_prices"):
                    try:
                        completed = plan.complete(edited, fills)
                    except PortfolioError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state[slot] = version, completed
                        st.rerun()
    if missing:
        return None
    return prices if prices is not None else EMPTY_CLOSES


def price_entries(plan, version):
    table = plan.entry_table()
    if len(table) > 3:
        return st.data_editor(table, hide_index=True, width="stretch",
                              disabled=["Date", "Ticker", "Currency", "Need"], key="closes_" + version,
                              column_config={k: st.column_config.NumberColumn(min_value=0., format="%.6f")
                                             for k in ("Close", "FX")})
    # Use labeled inputs for small gaps so a phone user can fill them without
    # scrolling a wide spreadsheet or editing an exchange rate of one.
    for i, row in table.iterrows():
        label = f"{row.Ticker} · {row.Date}"
        if row.Need == "Optional":
            label += " · Optional"
        with st.grid(columns=2 if row.Currency != plan.account else 1, min_column_width=220):
            table.at[i, "Close"] = st.number_input(f"{label} · Close ({row.Currency})", value=None, min_value=0.,
                                                   format="%.6f", key=f"close_{version}_{i}")
            if row.Currency != plan.account:
                table.at[i, "FX"] = st.number_input(f"{label} · {plan.account} per {row.Currency}", value=None,
                                                    min_value=0., format="%.8f", key=f"fx_{version}_{i}")
    return table
