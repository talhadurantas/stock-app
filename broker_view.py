"""Preview a broker export before using it as statement activity."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from brokers import FLEX, GENERIC, IBKR, ZONES, broker_rows, column_mapping, import_broker
from transactions import PortfolioError
from uploads import session_upload


def broker_activity(account):
    profile = st.selectbox("Broker format", [GENERIC, IBKR], key="broker_format", persist_state="session")
    flex = profile == IBKR
    sample = "flex.csv" if flex else "turkish.csv"
    if flex:
        st.caption("Use a single Trades section from an Activity Flex Query with stock executions, one account "
                   "and one currency. Enter starting cash above. Deposits and withdrawals are absent from a trades-only export.")
        with st.expander("Required Flex fields"):
            st.write(", ".join(FLEX.values()))
            st.write("Use YYYYMMDD followed by a semicolon and HHMMSS, or an ISO timestamp. "
                     "Use signed commissions, with charges negative. Only unleveraged stock trades are supported.")
    else:
        st.caption("Export completed activity as UTF-8 CSV with comma, semicolon or tab separators. "
                   "Use a single date and time column, in ISO or day-first format. Fees and cash entries use "
                   "account currency. For foreign shares, supply the booked FX rate. Remove personal columns before upload.")
    st.download_button("Example broker CSV", (Path(__file__).parent / "examples" / "broker" / sample).read_bytes(),
                       sample, "text/csv", key="broker_example", on_click="ignore")
    file = session_upload("Broker activity CSV", "broker_activity")
    if file is None:
        return None
    content = file.getvalue()
    digest = sha256(content).hexdigest()[:16]
    zone = st.selectbox("Time zone for timestamps without an offset", ZONES, index=1 if flex else 0,
                        key="broker_zone_" + profile, persist_state="session")
    comma = False
    mapping = None
    try:
        if not flex:
            headers, _ = broker_rows(content)
            comma = st.radio("Number format", ["1,234.56", "1.234,56"], horizontal=True,
                             key="broker_decimal_" + digest, persist_state="session") == "1.234,56"
            defaults = column_mapping(headers, profile)
            with st.expander("Match spreadsheet columns", expanded=not all(defaults[k] for k in ("Timestamp", "Action"))):
                st.caption("Leave unrelated columns unused. Unmapped fees are treated as zero. "
                           "Use Amount for cash activity and FX for account currency per unit of quote currency.")
                columns = st.columns(3)
                options = [None, *headers]
                mapping = {field: columns[i % 3].selectbox(field, options, index=options.index(selected),
                                                           format_func=lambda name: name or "Unused",
                                                           key=f"column_{digest}_{field}", persist_state="session")
                           for i, (field, selected) in enumerate(defaults.items())}
        result = import_broker(content, account, profile, zone, comma=comma, mapping=mapping)
    except PortfolioError as exc:
        st.error(str(exc))
        return None
    st.markdown(f"**Preview** · {len(result.rows):,} activity rows · times in UTC")
    st.dataframe(pd.DataFrame(result.rows), hide_index=True, width="stretch")
    if result.repeated:
        st.warning(f"Possible repeated activity on lines {result.repeated}. Each line will be counted. "
                   "Check whether these are separate fills.")
    st.download_button("Download converted activity", result.activity, "fills.csv", "text/csv",
                       key="converted_csv", on_click="ignore")
    token = sha256(content + result.activity + account.encode() + profile.encode()).hexdigest()[:20]
    if st.checkbox("Use this activity for the replay", key="broker_confirm_" + token, persist_state="session"):
        return result.activity
    return None
