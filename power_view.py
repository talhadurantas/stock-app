"""Purchasing power comparisons in the existing log and statement workspaces."""

import numpy as np
import pandas as pd
import streamlit as st

from charts import comparison_chart
from currencies import NATIVE
from economic_data import (COLUMNS, COUNTRIES, GOLD, bundled_levels, levels_csv, override_levels,
                           read_levels, refresh_levels)
from international import compare_histories
from purchasing_power import purchasing_power
from transactions import PortfolioError
from uploads import session_upload


@st.cache_data(ttl=21600, show_spinner=False)
def _public_prices():
    return refresh_levels()


def _reference_data(key, saved):
    """Return only validated prices and their provenance. Public refresh never takes portfolio data."""
    with st.expander("Inflation and gold data"):
        st.markdown("Monthly consumer price indexes from the [Bank for International Settlements]"
                    "(https://data.bis.org/topics/CPI) and gold prices from the [World Bank Pink Sheet]"
                    "(https://www.worldbank.org/en/research/commodity-markets) "
                    "([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).")
        use_saved = saved and st.checkbox("Use data saved with this project", value=True,
                                         key=key + "_saved", persist_state="session")
        if use_saved:
            levels = read_levels(saved["levels"].encode())
            custom = set(saved["custom"])
            source = "Project snapshot"
        else:
            if st.button("Refresh public data", key=key + "_refresh",
                         help="Fetch both public histories. No account details are sent. Results are cached for six hours."):
                try:
                    with st.spinner("Checking both public histories…"):
                        st.session_state[key + "_updated"] = _public_prices()
                except PortfolioError as exc:
                    st.warning(str(exc))
            updated = st.session_state.get(key + "_updated")
            levels = read_levels(updated) if updated else bundled_levels()
            source = "Refreshed data" if updated else "Included data"
            custom = set()
        st.caption("Use index levels, never monthly or annual percentages. For an alternative Türkiye series, "
                   "supply Month and TRY. Each supplied column replaces that entire series, including gaps. "
                   "Gold is the monthly average USD price per troy ounce. Saved projects include the active series.")
        st.download_button("Download reference levels", levels_csv(levels), "monthly.csv", "text/csv",
                           key=key + "_levels", on_click="ignore")
        st.code("Month,TRY\n2023-12,100\n2024-01,104", language=None)
        upload = session_upload("Custom monthly prices CSV", key + "_file",
                                help="Use YYYY-MM and at least two levels per supplied column. Example levels are fictional.")
        if upload is not None:
            replacement = read_levels(upload.getvalue())
            levels = override_levels(levels, replacement)
            custom.update(replacement.columns)
        coverage = [{"Series": code, "Source": "Custom" if code in custom else source,
                     "First month": str(levels[code].first_valid_index()),
                     "Last month": str(levels[code].last_valid_index())} for code in COLUMNS]
        st.dataframe(coverage, hide_index=True, width="stretch")
    st.caption(f"{source} · BIS consumer prices and World Bank gold · Only completed months are included. "
               "Published data can lag or change.")
    if custom:
        st.info("Custom series in use · " + ", ".join(sorted(custom)) + ". The uploaded levels replace public observations.")
    return levels, custom, source


def _percent(percent):
    return f"{0. if abs(percent) < .005 else percent:+,.2f}%"


def _cards(frame, measure):
    last = frame.iloc[-1]
    gold = measure == GOLD
    nominal = _percent(last["Nominal per 100"] - 100)
    prices = _percent((last["Price factor"] - 1) * 100)
    adjusted = _percent(last["Adjusted per 100"] - 100)
    amount = f'{last["Grams"]:,.2f} g' if gold else f'{last["Balance at base prices"]:,.2f} {measure}'
    items = [(f'Nominal · {last["Nominal currency"]}', nominal),
             ("Gold price" if gold else "Inflation", prices),
             ("Return in gold" if gold else "Real return", adjusted),
             ("Gold equivalent" if gold else f"At {frame.index[0]:%b %Y} prices", amount)]
    cards = "".join(f'<div><span>{label}</span><b>{value}</b></div>' for label, value in items)
    return (f'<section class="pv-power" aria-label="Purchasing power comparison">'
            f'<div class="pv-power-metrics">{cards}</div></section>')


def _details(report, measure, source, custom, origin, key):
    data = report.monthly[measure]
    last = data.iloc[-1]
    gold = measure == GOLD
    code = last["Nominal currency"]
    st.html(_cards(data, measure))
    st.caption(f"Base month {report.first:%b %Y} · Through {data.index[-1]:%b %Y} · "
               f"Last portfolio valuation {last['Valuation date']} · "
               + ("Gold uses the monthly average, before any trading costs." if gold else
                  "The ending balance includes your cash flows. Returns adjust for them."))
    if data.index[-1] < report.cutoff:
        st.warning(f"Comparison stops in {data.index[-1]:%b %Y}. A later price or matching portfolio valuation "
                   "is missing. All returns here stop at the same valuation.")
    missing = data.index[data["Price level"].isna()]
    if len(missing):
        st.caption(f"No price for {', '.join(map(str, missing[:5]))}. Gaps are left blank. "
                   "Continuous investment can be measured from the known endpoints.")
    if not np.isclose(last["Funded price factor"], last["Price factor"]):
        st.caption("The price change covers the full window. The adjusted return excludes price changes "
                   "while the account was empty.")
    if "What-if adjusted per 100" in last:
        other = last["What-if adjusted per 100"]
        if np.isfinite(other):
            difference = other - last["Adjusted per 100"]
            st.markdown(f"**What-if** · {_percent(other - 100)} adjusted return "
                        f"({difference:+,.2f} percentage points versus the original).")
        else:
            st.caption("The what-if needs a price at a funding boundary.")
    chart = data[["Nominal per 100", "Adjusted per 100"]].copy()
    chart.columns = [f"Nominal ({code})", "In gold" if gold else "After inflation"]
    chart.index = pd.to_datetime(data["Valuation date"])
    st.altair_chart(comparison_chart(chart, "Value per 100"), width="stretch",
                    alt="Nominal and purchasing power returns at the last portfolio valuation each month.")
    with st.expander("Compare results and check the calculation"):
        st.dataframe(report.summary().round(2), hide_index=True, width="stretch")
        st.caption("Each row uses its own last covered month. Gold starts from USD. The other rows use local CPI. "
                   "The what-if and benchmark columns show adjusted returns.")
        st.markdown(f'**Growth of 100** · {last["Report per 100"]:,.4f} in {source} × '
                    f'{last["FX factor"]:.6f} currency factor ÷ {last["Funded price factor"]:.6f} price factor '
                    f'= **{last["Adjusted per 100"]:,.2f}**')
        st.caption("The replay converts balances and cash flows at dated FX rates. Purchasing power divides "
                   "the resulting growth by the price factor while invested. This is separate from the "
                   "percentage points in return attribution.")
        st.caption("The month of the first valuation sets the price base. We use the last portfolio valuation "
                   "in each completed calendar month. Monthly averages describe the period retrospectively. "
                   "The release date may be later. These levels never influence trading decisions.")
        if gold:
            st.caption("The ending gold equivalent is the USD balance divided by USD per troy ounce, "
                       "multiplied by 31.1034768 grams per troy ounce.")
        values = []
        for label, frame in report.monthly.items():
            provider = "Custom" if label in custom else (origin if origin == "Project snapshot" else
                                                       "World Bank Pink Sheet" if label == GOLD else "BIS WS_LONG_CPI")
            values.append(frame.assign(Measure=label, Source=provider, Report=source))
        st.download_button("Download purchasing power CSV", pd.concat(values).to_csv(index_label="Month"),
                           "purchasing_power.csv", "text/csv", key=key + "_csv", on_click="ignore")


def show_power(views, source, prices, *, workspace, currencies=None, end=None):
    if source == NATIVE:
        return None
    state = st.session_state
    version = state.get("price_upload_version" if workspace == "log" else "statement_version", 0)
    key = f"power_{workspace}_{version}"
    saved = state.get(key + "_snapshot")
    if not st.toggle("Show purchasing power", value=bool(saved), key=key, persist_state="session",
                     help="Compare time-weighted returns with consumer prices and the price of gold."):
        return None
    with st.container(border=True):
        st.subheader("Purchasing power", anchor="purchasing-power")
        if currencies is None:
            currencies = compare_histories(views, source, prices)
        try:
            levels, custom, origin = _reference_data(key, saved)
        except PortfolioError as exc:
            st.warning(f"Purchasing power paused. {exc} Correct or remove the CSV before saving these results.")
            return None
        report = purchasing_power(currencies, tuple(views), source, levels, end=end)
        if report.cutoff <= report.first:
            st.info("Use at least two completed calendar months to compare purchasing power. "
                    "Monthly data cannot measure a change within one month.")
            return None
        available = list(report.monthly)
        if report.unavailable:
            need = "Enable Compare all four currencies and rerun the log" if workspace == "log" else "Supply an FX history CSV"
            with st.expander("Missing comparisons", expanded=not available or source not in available):
                for label, message in report.unavailable.items():
                    st.write(f"{label} · {message}")
                if currencies.missing:
                    st.caption(f"{need} for more currencies. Gold requires a USD valuation.")
        if not available:
            return None
        preferred = saved["selected"] if saved else source
        default = preferred if preferred in available else available[0]
        labels = {code: f"{code} · {country} CPI" for code, country in COUNTRIES.items()}
        labels[GOLD] = "Gold · grams"
        measure = st.selectbox("Measure purchasing power in", available, index=available.index(default),
                               format_func=labels.get, key=key + "_unit", persist_state="session")
        _details(report, measure, source, custom, origin, key)
        return {"levels": levels_csv(levels).decode(), "selected": measure, "custom": sorted(custom)}
