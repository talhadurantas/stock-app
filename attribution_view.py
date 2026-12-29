"""A common contribution chart and audit trail for statements and transaction logs."""

from html import escape

import pandas as pd
import streamlit as st

from attribution import AMOUNT, POINTS


def signed(value):
    return f"{value:+,.2f}" if abs(value) >= .005 else "0.00"


def display_rows(report, level):
    data = report.grouped(level)
    if level == "Source":
        return data
    assets = data.drop(index=["Cash", "Fees"])
    assets = assets.loc[assets[AMOUNT].abs().sort_values(ascending=False).index]
    if len(assets) > 6:
        remaining = assets.iloc[6:]
        assets = assets.head(6).copy()
        assets.loc[f"Other holdings ({len(remaining)})"] = remaining.sum()
    return pd.concat([assets, data.loc[["Cash", "Fees"]]])


def chart_html(report, currency, history, level):
    """Keep numeric values readable without color or hover, including on narrow screens."""
    rows = display_rows(report, level)
    # Bars share a money axis. Reserve space on both sides even for single-sign results.
    left, right = max(0., -rows[AMOUNT].min()), max(0., rows[AMOUNT].max())
    zero = max(15., min(85., 100 * left / (left + right))) if left + right else 50.
    scale = max(left / zero, right / (100 - zero)) or 1.
    lines = []
    for label, (amount, points) in rows.iterrows():
        width = abs(amount) / scale if abs(amount) >= .005 else 0.
        start = zero - width if amount < 0 else zero
        color = "negative" if amount < 0 else "positive"
        point_text = signed(points) + " pp" if report.funded else "—"
        lines.append(f"""
          <div class="pv-effect">
            <strong>{escape(label)}</strong>
            <div class="pv-axis" aria-hidden="true"><i style="left:{zero:.5f}%"></i>
              <b class="{color}" style="left:{start:.5f}%;width:{width:.5f}%"></b></div>
            <span>{signed(amount)}</span><span>{point_text}</span>
          </div>""")
    difference = history == "Difference"
    gain = "Change in investment gain" if difference else "Investment gain" if report.gain >= 0 else "Investment loss"
    title = "Return difference" if difference else "Return adjusted for cash flows"
    performance = signed(report.total_points) + (" pp" if difference else "%") if report.funded else "—"
    unit = escape(currency)
    return f"""<section class="pv-attribution" aria-label="Contribution breakdown">
      <div class="pv-effect-totals">
        <div>{gain}<b>{signed(report.gain)} {unit}</b></div>
        <div>{title}<b>{performance}</b></div>
      </div>
      <div class="pv-effect pv-effect-head"><span>{level}</span><span>Money ({unit})</span><span>Return</span></div>
      {''.join(lines)}
    </section>"""


def reports_for(original, alternative=None):
    reports = {"Original": original}
    if alternative is not None:
        reports["What-if"] = alternative
        reports["Difference"] = alternative.difference(original)
    return reports


def export_table(reports, currency):
    """One record per holding and source. No subtotals interleaved with additive effects."""
    frames = []
    for name, view in reports.items():
        if not view.verified:
            continue
        rows = view.detail.reset_index()
        # A symbol from a CSV upload must remain a label in spreadsheet viewers.
        rows["Holding"] = rows["Holding"].map(lambda s: "'" + s if s.startswith(("=", "+", "-", "@")) else s)
        if not view.funded:
            rows[POINTS] = float("nan")
        rows.insert(0, "History", name)
        rows["Currency"] = currency
        rows["Start"] = view.money.index[0].date()
        rows["End"] = view.money.index[-1].date()
        rows["Starts at first close"] = view.cropped
        rows["Notes"] = " ".join(view.notes)
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def decision_text(reports, currency, skipped, passive):
    if "Difference" in reports:
        diff = reports["Difference"]
        if not diff.verified:
            return ""
        if skipped:
            label = "Skipping " + ("line " if len(skipped) == 1 else "lines ") + ", ".join(map(str, skipped))
        else:
            label = "The selected scenario"
        if abs(diff.gain) < .005:
            change = f"{label} leaves the investment result unchanged to the nearest cent."
        else:
            direction = "higher" if diff.gain > 0 else "lower"
            change = f"{label} would leave the investment result {abs(diff.gain):,.2f} {currency} {direction}."
        effects = [f"{name} {signed(value)}" for name, value in diff.grouped("Source")[AMOUNT].items()
                   if abs(value) >= .005]
        if len(effects) > 1:
            change += " " + " · ".join(effects) + f" {currency}."
        if abs(diff.net_flows) >= .005 or abs(diff.opening) >= .005:
            change += (f" The change in ending balance is {signed(diff.ending)} {currency}, including differences "
                       "in starting value or funding.")
        if any("Estimated" in note for note in diff.notes):
            change += " This comparison uses an earlier closing price."
        return change
    if passive is not None:
        if not reports["Original"].funded:
            return ""
        gap = reports["Original"].total_points - passive
        return (f"The gap to buying and holding the opening allocation was {signed(gap)} pp. "
                "This comparison is separate from the contributions above.")
    return "Select a trade under Skip trades to compare how it changed each contribution."


@st.fragment
def breakdown(reports, currency, workspace, skipped, passive):
    original = reports["Original"]
    start, end = original.money.index[[0, -1]]
    prefix = "attribution_" + workspace
    with st.grid(columns=2 if len(reports) > 1 else 1, min_column_width=285):
        group = st.radio("Group contributions", ["By holding", "By source"], horizontal=True, key=prefix + "_group")
        name = st.radio("Attribution history", list(reports), horizontal=True,
                        key=prefix + "_history") if len(reports) > 1 else "Original"
    report = reports[name]
    if not report.verified:
        st.warning("Contributions could not be matched to the replay at every close. This breakdown is unavailable.")
        return
    if report.notes:
        st.caption(" ".join(report.notes))
    if not report.funded:
        st.caption("Return contributions require a funded account over the period.")
    level = "Holding" if group == "By holding" else "Source"
    st.html(chart_html(report, currency, name, level))
    st.caption("Bars show money. Percentage points (pp) add up to the return, allowing for rounding."
               if name != "Difference" else
               "Difference shows what-if minus original. Bars show changes in money. "
               "Percentage points (pp) add up to the difference in returns.")
    comparison = decision_text(reports, currency, skipped, passive)
    if comparison:
        st.html(f'<p class="pv-trade-note"><strong>Trading decisions</strong> {escape(comparison)}</p>')
    with st.expander("How contributions add up"):
        st.write(f"{name} · {start:%d %b %Y} – {end:%d %b %Y} · {currency}")
        st.write(f"Opening balance {report.opening:,.2f} · Net deposits {signed(report.net_flows)} · "
                 f"Investment result {signed(report.gain)} · Ending balance {report.ending:,.2f}")
        st.caption("Money and return contributions are checked against the replay at each close. "
                   "Each movement uses the fund units outstanding at that time. Deposits and withdrawals "
                   "change units and therefore never count as gains or losses.")
        detail = report.detail.rename(columns={AMOUNT: f"Amount ({currency})"}).reset_index()
        if not report.funded:
            detail = detail.drop(columns=POINTS)
        st.dataframe(detail.round(4), hide_index=True, width="stretch")
        st.caption("Currency moves revalue the previous holding at the new exchange rate. Share prices use that "
                   "same rate for the local price move. The combined effect of changing prices and rates is "
                   "included in share prices. Fees are deducted once across the account.")
        if workspace == "fills":
            st.caption("A fill reprices the shares already held. Closing prices revalue the remaining shares. "
                       "Splits preserve value. Cash income includes dividends, interest and unclassified payments. "
                       "A dividend with a ticker contributes to that holding.")
        else:
            st.caption("Adjusted price moves include the provider's dividend and split adjustments. "
                       "Cash income is modeled interest. Currency moves also include translation of the cash balance.")
    st.download_button("Attribution CSV", export_table(reports, currency).to_csv(index=False), "attribution.csv",
                       "text/csv", key=prefix + "_csv", on_click="ignore",
                       help="All available histories with unrounded contributions by holding and source.")


def show_attribution(reports, currency, workspace, *, skipped=(), reconciled=True, passive=None):
    original = reports["Original"]
    with st.container(key="attribution_panel", border=True):
        st.subheader("Performance attribution", anchor="performance-attribution")
        if not reconciled:
            st.info("Check the closing cash and shares in Statement reconciliation to unlock attribution.")
            return
        start, end = original.money.index[[0, -1]]
        period = f"{start:%d %b %Y} – {end:%d %b %Y}"
        if original.cropped:
            period += " · Measured from the first chart close. Earlier gains and fees are excluded."
        else:
            period += " · Since funding"
        st.caption(period)
        breakdown(reports, currency, workspace, skipped, passive)
