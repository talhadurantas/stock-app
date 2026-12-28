"""Interactive risk breakdowns for the same chart dates and closing account as the replay."""

from html import escape

import pandas as pd
import streamlit as st

from insights import day, number
from risk import (CASH, SHORT_SAMPLE, correlations, recovery_periods, risk_history, stress_test,
                  stress_windows)


TOPICS = ("Concentration", "Correlations", "Stress tests", "Recoveries")


def tiles(*items):
    return '<div class="pv-risk-tiles">' + "".join(
        f'<div>{escape(label)}<b>{escape(value)}</b></div>' for label, value in items
    ) + '</div>'


def panel(body):
    st.html(f'<section class="pv-risk" aria-label="Risk breakdown">{body}</section>')


def concentration(history, currency):
    if history.balance <= 0:
        panel("There is no closing balance to allocate. Open Recoveries to review any earlier funded periods.")
        return
    detail, count = history.concentration()
    stocks = history.stocks
    shown = detail.loc[stocks.head(5).index, "Account (%)"].to_dict()
    if len(stocks) > 5:
        shown[f"Other ({len(stocks)-5})"] = detail.loc[stocks.index[5:], "Account (%)"].sum()
    shown[CASH] = detail.at[CASH, "Account (%)"]
    bars, legend = [], []
    for i, (label, weight) in enumerate(shown.items()):
        color = "cash" if label == CASH else str(i)
        bars.append(f'<i class="pv-slice-{color}" style="width:{weight:.6f}%"></i>')
        legend.append(f'<div><i class="pv-slice-{color}"></i><span>{escape(label)}</span>'
                      f'<strong>{weight:.2f}%</strong></div>')
    if len(stocks):
        first = stocks.index[0]
        top = min(3, len(stocks))
        total = detail["Account (%)"].iloc[:top].sum()
        title = "Largest position" if top == 1 else f"Top {top} positions"
        summary = tiles((title, f"{total:.2f}%"), ("Cash", f'{shown[CASH]:.2f}%'),
                        ("Effective holdings", f"{count:.2f}"))
        note = (f"<strong>{escape(first)}</strong> makes up {detail.at[first, 'Account (%)']:.2f}% of the account "
                f"and {detail.at[first, 'Invested (%)']:.2f}% of the money in securities.")
        detail["Effective holdings"] = count
    else:
        summary = ""
        note = "The closing balance is entirely in cash."
    panel(f'{summary}<p>{note}</p><div class="pv-risk-stack" aria-hidden="true">{"".join(bars)}</div>'
          f'<div class="pv-risk-legend">{"".join(legend)}</div>')
    explanation = (" Effective holdings shows how many equal positions would have the same concentration. "
                   "It excludes cash and ignores correlations." if len(stocks) else "")
    st.caption(f"Closing value {history.balance:,.2f} {currency}." + explanation)
    return detail.rename_axis("Holding").reset_index()


def pairs(history, prefix):
    symbols = history.stocks.index.tolist()
    if len(symbols) > 8:
        symbols = st.multiselect("Compare up to eight closing holdings", symbols, default=symbols[:8],
                                 max_selections=8, key=prefix + "_symbols")
    if len(symbols) < 2:
        panel("Choose at least two securities held at the final close to compare their returns."
              if len(history.stocks) > 1 else "Correlations need at least two securities at the final close. Cash is excluded.")
        return
    table = correlations(history.prices[symbols])
    rows = []
    for a, b, value, n, _, _, note in table.head(6).itertuples(index=False, name=None):
        corr = "—" if pd.isna(value) else f"{value:+.2f}"
        dot = "" if pd.isna(value) else f'<i style="left:{(value + 1) * 50:.4f}%"></i>'
        sample = f"{n} shared returns" + (f" · {note}" if note else "")
        rows.append(f'<div><span><strong>{escape(a)} &amp; {escape(b)}</strong><small>{sample}</small></span>'
                    f'<div class="pv-risk-scale" aria-hidden="true">{dot}</div>'
                    f'<b>{corr}</b></div>')
    panel('<p>Near +1, the two stocks tend to move together. Near −1, they tend to move in opposite directions. '
          'Near zero, there is little linear relationship.</p>'
          f'<div class="pv-risk-pairs">{"".join(rows)}</div>')
    if len(table) > len(rows):
        st.caption("Showing six pairs by absolute correlation. See all selected pairs in the details.")
    st.caption(f"Pearson correlation uses percentage returns between closes observed for both stocks, even before "
               f"purchase. Gaps can span several days. Samples below {SHORT_SAMPLE} returns are short.")
    return table


def stress(history, currency, prefix):
    common = history.prices.dropna()
    if history.balance <= 0:
        panel("There is no closing balance to stress test.")
        return
    if len(common) < 2:
        panel("A stress test needs two dates with observed closes for every closing holding. "
              "No position has been dropped to fill a gap.")
        return
    if not len(history.stocks) and common[CASH].nunique() == 1:
        panel("The closing account holds only cash with no exchange rate change. There is no market move to replay.")
        return
    windows = stress_windows(history, common, recovery_periods(history.curve))
    custom = "Choose dates"
    choice = st.selectbox("Historical stress window", [*windows, custom], key=prefix + "_window", width=400)
    if choice == custom:
        first, last = common.index[0].date(), common.index[-1].date()
        dates = st.date_input("Stress dates", (first, last), min_value=first, max_value=last)
        selected = common.loc[pd.Timestamp(dates[0]):pd.Timestamp(dates[1])] if len(dates) == 2 else ()
        if len(selected) < 2:
            panel("Choose a range with at least two shared closes.")
            return
        start, end = selected.index[0], selected.index[-1]
    else:
        start, end = windows[choice]
    detail, actual = stress_test(history, start, end)
    effect = detail.Effect.sum()
    summary = tiles(("Closing mix", number(100 * effect / history.balance) + "%"),
                    ("Change in value", f"{number(effect)} {currency}"),
                    ("Account then", "—" if pd.isna(actual) else number(actual) + "%"))
    rows = detail.sort_values("Effect", key=lambda col: col.abs(), ascending=False).head(6)
    effects = "".join(f'<div><strong>{escape(t)}</strong><span>{number(move)}%</span>'
                      f'<span>{number(money)}</span></div>'
                      for t, (_, move, money, _) in rows.iterrows())
    panel(f'<p><strong>{day(start)} – {day(end)}</strong> · {len(common)} shared closes available</p>{summary}'
          f'<p>The same market moves would take the closing mix from {history.balance:,.2f} to '
          f'{history.balance + effect:,.2f} {escape(currency)}. Account then shows its actual return over those dates, '
          'adjusted for cash flows.</p><div class="pv-risk-effects">'
          f'<div><span>Holding</span><span>Move</span><span>Effect ({escape(currency)})</span></div>{effects}</div>')
    if len(detail) > len(rows):
        st.caption("Showing the six largest effects by absolute amount. All positions are included in the total.")
    st.caption("Each move spans two consecutive shared closes. Worst periods are measured separately for each mix. "
               "The test holds the starting positions throughout, including currency changes. It excludes new trades, "
               "fees and cash income. Historical results use hindsight.")
    return detail.rename_axis("Holding").reset_index().assign(Window=choice, Start=start, End=end,
                                                            **{"Account then (%)": actual})


def days(n):
    return f"{int(n):,} day" + ("" if n == 1 else "s")


def recoveries(history, prefix):
    if not history.funded:
        panel("There was no funded account during these dates.")
        return
    table = recovery_periods(history.curve)
    if table.empty:
        panel("There was no decline from a prior high at the displayed precision.")
        return

    def label(i):
        item = table.iloc[i]
        end = day(item.Recovered) if pd.notna(item.Recovered) else "ongoing"
        return f"{item['Decline (%)']:.2f}% · {day(item.Peak)} – {end}"

    chosen = st.selectbox("Decline by depth", range(len(table)), format_func=label,
                          key=prefix + "_episode", width=400) if len(table) > 1 else 0
    item = table.iloc[chosen]
    recovered = pd.notna(item.Recovered)
    end = item.Recovered if recovered else history.curve.index[-1]
    summary = tiles(("Peak to low", f"{item['Decline (%)']:.2f}%"),
                    ("Recovery from low", days(item["Days to recover from low"]) if recovered else "Ongoing"),
                    ("From peak", days(item["Days from peak"])))
    start = "Opening" if item["Opening peak"] else "Peak"
    finish = "Recovered" if recovered else "Still below peak"
    timeline = "".join(f'<div><i></i><span>{title}</span><strong>{day(date)}</strong>'
                       f'<span>{value:,.2f}</span></div>' for title, date, value in [
                           (start, item.Peak, item["Peak level"]), ("Low", item.Low, item["Low level"]),
                           (finish, end, history.curve.at[end])])
    current = table[table.Recovered.isna()]
    ongoing = ""
    if not current.empty and recovered:
        active = current.iloc[0]
        ongoing = f'<p>A later decline from {day(active.Peak)} is ongoing after {days(active["Days from peak"])}.</p>'
    state = "" if recovered else " ongoing"
    panel(f'{summary}<div class="pv-risk-timeline{state}">{timeline}</div>{ongoing}')
    st.caption("Levels show performance per 100 after adjusting for cash flows. Each period starts at the last high "
               "and ends at the first close back at that level or higher. Durations use calendar days.")
    return table


def export_table(table, history, name, currency, topic):
    data = table.copy()
    for field in ("Holding", "First", "Second"):
        if field in data:
            data[field] = data[field].map(lambda t: "'" + t if t.startswith(("=", "+", "-", "@")) else t)
    return data.assign(Analysis=topic, History=name, Currency=currency,
                       **{"Chart start": history.curve.index[0], "Chart end": history.curve.index[-1],
                          "Price notes": " ".join(history.notes)})


@st.fragment
def risk_panel(original, other, currency, workspace, closes, fills):
    prefix = "risk_" + workspace
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        topic = st.radio("Risk analysis", TOPICS, horizontal=True, label_visibility="collapsed", key=prefix + "_topic")
        use_other = other is not None and st.toggle("Use what-if history", key=prefix + "_alternative")
    name = "What-if" if use_other else "Original"
    history = risk_history(other if use_other else original, closes=closes, fills=fills)
    key = prefix + ("_what_if" if use_other else "_original")
    st.caption(f"{name} · {day(history.curve.index[0])} – {day(history.curve.index[-1])} · {currency}")
    if history.notes:
        st.html(f'<p class="pv-risk-note">{escape(" ".join(history.notes))}</p>')
    if topic == "Concentration":
        data = concentration(history, currency)
    elif topic == "Correlations":
        data = pairs(history, key)
    elif topic == "Stress tests":
        data = stress(history, currency, key)
    else:
        data = recoveries(history, key)
    if data is None:
        return
    with st.expander("Risk details and CSV"):
        if topic == "Concentration":
            st.caption("Divide each holding by total invested money, square those fractions and add them. "
                       "Effective holdings is one divided by that sum.")
        elif topic in ("Correlations", "Stress tests"):
            st.caption("Prices include the provider’s adjustments for dividends and splits." if closes is None else
                       "Statement prices include recorded splits and currency conversion. Cash dividends are excluded.")
        st.dataframe(data, hide_index=True, width="stretch")
        exported = export_table(data, history, name, currency, topic)
        st.download_button("Risk CSV", exported.to_csv(index=False), "risk_" + topic.lower().replace(" ", "_") + ".csv",
                           "text/csv", key=prefix + "_csv", on_click="ignore")


def show_risk(original, other, currency, *, closes=None, fills=(), reconciled=True):
    with st.container(key="risk_panel", border=True):
        st.subheader("Risk intelligence", anchor="risk-intelligence")
        if not reconciled:
            st.info("Reconcile the closing cash and shares before reviewing risk.")
            return
        risk_panel(original, other, currency, "log" if closes is None else "fills", closes, fills)
