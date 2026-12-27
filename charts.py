"""Interactive performance chart and close-by-close transaction details."""

import altair as alt
import pandas as pd

from analytics import drawdown
from portfolio import BUY_AND_HOLD


# These mid-tones also remain distinct when a reader switches appearance mid-session.
BLUE, VIOLET, TEAL, ORANGE = "#477BE7", "#9E61E5", "#179888", "#D17B29"


def statement_chart(views, measure, account, *, compact=False):
    """Keep original and simulated paths identifiable even without color."""
    series = pd.DataFrame({name: v.daily[measure] for name, v in views.items()})
    title = f"Balance ({account})" if measure == "Balance" else measure
    return comparison_chart(series, title, compact=compact)


def comparison_chart(series, title, *, compact=False):
    names = list(series)
    legend = None if compact else alt.Legend(title=None, orient="bottom")
    dates = alt.Axis(tickCount=4, format="%b %d", grid=False) if compact else alt.Axis(tickCount=5, grid=False)
    return alt.Chart(series.rename_axis("Date").reset_index()).transform_fold(
        names, as_=["History", "Amount"]
    ).mark_line(point=len(series) <= 20, strokeWidth=2.7).encode(
        x=alt.X("Date:T", title=None, axis=dates),
        y=alt.Y("Amount:Q", title=None if compact else title, scale=alt.Scale(zero=False),
                axis=alt.Axis(tickCount=4, format=",.0f") if compact else alt.Axis(tickCount=5)),
        color=alt.Color("History:N", scale=alt.Scale(domain=names, range=[BLUE, VIOLET][:len(names)]),
                        legend=legend),
        strokeDash=alt.StrokeDash("History:N", legend=None,
                                  scale=alt.Scale(domain=names, range=[[1, 0], [6, 4]][:len(names)])),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "History:N",
                 alt.Tooltip("Amount:Q", title=title, format=",.2f")],
    ).properties(height=180 if compact else 290, background="transparent")


def trade_markers(result, strategy):
    rows = []
    for day, events in result.executions.groupby("Executed", sort=False):
        details = []
        for _, row in events.iterrows():
            parts = [f"Row {row['Log row']} {row['Action']}"]
            if row["Sell order"]:
                parts.append(f"sell {row['Sell order']} ({row['Account sold']:,.2f})")
            if row["Buy tickers"]:
                parts.append(f"buy {row['Buy tickers']} ({row['Account bought']:,.2f})")
            if row["External flow"]:
                parts.append(f"flow {row['External flow']:+,.2f}")
            if row["Fee"]:
                parts.append(f"fee {row['Fee']:,.2f}")
            if row["Note"]:
                parts.append(row["Note"])
            parts.append(f"cash {row['Account cash after']:,.2f}")
            details.append(" · ".join(parts))
        rows.append({"Date": day, "Value": result.ledger.at[day, "Portfolio"],
                     "Strategy": strategy, "Transactions": " | ".join(details)})
    return pd.DataFrame(rows)


def growth_chart(result, alternative, *, markers=True, shade=False, logarithmic=False):
    frame = result.ledger[["Portfolio", BUY_AND_HOLD, "Benchmark"]].copy()
    colors = [BLUE, TEAL, ORANGE]
    dashes = [[1, 0], [6, 3], [3, 3]]
    if alternative is not None:
        frame["Scenario"] = alternative.ledger["Portfolio"]
        colors.append(VIOLET)
        dashes.append([9, 2, 2, 2])
    names = frame.columns.tolist()
    color = alt.Color("Strategy:N", scale=alt.Scale(domain=names, range=colors),
                      legend=alt.Legend(title=None, orient="bottom"))
    y = alt.Y("Value:Q", title="Performance per 100", scale=alt.Scale(type="log" if logarithmic else "linear", zero=False))
    x = alt.X("Date:T", title=None)
    lines = alt.Chart(frame.reset_index()).transform_fold(names, as_=["Strategy", "Value"]).mark_line(
        point=len(frame) == 1, strokeWidth=2.2, clip=True
    ).encode(x=x, y=y, color=color,
             strokeDash=alt.StrokeDash("Strategy:N", scale=alt.Scale(domain=names, range=dashes), legend=None),
             tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Strategy:N", alt.Tooltip("Value:Q", format=",.2f")])
    layers = []
    if shade:
        declines, peak, trough = drawdown(frame["Portfolio"], opening=100)
        if declines.min() < 0:
            span = pd.DataFrame({"Start": [peak], "End": [trough]})
            layers.append(alt.Chart(span).mark_rect(color="#bf6870", opacity=0.16).encode(x="Start:T", x2="End:T"))
    layers.append(lines)
    if markers:
        for label, run, offset in (("Portfolio", result, -4 if alternative is not None else 0),
                                   ("Scenario", alternative, 4)):
            if run is None or run.executions.empty:
                continue
            marker = alt.Chart(trade_markers(run, label)).mark_point(filled=True, size=75, stroke="white", clip=True)
            layers.append(marker.encode(x=x, xOffset=alt.value(offset), y=y, color=color, tooltip=[
                alt.Tooltip("Date:T", format="%d %b %Y"), "Strategy:N",
                alt.Tooltip("Transactions:N", title=f"Trades and cash ({run.currency})"),
            ]))
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    return alt.layer(*layers).properties(height=365).add_params(zoom)
