"""Responsive portfolio report with inspectable calculations."""

from html import escape

import streamlit as st


def report_html(report):
    # Symbols, trade labels and benchmark names may come directly from an upload.
    def section(item):
        return (f'<div class="pv-insight"><h4>{escape(item.title)}</h4>'
                f'<strong>{escape(item.headline)}</strong><p>{escape(item.detail)}</p></div>')

    warning = f'<p class="pv-insight-warning">{escape(report.warning)}</p>' if report.warning else ""
    return (
        '<section id="portfolio-insights" aria-label="Portfolio insights">'
        '<div class="pv-insight-header"><h3>Portfolio insights</h3>'
        f'<span>{escape(report.period)}</span></div>{warning}'
        f'<div class="pv-insight-pair">{section(report.outcome)}{section(report.risk)}</div>'
        f'<div class="pv-insight-trade">{section(report.decision)}</div></section>'
    )


def show_insights(report, *, statement=False):
    st.html(report_html(report))
    with st.expander("How these insights were calculated", icon=":material/functions:"):
        for title, detail in report.evidence:
            st.html(f'<div class="pv-evidence"><strong>{escape(title)}</strong> {escape(detail)}</div>')
        st.caption("Each comparison uses the original history, independent of any what-if selection. "
                   "It describes this period only. Prices, fees and cash flows come from the same replay.")
        if statement:
            st.download_button("Download insights", report.as_text(), "statement_insights.txt",
                               "text/plain", key="statement_insights", on_click="ignore")
        else:
            st.caption("The Summary report in Exports includes these insights.")
