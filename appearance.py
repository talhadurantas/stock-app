"""Shared presentation for the portfolio workspaces. Only static markup goes here."""

from pathlib import Path

import streamlit as st


def brand():
    st.html(Path(__file__).with_name("portfolio.css"))
    st.html("""
        <div class="pv-brand">
          <span class="pv-mark" aria-hidden="true"></span>
          <h1>Portfolio Visualizer</h1>
        </div>
    """)


def appearance_hint():
    st.sidebar.caption("Use the ⋮ menu to switch between System, Light and Dark.")
