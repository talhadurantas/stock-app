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


def navigation():
    with st.container(key="masthead"):
        logo, menu = st.columns([1, 1.55], vertical_alignment="center")
        with logo:
            brand()
        with menu:
            return st.radio("Workspace", ["Home", "Transaction log", "Brokerage statement"],
                            horizontal=True, label_visibility="collapsed", key="workspace")


def footer(version):
    with st.container(key="footer", horizontal=True, horizontal_alignment="distribute"):
        st.caption("Use the ⋮ menu to switch between System, Light and Dark.")
        st.caption(f"App build {version}")
