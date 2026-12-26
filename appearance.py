"""Shared navigation and interaction feedback for portfolio workspaces."""

from contextlib import contextmanager
from html import escape
from pathlib import Path

import streamlit as st


UI = Path(__file__).with_name("ui")
_sound = st.components.v2.component(
    "interface_sounds",
    html=(UI / "sound.html").read_text(encoding="utf-8"),
    css=(UI / "sound.css").read_text(encoding="utf-8"),
    js=(UI / "sound.js").read_text(encoding="utf-8"),
)


@contextmanager
def loading(message):
    """Display a real pending operation, and remove the indicator on any exit."""
    slot = st.empty()
    slot.html(f'<div class="pv-loading" role="status"><span aria-hidden="true"><i></i><i></i><i></i></span>'
              f'{escape(message)}</div>')
    try:
        yield
    finally:
        slot.empty()


def navigation():
    st.html(Path(__file__).with_name("portfolio.css"))
    with st.container(key="masthead"):
        logo, menu, sound = st.columns([1, 1.9, .4], vertical_alignment="center")
        with logo:
            st.html("""
                <div class="pv-brand">
                  <span class="pv-mark" aria-hidden="true"></span>
                  <h1>Portfolio Visualizer</h1>
                </div>
            """)
        with menu:
            workspace = st.radio("Workspace", ["Home", "Transaction log", "Brokerage statement"],
                                 horizontal=True, label_visibility="collapsed", key="workspace")
        with sound:
            _sound(key="interface_sounds")
    return workspace


def shortcuts(slot, links):
    # Use native hash links so the browser handles history and keyboard navigation.
    items = "".join(f'<a href="#{anchor}">{label}</a>' for label, anchor in links)
    slot.html(f'<nav class="pv-shortcuts" aria-label="Jump to section">{items}</nav>')


def replay_anchor():
    st.html('<span id="portfolio-replay" class="pv-anchor"></span>')


def footer(version):
    with st.container(key="footer", horizontal=True, horizontal_alignment="distribute"):
        st.caption("Use the ⋮ menu to switch between System, Light and Dark.")
        st.caption(f"App build {version}")
