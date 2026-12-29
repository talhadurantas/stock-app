"""Bridge the current replay to the browser. Identity and cloud storage stay client-side."""

from hashlib import sha256
from pathlib import Path
from secrets import token_hex

import streamlit as st


KEY = "portfolio_library"
LIMIT = 12 * 1024 * 1024
UI = Path(__file__).with_name("ui")


def component(name, provider):
    def asset(filename):
        return (UI / filename).read_text(encoding="utf-8")

    return st.components.v2.component(
        name, html=asset("accounts.html"), css=asset("accounts.css"),
        js="\n".join((asset("vault.mjs"), provider, asset("accounts.js"))),
    )


_library = component("personal_portfolios", (UI / "puter.js").read_text(encoding="utf-8"))


def snapshot_data(workspace, project, request):
    """A save click refers to one exact set of inputs. Never substitute a later replay."""
    data = {"workspace": workspace, "limit": LIMIT, "fingerprint": None}
    if project and len(project) <= LIMIT:
        data["fingerprint"] = sha256(project).hexdigest()
        if request == data["fingerprint"]:
            data["snapshot"] = project.decode("utf-8")
    elif project:
        data["notice"] = "This project exceeds 12 MiB. Save an offline project instead."
    elif workspace == "Transaction log":
        data["notice"] = "Run the analysis with your current inputs to save a copy."
    elif workspace == "Brokerage statement":
        data["notice"] = "Match the statement’s closing cash and shares to save a copy."
    else:
        data["notice"] = "Run an analysis or open a statement to save a copy."
    return data


def handle_event(state, restore):
    """Handle one transient browser event before creating any workspace widgets."""
    event = state.get(KEY, {}).get("event")
    if not isinstance(event, dict) or not state.get("library_session") or event.get("session") != state["library_session"]:
        return
    if event.get("action") == "signout":
        # Clear both workspaces, including retained uploads, comparisons and previews.
        state.clear()
        state["workspace"] = "Home"
    elif event.get("action") == "open":
        source = event.get("snapshot")
        if isinstance(source, str) and 0 < len(source) <= LIMIT:
            try:
                raw = source.encode("utf-8")
            except UnicodeError:
                raw = None
            if raw and len(raw) <= LIMIT:
                restore("cloud portfolio", raw, snapshot_only=True)
                state["library_result"] = "invalid" if "project_error" in state else "opened"
                return
        state["library_result"] = "invalid"
    elif event.get("action") == "save":
        state["library_request"] = event.get("fingerprint")


def portfolio_library(workspace, project, restore):
    state = st.session_state
    data = snapshot_data(workspace, project, state.pop("library_request", None))
    data["session"] = state.setdefault("library_session", token_hex(16))
    data["result"] = state.pop("library_result", None)
    _library(data=data, key=KEY, on_event_change=lambda: handle_event(st.session_state, restore))
