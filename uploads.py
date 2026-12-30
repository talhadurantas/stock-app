"""Keep one upload per input in this Streamlit session across workspace switches."""

from io import BytesIO

import streamlit as st


def forget_upload(key):
    st.session_state.pop("retained_" + key, None)


def attach_upload(key, name, content, *, last_session=None, synthetic=False):
    """A restored attachment behaves like a file retained across workspace switches."""
    file = BytesIO(content)
    file.name = name
    file.last_session = last_session
    file.synthetic = synthetic
    st.session_state["retained_" + key] = file


def session_upload(label, key, *, kind="csv", help=None):
    # File uploaders cannot be seeded when remounted. Clear the fallback on
    # explicit removal or replacement, but keep it when the widget is hidden.
    upload = st.file_uploader(label, type=kind, key=key, help=help,
                              on_change=forget_upload, args=(key,))
    slot = "retained_" + key
    if upload is not None:
        st.session_state[slot] = upload
    elif slot in st.session_state:
        st.caption(f"Using {st.session_state[slot].name} from this session.")
        st.button(f"Remove {label}", key="remove_" + key, on_click=forget_upload, args=(key,))
    return st.session_state.get(slot)
