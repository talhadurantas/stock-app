"""Run the real Streamlit UI with deterministic quotes in browser tests."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st

import accounts
from merhaba import main


def sample_prices(tickers, *, start, end, **kwargs):
    dates = pd.bdate_range(start, end, inclusive="left")
    steps = np.arange(len(dates), dtype=float)
    quotes = {ticker: 100 + steps * (i + 1) / 100 for i, ticker in enumerate(tickers)}
    return pd.concat({"Close": pd.DataFrame(quotes, index=dates)}, axis=1)


with patch("market_data.yf.download", side_effect=sample_prices):
    if st.query_params.get("storage") == "test":
        st.caption("Fictional storage for browser tests")
        storage = Path(__file__).with_name("sample_storage.js").read_text(encoding="utf-8")
        library = accounts.component("fixture_portfolios", storage)
        with patch.object(accounts, "_library", library):
            main()
    else:
        main()
