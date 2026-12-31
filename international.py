"""Currency comparisons on one trading history. No extra trades, network calls or price adjustments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from currencies import FX_TICKERS, SUPPORTED, exchange_factor, fx_legs, rate_table
from transactions import PortfolioError, csv_rows, money, parse_date


def read_fx_history(data):
    """Optional statement reporting rates, kept separate from booked trade and close FX."""
    rows = []
    seen = set()
    for line, row in csv_rows(data, ["Date", "Ticker", "Rate"]):
        try:
            key = parse_date(row["Date"]), row["Ticker"].upper()
            value = money(row["Rate"], "Rate")
            if key[1] not in FX_TICKERS.values() or value <= 0:
                raise PortfolioError("Use a positive rate with TRY=X, EUR=X or CHF=X in units per USD.")
            if key in seen:
                raise PortfolioError("Supply only one rate per date and ticker.")
            seen.add(key)
            rows.append((*key, value))
        except PortfolioError as exc:
            raise PortfolioError(f"FX history line {line} — {exc}") from exc
    if not rows:
        raise PortfolioError("Add observations to the FX history.")
    return pd.DataFrame(rows, columns=["Date", "Ticker", "Rate"]).pivot(index="Date", columns="Ticker", values="Rate")


def converted_index(curve, balances, factor):
    """Translate each funded day's return before chaining it, including through withdrawals.

    The existing curve already accounts for the exact order of same-day flows.
    Converting both sides of each flow at the day's rate leaves fund units
    unchanged. Only intervals with money invested earn an FX return.
    """
    currency_growth = factor.div(factor.shift()).where(balances.shift().gt(0), 1.)
    return curve * currency_growth.cumprod()


@dataclass
class CurrencyReport:
    summary: pd.DataFrame
    daily: pd.DataFrame
    audit: pd.DataFrame
    missing: dict


def compare_histories(views, source, prices):
    """Translate the selected window in all supported currencies with opening coverage."""
    original = next(iter(views.values()))
    log = hasattr(original, "ledger")
    dates = original.ledger.index if log else original.daily.index
    prices = pd.DataFrame(index=dates) if prices is None else prices.copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices = prices.sort_index().loc[:dates[-1]]
    rates = rate_table(prices, dates)
    daily = pd.DataFrame(index=dates)
    audit = []
    for code, ticker in FX_TICKERS.items():
        if ticker not in prices:
            continue
        observed = prices[ticker].dropna()
        if observed.empty:
            continue
        when = observed.index.to_series().reindex(dates, method="ffill")
        daily[ticker] = rates[code]
        daily[code + " rate date"] = when.dt.strftime("%Y-%m-%d")
        audit.append({"Pair": "USD/" + code, "Ticker": ticker, "Last rate": rates[code].iloc[-1],
                      "Last observation": observed.index[-1].date(),
                      "Carried sessions": int((when.notna() & when.lt(dates.to_series())).sum()),
                      "Age at end (days)": (dates[-1] - observed.index[-1]).days})

    missing, rows = {}, []
    for code in SUPPORTED:
        legs = fx_legs(source, code)
        gaps = [FX_TICKERS[c] for c in FX_TICKERS if c in legs and
                (rates[c].isna().any() or not np.isfinite(rates[c]).all() or rates[c].le(0).any())]
        if gaps:
            missing[code] = ", ".join(gaps)
            continue
        factor = pd.Series(exchange_factor(source, code, rates), index=dates)
        row = {"Currency": code}
        for name, view in views.items():
            if log:
                balances, curve = view.account.Balance, view.ledger.Portfolio
            else:
                balances, curve = view.daily.Balance, view.daily["Performance per 100"]
            converted = balances * factor
            index = converted_index(curve, balances, factor)
            daily[f"{code} {name} balance"] = converted
            daily[f"{code} {name} per 100"] = index
            if view is original:
                row["Ending balance"] = converted.iloc[-1]
                row["Return (%)"] = index.iloc[-1] - 100
                if log:
                    benchmark = view.ledger.Benchmark * (factor / factor.iloc[0])
                    row["Benchmark (%)"] = benchmark.iloc[-1] - 100
                    daily[f"{code} benchmark per 100"] = benchmark
            else:
                row["What-if balance"] = converted.iloc[-1]
                row["What-if (%)"] = index.iloc[-1] - 100
        rows.append(row)
    return CurrencyReport(pd.DataFrame(rows).set_index("Currency"), daily, pd.DataFrame(audit), missing)
