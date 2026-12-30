"""Resolve quote units separately from trading venues. All FX legs are units per USD."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from transactions import MissingQuotes, PortfolioError, symbol


NATIVE = "As quoted"
FX_TICKERS = {"TRY": "TRY=X", "EUR": "EUR=X", "CHF": "CHF=X"}
FX_TICKER = FX_TICKERS["TRY"]  # Existing USD/TRY histories use this name.
SUPPORTED = ("USD", *FX_TICKERS)
CASH_MARKETS = {"USD": "XNYS", "TRY": "XIST", "EUR": "XETR", "CHF": "XSWX"}

# Default quote currency, calendar and display name. An explicit currency
# declaration can change a listing's units without changing its session clock.
LISTINGS = {
    "": ("USD", "XNYS", "New York"),
    "IS": ("TRY", "XIST", "Istanbul"),
    "SW": ("CHF", "XSWX", "SIX Swiss Exchange"),
    "DE": ("EUR", "XETR", "Xetra"),
    "F": ("EUR", "XFRA", "Frankfurt"),
    "PA": ("EUR", "XPAR", "Paris"),
    "AS": ("EUR", "XAMS", "Amsterdam"),
    "BR": ("EUR", "XBRU", "Brussels"),
    "MI": ("EUR", "XMIL", "Milan"),
    "MC": ("EUR", "XMAD", "Madrid"),
    "LS": ("EUR", "XLIS", "Lisbon"),
    "HE": ("EUR", "XHEL", "Helsinki"),
    "VI": ("EUR", "XWBO", "Vienna"),
}
EXCHANGES = {code: label for _, code, label in LISTINGS.values()}


def listing(ticker):
    if ticker.endswith("=X"):
        return None
    return LISTINGS.get(ticker.rsplit(".", 1)[1] if "." in ticker else "")


def fx_legs(source, target):
    """Only distinct, non-USD legs are needed, even for a domestic EUR or CHF replay."""
    if source == target:
        return set()
    return {code for code in (source, target) if code != "USD"}


@dataclass(frozen=True)
class Currencies:
    account: str = "USD"
    report: str = "USD"
    overrides: tuple = ()

    def quote(self, ticker):
        if self.account == NATIVE:
            return NATIVE
        override = dict(self.overrides).get(ticker)
        if override:
            return override
        if ticker in FX_TICKERS.values():
            return ticker.split("=")[0]
        market = listing(ticker)
        if market is None:
            raise PortfolioError(f"Check the quote unit for {ticker}. Declare USD, TRY, EUR or CHF only if the "
                                 "price is in that currency. Pence and GBP quotes are unsupported.")
        return market[0]

    def fx_tickers(self, tickers):
        legs = fx_legs(self.account, self.report)
        for ticker in tickers:
            legs.update(fx_legs(self.quote(ticker), self.account))
        return {FX_TICKERS[leg] for leg in legs}

    def needs_fx(self, tickers):
        return bool(self.fx_tickers(tickers))


def currency_settings(account, report, overrides=""):
    if account == NATIVE:
        return Currencies(NATIVE, NATIVE)
    if account not in SUPPORTED or report not in SUPPORTED:
        raise PortfolioError("Choose USD, TRY, EUR or CHF for both account and report.")
    known = {}
    for entry in overrides.split(",") if overrides.strip() else ():
        ticker, sep, currency = entry.strip().rpartition("=")
        ticker, currency = symbol(ticker), currency.strip().upper()
        if not sep or not ticker or currency not in SUPPORTED or ticker in known:
            raise PortfolioError("Use one supported currency per symbol, such as ABC=TRY, XYZ.SW=EUR.")
        known[ticker] = currency
    return Currencies(account, report, tuple(sorted(known.items())))


def rate_table(prices, calendar):
    """Carry each leg from its own observation date. Never fill an earlier day from a later rate."""
    source = prices.reindex(columns=list(FX_TICKERS.values())).sort_index()
    source.columns = list(FX_TICKERS)
    rates = source.ffill().reindex(calendar, method="ffill")
    rates["USD"] = 1.
    return rates


def exchange_factor(source, target, rates):
    if source == target:
        return 1.0
    return rates[target] / rates[source]


def require_rates(rates, day, legs):
    missing = [c for c in FX_TICKERS if c in legs and pd.isna(rates.at[day, c])]
    if missing:
        pairs = ", ".join("USD/" + c for c in missing)
        raise MissingQuotes(tuple(FX_TICKERS[c] for c in missing), f"No {pairs} rate on or before {day.date()}.")


def valuation_prices(prices, tickers, bench, calendar, currencies):
    """Carry native holding marks and FX independently. Orders require native execution quotes."""
    source = prices.reindex(columns=tickers)
    raw = source.reindex(calendar).copy()
    marks = source.ffill().reindex(calendar, method="ffill").copy()
    rates = rate_table(prices, calendar)
    account, report = currencies.account, currencies.report
    benchmark_quote = currencies.quote(bench)
    require_rates(rates, calendar[0], fx_legs(account, report) | fx_legs(benchmark_quote, report))
    for ticker in tickers:
        factor = exchange_factor(currencies.quote(ticker), account, rates)
        raw[ticker] *= factor
        marks[ticker] *= factor
    report_fx = pd.Series(exchange_factor(account, report, rates), index=calendar)
    benchmark = prices[bench].ffill().reindex(calendar, method="ffill") * exchange_factor(benchmark_quote, report, rates)
    if not np.isfinite(report_fx).all() or not np.isfinite(benchmark).all():
        raise PortfolioError("Check FX and benchmark quotes for invalid conversion values.")
    return raw, marks, report_fx, benchmark, rates
