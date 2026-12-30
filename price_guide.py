"""Build an offline worksheet from confirmed fills and observed, unadjusted closes."""

import csv
import io
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

import pandas as pd

from currencies import EXCHANGES
from sessions import exchange_closes, venue
from statements import CLOSE_COLUMNS, read_close_data
from transactions import PortfolioError, csv_rows, parse_date, symbol


EMPTY_CLOSES = b"Date,Ticker,Close,Currency,FX\n"


@dataclass
class PricePlan:
    account: str
    end: pd.Timestamp
    currencies: dict
    first: dict
    required: set
    ending: set
    supplied: dict

    @property
    def missing(self):
        return self.required - self.supplied.keys()

    def gaps(self):
        return sorted((self.required | self.ending) - self.supplied.keys())

    def blank(self, day, ticker):
        currency = self.currencies[ticker]
        return {"Date": day.date().isoformat(), "Ticker": ticker, "Close": None,
                "Currency": currency, "FX": 1.0 if currency == self.account else None}

    def entry_table(self):
        rows = [dict(self.blank(*pair), Need="Required" if pair in self.required else "Optional") for pair in self.gaps()]
        frame = pd.DataFrame(rows, columns=[*CLOSE_COLUMNS, "Need"])
        return frame.astype({"Close": float, "FX": float})

    def worksheet(self, daily=False):
        slots = self.required | self.ending | self.supplied.keys()
        if daily:
            # Beyond a full exit, prices are still useful for hold-instead comparisons.
            for ticker, start in self.first.items():
                market = venue(ticker)
                if market not in EXCHANGES:
                    continue
                if self.end.year - start.year > 100:
                    raise PortfolioError("Choose a shorter period to build a daily worksheet.")
                dates = exchange_closes(market, start.year, self.end.year).loc[start:self.end].index
                slots.update((day, ticker) for day in dates)
                if len(slots) > 200_000:
                    raise PortfolioError("Use the smaller worksheet or upload your own daily history.")
        return close_csv(self.supplied.get(k) or self.blank(*k) for k in sorted(slots))

    def complete(self, edited, fills):
        # Trust only the two editable values. Bind each one to its original slot.
        gaps = self.gaps()
        if len(edited) != len(gaps):
            raise PortfolioError("The price list changed. Review the missing dates again.")
        rows = self.supplied.copy()
        for pair, (_, entry) in zip(gaps, edited.iterrows(), strict=True):
            row = self.blank(*pair)
            if (entry["Date"], entry["Ticker"], entry["Currency"]) != (row["Date"], row["Ticker"], row["Currency"]):
                raise PortfolioError("The price rows changed. Review the worksheet again.")
            if (pd.isna(entry["Close"]) and pair not in self.required
                    and (pd.isna(entry["FX"]) or row["Currency"] == self.account)):
                continue
            fx = entry["FX"]
            if pd.isna(entry["Close"]) or pd.isna(fx) or not 0 < entry["Close"] < float("inf") or not 0 < fx < float("inf"):
                raise PortfolioError(f"Enter a positive close and FX for {pair[1]} on {row['Date']}.")
            if row["Currency"] == self.account and fx != 1:
                raise PortfolioError(f"Use FX 1 for {pair[1]} in the account currency.")
            rows[pair] = dict(row, Close=entry["Close"], FX=fx)
        result = close_csv(rows[k] for k in sorted(rows))
        read_close_data(result, fills, self.account)
        return result


def close_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CLOSE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def plan_prices(fills, account, end, supplied=None):
    """Mirror the replay's post-trade close rule, including splits and full exits."""
    if end < fills[0].day:
        raise PortfolioError("The balance date precedes the first activity.")
    existing = {}
    if supplied is not None:
        read_close_data(supplied, fills, account)
        for _, row in csv_rows(supplied, CLOSE_COLUMNS):
            ticker = symbol(row["Ticker"])
            day = parse_date(row["Date"])
            existing[day, ticker] = dict(row, Date=day.date().isoformat(), Ticker=ticker)
    first, currencies, required = {}, {}, set()
    positions = defaultdict(float)
    for day, events in groupby(fills, key=lambda f: f.day):
        if day > end:
            break
        traded = set()
        for fill in events:
            ticker = fill.ticker
            if fill.action in ("Buy", "Sell"):
                if currencies.setdefault(ticker, fill.currency) != fill.currency:
                    raise PortfolioError(f"Inconsistent fill currency for {ticker}.")
                first.setdefault(ticker, day)
                positions[ticker] += fill.quantity if fill.action == "Buy" else -fill.quantity
            elif fill.action == "Split" and positions.get(ticker):
                positions[ticker] *= fill.quantity
            else:
                continue
            if positions[ticker] < -1e-10:
                raise PortfolioError(f"Activity line {fill.line} sells more {ticker} than held. Check your opening history.")
            if abs(positions[ticker]) < 1e-10:
                positions[ticker] = 0
            traded.add(ticker)
        required.update((day, t) for t in traded if positions[t])
    ending = {(end, t) for t, q in positions.items() if q}
    # Only re-export tickers from the validated activity and dates in the replay.
    existing = {k: row for k, row in existing.items() if k[1] in currencies and fills[0].day <= k[0] <= end}
    return PricePlan(account, end, currencies, first, required, ending, existing)
