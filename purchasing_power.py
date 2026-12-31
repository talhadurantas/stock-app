"""Retrospective monthly purchasing power. No deflator participates in trading or attribution."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from economic_data import COLUMNS, GOLD


GRAMS_PER_TROY_OUNCE = 31.1034768


@dataclass
class PurchasingPower:
    monthly: dict[str, pd.DataFrame]
    unavailable: dict[str, str]
    first: pd.Period
    cutoff: pd.Period

    def summary(self):
        rows = []
        for code, frame in self.monthly.items():
            last = frame.iloc[-1]
            row = {"Measure": code, "Through": str(frame.index[-1]),
                   "Nominal (%)": last["Nominal per 100"] - 100,
                   "Price change (%)": (last["Price factor"] - 1) * 100,
                   "Adjusted (%)": last["Adjusted per 100"] - 100}
            for name in ("What-if", "Benchmark"):
                if name + " adjusted per 100" in last:
                    row[name + " (%)"] = last[name + " adjusted per 100"] - 100
            rows.append(row)
        return pd.DataFrame(rows)


def _funded_prices(prices, balances):
    """Measure the price change only while capital is invested, using monthly prices.

    A missing intermediate level is harmless within a continuously funded
    stretch. Missing levels at a funding boundary cannot be interpolated.
    """
    active = balances.to_numpy() > 0
    levels = prices.to_numpy(dtype=float)
    if active[:-1].all():
        return prices / levels[0]
    growth = np.ones(len(prices))
    carried = 1.
    opening = levels[0]
    for i in range(1, len(prices)):
        if active[i - 1]:
            growth[i] = carried * levels[i] / opening
            if not active[i]:
                carried = growth[i]
        else:
            growth[i] = carried
            opening = levels[i]
    return pd.Series(growth, index=prices.index)


def purchasing_power(currencies, names, source, levels, *, end=None):
    """Compare on the same dates and in the same units as each nominal history.

    The price for a month describes that entire month retrospectively. Keep
    only closed calendar months and show their last actual portfolio mark.
    """
    daily = currencies.daily
    dates = daily.index
    periods = dates.to_period("M")
    first = periods[0]
    through = pd.Timestamp(end) if end is not None else dates[-1]
    cutoff = through.to_period("M") - int(not through.is_month_end)
    report = PurchasingPower({}, {}, first, cutoff)
    if cutoff <= first:
        return report

    # Use actual rows, never groupby.last() which can borrow an earlier non-null cell.
    last = np.flatnonzero((periods <= cutoff) & ~periods.duplicated(keep="last"))
    for measure in COLUMNS:
        code = "USD" if measure == GOLD else measure
        if code in currencies.missing:
            report.unavailable[measure] = "Needs FX history for " + currencies.missing[code]
            continue
        if measure not in levels or pd.isna(levels[measure].get(first)):
            report.unavailable[measure] = f"No starting level for {first}"
            continue
        prices = levels[measure].reindex(periods)
        valid = last[(periods[last] > first) & prices.iloc[last].notna().to_numpy()]
        if not len(valid):
            report.unavailable[measure] = "Needs a later observed month with a portfolio valuation"
            continue
        chosen = last[last <= valid[-1]]
        selected = daily.iloc[chosen]
        frame = pd.DataFrame(index=periods[chosen].rename("Month"))
        frame["Valuation date"] = selected.index.strftime("%Y-%m-%d")
        frame["Nominal currency"] = code
        frame["Price level"] = prices.iloc[chosen].to_numpy()
        frame["Price factor"] = frame["Price level"] / prices.iloc[0]
        frame["Report per 100"] = selected[f"{source} {names[0]} per 100"].to_numpy()
        for i, name in enumerate(names):
            balance = daily[f"{code} {name} balance"]
            cost = _funded_prices(prices, balance).iloc[chosen].to_numpy()
            nominal = selected[f"{code} {name} per 100"].to_numpy()
            amount = balance.iloc[chosen].to_numpy()
            converted = (amount * GRAMS_PER_TROY_OUNCE / frame["Price level"] if measure == GOLD
                         else amount / frame["Price factor"])
            if i == 0:
                frame["Nominal balance"] = amount
                frame["Nominal per 100"] = nominal
                frame["FX factor"] = nominal / frame["Report per 100"]
                frame["Funded price factor"] = cost
                frame["Adjusted per 100"] = nominal / cost
                frame["Grams" if measure == GOLD else "Balance at base prices"] = converted
            else:
                frame["What-if nominal per 100"] = nominal
                frame["What-if adjusted per 100"] = nominal / cost
                frame["What-if grams" if measure == GOLD else "What-if balance at base prices"] = converted
        benchmark = f"{code} benchmark per 100"
        if benchmark in daily:
            frame["Benchmark nominal per 100"] = selected[benchmark].to_numpy()
            frame["Benchmark adjusted per 100"] = frame["Benchmark nominal per 100"] / frame["Price factor"]
        if not np.isfinite(frame["Adjusted per 100"].iloc[-1]):
            report.unavailable[measure] = "Missing price at a withdrawal or new funding date"
            continue
        report.monthly[measure] = frame
    return report
