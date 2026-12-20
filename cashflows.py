"""Money-weighted performance since funding, in the account's reporting currency."""

from collections import defaultdict
from dataclasses import dataclass
from math import expm1, fsum, isfinite, nan

import numpy as np
import pandas as pd


def xirr(payments):
    """Annual rate for dated investor cash flows. Return NaN without a verifiable unique rate."""
    grouped = defaultdict(list)
    for date, amount in payments:
        if not isfinite(amount) or pd.isna(date):
            return nan
        grouped[pd.Timestamp(date).date()].append(float(amount))
    flows = [(day, fsum(grouped[day])) for day in sorted(grouped)]
    flows = [(day, value) for day, value in flows if value]
    if len(flows) < 2 or (flows[0][1] > 0) == (flows[-1][1] > 0):
        return nan

    # In log(1 + rate), the discount factors are exponentials. Shift to the
    # endpoint with the largest exponent so all weights stay at or below one.
    years = np.array([(day - flows[0][0]).days / 365 for day, _ in flows])
    amounts = np.array([value for _, value in flows])
    amounts /= np.abs(amounts).max()
    if amounts[0] > 0:
        amounts *= -1

    def discounted(log_rate):
        origin = years[-1] if log_rate < 0 else 0.0
        return amounts * np.exp(-log_rate * (years - origin))

    # Stay above -100% and allow enough headroom to format the result in percent.
    lo, hi = -36.7, 700.0
    if fsum(discounted(lo)) < 0 or fsum(discounted(hi)) > 0:
        return nan
    for _ in range(90):
        mid = (lo + hi) / 2
        if fsum(discounted(mid)) > 0:
            lo = mid
        else:
            hi = mid
    values = discounted((lo + hi) / 2)
    scale = fsum(abs(values))
    # If discounted payouts never exceed investments before the final payment,
    # increasing the rate strictly lowers NPV through zero (summation by parts).
    # Otherwise alternating inflows and outflows may admit competing solutions.
    if not scale or abs(fsum(values)) > 1e-10 * scale or np.cumsum(values)[:-1].max() > 1e-12 * scale:
        return nan
    rate = expm1((lo + hi) / 2)
    return 0.0 if abs(rate) < 1e-12 else rate


@dataclass(frozen=True)
class AccountReturn:
    balance: float
    contributed: float
    fees: float
    xirr: float
    start: pd.Timestamp
    end: pd.Timestamp


def account_return(start, opening, external, end, balance, fees):
    """Deposits enter the account, so they leave the investor. Fees are already in equity."""
    payments = [(start, -opening)]
    payments.extend((day, -flow) for day, flow in external if flow)
    contributed = -fsum(value for _, value in payments)
    rate = xirr([*payments, (end, balance)])
    return AccountReturn(balance, contributed, fees, rate, start, end)
