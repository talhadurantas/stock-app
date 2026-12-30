"""Replay recorded fills against unadjusted marks and independently supplied balances."""

from dataclasses import dataclass, field, replace
from math import fsum, isclose, isfinite

import pandas as pd

from attribution import Attribution, StatementEffects
from cashflows import AccountReturn, account_return
from currencies import SUPPORTED
from income import Payment, settle_income
from transactions import PortfolioError, csv_rows, parse_date, symbol


FILL_COLUMNS = "Timestamp Action Ticker Quantity Price Currency FX Fee Amount".split()
CLOSE_COLUMNS = "Date Ticker Close Currency FX".split()
BALANCE_COLUMNS = "Date Type Ticker Expected".split()
ACTIONS = {"Buy", "Sell", "Deposit", "Withdrawal", "Fee", "Dividend", "Interest", "Split"}


def number(row, field, *, positive=False):
    try:
        value = float(row[field])
    except (ValueError, TypeError) as exc:
        raise PortfolioError(f"{field} needs a number.") from exc
    if not isfinite(value) or value < 0 or (positive and value == 0):
        raise PortfolioError(f"Check the value in {field}.")
    return value


def conversion(row, account):
    currency = row["Currency"].upper()
    fx = number(row, "FX", positive=True)
    if currency not in SUPPORTED or (currency == account and fx != 1):
        raise PortfolioError("Use USD, TRY, EUR or CHF and enter FX as account currency per quote currency "
                             "(1 for the same currency).")
    return currency, fx


@dataclass(frozen=True)
class Fill:
    line: int
    stamp: pd.Timestamp
    action: str
    ticker: str = ""
    quantity: float = 0
    price: float = 0
    currency: str = ""
    fx: float = 1
    fee: float = 0
    amount: float = 0
    ex_date: pd.Timestamp | None = None

    @property
    def day(self):
        return self.stamp.tz_localize(None).normalize()


def read_fills(data, account):
    if account not in SUPPORTED:
        raise PortfolioError("Choose USD, TRY, EUR or CHF as the statement account currency.")
    fills = []
    for line, row in csv_rows(data, FILL_COLUMNS, optional=("ExDate",)):
        try:
            stamp = pd.Timestamp(row["Timestamp"])
            if pd.isna(stamp) or stamp.tz is None:
                raise PortfolioError("Include a UTC offset in the fill timestamp.")
            action = row["Action"].title()
            if action not in ACTIONS:
                raise PortfolioError("Unknown statement action.")
            fields = {}
            allowed = {"Timestamp", "Action"}
            if action in ("Buy", "Sell", "Split"):
                allowed.update(("Ticker", "Quantity"))
                fields["ticker"] = symbol(row["Ticker"])
                fields["quantity"] = number(row, "Quantity", positive=True)
                if not fields["ticker"]:
                    raise PortfolioError("Enter a ticker.")
            if action in ("Buy", "Sell"):
                allowed.update(("Price", "Currency", "FX", "Fee"))
                fields["currency"], fields["fx"] = conversion(row, account)
                fields["price"] = number(row, "Price", positive=True)
                fields["fee"] = number(row, "Fee") if row["Fee"] else 0.0
            elif action != "Split":
                allowed.add("Amount")
                fields["amount"] = number(row, "Amount", positive=True)
                if action == "Dividend":
                    allowed.update(("Ticker", "ExDate", "Quantity"))
                    fields["ticker"] = symbol(row["Ticker"])
                    if row["Quantity"]:
                        fields["quantity"] = number(row, "Quantity", positive=True)
                    if row.get("ExDate"):
                        ex_date = parse_date(row["ExDate"])
                        if ex_date > stamp.tz_convert("UTC").tz_localize(None).normalize():
                            raise PortfolioError("ExDate must be on or before the UTC payment date.")
                        fields["ex_date"] = ex_date
            unexpected = [k for k, v in row.items() if v and k not in allowed]
            if unexpected:
                raise PortfolioError(f"Leave {', '.join(unexpected)} blank for {action}.")
            fills.append(Fill(line, stamp.tz_convert("UTC"), action, **fields))
        except (ValueError, OverflowError) as exc:
            raise PortfolioError(f"Activity CSV line {line}: {exc}") from exc
    if not fills:
        raise PortfolioError("The statement activity CSV is empty.")
    return sorted(fills, key=lambda f: f.stamp)


def read_closes(data, fills, account):
    return read_close_data(data, fills, account)[0]


def read_close_data(data, fills, account):
    """Keep the observed FX for attribution alongside the converted closing marks."""
    quotes = {}
    rates = {}
    currencies = {}
    for fill in fills:
        if fill.currency and currencies.setdefault(fill.ticker, fill.currency) != fill.currency:
            raise PortfolioError(f"Inconsistent fill currency for {fill.ticker}.")
    for line, row in csv_rows(data, CLOSE_COLUMNS):
        try:
            key = parse_date(row["Date"]), symbol(row["Ticker"])
            day, ticker = key
            currency, fx = conversion(row, account)
            if not ticker or key in quotes:
                raise PortfolioError("Each date needs at most one close per ticker.")
            if currencies.setdefault(ticker, currency) != currency:
                raise PortfolioError(f"The quote currency for {ticker} changed.")
            quotes[key] = number(row, "Close", positive=True) * fx
            rates[key] = fx
        except PortfolioError as exc:
            raise PortfolioError(f"Closes CSV line {line}: {exc}") from exc
    frame = pd.DataFrame([(d, t, p) for (d, t), p in quotes.items()], columns=["Date", "Ticker", "Price"])
    return frame.pivot(index="Date", columns="Ticker", values="Price").sort_index(), rates


def split_adjusted_closes(closes, fills, dates, symbols):
    """Express observed prices in final share units. Split-day closes use the new quantity."""
    prices = closes.reindex(index=dates, columns=symbols).astype(float)
    for fill in fills:
        if fill.action == "Split" and fill.ticker in prices and dates[0] < fill.day <= dates[-1]:
            prices.loc[prices.index < fill.day, fill.ticker] /= fill.quantity
    return prices


def read_balances(data):
    dates, expected = set(), {}
    for line, row in csv_rows(data, BALANCE_COLUMNS):
        try:
            dates.add(parse_date(row["Date"]))
            kind, ticker = row["Type"].title(), symbol(row["Ticker"])
            if (kind == "Cash" and ticker) or (kind == "Holding" and not ticker) or kind not in ("Cash", "Holding"):
                raise PortfolioError("Use Cash with a blank ticker or Holding with a ticker.")
            if (kind, ticker) in expected:
                raise PortfolioError("This balance appears twice.")
            expected[kind, ticker] = number(row, "Expected")
        except PortfolioError as exc:
            raise PortfolioError(f"Balances CSV line {line}: {exc}") from exc
    if len(dates) != 1 or ("Cash", "") not in expected:
        raise PortfolioError("Supply closing cash and holdings for one statement date.")
    return dates.pop(), expected


@dataclass
class StatementResult:
    daily: pd.DataFrame
    holdings: dict
    cash: float
    last_close_dates: dict[str, pd.Timestamp]
    returns: AccountReturn
    positions: list[dict[str, float]] | None = None  # Account money, in daily index order.
    attribution: Attribution | None = None
    income: dict[int, Payment] = field(default_factory=dict)


def replay_statement(fills, closes, opening_cash, end, *, skipped=(), close_fx=None):
    return replay_timeline(statement_timeline(fills, closes, end), opening_cash, skipped=skipped,
                           capture_positions=True, effects=StatementEffects(close_fx) if close_fx is not None else None)


def statement_timeline(fills, closes, end):
    """Prepare the same dated fills and marks once for all single-trade replays."""
    start = fills[0].day
    if end < start:
        raise PortfolioError("The balance date precedes the first activity.")
    activities = {}
    for fill in fills:
        if fill.day <= end:
            activities.setdefault(fill.day, []).append(fill)
    quotes = {day: {t: price for t, price in zip(closes.columns, prices) if pd.notna(price)}
              for day, *prices in closes.loc[start:end].itertuples(name=None)}
    days = sorted(quotes.keys() | activities.keys() | {end})
    return [(day, activities.get(day, ()), quotes.get(day, {})) for day in days]


def replay_timeline(timeline, opening_cash, *, skipped=(), capture_positions=False, effects=None, recorded_income=None):
    # Ranking replays need only totals. Keep the sparse closing book for a visible path.
    positions = [] if capture_positions else None
    if not isfinite(opening_cash) or opening_cash < 0:
        raise PortfolioError("Opening cash must be finite and nonnegative.")
    skipped = set(skipped)
    income = settle_income(timeline, skipped, recorded_income)
    cash, fund_units, nav = float(opening_cash), opening_cash / 100, 100.0
    holdings, marks, close_dates, records = {}, {}, {}, []
    for day, activity, observed in timeline:
        if effects is not None:
            effects.begin(day)
        traded = set()
        flow = fees = 0.0
        credits = {"Dividend": 0., "Interest": 0., "Unclassified income": 0.}
        for fill in activity:
            if fill.line in skipped:
                if fill.action not in ("Buy", "Sell"):
                    raise PortfolioError("Only a purchase or sale can be skipped.")
                continue
            if fill.line in income:
                payment = income[fill.line]
                credits[payment.kind] += payment.amount
                fill = replace(fill, amount=payment.amount)
            if effects is not None:
                effects.activity(fill, holdings, marks, fund_units)
            ticker, amount, qty = fill.ticker, fill.amount, fill.quantity
            if fill.action in ("Deposit", "Withdrawal"):
                invested = fsum(q * marks[t] for t, q in holdings.items())
                if fund_units > 0:
                    nav = (cash + invested) / fund_units
                delta = amount if fill.action == "Deposit" else -amount
                if nav <= 0:
                    raise PortfolioError(f"Activity line {fill.line}: cannot unitize a cash flow at zero equity.")
                cash += delta
                flow += delta
            elif fill.action in ("Buy", "Sell"):
                change = qty if fill.action == "Buy" else -qty
                marks[ticker] = fill.price * fill.fx
                cash -= change * marks[ticker] + fill.fee
                fees += fill.fee
                holdings[ticker] = holdings.get(ticker, 0.0) + change
                traded.add(ticker)
            elif fill.action == "Split":
                if ticker in holdings:
                    holdings[ticker] *= qty
                    marks[ticker] /= qty
                    traded.add(ticker)
            elif fill.action in ("Dividend", "Interest"):
                cash += amount
            elif fill.action == "Fee":
                cash -= amount
                fees += amount
            else:
                raise PortfolioError(f"Activity line {fill.line} has an unsupported action.")
            if cash < -1e-8 or (ticker and holdings.get(ticker, 0) < -1e-10):
                raise PortfolioError(f"Activity line {fill.line} ({fill.action} {ticker}): insufficient cash or shares.")
            if cash < 1e-9:
                cash = 0.0
            if fill.action in ("Deposit", "Withdrawal"):
                # Reissue units at the pre-flow NAV. An empty account must have exactly
                # zero units so a rounding residue cannot turn a withdrawal into a loss.
                fund_units = (cash + invested) / nav
            if ticker in holdings and abs(holdings[ticker]) < 1e-10:
                del holdings[ticker]
        missing = traded.intersection(holdings).difference(observed)
        if missing:
            raise PortfolioError(f"Missing unadjusted close for {', '.join(sorted(missing))} on {day.date()}.")
        if effects is not None:
            effects.close(holdings, marks, observed, fund_units)
        marks.update(observed)
        close_dates.update(dict.fromkeys(observed, day))
        carried = ", ".join(f"{ticker} ({close_dates[ticker].date()})"
                            for ticker in sorted(holdings.keys() - observed.keys()))
        balance = cash + fsum(q * marks[t] for t, q in holdings.items())
        if fund_units > 0:
            nav = balance / fund_units
        if positions is not None:
            positions.append({t: q * marks[t] for t, q in holdings.items()})
        records.append((day, balance, cash, flow, fees, nav, carried,
                        credits["Dividend"], credits["Interest"], credits["Unclassified income"]))
    daily = pd.DataFrame(records, columns=[
        "Date", "Balance", "Cash", "External flow", "Fees", "Performance per 100", "Carried closes",
        "Dividends", "Interest", "Unclassified income",
    ]).set_index("Date")
    returns = account_return(daily.index[0], opening_cash, daily["External flow"].items(), daily.index[-1],
                             daily.Balance.iloc[-1], daily.Fees.sum())
    attribution = effects.report(daily, opening_cash) if effects is not None else None
    return StatementResult(daily, holdings, cash, {t: close_dates[t] for t in holdings}, returns, positions,
                           attribution, income)


def reconcile(result, expected):
    actual = {("Cash", ""): result.cash, **{("Holding", t): q for t, q in result.holdings.items()}}
    rows = []
    for kind, ticker in sorted(expected.keys() | actual.keys()):
        reported, replayed = expected.get((kind, ticker), 0.0), actual.get((kind, ticker), 0.0)
        tolerance = 0.005000001 if kind == "Cash" else 1e-8
        rows.append((kind, ticker, reported, replayed, replayed - reported,
                     isclose(replayed, reported, abs_tol=tolerance, rel_tol=0)))
    return pd.DataFrame(rows, columns=["Type", "Ticker", "Statement", "Replay", "Difference", "Match"])
