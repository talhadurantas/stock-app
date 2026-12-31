"""Portable, data-only JSON projects. Reopen using local inputs, never a network fallback."""

import json
from dataclasses import dataclass

import pandas as pd

from economic_data import validate_snapshot
from international import read_fx_history
from market_data import read_price_history
from projects import ADJUSTED, FORMAT, UNADJUSTED, VERSION, check_basis, read_project, save_project
from statements import read_balances, read_closes, read_fills, replay_statement
from transactions import PortfolioError, parse_log, symbol


OFFLINE = "portfolio-visualizer-offline"
CHARTS = ("markers", "shade", "rolling_benchmark", "log_chart")
PRIVACY = "This file contains readable financial data. Keep it private."


@dataclass
class LogProject:
    price_basis = ADJUSTED
    original: pd.DataFrame
    scenario: pd.DataFrame | None
    settings: dict
    prices: bytes | None = None
    charts: dict | None = None
    last_session: pd.Timestamp | None = None
    synthetic: bool = False
    power: dict | None = None


@dataclass
class StatementProject:
    price_basis = UNADJUSTED
    account: str
    opening: float
    files: dict
    skipped: list
    end: pd.Timestamp
    synthetic: bool
    power: dict | None = None


def encode(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def save_log_snapshot(original, scenario, settings, charts, result, *, synthetic=False, power=None):
    # Retain native closes rather than converted position values, so edits and
    # skipped trades still replay using the same market observations.
    prices = result.source_prices.copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices = prices.sort_index().loc[:result.returns.end]
    prices = prices.rename_axis(index="Date", columns="Ticker").stack().dropna()
    text = prices.rename("Adjusted close").to_csv(date_format="%Y-%m-%d")
    return encode({"format": OFFLINE, "version": VERSION, "workspace": "log", "price_basis": ADJUSTED,
                   **({"purchasing_power": power} if power else {}),
                   "comparison": json.loads(save_project(original, scenario, settings)),
                   "charts": {k: charts[k] for k in CHARTS}, "prices": text, "synthetic": synthetic,
                   "last_session": result.returns.end.date().isoformat()})


def save_statement_snapshot(account, opening, activity, prices, balances, skipped, synthetic, *, fx_history=None, power=None):
    return encode({"format": OFFLINE, "version": VERSION, "workspace": "statement", "price_basis": UNADJUSTED,
                   **({"purchasing_power": power} if power else {}),
                   **({"fx.csv": fx_history.decode("utf-8-sig")} if fx_history else {}),
                   "account": account, "opening": opening, "skipped": skipped, "synthetic": synthetic,
                   "fills.csv": activity.decode("utf-8-sig"), "closes.csv": prices.decode("utf-8-sig"),
                   "balances.csv": balances.decode("utf-8-sig")})


def _statement(payload):
    files = {key: payload[key].encode() for key in ("fills.csv", "closes.csv", "balances.csv")}
    if "fx.csv" in payload:
        files["fx.csv"] = payload["fx.csv"].encode()
        read_fx_history(files["fx.csv"])
    account, opening = payload["account"], payload["opening"]
    skipped, synthetic = payload["skipped"], payload["synthetic"]
    if type(opening) not in (int, float) or type(synthetic) is not bool:
        raise PortfolioError("Invalid opening cash or example flag in the statement project.")
    fills = read_fills(files["fills.csv"], account)
    closes = read_closes(files["closes.csv"], fills, account)
    end, _ = read_balances(files["balances.csv"])
    allowed = {f.line for f in fills if f.day <= end and f.action in ("Buy", "Sell")}
    if (not isinstance(skipped, list) or any(type(n) is not int or n not in allowed for n in skipped)
            or len(set(skipped)) != len(skipped)):
        raise PortfolioError("The project skips an unknown, repeated or non-trade line.")
    replay_statement(fills, closes, opening, end)
    return StatementProject(account, float(opening), files, skipped, end, synthetic,
                            validate_snapshot(payload.get("purchasing_power")))


def open_project(content, *, snapshot_only=False):
    """Validate every attachment before replacing the user's current workspace."""
    try:
        obj = json.loads(content.decode("utf-8-sig"))
        if not isinstance(obj, dict):
            raise PortfolioError("Select a saved Portfolio Visualizer project.")
        if not snapshot_only and obj.get("format") == FORMAT:
            return LogProject(*read_project(content))
        if obj.get("format") != OFFLINE:
            raise PortfolioError("Unsupported offline project format.")
        if obj["workspace"] == "statement":
            check_basis(obj, UNADJUSTED)
            return _statement(obj)
        if obj["workspace"] != "log":
            raise PortfolioError("Unknown project workspace.")
        check_basis(obj, ADJUSTED)
        original, scenario, settings = read_project(encode(obj["comparison"]))
        parse_log(original)
        charts = {k: obj["charts"][k] for k in CHARTS}
        if not all(type(value) is bool for value in charts.values()):
            raise PortfolioError("Invalid chart settings.")
        prices = obj["prices"].encode()
        history = read_price_history(prices)
        if symbol(settings["benchmark"]) not in history:
            raise PortfolioError("The offline project has no prices for its benchmark.")
        last = pd.Timestamp(obj["last_session"])
        if (pd.isna(last) or last.tz is not None or last != last.normalize()
                or not settings["start_date"] <= last.date() <= settings["end_date"]
                or history.index.max() > last):
            raise PortfolioError("The snapshot does not match the saved dates.")
        settings["price_source"] = "Adjusted-close CSV"
        synthetic = obj.get("synthetic", False)
        if type(synthetic) is not bool:
            raise PortfolioError("Invalid price history example flag.")
        return LogProject(original, scenario, settings, prices, charts, last, synthetic,
                          validate_snapshot(obj.get("purchasing_power")))
    except PortfolioError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
        raise PortfolioError("Could not open this project. Use a JSON file saved by this app.") from exc
