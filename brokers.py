"""Normalize execution exports for the statement replay. Never infer prices or FX."""

import csv
import io
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import pandas as pd

from statements import FILL_COLUMNS, read_fills
from transactions import PortfolioError, symbol


GENERIC = "English or Turkish CSV"
IBKR = "Interactive Brokers Flex · stocks"
ZONES = ("Europe/Istanbul", "America/New_York", "UTC")
ALIASES = {
    "Timestamp": ("Date/Time", "Time", "Date", "İşlem Tarihi", "İşlem Zamanı", "Tarih Saat", "Tarih"),
    "Action": ("Buy/Sell", "Side", "Type", "İşlem", "İşlem Tipi", "İşlem Türü", "Al/Sat", "Yön"),
    "Ticker": ("Symbol", "Sembol", "Hisse", "Hisse Kodu", "Menkul Kıymet"),
    "Quantity": ("Qty", "Shares", "Adet", "Miktar", "Gerçekleşen Adet"),
    "Price": ("TradePrice", "Unit price", "Fiyat", "Birim Fiyat", "Ortalama Fiyat"),
    "Currency": ("CurrencyPrimary", "Para Birimi", "Döviz"),
    "FX": ("Kur", "Döviz Kuru", "Booked FX"),
    "Fee": ("Commission", "Fees", "Komisyon", "İşlem Ücreti", "Masraf"),
    "Amount": ("Tutar", "Nakit Tutar", "Cash Amount"),
    "ID": ("TradeID", "Execution ID", "İşlem No", "İşlem ID"),
}
FLEX = {"Timestamp": "DateTime", "Action": "BuySell", "Ticker": "Symbol", "Quantity": "Quantity",
        "Price": "TradePrice", "Currency": "CurrencyPrimary", "Fee": "IBCommission", "ID": "TradeID",
        "Asset": "AssetClass", "Fee currency": "IBCommissionCurrency", "Detail": "LevelOfDetail"}
ACTIONS = {
    "Buy": ("Alış", "Alım", "Al", "Market buy", "Limit buy"),
    "Sell": ("Satış", "Sat", "Market sell", "Limit sell"),
    "Deposit": ("Para Yatırma", "Yatırma"), "Withdrawal": ("Para Çekme", "Çekim", "Withdraw"),
    "Dividend": ("Temettü", "Faiz", "Interest"), "Fee": ("Komisyon", "Masraf", "Ücret"),
    "Split": ("Bölünme", "Hisse Bölünmesi"),
}


def normalized(text):
    text = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    return "".join(c for c in text if c.isalnum())


def broker_rows(data):
    try:
        text = data.decode("utf-8-sig")
        first = text.split("\n", 1)[0]
        delimiter = max((",", ";", "\t"), key=first.count)
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        headers = [h.strip() for h in next(reader, [])]
        names = [normalized(h) for h in headers]
        if len(names) < 2 or "" in names or len(names) != len(set(names)):
            raise PortfolioError("Use a single header row with distinct, nonempty column names.")
        rows = []
        for fields in reader:
            if not any(f.strip() for f in fields):
                continue
            if len(fields) != len(headers):
                raise PortfolioError(f"Broker line {reader.line_num} has the wrong number of fields.")
            rows.append((reader.line_num, dict(zip(headers, (f.strip() for f in fields)))))
    except (UnicodeError, csv.Error) as exc:
        raise PortfolioError("Use a UTF-8 file with comma, semicolon or tab separators.") from exc
    if not rows:
        raise PortfolioError("The broker file contains no activity.")
    return headers, rows


def column_mapping(headers, profile):
    names = {normalized(h): h for h in headers}
    if profile == IBKR:
        result = {key: names.get(normalized(label)) for key, label in FLEX.items()}
        result["Currency"] = result["Currency"] or names.get("currency")
        result["Asset"] = result["Asset"] or names.get("assetcategory")
        missing = [FLEX[key] for key, value in result.items() if not value]
        if missing:
            raise PortfolioError("Missing Flex execution columns — " + ", ".join(missing))
        return result
    result = {}
    for key, aliases in ALIASES.items():
        matches = {names[normalized(a)] for a in (key, *aliases) if normalized(a) in names}
        result[key] = matches.pop() if len(matches) == 1 else None
    return result


def decimal_value(value, comma=False):
    if comma:
        value = value.translate(str.maketrans(".,", ",."))
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", value):
        raise PortfolioError("Check for a missing number or incorrect decimal separator.")
    return Decimal(value.replace(",", ""))


def timestamp(text, zone):
    if re.fullmatch(r"\d{8}[;, ]\d{6}", text):
        text = datetime.strptime(text[:8] + text[9:], "%Y%m%d%H%M%S").isoformat()
    if re.match(r"^\d{2}[./]\d{2}[./]\d{4}", text):
        text = datetime.strptime(text[:10].replace("/", "."), "%d.%m.%Y").date().isoformat() + text[10:]
    if not re.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", text):
        raise PortfolioError("Supply a date and execution time, such as 2024-07-02 15:40:00.")
    stamp = pd.Timestamp(datetime.fromisoformat(text))
    if stamp.tz is None:
        stamp = stamp.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
    if pd.isna(stamp):
        raise PortfolioError("Use a valid, unambiguous time or include its UTC offset.")
    return stamp.tz_convert("UTC").isoformat()


def check_flex(row, values, account):
    if row["Asset"].upper() != "STK" or row["Detail"].upper() != "EXECUTION":
        raise PortfolioError("Use stock executions only. Remove orders, lots and totals.")
    if row["Action"].upper() not in ("BUY", "SELL") or values.get("transactiontype", "ExchTrade").lower() != "exchtrade":
        raise PortfolioError("Only regular BUY and SELL executions are supported.")
    if row["Fee currency"].upper() != account or row["Currency"].upper() != account:
        raise PortfolioError("Flex fills and commissions must use the account currency.")
    if decimal_value(values.get("taxes") or "0") or decimal_value(values.get("multiplier") or "1") != 1:
        raise PortfolioError("Separate taxes or non-unit multipliers require manual review.")
    if not row["Fee"]:
        raise PortfolioError("Enter the commission, including zero for a commission-free fill.")


def activity_record(row, account, zone, comma, flex):
    actions = {normalized(a): k for k, aliases in ACTIONS.items() for a in (k, *aliases)}
    action = actions.get(normalized(row["Action"]))
    if not action:
        raise PortfolioError("Unsupported activity. Check the action column.")
    item = {"Timestamp": timestamp(row["Timestamp"], zone), "Action": action}
    currency = row["Currency"].upper()
    if currency == "TL":
        currency = "TRY"
    if action in ("Buy", "Sell", "Split"):
        ticker = symbol(row["Ticker"])
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9./_-]*", ticker):
            raise PortfolioError("Supply a stock symbol.")
        qty = decimal_value(row["Quantity"], comma)
        item.update(Ticker=ticker, Quantity=str(abs(qty) if action == "Sell" else qty))
        if action == "Split" and row["Fee"] and decimal_value(row["Fee"], comma):
            raise PortfolioError("Enter split fees as their own Fee row.")
        if action != "Split":
            price = decimal_value(row["Price"], comma)
            fee = decimal_value(row["Fee"] or "0", comma)
            fx = row.get("FX") or ("1" if currency == account else "")
            if not currency or not fx:
                raise PortfolioError("Supply the currency and the booked FX rate for foreign trades.")
            item.update(Price=str(price), Currency=currency, FX=str(decimal_value(fx, comma)),
                        Fee=str(-fee if flex else fee))
    else:
        if currency and currency != account:
            raise PortfolioError("Cash entries must use the account currency.")
        if row["Fee"] and decimal_value(row["Fee"], comma):
            raise PortfolioError("Enter cash fees as their own Fee row.")
        amount = decimal_value(row["Amount"], comma)
        item["Amount"] = str(abs(amount) if action in ("Withdrawal", "Fee") else amount)
    return item


@dataclass(frozen=True)
class ImportPreview:
    activity: bytes
    rows: list
    repeated: list


def import_broker(data, account, profile, zone, *, comma=False, mapping=None):
    if profile not in (GENERIC, IBKR) or zone not in ZONES:
        raise PortfolioError("Select a broker format and time zone.")
    headers, records = broker_rows(data)
    flex = profile == IBKR
    fields = column_mapping(headers, profile)
    if not flex and mapping is not None:
        fields.update(mapping)
    used = [h for h in fields.values() if h]
    if len(used) != len(set(used)) or not set(used).issubset(headers):
        raise PortfolioError("Map each broker column to at most one field.")
    if not fields["Timestamp"] or not fields["Action"]:
        raise PortfolioError("Map the timestamp and action columns.")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FILL_COLUMNS, lineterminator="\n")
    writer.writeheader()
    seen, accounts, preview = set(), set(), []
    previous = 1
    for line, raw in records:
        values = {normalized(h): v for h, v in raw.items()}
        row = {k: raw.get(h, "") for k, h in fields.items()}
        try:
            ident = row["ID"]
            if fields["ID"] and (not ident or ident in seen):
                raise PortfolioError("Missing or duplicate execution ID.")
            seen.add(ident)
            accounts.add(values.get("clientaccountid", values.get("accountid", values.get("hesapno", ""))))
            if len(accounts) > 1:
                raise PortfolioError("Import only one account at a time.")
            status = values.get("status", values.get("durum"))
            if status is not None and normalized(status) not in {"filled", "executed", "completed", "gerceklesti", "tamamlandi"}:
                raise PortfolioError("Only completed executions can be imported.")
            if flex:
                check_flex(row, values, account)
            item = activity_record(row, account, zone, comma and not flex, flex)
        except (ValueError, OverflowError) as exc:
            raise PortfolioError(f"Broker line {line} — {exc}") from exc
        preview.append({"Source line": line, **item})
        # Keep the original line numbers, including blank rows, for downstream errors.
        output.write("\n" * (line - previous - 1))
        writer.writerow(item)
        previous = line
    activity = output.getvalue().encode()
    fills = read_fills(activity, account)
    repeated, unique = [], set()
    for fill in fills:
        signature = (fill.stamp, fill.action, fill.ticker, fill.quantity, fill.price, fill.fx, fill.fee, fill.amount)
        if not fields["ID"] and signature in unique:
            repeated.append(fill.line)
        unique.add(signature)
    return ImportPreview(activity, preview, repeated)
