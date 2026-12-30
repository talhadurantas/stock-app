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
from transactions import PortfolioError, parse_date, symbol


AUTO = "Detect automatically"
GENERIC = "English or Turkish CSV"
IBKR = "Interactive Brokers Flex · stocks"
T212 = "Trading 212 Invest"
ZONES = ("Europe/Istanbul", "America/New_York", "UTC", "Europe/Zurich", "Europe/Berlin", "Europe/Paris",
         "Europe/Amsterdam", "Europe/Brussels", "Europe/Rome", "Europe/Madrid", "Europe/Lisbon",
         "Europe/Helsinki", "Europe/Vienna")
DATE_NAMES = ("Date", "Trade date", "Execution date", "Transaction date", "İşlem Tarihi", "Tarih")
TIME_NAMES = ("Time", "Trade time", "Execution time", "İşlem Saati", "Saat")
ALIASES = {
    "Timestamp": ("Date/Time", "Executed at", "İşlem Zamanı", "Tarih Saat", *TIME_NAMES, *DATE_NAMES),
    "Action": ("Buy/Sell", "Side", "Type", "Transaction type", "İşlem", "İşlem Tipi", "İşlem Türü", "Al/Sat", "Yön", "İşlem Yönü"),
    "Ticker": ("Symbol", "Sembol", "Hisse", "Hisse Kodu", "Menkul Kıymet"),
    "Quantity": ("Qty", "Shares", "No. of shares", "Filled quantity", "Adet", "Miktar", "Gerçekleşen Adet"),
    "Price": ("TradePrice", "Unit price", "Fill price", "Price / share", "Fiyat", "Birim Fiyat", "Ortalama Fiyat"),
    "Currency": ("CurrencyPrimary", "Trade currency", "Para Birimi", "Döviz"),
    "FX": ("Kur", "Döviz Kuru", "Booked FX"),
    "Fee": ("Commission", "Fees", "Komisyon", "İşlem Ücreti", "Masraf"),
    "Amount": ("Tutar", "Nakit Tutar", "Cash Amount"),
    "ExDate": ("Ex-dividend date", "Temettü hak kullanım tarihi", "Temettü hak kesim tarihi"),
    "ID": ("TradeID", "Execution ID", "İşlem No", "İşlem ID"),
}
INVEST = {"Timestamp": "Time", "Action": "Action", "Ticker": "Ticker", "Quantity": "No. of shares",
          "Price": "Price / share", "Currency": "Currency (Price / share)", "Amount": "Total",
          "Total currency": "Currency (Total)"}
FLEX = {"Timestamp": "DateTime", "Action": "BuySell", "Ticker": "Symbol", "Quantity": "Quantity",
        "Price": "TradePrice", "Currency": "CurrencyPrimary", "Fee": "IBCommission", "ID": "TradeID",
        "Asset": "AssetClass", "Fee currency": "IBCommissionCurrency", "Detail": "LevelOfDetail"}
ACTIONS = {
    "Buy": ("Alış", "Alım", "Al", "Market buy", "Limit buy"),
    "Sell": ("Satış", "Sat", "Market sell", "Limit sell"),
    "Deposit": ("Para Yatırma", "Yatırma"), "Withdrawal": ("Para Çekme", "Çekim", "Withdraw"),
    "Dividend": ("Temettü", "Dividend (Ordinary)"), "Interest": ("Faiz", "Interest on cash", "Nakit faizi"),
    "Fee": ("Komisyon", "Masraf", "Ücret"),
    "Split": ("Bölünme", "Hisse Bölünmesi"),
}


def normalized(text):
    text = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    return "".join(c for c in text if c.isalnum())


ACTION_NAMES = {normalized(a): k for k, aliases in ACTIONS.items() for a in (k, *aliases)}
STATUS_OK = {"filled", "executed", "completed", "gerceklesti", "tamamlandi"}


def detect_profile(headers):
    # Recognize partial exports too, so missing broker fields cannot silently
    # fall back to a generic import (for example, signed Flex commissions).
    names = {normalized(h) for h in headers}
    flex = bool(names & {"ibcommission", "ibcommissioncurrency"}) or {"levelofdetail", "tradeid"} <= names
    invest = "currencypriceshare" in names or {"noofshares", "priceshare", "currencytotal"} <= names
    if flex and invest:
        raise PortfolioError("Mixed broker headers. Export one account and one format at a time.")
    return IBKR if flex else T212 if invest else GENERIC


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


def column_matches(headers):
    names = {h: normalized(h) for h in headers}
    candidates = {}
    for field, aliases in ALIASES.items():
        labels = {normalized(a) for a in (field, *aliases)}
        candidates[field] = [h for h, key in names.items() if key in labels]
    return candidates


def column_mapping(headers, profile):
    names = {normalized(h): h for h in headers}
    if profile == AUTO:
        profile = detect_profile(headers)
    if profile == T212:
        missing = [label for label in INVEST.values() if normalized(label) not in names]
        if missing:
            raise PortfolioError("Missing Trading 212 columns — " + ", ".join(missing))
        return {**{k: names[normalized(v)] for k, v in INVEST.items()}, "ID": names.get("id"), "Fee": None,
                "ExDate": names.get("exdate") or names.get("exdividenddate")}
    if profile == IBKR:
        result = {key: names.get(normalized(label)) for key, label in FLEX.items()}
        result["Currency"] = result["Currency"] or names.get("currency")
        result["Asset"] = result["Asset"] or names.get("assetcategory")
        missing = [FLEX[key] for key, value in result.items() if not value]
        if missing:
            raise PortfolioError("Missing Flex execution columns — " + ", ".join(missing))
        return result
    return {k: hits[0] if len(hits) == 1 else None for k, hits in column_matches(headers).items()}


def suggest_columns(headers, records):
    fields = column_mapping(headers, GENERIC)
    fields["Time"] = None
    matches = column_matches(headers)["Timestamp"]
    if len(matches) == 2:
        dates = [h for h in matches if normalized(h) in {normalized(n) for n in DATE_NAMES}]
        times = [h for h in matches if normalized(h) in {normalized(n) for n in TIME_NAMES}]
        if dates and times and all(re.fullmatch(r"\d{2}:\d{2}.*|\d{6}", r[times[0]]) for _, r in records):
            fields.update(Timestamp=dates[0], Time=times[0])
    return fields


def decimal_hint(records, mapping):
    """Infer notation only when the financial fields consistently support it."""
    formats = {False, True}
    ambiguous = False
    for _, raw in records:
        for key in ("Quantity", "Price", "FX", "Fee", "Amount"):
            text = raw.get(mapping.get(key), "")
            if not text or not ("," in text or "." in text):
                continue
            ambiguous = True
            for comma in tuple(formats):
                try:
                    decimal_value(text, comma)
                except PortfolioError:
                    formats.discard(comma)
    if not formats:
        raise PortfolioError("Mixed or invalid number formats. Check the mapped amounts and decimal separators.")
    if len(formats) == 1:
        return formats.pop()
    return None if ambiguous else False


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


def check_invest(row, values, account, action):
    if action not in ("Buy", "Sell", "Deposit", "Withdrawal", "Dividend", "Interest"):
        raise PortfolioError("Use supported Trading 212 trades and cash movements only.")
    if row["Total currency"].upper() != account:
        raise PortfolioError("Trading 212 totals must match the account currency.")
    for field, value in values.items():
        if (value and (not field.startswith("currency") or field == "currencyconversionfee") and
                re.search(r"fee|tax|duty|levy|commission|charge", field) and decimal_value(value)):
            raise PortfolioError("Separate charges and taxes require manual review.")
    total = decimal_value(row["Amount"])
    if (row["Currency"] and row["Currency"].upper() != account) or decimal_value(values.get("exchangerate") or "1") != 1:
        raise PortfolioError("Converted Trading 212 entries require manual review.")
    if action in ("Buy", "Sell"):
        if not row["Currency"]:
            raise PortfolioError("Supply the trade currency.")
        gross = abs(decimal_value(row["Quantity"])) * decimal_value(row["Price"])
        if total <= 0 or abs(gross - total) > Decimal("0.005"):
            raise PortfolioError("The trade total differs from quantity × price. Check fees and FX.")
    else:
        row["Currency"] = account


def activity_record(row, account, zone, comma, flex, action):
    if not action:
        raise PortfolioError("Unsupported activity. Check the action column.")
    stamp = row["Timestamp"]
    if row.get("Time"):
        clock = row["Time"]
        if re.fullmatch(r"\d{6}", clock):
            clock = datetime.strptime(clock, "%H%M%S").time().isoformat()
        if re.fullmatch(r"\d{8}", stamp):
            stamp = datetime.strptime(stamp, "%Y%m%d").date().isoformat()
        stamp += " " + clock
    item = {"Timestamp": timestamp(stamp, zone), "Action": action}
    if row.get("ExDate"):
        if action != "Dividend":
            raise PortfolioError("ExDate applies only to cash dividends.")
        ex_date = row["ExDate"]
        if re.fullmatch(r"\d{2}[./]\d{2}[./]\d{4}", ex_date):
            ex_date = datetime.strptime(ex_date.replace("/", "."), "%d.%m.%Y").date().isoformat()
        item["ExDate"] = parse_date(ex_date).date().isoformat()
    currency = row["Currency"].upper()
    if currency == "TL":
        currency = "TRY"
    if action in ("Buy", "Sell", "Split") or (action == "Dividend" and row["Ticker"]):
        ticker = symbol(row["Ticker"])
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9./_-]*", ticker):
            raise PortfolioError("Supply a stock symbol.")
        item["Ticker"] = ticker
    if action in ("Buy", "Sell", "Split"):
        qty = decimal_value(row["Quantity"], comma)
        item["Quantity"] = str(abs(qty) if action == "Sell" else qty)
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
        if action == "Dividend" and row["Quantity"]:
            item["Quantity"] = str(decimal_value(row["Quantity"], comma))
        amount = decimal_value(row["Amount"], comma)
        item["Amount"] = str(abs(amount) if action in ("Withdrawal", "Fee") else amount)
    return item


def write_activity(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[*FILL_COLUMNS, "ExDate"], lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    previous = 1
    for row in rows:
        line = row["Source line"]
        output.write("\n" * (line - previous - 1))
        writer.writerow(row)
        previous = line
    return output.getvalue().encode()


@dataclass(frozen=True)
class ImportPreview:
    rows: list
    matches: dict
    has_ids: bool

    @property
    def repeated(self):
        return list(self.matches)

    @property
    def activity(self):
        if self.has_ids and self.matches:
            raise PortfolioError("Resolve duplicate execution IDs before using this file.")
        return write_activity(self.rows)

    def excluding(self, lines):
        removed = set(lines)
        if not removed.issubset(self.matches):
            raise PortfolioError("Only a repeated source line can be excluded.")
        return ImportPreview([r for r in self.rows if r["Source line"] not in removed],
                             {k: v for k, v in self.matches.items() if k not in removed}, self.has_ids)


def import_broker(data, account, profile, zone, *, comma=None, mapping=None, actions=None, review=False):
    headers, records = broker_rows(data)
    detected = detect_profile(headers)
    automatic = profile == AUTO
    if automatic:
        profile = detected
    if profile not in (GENERIC, IBKR, T212) or zone not in ZONES:
        raise PortfolioError("Select a broker format and time zone.")
    if detected != GENERIC and detected != profile:
        raise PortfolioError(f"These broker fields require the {detected} checks.")
    flex = profile == IBKR
    generic = profile == GENERIC
    fields = suggest_columns(headers, records) if generic else column_mapping(headers, profile)
    if generic and mapping is not None:
        fields.update(mapping)
    used = [h for h in fields.values() if h]
    if len(used) != len(set(used)) or not set(used).issubset(headers):
        raise PortfolioError("Map each broker column to at most one field.")
    if not fields["Timestamp"] or not fields["Action"]:
        raise PortfolioError("Map the timestamp and action columns.")
    if not generic or (not automatic and comma is None):
        comma = False
    elif comma is None:
        comma = decimal_hint(records, fields)
        if comma is None:
            raise PortfolioError("Choose the number format. These separators could mean thousands or decimals.")
    accounts, preview, identifiers = set(), [], {}
    for line, raw in records:
        values = {normalized(h): v for h, v in raw.items()}
        row = {k: raw.get(h, "") for k, h in fields.items()}
        try:
            if fields["ID"] and not row["ID"]:
                raise PortfolioError("Missing execution ID.")
            identifiers[line] = row["ID"]
            accounts.add(values.get("clientaccountid", values.get("accountid", values.get("hesapno", ""))))
            if len(accounts) > 1:
                raise PortfolioError("Import only one account at a time.")
            status = values.get("status", values.get("durum"))
            if status is not None and normalized(status) not in STATUS_OK:
                raise PortfolioError("Only completed executions can be imported.")
            if fields.get("Time") and not row["Time"]:
                raise PortfolioError("Missing execution time.")
            label = row["Action"]
            action = ACTION_NAMES.get(normalized(label))
            if generic and not action:
                if not label or re.search(r"cancel|pending|reject|reversal|iptal|bekleyen|reddedil", normalized(label)):
                    raise PortfolioError("Only completed activity with a transaction type can be imported.")
                action = (actions or {}).get(label)
                if action not in ACTIONS:
                    raise PortfolioError("Unsupported activity. Check the action column.")
            if flex:
                check_flex(row, values, account)
            elif profile == T212:
                check_invest(row, values, account, action)
            item = activity_record(row, account, zone, comma, flex, action)
        except (ValueError, OverflowError, ArithmeticError) as exc:
            raise PortfolioError(f"Broker line {line} — {exc}") from exc
        preview.append({"Source line": line, **item})

    # Compare validated economic values, after normalizing time zones and signs.
    # Keep file order even when the broker exports the newest execution first.
    fills = read_fills(write_activity(preview), account)
    seen, matches = {}, {}
    for fill in sorted(fills, key=lambda f: f.line):
        signature = (fill.stamp, fill.action, fill.ticker, fill.quantity, fill.price, fill.currency,
                     fill.fx, fill.fee, fill.amount, fill.ex_date)
        ident = identifiers[fill.line]
        key = ident or signature
        first, prior = seen.setdefault(key, (fill.line, signature))
        if first == fill.line:
            continue
        if prior != signature:
            raise PortfolioError(f"Broker lines {first} and {fill.line} have a duplicate execution ID with conflicting values.")
        if ident and not review:
            raise PortfolioError(f"Broker lines {first} and {fill.line} have a duplicate execution ID.")
        matches[fill.line] = first
    return ImportPreview(preview, matches, bool(fields["ID"]))
