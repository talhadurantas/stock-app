"""Monthly reference prices. Only public datasets are requested, never a user's inputs."""

import csv
from io import BytesIO, StringIO, TextIOWrapper
from math import isfinite
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd
import requests

from currencies import SUPPORTED
from transactions import PortfolioError


AREAS = {"US": "USD", "TR": "TRY", "XM": "EUR", "CH": "CHF"}
COUNTRIES = {"USD": "United States", "TRY": "Türkiye", "EUR": "Euro area", "CHF": "Switzerland"}
GOLD = "Gold"
COLUMNS = (*SUPPORTED, GOLD)
DATA_FILE = Path(__file__).parent / "data" / "monthly.csv"
BIS_URL = "https://data.bis.org/static/bulk/WS_LONG_CPI_csv_flat.zip"
WORLD_BANK_URL = ("https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026"
                  "/related/CMO-Historical-Data-Monthly.xlsx")
MAX_CSV = 512_000


def read_levels(data):
    """One or more complete replacement series. Blank observations remain missing."""
    if len(data) > MAX_CSV:
        raise PortfolioError("Use a monthly price CSV of at most 512 KB.")
    try:
        rows = csv.reader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = [s.strip() for s in next(rows, [])]
        fields = header[1:]
        if (not fields or header[0] != "Month" or len(set(fields)) != len(fields)
                or not set(fields).issubset(COLUMNS)):
            raise PortfolioError("Start with Month and include one or more columns named USD, TRY, EUR, CHF or Gold.")
        result = {}
        for row in rows:
            if not any(c.strip() for c in row):
                continue
            month = row[0].strip()
            if len(row) != len(header) or not re.fullmatch(r"(?:19|20)\d\d-(?:0[1-9]|1[0-2])", month):
                raise PortfolioError(f"Monthly prices line {rows.line_num} needs YYYY-MM and one cell per column.")
            if month in result:
                raise PortfolioError(f"Monthly prices repeat {month}. Use one row per month.")
            values = {}
            for key, raw in zip(fields, row[1:]):
                if not raw.strip():
                    continue
                try:
                    number = float(raw)
                except ValueError:
                    number = None
                if number is None or not isfinite(number) or not 0 < number < 1e15:
                    raise PortfolioError(f"Use a positive price level for {key} in {month} or leave the cell blank.")
                values[key] = number
            result[month] = values
    except (UnicodeError, csv.Error) as exc:
        raise PortfolioError("Choose a UTF-8 monthly CSV file.") from exc
    frame = pd.DataFrame.from_dict(result, orient="index", columns=fields, dtype=float)
    if frame.empty or (frame.count() < 2).any():
        raise PortfolioError("Include at least two observed months in each supplied price series.")
    frame.index = pd.PeriodIndex(frame.index, freq="M", name="Month")
    return frame.sort_index()


def levels_csv(frame):
    return frame.to_csv(index_label="Month", lineterminator="\n").encode()


def bundled_levels():
    return read_levels(DATA_FILE.read_bytes())


def override_levels(base, replacement):
    """Replace whole columns. Never splice different sources or index bases across a gap."""
    combined = base.reindex(base.index.union(replacement.index))
    for code in replacement:
        combined[code] = replacement[code]
    return combined.sort_index()


def validate_snapshot(snapshot):
    if snapshot is None:
        return None
    if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("levels"), str)
            or snapshot.get("selected") not in COLUMNS or not isinstance(snapshot.get("custom"), list)
            or any(code not in COLUMNS for code in snapshot["custom"])):
        raise PortfolioError("Invalid purchasing power settings in the project.")
    levels = read_levels(snapshot["levels"].encode())
    if set(levels) != set(COLUMNS):
        raise PortfolioError("The saved monthly price history is incomplete.")
    return {"levels": levels_csv(levels).decode(), "selected": snapshot["selected"], "custom": snapshot["custom"]}


def _cpi(blob):
    """BIS WS_LONG_CPI monthly levels (628). Exclude annual inflation rates (771)."""
    records = []
    with ZipFile(BytesIO(blob)) as source:
        info = source.getinfo("WS_LONG_CPI_csv_flat.csv")
        if info.file_size > 50_000_000:
            raise ValueError("Unexpected BIS archive size")
        with TextIOWrapper(source.open(info), encoding="utf-8-sig") as stream:
            rows = csv.reader(stream)
            fields = [field.partition(":")[0] for field in next(rows)]
            slots = [fields.index(k) for k in ("FREQ", "REF_AREA", "UNIT_MEASURE", "TIME_PERIOD", "OBS_VALUE", "OBS_STATUS")]
            for row in rows:
                freq, area, metric, period, value, status = (row[i].partition(":")[0] for i in slots)
                if freq == "M" and area in AREAS and metric == "628" and period >= "1960-01" and value:
                    if status == "M":
                        continue
                    if status != "A":
                        raise ValueError("Unexpected CPI observation status")
                    records.append((period, AREAS[area], float(value)))
    frame = pd.DataFrame(records, columns=["Month", "Code", "Level"]).pivot(index="Month", columns="Code", values="Level")
    return frame[list(SUPPORTED)]


def _gold(blob):
    """Read the Pink Sheet by tab name, heading and unit. The tab number can change."""
    with ZipFile(BytesIO(blob)) as source:
        if sum(f.file_size for f in source.infolist()) > 50_000_000:
            raise ValueError("Unexpected Pink Sheet size")
        workbook = ET.fromstring(source.read("xl/workbook.xml"))
        tab = next(s for s in workbook.findall(".//{*}sheet") if s.get("name") == "Monthly Prices")
        rel = tab.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        entries = ET.fromstring(source.read("xl/_rels/workbook.xml.rels"))
        path = next(item.get("Target") for item in entries if item.get("Id") == rel)
        strings = ["".join(c.itertext()) for c in ET.fromstring(source.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(source.read(path.lstrip("/") if path.startswith("/") else "xl/" + path))
    gold, verified, values = None, False, {}
    for row in sheet.findall(".//{*}row"):
        cells = {}
        for cell in row.findall("{*}c"):
            col = cell.get("r").rstrip("0123456789")
            if gold and col not in ("A", gold):
                continue
            value = cell.findtext("{*}v")
            if value:
                cells[col] = strings[int(value)] if cell.get("t") == "s" else value
        if not gold:
            gold = next((k for k, v in cells.items() if v.strip() == "Gold"), None)
        elif cells.get(gold, "").strip() == "($/troy oz)":
            verified = True
        elif re.fullmatch(r"\d{4}M\d{2}", cells.get("A", "")):
            period = cells["A"].replace("M", "-")
            if not verified or period in values:
                raise ValueError("Check gold units or dates")
            if gold in cells:
                values[period] = float(cells[gold])
    if not verified or not values:
        raise ValueError("Missing monthly gold prices")
    return pd.Series(values, name=GOLD)


def public_levels(bis, world_bank):
    joined = _cpi(bis).join(_gold(world_bank), how="outer").sort_index()
    if joined.count().min() < 360:
        raise ValueError("Incomplete monthly history")
    return read_levels(levels_csv(joined))


def _fetch(url):
    with requests.get(url, timeout=12, stream=True) as response:
        response.raise_for_status()
        content = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            content.extend(chunk)
            if len(content) > 5_000_000:
                raise ValueError("Unexpected download size")
        return bytes(content)


def refresh_levels():
    try:
        fresh = public_levels(_fetch(BIS_URL), _fetch(WORLD_BANK_URL))
        previous = bundled_levels()
        if (previous.notna() & fresh.reindex(previous.index).isna()).any().any():
            raise ValueError("The refresh would remove existing observations")
        return levels_csv(fresh)
    except Exception as exc:
        raise PortfolioError("Could not verify both public histories. Your current prices are unchanged.") from exc


if __name__ == "__main__":
    DATA_FILE.write_bytes(refresh_levels())
