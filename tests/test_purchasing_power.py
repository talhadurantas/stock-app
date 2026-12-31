"""Nominal replay parity, monthly coverage, gold units, price sources and offline projects."""

from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from currencies import Currencies
from economic_data import (_cpi, _gold, bundled_levels, levels_csv, override_levels, read_levels,
                           refresh_levels)
from international import compare_histories
from market_data import analyze_scenarios, read_price_history
from offline import open_project
from onboarding import purchasing_example
from purchasing_power import GRAMS_PER_TROY_OUNCE, purchasing_power
from transactions import PortfolioError, parse_log


ROOT = Path(__file__).resolve().parents[1]
MONTHS = pd.date_range("2024-01-31", periods=5, freq="ME")
CUSTOM = b"Month,TRY\n2023-12,100\n2024-12,125\n"


def history(curve, balances=None, dates=MONTHS):
    index = dates[:len(curve)]
    return SimpleNamespace(daily=pd.DataFrame({"Balance": curve if balances is None else balances,
                                               "Performance per 100": curve}, index=index))


def report(view, levels, *, code="USD", dates=None, fx=None):
    views = {"Original": view}
    currencies = compare_histories(views, code, fx)
    return purchasing_power(currencies, tuple(views), code, read_levels(levels), end=dates)


class PurchasingPowerMath(TestCase):
    def test_demo_converts_daily_fx_before_deflation_and_preserves_replay(self):
        p = purchasing_example()
        base, other, error = analyze_scenarios(parse_log(p.original), parse_log(p.scenario), "BASE.IS",
                                                "2023-12-29", "2024-12-31", 0., 100000., Currencies("TRY", "TRY"),
                                                price_history=read_price_history(p.prices), compare_currencies=True)
        self.assertIsNone(error)
        original = base.ledger.copy()
        views = {"Portfolio": base, "Scenario": other}
        nominal = compare_histories(views, "TRY", base.source_prices)
        result = purchasing_power(nominal, tuple(views), "TRY", bundled_levels())
        self.assertFalse(result.unavailable)
        self.assertEqual(len(result.summary()), 5)
        price_ratio = 1504.7925966315 / 1042.2533576687
        lira = result.monthly["TRY"].iloc[-1]
        self.assertAlmostEqual(lira["Nominal per 100"], 130)
        self.assertAlmostEqual(lira["Adjusted per 100"], 130 / price_ratio)
        self.assertAlmostEqual(lira["Benchmark adjusted per 100"], 140 / price_ratio)
        self.assertAlmostEqual(lira["What-if adjusted per 100"], other.ledger.Portfolio.iloc[-1] / price_ratio)
        self.assertAlmostEqual(lira["Balance at base prices"], 130000 / price_ratio)
        gold = result.monthly["Gold"].iloc[-1]
        self.assertAlmostEqual(gold["Grams"], 130000 / 35 / 2648 * 31.1034768)
        self.assertAlmostEqual(gold["Adjusted per 100"], 130 * 30 / 35 * 2026 / 2648)
        self.assertAlmostEqual(gold["What-if grams"], other.account.Balance.iloc[-1] / 35 / 2648 * 31.1034768)
        for frame in result.monthly.values():
            np.testing.assert_allclose(frame["Adjusted per 100"],
                                       frame["Report per 100"] * frame["FX factor"] / frame["Funded price factor"])
        pd.testing.assert_frame_equal(base.ledger, original)

    def test_deflation_cash_flows_and_same_day_fees(self):
        view = history([99, 108.9], balances=[990, 2089])
        result = report(view, b"Month,USD\n2024-01,100\n2024-02,90\n")
        last = result.monthly["USD"].iloc[-1]
        self.assertAlmostEqual(last["Adjusted per 100"], 121.)
        self.assertAlmostEqual(last["Balance at base prices"], 2089 / .9)
        self.assertAlmostEqual(result.summary().iloc[0]["Price change (%)"], -10.)

    def test_fully_withdrawn_intervals_not_charged_for_cpi_or_gold(self):
        original = history([100, 110, 110, 110, 121], [500, 0, 0, 200, 220])
        data = b"Month,USD,Gold\n2024-01,100,1000\n2024-02,110,1100\n2024-03,150,1500\n2024-04,200,2000\n2024-05,220,2200\n"
        result = report(original, data)
        for label in ("USD", "Gold"):
            np.testing.assert_allclose(result.monthly[label]["Adjusted per 100"], 100.)
            self.assertAlmostEqual(result.monthly[label]["Funded price factor"].iloc[-1], 1.21)
        self.assertAlmostEqual(result.monthly["USD"]["Balance at base prices"].iloc[-1], 100)
        self.assertAlmostEqual(result.monthly["Gold"]["Grams"].iloc[-1], .1 * GRAMS_PER_TROY_OUNCE)

    def test_fx_and_gold_skip_unfunded_intervals_even_if_the_rate_changes(self):
        view = history([100] * 5, [100, 0, 0, 100, 100])
        fx = pd.DataFrame({"TRY=X": [10., 20., 30., 40., 40.]}, index=MONTHS)
        data = b"Month,Gold\n2024-01,1000\n2024-02,1200\n2024-04,1600\n2024-05,2000\n"
        result = report(view, data, code="TRY", fx=fx)
        last = result.monthly["Gold"].iloc[-1]
        self.assertAlmostEqual(last["FX factor"], .5)
        self.assertAlmostEqual(last["Adjusted per 100"], 50 / 1.2 / 1.25)
        self.assertAlmostEqual(last["Grams"], 100 / 40 / 2000 * GRAMS_PER_TROY_OUNCE)

    def test_monthly_result_uses_last_mark_and_no_partial_or_future_month(self):
        dates = pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-05", "2024-02-29", "2024-03-08"])
        view = history([100, 104, 123, 110, 5000], dates=dates)
        result = report(view, b"Month,USD\n2024-01,100\n2024-02,110\n2024-03,1000\n")
        frame = result.monthly["USD"]
        self.assertEqual(frame["Valuation date"].tolist(), ["2024-01-31", "2024-02-29"])
        self.assertAlmostEqual(frame["Adjusted per 100"].iloc[-1], 100)
        self.assertEqual(str(result.cutoff), "2024-02")

    def test_missing_ending_level_limits_both_curves(self):
        result = report(history([100, 125, 140, 150]), b"Month,USD\n2024-01,100\n2024-02,125\n2024-05,160\n")
        self.assertEqual(str(result.monthly["USD"].index[-1]), "2024-02")
        self.assertAlmostEqual(result.summary().iloc[0]["Nominal (%)"], 25)
        self.assertAlmostEqual(result.summary().iloc[0]["Adjusted (%)"], 0)

    def test_missing_level_uses_only_known_endpoints_and_never_interpolates(self):
        data = b"Month,USD\n2024-01,100\n2024-03,120\n"
        frame = report(history([100, 110, 120]), data).monthly["USD"]
        self.assertTrue(pd.isna(frame["Adjusted per 100"].iloc[1]))
        self.assertAlmostEqual(frame["Adjusted per 100"].iloc[-1], 100)
        gap = report(history([100, 110, 110], [100, 0, 100]), data)
        self.assertIn("withdrawal", gap.unavailable["USD"])

    def test_no_starting_price_no_fx_and_short_windows_are_distinct(self):
        data = b"Month,TRY,Gold\n2024-02,100,1000\n2024-03,120,1250\n"
        result = report(history([100, 110, 120]), data, code="TRY")
        self.assertIn("No starting level", result.unavailable["TRY"])
        self.assertIn("TRY=X", result.unavailable["Gold"])
        self.assertFalse(result.monthly)
        short = report(history([100, 102], dates=pd.to_datetime(["2024-01-31", "2024-02-04"])), data)
        self.assertFalse(short.monthly)
        self.assertEqual(short.first, short.cutoff)


class ReferencePrices(TestCase):
    def test_alternative_series_replaces_entire_column_including_gaps(self):
        base = bundled_levels()
        result = override_levels(base, read_levels(CUSTOM))
        self.assertEqual(result.at["2023-12", "TRY"], 100)
        self.assertTrue(pd.isna(result.at["2024-05", "TRY"]))
        self.assertTrue(pd.isna(base.at["2025-10", "USD"]))
        self.assertEqual(result.at["2024-12", "Gold"], 2648)
        self.assertGreater(base.at["2024-12", "TRY"], 1500)
        pd.testing.assert_frame_equal(result.dropna(how="all"), read_levels(levels_csv(result)))

    def test_malformed_files_are_rejected(self):
        for blob in (b"", b"Month,TRY\n2024-01,100\n", b"Month,TRY,TRY\n", b"Month,XYZ\n", b"\xff",
                     b"Month,TRY\n2024-01,100\n2024-01,101\n", b"Month,TRY\n2024-01,100\n2024-13,102\n",
                     b"Month,TRY\n2024-01,100\n2024-02,110,112\n"):
            with self.subTest(blob=blob), self.assertRaises(PortfolioError):
                read_levels(blob)
        for value in ("-2", "0", "NaN", "Inf", "5%", "=1+2"):
            with self.subTest(value=value), self.assertRaises(PortfolioError):
                read_levels(f"Month,TRY\n2024-01,100\n2024-02,{value}\n".encode())

    def test_bis_import_keeps_monthly_levels_only(self):
        out = BytesIO()
        with ZipFile(out, "w") as archive:
            header = "FREQ:Frequency,REF_AREA,UNIT_MEASURE,TIME_PERIOD,OBS_VALUE,OBS_STATUS\n"
            levels = "".join(f"M: Monthly,{area}: Market,628: Index,2024-01,123,A: Normal\n" for area in ("US","CH","XM","TR"))
            other = "A,TR,628,2024,812,A\nM,TR,771,2024-01,45,A\nM,US,628,2024-02,NaN,M: Missing\n"
            archive.writestr("WS_LONG_CPI_csv_flat.csv", header + levels + other)
        result = _cpi(out.getvalue())
        self.assertEqual(result.shape, (1, 4))
        self.assertTrue(result.eq(123).all().all())

    def test_gold_import_checks_tab_units_and_price_column(self):
        def workbook(unit):
            out = BytesIO()
            with ZipFile(out, "w") as z:
                z.writestr("xl/workbook.xml", '<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                           '<sheet name="Monthly Prices" r:id="rId8"/></workbook>')
                z.writestr("xl/_rels/workbook.xml.rels", '<rels><rel Id="rId8" Target="worksheets/sheet8.xml"/></rels>')
                z.writestr("xl/sharedStrings.xml", f"<strings><s>Gold</s><s>{unit}</s><s>2024M01</s></strings>")
                z.writestr("xl/worksheets/sheet8.xml", '<data><row><c r="J5" t="s"><v>0</v></c></row>'
                           '<row><c r="J6" t="s"><v>1</v></c></row><row><c r="A7" t="s"><v>2</v></c>'
                           '<c r="B7"><v>10</v></c><c r="J7"><v>2040</v></c></row></data>')
            return out.getvalue()
        self.assertEqual(_gold(workbook("($/troy oz)")).to_dict(), {"2024-01": 2040.})
        with self.assertRaises(ValueError):
            _gold(workbook("($/kg)"))

    def test_failed_or_shorter_refresh_does_not_replace_reference_data(self):
        with patch("economic_data._fetch", side_effect=TimeoutError), self.assertRaises(PortfolioError):
            refresh_levels()
        with patch("economic_data._fetch", return_value=b""), \
                patch("economic_data.public_levels", return_value=bundled_levels().iloc[:-1]), \
                self.assertRaisesRegex(PortfolioError, "unchanged"):
            refresh_levels()


class PurchasingPowerInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected quote request")))
        self.download_public = self.enterContext(patch("economic_data._fetch", side_effect=AssertionError("Unexpected refresh")))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=40)

    def tearDown(self):
        self.download_public.assert_not_called()

    def download(self, key):
        filename = Path(self.app.download_button(key=key).proto.url).name
        return self.media.get_file(filename).content

    def cards(self):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        return "".join(e.proto.body for e in self.app.get("html") if e.proto.body.startswith('<section class="pv-power"'))

    def reopen(self, blob):
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=40).run()
        self.app.file_uploader(key="project_file").upload("saved.json", blob, "application/json").run()
        self.app.button(key="open_project").click().run()

    def test_home_example_switch_gold_export_and_restore(self):
        app = self.app.run()
        app.button(key="power_demo").click().run()
        cards = self.cards()
        self.assertIn("+44.38%", cards)
        self.assertIn("-9.96%", cards)
        self.assertIn("90,040.94 TRY", cards)
        self.assertEqual(app.metric[0].value, "30.00%")
        app.selectbox(key="power_log_1_unit").set_value("Gold").run()
        self.assertIn("43.63 g", self.cards())
        self.assertIn("-14.75%", self.cards())
        self.assertEqual(app.metric[0].value, "30.00%")
        monthly = pd.read_csv(BytesIO(self.download("power_log_1_csv")))
        self.assertEqual(set(monthly.Measure), {"USD", "TRY", "CHF", "EUR", "Gold"})
        self.assertTrue(monthly["What-if adjusted per 100"].notna().all())
        saved = self.download("offline_log")
        self.assertEqual(open_project(saved).power["selected"], "Gold")
        self.reopen(saved)
        self.assertIn("-14.75%", self.cards())

    def test_custom_inflation_is_visible_and_preserved_without_splicing_months(self):
        app = self.app
        app.query_params["demo"] = "purchasing-power"
        app.run()
        app.file_uploader(key="power_log_1_file").upload("alternative.csv", CUSTOM, "text/csv").run()
        self.assertIn("+4.00%", self.cards())
        self.assertTrue(any("Custom series in use" in entry.value for entry in app.info))
        out = pd.read_csv(BytesIO(self.download("power_log_1_csv")))
        lira = out[out.Measure.eq("TRY")]
        self.assertEqual(lira["Adjusted per 100"].count(), 2)
        self.assertEqual(set(lira.Source), {"Custom"})
        blob = self.download("offline_log")
        self.reopen(blob)
        self.assertIn("+4.00%", self.cards())
        self.assertTrue(any("Custom series in use" in entry.value for entry in self.app.info))
        self.app.checkbox(key="power_log_1_saved").uncheck().run()
        self.assertIn("-9.96%", self.cards())
        for key, value in (("levels","Month,TRY\ninvalid"), ("selected","GBP"), ("custom", ["Other"])):
            payload = json.loads(blob)
            payload["purchasing_power"][key] = value
            with self.assertRaises(PortfolioError):
                open_project(json.dumps(payload).encode())

    def test_invalid_file_and_disabling_adjustment_do_not_change_main_report(self):
        app = self.app
        app.query_params["demo"] = "purchasing-power"
        app.run()
        app.file_uploader(key="power_log_1_file").upload("invalid.csv", b"Month,TRY\n2024-01,0", "text/csv").run()
        self.assertFalse(self.cards())
        self.assertTrue(any("Purchasing power paused" in w.value for w in app.warning))
        self.assertIsNone(open_project(self.download("offline_log")).power)
        app.toggle(key="power_log_1").set_value(False).run()
        self.assertEqual(app.metric[0].value, "30.00%")
        self.assertFalse(self.cards())

    def test_short_demo_does_not_imply_zero_inflation(self):
        app = self.app
        app.query_params["demo"] = "international"
        app.run()
        app.toggle(key="power_log_1").set_value(True).run()
        self.assertFalse(self.cards())
        self.assertTrue(any("two completed calendar months" in row.value for row in app.info))

    def test_statement_without_optional_fx_retains_booked_cash_on_restore(self):
        app = self.app.run()
        app.radio(key="workspace").set_value("Brokerage statement").run()
        app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for name in ("fills.csv", "closes.csv", "balances.csv"):
            data = (ROOT / "examples" / "statement" / name).read_bytes()
            if name == "balances.csv":
                data = data.replace(b"2024-07-16", b"2024-09-30")
            if name == "closes.csv":
                data += b"\n2024-09-30,DEMO,120,USD,1\n2024-09-30,DEMO.IS,330,TRY,0.03\n"
            app.file_uploader(key="statement_" + name).upload(name, data, "text/csv").run()
        before = [m.value for m in app.metric]
        app.toggle(key="power_statement_0").set_value(True).run()
        self.assertIn("Real return", self.cards())
        self.assertEqual([m.value for m in app.metric], before)
        self.assertEqual(app.selectbox(key="power_statement_0_unit").options, ["USD · United States CPI", "Gold · grams"])
        saved = self.download("offline_statement")
        self.reopen(saved)
        self.assertIn("Real return", self.cards())
        self.assertEqual([m.value for m in self.app.metric], before)
