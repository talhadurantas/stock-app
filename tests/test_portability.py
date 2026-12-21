import json
import unittest
from datetime import date
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from brokers import GENERIC, IBKR, broker_rows, column_mapping, import_broker
from market_data import read_price_history
from offline import LogProject, StatementProject, open_project, save_statement_snapshot
from projects import duplicate_log, save_project, skipped_rows
from statements import read_fills
from transactions import PortfolioError, import_log


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples"
TURKISH = (EXAMPLE / "broker/turkish.csv").read_bytes()
FLEX = (EXAMPLE / "broker/flex.csv").read_bytes()
FILES = [(EXAMPLE / "statement" / file).read_bytes() for file in ("fills.csv", "closes.csv", "balances.csv")]


def convert(data, **kwargs):
    return import_broker(data, "USD", GENERIC, "Europe/Istanbul", **kwargs)


class BrokerImports(unittest.TestCase):
    def test_turkish_numbers_timestamps_fees_and_foreign_fills_match_demo(self):
        preview = convert(b"\xef\xbb\xbf" + TURKISH, comma=True)
        self.assertEqual(read_fills(preview.activity, "USD"), read_fills(FILES[0], "USD"))
        self.assertNotIn(b"ID", preview.activity)
        self.assertFalse(preview.repeated)
        with self.assertRaisesRegex(PortfolioError, "line 2"):
            convert(TURKISH)

    def test_column_mapping_explicit_offset_account_actions_and_line_numbers(self):
        data = (b"When\tSide\tSymbol\tShares\tUnit price\tCurrency\tCash amount\n"
                b"2024-07-02 15:40+02:00\tDeposit\t\t\t\tUSD\t1000\n\n"
                b"2024-07-02 15:41+02:00\tBuy\tUS\t1.25\t200\tUSD\t\n"
                b"2024-07-03 08:00+02:00\tWithdrawal\t\t\t\tUSD\t-10\n"
                b"2024-07-04 08:00+02:00\tSplit\tUS\t2\t\t\t\n")
        mapping = column_mapping(broker_rows(data)[0], GENERIC)
        self.assertIsNone(mapping["Timestamp"])
        converted = convert(data, mapping={"Timestamp": "When"})
        fills = read_fills(converted.activity, "USD")
        self.assertEqual([f.line for f in fills], [2, 4, 5, 6])
        self.assertEqual(fills[0].stamp.hour, 13)
        self.assertEqual((fills[1].quantity, fills[2].amount, fills[3].quantity), (1.25, 10, 2))
        with self.assertRaisesRegex(PortfolioError, "at most one"):
            convert(data, mapping={"Timestamp": "Side"})

    def test_flex_signed_sale_and_commissions(self):
        converted = import_broker(FLEX, "USD", IBKR, "America/New_York")
        self.assertEqual(read_fills(converted.activity, "USD")[1].quantity, 2)
        sale = read_fills(converted.activity, "USD")[1]
        self.assertEqual(sale.stamp, pd.Timestamp("2024-07-08T16:35:00Z"))
        self.assertEqual(sale.fee, 1)
        for old, new in [(b"1002,", b"1001,"), (b"STK", b"OPT"), (b"EXECUTION", b"ORDER"),
                         (b"USD,-1", b"TRY,-1"), (b"-1,USD", b"-1,TRY"), (b"-1,USD", b"1,USD"),
                         (b"-1,USD,0", b"-1,USD,-1"), (b"BUY", b"CANCELBUY")]:
            with self.subTest(new=new), self.assertRaises(PortfolioError):
                import_broker(FLEX.replace(old, new), "USD", IBKR, "America/New_York")

    def test_incomplete_or_ambiguous_exports_are_never_partially_imported(self):
        for old, new in [(b"0,03", b""), (b"DEMO.IS", b""), (b"0,50", b"NaN"), (b"22:40:00", b""),
                         (b"1.000,00", b"1,00,00"), (b";5\n", b";4\n")]:
            with self.subTest(new=new), self.assertRaises(PortfolioError):
                convert(TURKISH.replace(old, new), comma=True)
        rows = b"Time,Action,Ticker,Quantity,Price,Currency\n"
        fill = b"2024-07-02 13:30,Buy,US,1,100,USD\n"
        repeated = convert(rows + fill + fill)
        self.assertEqual(repeated.repeated, [3])
        self.assertEqual(len(read_fills(repeated.activity, "USD")), 2)
        with self.assertRaisesRegex(PortfolioError, "line 3"):
            convert(rows + fill + fill.replace(b"Buy", b"Unknown"))
        with self.assertRaisesRegex(PortfolioError, "completed"):
            convert(rows.strip() + b",Status\n" + fill.strip() + b",Cancelled")
        with self.assertRaisesRegex(PortfolioError, "unambiguous"):
            import_broker(rows + fill.replace(b"2024-07-02 13:30", b"2024-11-03 01:30"),
                          "USD", GENERIC, "America/New_York")


class ProjectTests(unittest.TestCase):
    def setUp(self):
        media = MemoryMediaFileStorage("/mock/media")
        self.media = media
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=media))

    def app(self):
        return AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=40).run()

    def download(self, app, key):
        return self.media.get_file(Path(app.download_button(key=key).proto.url).name).content

    def load(self, app, data):
        app.file_uploader(key="project_file").upload("saved.json", data, "application/json").run()
        app.button(key="open_project").click().run()
        self.assertFalse(app.exception)

    def test_yahoo_project_restores_scenario_only_prices_fx_chart_settings_and_edits_offline(self):
        log = import_log(b"Date,Action,Sell,Buy,Weights\n2024-03-04,Initial,,AAA,100\n2024-03-05,Sell,AAA,,\n")
        scenario = duplicate_log(log)
        scenario.loc[0, "Buy"] = "BBB"
        scenario.loc[1, "Skip"] = True
        cfg = dict(start_date=date(2024, 3, 5), end_date=date(2024, 3, 6), benchmark="SPY",
                   cash_rate=0., starting_cash=1000., account_currency="USD", report_currency="TRY",
                   currency_overrides="", risk_free_rate=23.)
        data = save_project(log, scenario, cfg)
        prices = pd.DataFrame({"AAA": [100, 105, 112], "BBB": [100, 100, 120], "SPY": [90, 92, 99],
                               "TRY=X": [30, 31, 32]}, index=pd.date_range("2024-03-04", periods=3))
        with patch("market_data.yf.download", return_value=pd.concat({"Close": prices}, axis=1)) as remote:
            old = self.app()
            self.load(old, data)
            old.checkbox(key="log_chart").check().run()
            old.checkbox(key="rolling_benchmark").uncheck().run()
            old.button(key="run").click().run()
            self.assertFalse(old.exception)
            remote.assert_called_once()
            saved = self.download(old, "offline_log")
            ledger = self.download(old, "ledger_csv")
        project = open_project(saved)
        self.assertIsInstance(project, LogProject)
        self.assertEqual(set(read_price_history(project.prices)), set(prices))
        self.assertEqual(skipped_rows(project.scenario), {2})
        with patch("market_data.yf.download", side_effect=AssertionError("Network disabled")) as remote:
            app = self.app()
            self.load(app, saved)
            self.assertFalse(app.error)
            self.assertTrue(app.checkbox(key="log_chart").value)
            self.assertFalse(app.checkbox(key="rolling_benchmark").value)
            self.assertEqual(app.number_input(key="hurdle_TRY").value, 23)
            self.assertEqual(app.selectbox(key="price_source").value, "Adjusted-close CSV")
            self.assertEqual(ledger, self.download(app, "ledger_csv"))
            app.number_input(key="starting_cash").set_value(2000.).run()
            app.button(key="run").click().run()
            edited = pd.read_csv(BytesIO(self.download(app, "ledger_csv")))
            self.assertEqual(edited["Scenario account: Balance"].iloc[-1], 76800)
            self.load(app, json.dumps(dict(json.loads(saved), prices="bad")).encode())
            self.assertTrue(app.error)
            self.assertEqual(app.number_input(key="starting_cash").value, 2000.)
            broken = json.loads(saved)
            broken["prices"] = broken["prices"].replace(",SPY,", ",OTHER,")
            self.load(app, json.dumps(broken).encode())
            self.assertIn("benchmark", app.error[0].value)
            self.assertEqual(app.number_input(key="starting_cash").value, 2000.)
            remote.assert_not_called()

    def test_broker_preview_statement_download_and_restore_without_source_export(self):
        with patch("market_data.yf.download", side_effect=AssertionError("Network disabled")):
            app = self.app()
            app.radio(key="workspace").set_value("Brokerage statement").run()
            app.radio(key="statement_source").set_value("Broker CSV").run()
            app.file_uploader(key="broker_activity").upload("test.csv", TURKISH, "text/csv").run()
            next(r for r in app.radio if r.label == "Number format").set_value("1.234,56").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(read_fills(self.download(app, "converted_csv"), "USD"), read_fills(FILES[0], "USD"))
            for key, content in zip(("closes.csv", "balances.csv"), FILES[1:]):
                app.file_uploader(key="statement_" + key).upload(key, content, "text/csv").run()
            self.assertFalse(app.success)
            next(c for c in app.checkbox if "Use this activity" in c.label).check().run()
            app.multiselect[0].set_value([5]).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "+21.00 USD")
            saved = self.download(app, "offline_statement")
            self.assertNotIn("İşlem No", saved.decode())
            self.assertIsInstance(open_project(saved), StatementProject)
            reopened = self.app()
            self.load(reopened, saved)
            self.assertFalse(reopened.error)
            self.assertEqual(reopened.radio(key="workspace").value, "Brokerage statement")
            self.assertEqual(reopened.multiselect[0].value, [5])
            self.assertEqual(self.download(app, "statement_ledger"), self.download(reopened, "statement_ledger"))
            reopened.multiselect[0].set_value([4, 5, 6]).run()
            self.assertEqual(reopened.metric[0].value, "+11.50 USD")
            self.load(reopened, saved)
            self.assertEqual(reopened.multiselect[0].value, [5])

    def test_rejects_bad_bundles_before_applying_them(self):
        saved = save_statement_snapshot("USD", 0., *FILES, [5], True)
        self.assertEqual(open_project(saved).skipped, [5])
        for change in ({"version": 999}, {"opening": -1}, {"skipped": [2]}, {"skipped": [3, 3]},
                       {"skipped": [True]}, {"fills.csv": "bad"}, {"balances.csv": []}, {"closes.csv": ""}):
            with self.subTest(change=change), self.assertRaises(PortfolioError):
                open_project(json.dumps(dict(json.loads(saved), **change)).encode())


if __name__ == "__main__":
    unittest.main()
