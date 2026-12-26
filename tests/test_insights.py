"""The narrative, the charts, and the downloadable report must describe the same account."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from cashflows import AccountReturn
from decision_view import auto_compare
from decisions import statement_decisions
from insight_view import report_html
from insights import build_report, price_context, trade_insight
from statements import Fill, read_balances, read_closes, read_fills, replay_statement


ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "examples" / "statement"
DAYS = pd.date_range("2024-03-04", periods=5)


def fixture():
    fills = read_fills((FILES / "fills.csv").read_bytes(), "USD")
    closes = read_closes((FILES / "closes.csv").read_bytes(), fills, "USD")
    end, _ = read_balances((FILES / "balances.csv").read_bytes())
    original = replay_statement(fills, closes, 0, end)
    return fills, closes, end, original


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.account = AccountReturn(1470., 1500., 2., float("nan"), DAYS[0], DAYS[-1])
        self.curve = pd.Series([100, 101, 93, 95, 98], index=DAYS)

    def test_demo_matches_the_real_trade_and_recovery_dates(self):
        fills, closes, end, original = fixture()
        table = statement_decisions(fills, closes, 0, original)
        report = build_report(original.returns, original.daily["Performance per 100"], "USD", table,
                              price_note=lambda n: price_context(n, fills, closes, end, "USD"))
        self.assertEqual(report.outcome.headline, "67.50 USD gain")
        self.assertIn("6.75%", report.outcome.detail)
        self.assertEqual(report.risk.headline, "2.27%")
        self.assertIn("8 Jul 2024 high", report.risk.detail)
        self.assertIn("low on 10 Jul 2024", report.risk.detail)
        self.assertIn("recovered by 11 Jul 2024", report.risk.detail)
        self.assertIn("Line 5", report.decision.headline)
        self.assertIn("120.00 USD, above the sale price of 110.00 USD", report.decision.detail)
        self.assertIn("21.00 USD more", report.decision.detail)
        self.assertIn("4.75% instead of 2.27%", report.decision.detail)
        for part in ("3 of 4", "1,088.50 USD", "fees saved 1.00 USD", "2.48 percentage points"):
            self.assertIn(part, report.as_text())

    def test_cash_flows_do_not_become_profit_and_windows_are_separate(self):
        curve = pd.Series([100, 100, 105], index=DAYS[2:])
        report = build_report(self.account, curve, "TRY", pd.DataFrame(), benchmark=("SPY", 7., True))
        self.assertEqual(report.outcome.headline, "30.00 TRY loss")
        self.assertIn("5.00%", report.outcome.detail)
        self.assertIn("2.00 percentage points below SPY", report.outcome.detail)
        self.assertIn("since 4 Mar 2024", report.outcome.detail)
        self.assertIn("6 Mar 2024", report.period)
        self.assertEqual(report.risk.headline, "0.00%")
        self.assertEqual(report.decision.headline, "No trades to compare")
        withdrawn = replace(self.account, balance=0., contributed=-70.)
        report = build_report(withdrawn, curve, "TRY", pd.DataFrame())
        self.assertEqual(report.outcome.headline, "70.00 TRY gain")
        self.assertIn("net withdrawals of 70.00 TRY", report.outcome.detail)
        self.assertNotIn("nan", report.as_text().lower())

    def test_opening_drop_unrecovered_drawdown_and_single_close(self):
        curve = pd.Series([97, 93, 95, 98, 99], index=DAYS)
        report = build_report(self.account, curve, "USD", None, benchmark=("SPY", 10., False))
        self.assertEqual(report.risk.headline, "7.00%")
        self.assertIn("opening level", report.risk.detail)
        self.assertIn("not recovered", report.risk.detail)
        self.assertNotIn("SPY", report.outcome.detail)
        self.assertIn("lacks a fresh close", report.as_text())
        self.assertIn("Rank trades", report.as_text())
        self.assertNotIn("Largest trade effect", report.as_text())
        one = build_report(self.account, self.curve.iloc[:1], "USD", pd.DataFrame())
        self.assertIn("one closing value", one.risk.detail)
        empty = build_report(replace(self.account, balance=0, contributed=0), self.curve.iloc[:1],
                             "USD", pd.DataFrame(), funded=False)
        self.assertNotIn("%", empty.as_text())
        self.assertIn("No funded close", empty.risk.headline)

    def test_absolute_effect_exclusions_ties_and_signs(self):
        fills, closes, end, original = fixture()
        rows = statement_decisions(fills, closes, 0, original)
        rows.loc[rows.Line == 5, "Status"] = "Estimate"
        item, evidence = trade_insight(rows, 2.27, "USD", False)
        self.assertIn("Line 4", item.headline)
        self.assertIn("8.50 USD less", item.detail)
        self.assertIn("deeper at 2.56%", item.detail)
        self.assertIn("2 of 4", evidence[0][1])
        rows.loc[rows.Line == 6, "Impact"] = -8.5
        self.assertIn("Joint", trade_insight(rows, 2.27, "USD", False)[0].title)
        rows["Impact"] = -1e-11
        self.assertIn("No material", trade_insight(rows, 2.27, "USD", False)[0].headline)
        rows["Status"] = "Unavailable"
        self.assertIn("No reliable", trade_insight(rows, 2.27, "USD", False)[0].headline)

    def test_ignore_unverified_accounts_and_escape_upload_text(self):
        fills, closes, end, original = fixture()
        rows = statement_decisions(fills, closes, 0, original)
        for settings in ({"stale": True}, {"reconciled": False}):
            report = build_report(self.account, self.curve, "USD", rows, **settings)
            self.assertTrue(report.warning)
            self.assertIn("Check the account", report.decision.headline)
            self.assertNotIn("Line 5", report.as_text())
        rows["Trade"] = "<script>untrusted()</script>"
        html = report_html(build_report(self.account, self.curve, "USD", rows, pending=(2,)))
        self.assertIn("pending", html)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_quote_context_uses_both_fx_rates_and_suppresses_split_distortion(self):
        fills, closes, end, _ = fixture()
        self.assertIn("9.90 USD, above the purchase price of 9.00 USD",
                      price_context(4, fills, closes, end, "USD"))
        fills.append(Fill(7, end.tz_localize("UTC"), "Split", "DEMO.IS", 2))
        self.assertEqual(price_context(4, fills, closes, end, "USD"), "")
        self.assertEqual(price_context(5, fills, closes, end + pd.Timedelta(days=1), "USD"), "")

    def test_large_histories_defer_all_trade_replays(self):
        self.assertTrue(auto_compare(4, 3500, 6, 4))
        self.assertFalse(auto_compare(41, 5, 1, 41))
        self.assertFalse(auto_compare(10, 4000, 1, 10))
        self.assertFalse(auto_compare(2, 2000, 100, 2))


def card(app):
    return next(h.proto.body for h in app.get("html") if h.proto.body.startswith('<section id="portfolio-insights"'))


class InterfaceTests(unittest.TestCase):
    def test_statement_report_download_is_stable_across_scenarios_and_uses_no_network(self):
        media = MemoryMediaFileStorage("/mock/media")
        with (patch("market_data.yf.download", side_effect=AssertionError("Unexpected fetch")),
              patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=media),
              patch("statement_view.statement_decisions", wraps=statement_decisions) as comparisons):
            app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
            app.button(key="offline_demo").click().run()
            self.assertFalse(app.exception)
            before = card(app)
            self.assertIn("21.00 USD more", before)
            app.button(key="demo_trade_4").click().run()
            self.assertEqual(app.metric[0].value, "-8.50 USD")
            self.assertEqual(card(app), before)
            app.radio(key="statement_measure").set_value("Performance per 100").run()
            self.assertEqual(card(app), before)
            comparisons.assert_called_once()
            path = app.download_button(key="statement_insights").proto.url
            text = media.get_file(Path(path).name).content.decode()
            self.assertIn("67.50 USD gain", text)
            self.assertIn("4.75% instead of 2.27%", text)

    def test_explicit_ranking_populates_deferred_insights_once_and_resets_with_changed_prices(self):
        with (patch("statement_view.auto_compare", return_value=False),
              patch("statement_view.statement_decisions", wraps=statement_decisions) as comparisons):
            app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
            app.radio(key="workspace").set_value("Brokerage statement").run()
            comparisons.assert_called_once()  # Opening this workspace shows the bundled demo first.
            app.radio(key="statement_source").set_value("Upload my CSVs").run()
            comparisons.reset_mock()
            for name in ("fills.csv", "closes.csv", "balances.csv"):
                app.file_uploader(key="statement_"+name).upload(name, (FILES / name).read_bytes(), "text/csv").run()
            self.assertIn("Rank trades", card(app))
            comparisons.assert_not_called()
            self.assertIn("67.50 USD gain", card(app))
            app.button(key="rank_fills").click().run()
            self.assertIn("Line 5", card(app))
            app.multiselect[0].set_value([4]).run()
            self.assertIn("21.00 USD more", card(app))
            prices = (FILES / "closes.csv").read_bytes().replace(b"DEMO,120,", b"DEMO,115,")
            app.file_uploader(key="statement_closes.csv").upload("new.csv", prices, "text/csv").run()
            self.assertIn("57.50 USD gain", card(app))
            self.assertNotIn("Line 5", card(app))
            self.assertIn("Rank trades", card(app))
            comparisons.assert_called_once()
