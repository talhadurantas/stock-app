"""Investor behavior uses actual executions, entry costs and observed closing prices."""

from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from behavior import log_behavior, statement_behavior
from behavior_view import export_table, timing
from currencies import Currencies
from portfolio import backtest
from statements import Fill, read_balances, read_closes, read_fills, replay_statement
from transactions import import_log, parse_log


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "statement"
HEADER = b"Date,Action,Sell,Buy,Weights,Sell %,Amount,Fee\n"
DATES = pd.date_range("2024-03-04", periods=90)


def activity(line, offset, action, shares=0., price=0., *, fx=1., fee=0., amount=0.):
    security = action in ("Buy", "Sell", "Split")
    return Fill(line, DATES[offset].tz_localize("UTC") + pd.Timedelta(minutes=line), action,
                "A" if security else "", shares, price, "USD" if fx == 1 else "TRY", fx, fee, amount)


def statement(fills, prices, *, last=None):
    closes = pd.DataFrame({"A": prices}, index=DATES[:len(prices)])
    view = replay_statement(fills, closes, 5000., DATES[len(prices) - 1 if last is None else last])
    return statement_behavior(view, fills, closes)


def log(rows, prices, *, start=0, currencies=Currencies()):
    index = pd.bdate_range("2024-03-04", periods=len(next(iter(prices.values()))))
    data = pd.DataFrame({"SPY": 100., **prices}, index=index)
    result = backtest(data, parse_log(import_log(HEADER + rows)), "SPY", index[start], index[-1],
                      0., initial_cash=1000., currencies=currencies)
    return log_behavior(result)


class RecordedBehavior(TestCase):
    def test_demo_later_price_is_distinct_from_skipping_the_sale(self):
        fills = read_fills((DEMO / "fills.csv").read_bytes(), "USD")
        prices = read_closes((DEMO / "closes.csv").read_bytes(), fills, "USD")
        end, _ = read_balances((DEMO / "balances.csv").read_bytes())
        base, alt = [replay_statement(fills, prices, 0., end, skipped=s) for s in ((), (5,))]
        report = statement_behavior(base, fills, prices)
        self.assertEqual(report.trades.Reference.tolist(), [3, 4, 5, 6])
        self.assertEqual(report.fees, 3)
        self.assertEqual(report.trades["Reversal within 7 days"].tolist(), [False, False, True, False])
        self.assertAlmostEqual(report.trades["Average entry"].iloc[-1], 9.2)
        sale = report.sale_timing(5).iloc[0]
        self.assertEqual(sale["Later date"], pd.Timestamp("2024-07-15"))
        self.assertAlmostEqual(sale["Sale vs entry (%)"], 10)
        self.assertAlmostEqual(sale["Later move (%)"], 100 * 6/110)
        self.assertEqual(sale["Change on sold quantity"], 12)
        self.assertEqual(report.sale_timing(None)["Change on sold quantity"].iloc[0], 20)
        self.assertEqual(report.sale_timing(20)["Later result"].iloc[0], "Unavailable")
        self.assertEqual(alt.returns.balance - base.returns.balance, 21)
        variant = statement_behavior(alt, fills, prices, skipped=[5])
        self.assertTrue(variant.sale_timing(5).empty)
        self.assertEqual(variant.fees, 2)
        self.assertFalse(variant.trades["Reversal within 7 days"].any())

    def test_average_cost_partial_sales_and_reopening_same_day(self):
        fills = [activity(2, 0, "Buy", 2, 10), activity(3, 1, "Buy", 6, 30),
                 activity(4, 2, "Sell", 3, 35), activity(5, 3, "Sell", 5, 20),
                 activity(6, 3, "Buy", 1, 10), activity(7, 4, "Sell", 1, 10)]
        report = statement(fills, [10, 30, 35, 8, 10, 15])
        sales = report.sale_timing(None)
        np.testing.assert_allclose(sales["Average entry"], [25, 25, 10])
        np.testing.assert_allclose(sales["Sale vs entry (%)"], [40, -20, 0])
        self.assertEqual(sales["Sale result"].tolist(), ["Gain", "Loss", "Flat"])
        self.assertEqual(sales["Position age (days)"].tolist(), [2, 3, 1])
        self.assertEqual(report.trades["Days since previous trade"].iloc[4], 0)
        self.assertTrue(report.trades["Reversal within 7 days"].iloc[4])
        self.assertEqual(report.periods.Status.tolist(), ["Position closed"])

    def test_same_day_split_after_sale_and_later_split_preserve_economic_values(self):
        fills = [activity(2, 0, "Buy", 4, 100), activity(3, 1, "Sell", 2, 110),
                 activity(4, 1, "Split", 2), activity(5, 1, "Sell", 1, 55),
                 activity(6, 3, "Split", 3)]
        history = statement(fills, [100, 55, 60, 2000], last=2)
        sales = history.sale_timing(None)
        np.testing.assert_allclose(sales.Quantity, [4, 1])
        np.testing.assert_allclose(sales.Price, [55, 55])
        np.testing.assert_allclose(sales["Average entry"], [50, 50])
        np.testing.assert_allclose(sales["Change on sold quantity"], [20, 5])
        self.assertTrue(history.periods.empty)
        self.assertEqual(history.prices.index[-1], DATES[2])

    def test_statement_currency_and_direct_fees_exclude_transfers_and_income(self):
        fills = [activity(2, 0, "Buy", 10, 100, fx=.04, fee=1),
                 activity(3, 1, "Deposit", amount=200), activity(4, 1, "Fee", amount=10),
                 activity(5, 1, "Dividend", amount=12), activity(6, 1, "Sell", 10, 110, fx=.03, fee=2)]
        report = statement(fills, [4, 3.3, 3.4])
        self.assertEqual(report.trades.Reference.tolist(), [2, 6])
        self.assertEqual(report.fees, 3)
        sale = report.sale_timing(None).iloc[0]
        self.assertAlmostEqual(sale["Sale vs entry (%)"], -17.5)
        self.assertEqual(sale["Sale result"], "Loss")

    def test_only_actual_subsequent_closes_count_after_full_exit(self):
        fills = [activity(2, 0, "Buy", 5, 100), activity(3, 1, "Sell", 5, 110)]
        prices = [100, 200, 102, np.nan, 104, 105, 106, 107, np.nan, 1500]
        history = statement(fills, prices, last=8)
        row = history.sale_timing(5).iloc[0]
        self.assertEqual(row["Later price"], 107)
        self.assertEqual(row["Later date"], DATES[7])
        self.assertEqual(row["Later result"], "Lower")
        self.assertEqual(history.sale_timing(None)["Later result"].iloc[0], "Unavailable")
        self.assertTrue(pd.isna(history.sale_timing(20)["Later price"].iloc[0]))
        self.assertEqual(statement(fills, prices, last=1).sale_timing(None)["Later result"].iloc[0], "Unavailable")

    def test_long_horizon_and_incomplete_sales_have_separate_denominators(self):
        fills = [activity(2, 0, "Buy", 5, 100), activity(3, 1, "Sell", 1, 110),
                 activity(4, 2, "Sell", 1, 115), activity(5, 60, "Sell", 1, 120)]
        history = statement(fills, [100, 110] + [115] * 60 + [100])
        self.assertEqual(history.sale_timing(60)["Later result"].tolist(), ["Higher", "Lower", "Unavailable"])
        self.assertEqual(history.sale_timing(20)["Later result"].tolist(), ["Higher", "Flat", "Unavailable"])
        self.assertEqual(history.busiest_months().tolist(), [3, 1])

    def test_missing_mark_is_neither_a_recovery_nor_proof_of_an_open_loss(self):
        report = statement([activity(2, 0, "Buy", 10, 100)], [100, 90, np.nan, 80, 100, 95, np.nan])
        self.assertEqual(report.periods["Closes below"].tolist(), [2, 1])
        np.testing.assert_allclose(report.periods["Worst vs entry (%)"], [-20, -5])
        self.assertEqual(report.periods.Status.tolist(), ["Back at cost", "No final close"])
        self.assertEqual(report.periods["Resolution date"].iloc[0], DATES[4])
        self.assertTrue(pd.isna(report.periods["Resolution date"].iloc[1]))
        self.assertIn("unknown", report.notes[0])
        held = statement([activity(2, 0, "Buy", 10, 100)], [100, 99, 90])
        self.assertEqual(held.periods.Status.tolist(), ["Still below"])

    def test_seven_calendar_days_is_inclusive_and_later_trades_are_not_reversals(self):
        report = statement([activity(2, 0, "Buy", 10, 10), activity(3, 7, "Sell", 2, 11),
                            activity(4, 15, "Buy", 2, 12)], [10] * 16)
        self.assertEqual(report.trades["Reversal within 7 days"].tolist(), [False, True, False])


class ModeledBehavior(TestCase):
    def test_identical_rebalance_is_not_a_round_trip_and_a_real_trim_keeps_original_basis(self):
        rows = (b'2024-03-04,Initial,,"A,B","50,50",,,\n2024-03-05,Rebalance,,"A,B","50,50",,,\n'
                b'2024-03-06,Rebalance,,"A,B","50,50",,,\n')
        report = log(rows, {"A": [100, 100, 200], "B": [100, 100, 100]})
        self.assertEqual(report.trades.Reference.tolist(), [1, 1, 3, 3])
        self.assertEqual(report.trades.Side.tolist(), ["Buy", "Buy", "Sell", "Buy"])
        np.testing.assert_allclose(report.trades.Quantity, [5, 5, 1.25, 2.5])
        self.assertEqual(report.trades["Average entry"].iloc[2], 100)
        self.assertEqual(report.trades["Sale vs entry (%)"].iloc[2], 100)
        self.assertEqual(report.busiest_months().tolist(), [2])

    def test_pre_chart_purchase_establishes_cost_but_is_excluded_from_counts(self):
        rows = (b"2024-03-04,Initial,,A,50,,,10\n2024-03-05,Deposit,,,,,200,4\n"
                b"2024-03-06,Sell,A,,,50,,2\n2024-03-07,Fee,,,,,10,\n")
        report = log(rows, {"A": [100, 80, 75, 80]}, start=2)
        self.assertEqual(report.fees, 2)
        self.assertEqual(len(report.trades), 1)
        self.assertFalse(report.trades["Reversal within 7 days"].iloc[0])
        sale = report.sale_timing(None).iloc[0]
        self.assertEqual(sale["Position age (days)"], 2)
        self.assertEqual(sale["Sale vs entry (%)"], -25)
        self.assertEqual(report.periods["Closes below"].tolist(), [2])
        self.assertEqual(report.periods["First below"].iloc[0], DATES[2])

    def test_account_and_quote_exchange_rates_are_counted_once(self):
        rows = b'2024-03-04,Initial,,"A,B.IS","40,40",,,\n2024-03-05,Sell,"A,B.IS",,,,,3\n'
        prices = {"A": [100, 110, 120], "B.IS": [100, 120, 125], "TRY=X": [10., 20., 30.]}
        usd = log(rows, prices).sale_timing(None)
        lira = log(rows, prices, currencies=Currencies("USD", "TRY"))
        self.assertEqual(usd.Ticker.tolist(), ["B.IS", "A"])  # Istanbul executes first.
        np.testing.assert_allclose(usd["Sale vs entry (%)"], [-40, 10])
        np.testing.assert_allclose(lira.sale_timing(None)["Sale vs entry (%)"], [20, 120])
        self.assertEqual(lira.fees, 60)
        self.assertEqual(lira.trades.Reference.nunique(), 2)

    def test_partially_filled_switch_counts_only_its_executed_leg(self):
        rows = b"2024-03-04,Initial,,A,100,,,\n2024-03-05,Sell & Buy,A,B.IS,100,,,2\n"
        prices = {"A": [100, 110, 120], "B.IS": [10, 10, 10], "TRY=X": [10., 10., 10.]}
        partial = log(rows, {t: p[:2] for t, p in prices.items()})
        self.assertEqual(partial.trades.Ticker.tolist(), ["A", "A"])
        self.assertTrue(partial.notes)
        complete = log(rows, prices)
        self.assertEqual(complete.trades.Ticker.tolist(), ["A", "A", "B.IS"])
        self.assertEqual(complete.trades.Date.tolist(), DATES[:3].tolist())
        self.assertEqual(complete.fees, 2)
        self.assertEqual(complete.busiest_months().sum(), 2)

    def test_empty_opening_and_unfilled_buys_do_not_create_trades(self):
        cash = log(b"2024-03-04,Initial,,,,,,\n2024-03-05,Withdrawal,,,,,100,\n", {"SPY": [100, 100]})
        self.assertTrue(cash.trades.empty)
        self.assertTrue(cash.sale_timing(5).empty)
        self.assertTrue(cash.busiest_months().empty)
        full = log(b"2024-03-04,Initial,,A,100,,,\n2024-03-05,Buy,,B,100,,,\n",
                   {"A": [10, 10], "B": [11, 12]})
        self.assertEqual(full.trades.Ticker.tolist(), ["A"])

    def test_real_sale_then_repurchase_on_same_close_remain_distinct(self):
        rows = b"2024-03-04,Initial,,A,100,,,\n2024-03-05,Sell,A,,,,,\n2024-03-05,Buy,,A,100,,,\n"
        report = log(rows, {"A": [100, 95, 96]})
        self.assertEqual(report.trades.Reference.tolist(), [1, 2, 3])
        np.testing.assert_allclose(report.trades["Average entry"], [100, 100, 95])
        self.assertEqual(report.trades["Reversal within 7 days"].tolist(), [False, True, True])
        self.assertTrue(report.periods.empty)


class BehaviorInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected quote request")))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
        self.app.button(key="offline_demo").click().run()

    def panel(self):
        self.assertFalse(self.app.exception)
        return next((h.proto.body for h in self.app.get("html") if '<section class="pv-behavior"' in h.proto.body), "")

    def topic(self, name):
        self.app.radio(key="behavior_fills_topic").set_value(name).run()
        return self.panel()

    def downloaded(self):
        path = Path(self.app.download_button(key="behavior_fills_csv").proto.url)
        return pd.read_csv(BytesIO(self.media.get_file(path.name).content))

    def test_observed_horizon_coverage_and_final_date(self):
        self.assertIn("One sale above cost", self.panel())
        self.assertIn("+5.45%", self.panel())
        self.assertEqual(self.downloaded().Line.tolist(), [5])
        self.assertEqual(self.downloaded()["Later date"].tolist(), ["2024-07-15"])
        self.app.selectbox(key="behavior_fills_original_horizon").select("20 closes later").run()
        self.assertIn("No sale has a later price", self.panel())
        self.assertTrue(self.downloaded()["Later move (%)"].isna().all())
        self.app.selectbox(key="behavior_fills_original_horizon").select("Final close").run()
        self.assertIn("+9.09%", self.panel())
        self.assertEqual(self.downloaded().Interval.tolist(), ["Final close"])
        self.assertEqual(self.app.metric[0].value, "+21.00 USD")

    def test_other_history_updates_without_changing_risk_attribution_lab_or_skips(self):
        app = self.app
        app.button(key="lab_fills_run").click().run()
        self.assertIn("1 period below average entry", self.topic("Below cost"))
        self.assertEqual(self.downloaded().Status.tolist(), ["Back at cost"])
        self.assertIn("4 fills across 4 trading days", self.topic("Trading pace"))
        original = self.downloaded()
        self.assertEqual(original["Reversal within 7 days"].sum(), 1)
        app.toggle(key="behavior_fills_alternative").set_value(True).run()
        self.assertIn("3 fills across 3 trading days", self.panel())
        self.assertEqual(self.downloaded().Line.tolist(), [3, 4, 6])
        self.assertEqual(self.downloaded().History.unique().tolist(), ["What-if"])
        self.assertIn("No sales", self.topic("Sale timing"))
        app.button(key="demo_trade_4").click().run()
        self.assertIn("+5.45%", self.panel())
        self.assertEqual(app.multiselect[0].value, [4])
        self.assertEqual(app.radio(key="attribution_fills_history").value, "Original")
        self.assertFalse(app.toggle(key="risk_fills_alternative").value)
        self.assertEqual(len(app.session_state["lab_fills_history"]), 1)
        app.multiselect[0].set_value([]).run()
        self.topic("Trading pace")
        pd.testing.assert_frame_equal(self.downloaded(), original)

    def test_unreconciled_holdings_do_not_produce_behavioral_claims_or_exports(self):
        app = self.app
        app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for name in ("fills.csv", "closes.csv", "balances.csv"):
            contents = (DEMO / name).read_bytes().replace(b"Holding,DEMO,2", b"Holding,DEMO,3")
            app.file_uploader(key="statement_" + name).upload(name, contents, "text/csv").run()
        self.assertFalse(self.panel())
        self.assertTrue(any("reviewing trading behavior" in item.value for item in app.info))
        self.assertFalse(any(b.key == "behavior_fills_csv" for b in app.download_button))

    def test_selection_does_not_change_the_count_and_unsafe_labels_remain_text(self):
        report = statement([activity(2, 0, "Buy", 5, 10), activity(3, 1, "Sell", 1, 12),
                            activity(4, 2, "Sell", 1, 20)], [10, 12, 20, 18, 20, 18, 15, 10])
        ticker = "=<b>name</b>"
        report.trades["Ticker"] = ticker
        report.prices = report.prices.rename(columns={"A": ticker})
        selections = ["5 closes later", ticker + " · Line 3 · 5 Mar 2024"]
        with patch("behavior_view.st.grid"), patch("behavior_view.st.selectbox", side_effect=selections), \
             patch("behavior_view.st.html") as html, patch("behavior_view.st.caption"):
            table = timing(report, "Line", "sample", "USD")
        fragment = html.call_args.args[0]
        self.assertIn("1 of 2 sales above cost", fragment)
        self.assertIn("&lt;b&gt;name&lt;/b&gt;", fragment)
        self.assertNotIn("<b>name</b>", fragment)
        exported = export_table(table, report, "Sale timing", "Original", "USD", "Line")
        self.assertEqual(exported.Ticker.tolist(), ["'" + ticker] * 2)
        self.assertEqual(table.Ticker.tolist(), [ticker] * 2)
