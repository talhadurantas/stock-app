"""Regression checks for exact-fill and percentage-based experiments."""

from datetime import date
from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from lab import Experiment, eligible_orders, log_trial, statement_dates, statement_trial, trial
from portfolio import backtest
from statements import Fill, read_balances, read_closes, read_fills, replay_statement
from transactions import PortfolioError, import_log, parse_log


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "statement"
DAYS = pd.date_range("2024-03-04", periods=5)
LOG = b"Date,Action,Sell,Buy,Weights,Sell %,Amount,Fee\n"


class StatementExperiments(TestCase):
    def setUp(self):
        self.fills = read_fills((DEMO / "fills.csv").read_bytes(), "USD")
        self.closes = read_closes((DEMO / "closes.csv").read_bytes(), self.fills, "USD")
        self.end, _ = read_balances((DEMO / "balances.csv").read_bytes())
        self.original = replay_statement(self.fills, self.closes, 0, self.end)

    def run_edit(self, row, kind, date=None, size=None):
        return statement_trial(self.original, self.fills, self.closes, 0, "USD",
                               Experiment(row, kind, pd.Timestamp(date) if date else None, size))

    def test_four_paths_against_known_cash_and_share_changes(self):
        starting = self.original.daily.copy()
        early = self.run_edit(5, "move", "2024-07-05")
        later = self.run_edit(3, "move", "2024-07-03")
        small = self.run_edit(5, "size", size=1)
        hold = self.run_edit(5, "hold")
        self.assertEqual(early.balance.iloc[-1], 1067.5 + 2 * (104 - 110))
        self.assertEqual(later.balance.iloc[-1], 1067.5 - 4 * (102 - 100))
        self.assertEqual(small.balance.iloc[-1], 1067.5 + (120 - 110))
        self.assertEqual(hold.balance.iloc[-1], 1067.5 + 2 * (120 - 110) + 1)
        self.assertEqual([r.fees for r in (early, later, small, hold)], [3, 3, 3, 2])
        self.assertAlmostEqual(hold.drop, 4.75, places=2)
        self.assertAlmostEqual(trial(self.original).drop, 2.27, places=2)
        pd.testing.assert_frame_equal(starting, self.original.daily)
        self.assertEqual(self.original.holdings, {"DEMO": 2, "DEMO.IS": 15})

    def test_foreign_close_uses_its_own_fx_once(self):
        self.closes.at[pd.Timestamp("2024-07-05"), "DEMO.IS"] = 307 * .04
        moved = self.run_edit(4, "move", "2024-07-05")
        self.assertAlmostEqual(moved.balance.iloc[-1], 1067.5 + 10 * (300 * .03 - 307 * .04))
        self.assertIn("12.2800 USD", moved.execution)

    def test_distinct_observed_closes_only_and_conflicting_orders(self):
        available = statement_dates(self.original, self.closes, self.fills[3])
        self.assertNotIn(pd.Timestamp("2024-07-04"), available)
        for date in ("2024-07-04", "2024-07-08", "2024-07-17", "2024-07-01"):
            with self.assertRaisesRegex(PortfolioError, "supplied close"):
                self.run_edit(5, "move", date)
        for edit in (Experiment(5, "size", size=5), Experiment(3, "size", size=1),
                     Experiment(3, "move", date=pd.Timestamp("2024-07-08"))):
            with self.assertRaisesRegex(PortfolioError, "line 5.*insufficient"):
                statement_trial(self.original, self.fills, self.closes, 0, "USD", edit)
        for qty in (0., -1., float("inf"), float("nan"), 2.):
            with self.assertRaisesRegex(PortfolioError, "share count"):
                self.run_edit(5, "size", size=qty)
        with self.assertRaises(PortfolioError):
            self.run_edit(2, "hold")
        with self.assertRaises(PortfolioError):
            self.run_edit(3, "hold")

    def test_moving_first_fill_keeps_funding_and_split_adjusted_quantity(self):
        fills = [Fill(2, DAYS[0].tz_localize("UTC"), "Buy", "A", 4, 100, "USD"),
                 Fill(3, DAYS[1].tz_localize("UTC"), "Split", "A", 2),
                 Fill(4, DAYS[3].tz_localize("UTC"), "Sell", "A", 2, 60, "USD")]
        prices = pd.DataFrame({"A": [100, 50, 55, 60, 60]}, index=DAYS)
        initial = replay_statement(fills, prices, 500., DAYS[-1])
        for row, day, expected, quantity in [(2, DAYS[1], 580, 8), (4, DAYS[0], 560, 1)]:
            result = statement_trial(initial, fills, prices, 500., "USD", Experiment(row, "move", day))
            self.assertEqual(result.balance.iloc[-1], expected)
            self.assertEqual(result.balance.iloc[0], 500)
            self.assertEqual(list(result.balance.index), list(DAYS))
            self.assertIn(f"{quantity} share", result.execution)
            self.assertIn("splits", result.execution)

    def test_scenario_only_stale_holding_is_flagged(self):
        fills = [Fill(2, DAYS[0].tz_localize("UTC"), "Buy", "A", 1, 100, "USD"),
                 Fill(3, DAYS[1].tz_localize("UTC"), "Sell", "A", 1, 105, "USD")]
        prices = pd.DataFrame({"A": [100, 105]}, index=DAYS[:2])
        initial = replay_statement(fills, prices, 100., DAYS[-1])
        self.assertFalse(trial(initial).estimated)
        self.assertTrue(statement_trial(initial, fills, prices, 100., "USD", Experiment(3, "hold")).estimated)


def model(rows, **quotes):
    prices = pd.DataFrame({"SPY": 100, **quotes}, index=DAYS)
    return backtest(prices, parse_log(import_log(LOG + rows)), "SPY", DAYS[0], DAYS[-1], 0, initial_cash=1000.)


class ModeledExperiments(TestCase):
    def test_changed_order_uses_cached_quotes_keeps_funding_and_recomputes_later_sales(self):
        source = model(b"2024-03-04,Initial,,A,100,,,\n2024-03-07,Sell,A,,,50,,2\n",
                       A=[100, 80, 105, 110, 120])
        with patch("market_data.yf.download", side_effect=AssertionError("Unexpected fetch")):
            early = log_trial(source, Experiment(2, "move", DAYS[2]))
            late = log_trial(source, Experiment(1, "move", DAYS[1]))
            hold = log_trial(source, Experiment(2, "hold"))
            sale = log_trial(source, Experiment(2, "size", size=25, leg=("Sell", "A")))
            buy = log_trial(source, Experiment(1, "size", size=50, leg=("Buy", "A")))
        self.assertEqual(early.balance.iloc[-1], 5 * 105 + 5 * 120 - 2)
        self.assertEqual(late.balance.iloc[0], 1000)
        self.assertAlmostEqual(late.balance.iloc[-1], 1000 / 80 * 115 - 2)
        self.assertEqual(hold.balance.iloc[-1], 1200)
        self.assertEqual(sale.balance.iloc[-1], 2.5 * 110 + 7.5 * 120 - 2)
        self.assertEqual(buy.balance.iloc[-1], 500 + 5 * 115 - 2)
        self.assertEqual(source.returns.balance, 1148)
        self.assertEqual(source.trades[0].fractions, (1.,))
        with self.assertRaisesRegex(PortfolioError, "unheld"):
            log_trial(source, Experiment(1, "move", DAYS[-1]))

    def test_invalid_weights_and_missing_prices_are_not_silently_rebalanced(self):
        rows = b'2024-03-04,Initial,,"A,B","50,50",,,\n'
        source = model(rows, A=[100, None, 100, 100, 120], B=100)
        for weight in (0, 50, 51, 101):
            with self.assertRaises(PortfolioError):
                log_trial(source, Experiment(1, "size", size=weight, leg=("Buy", "A")))
        with self.assertRaisesRegex(PortfolioError, "no fresh adjusted close"):
            log_trial(source, Experiment(1, "move", DAYS[1]))
        smaller = log_trial(source, Experiment(1, "size", size=25, leg=("Buy", "A")))
        self.assertAlmostEqual(smaller.balance.iloc[-1], 1050)

    def test_cross_market_switch_moves_as_a_unit_and_rejects_pending_legs(self):
        source = model(b"2024-03-04,Initial,,US,100,,,\n2024-03-06,Sell & Buy,US,TR.IS,100,,,1\n",
                       US=[100, 110, 120, 140, 150], **{"TR.IS": 100, "TRY=X": 1})
        result = log_trial(source, Experiment(2, "move", DAYS[1]))
        self.assertIn("5 Mar 2024, 6 Mar 2024", result.execution)
        self.assertAlmostEqual(result.balance.iloc[-1], 1099)
        with self.assertRaisesRegex(PortfolioError, "pending"):
            log_trial(source, Experiment(2, "move", DAYS[-1]))
        self.assertEqual(log_trial(source, Experiment(2, "hold")).balance.iloc[-1], 1500)

    def test_cash_unexecuted_and_partial_instructions_are_excluded(self):
        source = model(b"2024-03-04,Initial,,,,,,\n2024-03-05,Buy,,A,100,,,\n"
                       b"2024-03-06,Buy,,A,100,,,\n2024-03-08,Sell & Buy,A,B.IS,100,,,\n",
                       A=100, **{"B.IS": 100, "TRY=X": 1})
        self.assertEqual(list(eligible_orders(source)), [2])
        with self.assertRaises(PortfolioError):
            log_trial(source, Experiment(4, "hold"))


class LabInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()

    def test_log_trials_are_independent_of_the_editor_and_reset_on_analysis(self):
        app = self.app
        app.radio(key="workspace").set_value("Transaction log").run()
        rows = LOG + b"2024-03-04,Initial,,A,100,,,\n2024-03-07,Sell,A,,,50,,2\n"
        app.file_uploader(key="csv_file").upload("lab.csv", rows, "text/csv").run()
        app.button(key="import_log").click().run()
        app.number_input(key="starting_cash").set_value(1000.)
        app.number_input(key="cash_rate").set_value(0.)
        app.date_input(key="start_date").set_value(date(2024, 3, 4))
        app.date_input(key="end_date").set_value(date(2024, 3, 8))
        prices = pd.DataFrame({"A": [100, 80, 105, 110, 120], "SPY": 100}, index=DAYS)
        with patch("market_data.yf.download", return_value=pd.concat({"Close": prices}, axis=1)):
            app.button(key="run").click().run()
            app.button(key="lab_log_run").click().run()
            app.radio(key="lab_log_2_action").set_value("Change size").run()
            app.button(key="lab_log_run").click().run()
            self.assertFalse(app.exception)
            history = app.session_state["lab_log_history"]
            self.assertEqual([t.balance.iloc[-1] for t in history.values()], [1123, 1173])
            self.assertEqual(app.data_editor[0].value.iloc[1]["Sell %"], "50")
            app.button(key="run").click().run()
            self.assertFalse(app.session_state["lab_log_history"])

    def test_only_five_distinct_experiments_are_retained(self):
        app = self.app
        app.button(key="offline_demo").click().run()
        app.radio(key="lab_fills_5_action").set_value("Change size").run()
        for qty in (.5, 1., 1.5, 2.5, 3., 3.5, 1.):
            app.number_input(key="lab_fills_5_size").set_value(qty)
            app.button(key="lab_fills_run").click().run()
        self.assertEqual([e.size for e in app.session_state["lab_fills_history"]], [1.5, 2.5, 3., 3.5, 1.])

    def test_demo_can_compare_download_and_clear_without_changing_the_saved_selection(self):
        app = self.app
        app.button(key="offline_demo").click().run()
        app.button(key="lab_fills_run").click().run()
        self.assertFalse(app.exception)
        app.radio(key="lab_fills_5_action").set_value("Change size").run()
        app.button(key="lab_fills_run").click().run()
        app.radio(key="lab_fills_5_action").set_value("Hold instead").run()
        app.button(key="lab_fills_run").click().run()
        app.selectbox(key="lab_fills_trade").select(3).run()
        self.assertEqual(app.radio(key="lab_fills_3_action").value, "Buy later")
        app.button(key="lab_fills_run").click().run()
        app.button(key="demo_trade_4").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect[0].value, [4])
        self.assertEqual(app.metric[0].value, "-8.50 USD")
        url = app.download_button(key="lab_fills_download").proto.url
        table = pd.read_csv(BytesIO(self.media.get_file(Path(url).name).content))
        self.assertEqual(table["Change (USD)"].tolist(), [0, -8, 21, 10, -12])
        app.button(key="lab_fills_clear").click().run()
        self.assertFalse(app.session_state["lab_fills_history"])
        self.assertEqual(app.multiselect[0].value, [4])

    def test_source_change_discards_history_and_invalid_order_shows_reason(self):
        app = self.app
        app.button(key="offline_demo").click().run()
        app.button(key="lab_fills_run").click().run()
        app.radio(key="lab_fills_5_action").set_value("Change size").run()
        app.number_input(key="lab_fills_5_size").set_value(7.)
        app.button(key="lab_fills_run").click().run()
        self.assertIn("insufficient", app.warning[0].value)
        self.assertEqual(len(app.session_state["lab_fills_history"]), 1)
        app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for name in ("fills.csv", "closes.csv", "balances.csv"):
            app.file_uploader(key="statement_"+name).upload(name, (DEMO / name).read_bytes(), "text/csv").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.session_state["lab_fills_history"])
        self.assertEqual(app.multiselect[0].value, [])
