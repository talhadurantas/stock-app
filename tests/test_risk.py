"""Independent examples for closing weights, synchronized returns and decline episodes."""

from datetime import date
from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from analytics import drawdown
from currencies import Currencies
from portfolio import backtest
from risk import RiskHistory, correlations, recovery_periods, risk_history, stress_test, stress_windows
from risk_view import export_table
from statements import Fill, read_balances, read_closes, read_fills, replay_statement
from transactions import import_log, parse_log


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "statement"
DAYS = pd.bdate_range("2024-03-04", periods=8)


def demo(skipped=()):
    fills = read_fills((DEMO / "fills.csv").read_bytes(), "USD")
    prices = read_closes((DEMO / "closes.csv").read_bytes(), fills, "USD")
    end, _ = read_balances((DEMO / "balances.csv").read_bytes())
    result = replay_statement(fills, prices, 0, end, skipped=skipped)
    return risk_history(result, closes=prices, fills=fills)


def log(rows, quotes, *, start=0, currency="USD", opening=1000):
    trades = parse_log(import_log(b"Date,Action,Sell,Buy,Weights,Sell %,Amount,Fee\n" + rows))
    data = pd.DataFrame({"SPY": 100, **quotes}, index=DAYS[:len(next(iter(quotes.values())))])
    view = backtest(data, trades, "SPY", DAYS[start], data.index[-1], 0, initial_cash=opening,
                    currencies=Currencies("USD", currency))
    return risk_history(view)


class ClosingRisk(TestCase):
    def test_demo_concentration_distinguishes_security_weights_from_cash(self):
        view = demo()
        mix, count = view.concentration()
        np.testing.assert_allclose(mix.Amount, [240, 148.5, 679])
        np.testing.assert_allclose(mix["Account (%)"], np.array([240, 148.5, 679]) / 1067.5 * 100)
        np.testing.assert_allclose(mix["Invested (%)"], [240/388.5*100, 148.5/388.5*100, np.nan])
        self.assertAlmostEqual(count, 388.5**2 / (240**2 + 148.5**2))
        self.assertAlmostEqual(demo([5]).amounts.DEMO, 480)
        self.assertAlmostEqual(view.balance, 1067.5)

    def test_cropped_log_uses_final_money_ignores_sold_stocks_and_prefunding_prices(self):
        rows = (b'2024-03-04,Initial,,"A,B","50,25",,,\n'
                b'2024-03-05,Deposit,,,,,200,\n2024-03-06,Sell,B,,,,,\n')
        view = log(rows, {"A": [10, 12, 14, 15], "B": [5, 6, 7, 8]}, start=1)
        np.testing.assert_allclose(view.amounts, [750, 800])
        self.assertEqual(view.prices.index[0], DAYS[1])
        self.assertEqual(view.prices.columns.tolist(), ["A", "Cash"])
        self.assertAlmostEqual(view.concentration()[1], 1.)
        self.assertEqual(view.curve.iloc[0], 100.)

    def test_reporting_currency_covers_cash_and_does_not_translate_local_stock_twice(self):
        view = log(b'2024-03-04,Initial,,"A,B.IS","30,40",,,\n',
                   {"A": [10, 11], "B.IS": [50, 50], "TRY=X": [10, 12]}, currency="TRY")
        effects, actual = stress_test(view, DAYS[0], DAYS[1])
        np.testing.assert_allclose(effects.loc[["A", "B.IS", "Cash"], "Amount"], [3960, 4000, 3600])
        np.testing.assert_allclose(effects.loc[["A", "B.IS", "Cash"], "Market move (%)"], [32, 0, 20], atol=1e-11)
        self.assertAlmostEqual(effects.Effect.sum(), 3960 * .32 + 3600 * .2)
        self.assertAlmostEqual(actual, 15.6)

    def test_empty_or_cash_only_book_has_no_stock_count(self):
        for opening in (0., 100.):
            history = log(b"2024-03-04,Initial,,,,,,\n", {"SPY": [100, 100]}, opening=opening)
            table, count = history.concentration()
            self.assertTrue(np.isnan(count))
            self.assertEqual(history.funded, bool(opening))
            self.assertEqual(table.Amount.tolist(), [opening])
            self.assertTrue(correlations(history.prices).empty)
            if not opening:
                self.assertIsNone(stress_test(history, DAYS[0], DAYS[1]))
                self.assertTrue(table["Account (%)"].isna().all())

    def test_recorded_split_is_neutral_and_later_marks_are_outside_the_window(self):
        trade = Fill(2, DAYS[0].tz_localize("UTC"), "Buy", "A", 4, 100, "USD")
        split = Fill(3, DAYS[2].tz_localize("UTC"), "Split", "A", 2)
        later = Fill(4, DAYS[4].tz_localize("UTC"), "Split", "A", 10)
        fills = [trade, split, later]
        prices = pd.DataFrame({"A": [100, 110, 55, 50, 500]}, index=DAYS[:5])
        result = replay_statement(fills, prices, 1000, DAYS[3])
        history = risk_history(result, closes=prices, fills=fills)
        np.testing.assert_allclose(history.prices.A, [50, 55, 55, 50])
        np.testing.assert_allclose(prices.A, [100, 110, 55, 50, 500])
        effects, actual = stress_test(history, DAYS[1], DAYS[2])
        self.assertEqual(effects.Effect.sum(), 0)
        self.assertEqual(actual, 0)
        self.assertIsNone(stress_test(history, DAYS[1], DAYS[4]))

    def test_carried_end_is_labeled_and_missing_quotes_never_become_flat_moves(self):
        view = log(b'2024-03-04,Initial,,"A,B","50,50",,,\n',
                   {"A": [10, 8, np.nan], "B": [10, np.nan, 100]})
        self.assertIn("Estimated", view.notes[0])
        self.assertEqual(view.prices.dropna().index.tolist(), [DAYS[0]])
        self.assertEqual(stress_windows(view, view.prices.dropna(), recovery_periods(view.curve)), {})
        self.assertIsNone(stress_test(view, DAYS[0], DAYS[2]))
        self.assertTrue(pd.isna(correlations(view.prices).Correlation.iloc[0]))


class JointReturns(TestCase):
    def test_matches_endpoints_before_calculating_returns_for_each_pair(self):
        # The extreme price in the middle is unobserved for B. A and B have the
        # same returns only when the two endpoints of every interval match.
        quotes = pd.DataFrame({"A": [10, 11, 1000, 9, 12, 11, 10, 14],
                               "B": [20, 22, np.nan, 18, 24, 22, 20, 28],
                               "C": [2, 4, 1, 4, 7, 1, 3, 5], "Cash": 1.}, index=DAYS)
        report = correlations(quotes).set_index(["First", "Second"])
        self.assertEqual(len(report), 3)
        self.assertAlmostEqual(report.loc[("A", "B"), "Correlation"], 1.)
        self.assertEqual(report.loc[("A", "B"), "Shared returns"], 6)
        self.assertEqual(report.loc[("A", "C"), "Shared returns"], 7)
        self.assertEqual(report.loc[("B", "C"), "Note"], "Short sample")

    def test_perfect_inverse_constant_and_too_short_are_distinct(self):
        changes = np.array([0, .1, -.11, .08, 0, .3])
        prices = pd.DataFrame({"X": (1 + changes).cumprod(), "Y": (1 - changes).cumprod(),
                               "Z": 4., "Late": [np.nan, 4, 6, 7, 6, 9]}, index=DAYS[:6])
        data = correlations(prices)
        self.assertAlmostEqual(data.Correlation.iloc[0], -1.)
        self.assertEqual(data.Correlation.count(), 1)
        self.assertEqual(set(data.Note), {"Short sample", "Constant returns", "Need 5 returns"})

    def test_worst_periods_match_buy_and_hold_share_arithmetic_for_all_horizons(self):
        rng = np.random.default_rng(1701)
        dates = pd.bdate_range("2022-03-01", periods=100)
        prices = pd.DataFrame(np.exp(rng.normal(0, .05, (100, 3)).cumsum(axis=0)), columns=list("ABC"), index=dates)
        prices.loc[dates[3:18:2], "B"] = np.nan
        prices["Cash"] = 1.
        curve = pd.Series(100., index=dates)
        mix = pd.Series([480., 240., 180., 100.], index=prices.columns)
        history = RiskHistory(curve, curve * 10, mix, prices, ())
        shared = prices.dropna()
        windows = stress_windows(history, shared, recovery_periods(curve))
        for n in (1, 5, 21, 63):
            key = "Worst single move" if n == 1 else f"Worst {n} moves"
            hypothetical = []
            for i in range(len(shared) - n):
                units = mix / shared.iloc[i]
                hypothetical.append((units * shared.iloc[i+n]).sum() - 1000)
            first = int(np.argmin(hypothetical))
            self.assertEqual(windows[key], (shared.index[first], shared.index[first+n]))
            detail, _ = stress_test(history, *windows[key])
            self.assertAlmostEqual(detail.Effect.sum(), min(hypothetical))
            self.assertAlmostEqual(detail["Contribution (pp)"].sum(), min(hypothetical) / 10)

    def test_investment_and_cash_transfers_are_distinct_in_stress_comparison(self):
        rows = (b"2024-03-04,Initial,,A,50,,,\n2024-03-05,Deposit,,,,,1000,\n"
                b"2024-03-06,Withdrawal,,,,,500,\n")
        history = log(rows, {"A": [100, 100, 80]})
        effects, actual = stress_test(history, DAYS[0], DAYS[2])
        self.assertAlmostEqual(effects.Effect.sum(), -80)
        self.assertAlmostEqual(actual, -5.)
        self.assertAlmostEqual(history.balance, 1400)
        self.assertAlmostEqual(recovery_periods(history.curve).iloc[0]["Decline (%)"], -5.)


class RecoveryPeriods(TestCase):
    def test_multiple_lows_equal_peaks_recovery_and_ongoing_decline(self):
        curve = pd.Series([100, 102, 102, 90, 91, 85, 102, 101], index=DAYS)
        table = recovery_periods(curve)
        self.assertEqual(len(table), 2)
        worst = table.iloc[0]
        self.assertEqual((worst.Peak, worst.Low, worst.Recovered), (DAYS[2], DAYS[5], DAYS[6]))
        self.assertEqual(worst["Days to low"], 5)
        self.assertEqual(worst["Days to recover from low"], 1)
        self.assertEqual(worst["Days from peak"], 6)
        self.assertAlmostEqual(worst["Decline (%)"], drawdown(curve, 100)[0].min() * 100)
        active = table.iloc[1]
        self.assertTrue(pd.isna(active.Recovered))
        self.assertTrue(pd.isna(active["Days to recover from low"]))
        self.assertEqual(active["Days from peak"], 1)

    def test_opening_loss_counts_and_full_withdrawal_cannot_create_a_decline(self):
        curve = pd.Series([90., 95., 100., 97., 95.], index=DAYS[:5])
        table = recovery_periods(curve)
        self.assertTrue(table.iloc[0]["Opening peak"])
        self.assertEqual(table.iloc[0].Low, DAYS[0])
        self.assertEqual(table.iloc[0].Recovered, DAYS[2])
        self.assertTrue(recovery_periods(pd.Series([100.], index=DAYS[:1])).empty)
        history = log(b"2024-03-04,Initial,,,,,,\n2024-03-05,Withdrawal,,,,,1000,\n", {"SPY": [100, 100]})
        self.assertTrue(recovery_periods(history.curve).empty)

    def test_demo_dates_match_insights_and_each_what_if_has_its_own_path(self):
        for h, depth, effect in [(demo(), -2.26924, -12.49239), (demo([5]), -4.75029, -27.68871)]:
            periods = recovery_periods(h.curve)
            self.assertEqual(periods.iloc[0].Recovered, pd.Timestamp("2024-07-11"))
            self.assertAlmostEqual(periods.iloc[0]["Decline (%)"], depth, places=4)
            windows = stress_windows(h, h.prices.dropna(), periods)
            self.assertEqual(windows["Deepest account decline"], (pd.Timestamp("2024-07-08"), pd.Timestamp("2024-07-10")))
            detail, _ = stress_test(h, *windows["Worst single move"])
            self.assertAlmostEqual(detail.Effect.sum(), effect, places=4)


class RiskInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected price request")))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
        self.app.button(key="offline_demo").click().run()

    def panel(self):
        self.assertFalse(self.app.exception)
        return next((h.proto.body for h in self.app.get("html") if '<section class="pv-risk"' in h.proto.body), "")

    def change(self, topic):
        self.app.radio(key="risk_fills_topic").set_value(topic).run()
        return self.panel()

    def downloaded(self):
        path = Path(self.app.download_button(key="risk_fills_csv").proto.url)
        return pd.read_csv(BytesIO(self.media.get_file(path.name).content))

    def test_switching_views_preserves_independent_history_and_exports(self):
        self.assertIn("22.48%", self.panel())
        original = self.downloaded()
        self.assertAlmostEqual(original["Account (%)"].sum(), 100)
        self.assertIn("8 shared returns", self.change("Correlations"))
        self.assertAlmostEqual(self.downloaded().Correlation.iloc[0], -.084785, places=5)
        self.assertIn("-12.49 USD", self.change("Stress tests"))
        self.assertAlmostEqual(self.downloaded().Effect.sum(), -12.49239, places=5)
        self.assertIn("-2.27%", self.change("Recoveries"))
        self.assertEqual(self.downloaded().Recovered.tolist(), ["2024-07-11", "2024-07-03"])
        self.app.toggle(key="risk_fills_alternative").set_value(True).run()
        self.assertIn("-4.75%", self.panel())
        self.assertIn("44.10%", self.change("Concentration"))
        self.assertEqual(self.downloaded().History.unique().tolist(), ["What-if"])
        self.app.button(key="demo_trade_4").click().run()
        self.assertIn("What-if", self.downloaded().History.tolist())
        self.assertEqual(self.app.metric[0].value, "-8.50 USD")
        self.assertEqual(self.app.radio(key="attribution_fills_history").value, "Original")
        self.app.multiselect[0].set_value([]).run()
        self.assertIn("22.48%", self.panel())
        pd.testing.assert_frame_equal(self.downloaded(), original)

    def test_custom_dates_use_only_shared_closes_inside_the_range(self):
        self.change("Stress tests")
        self.app.selectbox(key="risk_fills_original_window").select("Choose dates").run()
        def choose(*dates):
            next(d for d in self.app.date_input if d.label == "Stress dates").set_value(dates).run()
        choose(date(2024, 7, 4), date(2024, 7, 11))
        self.assertIn("5 Jul 2024 – 11 Jul 2024", self.panel())
        self.assertEqual(self.downloaded().Start.unique().tolist(), ["2024-07-05"])
        choose(date(2024, 7, 3), date(2024, 7, 4))
        self.assertIn("at least two shared closes", self.panel())
        self.assertFalse(any(d.key == "risk_fills_csv" for d in self.app.download_button))

    def test_reconciliation_mismatch_hides_all_risk_data(self):
        self.app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for name in ("fills.csv", "closes.csv", "balances.csv"):
            data = (DEMO / name).read_bytes().replace(b"679.00", b"678.00")
            self.app.file_uploader(key="statement_" + name).upload(name, data, "text/csv").run()
        self.assertIn("before reviewing risk", " ".join(i.value for i in self.app.info))
        self.assertEqual(self.panel(), "")
        self.assertFalse(any(d.key == "risk_fills_csv" for d in self.app.download_button))

    def test_download_escapes_formula_labels_and_html_escapes_symbols(self):
        from risk_view import concentration
        view = demo()
        view.amounts = view.amounts.rename(index={"DEMO": "=TEST", "DEMO.IS": "<b>ticker</b>"})
        with patch("risk_view.panel") as chart, patch("risk_view.st.caption"):
            table = concentration(view, "USD")
        self.assertIn("&lt;b&gt;ticker&lt;/b&gt;", chart.call_args.args[0])
        self.assertNotIn("<b>ticker</b>", chart.call_args.args[0])
        result = export_table(table, view, "Original", "USD", "Concentration")
        self.assertEqual(result.Holding.iloc[0], "'=TEST")
        self.assertEqual(table.Holding.iloc[0], "=TEST")
