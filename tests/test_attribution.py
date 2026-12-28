"""Independent accounting examples for money and return contributions."""

from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from attribution import AMOUNT, FEES, FX, INCOME, POINTS, PRICE, log_attribution
from attribution_view import chart_html, decision_text, display_rows, export_table, reports_for
from currencies import Currencies
from portfolio import backtest
from statements import Fill, read_balances, read_close_data, read_fills, replay_statement
from transactions import import_log, parse_log


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "statement"
DAYS = pd.date_range("2024-03-04", periods=5)
HEADER = b"Date,Action,Sell,Buy,Weights,Sell %,Amount,Fee\n"


def fill(line, day, action, *args, **kwargs):
    return Fill(line, DAYS[day].tz_localize("UTC") + pd.Timedelta(hours=line), action, *args, **kwargs)


def recorded(fills, native, rates, opening=1000, ticker="A"):
    closes = pd.DataFrame({ticker: np.multiply(native, rates)}, index=DAYS[:len(native)])
    fx = {(day, ticker): rate for day, rate in zip(closes.index, rates)}
    return replay_statement(fills, closes, opening, closes.index[-1], close_fx=fx)


def modeled(rows, prices, *, currencies=Currencies(), opening=1000, start=0, interest=0):
    dates = DAYS[:len(next(iter(prices.values())))]
    data = pd.DataFrame({"SPY": 100, **prices}, index=dates)
    return backtest(data, parse_log(import_log(HEADER + rows)), "SPY", dates[start], dates[-1],
                    interest, initial_cash=opening, currencies=currencies)


class Statements(TestCase):
    def test_demo_gross_net_and_omitted_sale_are_three_distinct_totals(self):
        fills = read_fills((DEMO / "fills.csv").read_bytes(), "USD")
        prices, fx = read_close_data((DEMO / "closes.csv").read_bytes(), fills, "USD")
        end, _ = read_balances((DEMO / "balances.csv").read_bytes())
        original, held = [replay_statement(fills, prices, 0, end, skipped=skip, close_fx=fx)
                          for skip in ((), (5,))]
        base = original.attribution
        self.assertTrue(base.verified and held.attribution.verified)
        np.testing.assert_allclose(base.grouped("Holding").loc[["DEMO", "DEMO.IS", "Cash", FEES]],
                                   [[60, 6], [10.5, 1.05], [0, 0], [-3, -.3]])
        np.testing.assert_allclose(base.money.sum(axis=1).cumsum(), original.daily.Balance - 1000)
        np.testing.assert_allclose(base.points.sum(axis=1).cumsum(), original.daily["Performance per 100"] - 100)
        diff = held.attribution.difference(base)
        np.testing.assert_allclose(diff.grouped("Source"), [[20, 2], [0, 0], [0, 0], [1, .1]], atol=1e-10)
        self.assertAlmostEqual(diff.gain, 21)
        self.assertAlmostEqual(diff.total_points, 2.10)

    def test_fills_splits_fx_and_closed_positions_keep_separate_price_and_currency_effects(self):
        fills = [fill(2, 0, "Buy", "A", 2, 100, "TRY", 2, 4),
                 fill(3, 1, "Split", "A", 2),
                 fill(4, 1, "Sell", "A", 1, 60, "TRY", 2.5, 3),
                 fill(5, 2, "Sell", "A", 3, 53, "TRY", 5, 1),
                 fill(6, 2, "Dividend", amount=8), fill(7, 2, "Fee", amount=2)]
        view = recorded(fills, [110, 50, np.nan], [3, 4, np.nan])
        self.assertEqual(view.holdings, {})
        report = view.attribution
        self.assertTrue(report.verified)
        # Before the partial sale, all four shares change marks. Only three reach the close.
        np.testing.assert_allclose(report.money[FX], [200, 4*55*(-.5) + 3*60*1.5, 150])
        np.testing.assert_allclose(report.money[PRICE], [60, 4*5*2.5 - 3*10*4, 45])
        np.testing.assert_allclose(report.money[INCOME], [0, 0, 8])
        np.testing.assert_allclose(report.money[FEES], [-4, -3, -3])
        np.testing.assert_allclose(report.points, report.money / 10)
        self.assertEqual(report.gain, 543)

    def test_intraday_sale_followed_by_deposit_revalues_only_preexisting_shares(self):
        fills = [fill(2, 0, "Buy", "A", 5, 100, "USD"),
                 fill(3, 1, "Sell", "A", 1, 120, "USD"),
                 fill(4, 1, "Deposit", amount=1100), fill(5, 1, "Dividend", amount=20),
                 fill(6, 1, "Fee", amount=4)]
        report = recorded(fills, [100, 130], [1, 1]).attribution
        self.assertTrue(report.verified)
        self.assertEqual(report.gain, 156)
        # 10 fund units earn 100, then 20 units earn 40 plus 20 income minus 4 fees.
        np.testing.assert_allclose(report.grouped("Source"), [[140, 12], [0, 0], [20, 1], [-4, -.2]])
        self.assertAlmostEqual(report.total_points, 12.8)

    def test_flat_split_refunding_and_same_day_round_trip(self):
        fills = [fill(2, 0, "Buy", "A", 10, 100, "USD"), fill(3, 1, "Split", "A", 2),
                 fill(4, 2, "Sell", "A", 20, 55, "USD"), fill(5, 2, "Withdrawal", amount=1100),
                 fill(6, 3, "Deposit", amount=220), fill(7, 3, "Buy", "A", 2, 100, "USD"),
                 fill(8, 3, "Sell", "A", 2, 105, "USD")]
        report = recorded(fills, [100, 50, np.nan, np.nan], [1]*4).attribution
        self.assertTrue(report.verified)
        np.testing.assert_allclose(report.money[PRICE], [0, 0, 100, 10])
        np.testing.assert_allclose(report.points[PRICE], [0, 0, 10, 5])
        self.assertEqual(report.ending, 230)
        self.assertEqual(report.gain, 110)

    def test_conversion_is_preserved_and_carried_marks_never_use_future_fx(self):
        fills = [fill(2, 0, "Buy", "A", 1, 10, "TRY", 3)]
        data = b"Date,Ticker,Close,Currency,FX\n2024-03-04,A,12,TRY,4\n2024-03-06,A,12,TRY,8\n"
        prices, fx = read_close_data(data, fills, "USD")
        report = replay_statement(fills, prices, 100, DAYS[1], close_fx=fx).attribution
        self.assertTrue(report.verified)
        np.testing.assert_allclose(report.money[PRICE], [8, 0])
        np.testing.assert_allclose(report.money[FX], [10, 0])
        self.assertIn("Estimated", report.notes[0])
        self.assertEqual(report.gain, 18)


class ModeledAccounts(TestCase):
    def test_cash_fx_and_local_prices_in_both_reporting_currencies(self):
        rows = b'2024-03-04,Initial,,"A,B.IS","50,30",,,\n'
        prices = {"A": [100, 110], "B.IS": [100, 120], "TRY=X": [10, 20]}
        usd = log_attribution(modeled(rows, prices))
        lira = log_attribution(modeled(rows, prices, currencies=Currencies("USD", "TRY")))
        self.assertTrue(usd.verified and lira.verified)
        np.testing.assert_allclose(usd.detail.loc["B.IS"].loc[[PRICE, FX]], [[30, 3], [-150, -15]])
        np.testing.assert_allclose(lira.detail.loc["B.IS"].loc[[PRICE, FX]], [[600, 6], [0, 0]])
        np.testing.assert_allclose(lira.detail.loc["A"].loc[[PRICE, FX]], [[1000, 10], [5000, 50]])
        np.testing.assert_allclose(lira.detail.loc["Cash", FX], [2000, 20])
        self.assertAlmostEqual(usd.gain, -70)
        self.assertAlmostEqual(lira.gain, 8600)

    def test_interest_and_currency_interaction_goes_to_income_at_new_rate(self):
        view = modeled(b"2024-03-04,Initial,,,,,,\n", {"TRY=X": [10, 20]}, interest=10,
                       currencies=Currencies("USD", "TRY"))
        report = log_attribution(view)
        self.assertTrue(report.verified)
        self.assertAlmostEqual(report.money[INCOME].sum(), 1000 * (1.1 ** (1 / 252) - 1) * 20)
        self.assertAlmostEqual(report.money[FX].sum(), 10000)
        np.testing.assert_allclose(report.grouped("Holding")[POINTS], view.contributions.sum())

    def test_deposit_with_fee_then_withdrawal_and_rebased_window(self):
        rows = (b"2024-03-04,Initial,,A,50,,,\n2024-03-05,Deposit,,,,,1100,20\n"
                b"2024-03-06,Withdrawal,,,,,1090,10\n")
        prices = {"A": [100, 120, 120, 140]}
        full = log_attribution(modeled(rows, prices))
        crop = log_attribution(modeled(rows, prices, start=1))
        self.assertTrue(full.verified and crop.verified)
        np.testing.assert_allclose(full.money[FEES], [0, -20, -10, 0])
        np.testing.assert_allclose(full.points[FEES], [0, -1, -1, 0])
        np.testing.assert_allclose(full.points[PRICE], [0, 10, 0, 10])
        np.testing.assert_allclose([full.gain, full.total_points], [170, 18])
        np.testing.assert_allclose(crop.money[FEES], [0, -10, 0])
        self.assertAlmostEqual(crop.gain, 90)
        self.assertAlmostEqual(crop.total_points, 90 / 1090 * 100)
        self.assertTrue(crop.cropped)
        self.assertEqual(crop.opening, 2180)
        np.testing.assert_allclose(crop.points.iloc[0], 0.)

    def test_no_lookahead_across_missing_prices_partial_sales_and_currency_overrides(self):
        rows = (b"2024-03-04,Initial,,,,,,\n2024-03-05,Buy,,X,50,,,\n"
                b"2024-03-07,Sell,X,,,50,,1\n")
        prices = {"X": [100, 100, np.nan, 120, 110], "TRY=X": [np.nan, 10, 20, 20, 10]}
        report = log_attribution(modeled(rows, prices, currencies=Currencies("USD", "USD", (("X", "TRY"),))))
        self.assertTrue(report.verified)
        np.testing.assert_allclose(report.money[PRICE], [0, 0, 0, 50, -25])
        np.testing.assert_allclose(report.money[FX], [0, 0, -250, 0, 150])
        np.testing.assert_allclose(report.money[FEES], [0, 0, 0, -1, 0])

    def test_difference_binds_to_gain_even_if_funding_and_holdings_change(self):
        prices = {"A": [100, 120], "B": [100, 90]}
        base = log_attribution(modeled(b"2024-03-04,Initial,,A,100,,,\n", prices))
        alt = log_attribution(modeled(b"2024-03-04,Initial,,B,100,,,\n2024-03-05,Deposit,,,,,500,\n", prices))
        reports = reports_for(base, alt)
        diff = reports["Difference"]
        self.assertTrue(diff.verified)
        self.assertEqual(diff.ending, 200)
        self.assertEqual(diff.gain, -300)
        self.assertEqual(diff.total_points, -30)
        np.testing.assert_allclose(diff.grouped("Holding").loc[["A", "B"]], [[-200, -20], [-100, -10]])
        note = decision_text(reports, "USD", [], None)
        self.assertIn("+200.00 USD", note)
        self.assertIn("300.00 USD lower", note)
        self.assertIn("funding", note)

    def test_fee_on_first_day_empty_account_and_no_fx_mode(self):
        empty = log_attribution(modeled(b"2024-03-04,Initial,,,,,,\n", {"SPY": [100]}, opening=0))
        self.assertTrue(empty.verified)
        self.assertFalse(empty.funded)
        self.assertTrue(export_table(reports_for(empty), "USD")[POINTS].isna().all())
        fee = log_attribution(modeled(b"2024-03-04,Initial,,A,100,,,10\n", {"A": [100]},
                                      currencies=Currencies("As quoted", "As quoted")))
        self.assertTrue(fee.verified)
        np.testing.assert_allclose(fee.grouped("Source").loc[FEES], [-10, -1])

    def test_bad_daily_attribution_is_withheld_even_if_final_total_still_matches(self):
        result = modeled(b"2024-03-04,Initial,,A,100,,,\n", {"A": [100, 110, 115]})
        result.contributions.loc[DAYS[1:3], "A"] += [1., -1.]
        report = log_attribution(result)
        self.assertFalse(report.verified)

    def test_long_portfolio_rollup_keeps_full_detail_and_escapes_symbols(self):
        tickers = list("ABCDEFGH")
        prices = {t: [10., 10. + i] for i, t in enumerate(tickers)}
        view = log_attribution(modeled(b'2024-03-04,Initial,,"A,B,C,D,E,F,G,H",,,,\n', prices))
        self.assertTrue(view.verified)
        rows = display_rows(view, "Holding")
        self.assertIn("Other holdings (2)", rows.index)
        np.testing.assert_allclose(rows.sum(), [view.gain, view.total_points])
        self.assertEqual(len(view.grouped("Holding")), 10)
        view.detail = view.detail.rename(index={"H": "<script>fake()</script>"}, level="Holding")
        fragment = chart_html(view, "USD", "Original", "Holding")
        self.assertNotIn("<script>", fragment)
        self.assertIn("&lt;script&gt;", fragment)


class AttributionInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected quote request")))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
        self.app.button(key="offline_demo").click().run()

    def downloaded(self, key):
        url = self.app.download_button(key=key).proto.url
        return pd.read_csv(BytesIO(self.media.get_file(Path(url).name).content))

    def chart(self):
        return next(h.proto.body for h in self.app.get("html") if '<section class="pv-attribution"' in h.proto.body)

    def test_changes_follow_the_selected_skips_and_never_modify_original_or_lab(self):
        app = self.app
        self.assertIn("+60.00", self.chart())
        app.button(key="lab_fills_run").click().run()
        app.radio(key="attribution_fills_group").set_value("By source").run()
        self.assertIn("+70.50", self.chart())
        app.radio(key="attribution_fills_history").set_value("Difference").run()
        self.assertIn("+21.00 USD", self.chart())
        self.assertIn("+2.10 pp", self.chart())
        self.assertIn("+1.00", self.chart())
        self.assertEqual(app.multiselect[0].value, [5])
        self.assertEqual(len(app.session_state["lab_fills_history"]), 1)
        before = self.downloaded("attribution_fills_csv")
        app.button(key="demo_trade_4").click().run()
        self.assertIn("-8.50 USD", self.chart())
        after = self.downloaded("attribution_fills_csv")
        pd.testing.assert_frame_equal(before[before.History == "Original"], after[after.History == "Original"])
        app.multiselect[0].set_value([]).run()
        self.assertIn("+67.50 USD", self.chart())
        self.assertEqual(set(self.downloaded("attribution_fills_csv").History), {"Original"})
        self.assertFalse(app.exception)

    def test_daily_and_summary_exports_match_for_each_history(self):
        table = self.downloaded("attribution_fills_csv")
        totals = table.groupby("History")[[AMOUNT, POINTS]].sum()
        np.testing.assert_allclose(totals.loc[["Original", "What-if", "Difference"]],
                                   [[67.5, 6.75], [88.5, 8.85], [21., 2.10]])
        daily = self.downloaded("statement_ledger")
        for history in ("Original", "What-if"):
            data = daily.filter(like=history + " attribution: ")
            self.assertEqual(len(data.columns), 8)
            np.testing.assert_allclose(data.filter(like="(pp)").sum(axis=1).cumsum(),
                                       daily[history + " Performance per 100"] - 100)
            np.testing.assert_allclose(data.filter(like="(USD)").sum(axis=1).cumsum(),
                                       daily[history + " Balance"] - 1000)

    def test_unverified_statement_withholds_the_chart_and_both_exports(self):
        app = self.app
        app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for name in ("fills.csv", "closes.csv", "balances.csv"):
            contents = (DEMO / name).read_bytes().replace(b"679.00", b"650.00")
            app.file_uploader(key="statement_"+name).upload(name, contents, "text/csv").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("unlock attribution" in i.value for i in app.info))
        self.assertFalse(any('<section class="pv-attribution"' in h.proto.body for h in app.get("html")))
        self.assertFalse(any(b.key == "attribution_fills_csv" for b in app.download_button))
        self.assertTrue(self.downloaded("statement_ledger").filter(like="attribution").empty)
