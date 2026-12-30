"""Currency conversions, dated rates, exchange clocks and offline replays."""

from io import BytesIO
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from attribution import log_attribution
from currencies import (Currencies, EXCHANGES, FX_TICKERS, NATIVE, SUPPORTED,
                        currency_settings, exchange_factor, rate_table)
from international import compare_histories, read_fx_history
from market_data import analyze_scenarios, read_price_history
from offline import open_project
from onboarding import international_example
from portfolio import backtest
from sessions import exchange_closes, venue
from statements import read_close_data, read_fills, replay_statement
from transactions import LOG_COLUMNS, MissingQuotes, PortfolioError, QuoteError, parse_log


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
RATES = (EXAMPLES / "international" / "fx.csv").read_bytes()
DATES = pd.bdate_range("2024-07-30", "2024-08-05")
FIRST, LAST = DATES[0], DATES[-1]


def trades(*rows):
    return parse_log(pd.DataFrame(rows, columns=LOG_COLUMNS))


def example(code="CHF", start=FIRST):
    project = international_example()
    return analyze_scenarios(parse_log(project.original), parse_log(project.scenario), "DEMOINDEX",
                             start, LAST, 0, 9000, Currencies("CHF", code),
                             price_history=read_price_history(project.prices), compare_currencies=True)


class Markets(TestCase):
    def test_venue_and_quote_are_independent_and_pence_are_not_guessed(self):
        cfg = currency_settings("EUR", "CHF", "fund.sw=USD")
        self.assertEqual(cfg.quote("FUND.SW"), "USD")
        self.assertEqual(venue("FUND.SW"), "XSWX")
        self.assertEqual(cfg.quote("NEST.SW"), "CHF")
        for ending in ("DE", "F", "PA", "AS", "BR", "MI", "MC", "LS", "HE", "VI"):
            self.assertEqual(cfg.quote("FUND." + ending), "EUR")
        for market in EXCHANGES:
            self.assertGreater(len(exchange_closes(market, 2024, 2024)), 200)
        self.assertEqual(cfg.quote("FUND.IS"), "TRY")
        self.assertEqual(cfg.quote("FUND"), "USD")
        with self.assertRaisesRegex(PortfolioError, "Pence"):
            cfg.quote("FUND.L")
        with self.assertRaises(PortfolioError):
            currency_settings("USD", "CHF", "X=GBP")
        self.assertEqual(currency_settings(NATIVE, "USD").fx_tickers(["FUND.L"]), set())

    def test_rates_carry_forward_independently_in_units_per_usd(self):
        raw = pd.DataFrame({"CHF=X": [.9, None, .88], "EUR=X": [None, .8, None]}, index=DATES[:3])
        rates = rate_table(raw, DATES)
        euros = exchange_factor("CHF", "EUR", rates)
        self.assertTrue(np.isnan(euros.iloc[0]))
        self.assertAlmostEqual(euros.iloc[1], .8 / .9)
        self.assertAlmostEqual(euros.iloc[-1], .8 / .88)
        np.testing.assert_allclose(exchange_factor("EUR", "CHF", rates)[1:] * euros[1:], 1)
        self.assertEqual(exchange_factor("EUR", "EUR", rates), 1)

    def test_local_basket_does_not_download_unneeded_fx(self):
        for currency, ticker, market in (("EUR", "X.DE", "XETR"), ("CHF", "X.SW", "XSWX")):
            stock = trades({"Date": FIRST, "Action": "Initial", "Buy": ticker})
            download = Mock(return_value=pd.DataFrame({ticker: [50., 55.]}, index=[FIRST, LAST]))
            view, _, _ = analyze_scenarios(stock, None, ticker, FIRST, LAST, 0, 100,
                                           Currencies(currency, currency), cached_download=download)
            self.assertEqual(download.call_args.args[0], (ticker,))
            self.assertEqual(view.inputs.sessions.cash_market, market)
            self.assertAlmostEqual(view.account.Balance.iloc[-1], 110.)
            self.assertEqual(DATES[2] in view.ledger.index, currency == "EUR")

    def test_market_holiday_and_later_us_close_queue_cross_market_purchases(self):
        base, variant, error = example()
        self.assertIsNone(error)
        self.assertEqual(base.carried, {"DEMOCH.SW": 1})
        self.assertEqual(variant.history.Executed.iloc[-1], DATES[3])
        self.assertAlmostEqual(variant.account.Balance.iloc[-1], 8893.75)
        switch = trades({"Date": FIRST, "Action": "Initial", "Buy": "A"},
                        {"Date": DATES[1], "Action": "Sell & Buy", "Sell": "A", "Buy": "B.DE"})
        prices = pd.DataFrame({"A": 100, "B.DE": 80, "EUR=X": .8}, index=DATES)
        view = backtest(prices, switch, "A", FIRST, LAST, 0)
        self.assertEqual(view.history.Executed.tolist(), list(DATES[:3]))

    def test_retry_requests_only_missing_leg_of_a_cross(self):
        stock = trades({"Date": FIRST, "Action": "Initial", "Buy": "X.DE"})
        prices = pd.DataFrame({"X.DE": 80., "B.SW": 90., "CHF=X": .9}, index=DATES)
        fresh = pd.DataFrame({"EUR=X": .8}, index=DATES)
        with patch("market_data.load_prices", return_value=fresh) as retry:
            view, _, _ = analyze_scenarios(stock, None, "B.SW", FIRST, LAST, 0, 90, Currencies("CHF", "CHF"),
                                           cached_download=Mock(return_value=prices))
        self.assertEqual(retry.call_args.args[0], ("EUR=X",))
        self.assertAlmostEqual(view.unit_changes[FIRST, 1]["X.DE"][1], 1.)

    def test_foreign_leg_only_needed_when_first_traded(self):
        stock = trades({"Date": FIRST, "Action": "Initial"},
                       {"Date": DATES[1], "Action": "Buy", "Buy": "X.DE"})
        prices = pd.DataFrame({"X.DE": 80., "B": 100., "EUR=X": [None, .8, .8, .8, .8]}, index=DATES)
        view = backtest(prices, stock, "B", FIRST, LAST, 0)
        self.assertTrue(log_attribution(view).verified)
        prices.loc[DATES[1], "EUR=X"] = np.nan
        with self.assertRaisesRegex(MissingQuotes, "USD/EUR.*2024-07-31"):
            backtest(prices, stock, "B", FIRST, LAST, 0)

    def test_missing_optional_or_scenario_rates_leave_primary_results_available(self):
        stock = trades({"Date": FIRST, "Action": "Initial", "Buy": "A"})
        variant = trades({"Date": FIRST, "Action": "Initial", "Buy": "B.SW"})
        prices = pd.DataFrame({"A": 100., "B.SW": 88., "TRY=X": 30., "EUR=X": [None, .8, .8, .8, .8]}, index=DATES)
        base, alt, error = analyze_scenarios(stock, variant, "A", FIRST, LAST, 0, 100, Currencies(),
                                              price_history=prices, compare_currencies=True)
        self.assertIsNone(alt)
        self.assertIn("USD/CHF", error)
        report = compare_histories({"Original": base}, "USD", base.source_prices)
        self.assertEqual(report.missing, {"EUR": "EUR=X", "CHF": "CHF=X"})
        self.assertEqual(report.summary.index.tolist(), ["USD", "TRY"])
        self.assertAlmostEqual(report.summary.at["TRY", "Ending balance"], 3000)
        prices.loc[LAST, "A"] = np.nan
        with self.assertRaisesRegex(QuoteError, "uploaded history ends"):
            analyze_scenarios(stock, None, "A", FIRST, LAST, 0, 100, Currencies(),
                              price_history=prices, compare_currencies=True)


class InternationalPerformance(TestCase):
    def test_comparison_agrees_with_complete_replays_and_attribution(self):
        base, alt, _ = example()
        report = compare_histories({"Original": base, "Alternative": alt}, "CHF", base.source_prices)
        np.testing.assert_allclose(report.summary["Ending balance"], [10500., 346500., 8820., 8925.])
        np.testing.assert_allclose(report.summary["Return (%)"], [5., 15.5, 10.25, -100 / 120])
        self.assertEqual(report.missing, {})
        for code in SUPPORTED:
            main, other, _ = example(code)
            self.assertEqual(main.unit_changes, base.unit_changes)
            self.assertTrue(log_attribution(main).verified)
            self.assertTrue(log_attribution(other).verified)
            np.testing.assert_allclose(report.daily[code + " Original balance"], main.account.Balance)
            np.testing.assert_allclose(report.daily[code + " Original per 100"], main.ledger.Portfolio)
            np.testing.assert_allclose(report.daily[code + " Alternative per 100"], other.ledger.Portfolio)
            np.testing.assert_allclose(report.daily[code + " benchmark per 100"], main.ledger.Benchmark)

    def test_rebased_window_excludes_earlier_currency_movements(self):
        base, _, _ = example(start=DATES[2])
        target, _, _ = example("EUR", start=DATES[2])
        report = compare_histories({"Original": base}, "CHF", base.source_prices)
        np.testing.assert_allclose(report.daily["EUR Original per 100"], target.ledger.Portfolio)
        self.assertAlmostEqual(report.daily["EUR Original per 100"].iloc[0], 100)

    def test_deposits_withdrawals_and_fees_revalue_at_their_own_dates(self):
        flows = trades({"Date": FIRST, "Action": "Initial", "Fee": "1"},
                       {"Date": DATES[1], "Action": "Deposit", "Amount": "101"},
                       {"Date": DATES[2], "Action": "Withdrawal", "Amount": "200"},
                       {"Date": DATES[3], "Action": "Deposit", "Amount": "100", "Fee": "5"})
        prices = pd.DataFrame({"B": 1., "CHF=X": [.8, .9, 1., .7, .77]}, index=DATES)
        base = backtest(prices, flows, "B", FIRST, LAST, 0)
        chf = backtest(prices, flows, "B", FIRST, LAST, 0, currencies=Currencies("USD", "CHF"))
        report = compare_histories({"Original": base}, "USD", prices)
        np.testing.assert_allclose(report.daily["CHF Original per 100"], chf.ledger.Portfolio)
        np.testing.assert_allclose(report.daily["CHF Original balance"], chf.account.Balance)
        self.assertAlmostEqual(chf.ledger.Portfolio.iloc[-1], 99 * 1 / .8 * .95 * .77 / .7)

    def test_audit_exposes_rate_age_and_excludes_observations_after_end(self):
        base, _, _ = example()
        prices = base.source_prices.copy()
        prices.loc[LAST, "EUR=X"] = np.nan
        prices.loc[LAST + pd.Timedelta(days=1), "EUR=X"] = 1.2
        report = compare_histories({"Original": base}, "CHF", prices)
        euro = report.audit.set_index("Ticker").loc["EUR=X"]
        self.assertEqual(euro["Carried sessions"], 1)
        self.assertEqual(euro["Age at end (days)"], 3)
        self.assertEqual(report.daily["EUR rate date"].iloc[-1], "2024-08-02")
        self.assertAlmostEqual(report.daily["EUR=X"].iloc[-1], .83)

    def test_invalid_rate_uploads(self):
        for line in ("2024-01-01,JPY=X,120", "2024-01-01,CHF=X,0", "2024-01-01,EUR=X,nan",
                     "2024-01-01,EUR=X,1\n2024-01-01,eur=x,0.8", "bad,TRY=X,30", ""):
            with self.subTest(line=line), self.assertRaises(PortfolioError):
                read_fx_history(("Date,Ticker,Rate\n" + line).encode())

    def test_statement_cross_uses_booked_rates_even_when_reporting_rates_differ(self):
        fills = read_fills(b"Timestamp,Action,Ticker,Quantity,Price,Currency,FX,Fee,Amount\n"
                           b"2024-07-02T12:30:00+02:00,Buy,X.SW,2,50,CHF,1.1,1,\n", "EUR")
        marks, fx = read_close_data(b"Date,Ticker,Close,Currency,FX\n2024-07-02,X.SW,51,CHF,1.2\n"
                                    b"2024-07-16,X.SW,55,CHF,1.25\n", fills, "EUR")
        view = replay_statement(fills, marks, 200., pd.Timestamp("2024-07-16"), close_fx=fx)
        report = compare_histories({"Original": view}, "EUR", read_fx_history(RATES))
        self.assertAlmostEqual(view.cash, 89)
        self.assertAlmostEqual(view.daily.Balance.iloc[-1], 226.5)
        self.assertAlmostEqual(report.summary.at["CHF", "Ending balance"], 226.5 * .85 / .84)
        self.assertAlmostEqual(report.summary.at["CHF", "Return (%)"], 100 * (226.5 * .85 / .84 / (200 * .9 / .8) - 1))
        self.assertTrue(view.attribution.verified)


class CurrencyInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected download")))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30)

    def download(self, key):
        url = self.app.download_button(key=key).proto.url
        return self.media.get_file(Path(url).name).content

    def reopen(self, blob):
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
        self.app.file_uploader(key="project_file").upload("saved.json", blob, "application/json").run()
        self.app.button(key="open_project").click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def statement(self, mismatch=False):
        app = self.app.run()
        app.radio(key="workspace").set_value("Brokerage statement").run()
        app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for name in ("fills.csv", "closes.csv", "balances.csv"):
            data = (EXAMPLES / ("statement" if name == "closes.csv" else "income") / name).read_bytes()
            if mismatch and name == "balances.csv":
                data = data.replace(b"682.50", b"683.50")
            app.file_uploader(key="statement_" + name).upload(name, data, "text/csv").run()

    def test_home_demo_export_and_offline_restore_preserve_daily_comparisons(self):
        app = self.app.run()
        app.button(key="international_demo").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.metric[0].value, "-0.83%")
        daily = self.download("currency_csv_log")
        df = pd.read_csv(BytesIO(daily))
        self.assertEqual(df["EUR rate date"].iloc[-1], "2024-08-05")
        self.assertAlmostEqual(df["EUR Portfolio per 100"].iloc[-1], 110.25)
        self.assertAlmostEqual(df["CHF Scenario balance"].iloc[-1], 8893.75)
        blob = self.download("offline_log")
        saved = open_project(blob)
        self.assertTrue(saved.synthetic)
        self.assertTrue(saved.settings["compare_currencies"])
        self.assertTrue(set(FX_TICKERS.values()).issubset(read_price_history(saved.prices)))
        self.reopen(blob)
        self.assertEqual(self.download("currency_csv_log"), daily)
        self.assertTrue(any("Fictional international" in i.value for i in self.app.info))

    def test_shared_link_and_report_switch_preserve_the_account(self):
        app = self.app
        app.query_params["demo"] = "international"
        app.run()
        self.assertEqual(app.metric[0].value, "-0.83%")
        before = app.session_state["analysis"][1][0].unit_changes
        app.selectbox(key="report_currency").set_value("EUR").run()
        app.button(key="run").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "10.25%")
        self.assertEqual(app.selectbox(key="account_currency").value, "CHF")
        self.assertEqual(app.session_state["analysis"][1][0].unit_changes, before)
        app.toggle(key="compare_currencies").set_value(False).run()
        app.button(key="run").click().run()
        self.assertNotIn("currency_csv_log", [d.key for d in app.download_button])

    def test_statement_comparison_and_only_valid_rate_columns_survive_restore(self):
        self.statement()
        before = [m.value for m in self.app.metric]
        data = ("\n".join(line + ",Private" for line in RATES.decode().splitlines())).encode()
        self.app.file_uploader(key="statement_fx.csv").upload("fx.csv", data, "text/csv").run()
        self.assertFalse(self.app.exception)
        self.assertEqual([m.value for m in self.app.metric], before)
        daily = self.download("currency_csv_statement")
        df = pd.read_csv(BytesIO(daily))
        self.assertAlmostEqual(df["EUR Original balance"].iloc[-1], 1071 * .84)
        saved = self.download("offline_statement")
        self.assertNotIn(b"Private", saved)
        self.assertIn("fx.csv", open_project(saved).files)
        self.reopen(saved)
        self.assertEqual(self.download("currency_csv_statement"), daily)
        record = json.loads(saved)
        record["fx.csv"] = "invalid"
        with self.assertRaises(PortfolioError):
            open_project(json.dumps(record).encode())

    def test_invalid_optional_file_does_not_block_statement_replay(self):
        self.statement()
        self.app.file_uploader(key="statement_fx.csv").upload("fx.csv", b"bad", "text/csv").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Currency comparison paused" in w.value for w in self.app.warning))
        self.assertNotIn("fx.csv", open_project(self.download("offline_statement")).files)
        self.assertTrue(self.app.success)

    def test_statement_mismatch_pauses_comparisons(self):
        self.statement(mismatch=True)
        self.app.file_uploader(key="statement_fx.csv").upload("fx.csv", RATES, "text/csv").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Match the closing statement" in i.value for i in self.app.info))
        self.assertNotIn("currency_csv_statement", [d.key for d in self.app.download_button])
