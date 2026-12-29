"""Regression cases for recorded income, modeled payouts and the saved price basis."""

import json
from dataclasses import replace
from datetime import date
from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from attribution import AMOUNT, INCOME
from brokers import AUTO, import_broker
from decisions import statement_breakdown, statement_decisions
from income_view import payment_table
from lab import Experiment, statement_trial
from offline import open_project, save_statement_snapshot
from projects import ADJUSTED, UNADJUSTED, read_project, save_project
from statements import Fill, read_balances, read_close_data, read_fills, reconcile, replay_statement
from transactions import PortfolioError, import_log


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
EVENTS = (EXAMPLES / "income/fills.csv").read_bytes()
PRICES = (EXAMPLES / "statement/closes.csv").read_bytes()
BALANCES = (EXAMPLES / "income/balances.csv").read_bytes()
FILLS = read_fills(EVENTS, "USD")
END, EXPECTED = read_balances(BALANCES)
CLOSES, FX = read_close_data(PRICES, FILLS, "USD")


def statement(fills=FILLS, skipped=(), end=END):
    return replay_statement(fills, CLOSES, 0, end, skipped=skipped, close_fx=FX)


def converted(data, **kwargs):
    return import_broker(data, "USD", AUTO, "Europe/Istanbul", **kwargs)


def encoded(obj):
    return json.dumps(obj).encode()


class IncomeImports(TestCase):
    def test_turkish_headers_interest_dates_and_normalized_share_count(self):
        raw = ("Tarih;Saat;İşlem;Sembol;Adet;Tutar;Temettü Hak Kullanım Tarihi\n"
               "15.07.2024;14:00;Temettü;abc;2,50;11,50;09.07.2024\n"
               "16.07.2024;17:30;Faiz;;;1,50;\n").encode()
        dividend, interest = read_fills(converted(raw).activity, "USD")
        self.assertEqual((dividend.action, dividend.ticker, dividend.quantity, dividend.amount),
                         ("Dividend", "ABC", 2.5, 11.5))
        self.assertEqual(dividend.ex_date, pd.Timestamp("2024-07-09"))
        self.assertEqual((interest.action, interest.amount, interest.ex_date), ("Interest", 1.5, None))

    def test_trading212_income_types_and_net_cash_in_account_currency(self):
        data = ((EXAMPLES / "broker/trading212.csv").read_bytes() +
                b"Dividend (Ordinary),2024-07-15 10:00:00,,DEMO,Demo Inc,2,1,USD,1,2.00,USD,0,T3\n"
                b"Interest on cash,2024-07-16 09:00:00,,,,,,,,1.50,USD,,D2\n")
        dividend, interest = read_fills(converted(data).activity, "USD")[-2:]
        self.assertEqual((dividend.action, dividend.quantity, dividend.ticker), ("Dividend", 2, "DEMO"))
        self.assertIsNone(dividend.ex_date)
        self.assertEqual((interest.action, interest.amount), ("Interest", 1.5))
        with self.assertRaisesRegex(PortfolioError, "Converted"):
            converted(data.replace(b"USD,1,2.00", b"TRY,0.03,2.00"))

    def test_different_dividends_do_not_collapse_and_id_conflicts_are_detected(self):
        header = b"Time,Action,Ticker,Amount,Ex-date\n"
        first = b"2024-07-15 12:00,Dividend,DEMO,2,2024-07-09\n"
        others = (first.replace(b"DEMO", b"DEMO.IS"), first.replace(b"07-09", b"07-05"),
                  b"2024-07-15 12:00,Interest,,2,\n")
        self.assertEqual(converted(header + first + b"".join(others) + first).matches, {6: 2})
        for changed in others:
            data = b"".join(v.strip() + b"," + ident + b"\n" for v, ident in
                            [(header, b"ID"), (first, b"001"), (changed, b"001")])
            with self.assertRaisesRegex(PortfolioError, "conflicting"):
                converted(data, review=True)

    def test_unknown_dates_are_never_filled_from_payment_dates(self):
        raw = b"Time,Action,Ticker,Amount,Pay date\n2024-07-15 10:00,Dividend,A,2,2024-07-15\n"
        self.assertIsNone(read_fills(converted(raw).activity, "USD")[0].ex_date)
        with self.assertRaisesRegex(PortfolioError, "only to cash dividends"):
            converted(raw.replace(b"Pay date", b"Ex Date").replace(b"Dividend", b"Interest"))
        for bad in (EVENTS.replace(b"2024-07-09", b"2024-07-17"), EVENTS.replace(b"2024-07-09", b"July"),
                    EVENTS.replace(b"Dividend", b"Interest"), EVENTS.replace(b"Interest,,,,,,,1.50", b"Interest,,,,,,,-1")):
            with self.assertRaisesRegex(PortfolioError, "Activity CSV line"):
                read_fills(bad, "USD")


class IncomeAccounting(TestCase):
    def test_income_and_investment_gain_reconcile_in_both_histories(self):
        original, other = statement(), statement(skipped=[5])
        self.assertTrue(reconcile(original, EXPECTED).Match.all())
        self.assertEqual((original.returns.balance, other.returns.balance), (1071, 1094))
        for view, expected in ((original, 2), (other, 4)):
            self.assertEqual(view.returns.contributed, 1000)
            self.assertEqual(view.daily.loc["2024-07-15", "Dividends"], expected)
            self.assertEqual(view.daily.loc["2024-07-16", "Interest"], 1.5)
            self.assertEqual(view.daily.loc[:"2024-07-12", "Dividends"].sum(), 0)
            self.assertTrue(view.attribution.verified)
            self.assertAlmostEqual(view.attribution.detail.at[("DEMO", INCOME), AMOUNT], expected)
            self.assertAlmostEqual(view.attribution.detail.at[("Cash", INCOME), AMOUNT], 1.5)
            self.assertEqual(view.returns.fees, view.daily.Fees.sum())
        self.assertEqual(other.attribution.difference(original.attribution).gain, 23)
        self.assertEqual(other.income[7].net_per_share, 1)
        self.assertEqual(FILLS[-2].amount, 2)
        self.assertFalse(statement(end=pd.Timestamp("2024-07-12")).income)

    def test_ex_date_before_on_and_after_sale_and_non_valuation_day(self):
        for date_text, benefit, base_qty in (("05", 21, 4), ("06", 21, 4), ("08", 21, 4), ("09", 23, 2)):
            event = replace(FILLS[-2], ex_date=pd.Timestamp("2024-07-" + date_text))
            fills = [*FILLS[:-2], event, FILLS[-1]]
            original, held = statement(fills), statement(fills, [5])
            self.assertEqual(held.income[event.line].original_shares, base_qty)
            self.assertEqual(held.income[event.line].shares, 4)
            self.assertEqual(held.returns.balance - original.returns.balance, benefit)
            self.assertTrue(held.daily.index.equals(original.daily.index))
            self.assertNotIn(pd.Timestamp("2024-07-06"), held.daily.index)

    def test_later_buyer_is_ineligible_and_full_sale_does_not_erase_earlier_eligibility(self):
        full_sale = replace(FILLS[3], quantity=4)
        payout = replace(FILLS[-2], ex_date=pd.Timestamp("2024-07-05"))
        fills = [*FILLS[:3], full_sale, FILLS[4], payout]
        base = statement(fills)
        self.assertNotIn("DEMO", base.holdings)
        self.assertEqual((base.income[7].original_shares, base.income[7].amount), (4, 2))
        removed = statement(fills, [3, 5])
        self.assertEqual((removed.income[7].shares, removed.income[7].amount), (0, 0))
        self.assertTrue(removed.attribution.verified)
        move = Experiment(3, "move", date=pd.Timestamp("2024-07-05"))
        trial = statement_trial(base, fills, CLOSES, 0, "USD", move)
        self.assertAlmostEqual(trial.balance.iloc[-1], base.returns.balance - 4 * (104 - 100) - 2)

    def test_split_fractional_shares_and_reversed_payment_order(self):
        fills = [Fill(2, pd.Timestamp("2024-07-02T10Z"), "Buy", "DEMO", 1.25, 100, "USD"),
                 Fill(3, pd.Timestamp("2024-07-03T10Z"), "Split", "DEMO", 2),
                 Fill(4, pd.Timestamp("2024-07-05T10Z"), "Sell", "DEMO", 1, 104, "USD"),
                 Fill(5, pd.Timestamp("2024-07-10T10Z"), "Dividend", "DEMO", amount=3,
                      ex_date=pd.Timestamp("2024-07-08")),
                 Fill(6, pd.Timestamp("2024-07-11T10Z"), "Dividend", "DEMO", amount=1.25,
                      ex_date=pd.Timestamp("2024-07-03"))]
        held = replay_statement(fills, CLOSES, 1000, END, skipped=[4], close_fx=FX)
        self.assertEqual([p.original_shares for p in held.income.values()], [1.5, 1.25])
        self.assertEqual([p.amount for p in held.income.values()], [5, 1.25])
        self.assertTrue(held.attribution.verified)

    def test_skips_lab_and_ranking_share_one_calculation(self):
        a, b = statement(), statement(skipped=[5])
        details = statement_breakdown(FILLS, [5], CLOSES, a, b)
        self.assertEqual((details.iloc[0]["Dividend change"], details.iloc[0]["Ending balance change"]), (2, 23))
        ranks = statement_decisions(FILLS, CLOSES, 0, a).set_index("Line")
        self.assertEqual(ranks.at[5, "Dividend change if skipped"], 2)
        self.assertEqual(ranks.at[5, "Opportunity cost"], 23)
        hold = statement_trial(a, FILLS, CLOSES, 0, "USD", Experiment(5, "hold"))
        pd.testing.assert_series_equal(hold.balance, b.daily.Balance)
        resized = statement_trial(a, FILLS, CLOSES, 0, "USD", Experiment(5, "size", size=1))
        self.assertAlmostEqual(resized.balance.iloc[-1], a.returns.balance + 10 + 1)
        moved = statement_trial(a, FILLS, CLOSES, 0, "USD", Experiment(5, "move", pd.Timestamp("2024-07-09")))
        self.assertAlmostEqual(moved.balance.iloc[-1], a.returns.balance - 10 + 2)
        self.assertEqual(a.income[7].amount, 2)

    def test_missing_or_conflicting_evidence_keeps_booked_income(self):
        for fields in [dict(ex_date=None), dict(ticker=""), dict(ticker="ABSENT"), dict(quantity=4)]:
            fills = [*FILLS[:-2], replace(FILLS[-2], **fields), FILLS[-1]]
            a, b = statement(fills), statement(fills, [5])
            self.assertTrue(b.income[7].limitation)
            self.assertIsNone(b.income[7].net_per_share)
            self.assertEqual(b.returns.balance - a.returns.balance, 21)
            self.assertEqual(a.daily["Unclassified income"].sum(), 2 if fields.get("ticker") == "" else 0)
            ranking = statement_decisions(fills, CLOSES, 0, a).set_index("Line")
            self.assertEqual(ranking.at[5, "Status"], "Ranked" if fields.get("ticker") == "ABSENT" else "Estimate")
            if fields.get("ticker") != "":
                self.assertEqual(ranking.at[4, "Status"], "Ranked")
        with self.assertRaisesRegex(PortfolioError, "purchase or sale"):
            statement(skipped=[7])

    def test_export_neutralizes_spreadsheet_formulas(self):
        payment = replace(statement().income[7], ticker="=1+1")
        self.assertEqual(payment_table([payment], "USD", True).Ticker.iloc[0], "'=1+1")


class SavedAccounting(TestCase):
    def setUp(self):
        self.saved = json.loads(save_statement_snapshot("USD", 0., EVENTS, PRICES, BALANCES, [5], True))
        day = date(2024, 7, 2)
        log = import_log(b"Date,Action,Sell,Buy,Weights\n2024-07-02,Initial,,A,100\n")
        settings = dict(start_date=day, end_date=day, benchmark="SPY", cash_rate=0., starting_cash=1000.,
                        account_currency="USD", report_currency="USD", currency_overrides="")
        self.comparison = json.loads(save_project(log, None, settings))
        self.log = dict(self.saved, workspace="log", price_basis=ADJUSTED, comparison=self.comparison,
                        charts=dict(markers=True, shade=False, rolling_benchmark=True, log_chart=False),
                        prices="Date,Ticker,Adjusted close\n2024-07-02,A,100\n2024-07-02,SPY,200\n",
                        last_session="2024-07-02")
        for key in ("fills.csv", "closes.csv", "balances.csv", "account", "opening", "skipped", "synthetic"):
            del self.log[key]

    def test_new_saves_use_a_versioned_price_basis_and_preserve_input_bytes(self):
        self.assertEqual((self.saved["version"], self.saved["price_basis"]), (2, UNADJUSTED))
        self.assertEqual((self.comparison["version"], self.comparison["price_basis"]), (2, ADJUSTED))
        project = open_project(encoded(self.saved), snapshot_only=True)
        self.assertEqual(project.files["fills.csv"], EVENTS)
        self.assertEqual(project.skipped, [5])
        self.assertEqual(open_project(encoded(self.log)).prices, self.log["prices"].encode())

    def test_missing_mixed_and_unknown_bases_fail_before_restore(self):
        for payload in (self.saved, self.comparison, self.log):
            wrong = UNADJUSTED if payload["price_basis"] == ADJUSTED else ADJUSTED
            missing = payload.copy()
            del missing["price_basis"]
            for bad in (missing, dict(payload, price_basis=wrong), dict(payload, version=1, price_basis=wrong),
                        dict(payload, price_basis="future"), dict(payload, version=True)):
                with self.assertRaises(PortfolioError):
                    open_project(encoded(bad))
        for bad in (dict(self.log, comparison=dict(self.comparison, price_basis=UNADJUSTED)),
                    dict(self.saved, **{"closes.csv": self.log["prices"]}),
                    dict(self.log, prices=PRICES.decode())):
            with self.assertRaises(PortfolioError):
                open_project(encoded(bad))

    def test_v1_log_and_cash_only_dividend_restore_without_reclassification_or_migration(self):
        for obj in [self.comparison, self.saved, self.log]:
            obj["version"] = 1
            del obj["price_basis"]
        read_project(encoded(self.comparison))
        self.assertEqual(open_project(encoded(self.log)).settings["price_source"], "Adjusted-close CSV")
        self.saved["fills.csv"] = (EXAMPLES / "statement/fills.csv").read_text() + (
            "2024-07-15T10:00Z,Dividend,,,,,,,3.50\n")
        reopened = open_project(encoded(self.saved), snapshot_only=True)
        result = statement(read_fills(reopened.files["fills.csv"], reopened.account), reopened.skipped)
        self.assertEqual(result.returns.balance, 1092)
        self.assertEqual(result.income[7].kind, "Unclassified income")
        self.assertEqual(result.daily.Interest.sum(), 0)
        self.assertEqual(result.daily.Dividends.sum(), 0)


class IncomeInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected fetch")))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30)

    def download(self, key):
        url = self.app.download_button(key=key).proto.url
        return self.media.get_file(Path(url).name).content

    def test_income_example_recomputes_ex_date_and_marks_unverified_income(self):
        app = self.app
        app.query_params["demo"] = "income"
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "+23.00 USD")
        self.assertIn(b"23.00 USD more", self.download("statement_insights"))
        self.assertIn(b"DEMO", self.download("income_csv"))
        daily = pd.read_csv(BytesIO(self.download("statement_ledger")))
        self.assertEqual(daily["Original Dividends"].sum(), 2)
        self.assertEqual(daily["What-if Dividends"].sum(), 4)
        self.assertEqual(daily["What-if Interest"].sum(), 1.50)
        app.radio(key="income_date").set_value("July 5").run()
        self.assertEqual(app.metric[0].value, "+21.00 USD")
        self.assertIn(b"21.00 USD more", self.download("statement_insights"))
        self.assertEqual(open_project(self.download("offline_statement")).skipped, [5])
        app.radio(key="income_date").set_value("Unknown").run()
        self.assertEqual(app.metric[0].value, "+21.00 USD")
        self.assertIn("Estimated", app.metric[0].label)
        self.assertTrue(any("Missing ex-date" in w.value for w in app.warning))
        report = self.download("statement_insights")
        self.assertNotIn(b"Line 5", report)  # The sale could change the unidentified dividend.
        self.assertIn(b"Line 4", report)     # DEMO.IS is a different holding.
        self.assertIn(b"2 of 4 trades qualified. 1 estimated", report)
        app.radio(key="statement_source").set_value("Synthetic example").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.warning)
        self.assertEqual(app.metric[0].value, "+21.00 USD")
        self.assertNotIn("income_csv", [d.key for d in app.download_button])

    def test_mismatch_reports_direction_exact_amount_and_shares_without_rewriting_the_source(self):
        app = self.app.run()
        app.radio(key="workspace").set_value("Brokerage statement").run()
        app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for cash, word in ((b"685.00", "below"), (b"680.00", "above")):
            balances = BALANCES.replace(b"682.50", cash).replace(b"DEMO,2", b"DEMO,3")
            if word == "below":
                for name, data in [("fills.csv", EVENTS), ("closes.csv", PRICES)]:
                    app.file_uploader(key="statement_" + name).upload(name, data, "text/csv").run()
            app.file_uploader(key="statement_balances.csv").upload("balances.csv", balances, "text/csv").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("2.50 USD " + word in m.value for m in app.markdown))
            self.assertTrue(any("split ratios" in m.value for m in app.markdown))
            self.assertFalse(app.success)
            saved = open_project(self.download("offline_statement"))
            self.assertEqual(saved.files["balances.csv"], balances)
            self.assertEqual(saved.files["fills.csv"], EVENTS)
