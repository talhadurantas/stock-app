"""Smart imports preserve source lines, reviewed choices and real closing marks."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from brokers import (AUTO, GENERIC, IBKR, T212, broker_rows, decimal_hint, detect_profile, import_broker,
                     suggest_columns)
from offline import open_project
from price_guide import EMPTY_CLOSES, plan_prices
from statements import read_closes, read_fills, replay_statement
from transactions import PortfolioError


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DEMO = EXAMPLES / "statement"
TURKISH, FLEX, INVEST, REVIEW = [(EXAMPLES / "broker" / name).read_bytes()
                                 for name in ("turkish.csv", "flex.csv", "trading212.csv", "review.csv")]
FILLS = read_fills((DEMO / "fills.csv").read_bytes(), "USD")
CLOSES = (DEMO / "closes.csv").read_bytes()
END = pd.Timestamp("2024-07-16")


def convert(data, **kwargs):
    return import_broker(data, "USD", AUTO, "Europe/Istanbul", **kwargs)


class BrokerRecognition(TestCase):
    def test_profiles_and_combined_or_separate_timestamps(self):
        for data, expected in [(TURKISH, GENERIC), (FLEX, IBKR), (INVEST, T212)]:
            self.assertEqual(detect_profile(broker_rows(data)[0]), expected)
        self.assertEqual(read_fills(convert(TURKISH).activity, "USD"), FILLS)
        split = convert(REVIEW, review=True).excluding([7])
        self.assertEqual(read_fills(split.activity, "USD"), FILLS)
        self.assertEqual(read_fills(convert(FLEX).activity, "USD")[0].fee, 1)
        self.assertEqual([f.action for f in read_fills(convert(INVEST).activity, "USD")], ["Deposit", "Buy", "Sell"])

    def test_incomplete_native_exports_stay_in_the_strict_profiles(self):
        for original, label, error in ((FLEX, b"AssetClass", "Missing Flex"),
                                       (INVEST, b"Currency (Total)", "Missing Trading 212")):
            data = original.replace(label, b"Unexpected")
            with self.assertRaisesRegex(PortfolioError, error):
                convert(data)
            with self.assertRaisesRegex(PortfolioError, "require"):
                import_broker(data, "USD", GENERIC, "UTC")
        with self.assertRaisesRegex(PortfolioError, "Mixed broker"):
            detect_profile(["IBCommission", "Currency (Price / share)"])

    def test_invest_charges_conversions_and_inconsistent_amounts_stop_the_import(self):
        for old, new in ((b"USD,1,400", b"TRY,0.1,400"), (b"USD,0,T1", b"USD,1,T1"),
                         (b"400.00", b"405.00"), (b"USD,,D1", b"EUR,,D1"),
                         (b"Market buy", b"Card payment"), (b"USD,1,220", b"USD,2,220")):
            with self.subTest(new=new), self.assertRaisesRegex(PortfolioError, "Broker line"):
                convert(INVEST.replace(old, new))

    def test_ambiguous_thousands_need_confirmation_and_mixed_formats_stop(self):
        data = b"Timestamp;Action;Amount\n2024-07-02 09:00;Deposit;1,000\n"
        self.assertIsNone(decimal_hint(broker_rows(data)[1], {"Amount": "Amount"}))
        with self.assertRaisesRegex(PortfolioError, "number format"):
            convert(data)
        self.assertEqual(read_fills(convert(data, comma=True).activity, "USD")[0].amount, 1)
        self.assertEqual(read_fills(convert(data, comma=False).activity, "USD")[0].amount, 1000)
        with self.assertRaisesRegex(PortfolioError, "Mixed"):
            convert(TURKISH.replace(b"110,00", b"110.00"))

    def test_explicit_action_mapping_applies_to_the_exact_label_only(self):
        data = (b"Trade date,Execution time,Transaction type,Ticker,Filled quantity,Fill price,Trade currency\n"
                b"20240702,141501,ACQUIRE,ABC,1,100,USD\n20240703,162002,REDUCE,ABC,1,99,USD\n")
        fields = suggest_columns(*broker_rows(data))
        self.assertEqual((fields["Timestamp"], fields["Time"]), ("Trade date", "Execution time"))
        with self.assertRaisesRegex(PortfolioError, "line 3"):
            convert(data, actions={"ACQUIRE": "Buy"})
        result = convert(data, actions={"ACQUIRE": "Buy", "REDUCE": "Sell"})
        fills = read_fills(result.activity, "USD")
        self.assertEqual([f.action for f in fills], ["Buy", "Sell"])
        self.assertEqual(fills[0].stamp, pd.Timestamp("2024-07-02T11:15:01Z"))
        with self.assertRaisesRegex(PortfolioError, "completed"):
            convert(data.replace(b"ACQUIRE", b"Cancelled buy"), actions={"Cancelled buy": "Buy"})

    def test_matching_ids_require_explicit_removal_and_conflicting_ids_are_blocked(self):
        result = convert(REVIEW, review=True)
        self.assertEqual(result.matches, {7: 5})
        with self.assertRaisesRegex(PortfolioError, "duplicate execution"):
            _ = result.activity
        with self.assertRaisesRegex(PortfolioError, "repeated"):
            result.excluding([5])
        changed = REVIEW.replace(b"110,00", b"112,00", 1)
        with self.assertRaisesRegex(PortfolioError, "lines 5 and 7.*conflicting"):
            convert(changed, review=True)
        unique = REVIEW.rstrip()[:-1] + b"9\n"
        self.assertFalse(convert(unique).matches)

    def test_equivalent_no_id_matches_can_be_kept_or_excluded_without_renumbering(self):
        data = (b"Time,Side,Symbol,Shares,Price,Currency\n2024-07-02 15:00+03:00,Buy,A,2,100,USD\n\n"
                b"2024-07-02 12:00Z,Buy,A,2.0,100,USD\n2024-07-03 15:00,Sell,A,-2,108,USD\n")
        preview = convert(data)
        self.assertEqual(preview.matches, {4: 2})
        self.assertEqual([f.line for f in read_fills(preview.activity, "USD")], [2, 4, 5])
        self.assertEqual([f.line for f in read_fills(preview.excluding([4]).activity, "USD")], [2, 5])


class ClosingPrices(TestCase):
    def test_suggested_slots_are_unpriced_and_foreign_rates_are_never_inferred(self):
        plan = plan_prices(FILLS, "USD", END)
        self.assertEqual(len(plan.required), 4)
        sheet = list(csv.DictReader(StringIO(plan.worksheet().decode())))
        self.assertEqual(len(sheet), 6)
        for row in sheet:
            self.assertEqual(row["Close"], "")
            self.assertEqual(row["FX"], "" if row["Currency"] == "TRY" else "1.0")
        daily = plan.worksheet(daily=True)
        self.assertIn(b"2024-07-04,DEMO.IS,", daily)
        self.assertNotIn(b"2024-07-04,DEMO,", daily)
        self.assertNotIn(b"2024-07-06,", daily)

    def test_only_post_trade_holdings_require_a_mark_even_with_splits(self):
        data = (b"Time,Action,Symbol,Quantity,Price,Currency\n2024-07-02 15:00,Buy,A,4,100,USD\n"
                b"2024-07-03 14:00,Split,A,2,,\n2024-07-03 15:00,Sell,A,4,50,USD\n"
                b"2024-07-05 14:00,Sell,A,4,50,USD\n")
        fills = read_fills(convert(data).activity, "USD")
        plan = plan_prices(fills, "USD", END)
        self.assertEqual(plan.required, {(pd.Timestamp("2024-07-02"), "A"), (pd.Timestamp("2024-07-03"), "A")})
        self.assertFalse(plan.ending)
        self.assertIn(b"2024-07-12,A,", plan.worksheet(daily=True))
        short = plan_prices(fills, "USD", pd.Timestamp("2024-07-02"))
        self.assertEqual(len(short.gaps()), 1)
        with self.assertRaisesRegex(PortfolioError, "sells more"):
            plan_prices(fills[1:], "USD", END)

    def test_filling_a_gap_preserves_all_other_marks_and_replays_identically(self):
        partial = CLOSES.replace(b"2024-07-08,DEMO,111,USD,1\n", b"")
        plan = plan_prices(FILLS, "USD", END, partial)
        self.assertEqual(plan.gaps(), [(pd.Timestamp("2024-07-08"), "DEMO")])
        table = plan.entry_table()
        with self.assertRaisesRegex(PortfolioError, "positive"):
            plan.complete(table, FILLS)
        table.loc[0, "Close"] = 111
        saved = plan.complete(table, FILLS)
        before = read_closes(CLOSES, FILLS, "USD")
        after = read_closes(saved, FILLS, "USD")
        pd.testing.assert_frame_equal(before, after)
        self.assertEqual(replay_statement(FILLS, after, 0, END).daily.Balance.iloc[-1], 1067.50)

    def test_no_override_of_preexisting_data_and_invalid_edits_are_rejected(self):
        plan = plan_prices(FILLS, "USD", END, CLOSES)
        self.assertEqual(plan.gaps(), [])
        pd.testing.assert_frame_equal(read_closes(plan.worksheet(), FILLS, "USD"), read_closes(CLOSES, FILLS, "USD"))
        partial = CLOSES.replace(b"2024-07-04,DEMO.IS,302,TRY,0.03\n", b"")
        plan = plan_prices(FILLS, "USD", END, partial)
        table = plan.entry_table()
        table.at[0, "Close"] = 302
        with self.assertRaisesRegex(PortfolioError, "positive"):
            plan.complete(table, FILLS)
        table.at[0, "FX"] = .03
        table.at[0, "Ticker"] = "DEMO"
        with self.assertRaisesRegex(PortfolioError, "rows changed"):
            plan.complete(table, FILLS)
        with self.assertRaises(PortfolioError):
            plan_prices(FILLS, "USD", END, CLOSES + b"2024-07-04,DEMO.IS,302,TRY,0.03\n")

    def test_cash_only_and_same_day_exit_need_no_stock_history(self):
        plan = plan_prices(FILLS[:1], "USD", END)
        self.assertEqual(plan.worksheet(), EMPTY_CLOSES)
        data = (b"Time,Side,Symbol,Shares,Price,Currency\n2024-07-02 11:00,Buy,A,2,100,USD\n"
                b"2024-07-02 12:00,Sell,A,2,90,USD\n")
        fills = read_fills(convert(data).activity, "USD")
        self.assertEqual(plan_prices(fills, "USD", END).worksheet(), EMPTY_CLOSES)


class ImportInterface(TestCase):
    def setUp(self):
        self.media = MemoryMediaFileStorage("/mock/media")
        self.enterContext(patch("streamlit.testing.v1.app_test.MemoryMediaFileStorage", return_value=self.media))
        self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected network request")))
        self.app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30)

    def download(self, key):
        url = self.app.download_button(key=key).proto.url
        return self.media.get_file(Path(url).name).content

    def upload(self, data):
        self.app.file_uploader(key="broker_activity").upload("activity.csv", data, "text/csv").run()
        self.assertFalse(self.app.exception)

    def confirm(self):
        next(c for c in self.app.checkbox if c.label.startswith("Use this activity")).check().run()

    def test_guided_review_missing_price_and_portable_reopen(self):
        app = self.app
        app.query_params["demo"] = "import"
        app.run()
        self.assertTrue(app.toggle(key="broker_demo").value)
        self.assertFalse(app.metric)
        self.assertFalse(any(b.key == "converted_csv" for b in app.download_button))
        next(c for c in app.checkbox if c.label == "Exclude repeated line 7").check().run()
        self.assertEqual(read_fills(self.download("converted_csv"), "USD"), FILLS)
        self.confirm()
        self.assertFalse(app.metric)
        self.assertIn(b"2024-07-08,DEMO,,USD", self.download("broker_worksheet"))
        app.number_input[0].set_value(111.).run()
        app.button(key="apply_prices").click().run()
        self.assertFalse(app.exception)
        self.assertIn("1,067.50 USD", [m.value for m in app.metric])
        next(m for m in app.multiselect if m.label == "Skip filled trades").set_value([5]).run()
        self.assertEqual(app.metric[0].value, "+21.00 USD")
        project = open_project(self.download("offline_statement"))
        self.assertTrue(project.synthetic)
        self.assertEqual(project.skipped, [5])
        self.assertNotIn("İşlem", project.files["fills.csv"].decode())
        app.button(key="undo_prices").click().run()
        self.assertFalse(app.metric)
        self.assertFalse(app.exception)

    def test_fill_multiple_prices_and_foreign_rates_without_a_price_file(self):
        app = self.app.run()
        app.button(key="start_broker").click().run()
        self.upload(TURKISH)
        self.confirm()
        app.file_uploader(key="statement_balances.csv").upload(
            "balances.csv", (DEMO / "balances.csv").read_bytes(), "text/csv").run()
        grid = app.data_editor[0]
        self.assertEqual(list(grid.value["Need"]), ["Required"] * 4 + ["Optional"] * 2)
        edits = {0: {"Close": 100.}, 1: {"Close": 302., "FX": .03}, 2: {"Close": 111.},
                 3: {"Close": 319., "FX": .03}, 4: {"Close": 120.}, 5: {"Close": 330., "FX": .03}}
        app.session_state[grid.key] = {"edited_rows": edits, "added_rows": [], "deleted_rows": []}
        app.button(key="apply_prices").click().run()
        self.assertFalse(app.exception)
        self.assertIn("1,067.50 USD", [m.value for m in app.metric])
        self.assertIn(b"2024-07-16,DEMO.IS,330.0,TRY,0.03", self.download("broker_completed"))

    def test_upload_changes_need_new_consent_and_do_not_reuse_mappings(self):
        app = self.app.run()
        app.button(key="start_broker").click().run()
        self.upload(FLEX)
        self.assertEqual(read_fills(self.download("converted_csv"), "USD")[0].fee, 1)
        self.confirm()
        self.assertIn("broker_worksheet", [b.key for b in app.download_button])
        self.upload(INVEST)
        self.assertFalse(any(c.value for c in app.checkbox if c.label.startswith("Use this activity")))
        self.assertFalse(any(b.key == "broker_worksheet" for b in app.download_button))
        self.assertEqual(read_fills(self.download("converted_csv"), "USD")[0].amount, 1000)
        self.upload(TURKISH)
        self.assertEqual(next(r.value for r in app.radio if r.label == "Number format"), "1.234,56")
        self.assertFalse(app.error)

    def test_anonymous_duplicates_need_review_before_use(self):
        app = self.app.run()
        app.button(key="start_broker").click().run()
        line = b"2024-07-02 15:00,Buy,A,2,100,USD\n"
        self.upload(b"Time,Side,Symbol,Shares,Price,Currency\n" + line * 2)
        self.assertFalse(any(b.key == "converted_csv" for b in app.download_button))
        app.checkbox[0].check().run()
        self.assertEqual(len(read_fills(self.download("converted_csv"), "USD")), 2)
        self.confirm()
        app.multiselect[0].set_value([3]).run()
        self.assertEqual(len(read_fills(self.download("converted_csv"), "USD")), 1)
        self.assertFalse(any(c.value for c in app.checkbox if c.label.startswith("Use this activity")))

    def test_unrecognized_cash_action_can_be_assigned_to_a_known_type(self):
        app = self.app.run()
        app.button(key="start_broker").click().run()
        self.upload(b"Time,Side,Amount,Currency\n2024-07-02 10:00,FUND ACCOUNT,250,USD\n")
        self.assertFalse(any(b.key == "converted_csv" for b in app.download_button))
        next(s for s in app.selectbox if s.label == "Line 2").select("Deposit").run()
        self.assertFalse(app.error)
        self.assertEqual(read_fills(self.download("converted_csv"), "USD")[0].action, "Deposit")
