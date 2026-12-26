"""Mobile entry follows the same rules as the editable table."""

from datetime import date
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from appearance import loading


APP = Path(__file__).resolve().parents[1] / "merhaba.py"


class EntryTests(TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.app.radio(key="workspace").set_value("Transaction log").run()

    def submit(self):
        self.app.button(key="submit_transaction").click().run()
        self.assertFalse(self.app.exception)

    def test_append_keeps_table_changes_and_scenario_independent(self):
        app = self.app
        app.toggle(key="compare_scenario").set_value(True).run()
        app.session_state[app.data_editor[0].key] = {
            "edited_rows": {0: {"Buy": "A,B,C"}}, "added_rows": [], "deleted_rows": []}
        app.session_state[app.data_editor[1].key] = {
            "edited_rows": {1: {"Skip": True}}, "added_rows": [], "deleted_rows": []}
        app.run()
        self.assertTrue(app.session_state["scenario_draft"].iloc[1]["Skip"])
        app.text_input(key="entry_0_Buy_buy").set_value(" nvda ")
        app.text_input(key="entry_0_Buy_weights").set_value("35")
        app.date_input(key="entry_0_Buy_date").set_value(date(2024, 3, 4))
        app.number_input(key="entry_0_Buy_fee").set_value(0.5)
        self.submit()
        self.assertFalse(app.error)
        original, scenario = app.session_state["editor_draft"], app.session_state["scenario_draft"]
        self.assertEqual(len(original), 5)
        self.assertEqual(original.iloc[0]["Buy"], "A,B,C")
        self.assertEqual(original.iloc[-1][["Date", "Action", "Buy", "Weights", "Fee"]].tolist(),
                         ["2024-03-04", "Buy", "NVDA", "35", "0.5"])
        self.assertEqual(len(scenario), 4)
        self.assertTrue(scenario.iloc[1]["Skip"])
        self.assertEqual(app.text_input(key="entry_1_Buy_buy").value, "")

    def test_invalid_trade_leaves_the_original_log_untouched_and_can_be_corrected(self):
        app = self.app
        original = app.data_editor[0].value.copy()
        app.selectbox(key="entry_action").set_value("Sell & Buy").run()
        app.text_input(key="entry_0_Sell & Buy_sell").set_value("AAPL")
        app.text_input(key="entry_0_Sell & Buy_fractions").set_value("20")
        app.text_input(key="entry_0_Sell & Buy_buy").set_value("NVDA, AAPL")
        app.text_input(key="entry_0_Sell & Buy_weights").set_value("55,60")
        self.submit()
        self.assertIn("more than 100", app.error[0].value)
        self.assertTrue(original.equals(app.data_editor[0].value))
        app.text_input(key="entry_0_Sell & Buy_weights").set_value("55,45")
        self.submit()
        self.assertFalse(app.error)
        self.assertEqual(app.data_editor[0].value.iloc[-1][["Sell", "Sell %", "Buy", "Weights"]].tolist(),
                         ["AAPL", "20", "NVDA, AAPL", "55,45"])

    def test_cash_entry_uses_amount_and_clears_inapplicable_fields(self):
        app = self.app
        app.selectbox(key="entry_action").set_value("Fee").run()
        self.submit()
        self.assertIn("positive Amount", app.error[0].value)
        app.number_input(key="entry_0_Fee_amount").set_value(12.5)
        self.submit()
        self.assertFalse(app.error)
        self.assertEqual(app.data_editor[0].value.iloc[-1][["Action", "Amount", "Buy", "Fee"]].tolist(),
                         ["Fee", "12.5", "", ""])


class FeedbackTests(TestCase):
    @patch("appearance.st.empty")
    def test_indicator_explains_work_and_clears_even_when_the_operation_fails(self, empty):
        slot = empty.return_value
        with self.assertRaisesRegex(ValueError, "unavailable"):
            with loading("Comparing <demo>"):
                status = slot.html.call_args.args[0]
                self.assertIn('role="status"', status)
                self.assertIn('Comparing &lt;demo&gt;', status)
                slot.empty.assert_not_called()
                raise ValueError("unavailable")
        slot.empty.assert_called_once()
