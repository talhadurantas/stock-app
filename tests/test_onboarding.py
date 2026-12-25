"""End-to-end workspace transitions with no access to market quotes."""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "merhaba.py"


class HomeTests(unittest.TestCase):
    def setUp(self):
        self.yahoo = self.enterContext(patch("market_data.yf.download", side_effect=AssertionError("Unexpected download")))
        self.app = AppTest.from_file(str(APP), default_timeout=30).run()

    def tearDown(self):
        self.assertFalse(self.app.exception)
        self.yahoo.assert_not_called()

    def test_home_and_demo_shortcuts(self):
        app = self.app
        self.assertEqual(app.radio(key="workspace").value, "Home")
        self.assertFalse(app.data_editor)
        self.assertTrue(app.file_uploader(key="project_file"))
        app.button(key="offline_demo").click().run()
        for line, amount in [(4, "-8.50 USD"), (6, "-1.00 USD"), (5, "+21.00 USD")]:
            app.button(key=f"demo_trade_{line}").click().run()
            self.assertEqual(app.metric[0].value, amount)
            self.assertEqual(app.multiselect[0].value, [line])
            self.assertFalse(app.warning)

    def test_build_validate_and_preserve(self):
        app = self.app
        app.button(key="start_setup").click().run()
        app.number_input(key="new_amount").set_value(1234.)
        app.selectbox(key="new_currency").set_value("TRY")
        app.text_input(key="new_symbols").set_value("aapl, thyao.is")
        app.text_input(key="new_weights").set_value("50, 60")
        app.button(key="create_log").click().run()
        self.assertIn("100", app.error[0].value)
        self.assertFalse(app.data_editor)
        app.text_input(key="new_weights").set_value("50, 30")
        app.button(key="create_log").click().run()
        self.assertEqual(app.radio(key="workspace").value, "Transaction log")
        self.assertEqual(app.selectbox(key="report_currency").value, "TRY")
        self.assertEqual(app.number_input(key="starting_cash").value, 1234.)
        self.assertEqual(app.data_editor[0].value.iloc[0]["Buy"], "AAPL, THYAO.IS")
        self.assertFalse(app.button(key="run").disabled)
        app.radio(key="workspace").set_value("Home").run()
        app.button(key="start_setup").click().run()
        app.button(key="create_log").click().run()
        self.assertIn("Confirm replacement", app.error[0].value)
        app.button(key="cancel_setup").click().run()
        app.radio(key="workspace").set_value("Transaction log").run()
        self.assertEqual(app.number_input(key="starting_cash").value, 1234.)
        self.assertEqual(app.data_editor[0].value.iloc[0]["Weights"], "50, 30")

    def test_import_link_and_cash_only_start(self):
        app = self.app
        app.button(key="start_broker").click().run()
        self.assertEqual(app.radio(key="statement_source").value, "Broker CSV")
        self.assertTrue(app.file_uploader(key="broker_activity"))
        self.assertFalse(app.metric)
        app.radio(key="workspace").set_value("Home").run()
        app.button(key="start_setup").click().run()
        app.number_input(key="new_amount").set_value(300.)
        app.button(key="create_log").click().run()
        self.assertEqual(app.data_editor[0].value.iloc[0]["Buy"], "")
        self.assertFalse(app.button(key="run").disabled)

    def test_statement_deep_link(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.query_params["demo"] = "statement"
        app.run()
        self.assertEqual(app.radio(key="workspace").value, "Brokerage statement")
        self.assertEqual(app.metric[0].value, "+21.00 USD")
