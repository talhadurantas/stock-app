"""The interactive paths must reconcile to the actual closing books."""

import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import pandas as pd

from currencies import Currencies
from decisions import replay_without_order
from portfolio import backtest
from replay_view import allocation, log_events, path_data, statement_events, with_preview
from statements import read_balances, read_closes, read_fills, replay_statement
from transactions import PortfolioError, import_log, parse_log


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "statement"
DATES = pd.date_range("2024-03-04", periods=4)


def log(rows, start=DATES[0], currencies=Currencies(), **prices):
    orders = parse_log(import_log(b"Date,Action,Sell,Buy,Weights,Sell %,Amount,Fee\n" + rows))
    marks = pd.DataFrame({"SPY": 100, **prices}, index=DATES)
    return backtest(marks, orders, "SPY", start, DATES[-1], 0, initial_cash=1000, currencies=currencies)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.fills = read_fills((EXAMPLE / "fills.csv").read_bytes(), "USD")
        self.closes = read_closes((EXAMPLE / "closes.csv").read_bytes(), self.fills, "USD")
        self.end, _ = read_balances((EXAMPLE / "balances.csv").read_bytes())
        self.original = replay_statement(self.fills, self.closes, 0, self.end)
        self.data = dict(measure="Balance", events=statement_events(self.fills, self.end, "USD"),
                         original=path_data(self.original, "Balance"), other=None)

    def preview(self, row):
        return with_preview(self.data, row, lambda line: replay_statement(
            self.fills, self.closes, 0, self.end, skipped=[line]))

    def assert_books(self, path, balances):
        json.dumps(path, allow_nan=False)
        for slices, total in zip(path["books"], balances, strict=True):
            self.assertAlmostEqual(sum(dict(slices).values()), total)

    def test_every_close_with_fx_cash_and_earlier_marks(self):
        original = self.data["original"]
        self.assert_books(original, self.original.daily.Balance)
        self.assertEqual(dict(original["books"][0]), {"DEMO": 400, "Cash": 599})
        self.assertEqual(dict(original["books"][-1]), {"DEMO": 240, "DEMO.IS": 148.5, "Cash": 679})
        self.assertEqual(original["carried"][-2:], [True, False])
        self.assertEqual([e["row"] for e in self.data["events"] if e["day"] == "2024-07-02"], [2, 3])

    def test_preview_uses_one_original_trade_and_preserves_existing_selection(self):
        self.data["other"] = self.preview(4)["other"]
        new = self.preview(5)
        self.assertEqual(new["other"]["ending"], 1088.5)
        self.assertEqual(new["original"]["fees"] - new["other"]["fees"], 1)
        self.assertAlmostEqual(new["other"]["drawdown"] - new["original"]["drawdown"], -2.48, places=2)
        self.assertEqual(dict(new["other"]["books"][-1]), {"DEMO": 480, "DEMO.IS": 148.5, "Cash": 460})
        self.assertEqual(self.data["other"]["ending"], 1059)
        invalid = self.preview(3)
        self.assertIn("insufficient cash or shares", invalid["error"])
        self.assertIs(invalid["other"], self.data["other"])

    def test_cash_events_and_untrusted_row_ids_never_trigger_preview(self):
        calculate = Mock()
        for row in [True, None, 0, 2, 5.0, "5", -1, 999, [5]]:
            self.assertIs(with_preview(self.data, row, calculate), self.data)
        calculate.assert_not_called()

    def test_split_and_withdrawal_preserve_cash_only_and_empty_dates(self):
        fills = read_fills(b"Timestamp,Action,Ticker,Quantity,Price,Currency,FX,Fee,Amount\n"
                           b"2024-03-04T10:00Z,Buy,A,1,100,USD,1,,\n"
                           b"2024-03-05T10:00Z,Split,A,2,,,,,\n"
                           b"2024-03-06T10:00Z,Sell,A,2,55,USD,1,,\n"
                           b"2024-03-07T10:00Z,Withdrawal,,,,,,,110\n", "USD")
        result = replay_statement(fills, pd.DataFrame({"A": [100, 52]}, index=DATES[:2]), 100, DATES[-1])
        path = path_data(result, "Performance per 100")
        self.assert_books(path, result.daily.Balance)
        self.assertEqual(path["books"], [[("A", 100)], [("A", 104)], [("Cash", 110)], []])
        self.assertEqual(path["values"], [100, 104, 110, 110])

    def test_rebased_trading_window_uses_money_in_reporting_currency(self):
        view = log(b"2024-03-04,Initial,,A,50,,,\n2024-03-05,Deposit,,,,,200,\n",
                   start=DATES[2], currencies=Currencies("USD", "TRY"), A=[100, 100, 104, 105],
                   **{"TRY=X": [30, 31, 32, 33]})
        path = path_data(view, "Performance per 100")
        self.assert_books(path, view.account.Balance)
        self.assertAlmostEqual(path["values"][0], 100)
        self.assertAlmostEqual(dict(path["books"][0])["A"], 520 * 32)
        self.assertEqual(log_events(view), [])

    def test_one_close_cash_only_history_and_many_tickers(self):
        view = log(b"2024-03-07,Initial,,,,,,\n")
        path = path_data(view, "Performance per 100")
        self.assertEqual(path["books"], [[("Cash", 1000)]])
        self.assertFalse(log_events(view)[0]["trade"])
        slices = allocation({str(i): i for i in range(8)}, 1000)
        self.assertEqual(len(slices), 7)
        self.assertEqual(slices[-2:], [("Other", 3), ("Cash", 1000)])

    def test_skipping_an_order_removes_all_legs_and_rejects_partial_orders(self):
        rows = b"2024-03-04,Initial,,US,100,,,\n2024-03-06,Sell & Buy,US,TR.IS,100,,,5\n"
        prices = {"US": [100, 100, 100, 105], "TR.IS": 300, "TRY=X": 3}
        view = log(rows, **prices)
        self.assertEqual([e["row"] for e in log_events(view) if e["trade"]], [1, 2, 2])
        alternate = replay_without_order(view, 2)
        self.assertEqual(alternate.account.Balance.iloc[-1], 1050)
        self.assertEqual(view.account.Balance.iloc[-1], 995)
        partial = log(rows.replace(b"2024-03-06", b"2024-03-07"), **prices)
        self.assertFalse(log_events(partial)[-1]["trade"])
        with self.assertRaisesRegex(PortfolioError, "partially executed"):
            replay_without_order(partial, 2)
