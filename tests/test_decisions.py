import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from cashflows import account_return, xirr
from currencies import Currencies
from decisions import balance_changes, portfolio_decisions, statement_breakdown, statement_decisions
from portfolio import backtest, replay
from statements import read_balances, read_closes, read_fills, replay_statement
from transactions import import_log, parse_log


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "statement"
DAYS = pd.date_range("2024-03-04", periods=4)


def model(source, *, start=None, currencies=Currencies(), interest=0, **series):
    prices = pd.DataFrame({"SPY": 100, **series}, index=DAYS)
    trades = parse_log(import_log(b"Date,Action,Sell,Buy,Weights,Sell %,Amount,Fee\n" + source))
    return backtest(prices, trades, "SPY", start or DAYS[0], DAYS[-1], interest,
                    initial_cash=1000, currencies=currencies)


class MoneyWeightedTests(unittest.TestCase):
    def test_irregular_dated_excel_example(self):
        # https://support.microsoft.com/en-us/excel/functions/xirr-function
        flows = [("2008-01-01", -10000), ("2008-03-01", 2750), ("2008-10-30", 4250),
                 ("2009-02-15", 3250), ("2009-04-01", 2750)]
        self.assertAlmostEqual(xirr(reversed(flows)), 0.37336253351883153, places=11)

    def test_actual_days_cash_flow_signs_and_complete_withdrawal(self):
        start, year, end = pd.date_range("2021-03-01", periods=3, freq="365D")
        # 100 grows to 110, followed by a net deposit of 90. The second year ends at 220.
        account = account_return(start, 100, [(year, 100), (year, -10), (end, -220)], end, 0, 5)
        self.assertAlmostEqual(account.xirr, 0.10)
        self.assertEqual(account.contributed, -30)
        self.assertAlmostEqual(xirr([(start, -100), (year, 90)]), -0.1)
        self.assertAlmostEqual(xirr([(start, -100), (year, 100)]), 0)
        self.assertAlmostEqual(xirr([(start, -100), (start + pd.Timedelta(days=366), 110)]),
                               1.1 ** (365 / 366) - 1)

    def test_undefined_and_ambiguous_flows(self):
        dates = pd.date_range("2021-03-01", periods=4, freq="365D")
        for amounts in ([], [-100], [100, 200], [-100, 230, -132], [-100, 600, -1100, 600],
                        [-100, np.nan], [-100, np.inf]):
            with self.subTest(amounts=amounts):
                self.assertTrue(math.isnan(xirr(zip(dates, amounts))))
        self.assertTrue(math.isnan(xirr([(dates[0], -100), (dates[0], 125)])))

    def test_report_currency_and_pre_window_payments(self):
        view = model(b"2024-03-04,Initial,,A,50,,,2\n"
                     b"2024-03-05,Deposit,,,,,200,\n"
                     b"2024-03-06,Withdrawal,,,,,100,\n"
                     b"2024-03-07,Fee,,,,,3,\n", start=DAYS[2], currencies=Currencies("USD", "TRY"),
                     A=100, **{"TRY=X": [30, 31, 32, 33]})
        self.assertEqual(view.returns.contributed, 30000 + 6200 - 3200)
        self.assertEqual(view.returns.fees, 60 + 99)
        self.assertEqual(view.account.Fees.sum(), 99)
        expected = xirr(zip(DAYS, [-30000, -6200, 3200, 1095 * 33]))
        self.assertAlmostEqual(view.returns.xirr / expected, 1)
        self.assertEqual(view.returns.start, DAYS[0])
        self.assertEqual(view.ledger.index[0], DAYS[2])
        skipped = portfolio_decisions(view).iloc[0]
        self.assertEqual(skipped["Fees saved if skipped"], 60)
        self.assertAlmostEqual(skipped.Impact, -66)  # Includes the later FX change on the saved fee.


class StatementImpactTests(unittest.TestCase):
    def setUp(self):
        self.fills = read_fills((EXAMPLE / "fills.csv").read_bytes(), "USD")
        self.closes = read_closes((EXAMPLE / "closes.csv").read_bytes(), self.fills, "USD")
        self.end, _ = read_balances((EXAMPLE / "balances.csv").read_bytes())
        self.original = replay_statement(self.fills, self.closes, 0, self.end)

    def test_demo_ranking_excludes_dependent_trade_and_reconciles_sale(self):
        table = statement_decisions(self.fills, self.closes, 0, self.original).set_index("Line")
        self.assertEqual(list(table.index), [4, 6, 5, 3])
        self.assertEqual(table.at[3, "Status"], "Unavailable")
        self.assertIn("line 5", table.at[3, "Notes"])
        self.assertTrue(pd.isna(table.at[3, "Impact"]))
        np.testing.assert_allclose(table.Impact.iloc[:3], [8.5, 1, -21])
        self.assertEqual(table.at[5, "Opportunity cost"], 21)
        self.assertAlmostEqual(table.at[5, "Drawdown change if skipped (pp)"], -2.481049, places=5)
        alternative = replay_statement(self.fills, self.closes, 0, self.end, skipped=[5])
        self.assertEqual(table.at[5, "Balance if skipped"], alternative.returns.balance)
        self.assertEqual(table.at[5, "XIRR if skipped (%)"], 100 * alternative.returns.xirr)
        self.assertAlmostEqual(self.original.returns.xirr, 1.0675 ** (365 / 14) - 1)
        detail = statement_breakdown(self.fills, [5], self.closes, self.original, alternative).iloc[0]
        self.assertEqual((detail["Share change"], detail["Fill price"], detail["Closing price"]), (2, 110, 120))
        self.assertEqual((detail["Change before fees"], detail["Fees saved"]), (20, 1))

    def test_grouped_skips_include_converted_fills_and_fees(self):
        skip = [4, 5, 6]
        alt = replay_statement(self.fills, self.closes, 0, self.end, skipped=skip)
        rows = statement_breakdown(self.fills, skip, self.closes, self.original, alt).set_index("Ticker")
        self.assertEqual(rows.at["DEMO.IS", "Lines"], "4, 6")
        self.assertAlmostEqual(rows.at["DEMO.IS", "Change before fees"], -10.5)
        self.assertAlmostEqual(rows["Ending balance change"].sum(), alt.returns.balance - self.original.returns.balance)

    def test_skipping_full_sale_preserves_split_and_flags_scenario_only_stale_price(self):
        fills = read_fills(b"Timestamp,Action,Ticker,Quantity,Price,Currency,FX,Fee,Amount\n"
                           b"2024-03-04T10:00:00Z,Buy,A,2,10,USD,1,,\n"
                           b"2024-03-05T10:00:00Z,Sell,A,2,15,USD,1,1,\n"
                           b"2024-03-06T10:00:00Z,Split,A,2,,,,,\n"
                           b"2024-03-08T10:00:00Z,Buy,A,1,8,USD,1,,\n", "USD")
        closes = pd.DataFrame({"A": [10, 15, 9, 999]}, index=[*DAYS[:3], pd.Timestamp("2024-03-08")])
        base = replay_statement(fills, closes, 100, DAYS[-1])
        alt = replay_statement(fills, closes, 100, DAYS[-1], skipped=[3])
        sale = statement_decisions(fills, closes, 100, base).set_index("Line")
        self.assertEqual(set(sale.index), {2, 3})
        self.assertEqual(sale.at[3, "Status"], "Estimate")
        self.assertIn("2024-03-06", sale.at[3, "Notes"])
        self.assertEqual(sale.at[3, "Impact"], -7)
        detail = statement_breakdown(fills, [3], closes, base, alt).iloc[0]
        self.assertEqual((detail["Share change"], detail["Change before fees"]), (4, 6))


class ModelImpactTests(unittest.TestCase):
    def test_cash_only_opening_is_not_an_unavailable_trade(self):
        source = (b"2024-03-04,Initial,,,,,,\n"
                  b"2024-03-05,Deposit,,,,,100,\n"
                  b"2024-03-06,Fee,,,,,10,\n")
        self.assertTrue(portfolio_decisions(model(source)).empty)
        funded = model(source + b"2024-03-07,Buy,,A,100,,,\n", A=100)
        self.assertEqual(portfolio_decisions(funded)["Row"].tolist(), [4])

    def test_exchange_legs_count_as_one_decision_and_a_partial_switch_is_excluded(self):
        source = (b"2024-03-04,Initial,,US,100,,,\n"
                  b"2024-03-06,Sell & Buy,US,TR.IS,100,,,5\n")
        prices = {"US": [100, 100, 100, 105], "TR.IS": 300, "TRY=X": 3}
        view = model(source, **prices)
        self.assertEqual(view.history["Log row"].tolist(), [1, 2, 2])
        table = portfolio_decisions(view).set_index("Row")
        self.assertEqual(table.at[2, "Impact"], -55)
        self.assertEqual(table.at[2, "Fees saved if skipped"], 5)
        partial = model(source.replace(b"2024-03-06", b"2024-03-07"), **prices)
        pending = portfolio_decisions(partial).set_index("Row")
        self.assertEqual(pending.at[2, "Status"], "Unavailable")
        self.assertIn("partially executed", pending.at[2, "Notes"])

    def test_skipping_a_sale_cannot_fund_a_later_withdrawal(self):
        result = model(b"2024-03-04,Initial,,A,100,,,\n"
                       b"2024-03-05,Sell,A,,,,,\n"
                       b"2024-03-06,Withdrawal,,,,,100,\n", A=100)
        table = portfolio_decisions(result).set_index("Row")
        self.assertEqual(table.at[2, "Status"], "Unavailable")
        self.assertIn("Row 3", table.at[2, "Notes"])
        self.assertIn("withdrawal", table.at[2, "Notes"])

    def test_original_funding_survives_removing_only_trade_and_model_reuses_prices(self):
        result = model(b"2024-03-04,Initial,,A,100,,,10\n", A=[100, 110, 105, 120], interest=5)
        with patch("market_data.yf.download", side_effect=AssertionError("unexpected quote request")):
            trade = portfolio_decisions(result).iloc[0]
        self.assertAlmostEqual(trade.Impact, 990 * 1.2 - 1000 * 1.05 ** (3 / 252))
        self.assertEqual(trade["Fees saved if skipped"], 10)
        self.assertEqual(trade["Opportunity cost"], 0)
        self.assertAlmostEqual(trade["XIRR if skipped (%)"], 100 * (1.05 ** (365 / 252) - 1))

    def test_fixed_later_rules_rebalance_and_unheld_sale(self):
        result = model(b"2024-03-04,Initial,,A,100,,,\n"
                       b"2024-03-05,Sell & Buy,A,B,100,,,\n"
                       b"2024-03-06,Rebalance,,C,100,,,\n",
                       A=[100, 100, 120, 300], B=[100, 100, 90, 50], C=[100, 100, 100, 110])
        table = portfolio_decisions(result).set_index("Row")
        self.assertEqual(table.at[1, "Status"], "Unavailable")
        self.assertIn("Row 2", table.at[1, "Notes"])
        self.assertAlmostEqual(table.at[2, "Impact"], -330)
        self.assertAlmostEqual(table.at[2, "Opportunity cost"], 330)
        self.assertAlmostEqual(table.at[3, "Impact"], 490)
        self.assertAlmostEqual(result.returns.balance, 990)

    def test_separate_deposit_and_fee_effects_and_no_order(self):
        result = model(b"2024-03-04,Initial,,A,100,,,\n"
                       b"2024-03-05,Buy,,B,100,,,\n"
                       b"2024-03-06,Deposit,,,,,100,\n"
                       b"2024-03-07,Fee,,,,,5,\n", A=100, B=100)
        other = replay(result.inputs, result.trades[:2])
        self.assertEqual(list(balance_changes(result.returns, other.returns).values()), [-100, 0, 5, -95])
        table = portfolio_decisions(result).set_index("Row")
        self.assertEqual(set(table.index), {1, 2})
        self.assertIn("no orders", table.at[2, "Notes"])

    def test_earlier_price_is_labeled_even_if_original_sold_everything(self):
        result = model(b"2024-03-04,Initial,,A,100,,,\n2024-03-05,Sell,A,,,,,\n",
                       A=[100, 110, 120, np.nan])
        table = portfolio_decisions(result).set_index("Row")
        self.assertEqual(table.at[2, "Status"], "Estimate")
        self.assertIn("2024-03-06", table.at[2, "Notes"])
        self.assertEqual(table.at[2, "Impact"], -100)


if __name__ == "__main__":
    unittest.main()
