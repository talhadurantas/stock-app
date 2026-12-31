# Portfolio Visualizer

Replay a transaction log, change individual decisions in a separate scenario, and compare both with the original holdings and a benchmark. The app reports actual account money, performance per 100, maximum drawdown, and the contribution of each holding.

## Getting started

- **Try the offline statement demo** opens a fictional US and Istanbul portfolio. Choose a trade to replay without it. The change in balance and the change in the largest drop are shown together. Expand the selection to skip more than one trade.
- **[Try the income example](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=income)** to see why the same recorded dividend can change a sale comparison by USD 21 or USD 23. Switch the ex-date or leave it unknown.
- **[Did a 30% gain beat inflation?](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=purchasing-power)** opens a fictional lira portfolio with real monthly reference data. Compare its gains with consumer prices or see how many grams of gold it could buy.
- **[Try the international example](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=international)** to compare the same four holdings in USD, TRY, EUR and CHF. The bundled fictional prices work offline. The what-if sale entered on the Swiss holiday moves to the next trading day.
- **Build a portfolio** creates an opening row from the funding date, starting cash and currency. Leave tickers blank for cash, or use comma-separated symbols and optional percentages. The setup uses SPY and zero interest and risk-free rates. Review the settings before running the analysis. Replacing an existing draft requires a checkbox.
- **Import broker CSV** recognizes supported exports, previews transactions and checks for possible duplicates. Remove personal fields first. [Try a fictional import](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=import) to practice reviewing a duplicate and supplying a missing price.
- **Open a saved project** restores a JSON file. You can also select **Transaction log** for the editable example and CSV import, or **Brokerage statement** to work with recorded trades.

## Personal accounts and saved portfolios

The [public app](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/) opens in guest mode. The demo, analysis tools and offline downloads work without an account.

1. Expand **My portfolios** below the navigation bar. Select **Sign in with Puter** and complete sign-in in the Puter window. You can use an existing account or create one there. Returning users may already have a Puter session in their browser.
2. Choose a separate portfolio passphrase of at least 12 characters. Store it in a password manager. **Losing the passphrase means losing access to your encrypted copies.** The passphrase takes effect with the first saved copy.
3. Run a transaction log analysis or open a reconciled brokerage statement. Under **My portfolios**, enter a name and choose **Save a copy**. Each click creates a new version, even with the same name. The app saves the same inputs, prices and what-if choices as **Save offline project**. Unsaved edits stay in the current session.
4. On another device open the same site, sign in to the same Puter account and unlock your portfolios. Choose a dated copy, select **Open copy** and confirm which workspace it will replace. **Refresh list** picks up new saves from other devices. Deleting a copy affects every device.

The portfolio name and project are encrypted in the browser before upload to the [app directory in your Puter account](https://docs.puter.com/security/). When you open a copy, the browser sends the decrypted project to the Streamlit app for validation and replay in memory. The same app processes guest uploads. The app does not send the portfolio passphrase or Puter credentials to Python. Use **Sign out and clear** to discard both workspaces in this tab. Close other open tabs and sign out of Puter separately on shared computers.

Use the same website address on each device. A local development server has its own library. Cloud copies are limited to 12 MiB each and to the space available in the Puter account. Keep a separate offline backup in a private location. Downloaded JSON files are readable without a passphrase.

## Portfolio insights

Open the statement demo, supply your closing statement or run a transaction log. **Insights** summarizes the original account using the same prices and calculations as the replay. No AI service or additional price request is involved.

- **Gain or loss since funding** separates net contributions from investment results. Fees are already reflected in the balance. The cash-flow-adjusted return and the biggest drop cover the chart window, even if the account was funded earlier.
- **Biggest drop** shows the peak, low and first recovery date when available. It measures performance per 100 so withdrawing money does not count as an investment loss.
- **Largest trade effect** compares the ending balance with and without one original trade. It selects the largest absolute change in either direction, then compares the depth of the two worst declines. This is a historical comparison. Changing the selected scenario leaves this report unchanged.
- **How these insights were calculated** shows the underlying numbers, coverage and assumptions. Use **Download insights** for a statement or **Summary report** in the transaction log to save the text.

Estimated and impossible replays are excluded from trade highlights. An earlier closing price at the end of the original history or a reconciliation mismatch pauses the highlight. The report compares trades automatically for smaller histories. For larger ones, select **Rank trades** under **Decision impact** to run the full comparison and update the report. The app never names a winner from a sample.

## Performance attribution

Open **Attribution** in either workspace to see how the portfolio earned or lost money over the chart dates. Each row shows an amount in the reporting currency and a contribution in percentage points (pp). The points add up to the cash-flow-adjusted return, allowing for rounding.

- **By holding** includes positions you sold, cash and a separate fee total. Each holding includes its currency effect. For larger portfolios, the chart shows the six largest contributions by absolute amount and groups the rest. **How contributions add up** lists every holding.
- **By source** separates share prices, currency moves, cash income and fees. Currency moves revalue the previous exposure at the new exchange rate. The local price change uses that same new rate, so the interaction goes into share prices. Cash in another account currency also has a currency effect.
- **Original**, **What-if** and **Difference** compare a saved scenario or skipped trades with the original replay. Difference subtracts original contributions from the alternative. It excludes changes in principal. Trade effects explain the same result and are never added to the total again.

In the statement demo, DEMO gained $60 and DEMO.IS gained $10.50. After $3 in fees, the account gained **$67.50 (6.75%)**. Choose **By source** and **Difference** with the July 8 sale skipped. The extra **$21 (2.10 pp)** consists of $20 from share prices and $1 in saved fees.

The transaction log uses adjusted prices, which already reflect the provider's adjustments for dividends and splits. Cash income is modeled interest. A brokerage statement uses recorded fills to revalue shares held just before each trade, then uses unadjusted closing prices on the shares left. Splits preserve value. Cash income includes dividends, interest and payments that cannot be classified. A linked dividend contributes to the paying holding.

Deposits and withdrawals change fund units. Each gain or loss uses the units outstanding when it occurred. A chart starting after funding measures changes from its first closing balance and excludes earlier gains and fees. The app checks the money and return totals at every close. A statement mismatch pauses attribution until closing cash and share counts reconcile.

**Attribution CSV** includes unrounded amounts and points for each holding and source across available histories. **Daily ledger CSV** and **Download statement replay** include daily contributions by source for the original and any what-if history. **Summary report** in the transaction log includes totals by source.

## Risk intelligence

Open **Risk** in either workspace. Turn on **Use what-if history** to inspect the selected scenario or skipped trades without changing the original, the replay or the What-If Lab. All calculations use the chart dates and the prices already loaded. A statement must reconcile before its risk report is available.

- **Concentration** shows the closing value by holding, including cash. The largest holding has two weights, one for the whole account and one for the invested portion. **Effective holdings** gives the equivalent number of equal positions. Divide each security's value by total securities, square and sum those fractions, then take the reciprocal. Cash and correlations are excluded. For more than five positions, the chart groups the rest and the details show every holding.
- **Correlations** compares percentage returns for pairs of closing holdings, including available dates before purchase. Each pair uses only dates when both securities have an observed close. A shared return can span more than one day. Pearson correlation is unavailable for constant returns or fewer than five shared returns. The app flags fewer than 30 returns as a short sample. For larger portfolios, choose up to eight holdings at a time.
- **Stress tests** applies historical price and currency moves to the closing amounts. The test holds that starting mix without trading, rebalancing, new fees or cash income. Each move spans consecutive dates with observed closes for every closing security. The app finds the lowest return across 1, 5, 21 or 63 moves when enough data exists. The worst dates can differ by history. **Choose dates** uses the first and last shared closes inside the range. **Deepest account decline** is available when both peak and low have shared closes. **Account then** gives the actual cash-flow-adjusted return for comparison.
- **Recoveries** lists declines by depth using performance per 100. The timeline runs from the last high before a decline to the first close back at or above that high. The opening 100 counts, including when a fee lowers the first close. Durations are calendar days. For ongoing declines, elapsed time ends at the last chart date and the recovery date stays blank.

Log prices reflect the provider's split and dividend adjustments. Statement prices reflect recorded splits and exchange rates, excluding cash dividends. The app identifies closing allocations that use earlier prices. The stress test illustrates a past move using holdings known at the end of the chart. It cannot predict a future loss.

In the [statement demo](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=statement), DEMO is 22.48% of the whole account and 61.78% of the invested portion. Repeating the July 8–9 move on the closing mix would cost $12.49 (1.17%). The actual account fell 1.12% over those dates. Open **Risk details and CSV** to inspect and download the selected analysis.

## Investor behavior

Choose **Behavior** in either workspace to review the trades behind the results. **Use what-if trades** switches just this report to the selected alternative. Open **Behavior details and CSV** to inspect or download the rows for the current view. The report uses prices already loaded and requires a reconciled brokerage statement in the statement workspace.

- **Sale timing** compares each sale with the quantity-weighted average entry price and then with the 5th, 20th or 60th observed close after the sale, or the final chart close. A missing later price stays blank and that sale is left out of the follow-up count. The comparison excludes trading fees and cash income. Use **Decision impact** to see what skipping a trade would have done to the account.
- **Below cost** counts observed closes below average entry while the position was open. Missing prices neither extend nor end a stretch. The report compares the median age of positions sold at a gain and at a loss. Age starts with the first purchase and resets after a full exit.
- **Trading pace** shows trading days, fees and the busiest months. A quick reversal means switching between buying and selling the same security on separate instructions within seven calendar days. Planned rebalancing can also produce these switches. Each log row counts once, even when it trades several stocks.

Prices use the reporting currency. Statement quantities and prices reflect recorded splits. Transaction log prices include the provider’s split and dividend adjustments. Purchases before the first chart date establish entry cost and age, while activity counts start on the chart.

In the [statement demo](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=statement), DEMO sold at $110 against a $100 average entry. Five closes later it was $116, up another 5.45%. One sale is too little evidence to establish a habit.

## Advanced What-If Lab

Open **What-If Lab** from the section links in either workspace. Choose an original trade, change one decision and select **Run experiment**. Each run compares the ending balance, fees and biggest drop against the same original history. The chart tracks actual money. The drop and return use the cash-flow-adjusted curve over the chart window.

- **Try a different date.** A statement uses that ticker's supplied unadjusted close converted at that day's FX, after all recorded activities on the chosen UTC date. Share counts adjust across splits. The log moves the whole instruction and uses the next eligible exchange close for each leg. A delayed opening allocation spends available cash. The funding date stays fixed.
- **Change size.** Enter a new share count for a booked fill or a percentage for one side and ticker of a modeled order. A sale uses a fraction of the position. Purchases use the original order's budget rules. Other percentages stay fixed. Flat fees stay unchanged in account currency.
- **Hold instead.** Skip the sale and its fee. A switch or rebalance also skips its linked purchases. Subsequent trades still apply.

Statements keep other fills and interest fixed. Ordinary dividends follow the [cash income rules](#cash-income-and-eligibility). Log experiments recalculate later instructions using the loaded prices. Invalid orders show the conflict. Earlier ending prices are flagged as estimates. Experiments do not change the original, saved scenario, skip selection or Portfolio insights.

The last five distinct experiments stay in the session for this analysis. **Download experiments** saves the summary as CSV. A new analysis or changed statement starts a fresh history. Project files exclude lab runs.

In the fictional example, selling two DEMO shares on July 5 at 104 instead of July 8 at 110 costs 12 USD. Selling just one share on July 8 adds 10 USD. Holding both instead adds 21 USD including the saved fee, with a bigger drop from peak to low.

## Portfolio replay

Open the statement demo or run a transaction log. The replay starts at the last close. Press **Play** to watch it from the beginning. Drag the date slider, use its arrow keys, or select a point on the chart. On long histories, playback samples closes and pauses at activity dates. The slider reaches every valuation.

- Dots and the previous and next buttons show the original activity on that date. Values and allocation reflect the close after **all** of that day's activity. The ring shows the five largest holdings, any remaining holdings as **Other**, and cash in the reporting currency. Switch between the two paths to compare allocations.
- **Preview without this trade** compares the original with just that trade removed, including any other legs of the same instruction. Later rules or booked fills are replayed using the existing prices. An invalid replay explains the conflict. **Clear preview** returns to your configured comparison.
- A preview affects only the replay panel. To save or export a change, use the skipped-trades selector or edit the scenario log. Earlier closing prices are flagged when used.

## Phone controls and feedback

- Use **Replay** in the section links to jump straight to the chart. On a phone, the summary fits into two columns and the date slider spans the full chart width.
- In **Transaction log**, open **Add a transaction** and choose the type first. The form shows the relevant fields. **Add to log** checks the row together with the existing table. You can still edit the table directly. The what-if draft stays independent.
- **Sound off** in the header enables quiet clicks on deliberate actions. Use the same control to mute them. Only the on/off preference is stored in this browser tab when session storage is available. Playback and scrubbing stay silent.
- Loading indicators track calculations and disappear on completion or error. Turn on reduced motion in your device settings to remove decorative transitions. Playback still starts only when you press **Play**.

## Appearance

Choose System, Light or Dark from the top-right **⋮** menu. The original path is solid blue and the what-if path is dashed purple. For a statement, switch between the account balance and a starting value of 100 adjusted for deposits and withdrawals. The comparison uses the same recorded activity and fees in both chart views.

## Run locally

Open a terminal in the repository root. These commands use Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run merhaba.py
```

Use `python3` in the first command if it already points to Python 3.12. Streamlit opens the app in your browser. Select **Transaction log** and **Run analysis** to try the preloaded tech example, or use **Import or export transaction CSV** to load your previous transaction export. Yahoo Finance price downloads require internet access. For a licensed or internally supplied history, choose **Price history → Adjusted-close CSV** in **Advanced settings**. Supply one row per date and ticker with columns `Date,Ticker,Adjusted close`, including the benchmark and required exchange rates (`TRY=X`, `EUR=X`, `CHF=X`). Use [the international example](examples/international/prices.csv) as a template. Include the last benchmark and FX observations on or before funding. This path uses only the uploaded snapshot. Comparison JSON remembers the selected source and the two logs. Reattach the CSV when reopening it.

You can switch between **Transaction log** and **Brokerage statement** during a session. Your edits, settings, skipped trades and uploads will still be there when you return. Use the remove button next to a retained file to clear it. Save a comparison before leaving the session. Opening a saved comparison clears any previous price attachment so you can supply the correct history.

## Save an offline project

Choose **Save offline project** after a successful analysis or statement replay. Open **Save and reopen comparisons** in either workspace, upload the JSON file and click **Open**. The app switches to the saved workspace and recalculates using the included data. A local installation can replay these files with no internet connection after installing the dependencies. The hosted app still needs an internet connection.

| Project | Included in the JSON |
| --- | --- |
| Transaction log | Original log, optional scenario and skips, financial and chart settings, native adjusted prices, benchmark, FX and last valuation date |
| Brokerage statement | Account currency, starting cash, activity, unadjusted closes, closing balances, skipped fills and optional comparison exchange rates |

When **Show purchasing power** is active with valid results, the offline project also includes the monthly reference levels, the selected measure and the names of any custom columns. The snapshot replays without contacting a source. Uncheck **Use data saved with this project** to compare against the included levels or request updated data. Disabling the view omits monthly data from the next save.

Reopened logs use **Adjusted-close CSV** with the embedded price history attached. The saved date limits the replay. To update prices or add new tickers, replace the price file or select Yahoo Finance and run the analysis again. The smaller **Save both logs and settings** download still works if you prefer to supply prices separately.

The JSON contains readable financial data. Keep it private. Remove personal fields before uploading any file to the hosted app. The broker converter saves the normalized activity in the project and omits unrelated broker fields. Only date, ticker and rate are kept from the optional FX comparison file. Other statement CSVs are stored as supplied.

New project and comparison files use format version 2. The `price_basis` is `adjusted` for logs and `unadjusted_plus_events` for statements. This keeps separate dividend payments out of adjusted-price replays. An inconsistent basis or a missing version 2 basis stops the import. Version 1 files still open with their original workspace rules. Saving again creates a new file and keeps the same price basis. No prices are converted. The app cannot detect an incorrectly labeled series from its values alone.

## Import brokerage activity

1. Select **Brokerage statement → Broker CSV**. Enter the account currency and the cash balance immediately before the first activity. Start with an all-cash account.
2. Upload one UTF-8 file. The importer checks column names for Interactive Brokers Flex and Trading 212 Invest. Other spreadsheets use the English or Turkish mapper. Confirm the time zone for timestamps without an offset. Explicit offsets take precedence. Review the UTC dates, prices, quantities, fees and FX in the preview.
3. Resolve repeated transactions and choose **Use this activity for the replay**. Add independent closing balances, then upload unadjusted closes or enter the missing prices in the app. You can also download just the converted activity.
4. Use the links below the workspace navigation to reach reconciliation, skipped trades, price freshness or the trade ranking. In the transaction log, the shortcuts lead to the editor, returns, account, ranking and exports.

### English or Turkish CSV

Use comma, semicolon or tab separators. Check **Number format** and **Match spreadsheet columns**. The importer suggests a decimal separator only if the numbers are consistent. For an ambiguous value like `1,000`, choose whether it represents one or one thousand. Supply a combined timestamp or separate date and time columns in ISO or day-first format. Map unfamiliar transaction labels explicitly. Each selection applies to every occurrence of that exact label in this file.

Buys and sales need a symbol, quantity, price and currency. Trade fees are positive amounts in account currency. A blank fee means zero. Foreign trades need the booked account currency per unit of quote currency. Deposits, withdrawals, fees, interest and dividends use Amount. The importer treats Faiz as Interest and Temettü as Dividend. For ordinary cash dividends, map the paying symbol and the confirmed ex-dividend date where available. Splits use Quantity as the share ratio. Currency codes are USD, TRY, EUR or CHF, with TL also accepted for TRY.

Try the [fictional Turkish export](examples/broker/turkish.csv) with USD, zero opening cash, Europe/Istanbul, decimal commas and the [example closes](examples/statement/closes.csv) and [balances](examples/statement/balances.csv). Skipping line 5 adds USD 21. This is a spreadsheet importer. Midas PDF statements need conversion to the supported columns first.

### Interactive Brokers Flex

Use one [Trades section](https://ibkrguides.com/reportingreference/reportguide/tradesfq.htm) at execution level, one account and one currency. Match the [sample Flex CSV](examples/broker/flex.csv). Use a combined DateTime such as `20240702;154000`, a negative IBCommission for a charge and a unique TradeID per fill. Only regular stock executions in the account currency are supported. Other asset classes, combined report sections, orders, separate taxes, commission rebates and non-unit multipliers require review. A trades-only file omits cash movements. To include them, download the converted activity, add those rows, then use **Upload my CSVs**.

### Trading 212 Invest

Use a [Trading 212 History export](https://helpcentre.trading212.com/hc/en-us/articles/360016898917-Can-I-export-the-trading-data-from-my-account) with the [sample columns](examples/broker/trading212.csv). This profile supports single-currency market and limit purchases and sales, deposits, withdrawals, dividends and interest on cash. The quote and total currencies on a trade must match the account. Separate fees, taxes, currency conversions and totals that differ from quantity times price by more than half a cent require manual review.

### Repeated transactions

The importer compares normalized transactions within the uploaded file. Matching execution IDs with different economics stop the import. For an exact repeated ID, explicitly exclude the repeated line or correct the source file. Different IDs stay separate. Without IDs you can exclude repeated lines or confirm that the matches are distinct fills. Original line numbers stay the same, including after exclusions. The importer does not merge uploads into saved portfolios.

### Price history assistant

After you confirm the activity, the assistant compares your closes with the positions still held after each day’s trades and splits. A full exit needs no closing price that day. Missing final marks are optional and can cause the replay to carry a prior price. Adding closing balances sets the end date. Until then the worksheet ends at the last transaction.

Use **Download price worksheet** to get the dates, symbols and currencies with any supplied prices for the replay. Enable **Include daily market sessions** for a fuller history, including prices after sales for what-if comparisons. Check the suggested sessions against the listing’s exchange. The worksheet uses the same exchange calendars as the transaction log. Complete the prices and exchange rates or remove empty optional rows before uploading. You can also enter missing closes directly, apply the values and download the completed file. This step makes no network requests and never substitutes a trade price or a booked FX rate for an observed closing mark.

In the [guided example](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=import), exclude line 7, confirm the activity and enter 111 for the July 8 DEMO close. Applying the prices restores the fictional USD 1,067.50 balance. Skipping line 5 then adds USD 21.

## Replay a brokerage statement

Select **Try the offline statement demo** or open the [synthetic example](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=statement). The included activity, unadjusted closing prices and closing statement are fictional and run locally without a quote download. On July 16 the example holds two US shares, 15 Istanbul shares and USD 679.00 in cash. Skipping the July 8 sale changes the ending balance from USD 1,067.50 to USD 1,088.50.

Under **Brokerage statement → Upload my CSVs**, download the three templates and supply activity from inception or an opening cash balance followed by all activity. A single cash account in USD, TRY, EUR or CHF can hold shares quoted in any of these four currencies. Fees are booked in account currency and FX is account currency per unit of quote currency. The activity file accepts timestamped Buy, Sell, Deposit, Withdrawal, Fee, Interest, Dividend and Split rows. Split quantity is the new-to-old share ratio. The closes file takes unadjusted prices with the FX for each mark. The balances file contains closing cash and the full list of held share quantities on one date.

The original ledger uses recorded fill quantities, prices, FX and fees. It checks cash within half a cent and fractional shares within 0.00000001. The alternative skips selected fills and their fees. Other fills, execution prices and interest stay fixed. If the original differs from the statement, the app shows the direction and size of the cash gap and any share differences. Its suggestions are checks, never automatic corrections. An unaffordable later fill identifies its CSV line. Deposits and withdrawals are unitized using the latest marks known at the cash flow. Mark dates are UTC. A held position needs a supplied close on each day it trades or splits. During other sessions it can carry its latest converted mark.

Under **Compare currencies with your own rates**, add an optional [FX history CSV](examples/international/fx.csv) with `Date,Ticker,Rate`. The sample rates are fictional. Use units per US dollar for this file. Include your account currency and each desired comparison currency except USD, starting on or before the first activity. The app translates the reconciled daily balances and time-weighted returns, including the what-if. This file never changes booked cash, fees, income, trades or closing marks. Statements make no automatic FX requests. Invalid comparison files are omitted from saves.

Check **Price freshness** before interpreting the ending balance. Cash and share counts can match even when a price is several days old. **Closing prices by holding** shows the date, age in calendar days and converted price for every position left open in either history. An earlier close triggers a warning and marks the balance comparison as an estimate. The replay CSV identifies carried closes and their dates for each history. On exchange holidays, review the FX rate as well as the share price.

### Cash income and eligibility

Use the [income activity](examples/income/fills.csv), [unadjusted closes](examples/statement/closes.csv) and [closing balances](examples/income/balances.csv) together, or open **Brokerage statement → Income example**. The example uses USD and zero starting cash. The [eligibility and payment dates](https://www.investor.gov/introduction-investing/investing-basics/glossary/ex-dividend-dates-when-are-you-entitled-stock-and) serve different purposes.

- Use **Interest** for a booked cash credit. It stays fixed in every statement replay.
- For an ordinary **Dividend**, enter the net **Amount** received in account currency, the payment **Timestamp**, the **Ticker** and the confirmed **ExDate** (YYYY-MM-DD). Optional **Quantity** cross-checks the original eligible shares. Use the broker’s recorded cash. The app does not calculate taxes or estimate exchange rates.
- The original credits the recorded cash once, on payment. A scenario counts shares immediately before the start of the ex-date using the statement’s UTC dates, including earlier trades and splits. Check the dates against the exchange around midnight. The replay multiplies recorded net cash by scenario eligible shares divided by original eligible shares. It credits the result on the original payment date. Neither payment counts as a deposit. The calculation assumes the same net rate per eligible share in both histories.
- Without a ticker, verified date or positive, consistent original share count, the amount stays fixed and the comparison carries an estimate label. Older exports could label interest as a dividend. A tickerless dividend is shown as unclassified income. Correct the source and reimport to resolve it. Never substitute a payment date for an ex-date.
- Only documented cash payments are modeled. A sale that eliminated the original payment leaves no evidence of that event in the statement. This model cannot recover those missing payments or model special distributions, reinvestment or different tax treatment.

In the example, two of four shares were sold on July 8. The statement includes a USD 2 dividend paid July 15 and USD 1.50 interest paid July 16. Skipping the sale adds USD 20 from share prices and saves a USD 1 fee. The original ends at USD 1,071 in all three cases.

| Ex-date | Eligible shares, original → held | Dividend, original → held | Holding benefit |
| --- | --- | --- | --- |
| July 5 | 4 → 4 | USD 2 → 2 | USD 21 |
| July 9 | 2 → 4 | USD 2 → 4 | USD 23 |
| Unknown | Unverified | USD 2 held fixed | USD 21 estimate |

**Payment details** and **Download income CSV** show the inputs and method per payment. **Download statement replay** separates daily dividends, interest and unclassified income. The before-fee amount in **Why the balance changed** already includes any dividend change.

After a full withdrawal, account cash and holdings can both be zero. Performance per 100 retains its last value until another deposit funds the account.

## Compare a decision

The Tech growth and Value play examples both leave 10% of the opening balance in cash. That cash funds the later GOOGL or V purchase, even when you skip the earlier Tech growth switch.

Turn on **Compare a what-if scenario**. The app copies the current log. Check **Skip** on a scenario row or edit its date, tickers, weights, partial sale, cash flow or fee. In the Tech growth example, skip the 2017 MSFT-to-INTC switch to measure its effect with the 2022 rebalance still in place. **Copy current original into scenario** makes a fresh copy.

Choose **Run analysis**. Both versions use one quote snapshot, starting balance, funding date, portfolio valuation dates and currency settings. A sale of an unheld position identifies the scenario row and leaves the original results visible. A scenario with all rows skipped holds its starting cash. Switch the growth chart to a logarithmic scale in **Advanced settings** or hover over trade markers for the orders and remaining cash.

Use **Save and reopen comparisons** to download both editable logs, skipped rows and financial settings as one JSON file. Open that file to resume in another session and run the analysis against available quotes. Daily CSVs and reports preserve results for a particular run.

## Which trades helped?

After running a log or uploading a statement, select **Rank trades** under **Decision impact**. This opens the full table and reuses any comparisons already calculated for Insights. The offline demo opens it automatically. **Inspect a trade** shows what the ending balance, fees and annualized return would have been without it. **Decision analysis CSV** includes the comparisons, currency, drawdown changes and reasons for exclusions.

Each replay skips one original trade and its fee. A log row can cover several orders on different exchanges. The replay removes them together and recalculates later instructions with the same prices, trading calendar and starting cash. A statement replay keeps later fills and interest fixed, applies splits to the remaining shares and recalculates eligible dividends. Missing eligibility keeps affected comparisons out of trade highlights. Trades in unrelated holdings can still qualify.

- **Impact** is the original ending balance minus the balance without the trade. A positive number means the trade helped. **Opportunity cost** is the extra money available if you had skipped it, or zero if skipping did not help. The replays overlap, so adding the impacts can double count the same price move.
- **Drawdown change if skipped** compares the two worst drawdowns over the displayed period. A negative change means a deeper decline. A trade that needs an earlier ending price in either history is marked as an estimate and stays out of the highlights. An impossible later sale or withdrawal explains why the comparison is unavailable.
- **Why the balance changed** separates the effect of net funding, direct fees and the remaining investment change. Fees use their value on the payment date. Subsequent changes in interest, exchange rates and trade sizes are part of investment change. In the demo, skipping line 5 keeps two shares sold at USD 110 until the USD 120 close. The extra USD 20 and USD 1 saved fee raise the ending balance by USD 21. The worst drawdown deepens by 2.48 percentage points.

## How did my own money perform?

**XIRR since funding** is an annualized money-weighted return. Starting cash and deposits are investor outflows. Withdrawals and the final account value are inflows. The calculation uses actual days divided by 365 and combines payments on the same date. Trading, interest, dividends and fees already affect account value. The log uses the first valuation session for opening cash and the execution-day exchange rate for each payment. Statements use the first activity date for opening cash and UTC dates for flows.

Changing the chart start leaves earlier cash flows in XIRR and the decision replays. Performance per 100 measures the selected window with external funding changes removed. Short histories can produce extreme annualized numbers. A dash means there are too few distinct cash-flow dates or the calculation could not verify a unique rate. The statement replay CSV records XIRR in percent on the last date.

## Use your existing transaction CSV

The original five columns still work. Optional columns are `Sell %`, `Amount`, and `Fee`. Downloads include the optional columns you used. Input column order can vary. Quote fields containing commas.

```csv
Date,Action,Sell,Buy,Weights,Sell %
2024-01-05,Initial,,"AAPL,MSFT","40,40",
2024-01-14,Sell & Buy,MSFT,GOOGL,60,25
2024-02-01,Buy,,AAPL,50,
```

| Action | Source of funds | Effect |
| --- | --- | --- |
| Initial | Starting balance | Establish positions at the specified percentages. |
| Buy | Available cash | Invest the indicated percentages of cash. |
| Sell | Named positions | Sell the indicated percentage of each position and retain the proceeds in cash. Blank sells each position in full. |
| Sell & Buy | Proceeds of this sale | Buy the new positions with the specified share of the proceeds. Earlier cash stays available. |
| Rebalance | Entire portfolio | Reallocate at the effective close, including any cash. |
| Deposit | External money | Add the positive Amount to cash. |
| Withdrawal | Available cash | Remove the positive Amount. An unfunded withdrawal identifies its log row. |
| Fee | Available cash | Deduct the positive Amount as a standalone expense. |

Blank weights split the available budget equally. A total below 100% retains the remainder in cash. An Initial or Rebalance row with blank tickers and weights holds everything in cash. Transactions sharing a close execute in log order. Earlier exchange closes execute first.

In the example, the second row sells 25% of the MSFT shares held at execution and spends 60% of those proceeds on GOOGL. To sell different fractions of two positions, enter `AAPL,MSFT` under Sell and `25,100` under Sell %. Each percentage applies to that ticker's current shares.

## Money, returns and currencies

Set **Starting cash** to the actual opening balance. It defaults to 100. A zero opening balance can be funded with a Deposit row. Enter cash flows and flat fees in the **Account currency**. A trade's Fee is reserved before purchases. Sell & Buy spends the net proceeds of that sale. A fee must be covered by cash or sale proceeds and leave positive equity.

Account balance includes deposits and withdrawals. Investment gain is the balance less net contributed capital since funding. Performance per 100 uses fund units. External flows issue or redeem units at the valuation immediately before the flow. Fees reduce the unit value. A full withdrawal leaves the index at its last value until new capital arrives.

**Report in** sets the currency for the portfolio, scenario and benchmark. Choose USD, TRY, EUR or CHF. Changing this setting preserves the account currency, the underlying trades and the amounts deposited or withdrawn. **As quoted** keeps a single-currency log in its native units and disables comparisons.

**Compare all four currencies** shows each ending balance and time-weighted return for the selected window. In the [fictional example](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=international), CHF 9,000 buys equal allocations in four markets. From July 30 to August 5, 2024 the same portfolio earns **+5.00% in USD**, **+15.50% in TRY**, **+10.25% in EUR** and **−0.83% in CHF**. These are nominal returns. The app translates each date’s balance and cash flows at the rates for that date. It chains the portfolio and currency returns multiplicatively for each interval with invested capital. Time spent fully withdrawn earns no currency return. A later reporting window starts at 100.

**Exchange rates and currency details** shows the underlying rates, the number of sessions carried forward and the last observation dates. Download the daily CSV to see the rates used, their dates, and each available balance and index. On the transaction log this includes the benchmark index. Each rate uses its latest observation on or before the valuation date. The app flags earlier rates at the end of the window. Missing opening rates leave the affected comparisons unavailable. A missing rate required for a trade or the main report identifies the affected pair.

Yahoo Finance and uploaded adjusted-close histories use units per US dollar. USD is 1. The other symbols are `TRY=X`, [`EUR=X`](https://uk.finance.yahoo.com/quote/EUR%3DX/history/) and [`CHF=X`](https://ca.finance.yahoo.com/quote/CHF%3DX/). Multiply a value by the target rate and divide by the source rate. With 0.80 EUR and 0.90 CHF per dollar, EUR 80 converts to CHF 90. A holding can change in reporting currency on a market holiday even when its native price stays the same. Daily FX is a modeling assumption and can differ from an intraday execution rate.

| Default unit | Listing and trading calendar | Cash calendar |
| --- | --- | --- |
| USD | Standard US equities without a suffix, New York | New York |
| TRY | `.IS` Istanbul | Istanbul |
| CHF | `.SW` SIX Swiss Exchange | SIX |
| EUR | `.DE` Xetra, `.F` Frankfurt, `.PA` Paris, `.AS` Amsterdam, `.BR` Brussels, `.MI` Milan, `.MC` Madrid, `.LS` Lisbon, `.HE` Helsinki, `.VI` Vienna | Xetra |

Check [Yahoo listing suffixes](https://help.yahoo.com/kb/finance/SLN2310.html) and the actual trading currency of each share class. Use **Quote currency overrides** for exceptions such as `FUND.SW=EUR`. This changes the quote currency while keeping the exchange clock. For other suffixes, declare a supported currency explicitly. Convert GBP or pence prices to a supported unit before importing a mixed portfolio.

**Return by holding and worst drawdown** reconciles each strategy to its total return and its own peak-to-trough drawdown. Contributions use the positions carried into each valuation. Cash includes interest and currency effects. Fees are shown separately. Both columns are in percentage points.

Set **Annual risk-free rate** in the reporting currency for Sharpe, Sortino and rolling Sharpe. The percentage is independent of interest credited to cash. The initial suggested value uses the account cash rate when the currencies match and zero when they differ. Enter the annual assumption you want to use for the period. Saved comparisons keep the selected rate. Older files reopen with their original 2% assumption.

Detailed statistics and the summary report include annualized tracking error and information ratio. These use daily active returns between common observed benchmark closes in the reporting currency, including an opening fee when applicable. Tracking error uses the sample standard deviation times the square root of 252. The information ratio divides 252 times the mean active return by tracking error. A zero denominator or fewer than two observations produces a dash for the ratio.

## Inflation and gold purchasing power

After running a transaction log or reconciling an uploaded statement, turn on **Show purchasing power**. Choose the spending currency or **Gold · grams**. **Compare results and check the calculation** shows the original, the what-if and the log benchmark together. The CSV includes monthly price levels, the actual valuation dates, balances and per-100 results. The original replay, broker balances, XIRR, risk metrics and additive attribution are unchanged.

In the [example](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app/?demo=purchasing-power), TRY 100,000 becomes TRY 130,000. From December 2023 to December 2024, the [BIS consumer price index for Türkiye](https://data.bis.org/topics/CPI/BIS%2CWS_LONG_CPI%2C1.0/M.TR.628) rose 44.38%. The ending balance buys what TRY 90,040.94 bought in the base month, a real return of **−9.96%**. The stock, benchmark, transactions and FX values in this example are fictional.

- **Real returns** start with the time-weighted return in the chosen spending currency after daily FX conversion. For a continuously invested account, `real return = (1 + nominal return) / (last CPI / base CPI) − 1`. The bridge multiplies reporting-currency growth by the FX factor, then divides by the price factor. Price changes while the balance is fully withdrawn are excluded from performance. [BLS describes how CPI ratios convert monetary amounts to constant purchasing power](https://www.bls.gov/cpi/factsheets/cpi-math-calculations.pdf).
- **Ending balances** are expressed at base-month prices and include deposits and withdrawals. Performance per 100 adjusts for those flows.
- To calculate **grams of gold**, divide the USD balance by the monthly gold price in USD per troy ounce and multiply by [31.1034768 grams per troy ounce](https://www.lbma.org.uk/wonders-of-gold/items/the-troy-ounce). Performance in gold adjusts USD growth for the gold price change. This comparison uses monthly averages and excludes trading costs and local retail premiums.
- The **base month** is the month of the first valuation. Each subsequent point uses the last available valuation in a completed calendar month. At least two distinct covered months are required. An unfinished month or unavailable final observation shortens the comparison, including its nominal result. Each measure shows its own cutoff. A missing intermediate level stays blank. A continuously invested account can still use its known endpoints. Missing data at a funding boundary can prevent a calculation. These are retrospective monthly comparisons. Published values can arrive later and be revised. They never determine transactions.
- A single-currency replay can use its own local CPI. For **foreign comparisons**, enable **Compare all four currencies** on a log or add an FX history CSV to a statement. Gold requires a USD valuation. **As quoted** has no assigned spending currency.

### Monthly sources and alternatives

The [included monthly file](data/monthly.csv) covers available observations from January 1960 through November 2026. It loads without an external request.

| Column | Reference |
| --- | --- |
| USD | United States consumer prices |
| TRY | Türkiye consumer prices, based on Turkish Statistical Institute data |
| EUR | Euro area consumer prices, including BIS estimates before 1996 |
| CHF | Switzerland consumer prices |
| Gold | World Bank monthly average in USD per troy ounce |

Consumer price data come from the [Bank for International Settlements, Consumer prices](https://data.bis.org/topics/CPI), dataset WS_LONG_CPI, monthly index levels in units 628 for US, TR, XM and CH. The [BIS methodology](https://www.bis.org/pages/statistics/cp-long-series-documentation.pdf) describes series changes and national sources. The [BIS terms](https://data.bis.org/help/legal) apply. Gold prices come from the [World Bank Pink Sheet monthly workbook](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/world-bank-commodities-price-data-the-pink-sheet), [Commodity Prices](https://datacatalog.worldbank.org/search/dataset/0038238/commodity-prices-history-and-projections), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The app selects the Gold column, reformats month labels and combines the observations with CPI. The World Bank reports a change in the gold price source in June 2025.

Under **Inflation and gold data**, **Refresh public data** contacts the two public providers without sending holdings, account details or a date range. The app caches the public files for six hours and keeps the current data if either download fails validation. A maintainer can run `python economic_data.py` to update the bundled file and review the change before release.

To use a different inflation index, upload a UTF-8 CSV with a `Month` column and any of `USD,TRY,EUR,CHF,Gold`. Supply positive index levels on one consistent base, leaving unknown cells empty. Each supplied column replaces the whole corresponding series. Other columns retain their sources. A custom file with these two fictional levels yields **+4.00%** in the example.

```csv
Month,TRY
2023-12,100
2024-12,125
```

## How the backtest works

- The original log's first date sets the shared funding date. Valuation dates cover the exchanges used by the logs and the account cash market. The listed exchanges use their individual calendars, including holidays and shortened sessions. Each order waits for its own exchange. Other suffixed listings use their observed sessions and an assumed 23:59 UTC close. A mixed basket fills in parts. Its unspent allocation stays reserved. A switch or rebalance funds purchases only after the last sale, at the same or a later close. A whole-account rebalance waits for earlier open orders before taking its inventory. Independent single-market orders can still execute on their own exchange. The execution table records the leg and its UTC close. The positions held at the previous close earn the price change into the execution close.
- The ledger tracks fractional units using Yahoo's split- and dividend-adjusted closes. These units model reinvested total returns. Between trades, portfolio weights drift with market values. Trading uses the entered fees and assumes zero slippage and taxes.
- Cash earns the annual effective rate entered in **Advanced settings**, compounded on each account-market session after the first account-market close on or after funding (252 sessions per year). Cash calendars follow the table above. **As quoted** uses the common exchange when all holdings use one supported calendar and New York otherwise. A sale at today's close starts earning interest over the next session.
- Buy and hold keeps the shares and cash remaining immediately after the first transaction, including when several rows execute at the same close. Its cash earns the selected rate. The passive portfolio tracks its original composition independently of subsequent external flows. When the window starts at funding, opening fees count against the initial 100. A window beginning later rebases each curve to its first reported close. The account tables retain actual amounts.
- Trades require fresh prices for every position being bought or sold. When a needed price is missing, the app requests the affected symbols once more and keeps prices already received. If the retry still cannot price a trade, the error identifies the missing data. On a valuation day, an existing holding can use its last available close. The app lists affected symbols and session counts for each strategy.
- Transactions that place no orders appear next to the performance summary with the log row and reason. This includes earlier rows replayed to establish opening holdings. The daily CSV includes the scenario when enabled, account money, and daily return contributions. The text report includes the comparison and the transaction history.
- The end date is inclusive. Legs beyond the last completed exchange close stay pending, including the purchase side of an executed sale. The first daily return is blank unless an opening fee reduces the initial value.

## Check the installation

```bash
python -m unittest discover -s tests -v
```

The offline tests cover portfolio and buy-and-hold accounting, trade execution, price retries, cash flows, fees, currency conversion, attribution, risk analysis, investor behavior and the Streamlit CSV and saved-comparison workflows. With Node 20 or newer, the suite also runs the browser encryption tests. Run them directly with `node --test tests/accounts.test.mjs`.

The release check opens the [Puter sign-in window](https://docs.puter.com/Auth/signIn/) and cancels before authentication. The separate browser fixture uses fictional storage for two-session saves, restore, deletion and sign-out. Only `tests/browser_app.py` includes that fixture.

## Streamlit Community Cloud

This project runs from `merhaba.py` on the `main` branch. The supporting Python modules and `requirements.txt` live alongside it. [Open the portfolio app](https://stock-app-drkienpnjsbecpxcxo3ina.streamlit.app)

The footer shows a build identifier calculated from the app modules, browser components, theme configuration, stylesheet, dependencies file, monthly reference data and example CSVs. The browser test waits up to five minutes for that build before verifying the demo. This catches a previous version still serving requests after a merge.

**Monitor deployed portfolio** runs daily at 06:17 UTC and can also be started from GitHub Actions. It checks the build, broker imports, the purchasing power, international and income examples on desktop and mobile, example reconciliation, USD 21 impact, fee attribution, all four risk views, all three behavior views, drawdown, ranking and offline project controls without contacting Yahoo Finance. A failed check appears in Actions. To run it locally with Chrome and Playwright installed, use `PYTHONPATH=. python tests/smoke_release.py --monitor`. Set `PORTFOLIO_APP_URL` to point to a local server instead of the public site.
