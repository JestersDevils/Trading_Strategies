# Strategy Lab

A local web app to pick one of the strategies from this repo, choose a US stock, pull bars from Alpaca,
backtest it, replay it bar by bar, and run it live against an Alpaca **paper** account.

## Run

```
strategy_app\run_app.bat            (or, from the repo root: python -m streamlit run strategy_app/app.py)
```

`run_app.bat` is the one launcher for everything in this repo. It installs any missing packages for both apps (into the
same Python), then starts:

| App | Address | What it is |
|---|---|---|
| Strategy Lab (this app) | http://localhost:8501 | stocks: backtests, Alpaca / IB paper trading, and the Sports lead-lag measurement |
| NFL Lines Lab (`nfl_lines_lab/`) | http://127.0.0.1:5001/trading | NFL odds, predictions and Kalshi trading (paper / demo / live); its own minimised window |

Each app links to the other (sidebar button here, **📈 Strategy Lab ↗** in NFL Lines Lab's menu). Closing a window
stops that app. Both are only reachable from this computer. To try Strategy Lab without keys, pick
**Demo (synthetic)** as the data source.

## Alpaca keys: `settings.toml`

Put your Alpaca paper-trading keys in `strategy_app/settings.toml` (created on first run from
`settings.example.toml`). It also sets the default feed, symbol and timeframe. The file is git-ignored, so the keys
are never committed. The app picks up edits within a few seconds. You can also type keys in the sidebar and press **💾 Save to settings**. If the file leaves the
keys blank, the `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` environment variables are used.
Every input has a tooltip (the ⓘ next to it) explaining what it does.

## Interactive Brokers paper trading

Pick **Interactive Brokers** as the data source to get prices from, and run live paper trading through, your
Interactive Brokers **paper** account instead of Alpaca.

1. Start TWS (or IB Gateway) and log in with your **paper** login.
2. In TWS: Configure > API > Settings > tick **Enable ActiveX and Socket Clients**. Paper TWS listens on port 7497,
   paper IB Gateway on 4002.
3. In the app's **Interactive Brokers connection** panel, check the host, port, client ID and (optionally) your paper
   account number (starts with DU), press **🔌 Test connection**, then **💾 Save to settings**. They are stored under
   `[ib]` in the git-ignored `settings.toml`, never in git.

Everything on the Live paper tab works the same way with either broker: several stocks, trading at any hour, full error
reasons, the trade history, and the broker as the golden source after an error. Differences:

- Orders are refused for any account that is not a paper account.
- When Interactive Brokers refuses an order, its whole reason and error code are shown (Alpaca does not always give one).
- Without a live quote subscription Interactive Brokers sends no quotes, so limit prices outside regular hours are set
  from the last bar's close. Prices may also be about 15 minutes late without a market data subscription.
- Interactive Brokers bars cover 4 am – 8 pm; the overnight-bars option is Alpaca only. Overnight orders go to IB's
  OVERNIGHT venue.
- The trade history shows working orders and the orders Interactive Brokers still lists as completed (a few days).
- Model training (Train tab) still uses Alpaca.

The project also lists Interactive Brokers' MCP server (`https://api.ibkr.com/v1/api/mcp-public`) in `.mcp.json`, so
Claude Code can look up your IBKR account while you work. That is separate from the app: the app trades through TWS.

## Tabs

| Tab | What it does |
|---|---|
| Backtest | Metrics, price chart with indicator overlays, buy / sell / short / cover markers, stop and target lines, indicator panels, equity vs buy & hold, trade list (CSV download). |
| Replay | Steps through the history bar by bar (play, pause, or drag the slider). Each step only uses bars up to that point, so you see what the strategy knew at the time. |
| Live paper | Runs one strategy on one or more stocks at once. Polls Alpaca, evaluates the strategy on each **closed** bar of every stock and, if you switch it on, sends orders to your paper account when a stock's target position changes. Shows paper equity, a table of every stock's position and signal, any trade errors with Alpaca's full reason, the event log and the trade history of every order in the account. |
| Data | The raw bars, with a CSV download. |

## Sidebar

Turn on **Settings on the Live page** at the top of the sidebar to move every setting below onto the
**⚙️ All settings** page inside the Live paper tab, together with the live trading settings. Turn it off to move them back.

- **Category / Strategy**: 50 strategies in 13 families. The caption under each says what it does and which scripts it came from.
- **Preset**: parameter sets taken from the original scripts, where a family had several.
- **Combine with a second strategy**: trades only when two strategies agree, either by signalling within a few bars of each
  other or by both holding the same side. You choose whose exit closes the trade and whose stops are used. The Backtest
  tab compares the pair with each one alone. Works in replay and live paper too.
- **Direction**: long only, short only, or long & short (reversing). Strategies with their own short rules use them;
  the rest open a short on their exit signal and cover on their entry signal ("mirrored" below).
- **Use the strategy's exit rules**: on = the original script's stop / target / time exit / sizing, summarised under
  the checkbox; off = set your own under **Risk & exits**.
- **Global stop loss & take profit**: a fixed % stop loss and/or take profit from the fill price on every trade, each
  with its own switch. They work on top of the other exits (the strategy's own, or yours under Risk & exits):
  whichever level is reached first closes the trade, so the original exits still work. They apply to the backtest,
  the replay and live paper trading, and are saved per strategy. Trades closed by them show the exit reason
  *global stop* or *global target*. `python tune_exits.py` finds the best values for every saved strategy with a
  Monte Carlo test (see the top of that file), and `--apply` writes them into the strategy files.

## Saved strategy settings

Every choice is saved automatically and comes back when you switch strategies or restart the app. Each strategy, and each
combined pair, has its own file in `strategy_app/strategy_settings/` (git-ignored). A file holds the inputs, preset, symbol,
timeframe, dates, direction, risk and exits, replay speed and live order size. `last_used.json` remembers which strategy was
open. A strategy you have not opened before starts with the symbol and dates on screen. Dates you have not changed follow
today. You can edit a file while the app is running: it picks the change up about 2 seconds after you save. A value that can't
be used is ignored and shown as a warning. **↺ Reset this strategy's settings** goes back to the defaults.

Never saved here: Alpaca keys (they stay in `settings.toml`), and the **Place orders** and **Sync position** switches, which
always start off.

Live trading also takes in new settings without a restart. They start when the next bar closes, so half-finished edits never
trade. A change of settings alone never opens a trade. If the new settings would not hold the current trade, it is closed. Order
size and check interval change at once. Changing the symbol, timeframe, strategy, model or Alpaca key pauses live trading until
you press Restart. Edits to the keys or feed in `settings.toml` are picked up the same way.

## How trades are simulated

- Signals are evaluated at a bar's close and filled at the **next bar's open**, plus slippage (bps per side).
  Stop-entry strategies (Heikin-Ashi pullback, the bearish-breakdown patterns) fill on the next bar if price trades
  through their level.
- Stops: none, the strategy's own level (e.g. opening-range low, Supertrend line), fixed or trailing ATR, or fixed %.
  Targets: none, %, or an ATR multiple. A bar that gaps through a stop or target fills at the open. If one bar touches
  both, the stop is assumed to come first.
- Optional time exit after N bars, and flat-at-end-of-day for intraday backtests.
- Position size is a % of equity or a % of equity risked to the stop, never more than equity (no leverage).
- A position still open at the end is shown separately, not counted as a closed trade.

## Stored market data (DuckDB + Parquet)

Downloaded bars are kept in `strategy_app/market_data/`, one Parquet file per symbol, timeframe and feed, so each bar is
downloaded once. There is nothing to install or start beyond `requirements.txt`. If the files can't be used, the app still
works and downloads from Alpaca each time. Live paper trading always reads straight from Alpaca. Old prices are replaced
automatically when a split or dividend changes them. The Data tab shows what is stored.

Query the files yourself: `duckdb.sql("SELECT * FROM 'strategy_app/market_data/*.parquet'")`. Times (`ts`) are UTC. To move the
folder or turn this off, edit `[storage]` in `settings.toml`.

## Trading around the clock

US stocks now trade 24 hours a day, Sunday 8 pm to Friday 8 pm ET. To see and trade all of it on an intraday chart:

1. Turn off **Regular hours only** and turn on **Include overnight (8 pm–4 am ET)**. Overnight bars come from Alpaca's
   overnight feed (BOATS) and are stored like other bars.
2. Pick the **SIP** feed in the Alpaca connection settings. IEX only has bars from 8 am to 5 pm.
3. On a free data plan SIP and overnight bars are 15 minutes late, so live signals outside regular hours come late too.

The trading day runs 8 pm to 8 pm, as on the exchanges: overnight bars belong to the next day. "Flat at end of each
day", daily results and indicators that reset each day follow it. Strategies built around the 9:30 open (opening
range, the Brownian day trader) still trade only in regular hours.

## Live paper mode: what to know

- The trading client is hard-wired to `paper=True`; this app cannot reach a live account.
- **Stocks to trade**: one or more symbols, separated by commas or spaces (up to 30). Each stock is traded on its own
  with the same strategy and settings. Adding or removing a stock pauses trading until you press **Restart**; stocks
  that stay on the list keep their open trades.
- **Order size** is either the same number of shares for every stock, or the same dollar amount (turned into whole
  shares at the last close, so pricier stocks get fewer shares).
- **Trade at any hour** (on by default): trades as soon as a signal appears, any time from Sunday 8 pm to Friday 8 pm
  ET: overnight (8 pm–4 am), pre-market (4–9:30 am), regular (9:30 am–4 pm) and after-hours (4–8 pm). Outside regular
  hours Alpaca only takes limit orders, so the app sends a day limit order marked for extended hours, priced
  **Limit cushion %** past the current quote (or the last price when the quote looks stale), and cancels it if it has
  not filled after **Re-price after** seconds (see **Failed orders** below for what happens next). Nothing is sent on weekends and market
  holidays. Stop-entry orders only work in regular hours. Turn it off and orders sent outside regular hours wait for
  the 9:30 open, as before.
- **Trade errors** show Alpaca's whole reason (HTTP status, Alpaca's error code, message and every detail it sends, such
  as the buying power). Orders Alpaca accepts and rejects later are reported too, though Alpaca gives no reason for
  those. After any trade error the app reads that stock's position and open orders again from Alpaca, and where they
  differ from what the app expected, **Alpaca wins**: the app's target becomes the position Alpaca holds, so a refused
  order is not sent again on every bar. While one of the app's orders is still open, it waits for it to finish first.
- **Failed orders: only closes are retried.** An order that opens a position and is refused, rejected or (outside
  regular hours) never fills is not sent again: the app follows the broker and waits for the next signal. An order
  that closes a position is retried at the next check. Outside regular hours a close goes out first as a limit order;
  after 2 limit orders fail or don't fill, it goes out as a market order so the position gets closed (market orders
  only work in regular hours, so it waits at the broker for the 9:30 open). After 5 failed tries in all the app stops,
  follows the broker's position and asks you to close the stock by hand.
- **Trade history** lists every order in the paper account (the newest 500), for all stocks, with who sent it.
- **Account and positions refresh every 60 seconds**, whether live trading is running or stopped (while stopped, as
  long as the page is open): equity, buying power, every position in the account with its average price, current
  price and profit, the order history, and the account's settings (shorting, margin, day-trade limits, blocks) under
  **Account settings**.
- **Position charts**: click a row in the Positions table to open that stock's chart in a pop-up window: price bars
  (any timeframe, 50–1500 bars), your average price as a dashed line, and every fill of that stock in the account as
  triangles (hover to see whether the app or you sent it). When live trading runs that stock on the same timeframe, the
  strategy's own lines and stops are drawn too. Close it with the ✕ or Esc.
- **Close all positions** (under the positions table) asks you to confirm, then stops live trading, cancels every open
  order in the account (including ones you placed by hand) and closes every position, using the same closing rules
  as above: market orders in regular hours; outside them limit orders first, then a market order. The banner shows
  **Closing all positions** until every one is flat. Pressing **Start** ends the job.
- Orders are off until you turn on the toggle. By default it only acts on signals that appear *after* you press Start.
  **Sync position on start** makes it take the strategy's current position immediately.
- A reversal takes two polls: close the old position, then open the new one once the close has filled.
- Exits close the entire position it finds for the symbol, including shares you traded by hand.
- **Stop loss / take profit kept at the broker** (on by default when the global stop loss or take profit is on):
  as soon as a position is open, they are placed at Alpaca (one OCO order) or Interactive Brokers (an OCA group) as
  real orders, good until cancelled, priced from the broker's average price. So they fill when the price gets there,
  not when a bar closes. When one fills the other is cancelled, and the app follows the broker and waits for the next
  signal. They are cancelled before the strategy closes the position itself (the broker holds the shares for them),
  replaced if the position size or the levels change, and cancelled by **Close all positions**. Stop orders only
  trigger in regular hours, so outside them (and if the broker refuses the orders) the app checks the price at every
  check and closes the position as soon as a level is reached.
- The strategy's own stops and targets (and the global ones when the switch above is off) are checked on closed bars
  and acted on with market orders.
  Stop-entry strategies get a real stop order for the next bar, cancelled if it has not filled by then.
- Short selling needs a margin-enabled paper account and a shortable symbol.
- **Keeps running without the page.** Live trading runs inside the app's server, not the browser tab, so refreshing,
  closing or reopening the page does not stop it; the reopened page picks up the same run. It stops only when you
  press **Stop** or close the app server (`run_app.bat`). Each poll rebuilds the strategy state from the last *N* bars
  (**Bars of history**).
- **Live / stopped status is always shown**: a banner pinned to the top of every tab (green when running, orange when
  paused, red when it has a problem or stops responding, grey when stopped) and a badge in the sidebar, both refreshed every 2 seconds.
- **Alerts** for every order the app sends, every fill, and every trade error: a sound (one short beep when sent,
  a rising pair when filled, a low pair for an error), a Windows notification (works with the page closed) and a
  pop-up on the page (errors stay until you close them). Turn the sound or Windows notifications off with the
  toggles on the Live tab; **Test alert** plays all three. Bursts of many events at once are merged into one alert.
- Free Alpaca accounts get the IEX feed (real-time, IEX volume only). SIP needs a paid plan for the most recent 15 minutes.

## Sports lead-lag (sportsbooks vs Kalshi)

The **🏈 Sports lead-lag** tab measures whether the US sportsbooks or Kalshi move first on game-winner prices
(NFL, NBA, NHL, MLB, college football, men's college basketball, WNBA). Nothing is traded here; NFL Lines Lab's
**Measured lead-lag** strategy trades NFL games on Kalshi with the result (see below).

- **Data**: moneyline odds of the US books from [The Odds API](https://the-odds-api.com) (free key, 500 credits a
  month). The key is shared with NFL Lines Lab: saving it in either app saves it for both (`nfl_lines_lab/.env` and
  `[odds]` in `settings.toml`, both git-ignored), and both spend the same credits. The collector paces itself on the
  credits the account has left, so NFL Lines Lab's own pulls slow it down rather than run the month out. Kalshi's
  prices are public (free, no login).
  **Start collecting** runs in the app's server, like live trading: it keeps going when the page is closed, and it
  starts again by itself when the app is restarted (until you press **Stop**). A league
  is snapshotted only when it has a game in the next 24 hours or in progress, and the snapshots are spread evenly so
  the credits last the month (at least 15 minutes apart). Each snapshot saves every book's price (with the time that
  book last changed it) and Kalshi's bid / ask at the same moment, in `sports_data/sports.duckdb` (not in git).
- **Who leads** (press **Analyse**), per league, before the game and in play:
  - *Gap closing*: when the books' fair price (median of the books, margin removed) and Kalshi differ, how much of
    the gap each side closes by the next snapshot. The side that closes it is following.
  - *Book changes*: when a bookmaker changes its price, how far Kalshi had already moved that way in the window
    before, and how far it moves after (Kalshi's free 1-minute history).
  - *Trading test*: buy the cheaper side on Kalshi when the gap is at least N cents, sell 5 / 15 / 30 / 60 minutes
    later or hold to the result, after Kalshi's taker fee (0.07 × P × (1 − P), rounded up to the cent).
- Games are matched by date and team names (Kalshi uses the city or school, the books the full name).


The original scripts are in the repo's `strategies/` folder. These are re-implementations of each script's entry and exit rules on a shared engine, not the original scripts run
as they are. Results will not match the originals' own backtests exactly (different fill model, costs and sizing).
NSE point-based settings (candle sizes, stops in points) were converted to % of price. Where an original booked profit
in parts (e.g. 40% / 40% / 20%), the app exits the whole position at one target.

| Category | Strategy | Shorts | Ported from |
|---|---|---|---|
| Adaptive | Kalman trend | mirrored | kalman_strategy.py, Adaptive_indicators.py |
| Adaptive | Physics market state | mirrored | Physics_Market_State_VectorBT.py |
| Adaptive | Regime-adaptive (trend / sideways) | mirrored | regime_strategy.py, Adaptive_indicators.py |
| Adaptive | Volatility-adaptive EMA (VEMA) | mirrored | vema_backtester.py, Adaptive_indicators.py |
| Bands & levels | Golden Ratio bands | mirrored | Golden Ratio Bands strategy.py |
| Bands & levels | Golden Ratio midpoint levels | own rules | GoldenRatio1.py |
| Breakouts | 52-week high breakout | mirrored | 52-Week_High_Breakout.py, BOH Filter.py (the BOH filter is an option here) |
| Breakouts | Volatility-adjusted ATR breakout (VATR) | mirrored | vatr_strategy.py, Adaptive_indicators.py |
| Breakouts | ZigZag breakout | mirrored | zigzag_strategy.py (non-repainting; entry bug fixed), ZigZag_Strategy_HA.py, ZigZag_Strategy_Buy.py, zigzag_labeler.py |
| Combined | Bollinger + RSI + Golden Cross | own rules | New: combines Bollinger Band breakout, RSI overbought/oversold (RSI_Analysis.py) and Golden Cross (GoldenCrossStrategy.py) |
| Intraday | Golden number breakout (intraday only) | own rules | GoldenRatio3.py |
| Intraday | Opening range breakout (intraday only) | own rules | BankNIFTY_ORB.py |
| Intraday | Prior-day Fibonacci levels | own rules | GoldenRatio2.py |
| Kernel regression | Multi Kernel Regression (MKR) | own rules | Multi_Kernel_Regression.py, 60min_MKR.py, 2_timeframe_MKR.py, 3_timeframe_MKR.py |
| Kernel regression | Nadaraya-Watson + Supertrend | own rules | Nadaraya-Watson-Supertrend.py, Nadaraya_Watson_Live_Realistic_Backtest.py |
| Kernel regression | Supertrend + kernel regression | own rules | Signal_Supertrend_Gaussian.py, Two_Supertrend_Gaussian_Enhanced.py, Two_Supertrend_Improved.py |
| Kernel regression | UT Bot | own rules | LinReg_UT_Bot.py, Options_UT_Bot.py and Options_ST.py (underlying index signal; option legs not ported) |
| Machine learning | LSTM high/low (intraday only) | own rules | Old LTSM/Summer23QuantProduct (common/model.py, features.py, strategy.py and saved models); percent models are new |
| Machine learning | ML classifier (walk-forward) | own rules | KNN_Hour_Min.py, KNN_ST_Hour_Min.py, MACD_KNN.py, ML_Ensemble_15.py, ML_Ensemble_D.py, ensemble_daily.py, ensemble_intraday.py, stacking_rf_xgb.py, stacking_supertrend_full.py, walkforward_stacked_*.py |
| Moving averages | 3-EMA crossover | own rules | 3-EMA-Crossover.py |
| Moving averages | DMI + EMA trend | own rules | DMI_EMA_Strategy.py |
| Moving averages | EMA two-timeframe | own rules | EMA_Day_Min.py, EMA_Day_Min_BnF.py, EMA_Min_Day_Nifty_Options.py (underlying signal) |
| Moving averages | Golden Cross | mirrored | GoldenCrossStrategy.py, Double Golden Cross strategy.py, ma_cross_optimizer.py |
| Moving averages | Hull Suite | own rules | Regime_Adaptive_Hull_Suite_Strategy.py, Hull_Suite_Rolling_Walk_Forward.py (single parameter set) |
| Moving averages | MACD crossover | own rules | MACD_KNN.py (MACD part; the KNN filter is in 'ML classifier') |
| Moving averages | VIDYA bands | own rules | VIDYA_Trading_Strategy.py |
| Patterns | Big bearish candle breakdown | short-side only | ClosingBelowLow_15Mins_1Candle.py |
| Patterns | Buy after down bars | mirrored | buy_after_down_day.py |
| Patterns | Two-bar bearish breakdown (45_5) | short-side only | 45_5.py |
| RSI & oscillators | Adaptive RSI | mirrored | adaptive_rsi_strategy.py, Adaptive_indicators.py |
| RSI & oscillators | RSI + MACD + Stochastic | mirrored | momentum_trading.py |
| RSI & oscillators | RSI multi-timeframe | mirrored | RSI_60_D_W_Buy_Only.py, RSI_D_W_H.py, rsi_crossover_optimizer.py |
| RSI & oscillators | RSI threshold | own rules | 60Mins_RSI_Optimize.py, RSI_Analysis.py |
| RSI & oscillators | Squeeze Momentum | own rules | Squeeze_Momentum_Strategy_v1.py, squeeze_momentum_strategy_v2.py ... v7.py, TV_SqzMom_5Mins.py (LazyBear) |
| RSI & oscillators | StochRSI cross | own rules | ADX_StochRSI.py, StochRSI_DMI.py |
| RSI & oscillators | StochRSI daily + DMI | own rules | STRSI_ADX_New.py, DI_STOCH_Min_Day_Nifty_Options.py (underlying signal) |
| Renko | Renko bricks | own rules | renko_brick.py, renko_heikinashi_strategy.py, Renko_HA_Supertrend_Swing_Exit_Experiment.py |
| Statistical | Brownian motion | trailing volatility stop, optional time limit | New, not in the original scripts |
| Statistical | Brownian day trader (long & short) | locks in small daily gains, daily loss limit, VWAP exits, flat by the close. Lost money on 5 of 6 symbols in testing | New, not in the original scripts |
| Supertrend | Heikin-Ashi Supertrend pullback | own rules | HA_Supertrend_Pullback_Swing_Strategy.py |
| Supertrend | Kernel-ATR Supertrend | own rules | Kernel_Smoothed_Supertrend_Original.py, Adaptive_Bandwidth_Supertrend.py |
| Supertrend | ML Adaptive Supertrend (k-means) | own rules | Algoalpha_Adaptive_Supertrend.py, MLAdaptiveSuperTrend.py, adaptive_supertrend_Algo.py, adaptive_supertrend_Algo_improved.py, adaptive_supertrend_Algo_stoploss.py, adaptive_supertrend_backtest.py, adaptive_supertrend_possize_full.py |
| Supertrend | McGinley Dynamic Supertrend | mirrored | McGinley_Dynamic_Supertrend_Strategy.py, McGinley_Dynamic_Supertrend_Optimizer.py |
| Supertrend | Supertrend (single) | own rules | One_Supertrend.py, Single_Supertrend_Strategy.py, TV_SuperTrend_5Mins.py, OHLC_Supertrend.py, OHLC_Supertrend_Position_Sizing.py, supertrend_backtest_enhanced.py, supertrend_baseline_yearly_metrics.py, supertrend_heikin_ashi_strategy_30.py, supertrend_optimization_with_risk.py, benchmark_supertrend.py, 6_2_Options.py, 6_2_Options_Intraday.py, 6_2_Options_Positional.py (underlying index signal) |
| Supertrend | Supertrend (three) | own rules | Three_Supertrend.py, TripleSupertrend.py |
| Supertrend | Supertrend (two) | own rules | Two_Supertrend.py, Two_Supertrend_Optimizer.py, Supertrend_Source_ATR_SL_Original.py, Supertrend_Source_ATR_SL_Refactor.py, Supertrend_Source_Fix_SL.py |
| Supertrend | Supertrend + EMA re-entry | mirrored | weekly_supertrend_ema10_backtest.py |
| Supertrend | Supertrend multi-timeframe | own rules | Multitime_Supertrend.py, supertrend_strategy_day_week.py |
| Supertrend | Supertrend with filters | own rules | supertrend_heikin_ashi_with_filters.py |
| Supertrend | ZigZag + Supertrend | own rules | Zigzag_Supertrend_Optimizer.py, Zigzag_Supertrend_Optimizer_New.py |

### LSTM high/low

Use a 5, 15 or 30 minute chart of the stock the model was trained on. The app builds the hourly bars itself.
Models are in `models/lstm/`:

- **Percent models** (NVDA, SPY; new): predict moves in %, so they work at any price. On new data their tuned rules
  **lost money**: NVDA -28.0% (holding: -18.8%), SPY -2.1% (holding: +1.1%). Treat them as an experiment.
- **Old models** (NVDA, SPY): copied from `Old LTSM/Summer23QuantProduct`. They predict exact prices, are stuck at old
  price levels, and made no trades on new data. Copy retrained ones with `import_lstm.py`.

**Any symbol:** type it in the sidebar, then use the **Train** tab (or `python strategy_app/train_lstm.py AAPL MSFT`).
It needs about 2 years of history. Results on unseen dates are shown after training. No restart is needed.

**Backtest:** by default it only trades dates the model has never seen.

**Live paper:** use a 5, 15 or 30 minute chart with regular hours on. The page must stay open: the stop is not an order at
Alpaca. After a restart turn on "Sync position on start".

### Fixed while porting

- **zigzag_strategy.py** (non-repainting ZigZag): the entry required the latest pivot to be a high at the moment price broke above it, but a
  new low pivot almost always replaced it first, so it almost never entered.
- **vatr_strategy.py**: the breakout level included the current bar's own high, so the close could never exceed it.
- **Look-ahead in the originals**: the multi-timeframe scripts (the MKR scripts, Multitime_Supertrend,
  supertrend_strategy_day_week) mapped each higher-timeframe bar onto the base bars from its start, using data that was
  not known yet. kalman_strategy used the whole sample's volatility, and supertrend_heikin_ashi_with_filters the whole
  sample's mean ATR. Here higher timeframes use only their last completed bar, and those statistics are trailing.

### Not ported

| Files | Why |
|---|---|
| 60Mins_Range_IronCondor_BnF.py, 60Mins_Range_IronCondor_BnF_NoSL.py, 60Mins_Range_Strangle_BnF.py, 60Mins_Range_Strangle_BnF_EQ.py, 60Mins_Range_Strangle_NFT.py, Intraday_Straddle_BnF.py, Straddle_backtext_with_CSV_Output.py | Option-selling strategies on BankNifty / Nifty option premiums. They need historical option-chain data, which Alpaca's stock bars don't provide. |
| The option legs of 6_2_Options*.py, Options_ST.py, Options_UT_Bot.py, DI_STOCH_Min_Day_Nifty_Options.py, EMA_Min_Day_Nifty_Options.py | The index signal is ported (see the table); the option trades it drove are not. |
| GARP_and_variations_screener.py, MCAPShopScreenerPackaged.py, MCap50ShopPackagedLIFO.py, ETFShop2025 Packaged.py | Multi-stock screeners and portfolio rotations; the app trades one symbol at a time. |
| ETF_SIP.py, ETF_SIP_With_Profit_Booking.py, ETF_Dip_Percent.py, Claude_Analysis.py, trailing_stop_loss_day_optimization.py, swing_strategy_backtest_uptrend_trailing_stop_with_initial_sl.py | Periodic or dip investing that adds to a position in chunks; the engine holds one position at a time. |
| RL1.py, pro_trader_rl.py | Reinforcement-learning agents that need their own training loop. |
| auto_supertrend_prototype.py | A parameter-mapping optimiser (learns which Supertrend settings to use per regime), not a fixed strategy. |
| Breakout_Probability.py, buy_trades_simulator.py | Analysis and simulation utilities rather than entry/exit strategies. |

### Adding a strategy

Create a module in `strategy_app/strategies/` with a `Strategy` subclass decorated with `@register`. It is picked up
automatically. Give every `Param` a `help` text; it becomes the input's tooltip.

```python
from indicators import crossed_above, crossed_below, sma
from strategies.base import Param, Signals, Strategy, register

@register
class MyStrategy(Strategy):
    name = "My strategy"
    category = "Moving averages"
    source = "My_Script.py"
    description = "Buy when close crosses above SMA; sell when it crosses below."
    params = [Param("length", 20, "SMA length", 2, 400, 1, help="Bars in the moving average.")]
    default_exits = {"stop": "percent", "stop_pct": 2.0}      # optional: the script's own stop / target / time exit

    def generate(self, df, length):
        m = sma(df.close, length)
        return Signals(entry=crossed_above(df.close, m), exit=crossed_below(df.close, m), overlays={"SMA": m})
```

`Signals` can also carry `short_entry` / `short_exit`, stop-entry prices (`entry_stop`, `short_entry_stop`), and
per-bar stop / target levels (`long_stop`, `short_stop`, `long_target`, `short_target`).
Only use data up to bar *t* for the value at bar *t*. `tests/test_core.py` checks this for every strategy and preset.

- **Hand-off to NFL Lines Lab**: every snapshot also writes the books' consensus for each game to
  `sports_data/latest_books.json`, and every analysis writes the verdict and the trading test per holding time to
  `sports_data/lead_lag.json`. The collector re-runs the analysis once a day. NFL Lines Lab's **Measured lead-lag**
  strategy (Tuning page there; off by default) reads both: it trades only while NFL's verdict before the game is
  "Sportsbooks lead", buys the Kalshi side that is cheaper than the books' fair price by the minimum edge after fees
  right after a fresh snapshot, and sells after the most profitable holding time measured or once Kalshi has caught
  up. The files are used because the two apps are separate processes and only one process can open the DuckDB file.

## Tests

```
python -m pytest strategy_app/tests nfl_lines_lab/tests
```
