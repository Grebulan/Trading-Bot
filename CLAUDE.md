# Trading Bot — Project Guide

## What this is
An algorithmic trading bot running on a Raspberry Pi. Uses the **Alpaca paper trading API** (`https://paper-api.alpaca.markets`). Started March 2026 with $100,000 paper capital. Not yet running real money. The September 2026 review was pushed back on 2026-11-08: real money is **2027 at the earliest**. To pass, the bot must beat SPY over the period, have a positive trade tally (`trade_tally.py`) and reach a Sharpe ratio above 1.0.

## Key files
| File | Purpose |
|---|---|
| `trader.py` | Main trading logic — runs on cron |
| `dashboard.py` | Flask web dashboard on port 5000 |
| `bot_agent.py` | Sunday 05:20: implements the weekly review's recommendations by editing the bot's code (see Self-improvement agent). History in `agent_history.json` |
| `weekly_email.py` | Sunday 06:30 email: performance vs SPY, review verdict, champion, challengers' shadow records, lab activity, positions. `--preview` writes HTML instead of sending |
| `email_summary.py` | Old daily email, retired 2026-11-08 (cron line commented out) |
| `record_milestone.py` | Weekly Sunday portfolio snapshot |
| `weekly_review.py` | Sunday review agent — gathers facts, asks Claude (needs `ANTHROPIC_API_KEY`), writes `weekly_reviews.json` for `/review`. Advisory only |
| `auto_adjust.py` | Sunday 5am, after the review: applies the review's risk-reducing `setting_changes` to `trader.py`, and restarts stock buys only when fixed evidence rules pass. Commits, pushes and emails every change. State in `auto_adjust_state.json`. `--dry-run` to preview |
| `lab.py`, `lab_engine.py`, `lab_data.py` | Strategy lab: weekly search, backtests, shadow trading, promotion (see below) |
| `champion_trader.py` | Trades the lab's champion strategy (leverage/shorts allowed) |
| `champion.json`, `lab_state.json` | Current champion; challengers, everything tested, lessons |
| `trade_tally.py` | Every ML stock trade since 2026-10-04 vs leaving the money in SPY, with each exit reason and how many times the stop override held it (from `performance.json`). Run it directly for a table; also feeds the weekly review |
| `milestones.json` | Portfolio history (Sharpe, returns, positions) |
| `stock_highwater.json` | Peak prices for trailing stops |
| `model_info.json` | Stock ML model metadata |
| `crypto_model_info.json` | Crypto ML model metadata |
| `~/.env_trading` | API keys, `DASHBOARD_SECRET_KEY` |

## Cron schedule
- **Stocks:** 09:05–15:05 **US Eastern** hourly, plus 15:55 ET (final trade before close). Pi cron can't do timezones, so cron calls `run_trader_et.sh` at both possible UK times and the wrapper only runs `trader.py` when the ET time matches (changed 2026-10-12).
- **Crypto:** `:07` past even hours
- **Weekly milestone:** Sunday 4am (`record_milestone.py`)
- **Weekly review agent:** Sunday 4:30am (`weekly_review.py`)
- **Auto-adjust:** Sunday 5:00am (`auto_adjust.py`, logs to `auto_adjust.log`)
- **Self-improvement agent:** Sunday 5:20am (`bot_agent.py`, `agent.log`)
- **Weekly email:** Sunday 6:30am (`weekly_email.py`, `email.log`). The daily 10pm email was retired 2026-11-08
- **Strategy lab:** Sunday 3:00am (`lab.py`, `lab.log`)
- **Champion trader:** weekdays 15:30 ET via `run_trader_et.sh` (`champion_trader.py`, `champion.log`). Does nothing while `legacy_ml` is champion
- **Weekly retrain:** Sunday (runs before milestone)
- **Sunday automation confirmed (2026-11-15, crontab checked by hand 2026-11-18):** the crontab has all three lines: `0 5 * * 0` auto_adjust.py, `20 5 * * 0` bot_agent.py and `30 6 * * 0` weekly_email.py, each piped through `logts.sh`. All three ran on 15 Nov: auto-adjust at 05:00:04 (3/7 restart rules passed, no changes), the agent 05:20–05:30, and the email was sent at 06:30:08. The review at 04:30 saw no `auto_adjust.log` only because that job's first run came after it. The agent can't read the crontab itself.
- **Reboots on 2026-11-11 02:07 and 2026-11-15 03:51 were caused by the `watchdog` daemon (found 2026-11-18 from `journalctl -b -1`/`-b -2`).** Neither was a crash or a power cut. `/etc/watchdog.conf` has `max-load-1 = 24`. Both times the 1-minute load average jumped within a minute (to 41 on 15 Nov, 65+ on 11 Nov), and watchdog shut the Pi down cleanly ("load average too high"). Nothing CPU-heavy was logged at either time. On Linux, load also counts processes stuck waiting for disk, so a disk stall is the likely cause. The Storj drive `/dev/sda` has 8 pending sectors, but they come from a single error burst on 11 Oct, and SMART logged no drive errors around either reboot (checked 2026-11-18). So the cause is not proven and is less likely the disk than first thought. No trading job was missed either time. The earlier reboots (1 Oct–27 Oct) were not watchdog shutdowns. If this happens during market hours, a `trader.py` run could be cut off mid-order. **Fixed 2026-11-18 (owner-approved):** `max-load-1` raised to 64, which also moves the 5- and 15-minute limits to 48 and 32. The old file is at `/etc/watchdog.conf.bak-20261118`. The hardware watchdog still reboots a truly hung Pi. The drive's bad sectors are still to watch. See PI5_NOTES.md.
- **Log timestamps (2026-10-20):** cron jobs pipe output through `logts.sh`, which adds a time to each line (`PYTHONUNBUFFERED=1` is set in crontab so the times are accurate). `retrain.log` already has its own timestamps. `weekly_review.py` only reports log errors written since the previous review. It keeps its read position in `weekly_review_logstate.json`.

## Trading strategy
- **ML models** predict BUY signals for stocks and crypto. SELL signals disabled — model only predicts BUY outcomes.
- **SPY default position:** spare cash deployed into S&P 500 ETF when no ML signals fire. Was ~97% of the portfolio by Oct 2026 because it starved stock buys of cash (fixed 2026-10-04).
- **Trailing stops:** SPY 5%, Stocks 12% (trailing from peak), Crypto 15%
- **Stock buys paused (2026-11-08):** `BUYS_PAUSED = True` in `trader.py`, after the weekly review found the ML picks were $8,900 behind SPY, with only 1 of 12 closed trades beating it. BUY signals are still logged to `performance.json` with reason `buys_paused`, so the model can be judged without risking money. Open positions still exit via the trailing stop or take-profit, and the spare cash goes into SPY. Before restarting, find out why live picks hit the target only 1 time in 12 when the backtest says ~55%. The agent's first answer (2026-11-08): (1) the 55% came from the label test, which counts every flagged day. Replayed as real trades (`live_rule_test`), the hit rate is 40% against 29% for random buys of the same 24 stocks, and the model adds only +1.9% ±1.0% per trade, which is NO EDGE. (2) The stop override let losers run: `performance.json` shows VRT held by `stop_override` on 4–5 Nov at about −10% before it sold at −24.7%, and ARM held on 5 Nov before it sold at −18.4%. (3) The 12 trades came in one falling, tech-heavy month, so they are not independent tests. (4) The 24-ticker list was picked with hindsight, so even the 29% random baseline is flattered. Nothing here suggests restarting.
- **Stock stop override (2026-10-20, DISABLED 2026-11-08):** if the model still says BUY at ≥60% when the 12% trailing stop is hit, the stock is held. It always sells at −30% from entry (`STOP_OVERRIDE_BACKSTOP`), and take-profit still applies. The bot logs this as `stop_override`. A walk-forward sim (2019–2026) gave +$99k vs SPY, against +$88k when the stop always sells. The gain mostly comes from avoiding stop-out-then-rebuy cycles, and the sim is flattered by a hindsight-picked ticker list. Now `STOP_OVERRIDE_CONF = None`: live, the override held VRT 8 times near −10% before it sold at −24.7%, and CAT 11 times before it sold at −15%. Set it to `0.60` to re-enable.
- **Stock hard stop:** disabled 2026-10-04 (`HARD_STOP = None`). It was added 2026-08-18 at 6% from entry, based on a 23-trade backtest. A walk-forward sim over 5,142 out-of-sample picks showed it lowered average return per trade (+6.0% vs +6.9%).
- **ML stock buys are funded from SPY (2026-10-04):** if cash is short, `fund_from_spy()` sells just enough whole SPY shares to fund an 8%-of-equity buy (`STOCK_POSITION_PCT`). The SPY high-water mark is left alone. Before this, SPY absorbed all cash and 282 BUY signals were skipped between 2026-08-25 and 2026-10-02.
- **Max 6 stock positions (2026-10-20, was 8):** `MAX_POSITIONS` in `trader.py`, which caps ML stocks at ~48% of the portfolio (6 × 8%). The count now includes only stocks. Before, crypto holdings used up stock slots too.
- **Model evaluation:** `retrain.py` scores both models on a time split and logs HAS EDGE/NO EDGE (`has_edge` in `model_info.json` / `crypto_model_info.json`). Ignore raw accuracy, which sits at or below the always-no baseline. Stocks (2026-11-08): `has_edge` comes from `live_rule_test`, which replays the test period as real trades (one position per ticker, 12% trailing stop, +20% TP, SPY/VIX filters) and compares them with SPY and with random buys of the same tickers. It needs ≥50 trades and a gain over random buys of at least 2 standard errors. First result: 154 trades, +3.6% vs SPY per trade, but random buys of the same stocks also make +1.8%, so the model adds +1.9% ±1.0%, giving NO EDGE (just short of the bar). The old label test (`pick_hit_rate` ~55% vs ~35%) counts every flagged day and overstates the edge.
- **Why the live-rule test moved from 154 trades to 127 (2026-11-15):** no code changed between the two runs (the 154 came from the manual rerun at 18:11 on 8 Nov). Two things move every week. (1) The window slides: yfinance's `15y` history drops a week at the start as a week is added at the end, and the test is the last 20% of rows, so the test start went from 2024-02-13 to 2024-02-21 (15,048 test rows both times). (2) The evaluation model is retrained on the shifted data (best iteration 253 → 239), so its scores change. Flagged days fell only 4% (1,170 → 1,127). The trades fell 18% because trades are chained one at a time per ticker: if one entry moves by a day, every later trade in that ticker can move or vanish. The edge went from +1.9% ±1.0% to +1.5% ±1.1%. That change is smaller than its own error bar, so it is noise, and `has_edge` near the bar can flip on noise. From 2026-11-15, `model_info.json` → `live_rule_test` also records `test_from`/`test_to`, `flagged_days`, `flagged_after_filters`, `eligible_days` and `best_iteration`, and retrain.log prints them, so next week's change can be traced directly. These are diagnostics only; the `has_edge` bar is unchanged.
- **Why the stock test said HAS EDGE on 2026-12-06, and why not to trust it (explained 2026-12-06).** The weekly numbers from retrain.log:

  | Retrain | Best iteration | Flagged days | After SPY/VIX filters | Trades | Gain over random |
  |---|---|---|---|---|---|
  | 8 Nov | 253 | 1,170 | – | 154 | +1.9% ±1.0% |
  | 15 Nov | 239 | 1,127 | – | 127 | +1.5% ±1.1% |
  | 22 Nov | 201 | 1,159 | 873 | 136 | +1.7% ±1.0% |
  | 29 Nov | 187 | 1,104 | 828 | 130 | +1.8% ±1.1% |
  | 6 Dec | **82** | **938** | **650** | **98** | **+2.9% ±1.2% → HAS EDGE** |

  The trade count didn't fall steadily: it was 127–136 for three weeks, then dropped this week. Eligible days for random buys didn't change (13,728), so the filters didn't cause it. The cause is the evaluation model. Early stopping picks the tree count on a validation window of only ~6,100 rows (about one year), which slides forward a week each retrain. The best count has fallen every week (253 → 82), and this week it more than halved. A model with fewer trees gives less extreme scores, so fewer days clear 60% (−15% flagged days), and the chaining of one trade per ticker turns that into −25% trades. The fewer, higher-confidence trades did better per trade, but the gain is about 1 standard error above the previous four weeks' +1.5–1.9%, so it is within normal week-to-week noise, not a new finding. Note too that the deployed model is refit with the same tree count (`best_iteration + 1`), so the live model `trader.py` uses now has 83 trees, not ~240. **Live evidence still says no edge:** the BUY signals logged since buys were paused (`buys_paused`) hit the +20% target once in 16–17 finished trades and trail SPY by about 25% in total (auto-adjust at 05:00: 36 forward trades, 17 finished, −25.0%; the 04:30 review counted 19 / 16 / −26.2%). In `auto_adjust_state.json` this week starts an edge streak of 1 (22 and 29 Nov were false). Restart rules also failing: paused only 4 of 8 weeks, forward trades behind SPY, review red. No rule or bar was changed.
- **Crypto buys paused (2026-10-04):** `BUYS_PAUSED = True` in `crypto_trader.py`. Time-split test showed no edge. Existing positions still exit via stops. `retrain.py` now evaluates crypto on recent data and logs `HAS EDGE`/`NO EDGE` (also `has_edge` in `crypto_model_info.json`); re-enable only on evidence. Nothing restarts crypto automatically. `has_edge` is information only.
- **Crypto "HAS EDGE" on 2026-11-15 is not real:** the evaluation model's best iteration was 1, so it stopped after 2 trees at learning rate 0.05. Its scores barely move off 0.5: live, every altcoin scored exactly 50.7% at 04:07. It called BUY on 21,225 of 32,600 test hours (65%), so it is barely selecting. Precision of 38.9% vs 35.4% is close to what "buy most of the time" gives. The crypto bar (`edge >= 3%` and `>= 200` calls) counts overlapping hourly calls. Each label looks 720h ahead and the test covers ~4.5 months, so there are only ~45 non-overlapping 30-day windows across all 10 coins. Coins move together, so the true number is smaller still. A +3.5% gap on that is noise; last week it was +1.0% with best iteration 4. From 2026-11-15, retrain.py logs `Crypto edge caveats` and writes `best_iteration`, `proba_spread_10_90`, `buy_call_share`, `independent_windows_approx` and `edge_caveats` to `crypto_model_info.json`. **Owner-approved 2026-11-18:** crypto `has_edge` now also needs the evaluation model's best iteration ≥10 (`CRYPTO_MIN_BEST_ITER`), so a barely-trained model can't pass. The 3% / 200-call part of the bar is unchanged. A full trade-replay test like the stocks' was judged not worth it while crypto never restarts automatically.
- **Crypto news sentiment was dead (found 2026-12-06):** `sentiment.log` showed "no headlines from any source" for all 10 coins every hour, so `crypto_sentiment_cache.json` held 0.0 everywhere. The Alpaca news call didn't fail. It returned zero articles for symbols written `BTCUSD`, while the same endpoint works for stocks (22 of 24 have scores). CryptoPanic is retired and Yahoo returns nothing. `crypto_sentiment.py` now asks Alpaca for `BTC/USD` first and then `BTCUSD`, and logs how many articles each returned. It also labels a 0.0 with no headlines as "no source" instead of "Yahoo+FinBERT". **Check `sentiment.log` next week:** if it still shows "0 articles" for both forms, Alpaca simply has no crypto news on this key, and the feed should be called unavailable rather than neutral. It doesn't matter while crypto buys are paused.
- **SPY crash exits:** 5% trailing stop OR VIX > 40 OR SPY below 200-day MA (bear regime)
- **The SPY round trip of 30 Nov–4 Dec 2026 was the 200-day rule working as designed (checked 2026-12-06).** Bought 123 SPY at $731.92 on 30 Nov (12:05 ET) and sold them at $730.77 on 4 Dec (10:05 ET). It wasn't the 5% trailing stop: the sale was 0.2% below the buy, and a stale peak can't happen because every run deletes high-water marks for anything not held (`stock_highwater.json` is `{}`). It wasn't VIX either (about 20–22). It was the bear-regime exit: SPY was sitting right on its 200-day average. The bot was in cash all week to 29 Nov (bear), SPY went back above the average on 30 Nov (rebuy), then fell back below by 4 Dec, and every run since logs "bear regime". `trader.py` compares the live intraday price with the 200-day average every hour, so a market hovering at the average can flip it back and forth. Cost this time: about $140. Note that after a 5% trailing-stop sale the bot rebuys SPY on the next run if the regime is bull and VIX ≤ 40, so the trailing stop alone does little.
- **Backtest of the SPY rules (2026-12-06, `run_backtest` with `universe=spy_only`, `top_k=1`, `rebalance_days=1`, i.e. daily at the close, cash earning nothing as on the paper account):**

  | Rule | CAGR 2015–22 | CAGR 2023–now | Worst drop (2015–22 / 2023–now) | Sharpe |
  |---|---|---|---|---|
  | Hold SPY | 10.1% | 19.4% | −33.7% / −18.8% | 0.39 / 0.98 |
  | 200-day exit (today's rule) | 7.3% | 12.9% | −17.7% / −10.2% | 0.32 / 0.73 |
  | 200-day exit + 5% trailing stop | 7.2% | 12.7% | −17.8% / −10.3% | 0.31 / 0.71 |
  | 200-day exit with a 1% buffer either side (`spy200_band`) | 6.1% | 11.6% | −16.8% / −9.7% | 0.22 / 0.63 |

  A buffer against whipsaw made it **worse** in both periods, so it was not added to `trader.py`. The bigger finding: the 200-day exit halves the worst drops but lags holding SPY by about 3 points a year in 2015–22 and 6.5 in 2023–now, with a lower Sharpe in both. The live hourly version flips more often than this daily backtest, so it probably costs more. Removing it would be a risk-increasing change to the account's main position, so it was left for the weekly review and owner to decide (see the agent's 2026-12-06 report). Not changed: `trader.py`.
- **Longer test of the 200-day rule, 1994–now (2026-12-06, one-off yfinance script, total return with dividends, 5 bps a side, checked daily at the close):**

  | Period | Hold SPY: yearly growth / worst drop | 200-day exit (cash at 0%) | 200-day exit (cash earns T-bill rate) |
  |---|---|---|---|
  | 1994–99 boom | 23.2% / −19% | 17.9% / −15% | 18.4% / −15% |
  | 2000–09, two crashes | −1.0% / −55% | 1.1% / −29% | 2.1% / −23% |
  | 2010–19 bull | 13.5% / −19% | 8.2% / −21% | 8.3% / −21% |
  | 2020–now | 14.1% / −34% | 9.9% / −21% | 10.4% / −19% |
  | **Whole 1994–now** | **10.6% / −55%** | **8.0% / −29%** | **8.5% / −24%** |

  The rule won only in the 2000s decade (by 2–3 points a year) and lagged by 4–5 points a year in every other decade. Over the whole period it cost about 2.1–2.6 points a year but roughly halved the worst drop (−55% → −24/−29%). It switched about 6.6 times a year. Adding the VIX>40 exit made no difference or was slightly worse.
- **Hourly vs once-a-day checking (2026-12-06), on the ~2 years of hourly SPY data (Sep 2024–4 Dec 2026), $100k, dividends ignored, using the same live-price-in-the-average method as `trader.py`:** hold SPY $128,373; rule checked every hour $116,611 (26 buys and sells); rule checked only at the close $117,256 (10). Hourly checking flips about 2.5 times as often but cost only ~$650 more over two years. Nearly all the cost is the rule itself (~$11k behind holding), not how often it is checked. Not changed: `trader.py`; the owner is deciding.

## Self-improvement agent (2026-11-08)
The owner delegated decisions to the bot: they are not a trader and want it to act on its own recommendations. `bot_agent.py` runs Claude (Opus 5.5) through the API with its own narrow tools: read code, data and logs; edit `EDITABLE` files; create new `.py` files; `run_backtest`; `run_checks`; `finish`.
- **Protected, the scorekeeping:** `weekly_review.py`, `trade_tally.py`, `lab.py` (promotion rules), `auto_adjust.py`, `weekly_email.py`, `bot_agent.py`, the shell scripts and `champion.json`. These stop the bot grading its own homework.
- **Protected lines:** the paper-trading URLs, backtest costs, the 1.95× leverage cap and the stock and crypto `has_edge` bars (crypto pinned 2026-11-18, including `CRYPTO_MIN_BEST_ITER = 10`).
- **Off limits:** it can never read `~/.env_trading`.
- **Before anything is kept,** compile, new pylint errors, imports of `trader`/`crypto_trader`, and dry runs of lab, champion (current champion and a leveraged long/short test strategy) and auto-adjust must all pass. Otherwise every change is reverted from `.agent_backup/`.
- **Passing changes** are committed and pushed with the agent's message and reported in the weekly email. Anything it thinks needs a protected change goes in its `not_done` list for the owner.
- **Budget:** 60 turns and $10 per run. The first dry run cost $0.49.
- `python3 bot_agent.py --dry-run` does the work, runs the checks, then reverts everything.
- **API spending limit outage (Nov 2026):** the 22 Nov agent run failed with "You have reached your specified API usage limits" (access only came back 1 Dec 00:00 UTC), and the 29 Nov review apparently didn't finish either. So no review recommendations were acted on for two weeks. **Resolved 2026-12-06:** the owner found a different API key on the same Anthropic account (used by another website) was using up the account-wide monthly spending limit, and stopped it. The bot's own key was not the problem. Both Sunday runs on 6 Dec worked (review 04:31, ~$0.32; agent 05:20–05:41, 37 turns, ~$1.98), so the bot's own use is about $2.50 a week. If "usage limits" errors come back, check usage by key in the console first.

## Strategy lab: champion vs challengers (2026-11-08)
The owner wants the bot to evolve by itself on paper, taking as much risk as it likes, including leverage and shorts. Before any real money, the best version found is frozen for ~3 months as a final untouched test.
- **`lab_data.py`:** universes are the S&P 500 (a stock is eligible only after its index join date, which limits hindsight), S&P 500 tech, S&P 400, ETF rotation, leveraged ETFs, and `legacy24`. `legacy24` is hindsight-biased and can never be promoted. Prices are cached in `lab_prices.pkl`.
- **`lab_engine.py`:** the `MENU` of building blocks (universe, signal, top_k, rebalance, weighting, leverage up to 2×, shorts, SPY regime, trailing stop) and the daily backtester. Signals added 2026-11-08 by the agent: `mom_blend` (average rank of 3-month, 6-month and 12-1 momentum) and `trend_mom` (6-month momentum, only for stocks above their own 200-day average). First backtests: `mom_blend` on sp500_tech (top 10, 10-day rebalance, 15% stop) beat SPY and random picks in both periods (+1.9%/yr in-sample, +7.3%/yr out-of-sample vs SPY). `trend_mom` was mixed: behind SPY in-sample on sp500_tech, roughly level with SPY on sp500. It charges costs, margin interest and borrow fees. The same `weights_at` drives backtests, shadow records and live trading.
- **`lab.py`, weekly:** generates 24 candidates (mutations of the best, plus samples weighted by the lessons) and backtests each on in-sample 2015–2022 and out-of-sample 2023–now, against random picks from the same universe. A candidate must beat SPY and random in both periods to become a challenger (max 10). Challengers shadow-trade from the day after acceptance.
- **The regime filter is checked only on rebalance days (explained 2026-12-06).** A shadow record is `lab.backtest(cfg, forward_start)`, and the book is reset to `weights_at` only every `rebalance_days` trading days counted from `forward_start`. `champion_trader.py` does the same live. So with `regime=spy200_cash` and `rebalance_days=21`, the strategy holds whatever it chose on day 0 for 21 trading days. The `mom_6m … spy200_cash|trail_stop=0.15` challenger accepted 22 Nov started on 23 Nov, when SPY closed below its 200-day average, so it went to cash and stays there until its next rebalance (~22 Dec), hence exactly 0.0% return and 0.0% drawdown. Its near-copy without a stop, accepted 29 Nov, started on 30 Nov when SPY was briefly back above the average, so it is invested and will stay invested until ~29 Dec, even though SPY fell back below the average by 4 Dec. The records are computed correctly. But two copies of the same strategy can have very different records just from their start dates, so a short shadow record of a 21-day strategy says a lot about timing luck. Keep this in mind in January, when the first promotions become possible.
- **Test-only options (2026-12-06), not in `MENU`, so the weekly search never picks them:** `universe=spy_only` (just SPY, use `top_k=1`), handled in `lab_data.universe_mask`, and `regime=spy200_band` (the 200-day rule with a 1% buffer either side, `REGIME_BAND`), in `lab_engine`. They exist so the SPY rules in `trader.py` can be checked with `run_backtest`. `spy200_band` also did worse than `spy200_cash` on the lab's mom_6m sp500_tech strategy (14.8% → 12.4% a year in 2015–22, the same in 2023–now), which is why it was kept out of `MENU`.
- **Promotion:** after ≥40 trading days, a challenger must beat SPY and beat the real account by 2% over the same window. At most one promotion per 28 days.
- **Demotion and retirement:** a champion 25% behind SPY is demoted to `spy_hold`. Challengers retire after 80 days without promotion, or after 30 days if 10% behind SPY. Results feed `lessons` in `lab_state.json`.
- **`champion.json`:** the active champion. `legacy_ml` means `trader.py` trades as before; `spy_hold` means all SPY; anything else, `champion_trader.py` trades it and `trader.py` stands aside. Promotions are committed, pushed and emailed. To go back by hand, set `id` to `legacy_ml`.
- `python3 lab.py --dry-run`, `python3 champion_trader.py --dry-run` to preview.

## Bounded autonomy (2026-11-08)
The bot can change a few of its own settings in `trader.py`, through `auto_adjust.py`.
- **Tightening, at the weekly review's request:** pause stock buys, switch off the stop override, cut `MAX_POSITIONS` by one (minimum 3). The review's schema has no way to ask for anything else.
- **Restarting stock buys, by fixed rules only:** paused ≥8 weeks; ≥20 forward-test trades from `buys_paused` signals, ≥10 of them finished; those trades ahead of SPY in total; `has_edge` true in `model_info.json` in **3 retrains in a row** (`RESTART_EDGE_STREAK`, owner-approved 2026-11-18, since one week's noise can flip it); this week's review not red; no change to buys in the last 28 days. Auto-adjust keeps each retrain's `has_edge` (keyed by `trained_at`) in `edge_history` in `auto_adjust_state.json`. That history started on 2026-11-22, so the streak can't reach 3 before the 6 Dec run.
- **Never automatic:** re-enabling the stop override or raising `MAX_POSITIONS`.
- **Every change** is committed and pushed, recorded in `auto_adjust_state.json` and emailed with an undo line.
- **Suggest-only** if `AUTONOMY = False` in `auto_adjust.py` or `trader.py` isn't on the paper API. Turn `AUTONOMY` off before going live.
- If you edit a setting by hand, the guardrails still apply. They read the setting's current value from `trader.py`.

## Alpaca API quirks
- Fractional orders **must** use `time_in_force='day'` — GTC is rejected.
- `account.cash` does **not** reflect pending open orders — deduct manually before sizing SPY.
- SPY uses **whole shares only** (`qty = int(available / spy_price)`).

## Dashboard
- Flask app, port 5000, session-based auth (30-day cookie).
- Password and `DASHBOARD_SECRET_KEY` in `~/.env_trading`.
- Routes: `/` (main), `/milestones`, `/review`, `/login`, `/logout`
- `/monitor` was removed — do not re-add it.

## Milestones & Sharpe ratio
- `milestones.json` stores weekly snapshots. Sharpe ratio calculated from weekly portfolio values — needs ≥3 entries before it displays.
- Risk-free rate assumed: 5% annual (US Treasury).
- Target Sharpe > 1.0 before considering real money.

## Current performance (last updated 2026-12-06)
- Portfolio: **$92,149** (−7.9% since March vs SPY +9.1%); Sharpe −1.72
- ML stock trades since 2026-10-04: all 18 closed, −$9,298 vs leaving the money in SPY (3 of 18 beat SPY), −$11,807 in plain dollars
- Stock model: `live_rule_test` said HAS EDGE this week (98 trades, +2.9% ±1.2% over random) after four NO EDGE weeks (+1.5% to +1.9%). It is most likely noise from a much smaller evaluation model (82 trees); see above. Forward test of paused signals: about −25% vs SPY in total. Crypto: no edge, buys paused
- Positions: none, 100% cash (SPY below its 200-day average since 4 Dec)
