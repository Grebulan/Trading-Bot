#!/usr/bin/env python3
"""
Auto retrain script for stock and crypto models.
Runs every Sunday night at 2am.
"""

import os
import json
import time
import joblib
import logging
import sys
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score

logging.basicConfig(
    filename='/home/jv/retrain.log',
    level=logging.INFO,
    format='%(asctime)s %(message)s'
)
log = logging.getLogger()

def p(msg):
    # Under cron, stdout is also redirected into retrain.log — printing there too duplicated every line
    if sys.stdout.isatty():
        print(msg)
    log.info(msg)

def make_exit_label(df, take_profit, stop_loss, max_bars):
    """
    For each bar, simulate holding a long position and look forward up to max_bars.
    Uses High/Low so intraday touches count.
    Returns 1 if take-profit is hit before stop-loss, 0 otherwise.
    Last max_bars rows are NaN (insufficient lookahead) and should be dropped.
    """
    close = df['Close'].values
    high  = df['High'].values
    low   = df['Low'].values
    n     = len(close)

    tp_bar = np.full(n, max_bars + 1, dtype=float)
    sl_bar = np.full(n, max_bars + 1, dtype=float)
    tp_prices = close * (1 + take_profit)
    sl_prices = close * (1 - stop_loss)

    # Iterate from furthest lag to nearest so the smallest (first) hit overwrites
    for lag in range(max_bars, 0, -1):
        idx = np.arange(n - lag)
        tp_bar[idx[high[idx + lag] >= tp_prices[idx]]] = lag
        sl_bar[idx[low[idx + lag]  <= sl_prices[idx]]] = lag

    labels = np.where(tp_bar < sl_bar, 1.0, 0.0)
    labels[n - max_bars:] = np.nan
    return pd.Series(labels, index=df.index)

STOCK_TICKERS = [
    'AAPL','GOOGL','AMZN','PLTR','CRWD',                  # Tech
    'NVDA','AMD','QCOM','ARM','MU',                       # Semiconductors
    'TSLA','SHOP','COIN',                                 # Growth
    'JPM','BAC','GS','MS','STT',                         # Finance
    'OXY',                                                # Energy
    'GOLD',                                               # Commodities
    'UNH','ISRG',                                         # Healthcare
    'CAT','VRT',                                          # Industrials
]

CRYPTOS = {
    'BTC/USD':  'BTC-USD',
    'ETH/USD':  'ETH-USD',
    'SOL/USD':  'SOL-USD',
    'LINK/USD': 'LINK-USD',
    'AVAX/USD': 'AVAX-USD',
    'XRP/USD':  'XRP-USD',
    'DOGE/USD': 'DOGE-USD',
    'UNI/USD':  'UNI7083-USD',
    'DOT/USD':  'DOT-USD',
    'ADA/USD':  'ADA-USD',
}

SECTORS = {
    'Tech':       ['AAPL','GOOGL','AMZN','PLTR','CRWD'],
    'Semi':       ['NVDA','AMD','QCOM','ARM','MU'],
    'Growth':     ['TSLA','SHOP','COIN'],
    'Finance':    ['JPM','BAC','GS','MS','STT'],
    'Energy':     ['OXY'],
    'Commodities':['GOLD'],
    'Healthcare': ['UNH','ISRG'],
    'Industrial': ['CAT','VRT'],
}
TICKER_SECTOR = {t: s for s, tickers in SECTORS.items() for t in tickers}

STOCK_FEATURES = [
    'SMA_10','SMA_30','SMA_50','EMA_12','EMA_26','MACD','RSI',
    'Return','Return_5d','Return_10d','Return_20d','Volatility','High_Low',
    'BB_position','BB_width','Vol_Ratio','Vol_Spike',
    'Sector_Momentum','Sector_Momentum_5d',
    'VIX','SPY_Return','SPY_Trend','SPY_Return_5d',
    'QQQ_Return','QQQ_Trend','QQQ_Return_5d',
]

# Removed noise/calendar features: High_Low, HourOfDay, DayOfWeek, IsWeekend, Overnight_Gap
# These were dominating the model (High_Low alone was 11.8% importance) without
# adding directional signal, causing a strong bearish bias.
# Target lowered from 1% to 0.5% in 6h — more achievable in sideways/recovering markets.
CRYPTO_FEATURES = [
    'SMA_24','SMA_72','SMA_168',
    'EMA_12','EMA_26','MACD','RSI',
    'Return','Return_24h','Return_72h','Return_168h',
    'Volatility',
    'BB_position','BB_width',
    'Vol_Ratio','Vol_Spike',
    'VIX',
    'SPY_Return','SPY_Trend','SPY_Return_24h',
    'BTC_Return','BTC_Trend','BTC_Return_24h',
    'Crypto_Momentum','Crypto_Momentum_24h',
]

def build_base_features(df):
    df['SMA_10']       = df['Close'].rolling(10).mean()
    df['SMA_30']       = df['Close'].rolling(30).mean()
    df['SMA_50']       = df['Close'].rolling(50).mean()
    df['EMA_12']       = df['Close'].ewm(span=12).mean()
    df['EMA_26']       = df['Close'].ewm(span=26).mean()
    df['MACD']         = df['EMA_12'] - df['EMA_26']
    df['RSI']          = 100 - (100 / (1 + df['Close'].diff().clip(lower=0).rolling(14).mean() /
                                           df['Close'].diff().clip(upper=0).abs().rolling(14).mean()))
    df['Return']       = df['Close'].pct_change()
    df['Return_5d']    = df['Close'].pct_change(5)
    df['Return_10d']   = df['Close'].pct_change(10)
    df['Return_20d']   = df['Close'].pct_change(20)
    df['Volatility']   = df['Return'].rolling(10).std()
    df['High_Low']     = (df['High'] - df['Low']) / df['Close']
    bb_mid             = df['Close'].rolling(20).mean()
    bb_std             = df['Close'].rolling(20).std()
    df['BB_upper']     = bb_mid + (2 * bb_std)
    df['BB_lower']     = bb_mid - (2 * bb_std)
    df['BB_position']  = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'])
    df['BB_width']     = (df['BB_upper'] - df['BB_lower']) / bb_mid
    df['Volume_MA']    = df['Volume'].rolling(10).mean()
    df['Vol_Ratio']    = df['Volume'] / df['Volume_MA']
    df['Vol_Spike']    = (df['Vol_Ratio'] > 2.0).astype(int)
    df['DayOfWeek']    = pd.to_datetime(df.index).dayofweek
    return df

def get_market_indicators_stock():
    vix = yf.download('^VIX', period="15y", interval="1d", progress=False)
    vix.columns = [col[0] if isinstance(col, tuple) else col for col in vix.columns]
    vix = vix[['Close']].rename(columns={'Close': 'VIX'})

    spy = yf.download('SPY', period="15y", interval="1d", progress=False)
    spy.columns = [col[0] if isinstance(col, tuple) else col for col in spy.columns]
    spy = spy[['Close']].rename(columns={'Close': 'SPY'})
    spy['SPY_Return']    = spy['SPY'].pct_change()
    spy['SPY_SMA_10']    = spy['SPY'].rolling(10).mean()
    spy['SPY_SMA_50']    = spy['SPY'].rolling(50).mean()
    spy['SPY_Trend']     = (spy['SPY_SMA_10'] > spy['SPY_SMA_50']).astype(int)
    spy['SPY_Return_5d'] = spy['SPY'].pct_change(5)

    qqq = yf.download('QQQ', period="15y", interval="1d", progress=False)
    qqq.columns = [col[0] if isinstance(col, tuple) else col for col in qqq.columns]
    qqq = qqq[['Close']].rename(columns={'Close': 'QQQ'})
    qqq['QQQ_Return']    = qqq['QQQ'].pct_change()
    qqq['QQQ_Trend']     = (qqq['QQQ'].rolling(10).mean() > qqq['QQQ'].rolling(50).mean()).astype(int)
    qqq['QQQ_Return_5d'] = qqq['QQQ'].pct_change(5)

    market = vix.join(spy[['SPY_Return','SPY_SMA_10','SPY_SMA_50',
                            'SPY_Trend','SPY_Return_5d']], how='inner')
    market = market.join(qqq[['QQQ_Return','QQQ_Trend','QQQ_Return_5d']], how='inner')
    market.dropna(inplace=True)
    return market

def get_market_indicators_crypto():
    vix = yf.download('^VIX', period="4y", interval="1d", progress=False)
    vix.columns = [col[0] if isinstance(col, tuple) else col for col in vix.columns]
    vix = vix[['Close']].rename(columns={'Close': 'VIX'})

    spy = yf.download('SPY', period="4y", interval="1d", progress=False)
    spy.columns = [col[0] if isinstance(col, tuple) else col for col in spy.columns]
    spy = spy[['Close']].rename(columns={'Close': 'SPY'})
    spy['SPY_Return']    = spy['SPY'].pct_change()
    spy['SPY_SMA_10']    = spy['SPY'].rolling(10).mean()
    spy['SPY_SMA_50']    = spy['SPY'].rolling(50).mean()
    spy['SPY_Trend']     = (spy['SPY_SMA_10'] > spy['SPY_SMA_50']).astype(int)
    spy['SPY_Return_5d'] = spy['SPY'].pct_change(5)

    btc = yf.download('BTC-USD', period="4y", interval="1d", progress=False)
    btc.columns = [col[0] if isinstance(col, tuple) else col for col in btc.columns]
    btc = btc[['Close']].rename(columns={'Close': 'BTC'})
    btc['BTC_Return']    = btc['BTC'].pct_change()
    btc['BTC_SMA_10']    = btc['BTC'].rolling(10).mean()
    btc['BTC_SMA_50']    = btc['BTC'].rolling(50).mean()
    btc['BTC_Trend']     = (btc['BTC_SMA_10'] > btc['BTC_SMA_50']).astype(int)
    btc['BTC_Return_5d'] = btc['BTC'].pct_change(5)

    market = vix.join(spy[['SPY_Return','SPY_Trend','SPY_Return_5d']], how='inner')
    market = market.join(btc[['BTC_Return','BTC_Trend','BTC_Return_5d']], how='inner')
    market.dropna(inplace=True)
    return market

# ============================================================
# STOCK MODEL — unchanged
# ============================================================
# Live-rule evaluation (2026-11-08). The label-based test above counts every day a stock is flagged
# as a separate pick (~1,000 "picks" are ~130 real trades) and uses a fixed stop from entry, which
# flattered the model: it claimed 55.8% TP vs 35.2% random, while live trades went 1 for 12.
# This replays the test period the way trader.py actually trades and judges the model on money vs SPY,
# against random buys of the same tickers (which also beat SPY, because the ticker list was picked
# with hindsight). Constants must match trader.py.
LIVE_TRAIL_STOP  = 0.12   # trader.py STOP_LOSS (trailing from the highest close)
LIVE_TAKE_PROFIT = 0.20   # trader.py TAKE_PROFIT
LIVE_MAX_HOLD    = 60     # trading days; trader.py has no time exit, this matches the label horizon
LIVE_VIX_MAX     = 28     # trader.py VIX_BUY_THRESHOLD (buys also need SPY above its 200-day MA)
TREE_SWEEP       = (80, 120, 200, 250)   # fixed evaluation-model sizes for the diagnostic sweep (2026-12-13)

def simulate_live_exit(o, h, l, c, i, entry=None):
    """Buy at close of bar i (or at `entry`, e.g. an intraday price on that day), exit with
    trader.py's rules. Returns (exit_bar, return, hit_tp). Gaps through a stop or target fill at
    the open; checked once a day, so it misses the small extra slippage of hourly checks.
    auto_adjust.py uses this too."""
    entry = peak = c[i] if entry is None else entry
    end   = min(i + LIVE_MAX_HOLD, len(c) - 1)
    tp    = entry * (1 + LIVE_TAKE_PROFIT)
    for j in range(i + 1, end + 1):
        stop = peak * (1 - LIVE_TRAIL_STOP)
        if o[j] <= stop: return j, o[j] / entry - 1, False
        if o[j] >= tp:   return j, o[j] / entry - 1, True
        if l[j] <= stop: return j, stop / entry - 1, False   # assume the stop came first on a wide day
        if h[j] >= tp:   return j, LIVE_TAKE_PROFIT, True
        peak = max(peak, c[j])
    return end, c[end] / entry - 1, False

def live_rule_eval(test_df, proba, prices, buy_confidence):
    """Model trades (one open position per ticker, like trader.py) vs random buys on any eligible
    day, both measured against holding SPY over the same days."""
    spy = yf.download('SPY', period="15y", interval="1d", progress=False)
    spy.columns = [col[0] if isinstance(col, tuple) else col for col in spy.columns]
    spy_c   = spy['Close']
    regime  = (spy_c > spy_c.rolling(200).mean())
    df = test_df[['Ticker', 'VIX']].copy()
    df['proba'] = proba
    flagged_all = int((df['proba'] >= buy_confidence).sum())   # diagnostics (2026-11-15)
    df = df[(df['VIX'] <= LIVE_VIX_MAX) & regime.reindex(df.index).fillna(False).values]
    diag = {
        'test_from':           f"{test_df.index.min():%Y-%m-%d}",
        'test_to':             f"{test_df.index.max():%Y-%m-%d}",
        'flagged_days':        flagged_all,                                   # proba >= conf, before filters
        'flagged_after_filters': int((df['proba'] >= buy_confidence).sum()),  # still flagged after SPY/VIX filters
        'eligible_days':       int(len(df)),                                  # rows random buys draw from
    }

    model_out, random_out = [], []
    for ticker, rows in df.groupby('Ticker'):
        px = prices[ticker]
        o, h, l, c = (px[k].values for k in ('Open', 'High', 'Low', 'Close'))
        busy_until = -1
        for d, prob in zip(rows.index, rows['proba']):
            i = px.index.get_loc(d)
            j, ret, hit = simulate_live_exit(o, h, l, c, i)
            spy_ret = float(spy_c.asof(px.index[j]) / spy_c.asof(d) - 1)
            rec = (ret, hit, ret - spy_ret)
            random_out.append(rec)
            if prob >= buy_confidence and i > busy_until:
                model_out.append(rec)
                busy_until = j
    m, r = np.array(model_out, dtype=float), np.array(random_out, dtype=float)
    if len(m) == 0:
        return {'trades': 0, 'has_edge': False, **diag}
    se    = float(m[:, 2].std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else float('nan')
    extra = float(m[:, 2].mean() - r[:, 2].mean())
    return {
        'trades':              len(m),
        'tp_rate':             float(m[:, 1].mean()),
        'avg_return':          float(m[:, 0].mean()),
        'avg_vs_spy':          float(m[:, 2].mean()),
        'beat_spy':            float((m[:, 2] > 0).mean()),
        'random_tp_rate':      float(r[:, 1].mean()),
        'random_avg_vs_spy':   float(r[:, 2].mean()),
        'extra_vs_random':     extra,
        'standard_error':      se,
        # Needs enough trades, and the model's gain over random buys must be clear of noise
        'has_edge':            bool(len(m) >= 50 and extra >= 2 * se),
        **diag,
    }

# ------------------------------------------------------------
# Paused-signal check (diagnostic only, 2026-12-20, weekly review). The forward test in
# auto_adjust.py replays the BUY signals trader.py logged while buys were paused ('buys_paused') and
# compares them with SPY. live_rule_test compares the model with RANDOM buys of the same 24 stocks.
# This puts the forward signals on the same footing: random buys of all 24 tickers on the same days,
# entries at the close (as live_rule_eval does), the backtest's close-based SPY>200MA / VIX<=28
# filters, and a breakdown by week and ticker to show how many independent tests there really are.
# Nothing reads this except people (weekly review); has_edge and the restart rules ignore it.
# ------------------------------------------------------------
SIGNALS_FILE = '/home/jv/performance.json'

def _replay_signals(sigs, prices, spy_c, entry_at_close=False):
    """Same replay as auto_adjust.forward_test: one position per ticker, trader.py's exits, vs SPY.
    Entries at the logged intraday price, or at that day's close if entry_at_close."""
    trades = []
    for t in sorted({e['symbol'] for e in sigs}):
        if t not in prices:
            continue
        px = prices[t].dropna()
        o, h, l, c = (px[k].values for k in ('Open', 'High', 'Low', 'Close'))
        dates = [d.strftime('%Y-%m-%d') for d in px.index]
        where = {d: k for k, d in enumerate(dates)}
        held_until = None
        for e in sorted((e for e in sigs if e['symbol'] == t), key=lambda e: e['time']):
            day = e['time'][:10]
            if held_until == 'open' or (held_until and day <= held_until) or day not in where:
                continue
            i = where[day]
            j, ret, hit = simulate_live_exit(o, h, l, c, i,
                                             entry=None if entry_at_close else float(e['price']))
            closed = j < len(c) - 1 or (j - i) >= LIVE_MAX_HOLD
            spy_ret = float(spy_c.asof(px.index[j]) / spy_c.asof(px.index[i]) - 1)
            trades.append({'symbol': t, 'entry': day, 'vs_spy': ret - spy_ret,
                           'hit_tp': bool(hit), 'closed': bool(closed)})
            held_until = dates[j] if closed else 'open'
    return trades

def _random_buys(days, prices, spy_c):
    """Buy every ticker at the close of every given day, same exits, vs SPY (live_rule_eval's random)."""
    out = []
    for t, px in prices.items():
        px = px.dropna()
        o, h, l, c = (px[k].values for k in ('Open', 'High', 'Low', 'Close'))
        where = {d.strftime('%Y-%m-%d'): k for k, d in enumerate(px.index)}
        for day in days:
            i = where.get(day)
            if i is None or i >= len(c) - 1:
                continue
            j, ret, _ = simulate_live_exit(o, h, l, c, i)
            spy_ret = float(spy_c.asof(px.index[j]) / spy_c.asof(px.index[i]) - 1)
            out.append({'entry': day, 'vs_spy': ret - spy_ret})
    return out

def _avg(vals):
    return round(float(np.mean(vals)), 4) if len(vals) else None

def _summary(rows):
    v = [r['vs_spy'] for r in rows]
    return {'trades': len(v), 'avg_vs_spy': _avg(v),
            'total_vs_spy': round(float(np.sum(v)), 4) if v else 0.0}

def paused_signal_check(prices):
    try:
        with open(SIGNALS_FILE) as f:
            entries = json.load(f)
    except (OSError, ValueError):
        return None
    sigs = [e for e in entries if e.get('asset_type') == 'stock' and e.get('reason') == 'buys_paused'
            and e.get('price')]
    if not sigs:
        return None
    first = min(e['time'] for e in sigs)[:10]
    start = (pd.Timestamp(first) - pd.Timedelta(days=420)).strftime('%Y-%m-%d')   # room for the 200-day MA

    def closes(symbol):
        df = yf.download(symbol, start=start, interval='1d', progress=False)
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        return df['Close'].dropna()
    spy_c, vix_c = closes('SPY'), closes('^VIX')
    above = spy_c > spy_c.rolling(200).mean()

    def allowed(day):
        """Would live_rule_eval's filters (daily close: SPY above its 200-day MA, VIX <= 28) allow it?"""
        ts = pd.Timestamp(day)
        try:
            return bool(above.asof(ts)) and float(vix_c.asof(ts)) <= LIVE_VIX_MAX
        except (KeyError, TypeError, ValueError):
            return False

    def week(day):
        return pd.Timestamp(day).strftime('%G-W%V')

    trades   = _replay_signals(sigs, prices, spy_c)                 # = auto_adjust's forward test
    at_close = _replay_signals(sigs, prices, spy_c, entry_at_close=True)
    for tr in trades:
        tr['allowed'] = allowed(tr['entry'])
    rechained = _replay_signals([e for e in sigs if allowed(e['time'][:10])], prices, spy_c)
    signal_days = sorted({e['time'][:10] for e in sigs})
    rand = _random_buys(signal_days, prices, spy_c)
    # Signals logged on days the market was shut (e.g. trader.py ran on Christmas Day 2026 and logged
    # signals at the 24 Dec close). Both replays skip any day with no daily bar, so they never become
    # trades here or in auto_adjust's forward test; this just makes that visible (2026-12-27).
    trading_days = {d.strftime('%Y-%m-%d') for d in spy_c.index}
    closed_days = [d for d in signal_days if pd.Timestamp(d) <= spy_c.index[-1] and d not in trading_days]
    closed_set = set(closed_days)

    by_week, diffs = [], []
    for wk in sorted({week(tr['entry']) for tr in at_close} | {week(r['entry']) for r in rand}):
        m = [tr['vs_spy'] for tr in at_close if week(tr['entry']) == wk]
        r = [x['vs_spy'] for x in rand if week(x['entry']) == wk]
        by_week.append({'week': wk, 'trades': len(m), 'avg_vs_spy': _avg(m), 'random_avg_vs_spy': _avg(r),
                        'signal_days': sum(week(d) == wk for d in signal_days)})
        if m and r:
            diffs.append(float(np.mean(m) - np.mean(r)))
    by_ticker = {}
    for t in sorted({tr['symbol'] for tr in trades}):
        v = [tr['vs_spy'] for tr in trades if tr['symbol'] == t]
        by_ticker[t] = {'trades': len(v), 'avg_vs_spy': _avg(v)}

    m_close = [tr['vs_spy'] for tr in at_close]
    r_all   = [x['vs_spy'] for x in rand]
    extra   = float(np.mean(m_close) - np.mean(r_all)) if m_close and r_all else None
    return {
        'note': 'diagnostic only (2026-12-20); has_edge and the restart rules ignore it. vs_spy figures '
                'are fractions per trade. extra_vs_random compares entries at the close with random '
                'buys of all tickers at the close on the same signal days, like live_rule_test.',
        'first_signal': first, 'last_signal': max(e['time'] for e in sigs)[:10],
        'signals_logged': len(sigs), 'signal_days': len(signal_days),
        'non_trading_days': {
            'days': closed_days,
            'signals': sum(e['time'][:10] in closed_set for e in sigs),
            'trades_from_them': sum(tr['entry'] in closed_set for tr in trades)
                                + sum(tr['entry'] in closed_set for tr in at_close),
            'note': 'signals logged while the market was shut; skipped by every replay (no daily bar)',
        },
        'trades': len(trades), 'closed': sum(tr['closed'] for tr in trades),
        'hit_tp': sum(tr['hit_tp'] for tr in trades),
        'avg_vs_spy': _avg([tr['vs_spy'] for tr in trades]),          # auto_adjust's number
        'avg_vs_spy_at_close': _avg(m_close),
        'random_avg_vs_spy': _avg(r_all),
        'extra_vs_random': round(extra, 4) if extra is not None else None,
        'standard_error_per_trade': (round(float(np.std(m_close, ddof=1) / np.sqrt(len(m_close))), 4)
                                     if len(m_close) > 1 else None),
        'standard_error_by_week': (round(float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))), 4)
                                   if len(diffs) > 1 else None),
        'distinct_entry_days': len({tr['entry'] for tr in trades}),
        'entry_weeks': len({week(tr['entry']) for tr in trades}),
        'allowed_by_live_rule_filters': _summary([tr for tr in trades if tr['allowed']]),
        'not_allowed_by_live_rule_filters': _summary([tr for tr in trades if not tr['allowed']]),
        'rechained_allowed_signals_only': _summary(rechained),
        'by_week': by_week,
        'by_ticker': by_ticker,
    }

def retrain_stocks():
    p("\n" + "="*50)
    p("📈 RETRAINING STOCK MODEL")
    p("="*50)
    start = time.time()

    p("📥 Downloading stock data...")
    all_data = {}
    prices   = {}
    for ticker in STOCK_TICKERS:
        try:
            df = yf.download(ticker, period="15y", interval="1d", progress=False)
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
            df = build_base_features(df)
            df['Target'] = make_exit_label(df, take_profit=0.20, stop_loss=0.12, max_bars=60)
            prices[ticker] = df[['Open', 'High', 'Low', 'Close']].copy()   # before dropna, for live_rule_eval
            df['Ticker'] = ticker
            df.dropna(inplace=True)
            df['Target'] = df['Target'].astype(int)
            buy_rate = df['Target'].mean()
            all_data[ticker] = df
            p(f"  {ticker}: {len(df):,} rows  (TP-first rate: {buy_rate:.1%})")
        except Exception as e:
            p(f"  {ticker}: ERROR — {e}")

    p("📥 Downloading market indicators...")
    market = get_market_indicators_stock()
    p(f"  Market: {len(market):,} rows")

    market_cols = ['VIX','SPY_Return','SPY_Trend','SPY_Return_5d',
                   'QQQ_Return','QQQ_Trend','QQQ_Return_5d']
    for ticker in list(all_data.keys()):
        all_data[ticker] = all_data[ticker].join(market[market_cols], how='inner')
        all_data[ticker].dropna(inplace=True)

    p("📊 Calculating sector momentum...")
    sector_returns = {}
    for sector, tickers in SECTORS.items():
        sector_df = pd.concat([
            all_data[t]['Return'].rename(t)
            for t in tickers if t in all_data
        ], axis=1)
        sector_returns[sector] = sector_df.mean(axis=1)

    for ticker in list(all_data.keys()):
        sector = TICKER_SECTOR[ticker]
        all_data[ticker]['Sector_Momentum']    = sector_returns[sector]
        all_data[ticker]['Sector_Momentum_5d'] = sector_returns[sector].rolling(5).mean()
        all_data[ticker].dropna(inplace=True)

    combined = pd.concat(all_data.values()).sort_index(kind='stable')
    ts = combined.index

    # Time-based evaluation (fixed 2026-10-04) — same reasoning as the crypto model: the old
    # split tested on the last 5 tickers in the list (GOLD/UNH/ISRG/CAT/VRT), not on the future,
    # and those tickers were never trained on. Gap = label lookahead (60 trading days ≈ 90 days).
    LABEL_HORIZON = pd.Timedelta(days=90)
    BUY_CONFIDENCE = 0.60                       # must match trader.py's BUY threshold
    test_cut = ts[int(len(ts) * 0.8)]
    val_cut  = ts[int(len(ts) * 0.7)]
    fit_df   = combined[ts <  val_cut - LABEL_HORIZON]
    val_df   = combined[(ts >= val_cut) & (ts < test_cut - LABEL_HORIZON)]
    test_df  = combined[ts >= test_cut]

    buy_rate = float(combined['Target'].mean())
    fit_rate = float(fit_df['Target'].mean())
    spw = (1 - fit_rate) / fit_rate
    p(f"✅ Combined: {len(combined):,} rows, {len(STOCK_FEATURES)} features")
    p(f"   TP-first rate: {buy_rate:.1%}  →  scale_pos_weight: {spw:.2f}")
    p(f"   Fit: {len(fit_df):,} rows to {val_cut - LABEL_HORIZON:%Y-%m-%d}  |  "
      f"Val: {len(val_df):,}  |  Test: {len(test_df):,} rows from {test_cut:%Y-%m-%d}")

    def make_model(n_estimators, early_stop):
        return xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=spw,
            random_state=42, n_jobs=-1,
            eval_metric='logloss', verbosity=0,
            early_stopping_rounds=50 if early_stop else None,
        )

    p("⚡ Training XGBoost (evaluation model)...")
    model = make_model(500, early_stop=True)
    model.fit(fit_df[STOCK_FEATURES], fit_df['Target'],
              eval_set=[(val_df[STOCK_FEATURES], val_df['Target'])], verbose=False)

    y_test    = test_df['Target']
    proba     = model.predict_proba(test_df[STOCK_FEATURES])[:, 1]
    acc       = accuracy_score(y_test, proba >= 0.5)
    baseline  = 1 - y_test.mean()
    base_rate = y_test.mean()                   # hit rate of buying on a random day
    picks     = y_test[proba >= BUY_CONFIDENCE] # what trader.py would actually buy
    n_picks   = int(len(picks))
    pick_rate = float(picks.mean()) if n_picks else 0.0
    edge      = pick_rate - base_rate
    p(f"✅ Stock accuracy: {acc:.1%}  (always-no baseline: {baseline:.1%}, best iteration: {model.best_iteration})")
    p(f"   Label test (counts every flagged day, fixed stop): {n_picks:,} picks — hit TP {pick_rate:.1%} "
      f"vs random {base_rate:.1%}  →  {edge:+.1%}")

    lr = live_rule_eval(test_df, proba, prices, BUY_CONFIDENCE)
    has_edge = lr['has_edge']
    if lr['trades']:
        p(f"   Live-rule test: {lr['trades']} trades — hit TP {lr['tp_rate']:.1%} (random {lr['random_tp_rate']:.1%}), "
          f"avg {lr['avg_return']:+.1%}/trade, vs SPY {lr['avg_vs_spy']:+.1%} (random buys {lr['random_avg_vs_spy']:+.1%}), "
          f"beat SPY {lr['beat_spy']:.0%}")
    p(f"   Live-rule window {lr['test_from']} to {lr['test_to']}: {lr['flagged_days']:,} flagged days, "
      f"{lr['flagged_after_filters']:,} left after SPY/VIX filters, {lr['eligible_days']:,} eligible days for random buys")
    p(f"   Model's gain over random buys: {lr.get('extra_vs_random', 0):+.1%}/trade "
      f"(±{lr.get('standard_error', 0):.1%})  {'✅ HAS EDGE' if has_edge else '⚠️  NO EDGE'}")

    # Tree-count sweep (diagnostic only, 2026-12-13, weekly review): re-run the same live-rule test
    # with the evaluation model fixed at several sizes, on the same fit data and test window. The
    # early-stopped size has swung 253 -> 82 -> 117 trees in five weeks, and has_edge only flipped
    # when the model came out small. If the gain over random holds at every size, the edge is not
    # an artefact of model size; if it only clears 2 SE at some sizes, it is. has_edge above is
    # NOT changed by this; nothing reads tree_sweep except people.
    tree_sweep = []
    try:
        for n_trees in TREE_SWEEP:
            m_n  = make_model(n_trees, early_stop=False)
            m_n.fit(fit_df[STOCK_FEATURES], fit_df['Target'], verbose=False)
            lr_n = live_rule_eval(test_df, m_n.predict_proba(test_df[STOCK_FEATURES])[:, 1],
                                  prices, BUY_CONFIDENCE)
            row = {'trees': n_trees, 'trades': lr_n['trades'],
                   'flagged_days': lr_n['flagged_days'],
                   'extra_vs_random': round(lr_n.get('extra_vs_random', float('nan')), 4),
                   'standard_error': round(lr_n.get('standard_error', float('nan')), 4),
                   'clears_2se': bool(lr_n['has_edge'])}
            tree_sweep.append(row)
            p(f"   Tree sweep {n_trees:>3} trees: {row['trades']:>3} trades, {row['flagged_days']:,} flagged days, "
              f"gain over random {row['extra_vs_random']:+.1%} (±{row['standard_error']:.1%})"
              f"{'  clears 2 SE' if row['clears_2se'] else ''}")
    except Exception as e:
        p(f"   Tree sweep failed (diagnostic only): {e}")

    # Paused-signal check (diagnostic only, 2026-12-20): the forward test of 'buys_paused' signals on
    # live_rule_test's footing (random buys on the same days, close-based filters, by week/ticker).
    paused_check = None
    try:
        paused_check = paused_signal_check(prices)
        if paused_check:
            pc = paused_check
            def pct(x):
                return 'n/a' if x is None else f"{x:+.1%}"
            p(f"   Paused signals {pc['first_signal']} to {pc['last_signal']}: {pc['signals_logged']} logged on "
              f"{pc['signal_days']} days -> {pc['trades']} trades ({pc['closed']} finished, {pc['hit_tp']} hit TP) "
              f"on {pc['distinct_entry_days']} entry days in {pc['entry_weeks']} weeks")
            nt = pc.get('non_trading_days') or {}
            if nt.get('days'):
                p(f"   Paused signals on market-closed days {', '.join(nt['days'])}: {nt['signals']} signals, "
                  f"{nt['trades_from_them']} trades from them (skipped: no daily bar, so no effect on results)")
            p(f"   Paused signals vs SPY/trade: {pct(pc['avg_vs_spy'])} at logged price, "
              f"{pct(pc['avg_vs_spy_at_close'])} at close; random buys same days {pct(pc['random_avg_vs_spy'])} "
              f"-> model vs random {pct(pc['extra_vs_random'])} "
              f"(±{pc['standard_error_per_trade'] or 0:.1%} per trade, "
              f"±{pc['standard_error_by_week'] or 0:.1%} by week)")
            a, n = pc['allowed_by_live_rule_filters'], pc['not_allowed_by_live_rule_filters']
            p(f"   Paused signals by live-rule filters (close-based SPY>200MA, VIX<=28): allowed {a['trades']} "
              f"trades {pct(a['avg_vs_spy'])}, not allowed {n['trades']} trades {pct(n['avg_vs_spy'])}; "
              f"re-chained allowed-only {pc['rechained_allowed_signals_only']['trades']} trades "
              f"{pct(pc['rechained_allowed_signals_only']['avg_vs_spy'])}")
            for w in pc['by_week']:
                p(f"     {w['week']}: {w['trades']} trades {pct(w['avg_vs_spy'])} vs SPY, "
                  f"random {pct(w['random_avg_vs_spy'])} ({w['signal_days']} signal days)")
    except Exception as e:
        p(f"   Paused-signal check failed (diagnostic only): {e}")

    # Deploy a model refit on all labelled data (all tickers, incl. the recent test period)
    p("⚡ Refitting on all data for deployment...")
    eval_best_iter = int(model.best_iteration)
    model = make_model(eval_best_iter + 1, early_stop=False)
    model.fit(combined[STOCK_FEATURES], combined['Target'], verbose=False)

    joblib.dump(model, '/home/jv/trading_model.joblib')
    with open('/home/jv/features.json', 'w') as f:
        json.dump(STOCK_FEATURES, f)
    with open('/home/jv/model_info.json', 'w') as f:
        json.dump({
            'trained_at':    datetime.now().strftime('%Y-%m-%d %H:%M'),
            'model_type':    'XGBoost',
            'accuracy':      f"{acc:.1%}",
            'baseline_accuracy': f"{baseline:.1%}",
            'pick_hit_rate': f"{pick_rate:.1%}",
            'random_buy_hit_rate': f"{base_rate:.1%}",
            'edge':          f"{edge:+.1%}",
            'has_edge':      has_edge,   # from live_rule_test since 2026-11-08
            'test_picks':    n_picks,
            'label_test_note': 'pick_hit_rate/random_buy_hit_rate/edge/test_picks count every flagged day '
                               'with a fixed stop; they overstate the edge. Use live_rule_test.',
            'live_rule_test': {
                'trades':            lr['trades'],
                'tp_rate':           f"{lr.get('tp_rate', 0):.1%}",
                'random_tp_rate':    f"{lr.get('random_tp_rate', 0):.1%}",
                'avg_return':        f"{lr.get('avg_return', 0):+.1%}",
                'avg_vs_spy':        f"{lr.get('avg_vs_spy', 0):+.1%}",
                'random_avg_vs_spy': f"{lr.get('random_avg_vs_spy', 0):+.1%}",
                'extra_vs_random':   f"{lr.get('extra_vs_random', 0):+.1%}",
                'standard_error':    f"{lr.get('standard_error', 0):.1%}",
                'beat_spy':          f"{lr.get('beat_spy', 0):.0%}",
                'test_from':         lr['test_from'],
                'test_to':           lr['test_to'],
                'flagged_days':      lr['flagged_days'],
                'flagged_after_filters': lr['flagged_after_filters'],
                'eligible_days':     lr['eligible_days'],
                'best_iteration':    eval_best_iter,
                'tree_sweep':        tree_sweep,   # diagnostic only (2026-12-13); has_edge ignores it
                'rule': 'one position per ticker, 12% trailing stop, +20% TP, 60-day max, SPY>200MA, VIX<=28; '
                        'has_edge needs >=50 trades and extra_vs_random >= 2 standard errors',
            },
            'paused_signal_check': paused_check,   # diagnostic only (2026-12-20); nothing decides on it
            'buy_confidence': BUY_CONFIDENCE,
            'evaluation':    f"time split, test from {test_cut:%Y-%m-%d}, 90-day purge gap",
            'features':      len(STOCK_FEATURES),
            'training_rows': len(combined),
            'tickers':       STOCK_TICKERS,
            'target':        'exit-simulation: TP +20% before SL -12% within 60 trading days',
        }, f)

    elapsed = time.time() - start
    p(f"✅ Stock retrain complete in {elapsed:.0f}s")
    return acc

# ============================================================
# CRYPTO MODEL — rebuilt with fixes
# ============================================================
def retrain_crypto():
    p("\n" + "="*50)
    p("🪙 RETRAINING CRYPTO MODEL (hourly)")
    p("="*50)
    start = time.time()

    p("📥 Downloading hourly crypto data...")
    crypto_data = {}
    for symbol, yf_symbol in CRYPTOS.items():
        try:
            df = yf.download(yf_symbol, period="2y", interval="1h", progress=False)
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
            df['SMA_24']      = df['Close'].rolling(24).mean()
            df['SMA_72']      = df['Close'].rolling(72).mean()
            df['SMA_168']     = df['Close'].rolling(168).mean()
            df['EMA_12']      = df['Close'].ewm(span=12).mean()
            df['EMA_26']      = df['Close'].ewm(span=26).mean()
            df['MACD']        = df['EMA_12'] - df['EMA_26']
            df['RSI']         = 100 - (100 / (1 + df['Close'].diff().clip(lower=0).rolling(14).mean() /
                                                  df['Close'].diff().clip(upper=0).abs().rolling(14).mean()))
            df['Return']      = df['Close'].pct_change()
            df['Return_24h']  = df['Close'].pct_change(24)
            df['Return_72h']  = df['Close'].pct_change(72)
            df['Return_168h'] = df['Close'].pct_change(168)
            df['Volatility']  = df['Return'].rolling(24).std()
            bb_mid            = df['Close'].rolling(48).mean()
            bb_std            = df['Close'].rolling(48).std()
            df['BB_upper']    = bb_mid + (2 * bb_std)
            df['BB_lower']    = bb_mid - (2 * bb_std)
            df['BB_position'] = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'])
            df['BB_width']    = (df['BB_upper'] - df['BB_lower']) / bb_mid
            df['Volume_MA']   = df['Volume'].rolling(24).mean()
            df['Vol_Ratio']   = df['Volume'] / df['Volume_MA']
            df['Vol_Spike']   = (df['Vol_Ratio'] > 2.0).astype(int)
            df.index = pd.to_datetime(df.index).tz_convert('UTC')
            # Target: exit-simulation — TP +25% before SL -15% within ~30 days (720h)
            df['Target'] = make_exit_label(df, take_profit=0.25, stop_loss=0.15, max_bars=720)
            df.dropna(inplace=True)
            df['Target'] = df['Target'].astype(int)
            buy_rate = df['Target'].mean()
            crypto_data[symbol] = df
            p(f"  {symbol}: {len(df):,} rows  (TP-first rate: {buy_rate:.1%})")
        except Exception as e:
            p(f"  {symbol}: ERROR — {e}")

    p("📥 Downloading hourly market indicators...")
    vix_d = yf.download('^VIX', period="2y", interval="1d", progress=False)
    vix_d.columns = [col[0] if isinstance(col, tuple) else col for col in vix_d.columns]
    vix_d = vix_d[['Close']].rename(columns={'Close': 'VIX'})
    vix_d.index = pd.to_datetime(vix_d.index).tz_localize('UTC')

    spy_h = yf.download('SPY', period="2y", interval="1h", progress=False)
    spy_h.columns = [col[0] if isinstance(col, tuple) else col for col in spy_h.columns]
    spy_h = spy_h[['Close']].rename(columns={'Close': 'SPY'})
    spy_h.index = pd.to_datetime(spy_h.index).tz_convert('UTC')
    spy_h = spy_h.resample('1h').last().ffill()
    spy_h['SPY_Return']     = spy_h['SPY'].pct_change()
    spy_h['SPY_SMA_24']     = spy_h['SPY'].rolling(24).mean()
    spy_h['SPY_SMA_168']    = spy_h['SPY'].rolling(168).mean()
    spy_h['SPY_Trend']      = (spy_h['SPY_SMA_24'] > spy_h['SPY_SMA_168']).astype(int)
    spy_h['SPY_Return_24h'] = spy_h['SPY'].pct_change(24)

    btc_h = yf.download('BTC-USD', period="2y", interval="1h", progress=False)
    btc_h.columns = [col[0] if isinstance(col, tuple) else col for col in btc_h.columns]
    btc_h = btc_h[['Close']].rename(columns={'Close': 'BTC'})
    btc_h.index = pd.to_datetime(btc_h.index).tz_convert('UTC')
    btc_h['BTC_Return']     = btc_h['BTC'].pct_change()
    btc_h['BTC_SMA_24']     = btc_h['BTC'].rolling(24).mean()
    btc_h['BTC_SMA_168']    = btc_h['BTC'].rolling(168).mean()
    btc_h['BTC_Trend']      = (btc_h['BTC_SMA_24'] > btc_h['BTC_SMA_168']).astype(int)
    btc_h['BTC_Return_24h'] = btc_h['BTC'].pct_change(24)

    spy_cols = spy_h[['SPY_Return','SPY_Trend','SPY_Return_24h']].copy()
    btc_cols = btc_h[['BTC_Return','BTC_Trend','BTC_Return_24h']].copy()
    market_h = spy_cols.join(btc_cols, how='inner')
    vix_hourly = vix_d[['VIX']].reindex(market_h.index, method='ffill')
    market_h['VIX'] = vix_hourly['VIX']
    market_h = market_h.ffill().dropna()
    p(f"  Market: {len(market_h):,} rows")

    market_cols = ['VIX','SPY_Return','SPY_Trend','SPY_Return_24h',
                   'BTC_Return','BTC_Trend','BTC_Return_24h']

    for symbol in list(crypto_data.keys()):
        crypto_data[symbol] = crypto_data[symbol].join(
            market_h[market_cols], how='inner')
        if symbol == 'BTC/USD':
            crypto_data[symbol]['BTC_Return']     = 0.0
            crypto_data[symbol]['BTC_Trend']      = 0.0
            crypto_data[symbol]['BTC_Return_24h'] = 0.0
        crypto_data[symbol].dropna(inplace=True)

    all_returns    = pd.concat([
        crypto_data[s]['Return'].rename(s) for s in crypto_data], axis=1, sort=False)
    crypto_mom     = all_returns.mean(axis=1)
    crypto_mom_24h = crypto_mom.rolling(24).mean()

    for symbol in list(crypto_data.keys()):
        crypto_data[symbol]['Crypto_Momentum']     = crypto_mom
        crypto_data[symbol]['Crypto_Momentum_24h'] = crypto_mom_24h
        crypto_data[symbol].dropna(inplace=True)

    combined = pd.concat(crypto_data.values()).sort_index(kind='stable')
    ts = combined.index

    # Time-based evaluation (fixed 2026-10-04). The old 80/20 split on the coin-by-coin
    # concat tested on DOT+ADA over the whole 2 years, so "accuracy" never measured
    # predicting the future. Now: test on the most recent 20% of time across all coins,
    # with a gap of LABEL_HORIZON hours so no training label peeks into the test period.
    LABEL_HORIZON = pd.Timedelta(hours=720)
    test_cut = ts[int(len(ts) * 0.8)]
    val_cut  = ts[int(len(ts) * 0.6)]
    fit_df   = combined[ts <  val_cut - LABEL_HORIZON]                         # trees learn here
    val_df   = combined[(ts >= val_cut) & (ts < test_cut - LABEL_HORIZON)]     # early stopping
    test_df  = combined[ts >= test_cut]                                        # never seen in training

    buy_rate = combined['Target'].mean()
    fit_rate = fit_df['Target'].mean()
    spw = (1 - fit_rate) / fit_rate
    p(f"✅ Combined: {len(combined):,} rows, {len(CRYPTO_FEATURES)} features")
    p(f"   BUY rate: {buy_rate:.1%}  →  scale_pos_weight: {spw:.2f}")
    p(f"   Fit: {len(fit_df):,} rows to {val_cut - LABEL_HORIZON:%Y-%m-%d}  |  "
      f"Val: {len(val_df):,}  |  Test: {len(test_df):,} rows from {test_cut:%Y-%m-%d}")

    def make_model(n_estimators, early_stop):
        return xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=5,
            learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=spw,                # class balance fix
            random_state=42, n_jobs=-1,
            eval_metric='logloss', verbosity=0,
            early_stopping_rounds=50 if early_stop else None,
        )

    p("⚡ Training XGBoost (evaluation model)...")
    model = make_model(500, early_stop=True)
    model.fit(fit_df[CRYPTO_FEATURES], fit_df['Target'],
              eval_set=[(val_df[CRYPTO_FEATURES], val_df['Target'])], verbose=False)

    y_test     = test_df['Target']
    preds_test = model.predict(test_df[CRYPTO_FEATURES])
    acc        = accuracy_score(y_test, preds_test)
    baseline   = 1 - y_test.mean()                  # accuracy of always saying "don't buy"
    base_rate  = y_test.mean()                      # hit rate of buying at random
    n_buys     = int(preds_test.sum())
    buy_prec   = precision_score(y_test, preds_test, zero_division=0)
    edge       = buy_prec - base_rate
    # Edge = model's BUY calls hit TP more often than random entries, on enough calls to mean something,
    # from a model that actually trained (owner-approved 2026-11-18: the 2026-11-15 "HAS EDGE" came from a
    # model that stopped at best iteration 1, i.e. 2 trees, whose scores barely moved off 0.5)
    CRYPTO_MIN_BEST_ITER = 10
    has_edge   = bool(edge >= 0.03 and n_buys >= 200 and model.best_iteration >= CRYPTO_MIN_BEST_ITER)
    p(f"✅ Crypto accuracy: {acc:.1%}  (always-no baseline: {baseline:.1%}, best iteration: {model.best_iteration})")
    p(f"   BUY precision: {buy_prec:.1%} vs random {base_rate:.1%}  →  edge {edge:+.1%} "
      f"on {n_buys:,} BUY calls  {'✅ HAS EDGE' if has_edge else '⚠️  NO EDGE'}")

    if edge >= 0.03 and n_buys >= 200 and not has_edge:
        p(f"   (edge bar met, but best iteration {model.best_iteration} < {CRYPTO_MIN_BEST_ITER}: "
          f"model barely trained, so NO EDGE)")

    # Diagnostics (2026-11-15). Apart from best iteration (above), they do not change has_edge. The 2026-11-15 retrain flipped to
    # HAS EDGE from a model that stopped after 2 trees: its probabilities barely moved off 0.5, it called
    # BUY on ~65% of test hours, and every coin read 50.7% live. Hourly calls overlap a 720h label, and
    # the coins move together, so the real number of independent outcomes is tiny.
    eval_best_iter = int(model.best_iteration)
    proba_test     = model.predict_proba(test_df[CRYPTO_FEATURES])[:, 1]
    proba_spread   = float(np.percentile(proba_test, 90) - np.percentile(proba_test, 10))
    buy_share      = n_buys / max(len(test_df), 1)
    test_hours     = (test_df.index.max() - test_df.index.min()).total_seconds() / 3600
    horizon_hours  = LABEL_HORIZON.total_seconds() / 3600
    indep_windows  = int(test_hours / horizon_hours * len(crypto_data))
    caveats = []
    if eval_best_iter < 10:
        caveats.append(f'model stopped after {eval_best_iter + 1} trees (barely trained)')
    if proba_spread < 0.05:
        caveats.append(f'scores barely vary (10th-90th percentile spread {proba_spread:.3f})')
    if buy_share > 0.5:
        caveats.append(f'calls BUY on {buy_share:.0%} of test hours (not selective)')
    caveats.append(f'~{indep_windows} non-overlapping 720h windows across all coins, '
                   f'fewer in practice as coins move together')
    p(f"   Crypto edge caveats: {'; '.join(caveats)}")

    # Deploy a model refit on all labelled data (incl. the recent test period) with the
    # tree count found above, so live predictions reflect the latest regime.
    p("⚡ Refitting on all data for deployment...")
    model = make_model(eval_best_iter + 1, early_stop=False)
    model.fit(combined[CRYPTO_FEATURES], combined['Target'], verbose=False)

    joblib.dump(model, '/home/jv/crypto_model.joblib')
    with open('/home/jv/crypto_features.json', 'w') as f:
        json.dump(CRYPTO_FEATURES, f)
    with open('/home/jv/crypto_model_info.json', 'w') as f:
        json.dump({
            'trained_at':    datetime.now().strftime('%Y-%m-%d %H:%M'),
            'model_type':    'XGBoost hourly',
            'accuracy':      f"{acc:.1%}",
            'baseline_accuracy': f"{baseline:.1%}",
            'buy_precision': f"{buy_prec:.1%}",
            'random_buy_hit_rate': f"{base_rate:.1%}",
            'edge':          f"{edge:+.1%}",
            'has_edge':      has_edge,
            'test_buy_calls': n_buys,
            'best_iteration': eval_best_iter,
            'proba_spread_10_90': round(proba_spread, 4),
            'buy_call_share': f"{buy_share:.0%}",
            'independent_windows_approx': indep_windows,
            'edge_caveats':  caveats,
            'evaluation':    f"time split, test from {test_cut:%Y-%m-%d}, 720h purge gap",
            'features':      len(CRYPTO_FEATURES),
            'training_rows': len(combined),
            'coins':         list(CRYPTOS.keys()),
            'interval':      '1h',
            'target':        'exit-simulation: TP +25% before SL -15% within 720h',
            'buy_rate':      f"{buy_rate:.1%}",
        }, f)

    elapsed = time.time() - start
    p(f"✅ Crypto retrain complete in {elapsed:.0f}s")
    return acc

# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    p(f"\n🤖 Auto Retrain — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    total_start = time.time()

    stock_acc  = retrain_stocks()
    crypto_acc = retrain_crypto()

    # Restart dashboard to load new models
    os.system('sudo systemctl restart dashboard')

    total = time.time() - total_start
    p(f"\n{'='*50}")
    p(f"✅ RETRAIN COMPLETE in {total:.0f}s")
    p(f"   Stock model:  {stock_acc:.1%}")
    p(f"   Crypto model: {crypto_acc:.1%}")
    p(f"{'='*50}\n")

