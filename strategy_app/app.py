"""Strategy Lab: pick a strategy and a US equity, pull bars from Alpaca, backtest,
replay bar by bar, and run it live against an Alpaca PAPER account.

Run:  streamlit run strategy_app/app.py
"""
from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import combine as cb                                      # noqa: E402
import data as alp                                        # noqa: E402
import live as live_rules                                 # noqa: E402
import profiles                                           # noqa: E402
import store                                              # noqa: E402
import settings as app_settings                           # noqa: E402
from charts import build_figure                           # noqa: E402
from engine import Settings, backtest                     # noqa: E402
from strategies import REGISTRY, Signals                  # noqa: E402

ss = st.session_state
ss.setdefault("live", {"running": False, "last_bar": None, "last_target": None, "desired": None,
                       "log": [], "key": None, "stop_order_id": None})
LIVE_ON = ss.live["running"]
st.set_page_config(page_title="▶ LIVE ON · Strategy Lab" if LIVE_ON else "Strategy Lab",      # browser tab
                   page_icon="🟢" if LIVE_ON else "📈", layout="wide")
st.markdown("""<style>
.st-key-live_start_btn button:disabled {background:#9e9e9e !important; border-color:#9e9e9e !important;
    color:#eeeeee !important; opacity:1 !important; cursor:not-allowed;}
.st-key-live_start_btn button:not(:disabled) {background:#2e7d32 !important; border-color:#2e7d32 !important;
    color:#ffffff !important;}
.st-key-live_stop_btn button:not(:disabled) {background:#d32f2f !important; border-color:#d32f2f !important;
    color:#ffffff !important; font-weight:700;}
.st-key-live_stop_btn button:not(:disabled):hover {background:#b71c1c !important; border-color:#b71c1c !important;}
.live-banner {padding:.7rem 1rem; border-radius:.5rem; color:#fff; font-size:1.1rem; margin-bottom:.5rem;}
.live-banner b {font-size:1.25rem;}
</style>""", unsafe_allow_html=True)

DIRECTIONS = {"long": "Long only", "short": "Short only", "both": "Long & short"}
STOPS = {"none": "None", "strategy": "Strategy's own stop level", "atr": "Fixed ATR stop",
         "atr_trailing": "Trailing ATR stop", "percent": "Fixed % stop"}
TARGETS = {"none": "None", "percent": "Fixed % target", "atr": "ATR-multiple target", "strategy": "Strategy's own target"}


# =========================================================================== helpers
def synthetic_bars(tf: str, start: date, end: date, seed: int = 7) -> pd.DataFrame:
    """Random-walk OHLC so the app can be tried without Alpaca keys."""
    if alp.is_intraday(tf):
        mins = int(alp.bar_duration(tf).total_seconds() // 60)
        days = pd.bdate_range(start, end)
        stamps = [d + pd.Timedelta(minutes=9 * 60 + 30 + k) for d in days for k in range(0, 390, mins)]
        idx = pd.DatetimeIndex(stamps).tz_localize(alp.NY)
    else:
        idx = (pd.date_range(start, end, freq="W-MON") if tf == "1 Week" else pd.bdate_range(start, end)).tz_localize(alp.NY)
    rng = np.random.default_rng(seed)
    scale = np.sqrt(alp.bar_duration(tf).total_seconds() / 23400) if alp.is_intraday(tf) else (2.2 if tf == "1 Week" else 1.0)
    rets = rng.normal(0.0004 * scale ** 2, 0.012 * scale, len(idx))
    rets += 0.004 * scale * np.sin(np.arange(len(idx)) / 60)          # some trends to trade
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002 * scale, len(idx)))
    wig = np.abs(rng.normal(0, 0.006 * scale, len(idx))) * close
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + wig,
                         "low": np.minimum(open_, close) - wig, "close": close,
                         "volume": rng.integers(1e5, 1e6, len(idx)).astype(float)}, index=idx)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=32)
def cached_bars(_client, symbol, tf, start, end, feed, regular_hours):
    return store.get_bars(_client, symbol, tf, start, end, feed, regular_hours)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_signals(strategy_name: str, params_items: tuple, df: pd.DataFrame, version: str, _strategy) -> Signals:
    return _strategy.run(df, **dict(params_items))


def slice_signals(sig: Signals, n: int) -> Signals:
    """Signals for the first n bars (valid because every strategy is causal: see tests/test_core.py)."""
    cut = lambda s: None if s is None else s.iloc[:n]
    return Signals(entry=cut(sig.entry), exit=cut(sig.exit), short_entry=cut(sig.short_entry),
                   short_exit=cut(sig.short_exit), entry_stop=cut(sig.entry_stop),
                   short_entry_stop=cut(sig.short_entry_stop), long_stop=cut(sig.long_stop),
                   short_stop=cut(sig.short_stop), long_target=cut(sig.long_target), short_target=cut(sig.short_target),
                   overlays={k: v.iloc[:n] for k, v in sig.overlays.items()},
                   panels={p: {k: v.iloc[:n] for k, v in d.items()} for p, d in sig.panels.items()},
                   levels=sig.levels)


def friendly_error(e: Exception) -> str:
    text = str(e)
    if "401" in text or "unauthorized" in text.lower():
        return "Alpaca rejected the keys (401). Check the key ID and secret; paper-account keys are expected."
    if "403" in text or "subscription" in text.lower():
        return f"Alpaca refused the request for your data plan (try the IEX feed): {text[:200]}"
    if "422" in text or "invalid symbol" in text.lower():
        return f"Alpaca rejected the request (bad symbol or parameters): {text[:200]}"
    return text[:300]


def keys_ok() -> bool:
    return bool(ss.get("api_key")) and bool(ss.get("api_secret"))


def pkey(strategy, pname):
    return f"p::{strategy.name}::{pname}"


def apply_preset(strategy):
    name = ss.get(f"preset::{strategy.name}")
    for k, v in strategy.presets.get(name, {}).items():
        ss[pkey(strategy, k)] = v


def param_widgets(strategy, container) -> dict:
    vals = {}
    for p in strategy.params:
        key = pkey(strategy, p.name)
        label = p.label or p.name
        h = p.help or None
        if p.kind == "choice":
            prof.prep(key, p.default, choices=p.choices)
            vals[p.name] = container.selectbox(label, p.choices, key=key, help=h)
        elif p.kind == "bool":
            prof.prep(key, p.default)
            vals[p.name] = container.checkbox(label, key=key, help=h)
        elif p.kind == "int":
            prof.prep(key, int(p.default), low=int(p.min), high=int(p.max))
            vals[p.name] = int(container.number_input(label, min_value=int(p.min), max_value=int(p.max),
                                                      step=int(p.step or 1), key=key, help=h))
        else:
            step = float(p.step or 0.1)
            fmt = "%.6f" if step < 1e-3 else ("%.3f" if step < 0.01 else None)
            prof.prep(key, float(p.default), low=float(p.min), high=float(p.max))
            ss[key] = float(ss[key])                        # presets may hold ints for float inputs
            vals[p.name] = float(container.number_input(label, min_value=float(p.min), max_value=float(p.max),
                                                        step=step, key=key, help=h, format=fmt))
    return vals


def describe_exits(ex: dict) -> str:
    if not ex:
        return "The strategy's own exit signals only (no extra stop, target or time limit)."
    parts = []
    stop = ex.get("stop")
    if stop == "percent":
        parts.append(f"{ex.get('stop_pct')}% stop")
    elif stop in ("atr", "atr_trailing"):
        parts.append(f"{ex.get('stop_atr_mult', 2.0)}×ATR({ex.get('stop_atr_len', 14)}) "
                     f"{'trailing ' if stop == 'atr_trailing' else ''}stop")
    elif stop == "strategy":
        parts.append("the strategy's own stop level")
    if ex.get("target") == "percent":
        parts.append(f"{ex.get('target_pct')}% target")
    elif ex.get("target") == "atr":
        parts.append(f"{ex.get('target_atr_mult')}×ATR target")
    if ex.get("max_bars"):
        parts.append(f"exit after {ex['max_bars']} bar(s){' at the close' if ex.get('time_exit_at_close') else ''}")
    if ex.get("sizing") == "risk_percent":
        parts.append(f"size to risk {ex.get('risk_percent', 1.0)}% of equity")
    elif ex.get("percent_equity"):
        parts.append(f"{ex['percent_equity']:g}% of equity per trade")
    return "Exit signals plus " + ", ".join(parts) + "."


def fmt_metric(k, v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if k.endswith("$") or k == "Final equity":
        return f"${v:,.0f}"
    if k.endswith("%"):
        return f"{v:,.2f}%"
    if k == "Trades":
        return f"{int(v)}"
    if np.isinf(v):
        return "∞"
    return f"{v:,.2f}"


METRIC_HELP = {
    "Final equity": "Account value at the last bar, including any open position at the last close.",
    "Total return %": "Final equity / starting equity − 1.",
    "CAGR %": "Compound annual growth rate over the backtest period (shown for periods of 30+ days).",
    "Buy & hold %": "Return from simply holding the stock from the end of the warmup to the last bar.",
    "Max drawdown %": "Largest peak-to-trough fall of the equity curve.",
    "Sharpe": "Annualised mean / standard deviation of daily equity returns (risk-free rate 0).",
    "Sortino": "Like Sharpe but only penalises downside volatility.",
    "Avg day %": "Average change in the account per trading day, including days without trades.",
    "Positive days %": "Share of all trading days on which the account rose.",
    "Negative days %": "Share of all trading days on which the account fell. The rest had no change (no trades).",
    "Trades": "Completed round trips (an open position at the end is not counted).",
    "Win rate %": "Share of completed trades with a profit after costs.",
    "Profit factor": "Gross profit / gross loss of completed trades.",
    "Avg win $": "Average profit of winning trades.",
    "Avg loss $": "Average loss of losing trades.",
    "Avg bars held": "Average number of bars between entry and exit.",
    "Long / short trades": "Number of long and short round trips.",
    "Open position": "Side of the position still open at the last bar, if any.",
}


def show_metrics(m: dict):
    items = list(m.items())
    for chunk in range(0, len(items), 7):
        cols = st.columns(7)
        for col, (k, v) in zip(cols, items[chunk:chunk + 7]):
            col.metric(k, fmt_metric(k, v), help=METRIC_HELP.get(k))


def run_strategy(df, strategy, params, settings, sig=None):
    sig = sig if sig is not None else cached_signals(strategy.name, tuple(sorted(params.items())), df,
                                                          strategy.version(params), strategy)
    s = replace(settings, warmup=strategy.warmup(params))
    return sig, backtest(df, sig, s)


# =========================================================================== sidebar
def load_settings_into_session(force: bool = False):
    """Fill the connection and default widgets from strategy_app/settings.toml."""
    when = profiles.stamp(app_settings.PATH)
    cfg = app_settings.load()
    if not force and "api_key" in ss and ss.get("toml_stamp") != when:      # the file was edited while the app is running
        if not cfg["error"]:
            old = ss.get("toml_alpaca", {})
            for name, key in (("api_key", "api_key"), ("secret_key", "api_secret"), ("feed", "feed")):
                new = cfg["alpaca"][name]
                if new and new != old.get(name) and (name != "feed" or new in ("iex", "sip")):
                    ss[key] = new
            ss["settings_msg"] = f"Picked up the changes in {app_settings.PATH.name}."
    ss["toml_stamp"] = when
    if not cfg["error"]:
        ss["toml_alpaca"] = dict(cfg["alpaca"])
    ss["settings_error"] = cfg["error"]
    if force or "api_key" not in ss:
        ss["api_key"] = cfg["alpaca"]["api_key"]
        ss["api_secret"] = cfg["alpaca"]["secret_key"]
        ss["feed"] = cfg["alpaca"]["feed"] if cfg["alpaca"]["feed"] in ("iex", "sip") else "iex"
        if not force:                                        # each strategy remembers its own symbol and timeframe
            ss["symbol"] = cfg["defaults"]["symbol"].upper() or "SPY"
            ss["tf"] = cfg["defaults"]["timeframe"] if cfg["defaults"]["timeframe"] in alp.TIMEFRAMES else "1 Day"
        ss["source"] = "Alpaca" if ss["api_key"] and ss["api_secret"] else "Demo (synthetic)"
        if force:
            ss["settings_msg"] = f"Reloaded {app_settings.PATH.name}."


def save_session_to_settings():
    path = app_settings.save(ss.get("api_key", ""), ss.get("api_secret", ""), ss.get("feed", "iex"),
                             ss.get("symbol", "SPY"), ss.get("tf", "1 Day"))
    ss["toml_stamp"] = profiles.stamp(path)
    ss["settings_msg"] = f"Saved to {path}."


app_settings.ensure_file()
load_settings_into_session()

MARKET_KEYS = ["symbol", "tf", "source", "feed", "rth", "end"] + [f"start::{t}" for t in alp.TIMEFRAMES]
picks = profiles.Profile(ss, "picks")                        # which strategy is open
prof = profiles.Profile(ss, "strategy", carry=MARKET_KEYS)   # that strategy's own settings
picks.open("_last_used")

with st.sidebar:
    st.title("📈 Strategy Lab")
    # The strategy is chosen first, because its saved settings fill in everything else. The boxes keep the order on screen.
    top_box = st.container()

    st.subheader("Strategy")
    categories = sorted({s.category for s in REGISTRY.values()})
    picks.prep("category", "Supertrend", choices=categories)
    cat = st.selectbox("Category", categories, key="category",
                       help="Strategies are grouped by family. Every one is a port of one or more scripts in this repo.")
    names = sorted(n for n, s in REGISTRY.items() if s.category == cat)
    picks.prep(f"strategy::{cat}", names[0], choices=names)
    strat_name = st.selectbox("Strategy", names, key=f"strategy::{cat}", help="Pick a strategy in this family.")
    strategy = first = REGISTRY[strat_name]
    first_box = st.container()

    picks.prep("combine", False)
    use_combo = st.checkbox("➕ Combine with a second strategy", key="combine",
                            help="Trade only when both strategies give the same signal.")
    if use_combo:
        st.subheader("Second strategy")
        picks.prep("category2", "RSI & oscillators", choices=categories)
        cat2 = st.selectbox("Second category", categories, key="category2",
                            help="Family of the second strategy.")
        names2 = sorted(n for n, s in REGISTRY.items() if s.category == cat2 and n != first.name)
        if not names2:
            st.warning("The only strategy in this family is already your first one. Pick another family.")
            use_combo = False
    if use_combo:
        picks.prep(f"strategy2::{cat2}::{first.name}", names2[0], choices=names2)
        second = REGISTRY[st.selectbox("Second strategy", names2, key=f"strategy2::{cat2}::{first.name}",
                                       help="The strategy that must agree with the first one.")]
    picks.flush()
    if use_combo:                       # a new pair starts from each strategy's own saved inputs
        prof.flush()
        own = [(s, profiles.read(profiles.path_for(s.name))) for s in (first, second)]
        prof.open(f"{first.name} + {second.name}",
                  {k: v for s, saved in own for k, v in saved.items()
                   if k.startswith(f"p::{s.name}::") or k == f"preset::{s.name}"})
    else:
        prof.open(first.name)

with top_box:
    with st.expander("Alpaca connection", expanded=not keys_ok()):
        st.text_input("API key ID", key="api_key", type="password",
                      help="Your Alpaca API key ID (Paper Trading > API Keys on alpaca.markets). Loaded from "
                           "strategy_app/settings.toml, or the ALPACA_API_KEY environment variable.")
        st.text_input("Secret key", key="api_secret", type="password",
                      help="The secret that goes with the key ID. Loaded from strategy_app/settings.toml, or the "
                           "ALPACA_SECRET_KEY environment variable.")
        prof.prep("feed", "iex", choices=["iex", "sip"])
        st.selectbox("Data feed", ["iex", "sip"], key="feed",
                     help="IEX: free, real-time, but only trades on the IEX exchange (lower volume). SIP: all US "
                          "exchanges; the most recent 15 minutes need a paid data plan.")
        b1, b2 = st.columns(2)
        b1.button("💾 Save to settings", on_click=save_session_to_settings, width="stretch",
                  help="Write the keys, feed, symbol and timeframe shown here to strategy_app/settings.toml "
                       "(git-ignored, stays on this computer).")
        b2.button("⟳ Reload settings", on_click=load_settings_into_session, kwargs={"force": True}, width="stretch",
                  help="Re-read the keys and feed from strategy_app/settings.toml after you edit it in a "
                       "text editor.")
        if ss.get("settings_error"):
            st.error(ss["settings_error"])
        if ss.get("settings_msg"):
            st.success(ss.pop("settings_msg"))
        st.caption(f"Settings file: `{app_settings.PATH}`. Trading always uses the **paper** endpoint.")

    prof.prep("source", "Demo (synthetic)", choices=["Alpaca", "Demo (synthetic)"])
    source = st.radio("Data source", ["Alpaca", "Demo (synthetic)"], horizontal=True, key="source",
                      help="Alpaca downloads real bars. Demo generates a random price series so you can try the app "
                           "without keys.")

    st.subheader("Market")
    prof.prep("symbol", "SPY")
    symbol = st.text_input("Symbol", key="symbol",
                           help="Any US stock or ETF ticker Alpaca supports, e.g. AAPL, MSFT, QQQ.").strip().upper()
    prof.prep("tf", "1 Day", choices=list(alp.TIMEFRAMES))
    tf = st.selectbox("Timeframe", list(alp.TIMEFRAMES), key="tf",
                      help="Bar size. Signals are evaluated when each bar closes.")
    intraday = alp.is_intraday(tf)
    default_days = {"1 Min": 10, "5 Min": 60, "15 Min": 120, "30 Min": 240, "1 Hour": 365,
                    "4 Hour": 730, "1 Day": 365 * 5, "1 Week": 365 * 10}[tf]
    prof.prep(f"start::{tf}", date.today() - timedelta(days=default_days), low=date(1990, 1, 1),
              high=date.today(), auto=True)
    prof.prep("end", date.today(), low=date(1990, 1, 1), high=date.today(), auto=True)
    prof.prep("rth", True)
    c1, c2 = st.columns(2)
    start_d = c1.date_input("From", min_value=date(1990, 1, 1), max_value=date.today(), key=f"start::{tf}",
                            help="First day of history to download. Include enough extra history for the warmup.")
    end_d = c2.date_input("To", min_value=date(1990, 1, 1), max_value=date.today(), key="end",
                          help="Last day of history to download.")
    regular = st.checkbox("Regular hours only (9:30–16:00 ET)", disabled=not intraday, key="rth",
                          help="Drop pre-market and after-hours bars. Intraday timeframes only.")

with first_box:
    st.caption(strategy.description)
    st.caption(f"Ported from: `{strategy.source}`")
    if strategy.intraday_only and not intraday:
        st.warning("This strategy works on intraday bars only. Pick a minute or hour timeframe.")
    if strategy.presets:
        prof.prep(f"preset::{strategy.name}", "(custom)", choices=["(custom)"] + list(strategy.presets))
        st.selectbox("Preset", ["(custom)"] + list(strategy.presets), key=f"preset::{strategy.name}",
                     on_change=apply_preset, args=(strategy,),
                     help="Parameter sets taken from the original scripts. Choosing one fills in the inputs below.")
    raw_params = param_widgets(strategy, st)

with st.sidebar:
    if use_combo:
        st.caption(second.description)
        if second.intraday_only and not intraday:
            st.warning("The second strategy works on intraday bars only. Pick a minute or hour timeframe.")
        if second.presets:
            prof.prep(f"preset::{second.name}", "(custom)", choices=["(custom)"] + list(second.presets))
            st.selectbox("Second preset", ["(custom)"] + list(second.presets), key=f"preset::{second.name}",
                         on_change=apply_preset, args=(second,),
                         help="Ready-made inputs for the second strategy. Choosing one fills in the inputs below.")
        params2 = param_widgets(second, st)
        st.subheader("How they combine")
        prof.prep("combo_mode", cb.MODES[0], choices=cb.MODES)
        mode = st.selectbox("They agree when", cb.MODES, key="combo_mode",
                            help="Same signal close together: both give a buy (or both a short) within a few bars, and "
                                 "neither has exited since. Both in the same position: each strategy, run alone with its "
                                 "own stops, would be holding the same side, however long ago it got in.")
        prof.prep("combo_window", 5, low=0, high=100)
        window = st.number_input("Bars apart at most", 0, 100, step=1, key="combo_window", disabled=mode != cb.SIGNALS,
                                 help="How far apart the two signals may be. 0 means on the same bar, which is rare.")
        prof.prep("combo_exit", cb.EXITS[0], choices=cb.EXITS)
        exit_when = st.selectbox("Get out", cb.EXITS, key="combo_exit",
                                 help="Which exit signal closes the trade. A signal to trade the other way counts as an "
                                      "exit. With 'both' in signal mode, the two exits must also be close together.")
        prof.prep("combo_stops", cb.STOPS_FROM[0], choices=cb.STOPS_FROM)
        stops_from = st.selectbox("Stops, targets and sizing from", cb.STOPS_FROM, key="combo_stops",
                                  help="Whose own exit rules also protect the trade. Used when 'Use the strategy's exit "
                                       "rules' is on.")
        strategy = cb.Combined(first, second)
        strat_name = strategy.name
        raw_params = {"a": raw_params, "b": params2, "mode": mode, "window": int(window), "exit_when": exit_when,
                      "stops_from": stops_from}
    params = strategy.resolve(raw_params, symbol)
    live_params = strategy.resolve(raw_params, symbol, live=True)
    if strategy.status(params, symbol):
        st.caption(strategy.status(params, symbol))

    st.subheader("Trading")
    dirs = list(DIRECTIONS)
    prof.prep(f"dir::{strategy.name}", strategy.default_direction, choices=dirs)
    direction = st.selectbox("Direction", dirs,
                             format_func=DIRECTIONS.get, key=f"dir::{strategy.name}",
                             help=("Long only: buy and sell. Short only: sell short and buy to cover. Long & short: "
                                   "reverse between the two. " +
                                   ("This strategy has its own short rules." if strategy.native_short else
                                    "This strategy has no short rules of its own, so a short is opened on its exit "
                                    "signal and covered on its entry signal.")))
    prof.prep(f"sx::{strategy.name}", True)
    use_strat_exits = st.checkbox("Use the strategy's exit rules", key=f"sx::{strategy.name}",
                                  help="On: use the stops / targets / time exits from the original script. "
                                       "Off: set your own under Risk & exits.")
    strat_exits = strategy.exits(params)
    if use_strat_exits:
        st.caption(describe_exits(strat_exits))

    with st.expander("Risk & exits", expanded=not use_strat_exits):
        prof.prep("risk::start_equity", 100_000.0, low=1000.0, high=1e9)
        start_equity = st.number_input("Starting equity $", 1000.0, 1e9, step=1000.0, key="risk::start_equity",
                                       help="Simulated account size at the first bar.")
        prof.prep("risk::sizing", "percent_equity", choices=["percent_equity", "risk_percent"])
        sizing = st.selectbox("Position sizing", ["percent_equity", "risk_percent"], key="risk::sizing",
                              format_func=lambda s: {"percent_equity": "% of equity", "risk_percent": "% risk to stop"}[s],
                              disabled=use_strat_exits and "sizing" in strat_exits,
                              help="% of equity: put a fixed share of the account into each trade. % risk to stop: "
                                   "size so that hitting the stop loses that % of equity (needs a stop).")
        prof.prep("risk::pct", 100, low=1, high=100)
        pct = st.slider("% of equity per trade", 1, 100, key="risk::pct", disabled=sizing != "percent_equity",
                        help="Share of equity used per trade. Never more than the cash available (no leverage).")
        prof.prep("risk::risk", 1.0, low=0.1, high=10.0)
        risk = st.number_input("% of equity risked", 0.1, 10.0, step=0.1, key="risk::risk", disabled=sizing != "risk_percent",
                               help="Loss, as % of equity, if the stop is hit.")
        prof.prep("risk::stop", "none", choices=list(STOPS))
        stop = st.selectbox("Stop loss", list(STOPS), key="risk::stop", format_func=STOPS.get, disabled=use_strat_exits,
                            help="Protective stop. A bar that gaps through the stop fills at its open. 'Strategy's own "
                                 "stop level' uses levels the strategy publishes (e.g. opening-range low, Supertrend line).")
        prof.prep("risk::stop_mult", 2.0, low=0.1, high=20.0)
        stop_mult = st.number_input("Stop ATR multiple", 0.1, 20.0, step=0.1, key="risk::stop_mult", disabled=use_strat_exits,
                                    help="Stop distance in ATRs from the fill price (ATR stops).")
        prof.prep("risk::stop_len", 14, low=2, high=200)
        stop_len = st.number_input("Stop ATR length", 2, 200, step=1, key="risk::stop_len", disabled=use_strat_exits,
                                   help="ATR lookback for ATR stops and targets.")
        prof.prep("risk::stop_pct", 2.0, low=0.01, high=50.0)
        stop_pct = st.number_input("Stop %", 0.01, 50.0, step=0.05, key="risk::stop_pct", disabled=use_strat_exits,
                                   help="Stop distance as % of the fill price (Fixed % stop).")
        prof.prep("risk::target", "none", choices=list(TARGETS))
        target = st.selectbox("Profit target", list(TARGETS), key="risk::target", format_func=TARGETS.get, disabled=use_strat_exits,
                              help="Take-profit level. If a bar touches both stop and target, the stop is assumed first.")
        prof.prep("risk::target_pct", 4.0, low=0.01, high=100.0)
        target_pct = st.number_input("Target %", 0.01, 100.0, step=0.05, key="risk::target_pct", disabled=use_strat_exits,
                                     help="Target distance as % of the fill price.")
        prof.prep("risk::target_mult", 4.0, low=0.1, high=50.0)
        target_mult = st.number_input("Target ATR multiple", 0.1, 50.0, step=0.1, key="risk::target_mult", disabled=use_strat_exits,
                                      help="Target distance in ATRs from the fill price.")
        prof.prep("risk::max_bars", 0, low=0, high=10000)
        max_bars = st.number_input("Time exit after N bars (0 = off)", 0, 10000, step=1, key="risk::max_bars", disabled=use_strat_exits,
                                   help="Close any trade after this many bars, at the next open.")
        prof.prep("risk::slippage", 1.0, low=0.0, high=100.0)
        slippage = st.number_input("Slippage (bps per side)", 0.0, 100.0, step=0.5, key="risk::slippage",
                                   help="Price penalty on every fill, in basis points (1 bp = 0.01%).")
        prof.prep("risk::commission", 0.0, low=0.0, high=1.0)
        commission = st.number_input("Commission $/share", 0.0, 1.0, step=0.001, key="risk::commission", format="%.3f",
                                     help="Per-share commission on each fill. Alpaca charges none for stocks.")
        prof.prep("risk::fractional", False)
        fractional = st.checkbox("Fractional shares", key="risk::fractional",
                                 help="Allow fractional share quantities in the backtest.")
        prof.prep("risk::eod_flat", False)
        eod_flat = st.checkbox("Flat at end of each day (intraday)", key="risk::eod_flat", disabled=not intraday,
                               help="Close any position at the last bar of each session; no overnight holding.")

    prof.flush()
    @st.fragment(run_every=2.0)
    def watch_files():
        """Every 2 seconds: if a settings file was edited, refresh the page with the new values."""
        edited = prof.changed_on_disk() or profiles.stamp(app_settings.PATH) != ss.get("toml_stamp")
        if edited and time.time() - ss.get("watch_at", 0) > 1.5:      # never refresh in a tight loop
            ss["watch_at"] = time.time()
            st.rerun(scope="app")

    watch_files()
    st.caption(f"💾 Saved automatically in `strategy_settings/{profiles.path_for(strategy.name).name}`")
    st.button("↺ Reset this strategy's settings", on_click=prof.reset, width="stretch",
              help="Go back to the defaults for this strategy. Symbol, timeframe and dates stay as they are.")
    if prof.problem:
        st.warning(prof.problem)
    if profiles.last_error:
        st.warning(profiles.last_error)
        profiles.last_error = ""

settings = Settings(start_equity=start_equity, direction=direction, sizing=sizing, percent_equity=float(pct),
                    risk_percent=risk, stop=stop, stop_atr_mult=stop_mult, stop_atr_len=int(stop_len),
                    stop_pct=stop_pct, target=target, target_pct=target_pct, target_atr_mult=target_mult,
                    max_bars=int(max_bars), slippage_bps=slippage, commission_per_share=commission,
                    fractional=fractional, eod_flat=eod_flat and intraday)
if use_strat_exits:
    base_exit = dict(stop="none", target="none", max_bars=0, time_exit_at_close=False)
    settings = replace(settings, **{**base_exit, **strat_exits})


# =========================================================================== data
def load_data() -> pd.DataFrame | None:
    if source == "Demo (synthetic)":
        return synthetic_bars(tf, start_d, end_d)
    if not keys_ok():
        st.info("Enter your Alpaca API key and secret in the sidebar (or switch the data source to Demo).")
        return None
    start_dt = datetime.combine(start_d, dtime.min, tzinfo=timezone.utc)
    # Round "now" down to 10 minutes so reruns hit the cache; SIP on a free plan must lag 15 min.
    now = datetime.now(timezone.utc) - timedelta(minutes=16 if ss.feed == "sip" else 0)
    now = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0)
    end_dt = min(datetime.combine(end_d, dtime.max, tzinfo=timezone.utc), now)
    try:
        with st.spinner(f"Downloading {symbol} {tf} bars from Alpaca…"):
            client = alp.data_client(ss.api_key, ss.api_secret)
            return cached_bars(client, symbol, tf, start_dt, end_dt, ss.feed, regular)
    except Exception as e:                                   # bad key, bad symbol, plan limits...
        st.error(f"Alpaca request failed: {friendly_error(e)}")
        return None


# --------------------------------------------------------------------------- model training (runs in the background)
@st.cache_resource
def train_job() -> dict:
    """Shared by every page, so a refresh does not lose a running training."""
    return {"proc": None, "log": None, "symbols": []}


def training() -> bool:
    proc = train_job()["proc"]
    return proc is not None and proc.poll() is None


def start_training(symbols: list[str]):
    job = train_job()
    if training():
        return
    job["log"] = Path(tempfile.gettempdir()) / "strategy_lab_lstm_training.log"
    env = {**os.environ, "LSTM_API_KEY": ss.api_key, "LSTM_SECRET_KEY": ss.api_secret, "PYTHONIOENCODING": "utf-8"}
    script = Path(__file__).resolve().parent / "train_lstm.py"
    with open(job["log"], "w", encoding="utf-8") as f:
        job["proc"] = subprocess.Popen([sys.executable, str(script), *symbols], stdout=f, stderr=subprocess.STDOUT, env=env)
    job["symbols"] = symbols


live_banner_box = st.container()
tab_bt, tab_replay, tab_live, tab_train, tab_data = st.tabs(
    ["📊 Backtest", "⏯️ Replay", "🔴 Live paper", "🧠 Train", "🗂️ Data"])

df = load_data()
if df is not None and df.empty:
    st.warning(f"No bars returned for {symbol} {tf} in that range.")
    df = None

if df is not None:
    with st.spinner(f"Running {strategy.name}…"):
        sig, res = run_strategy(df, strategy, params, settings)
    warm = strategy.warmup(params)
    label = "demo data" if source != "Alpaca" else f"Alpaca {ss.feed.upper()}"


# =========================================================================== backtest tab
with tab_bt:
    if df is not None:
        st.markdown(f"### {symbol} · {tf} · {strategy.name} · {DIRECTIONS[direction]}  \n"
                    f"<span style='color:#64748b'>{len(df):,} bars from {label}, "
                    f"{df.index[0]:%Y-%m-%d %H:%M} → {df.index[-1]:%Y-%m-%d %H:%M} ET. "
                    f"Signals at bar close, fills at next open.</span>", unsafe_allow_html=True)
        if warm >= len(df) - 1:
            st.warning(f"This strategy needs about {warm} bars of warmup but only {len(df)} were loaded, "
                       "so it cannot trade. Extend the date range.")
        for note in strategy.notes(df, params, symbol, ss.feed, source != "Alpaca", direction):
            st.warning(note)
        show_metrics(res.metrics)
        if use_combo:
            st.markdown("**Together or alone?** Same stock, dates and direction. Each one alone uses its own exit rules.")
            rows = [(strategy.name + " (together)", res)]
            for s_one, p_one in strategy.pairs(params):
                base = replace(settings, sizing="percent_equity", percent_equity=float(pct), stop="none", target="none",
                               max_bars=0, time_exit_at_close=False)
                rows.append((s_one.name + " alone",
                             run_strategy(df, s_one, p_one, replace(base, **s_one.exits(p_one)))[1]))
            keep = ("Total return %", "Max drawdown %", "Sharpe", "Trades", "Win rate %", "Profit factor")
            st.dataframe(pd.DataFrame([{"": n, **{k: fmt_metric(k, r_.metrics.get(k)) for k in keep}} for n, r_ in rows]),
                         width="stretch", hide_index=True)
            if len(res.trades) < 20:
                st.warning(f"Only {len(res.trades)} completed trades together. That is too few to tell skill from luck.")
        fig = build_figure(df, sig, res.trades, res.equity, res.stops, intraday, title=f"{symbol} {tf}",
                           start_equity=settings.start_equity, open_trade=res.final_state["open_trade"],
                           targets=res.targets)
        st.plotly_chart(fig, width="stretch", key="bt_chart")
        st.subheader("Trades")
        if len(res.trades):
            t = res.trades.copy()
            st.dataframe(t.style.format({"entry_price": "{:.2f}", "exit_price": "{:.2f}", "shares": "{:,.2f}",
                                         "pnl": "{:,.2f}", "return_pct": "{:.2f}%"}),
                         width="stretch", height=320)
            st.download_button("Download trades CSV", t.to_csv(index=False), f"{symbol}_{strat_name}_trades.csv",
                               help="Every completed trade with entry/exit time, price, P&L and exit reason.")
        else:
            st.caption("No completed trades in this window.")
        if res.final_state["open_trade"]:
            st.info("Open position at the end of the data: " + ", ".join(
                f"{k}: {v:,.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in res.final_state["open_trade"].items()))


# =========================================================================== replay tab
with tab_replay:
    if df is None:
        st.caption("Load data first.")
    elif len(df) - 1 <= warm + 1:
        st.warning(f"Only {len(df)} bars, but this strategy needs about {warm} bars of warmup. "
                   "Extend the date range or use a shorter timeframe.")
    else:
        n = len(df)
        min_i = warm + 1
        ss.setdefault("replay_i", min_i)
        ss.replay_i = int(np.clip(ss.replay_i, min_i, n - 1))
        c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
        if c1.button("▶ Play" if not ss.get("playing") else "⏸ Pause", width="stretch",
                     help="Step forward automatically. Pause any time and drag the slider."):
            ss.playing = not ss.get("playing", False)
            st.rerun()
        if c2.button("⏮ Reset", width="stretch", help="Jump back to the first bar after the warmup."):
            ss.replay_i, ss.playing = min_i, False
            st.rerun()
        prof.prep("replay_speed", 5, choices=[1, 2, 5, 10, 25, 50])
        prof.prep("replay_window", 300, choices=[100, 200, 300, 500, 1000])
        speed = c3.select_slider("Bars per tick", [1, 2, 5, 10, 25, 50], key="replay_speed",
                                 help="How many bars each playback step advances.")
        window = c4.select_slider("Visible bars", [100, 200, 300, 500, 1000], key="replay_window",
                                  help="How many of the most recent bars the replay chart shows.")

        @st.fragment(run_every=0.6 if ss.get("playing") else None)
        def replay_view():
            if ss.get("playing"):
                ss.replay_i = min(ss.replay_i + speed, n - 1)
                if ss.replay_i >= n - 1:
                    ss.playing = False
            i = st.slider("Bar", min_i, n - 1, key="replay_i", help="The replay shows the market as of this bar.")
            # Only bars 0..i are used: the strategy is causal and the engine is re-run on the slice.
            part = df.iloc[: i + 1]
            s_part, r_part = run_strategy(part, strategy, params, settings, sig=slice_signals(sig, i + 1))
            view = part.iloc[-window:]
            tr = r_part.trades
            if len(tr):
                tr = tr[tr.exit_time >= view.index[0]]
            pos = r_part.position.iloc[-1]
            pos_txt = f"LONG {pos:,.2f} sh" if pos > 0 else (f"SHORT {-pos:,.2f} sh" if pos < 0 else "flat")
            nxt = r_part.final_state
            order = {1: "buy", -1: "sell short", 0: "close"}.get(nxt["pending"], None) if nxt["pending"] is not None else None
            if nxt["stop_order"]:
                order = f"{'buy' if nxt['stop_order'][0] > 0 else 'sell short'} stop @ {nxt['stop_order'][1]:.2f}"
            st.caption(f"{part.index[-1]:%Y-%m-%d %H:%M} ET · equity ${r_part.equity.iloc[-1]:,.0f} · {pos_txt}"
                       f" · next bar: {order or 'no order'}")
            fig = build_figure(view, s_part, tr, r_part.equity.reindex(view.index), r_part.stops, intraday,
                               title=f"Replay · {symbol} {tf}", start_equity=None,
                               open_trade=r_part.final_state["open_trade"], targets=r_part.targets)
            st.plotly_chart(fig, width="stretch", key="replay_chart")
            show_metrics({k: v for k, v in r_part.metrics.items()
                          if k in ("Total return %", "Max drawdown %", "Trades", "Win rate %", "Profit factor")})

        replay_view()


# =========================================================================== live tab
def live_log(msg: str):
    ss.live["log"].insert(0, f"{datetime.now():%H:%M:%S}  {msg}")
    ss.live["log"] = ss.live["log"][:200]


def reconcile(tc, want: int, qty: float):
    """Move the paper position one step toward `want` (+1 long, 0 flat, -1 short).
    A reversal takes two polls: close first, then open once the close has filled."""
    if alp.open_orders(tc, symbol, exclude=ss.live.get("stop_order_id")):
        live_log("Waiting for open orders to fill before sending more")
        return
    held = alp.position_qty(tc, symbol)
    cur = int(np.sign(held))
    if cur == want:
        return
    if held != 0:
        side = "sell" if held > 0 else "buy"
        o = alp.submit_market(tc, symbol, abs(held), side)
        live_log(f"ORDER {side} {abs(held):g} {symbol} to close → {getattr(o.status, 'value', o.status)}")
        return
    side = "buy" if want > 0 else "sell"
    o = alp.submit_market(tc, symbol, qty, side)
    live_log(f"ORDER {side} {qty:g} {symbol} to open {'long' if want > 0 else 'short'} → "
             f"{getattr(o.status, 'value', o.status)}")


with tab_live:
    live_paused = ""
    if source != "Alpaca" or not keys_ok():
        live_paused = "it needs the Alpaca data source and your Alpaca keys"
        st.info("Live paper mode needs Alpaca keys and the Alpaca data source (sidebar).")
    else:
        st.markdown(f"#### {symbol} · {tf} · {strategy.name} · {DIRECTIONS[direction]}")
        st.caption("Polls Alpaca for new bars, evaluates the strategy on each **closed** bar and, if enabled, "
                   "sends orders to your **paper** account when the strategy's target position changes. Stops and "
                   "targets are checked on closed bars and acted on with market orders. Stop-entry strategies get a "
                   "real stop order for the next bar. Keep this tab open: the loop runs only while the page is open.")
        for note in strategy.live_notes():
            st.warning(note)
        blocked = strategy.live_block(live_params, symbol)
        if strategy.trainable and not blocked:
            if tf not in ("5 Min", "15 Min", "30 Min"):
                blocked = "Use a 5, 15 or 30 minute chart for this strategy."
            elif not regular:
                blocked = "Turn on 'Regular hours only' for this strategy."
        if blocked:
            st.error(blocked)
        c1, c2, c3, c4 = st.columns(4)
        prof.prep("live_lookback", min(5000, max(500, warm + 100)) if df is not None else 500, low=100, high=5000, auto=True)
        prof.prep("live_refresh", 30 if intraday else 300, low=5, high=600, auto=True)
        prof.prep("live_qty", 10, low=1, high=100_000)
        lookback = c1.number_input("Bars of history", 100, 5000, step=50, key="live_lookback",
                                   help="Bars the strategy is recomputed on at each check. Must cover the warmup.")
        refresh = c2.number_input("Check every (s)", 5, 600, step=5, key="live_refresh",
                                  help="How often to poll Alpaca for a newly closed bar.")
        order_qty = c3.number_input("Order size (shares)", 1, 100_000, step=1, key="live_qty",
                                    help="Shares per entry (long or short). Exits close the whole position.")
        sync = c4.checkbox("Sync position on start", value=False, key="live_sync",
                           help="Off: only act on signals that appear after you press Start. On: if the strategy "
                                "is already long or short, open that position right away.")
        place = st.toggle("Place orders on my Alpaca paper account", value=False, key="live_place",
                          help="Off: the loop only logs what it would do. On: it sends paper orders.")
        if place:
            st.warning("Orders will be submitted to your Alpaca **paper** account (no real money).")
            if direction != "long":
                st.caption("Short selling needs a margin-enabled paper account and a shortable symbol.")
        # Changing any of these pauses the loop; the open trade may belong to something else.
        config_key = (symbol, tf, strat_name, strategy.version(live_params), ss.api_key)
        # Changing any of these is picked up at the next closed bar.
        detail_key = (tuple(sorted(live_params.items())), direction, str(settings), ss.feed, regular, int(lookback))

        b1, b2, _ = st.columns([1, 1, 4])
        running = ss.live["running"]
        mismatch = running and ss.live["key"] != config_key
        label = "▶ Start" if not running else ("⟳ Restart" if mismatch else "▶ Running…")
        if b1.button(label, type="primary", width="stretch", disabled=bool(blocked) or (running and not mismatch),
                     key="live_start_btn",
                     help="Grey while live trading is running. Press Stop first to start over."):
            ss.live.update(running=True, last_bar=None, last_target=None, desired=None, key=config_key, detail=detail_key,
                           checked=None, error="", since=time.time())
            live_log(f"Started {strat_name} on {symbol} {tf} ({DIRECTIONS[direction]})")
            st.rerun()                                       # redraw the buttons and the banner at once
        if b2.button("■ Stop", width="stretch", disabled=not running, key="live_stop_btn",
                     help="Stop live trading. Open paper positions are left as they are."):
            ss.live["running"] = False
            live_log("Stopped")
            st.rerun()
        if running:
            if mismatch:
                live_paused = "the symbol, timeframe, strategy, model or Alpaca key changed"
                st.warning("Live trading is paused: the symbol, timeframe, strategy, model or Alpaca key changed. "
                           "Press Restart to trade the new one, or change it back.")
            elif blocked:
                live_paused = "this strategy can't trade live with these settings (see the Live paper tab)"
                st.warning("Live trading is paused until the problem above is fixed.")

        @st.fragment(run_every=float(refresh) if ss.live["running"] else None)
        def live_view():
            lv = ss.live
            if not lv["running"] and not st.button("Check account & latest signal",
                                                   help="Fetch the account and evaluate the strategy once."):
                st.caption("Stopped. Press Start to begin polling, or check the account once.")
                if lv["log"]:
                    st.code("\n".join(lv["log"][:40]), language=None)
                return
            try:
                tc = alp.trading_client(ss.api_key, ss.api_secret)
                is_open, clock_txt = alp.market_is_open(tc)
                acct = alp.account_summary(tc)
                held = alp.position_qty(tc, symbol)
            except Exception as e:
                lv["error"] = f"Alpaca trading API error: {friendly_error(e)}"
                st.error(lv["error"])
                return
            m = st.columns(6)
            m[0].metric("Paper equity", f"${acct['Equity']:,.0f}", help="Alpaca paper account equity.")
            m[1].metric("Buying power", f"${acct['Buying power']:,.0f}", help="Alpaca paper buying power.")
            m[2].metric(f"{symbol} position", f"{held:g} sh", help="Shares held in the paper account (negative = short).")
            m[3].metric("Loop", "running" if lv["running"] else "stopped")
            m[4].metric("Orders", "ON" if place else "off")
            m[5].metric("Market", "open" if is_open else "closed")
            st.caption(clock_txt)

            span = alp.bar_duration(tf) * int(lookback)
            start = datetime.now(timezone.utc) - (span * 5.8 if intraday else span * 1.6) - timedelta(days=5)
            anchor = strategy.live_start(live_params)
            if anchor is not None:
                start = anchor.to_pydatetime()
            try:
                bars = alp.fetch_bars(alp.data_client(ss.api_key, ss.api_secret), symbol, tf, start, None,
                                      ss.feed, regular)
            except Exception as e:
                lv["error"] = f"Data request failed: {friendly_error(e)}"
                st.error(lv["error"])
                return
            bars = alp.drop_incomplete_last_bar(bars, tf)
            if anchor is None:
                bars = bars.iloc[-int(lookback):]
            if len(bars) < 30:
                lv["error"] = "Not enough closed bars yet."
                st.warning(lv["error"])
                return
            live_settings = replace(settings, eod_flat=False)
            s_live, r_live = run_strategy(bars, strategy, live_params, live_settings,
                                          sig=strategy.run(bars, **live_params))
            fs = r_live.final_state
            target = fs["target"]
            last_bar = bars.index[-1]

            if lv["running"] and lv["key"] == config_key and not blocked:
                try:
                    lv["error"] = ""
                    changed = lv["detail"] != detail_key
                    new_bar = last_bar != lv["last_bar"]
                    if lv["last_bar"] is None:
                        live_log(f"First evaluation on bar {last_bar:%Y-%m-%d %H:%M}: strategy is "
                                 f"{ {1: 'LONG', -1: 'SHORT', 0: 'FLAT'}[target] }")
                        lv["desired"] = target if sync else None
                    elif new_bar:
                        live_log(f"New bar {last_bar:%Y-%m-%d %H:%M} close {bars.close.iloc[-1]:.2f}")
                        want = live_rules.on_new_bar(lv["desired"], lv["last_target"], lv["last_bar"], target,
                                                     r_live.wanted, changed)
                        if changed:
                            live_log("New settings are now in use")
                        if want != lv["desired"]:
                            live_log(f"SIGNAL → { {1: 'LONG', -1: 'SHORT', 0: 'FLAT'}[want] }")
                        lv["desired"] = want
                    if new_bar:
                        lv["detail"], changed = detail_key, False
                    if changed and place and lv.get("stop_order_id"):
                        alp.cancel_order(tc, lv["stop_order_id"])      # it was made with the old settings
                        lv["stop_order_id"] = None
                        live_log("Cancelled the waiting stop order: settings changed")
                    if new_bar and place:
                        # cancel last bar's unfilled stop-entry order, place a new one if the strategy wants it
                        if lv.get("stop_order_id"):
                            alp.cancel_order(tc, lv["stop_order_id"])
                            lv["stop_order_id"] = None
                        so = fs["stop_order"]
                        if so and held == 0 and lv["last_bar"] is not None:
                            side = "buy" if so[0] > 0 else "sell"
                            o = alp.submit_stop(tc, symbol, order_qty, side, round(float(so[1]), 2))
                            lv["stop_order_id"] = str(o.id)
                            live_log(f"ORDER {side} stop {order_qty} @ {so[1]:.2f} for the next bar")
                    # While new settings wait for the bar to close, only closing is allowed.
                    if place and lv["desired"] is not None and not (changed and held == 0):
                        reconcile(tc, lv["desired"], order_qty)
                    lv["last_bar"] = last_bar
                    if not changed:                          # waiting settings must not count as a signal
                        lv["last_target"] = target
                    lv["checked"] = time.time()
                except Exception as e:
                    lv["error"] = friendly_error(e)
                    live_log(f"ERROR {lv['error']}")

            if lv["running"] and lv["key"] == config_key and not blocked and lv["detail"] != detail_key:
                st.info("New settings are waiting. Live trading uses them when the next bar closes.")
            tgt_txt = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ FLAT"}[target]
            extra = f" · pending stop order @ {fs['stop_order'][1]:.2f}" if fs["stop_order"] else ""
            st.markdown(f"**Strategy target:** {tgt_txt}{extra} · last closed bar {last_bar:%Y-%m-%d %H:%M} ET · "
                        f"checked {datetime.now():%H:%M:%S}")
            view = bars.iloc[-250:]
            tr = r_live.trades
            if len(tr):
                tr = tr[tr.exit_time >= view.index[0]]
            fig = build_figure(view, s_live, tr, None, r_live.stops.reindex(view.index), intraday,
                               title=f"Live · {symbol} {tf} (simulated trades on this window)",
                               open_trade=fs["open_trade"], height=560, targets=r_live.targets)
            st.plotly_chart(fig, width="stretch", key="live_chart")
            cl, co = st.columns(2)
            cl.markdown("**Event log**")
            cl.code("\n".join(lv["log"][:40]) or "(empty)", language=None)
            co.markdown("**Recent paper orders**")
            try:
                orders = alp.recent_orders(tc, symbol)
                if len(orders):
                    co.dataframe(orders, width="stretch", height=300)
                else:
                    co.caption("None")
            except Exception as e:
                co.caption(f"Could not load orders: {friendly_error(e)}")

        live_view()


@st.fragment(run_every=2.0 if ss.live["running"] else None)
def live_banner():
    """Across the top of every tab: is live trading running right now?"""
    lv = ss.live
    if not lv["running"]:
        color, head, text = "#616161", "■ LIVE TRADING IS STOPPED", "Press Start in the Live paper tab to run it."
    else:
        what = f"{lv['key'][2]} on {lv['key'][0]} ({lv['key'][1]})"
        orders = "Paper orders ON" if ss.get("live_place") else "Paper orders OFF (watching only)"
        seen = lv.get("checked")
        check = f"Last check {datetime.fromtimestamp(seen):%H:%M:%S}" if seen else "First check is under way"
        late = time.time() - (seen or lv.get("since") or 0) > 3 * float(ss.get("live_refresh") or 60) + 30
        if live_paused:
            color, head, text = "#e65100", "⏸ LIVE TRADING IS PAUSED", f"{what}. Reason: {live_paused}."
        elif lv.get("error"):
            color, head, text = "#b71c1c", "⚠ LIVE TRADING HAS A PROBLEM", f"{what}. {lv['error']} {check}. Still trying."
        elif late:
            color, head, text = "#b71c1c", "⚠ LIVE TRADING IS NOT RESPONDING", f"{what}. {check}. Press Stop, then Start."
        else:
            color, head, text = "#2e7d32", "● LIVE TRADING IS RUNNING", f"{what} · {orders} · {check}"
    st.markdown(f'<div class="live-banner" style="background:{color}"><b>{head}</b><br>{html.escape(text)}</div>',
                unsafe_allow_html=True)


with live_banner_box:
    live_banner()


# =========================================================================== train tab
with tab_train:
    if not strategy.trainable:
        st.info("Training is for the LSTM. Pick Category 'Machine learning' and Strategy 'LSTM high/low'.")
    elif source != "Alpaca" or not keys_ok():
        st.info("Training needs Alpaca keys and the Alpaca data source (sidebar).")
    else:
        import lstm_model as lstm
        st.markdown("#### Train the LSTM on any symbol")
        st.caption("Downloads every 30-minute bar since 2016. The oldest 80% teaches the network, the next 10% tunes the "
                   "trading rules, and the newest 10% is a fair backtest the model has never seen. Takes a few minutes "
                   "per symbol. You can keep using the app.")
        text = st.text_input("Symbols to train", value=symbol, key=f"train::{symbol}",
                             help="One or more symbols, separated by commas or spaces. At least 2 years of history each.")
        want = list(dict.fromkeys(x.upper() for x in re.split(r"[,\s]+", text) if x))
        bad = [x for x in want if not lstm.valid_symbol(x)]
        live_now = ss.live["running"] and ss.live["key"][0] in want and "LSTM" in ss.live["key"][2]
        if bad:
            st.error("Not valid symbols: " + ", ".join(bad))
        if live_now:
            st.warning("Stop live trading on this symbol before retraining its model.")
        if st.button("🧠 Train and backtest", type="primary", disabled=bool(bad or live_now or not want or training()),
                     help="Trains each symbol, then backtests it on unseen dates. Replaces that symbol's percent model."):
            start_training(want)
            st.rerun()

        @st.fragment(run_every=2.0 if training() else None)
        def train_view():
            job = train_job()
            if job["proc"] is None:
                return
            if training():
                st.info("Training " + ", ".join(job["symbols"]) + "…")
            elif ss.get("train_seen") != job["proc"].pid:
                ss["train_seen"] = job["proc"].pid
                st.rerun()                                   # whole page: the backtest picks up the new model
            elif job["proc"].returncode:
                st.error("At least one symbol failed. See the log.")
            else:
                st.success("Finished: " + ", ".join(job["symbols"]))
            st.code(Path(job["log"]).read_text(encoding="utf-8", errors="replace")[-4000:] or "(starting)", language=None)

        train_view()
        rows = []
        for name in lstm.available():
            m = lstm.meta(name)
            res_m = m.get("results", {})
            if "test" in res_m:
                rows.append({"Symbol": m["symbol"], "Unseen dates start after": m["tune_end"],
                             "LSTM on new data %": res_m["test"]["return_pct"], "Trades": res_m["test"]["trades"],
                             "No-AI guess %": res_m.get("baseline_test", {}).get("return_pct"),
                             "Just holding %": res_m["test_buy_hold_pct"],
                             "Tuning period % (too rosy)": res_m["tune"]["return_pct"]})
        if rows:
            st.markdown("**Trained models**")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# =========================================================================== data tab
with tab_data:
    if df is None:
        st.caption("Load data first.")
    else:
        st.dataframe(df.tail(500), width="stretch", height=420)
        st.download_button("Download bars CSV", df.to_csv(), f"{symbol}_{tf.replace(' ', '')}.csv",
                           help="All loaded bars as CSV.")
        if source == "Alpaca":
            if st.button("Clear download cache", help="Force the next run to download fresh bars from Alpaca."):
                cached_bars.clear()
                st.rerun()
    st.markdown("**Stored market data (DuckDB + Parquet)**")
    if not store.enabled():
        st.caption("Off. Set enabled = true under [storage] in settings.toml to turn it on.")
    else:
        try:
            saved = store.summary()
            if store.last_error:
                st.warning(f"The last download did not use the stored files: {store.last_error}")
            st.caption(f"{saved['Bars'].sum():,} bars stored. Each bar is downloaded once, then read from "
                       f"`{store.folder()}`.")
            st.dataframe(saved, width="stretch", hide_index=True)
            if st.button(f"Delete stored {symbol} data", help="Removes this symbol's stored files. It is downloaded "
                                                             "again the next time you need it."):
                store.delete(symbol)
                cached_bars.clear()
                st.rerun()
        except Exception as e:                               # folder missing, locked or not writable
            st.warning("The stored files are not available, so the app downloads from Alpaca each time. "
                       f"{str(e).strip().splitlines()[0][:200]}")

prof.flush()
