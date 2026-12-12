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
import ibkr                                               # noqa: E402
import live_engine                                        # noqa: E402
import notify                                             # noqa: E402
import profiles                                           # noqa: E402
import sports_page                                        # noqa: E402
import store                                              # noqa: E402
import settings as app_settings                           # noqa: E402
from charts import build_figure                           # noqa: E402
from engine import Settings, backtest                     # noqa: E402
from strategies import REGISTRY, Signals                  # noqa: E402

ss = st.session_state
eng = live_engine.get()                                    # live trading runs here, apart from this page
ss["live"] = eng.state
LIVE_ON = eng.state["running"]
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
.st-key-live_status_bar {position:sticky; top:3.75rem; z-index:999;}
.live-badge {padding:.45rem .7rem; border-radius:.5rem; color:#fff; font-weight:700; text-align:center;}
</style>""", unsafe_allow_html=True)

def live_status() -> tuple[str, str, str]:
    """(colour, headline, details) of live trading right now, read from the background engine."""
    lv = eng.state
    if not lv["running"] and lv.get("flatten"):
        return "#e65100", "⏳ CLOSING ALL POSITIONS", (f"Live trading is stopped. Still closing: "
                                                      f"{', '.join(lv['flatten'][:12])}.")
    if not lv["running"]:
        return "#616161", "■ LIVE TRADING IS STOPPED", "Press Start in the Live paper tab to run it."
    what = lv["label"]
    orders = "Paper orders ON" if lv["place"] else "Paper orders OFF (watching only)"
    seen = lv.get("checked")
    check = f"Last check {datetime.fromtimestamp(seen):%H:%M:%S}" if seen else "First check is under way"
    late = time.time() - (seen or lv.get("since") or 0) > 3 * float(lv.get("refresh") or 60) + 30
    if lv["paused"]:
        return "#e65100", "⏸ LIVE TRADING IS PAUSED", f"{what}. Reason: {lv['paused']}."
    if lv.get("error"):
        return "#b71c1c", "⚠ LIVE TRADING HAS A PROBLEM", f"{what}. {lv['error'][:400]} {check}. Still trying."
    if late:
        return "#b71c1c", "⚠ LIVE TRADING IS NOT RESPONDING", f"{what}. {check}. Press Stop, then Start."
    return "#2e7d32", "● LIVE TRADING IS RUNNING", f"{what} · {orders} · {check}"


@st.fragment(run_every=2.0)
def sidebar_badge():
    """Always on screen: a small live / stopped badge at the top of the sidebar."""
    color, head, _ = live_status()
    st.markdown(f'<div class="live-badge" style="background:{color}">{html.escape(head.title())}</div>',
                unsafe_allow_html=True)


IB = "Interactive Brokers"
SOURCES = ["Alpaca", IB, "Demo (synthetic)"]
IB_KEYS = {"host": "ib_host", "port": "ib_port", "client_id": "ib_client_id", "account": "ib_account"}
DIRECTIONS = {"long": "Long only", "short": "Short only", "both": "Long & short"}
STOPS = {"none": "None", "strategy": "Strategy's own stop level", "atr": "Fixed ATR stop",
         "atr_trailing": "Trailing ATR stop", "percent": "Fixed % stop"}
TARGETS = {"none": "None", "percent": "Fixed % target", "atr": "ATR-multiple target", "strategy": "Strategy's own target"}


# =========================================================================== helpers
def synthetic_bars(tf: str, start: date, end: date, seed: int = 7, hours=(570, 960)) -> pd.DataFrame:
    """Random-walk OHLC so the app can be tried without Alpaca keys. hours: (first, last) minute of each day."""
    if alp.is_intraday(tf):
        mins = int(alp.bar_duration(tf).total_seconds() // 60)
        days = pd.bdate_range(start, end)
        stamps = [d + pd.Timedelta(minutes=k) for d in days for k in range(hours[0], hours[1], mins)]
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
def cached_bars(_client, symbol, tf, start, end, feed, regular_hours, overnight=False):
    if feed == ibkr.FEED:                                    # Interactive Brokers: same files, its own feed name
        return store.get_bars(_client, symbol, tf, start, end, feed, regular_hours,
                              fetch=lambda a, b: ibkr.fetch_bars(_client, symbol, tf, a, b, feed, False))
    return store.get_bars_any_hours(_client, symbol, tf, start, end, feed, regular_hours, overnight)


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


def ib_conn() -> dict:
    """The Interactive Brokers connection details on screen: host, port, client id, account."""
    return app_settings.ib_connection({"ib": {k: ss.get(key, "") for k, key in IB_KEYS.items()}})


def broker_ready() -> bool:
    """Is there enough to reach the chosen broker? (Alpaca: keys. Interactive Brokers: host and port.)"""
    return bool(ib_conn()["host"]) if ss.get("source") == IB else keys_ok()


def clients():
    """(trading client, data client) for the chosen broker. For Interactive Brokers both are the TWS connection."""
    if ss.get("source") == IB:
        sess = ibkr.connect(**ib_conn())
        return sess, sess
    return alp.trading_client(ss.api_key, ss.api_secret), alp.data_client(ss.api_key, ss.api_secret)


def test_ib_connection():
    """The 🔌 Test button: connect and say which account it is."""
    try:
        sess = ibkr.connect(**ib_conn())
        acct = sess.account
        summary = ibkr.account_summary(sess)
        kind = "a **paper** account" if ibkr.is_paper(acct) else "**NOT a paper account**: trading will be refused"
        ss["ib_test"] = ("ok" if ibkr.is_paper(acct) else "warn",
                         f"Connected to account {acct}, {kind}. Equity ${summary['Equity']:,.0f}.")
    except Exception as e:
        ss["ib_test"] = ("error", alp.error_text(e))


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
            for k, key in IB_KEYS.items():
                new, old = str(cfg["ib"][k]), str(ss.get("toml_ib", {}).get(k, ""))
                if new != old:
                    ss[key] = int(new) if k in ("port", "client_id") and new.isdigit() else new
            ss["settings_msg"] = f"Picked up the changes in {app_settings.PATH.name}."
    ss["toml_stamp"] = when
    if not cfg["error"]:
        ss["toml_alpaca"] = dict(cfg["alpaca"])
        ss["toml_ib"] = dict(cfg["ib"])
    ss["settings_error"] = cfg["error"]
    if force or "api_key" not in ss:
        ss["api_key"] = cfg["alpaca"]["api_key"]
        ss["api_secret"] = cfg["alpaca"]["secret_key"]
        ss["feed"] = cfg["alpaca"]["feed"] if cfg["alpaca"]["feed"] in ("iex", "sip") else "iex"
        for k, v in app_settings.ib_connection(cfg).items():
            ss[IB_KEYS[k]] = v
        if not force:                                        # each strategy remembers its own symbol and timeframe
            ss["symbol"] = cfg["defaults"]["symbol"].upper() or "SPY"
            ss["tf"] = cfg["defaults"]["timeframe"] if cfg["defaults"]["timeframe"] in alp.TIMEFRAMES else "1 Day"
        ss["source"] = "Alpaca" if ss["api_key"] and ss["api_secret"] else "Demo (synthetic)"
        if force:
            ss["settings_msg"] = f"Reloaded {app_settings.PATH.name}."


def save_session_to_settings():
    path = app_settings.save(ss.get("api_key", ""), ss.get("api_secret", ""), ss.get("feed", "iex"),
                             ss.get("symbol", "SPY"), ss.get("tf", "1 Day"), ib=ib_conn())
    ss["toml_stamp"] = profiles.stamp(path)
    ss["settings_msg"] = f"Saved to {path}."


app_settings.ensure_file()
load_settings_into_session()

NFL_LAB_URL = "http://127.0.0.1:5001/trading"      # nfl_lines_lab/, started by run_app.bat
MARKET_KEYS = ["symbol", "tf", "source", "feed", "rth", "overnight", "end"] + [f"start::{t}" for t in alp.TIMEFRAMES]
picks = profiles.Profile(ss, "picks")                        # which strategy is open
prof = profiles.Profile(ss, "strategy", carry=MARKET_KEYS)   # that strategy's own settings
picks.open("_last_used")

picks.prep("settings_on_live", False)
with st.sidebar:
    st.title("📈 Strategy Lab")
    sidebar_badge()
    st.link_button("🏈 NFL Lines Lab (Kalshi trading)", NFL_LAB_URL, width="stretch",
                   help="The NFL odds and Kalshi trading app. run_app.bat starts it together with this app.")
    on_live = st.toggle("Settings on the Live page", key="settings_on_live",
                        help="On: every setting moves from this sidebar to the '⚙️ All settings' page inside the "
                             "Live paper tab. Off: they are here in the sidebar.")
WHERE = "the ⚙️ All settings page of the Live paper tab" if on_live else "the sidebar"

live_banner_box = st.container(key="live_status_bar")      # pinned to the top while you scroll
tab_bt, tab_replay, tab_live, tab_train, tab_data, tab_sports = st.tabs(
    ["📊 Backtest", "⏯️ Replay", "🔴 Live paper", "🧠 Train", "🗂️ Data", "🏈 Sports lead-lag"])
if on_live:
    with tab_live:
        live_main, live_settings_page = st.tabs(["🔴 Live trading", "⚙️ All settings"])
    with live_settings_page:
        st.caption("Every setting for the strategy, the backtest and live trading. Changes are saved automatically "
                   "and used on every tab. Turn off 'Settings on the Live page' in the sidebar to move them back.")
        col_market, strat_col, trade_col = st.columns(3, gap="large")
        top_box = col_market.container()
        st.divider()
        live_ctl_box = st.container()
    with st.sidebar:
        st.info("All settings are on the **Live paper** tab, under **⚙️ All settings**.")
else:
    live_main, live_ctl_box = tab_live, None
    strat_col = trade_col = st.sidebar
    with st.sidebar:
        top_box = st.container()

with strat_col:
    # The strategy is chosen first, because its saved settings fill in everything else. The boxes keep the order on screen.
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

    with st.expander("Interactive Brokers connection", expanded=ss.get("source") == IB and not ss.get("ib_test")):
        st.caption("Prices and paper trading through **TWS** or **IB Gateway** running on this computer. Log in "
                   "there with your **paper** login and turn on the API (Configure > API > Settings > 'Enable "
                   "ActiveX and Socket Clients').")
        c1, c2 = st.columns([2, 1])
        c1.text_input("Host", key="ib_host", help="Where TWS / IB Gateway runs. 127.0.0.1 = this computer.")
        c2.number_input("Port", 1, 65535, step=1, key="ib_port",
                        help="7497 = paper TWS, 4002 = paper IB Gateway (7496 / 4001 are live and are refused "
                             "for trading).")
        c1, c2 = st.columns([1, 2])
        c1.number_input("Client ID", 0, 999_999, step=1, key="ib_client_id",
                        help="Any number not used by another program connected to the same TWS.")
        c2.text_input("Paper account", key="ib_account", type="password",
                      help="Your paper account number (starts with DU). Leave empty to use the first account in "
                           "the login.")
        b1, b2 = st.columns(2)
        b1.button("🔌 Test connection", on_click=test_ib_connection, width="stretch", key="ib_test_btn",
                  help="Connect to TWS / IB Gateway and show which account it is.")
        b2.button("💾 Save to settings", on_click=save_session_to_settings, width="stretch", key="ib_save_btn",
                  help="Write the connection to strategy_app/settings.toml (git-ignored, stays on this computer).")
        if ss.get("ib_test"):
            kind, msg = ss["ib_test"]
            {"ok": st.success, "warn": st.warning}.get(kind, st.error)(msg)
        st.caption("Only paper accounts (numbers starting with D) can place orders.")

    prof.prep("source", "Demo (synthetic)", choices=SOURCES)
    source = st.radio("Data source", SOURCES, horizontal=True, key="source",
                      help="Alpaca or Interactive Brokers download real bars and run live paper trading. Demo "
                           "generates a random price series so you can try the app without an account.")
    bk = ibkr if source == IB else alp                     # the broker's functions: same names for both
    BROKER = IB if source == IB else "Alpaca"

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
    prof.prep("overnight", False)
    overnight = st.checkbox("Include overnight (8 pm–4 am ET)", disabled=not intraday or regular, key="overnight",
                            help="Add the overnight session from Alpaca's overnight feed (BOATS), for round-the-clock "
                                 "bars Sunday 8 pm to Friday 8 pm. Needs 'Regular hours only' off. On a free data plan "
                                 "overnight bars are 15 minutes late. Alpaca only.") and intraday and not regular \
        and source != IB
    if intraday and not regular and source == "Alpaca" and ss.get("feed") == "iex":
        st.caption("The IEX feed only has bars from 8 am to 5 pm. Pick the SIP feed (in the Alpaca connection "
                   "settings) for the full 4 am – 8 pm day.")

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

with strat_col:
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

with trade_col:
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

    st.markdown("**Global stop loss & take profit** · every trade")
    g1, g2 = st.columns(2)
    prof.prep("risk::gsl_on", False)
    gsl_on = g1.checkbox("Stop loss", key="risk::gsl_on",
                         help="Close any trade that moves this % against its fill price. Works on top of the exits "
                              "above (the strategy's or your own): whichever is hit first closes the trade.")
    prof.prep("risk::gsl_pct", 2.0, low=0.05, high=50.0)
    gsl_pct = g1.number_input("Stop loss %", 0.05, 50.0, step=0.05, key="risk::gsl_pct", disabled=not gsl_on,
                              format="%.2f")
    prof.prep("risk::gtp_on", False)
    gtp_on = g2.checkbox("Take profit", key="risk::gtp_on",
                         help="Take the profit once a trade moves this % in its favour. Works on top of the exits "
                              "above: whichever is hit first closes the trade.")
    prof.prep("risk::gtp_pct", 3.0, low=0.05, high=100.0)
    gtp_pct = g2.number_input("Take profit %", 0.05, 100.0, step=0.05, key="risk::gtp_pct", disabled=not gtp_on,
                              format="%.2f")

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
settings = replace(settings, global_stop_pct=float(gsl_pct) if gsl_on else 0.0,
                   global_target_pct=float(gtp_pct) if gtp_on else 0.0)


# =========================================================================== data
def load_data() -> pd.DataFrame | None:
    if source == "Demo (synthetic)":
        hours = (570, 960) if regular or not intraday else ((0, 1440) if overnight else (240, 1200))
        return synthetic_bars(tf, start_d, end_d, hours=hours)
    start_dt = datetime.combine(start_d, dtime.min, tzinfo=timezone.utc)
    if source == IB:
        now = datetime.now(timezone.utc)
        now = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0)
        end_dt = min(datetime.combine(end_d, dtime.max, tzinfo=timezone.utc), now)
        try:
            with st.spinner(f"Downloading {symbol} {tf} bars from Interactive Brokers…"):
                return cached_bars(ibkr.connect(**ib_conn()), symbol, tf, start_dt, end_dt, ibkr.FEED, regular, False)
        except Exception as e:                               # TWS not running, unknown symbol, pacing...
            st.error(f"Interactive Brokers request failed: {alp.error_text(e)}")
            return None
    if not keys_ok():
        st.info(f"Enter your Alpaca API key and secret in {WHERE} (or switch the data source to Demo).")
        return None
    # Round "now" down to 10 minutes so reruns hit the cache; SIP on a free plan must lag 15 min.
    now = datetime.now(timezone.utc) - timedelta(minutes=16 if ss.feed == "sip" else 0)
    now = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0)
    end_dt = min(datetime.combine(end_d, dtime.max, tzinfo=timezone.utc), now)
    try:
        with st.spinner(f"Downloading {symbol} {tf} bars from Alpaca…"):
            client = alp.data_client(ss.api_key, ss.api_secret)
            return cached_bars(client, symbol, tf, start_dt, end_dt, ss.feed, regular, overnight)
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


df = load_data()
if df is not None and df.empty:
    st.warning(f"No bars returned for {symbol} {tf} in that range.")
    df = None

if df is not None:
    with st.spinner(f"Running {strategy.name}…"):
        sig, res = run_strategy(df, strategy, params, settings)
    warm = strategy.warmup(params)
    label = {"Alpaca": f"Alpaca {ss.feed.upper()}", IB: "Interactive Brokers"}.get(source, "demo data")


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
        for note in strategy.notes(df, params, symbol, ibkr.FEED if source == IB else ss.feed,
                                   source == "Demo (synthetic)", direction):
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
MAX_LIVE = 30
short_list = live_engine.short_list
ICONS = {"attempted": "📤", "filled": "✅", "error": "⚠️"}


def parse_symbols(text: str) -> tuple[list[str], list[str]]:
    """(good symbols in order, bad ones) from text separated by commas or spaces."""
    names = list(dict.fromkeys(x.upper() for x in re.split(r"[,\s;]+", text or "") if x))
    good = [x for x in names if re.fullmatch(r"[A-Z][A-Z0-9]{0,5}([./][A-Z])?", x)]
    return good, [x for x in names if x not in good]


def test_alerts():
    notify.notify("filled", "Strategy Lab · Test", "This is how a trade alert looks and sounds.",
                  sound=bool(ss.get("live_sound")), desktop=bool(ss.get("live_desktop")))
    st.toast("✅ This is how a trade alert looks on the page.", duration="long")


live_cfg = None
live_paused = ""
with live_main:
    if source == "Demo (synthetic)" or not broker_ready():
        live_paused = "it needs Alpaca or Interactive Brokers as the data source"
        st.info(f"Live paper mode needs Alpaca (with your keys) or Interactive Brokers (with TWS running) as the data "
                f"source ({WHERE}).")
    else:
        if eng.state["running"] and eng.cfg is not None:     # after a page refresh, show what is really running
            for k, v in (("live_place", eng.cfg.place), ("live_sync", eng.cfg.sync)):
                if k not in ss:
                    ss[k] = v
        head = st.container()
        ctl = live_ctl_box if live_ctl_box is not None else st.container()
        with ctl:
            if live_ctl_box is not None:
                st.subheader("Live trading")
            prof.prep("live_symbols", symbol)
            sym_text = st.text_input("Stocks to trade", key="live_symbols",
                                     help="One or more symbols, separated by commas or spaces. Each stock is traded "
                                          f"on its own with the same strategy and settings. Up to {MAX_LIVE}.")
            c1, c2, c3, c4, c5 = st.columns(5)
            prof.prep("live_lookback", min(5000, max(500, warm + 100)) if df is not None else 500, low=100, high=5000,
                      auto=True)
            prof.prep("live_refresh", 30 if intraday else 300, low=5, high=600, auto=True)
            prof.prep("live_size_by", "Shares", choices=["Shares", "Dollars"])
            prof.prep("live_qty", 10, low=1, high=100_000)
            prof.prep("live_dollars", 10_000.0, low=10.0, high=1e8)
            lookback = c1.number_input("Bars of history", 100, 5000, step=50, key="live_lookback",
                                       help="Bars the strategy is recomputed on at each check. Must cover the warmup.")
            refresh = c2.number_input("Check every (s)", 5, 600, step=5, key="live_refresh",
                                      help="How often to check the broker for a newly closed bar.")
            size_by = c3.radio("Order size in", ["Shares", "Dollars"], key="live_size_by", horizontal=True,
                               help="Shares: the same number of shares for every stock. Dollars: the same amount of "
                                    "money in every stock, so pricier stocks get fewer shares.")
            if size_by == "Shares":
                order_qty = c4.number_input("Shares per trade", 1, 100_000, step=1, key="live_qty",
                                            help="Shares per entry (long or short) in each stock. Exits close the "
                                                 "whole position.")
                dollars = None
            else:
                dollars = c4.number_input("Dollars per trade", 10.0, 1e8, step=1000.0, key="live_dollars",
                                          help="Money per entry in each stock, turned into whole shares at the last "
                                               "close. Exits close the whole position.")
                order_qty = None
            sync = c5.checkbox("Sync position on start", key="live_sync",
                               help="Off: only act on signals that appear after you press Start. On: if the strategy "
                                    "is already long or short in a stock, open that position right away.")
            place = st.toggle(f"Place orders on my {BROKER} paper account", key="live_place",
                              help="Off: the loop only logs what it would do. On: it sends paper orders.")
            if place:
                st.warning(f"Orders will be submitted to your {BROKER} **paper** account (no real money).")
                if direction != "long":
                    st.caption("Short selling needs a margin-enabled paper account and shortable stocks.")
            a1, a2, a3 = st.columns([2, 1, 1])
            prof.prep("live_anytime", True)
            prof.prep("live_cushion", 0.5, low=0.0, high=10.0)
            prof.prep("live_reprice", 60, low=10, high=3600)
            anytime = a1.toggle("Trade at any hour (pre-market, after-hours, overnight)", key="live_anytime",
                                help="On: trade as soon as a signal appears, any time from Sunday 8 pm to Friday 8 pm "
                                     "ET. Outside 9:30–4:00 only limit orders are taken, so the app sends a limit "
                                     "order a little past the current quote. Off: orders sent outside regular hours "
                                     "wait for the 9:30 open.")
            cushion = a2.number_input("Limit cushion %", 0.0, 10.0, step=0.1, key="live_cushion", disabled=not anytime,
                                      help="How far past the current ask (buying) or bid (selling) to set the limit "
                                           "price outside regular hours, so the order fills at once. Higher fills more "
                                           "surely but may cost more.")
            reprice = a3.number_input("Re-price after (s)", 10, 3600, step=10, key="live_reprice", disabled=not anytime,
                                      help="A limit order that has not filled after this long is cancelled. A closing "
                                           "order is sent again at a fresh price, and after 2 tries as a market order; "
                                           "an opening order is dropped until the next signal.")
            if anytime:
                st.caption("Outside regular hours prices move more and fewer shares trade, so orders may fill at "
                           "worse prices or only in part. Stop-entry orders only work in regular hours.")
            prof.prep("live_broker_exits", True)
            gl = [f"stop loss {settings.global_stop_pct:g}%" if settings.global_stop_pct > 0 else "",
                  f"take profit {settings.global_target_pct:g}%" if settings.global_target_pct > 0 else ""]
            broker_exits = st.toggle(f"Keep the stop loss / take profit as real orders at {BROKER}",
                                     key="live_broker_exits", disabled=not any(gl),
                                     help="When a position opens, the global stop loss and take profit (sidebar) are "
                                          f"placed at {BROKER} as real orders, priced from your average price, so they "
                                          "fill as soon as the price gets there instead of when a bar closes. When one "
                                          "fills the other is cancelled. They are cancelled before the strategy closes "
                                          "the position itself. Stop orders only trigger in regular hours, so outside "
                                          "them the app checks the price at every check and closes the position.")
            st.caption(("Global exits: " + " / ".join(x for x in gl if x) + (f", kept at {BROKER}." if broker_exits
                        else ", checked by the app when each bar closes.")) if any(gl) else
                       "Global stop loss / take profit are off (sidebar).")
            n1, n2, n3 = st.columns([1, 1, 1])
            prof.prep("live_sound", True)
            prof.prep("live_desktop", True)
            sound = n1.toggle("🔊 Sound on trades", key="live_sound",
                              help="A beep on this computer when an order is sent (one high beep), filled (two rising "
                                   "beeps) or has an error (two low tones). Plays even when this page is closed.")
            desktop = n2.toggle("🔔 Windows notifications", key="live_desktop",
                                help="A Windows notification for every order sent, filled or refused, even when this "
                                     "page is closed. The page also shows a pop-up while it is open.")
            n3.button("Test alert", on_click=test_alerts, key="live_test_alert", width="stretch",
                      help="Play the 'filled' sound and show a notification and a pop-up.")
            if not notify.WINDOWS:
                st.caption("Sounds and Windows notifications need Windows; the page pop-ups still work.")
            if live_ctl_box is not None:
                st.caption("Start and Stop are on the 🔴 Live trading page.")

        live_syms, bad_syms = parse_symbols(sym_text)
        lp = {s: strategy.resolve(raw_params, s, live=True) for s in live_syms}
        skip = {s: b for s in live_syms if (b := strategy.live_block(lp[s], s))}
        blocked = ""
        if bad_syms:
            blocked = "Not valid symbols: " + ", ".join(bad_syms)
        elif not live_syms:
            blocked = "Enter at least one stock to trade."
        elif len(live_syms) > MAX_LIVE:
            blocked = f"At most {MAX_LIVE} stocks at once ({len(live_syms)} entered)."
        elif len(skip) == len(live_syms):
            blocked = " ".join(f"{s}: {b}" for s, b in skip.items())
        elif strategy.trainable:
            if tf not in ("5 Min", "15 Min", "30 Min"):
                blocked = "Use a 5, 15 or 30 minute chart for this strategy."
            elif not regular:
                blocked = "Turn on 'Regular hours only' for this strategy."
        trade_syms = [s for s in live_syms if s not in skip]

        with head:
            st.markdown(f"#### {short_list(live_syms) or '(no stocks)'} · {tf} · {strategy.name} · "
                        f"{DIRECTIONS[direction]}")
            st.caption(f"Checks {BROKER} for new bars, evaluates the strategy on each **closed** bar of every stock and, "
                       "if enabled, sends orders to your **paper** account when a stock's target position changes. "
                       "Each stock is traded on its own. Live trading runs in the app's server, so it **keeps running "
                       "when you refresh or close this page**; it stops when you press Stop or close the app itself.")
            if live_ctl_box is not None:
                st.caption("The stocks, order size and other live settings are on the ⚙️ All settings page.")
            for note in strategy.live_notes():
                st.warning(note)
            if blocked:
                st.error(blocked)
            elif skip:
                for s, b in skip.items():
                    st.warning(f"{s} is left out: {b}")

        # Changing any of these pauses the loop; the open trades may belong to something else.
        sig_of = {s: (tf, strat_name, strategy.version(lp[s])) for s in live_syms}
        config_key = (tuple(live_syms), tf, strat_name, tuple(sig_of[s][2] for s in live_syms),
                      (source, *ib_conn().values()) if source == IB else (source, ss.api_key))
        # Changing any of these is picked up at the next closed bar.
        detail_of = {s: (tuple(sorted(lp[s].items())), direction, str(settings), ss.feed, regular, overnight, int(lookback))
                     for s in live_syms}
        if source == IB:
            conn = ib_conn()
            make_clients = lambda: (lambda sess: (sess, sess))(ibkr.connect(**conn))       # noqa: E731
        else:
            key_, secret_ = ss.api_key, ss.api_secret
            make_clients = lambda: (alp.trading_client(key_, secret_), alp.data_client(key_, secret_))  # noqa: E731
        live_cfg = live_engine.Config(
            key=config_key, broker=BROKER, bk=bk, clients=make_clients, strategy=strategy, strat_name=strat_name,
            params=lp, stocks=trade_syms, sig_of=sig_of, detail_of=detail_of, settings=settings, direction=direction,
            tf=tf, intraday=intraday, regular=regular, overnight=overnight, lookback=int(lookback),
            refresh=float(refresh), quote_feed=ss.feed, bar_feed=ibkr.FEED if source == IB else ss.feed,
            order_qty=order_qty, dollars=dollars, sync=bool(sync), place=bool(place), anytime=bool(anytime),
            cushion=float(cushion), reprice=float(reprice), sound=bool(sound), desktop=bool(desktop),
            broker_exits=bool(broker_exits), label=f"{strat_name} on {short_list(trade_syms)} ({tf}) via {BROKER}")

        b1, b2, _ = st.columns([1, 1, 4])
        running = eng.state["running"]
        mismatch = running and eng.state["key"] != config_key
        label = "▶ Start" if not running else ("⟳ Restart" if mismatch else "▶ Running…")
        if b1.button(label, type="primary", width="stretch", disabled=bool(blocked) or (running and not mismatch),
                     key="live_start_btn",
                     help="Grey while live trading is running. Press Stop first to start over."):
            eng.start(live_cfg)
            st.rerun()                                       # redraw the buttons and the banner at once
        if b2.button("■ Stop", width="stretch", disabled=not running, key="live_stop_btn",
                     help="Stop live trading. Open paper positions are left as they are."):
            eng.stop()
            st.rerun()
        if running:
            if mismatch:
                live_paused = "the stocks, timeframe, strategy, model or broker connection changed"
                st.warning("Live trading is paused: the stocks, timeframe, strategy, model or broker connection changed. "
                           "Press Restart to trade the new ones, or change them back.")
            elif blocked:
                live_paused = "this strategy can't trade live with these settings (see the Live paper tab)"
                st.warning("Live trading is paused until the problem above is fixed.")

    # Tell the background engine what this page shows. It keeps the last settings when the page is closed.
    if eng.state["running"]:
        eng.pause(live_paused)
        if not live_paused and live_cfg is not None:
            eng.update(live_cfg)

    def close_pos_chart():
        ss["pos_chart"] = None
        ss["pos_tbl_n"] = ss.get("pos_tbl_n", 0) + 1         # a fresh table, so the same row can be clicked again

    @st.dialog("Position chart", width="large", on_dismiss=close_pos_chart)
    def position_chart(sym: str, cfg):
        """A pop-up chart of one position: price bars, the strategy's lines when it trades this stock, the average
        price paid, and every fill of this stock in the account."""
        lv = eng.state
        pos = next((r for r in lv.get("position_details") or [] if r["Stock"] == sym), None)
        head = st.columns([2, 1, 1, 1, 1])
        head[0].markdown(f"### {sym}")
        if pos:
            pl = pos.get("Unrealized P&L")
            head[1].metric("Shares", f"{pos['Shares']:g}", help="Negative = short.")
            head[2].metric("Avg price", f"{pos['Avg price']:.2f}" if pos.get("Avg price") else "–")
            head[3].metric("Price", f"{pos['Price']:.2f}" if pos.get("Price") else "–")
            head[4].metric("Unrealized P&L", f"${pl:,.2f}" if pl is not None else "–",
                           f"{pos['P&L %']:+.2f}%" if pos.get("P&L %") is not None else None)
        else:
            head[1].caption("No position now.")
        tfs = list(alp.TIMEFRAMES)
        c1, c2, c3 = st.columns([2, 3, 1])
        tf_ = c1.selectbox("Timeframe", tfs, index=tfs.index(cfg.tf) if cfg.tf in tfs else 0, key="pos_chart_tf")
        n_bars = c2.slider("Bars", 50, 1500, 300, step=50, key="pos_chart_bars")
        c3.button("Refresh", key="pos_chart_refresh", help="Download the newest bars again.")
        intra = alp.is_intraday(tf_)
        try:
            _, dc = cfg.clients()
            span = alp.bar_duration(tf_) * n_bars
            start = datetime.now(timezone.utc) - (span * 5.8 if intra else span * 1.6) - timedelta(days=5)
            bars = cfg.bk.fetch_recent(dc, sym, tf_, start, cfg.bar_feed, cfg.regular, cfg.overnight).iloc[-n_bars:]
        except Exception as e:
            st.error(f"Could not download {sym} bars from {cfg.broker}: {alp.error_text(e)}")
            return
        if bars.empty:
            st.info(f"{cfg.broker} returned no {tf_} bars for {sym}.")
            return
        sig_, stops_, targets_ = None, None, None
        if sym in cfg.stocks and tf_ == cfg.tf:                     # show the strategy's own lines and stops
            try:
                p_ = cfg.params[sym]
                sig_ = cfg.strategy.run(bars, **p_)
                r_ = backtest(bars, sig_, replace(cfg.settings, eod_flat=False, warmup=cfg.strategy.warmup(p_)))
                stops_, targets_ = r_.stops, r_.targets
            except Exception as e:
                st.caption(f"Strategy lines not shown: {alp.error_text(e)}")
        fig = build_figure(bars, sig_, None, None, stops_, intra, title=f"{sym} {tf_}", height=620, targets=targets_)
        if pos and pos.get("Avg price"):
            fig.add_hline(y=pos["Avg price"], line_dash="dash", line_color="#6366f1", row=1, col=1,
                          annotation_text=f"Avg {pos['Avg price']:.2f}", annotation_position="top left")
        fills = [o for o in lv.get("history") or [] if o.symbol == sym and o.filled_at and o.filled_avg_price]
        first = bars.index[0]
        fills = [o for o in fills if pd.Timestamp(o.filled_at).tz_convert(first.tz or alp.NY) >= first]
        for side, sym_mark, color in (("buy", "triangle-up", "#16a34a"), ("sell", "triangle-down", "#dc2626")):
            these = [o for o in fills if str(getattr(o.side, "value", o.side)).lower() == side]
            if these:
                t_ = pd.DatetimeIndex([pd.Timestamp(o.filled_at).tz_convert(first.tz or alp.NY) for o in these])
                fig.add_scatter(x=t_.tz_localize(None), y=[float(o.filled_avg_price) for o in these], mode="markers",
                                name=f"{side.title()} fills", row=1, col=1,
                                marker=dict(symbol=sym_mark, size=13, color=color, line=dict(width=1, color="white")),
                                customdata=[[float(o.filled_qty or 0), "app" if alp.is_ours(o) else "by hand"]
                                            for o in these],
                                hovertemplate=side.title() + " %{customdata[0]:g} @ %{y:.2f}<br>%{x}<br>"
                                              "sent %{customdata[1]}<extra></extra>")
        st.plotly_chart(fig, width="stretch", key="pos_chart_fig")
        st.caption(f"{len(bars)} {tf_} bars from {cfg.broker} · triangles are this stock's fills in the account"
                   + (" · dashed line is your average price" if pos else "")
                   + (" · strategy lines are shown because live trading uses this stock and timeframe" if sig_ else ""))

    if live_cfg is not None:
        @st.fragment(run_every=(min(5.0, float(live_cfg.refresh)) if live_engine.THREADED else float(live_cfg.refresh))
                     if eng.state["running"] else live_engine.ACCOUNT_EVERY)
        def live_view():
            lv = eng.state
            if lv["running"] and not live_engine.THREADED:
                eng.poll()                                   # tests: one check per page run
            if lv.get("flatten") and not live_engine.THREADED:
                eng.flatten_step()
            if not lv["running"]:
                if eng.account_due():                        # stopped: the account still refreshes every 60 s
                    eng.refresh_account(live_cfg)
                if st.button("Check account & latest signals", help="Fetch the account and evaluate the strategy once."):
                    eng.poll(live_cfg, act=False)
                elif not lv.get("rows"):
                    st.caption("Stopped. Press Start to begin, or check the latest signals once.")
            acct, positions = lv.get("account"), dict(lv.get("positions") or {})
            if lv["running"] and lv.get("error") and not acct:
                st.error(lv["error"])
            if acct:
                m = st.columns(6)
                m[0].metric("Paper equity", f"${acct['Equity']:,.0f}", help=f"{BROKER} paper account equity.")
                m[1].metric("Buying power", f"${acct['Buying power']:,.0f}", help=f"{BROKER} paper buying power.")
                m[2].metric("Stocks held", f"{sum(1 for s in live_cfg.stocks if positions.get(s))} of "
                            f"{len(live_cfg.stocks)}", help="How many of the stocks on the list have a paper position.")
                m[3].metric("Loop", "running" if lv["running"] else "stopped")
                m[4].metric("Orders", "ON" if (lv["place"] if lv["running"] else place) else "off")
                m[5].metric("Session", lv.get("session") or "–",
                            help="Overnight 8 pm–4 am, pre-market 4–9:30 am, regular 9:30 am–4 pm, after-hours 4–8 pm "
                                 "ET, Sunday evening to Friday evening.")
                at = lv.get("account_at")
                st.caption((lv.get("clock") or "") + (f" · account refreshed {datetime.fromtimestamp(at):%H:%M:%S} "
                                                      f"(every {live_engine.ACCOUNT_EVERY:g} s)" if at else ""))
            if lv.get("account_error"):
                st.warning(f"Could not refresh everything from {BROKER}: {lv['account_error']}")
            details = list(lv.get("position_details") or [])
            pc, sc = st.columns([3, 2])
            pc.markdown(f"**Positions** · all {len(details)} in the {BROKER} paper account")
            if lv.get("flatten"):
                pc.warning(f"Closing all positions: still open {', '.join(lv['flatten'])}. Limit orders first outside "
                           "regular hours, then market orders. See the event log.")
            elif details or ss.get("confirm_close_all"):
                if not ss.get("confirm_close_all"):
                    if pc.button("Close all positions", key="close_all_btn", type="secondary",
                                 help="Stops live trading, cancels every open order and closes every position."):
                        ss["confirm_close_all"] = True
                        st.rerun()
                else:
                    pc.error(f"Close all {len(details)} positions in the {BROKER} paper account? This stops live "
                             "trading and cancels every open order, including orders you placed by hand.")
                    y, n = pc.columns(2)
                    if y.button(f"Yes, close all {len(details)}", key="close_all_yes", type="primary"):
                        ss["confirm_close_all"] = False
                        try:
                            eng.close_all(live_cfg)
                        except Exception as e:
                            st.error(f"Could not close all positions: {alp.error_text(e)}")
                        st.rerun()
                    if n.button("Cancel", key="close_all_no"):
                        ss["confirm_close_all"] = False
                        st.rerun()
            if details:
                picked = pc.dataframe(pd.DataFrame(details), width="stretch", hide_index=True, on_select="rerun",
                                      selection_mode="single-row", key=f"pos_tbl_{ss.get('pos_tbl_n', 0)}",
                                      column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                     for c in ("Avg price", "Price", "Market value", "Unrealized P&L",
                                                               "Today P&L")})
                pc.caption("Click a row to open its chart.")
                rows_ = picked.selection.rows if picked else []
                if rows_ and rows_[0] < len(details) and ss.get("pos_chart") != details[rows_[0]]["Stock"]:
                    ss["pos_chart"] = details[rows_[0]]["Stock"]
                    st.rerun()                                     # the pop-up opens from the full page
            else:
                pc.caption("No open positions.")
            with sc.expander("Account settings", expanded=False):
                cfgs = dict(lv.get("account_settings") or {})
                if cfgs:
                    st.dataframe(pd.DataFrame({"Setting": list(cfgs), "Value": [str(v) for v in cfgs.values()]}),
                                 width="stretch", hide_index=True)
                else:
                    st.caption("Not loaded yet.")
            if not lv["running"] and not lv.get("rows"):
                if lv["log"]:
                    st.code("\n".join(list(lv["log"])[:40]), language=None)
                return
            if lv["running"] and lv.get("waiting"):
                st.info("New settings are waiting. Live trading uses them when the next bar closes.")
            looked = lv.get("looked")
            st.markdown(f"**{len(live_cfg.stocks)} stock{'s' if len(live_cfg.stocks) != 1 else ''}**"
                        + (f" · checked {datetime.fromtimestamp(looked):%H:%M:%S}" if looked else " · first check under way"))
            st.dataframe(pd.DataFrame(list(lv.get("rows") or [])), width="stretch", hide_index=True)
            errors = list(lv["trade_errors"])
            if errors:
                st.markdown(f"**Trade errors** (newest first, with {BROKER}'s full reason)")
                for x in errors[:3]:
                    st.error(f"**{x['Time']} · {x['Stock']} · {x['Order']}**  \n{x['Reason']}")
                if len(errors) > 3:
                    with st.expander(f"All {len(errors)} trade errors"):
                        st.dataframe(pd.DataFrame(errors), width="stretch", hide_index=True)
                if st.button("Clear trade errors", key="live_clear_errors"):
                    lv["trade_errors"].clear()
                    st.rerun()
            cl, co = st.columns([1, 2])
            cl.markdown("**Event log**")
            cl.code("\n".join(list(lv["log"])[:60]) or "(empty)", language=None)
            co.markdown(f"**Trade history** · every order in your {BROKER} paper account, newest first"
                        + (" (Interactive Brokers keeps completed orders for a few days)" if source == IB else ""))
            if lv.get("history_error"):
                co.warning(f"Could not load the trade history from {BROKER}: {lv['history_error']}")
            if lv.get("history") is not None:
                table = alp.orders_table(list(lv["history"]))
                show = co.radio("Show", ["All orders", "Filled only"], horizontal=True, key="live_history_show",
                                label_visibility="collapsed")
                if show == "Filled only":
                    table = table[table.Filled.fillna(0) > 0]
                if len(table):
                    co.dataframe(table, width="stretch", height=420, hide_index=True)
                    co.caption(f"{len(table)} orders. At most the 500 most recent are shown.")
                else:
                    co.caption("No orders yet.")

        with live_main:
            live_view()
        if ss.get("pos_chart"):
            position_chart(ss["pos_chart"], live_cfg)


@st.fragment(run_every=2.0)
def live_banner():
    """Pinned across the top of every tab: is live trading running right now? Also pops up each trade event."""
    color, head, text = live_status()
    st.markdown(f'<div class="live-banner" style="background:{color}"><b>{head}</b><br>{html.escape(text)}</div>',
                unsafe_allow_html=True)
    events = list(eng.state["events"])
    newest = events[-1]["id"] if events else 0
    if "event_seen" not in ss:                                # a fresh page: don't replay old events
        ss["event_seen"] = newest
    for e in events:
        if e["id"] > ss["event_seen"]:
            st.toast(f"**{e['time']}** · {e['text']}", icon=ICONS.get(e["kind"]),
                     duration="infinite" if e["kind"] == "error" else "long")
    ss["event_seen"] = max(ss["event_seen"], newest)


with live_banner_box:
    live_banner()


# =========================================================================== train tab
with tab_train:
    if not strategy.trainable:
        st.info("Training is for the LSTM. Pick Category 'Machine learning' and Strategy 'LSTM high/low'.")
    elif source != "Alpaca" or not keys_ok():
        st.info(f"Training needs Alpaca keys and the Alpaca data source ({WHERE}).")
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
        live_now = ss.live["running"] and set(ss.live["key"][0]) & set(want) and "LSTM" in ss.live["key"][2]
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
        if source != "Demo (synthetic)":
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

with tab_sports:
    sports_page.render()

prof.flush()
