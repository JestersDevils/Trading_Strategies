"""The global stop loss and take profit close every trade, on top of the strategy's own exits.

Run:  python strategy_app/tests/test_global_exits.py   (or pytest)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import Settings, backtest          # noqa: E402
from strategies import Signals                 # noqa: E402


def bars(closes, wick=0.2):
    ix = pd.date_range("2026-01-05 09:30", periods=len(closes), freq="5min", tz="America/New_York")
    c = pd.Series(closes, index=ix, dtype=float)
    o = c.shift(1).fillna(c.iloc[0])
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + wick, "low": np.minimum(o, c) - wick, "close": c,
                         "volume": 1.0})


def sig(df, entry_at, exit_at=None, short=False):
    e = pd.Series(np.arange(len(df)) == entry_at, index=df.index)
    x = pd.Series(np.arange(len(df)) == (exit_at if exit_at is not None else -1), index=df.index)
    return Signals(entry=x, exit=e) if short else Signals(entry=e, exit=x)


def run(df, sg, **kw):
    return backtest(df, sg, Settings(start_equity=10_000, slippage_bps=0, **kw))


def test_take_profit_closes_a_winner_before_it_gives_the_gain_back():
    # up 5 % and back down: without a take profit the strategy exit gives it all back
    df = bars([100, 100, 101, 102, 103, 104, 105, 103, 101, 99, 98, 98])
    plain = run(df, sig(df, 1, 10))
    tp = run(df, sig(df, 1, 10), global_target_pct=3.0)
    assert plain.trades.exit_reason.tolist() == ["signal"] and plain.trades.pnl.iloc[0] < 0
    t = tp.trades.iloc[0]
    assert t.exit_reason == "global target" and abs(t.exit_price - 103.0) < 1e-9, t       # 100 (fill) + 3 %
    assert tp.trades.pnl.iloc[0] > 0


def test_stop_loss_and_the_strategy_target_whichever_comes_first():
    df = bars([100, 100, 99.5, 99, 98.5, 97, 96, 96])
    t = run(df, sig(df, 1), global_stop_pct=1.5).trades.iloc[0]
    assert t.exit_reason == "global stop" and abs(t.exit_price - 98.5) < 1e-9, t
    # the strategy's own (looser) 4 % stop is still there, but the tighter global one is hit first
    t2 = run(df, sig(df, 1), stop="percent", stop_pct=4.0, global_stop_pct=1.5).trades.iloc[0]
    assert t2.exit_reason == "global stop"
    # a tighter strategy stop wins over a looser global one
    t3 = run(df, sig(df, 1), stop="percent", stop_pct=1.0, global_stop_pct=3.0).trades.iloc[0]
    assert t3.exit_reason == "stop" and abs(t3.exit_price - 99.0) < 1e-9
    # the strategy's own exit signal still closes the trade when it comes first
    t4 = run(df, sig(df, 1, 2), global_stop_pct=5.0, global_target_pct=5.0).trades.iloc[0]
    assert t4.exit_reason == "signal"


def test_shorts_and_the_levels_shown_on_the_chart():
    df = bars([100, 100, 99, 98, 97, 96, 95, 95])
    r = run(df, sig(df, 1, short=True), direction="short", global_stop_pct=2.0, global_target_pct=3.0)
    t = r.trades.iloc[0]
    assert t.side == "short" and t.exit_reason == "global target" and abs(t.exit_price - 97.0) < 1e-9, t
    held = r.position != 0
    assert np.allclose(r.stops[held], 102.0) and np.allclose(r.targets[held], 97.0)


def test_off_by_default_and_unchanged_results():
    df = bars(list(100 + np.sin(np.arange(200) / 5) * 3))
    rng = np.random.default_rng(1)
    e = pd.Series(rng.random(len(df)) < 0.05, index=df.index)
    x = pd.Series(rng.random(len(df)) < 0.05, index=df.index)
    a = backtest(df, Signals(entry=e, exit=x), Settings())
    b = backtest(df, Signals(entry=e, exit=x), Settings(global_stop_pct=0.0, global_target_pct=0.0))
    assert a.trades.equals(b.trades) and a.equity.equals(b.equity)


def test_the_sidebar_switches_reach_the_backtest_and_are_saved():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_profiles import Lab, ok, put, current
    import json
    import profiles
    with Lab() as lab:
        at = lab.app()
        put(at, "source", "Demo (synthetic)")
        def reasons():
            return " ".join(" ".join(map(str, d.value[c])) for d in at.dataframe for c in d.value.columns
                            if "exit" in str(c).lower() and ("reason" in str(c).lower() or str(c) == "Exit"))
        assert "global" not in reasons()
        put(at, "risk::gtp_on", True)
        put(at, "risk::gtp_pct", 0.3)
        put(at, "risk::gsl_on", True)
        put(at, "risk::gsl_pct", 0.4)
        ok(at.run())
        assert "global target" in reasons() and "global stop" in reasons(), reasons()[:300]
        saved = json.loads(profiles.path_for(current(at).name).read_text(encoding="utf-8"))["settings"]
        assert saved["risk::gtp_on"] is True and saved["risk::gtp_pct"] == 0.3 and saved["risk::gsl_pct"] == 0.4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
