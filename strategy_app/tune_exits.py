"""Find the best global stop loss and take profit for every saved strategy, with a Monte Carlo test.

For each strategy file in strategy_settings/ (the strategy, its inputs, direction and exits as saved by the app):
  1. Run the strategy on a basket of stocks over the last year (5-minute bars) or the last 3 months (1-minute bars),
     once for every pair of global stop loss % and take profit % in the grid (and with both off).
  2. Split time into a tuning part (first 70 %) and a later check part (last 30 %).
  3. Monte Carlo on the tuning part: resample (stock, week) blocks of trade results 2,000 times with replacement, and
     for each draw find each pair's average result per block. A pair is chosen for having the best median result,
     among pairs that beat "both off" in at least 70 % of the draws.
  4. Check the chosen pair on the later part it never saw, and again with 5 bp slippage per side (tight stops are
     sensitive to fill costs). Only pairs that still beat "both off" in both checks are applied.

Run:  python tune_exits.py                 (all strategies, prints a table and writes tune_exits_results.csv)
      python tune_exits.py --apply         (also writes the chosen settings into each strategy's file)
      python tune_exits.py --only "Kalman trend"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import combine as cb                       # noqa: E402
import data as alp                         # noqa: E402
import profiles                            # noqa: E402
import store                               # noqa: E402
from engine import Settings, backtest      # noqa: E402
from strategies import REGISTRY            # noqa: E402

STOPS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]               # 0 = off
TARGETS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
BASKET_5MIN = ["MRNA", "BE", "CRDO", "NBIS", "IREN", "LITE", "SNDK", "ALAB", "CRWV", "COHR", "MRVL", "SMCI", "INTC",
               "MSTR", "MU", "APP", "COIN", "AMD", "HOOD", "NVDA", "TSLA", "PLTR"]
BASKET_1MIN = ["SPY", "QQQ", "NVDA", "TSLA", "AMD", "PLTR", "MU", "CRWV", "GME", "COIN", "MSTR", "SMCI"]
DRAWS, MIN_WIN, TUNE_SHARE = 2000, 0.70, 0.70
SLIP_CHECK_BPS = 5.0


# ---------------------------------------------------------------------- the strategy, as the app builds it
def raw_params(strategy, saved: dict) -> dict:
    out = {}
    for p in strategy.params:
        v = saved.get(f"p::{strategy.name}::{p.name}", p.default)
        out[p.name] = int(v) if p.kind == "int" else (float(v) if p.kind == "float" else v)
    return out


def build(path: Path):
    """(strategy, params resolved for a symbol, Settings without the global exits, timeframe, saved values)."""
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    name, saved = doc["strategy"], doc["settings"]
    if " + " in name and name not in REGISTRY:
        a_name, b_name = name.split(" + ", 1)
        first, second = REGISTRY[a_name], REGISTRY[b_name]
        strategy = cb.Combined(first, second)
        raw = {"a": raw_params(first, saved), "b": raw_params(second, saved),
               "mode": saved.get("combo_mode", cb.MODES[0]), "window": int(saved.get("combo_window", 5)),
               "exit_when": saved.get("combo_exit", cb.EXITS[0]), "stops_from": saved.get("combo_stops", cb.STOPS_FROM[0])}
    else:
        strategy = REGISTRY[name]
        raw = raw_params(strategy, saved)
    dir_key = f"dir::{strategy.name}"
    g = lambda k, d: saved.get(f"risk::{k}", d)                                    # noqa: E731
    tf = saved.get("tf", "5 Min")
    settings = Settings(start_equity=float(g("start_equity", 100_000.0)), direction=saved.get(dir_key, "long"),
                        sizing=g("sizing", "percent_equity"), percent_equity=float(g("pct", 100)),
                        risk_percent=float(g("risk", 1.0)), stop=g("stop", "none"), stop_atr_mult=float(g("stop_mult", 2.0)),
                        stop_atr_len=int(g("stop_len", 14)), stop_pct=float(g("stop_pct", 2.0)), target=g("target", "none"),
                        target_pct=float(g("target_pct", 4.0)), target_atr_mult=float(g("target_mult", 4.0)),
                        max_bars=int(g("max_bars", 0)), slippage_bps=float(g("slippage", 1.0)),
                        commission_per_share=float(g("commission", 0.0)), fractional=bool(g("fractional", False)),
                        eod_flat=bool(g("eod_flat", False)) and alp.is_intraday(tf))
    sx = saved.get(f"sx::{strategy.name}", saved.get(f"sx::{name}", True))
    return strategy, raw, settings, tf, bool(sx), saved


def settings_for(strategy, raw, settings, use_strat_exits, symbol):
    params = strategy.resolve(raw, symbol)
    s = settings
    if use_strat_exits:
        base_exit = dict(stop="none", target="none", max_bars=0, time_exit_at_close=False)
        s = replace(s, **{**base_exit, **strategy.exits(params)})
    return params, replace(s, warmup=strategy.warmup(params))


# ---------------------------------------------------------------------- bars
def bars_for(symbol: str, tf: str) -> pd.DataFrame:
    if tf == "1 Min":
        path = store.path_for((symbol, "1 Min", "sip"))
        if not path.exists():
            return pd.DataFrame()
        df = store.read(path)
        start = df.index.max() - pd.Timedelta(days=92)
    else:
        path = store.path_for((symbol, "5 Min", "iex"))
        if not path.exists():
            return pd.DataFrame()
        df = store.read(path)
        start = df.index.max() - pd.Timedelta(days=365)
    df = df[df.index >= start]
    t = df.index.hour * 60 + df.index.minute
    return df[(t >= 570) & (t < 960)]                                                   # regular hours, as saved


# ---------------------------------------------------------------------- one strategy on one stock, every pair
def one_stock(job):
    path, symbol, stops, targets, slip = job if len(job) == 5 else (*job, STOPS, TARGETS, None)
    strategy, raw, settings, tf, sx, _ = build(Path(path))
    if slip is not None:
        settings = replace(settings, slippage_bps=slip)
    df = bars_for(symbol, "1 Min" if tf == "1 Min" else "5 Min")
    if len(df) < 500:
        return symbol, None, "not enough bars"
    t0 = time.time()
    try:
        params, s = settings_for(strategy, raw, settings, sx, symbol)
        sig = strategy.run(df, **params)
    except Exception as e:                                       # e.g. a model that does not exist for this stock
        return symbol, None, f"{type(e).__name__}: {e}"[:200]
    rows = []
    for sl in stops:
        for tp in targets:
            r = backtest(df, sig, replace(s, global_stop_pct=sl, global_target_pct=tp))
            tr = r.trades
            if len(tr):
                rows.append(pd.DataFrame({"sl": sl, "tp": tp, "exit_time": pd.DatetimeIndex(tr.exit_time),
                                          "ret": tr.return_pct.to_numpy(), "why": tr.exit_reason.to_numpy()}))
            else:
                rows.append(pd.DataFrame({"sl": [sl], "tp": [tp], "exit_time": [pd.NaT], "ret": [np.nan],
                                          "why": [""]}))
    out = pd.concat(rows, ignore_index=True)
    out["symbol"] = symbol
    return symbol, out, f"{time.time() - t0:.0f} s"


# ---------------------------------------------------------------------- Monte Carlo choice
def choose(trades: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp, seed=7):
    """Monte Carlo over (stock, week) blocks. Returns a summary dict."""
    pairs = [(sl, tp) for sl in STOPS for tp in TARGETS]
    t = trades.dropna(subset=["exit_time"]).copy()
    cut = first + (last - first) * TUNE_SHARE
    t["block"] = t.symbol + "|" + t.exit_time.dt.tz_convert(alp.NY).dt.strftime("%G-%V")
    t["tune"] = t.exit_time < cut
    # block x pair matrix of summed trade returns (a week with no trades counts as 0)
    def matrix(part):
        m = part.pivot_table(index="block", columns=["sl", "tp"], values="ret", aggfunc="sum", fill_value=0.0)
        return m.reindex(columns=pd.MultiIndex.from_tuples(pairs, names=["sl", "tp"]), fill_value=0.0)
    tune, later = matrix(t[t.tune]), matrix(t[~t.tune])
    if len(tune) < 10:
        return None
    rng = np.random.default_rng(seed)
    a = tune.to_numpy()
    idx = rng.integers(0, len(a), size=(DRAWS, len(a)))
    means = a[idx].mean(axis=1)                                     # draws x pairs
    base = means[:, 0]                                              # (0, 0) is the first pair: both off
    win = (means > base[:, None]).mean(axis=0)
    med = np.median(means, axis=0)
    ok = win >= MIN_WIN
    ok[0] = False
    best = int(np.argmax(np.where(ok, med, -np.inf))) if ok.any() else 0
    later_mean = later.mean(axis=0).to_numpy() if len(later) else np.zeros(len(pairs))
    tr_best = t[(t.sl == pairs[best][0]) & (t.tp == pairs[best][1])]
    tr_base = t[(t.sl == 0) & (t.tp == 0)]
    return {"pair": pairs[best], "found": bool(ok.any()), "win_share": float(win[best]),
            "tune_base": float(med[0]), "tune_best": float(med[best]),
            "later_base": float(later_mean[0]), "later_best": float(later_mean[best]),
            "later_blocks": int(len(later)), "tune_blocks": int(len(tune)),
            "trades_base": int(len(tr_base)), "trades_best": int(len(tr_best)),
            "win_rate_base": float((tr_base.ret > 0).mean() * 100) if len(tr_base) else np.nan,
            "win_rate_best": float((tr_best.ret > 0).mean() * 100) if len(tr_best) else np.nan,
            "sum_base": float(tr_base.ret.sum()), "sum_best": float(tr_best.ret.sum()),
            "exits_best": tr_best.why.value_counts().to_dict(),
            "top": sorted(((float(med[i]), float(win[i]), pairs[i]) for i in range(len(pairs))), reverse=True)[:5]}


def tune(path: Path, workers: int):
    strategy, raw, settings, tf, sx, saved = build(path)
    basket = list(BASKET_1MIN if tf == "1 Min" else BASKET_5MIN)
    own = str(saved.get("symbol", "")).upper()
    if own and own not in basket and bars_for(own, "1 Min" if tf == "1 Min" else "5 Min").shape[0] > 500:
        basket.append(own)
    parts, notes = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for symbol, out, note in pool.map(one_stock, [(str(path), s) for s in basket]):
            notes[symbol] = note
            if out is not None:
                parts.append(out)
    if not parts:
        return strategy.name, tf, None, notes
    trades = pd.concat(parts, ignore_index=True)
    trades["exit_time"] = pd.to_datetime(trades.exit_time, utc=True)       # stocks without trades leave NaT
    ts = trades.exit_time.dropna()
    res = choose(trades, ts.min(), ts.max()) if len(ts) else None
    if res:
        res["stocks"] = len(parts)
        sl, tp = res["pair"]
        if res["found"] and res["later_best"] > res["later_base"]:              # the slippage check
            with ProcessPoolExecutor(max_workers=workers) as pool:
                hi = [o for _, o, _ in pool.map(one_stock, [(str(path), s, [0.0, sl], [0.0, tp], SLIP_CHECK_BPS)
                                                            for s in basket]) if o is not None]
            h = pd.concat(hi, ignore_index=True)
            h["exit_time"] = pd.to_datetime(h.exit_time, utc=True)
            cut = h.exit_time.min() + (h.exit_time.max() - h.exit_time.min()) * TUNE_SHARE
            off, best = h[(h.sl == 0) & (h.tp == 0)], h[(h.sl == sl) & (h.tp == tp)]
            res["slip_all"] = (float(off.ret.sum()), float(best.ret.sum()))
            res["slip_later"] = (float(off[off.exit_time >= cut].ret.sum()), float(best[best.exit_time >= cut].ret.sum()))
            res["slip_ok"] = res["slip_all"][1] > res["slip_all"][0] and res["slip_later"][1] > res["slip_later"][0]
    return strategy.name, tf, res, notes


def apply(path: Path, sl: float, tp: float):
    """Write the chosen global stop loss / take profit into the strategy's file. Everything else is kept."""
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    s = doc["settings"]
    s["risk::gsl_on"], s["risk::gtp_on"] = sl > 0, tp > 0
    if sl > 0:
        s["risk::gsl_pct"] = sl
    if tp > 0:
        s["risk::gtp_pct"] = tp
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    files = sorted(p for p in profiles.FOLDER.glob("*.json") if p.name != "last_used.json")
    rows = []
    for path in files:
        name = json.loads(path.read_text(encoding="utf-8-sig"))["strategy"]
        if a.only and a.only != name:
            continue
        t0 = time.time()
        name, tf, res, notes = tune(path, a.workers)
        bad = {k: v for k, v in notes.items() if not v.endswith(" s")}
        if res is None:
            print(f"{name} [{tf}]: no result. {bad}", flush=True)
            rows.append({"strategy": name, "tf": tf, "applied": False, "note": f"no trades or no data {bad}"})
            continue
        sl, tp = res["pair"]
        helps_later = res["later_best"] > res["later_base"]
        use = res["found"] and helps_later and res.get("slip_ok", False)
        if a.apply and use:
            apply(path, sl, tp)
        rows.append({"strategy": name, "tf": tf, "stocks": res["stocks"], "stop_loss_%": sl or "off",
                     "take_profit_%": tp or "off", "beats_off_in_draws_%": round(res["win_share"] * 100),
                     "tune_off": round(res["tune_base"], 2), "tune_best": round(res["tune_best"], 2),
                     "later_off": round(res["later_base"], 2), "later_best": round(res["later_best"], 2),
                     "trades_off": res["trades_base"], "trades_best": res["trades_best"],
                     "win_rate_off": round(res["win_rate_base"], 1), "win_rate_best": round(res["win_rate_best"], 1),
                     "total_ret_off": round(res["sum_base"], 1), "total_ret_best": round(res["sum_best"], 1),
                     "exits_best": res["exits_best"], "top5": res["top"], "applied": bool(a.apply and use),
                     "slip_5bp_total_off_best": res.get("slip_all"), "slip_5bp_later_off_best": res.get("slip_later"),
                     "note": "" if use else ("no pair beat 'off' often enough" if not res["found"]
                                             else "did not help on the later check period" if not helps_later
                                             else f"not better with {SLIP_CHECK_BPS:g} bp slippage"),
                     "skipped_stocks": bad, "seconds": round(time.time() - t0)})
        r = rows[-1]
        pd.DataFrame(rows).to_csv(HERE / "tune_exits_results.csv", index=False)
        print(f"{name} [{tf}] SL {r['stop_loss_%']} TP {r['take_profit_%']} | tune {r['tune_off']} -> "
              f"{r['tune_best']} | later {r['later_off']} -> {r['later_best']} | {r['note'] or 'APPLY'} "
              f"| {r['seconds']} s {bad or ''}", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "tune_exits_results.csv", index=False)


if __name__ == "__main__":
    main()
