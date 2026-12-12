"""The 🏈 Sports lead-lag tab: collect sportsbook odds and Kalshi prices side by side, and show which one leads."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

import settings as app_settings
import sports

ss = st.session_state
DEFAULT_LEAGUES = ["NFL", "NBA", "NHL", "College football", "College basketball (men)"]


def render():
    col = sports.collector()
    st.markdown("### 🏈 Sportsbooks vs Kalshi: who leads?")
    st.caption("Records the moneyline odds of the US sportsbooks (The Odds API) and Kalshi's game-winner prices at the "
               "same moments, then measures which market moves first. Nothing is traded here: NFL Lines Lab's "
               "**Measured lead-lag** strategy ([open NFL Lines Lab](http://127.0.0.1:5001/tuning)) trades NFL "
               "games on Kalshi with the result, in paper mode until you switch it.")

    key = app_settings.load()["odds"]["api_key"]
    with st.expander("The Odds API key", expanded=not key):
        st.markdown("A free key from [the-odds-api.com](https://the-odds-api.com) gives 500 credits a month. "
                    "Each snapshot of one league costs 1 credit; listing games is free. The key is shared with NFL "
                    "Lines Lab (saved in nfl_lines_lab/.env and settings.toml, both kept out of git), so both "
                    "apps spend the same 500 credits; the collector paces itself on what is left.")
        new = st.text_input("API key", value="", type="password", key="odds_api_key",
                            placeholder="saved" if key else "paste your key")
        if st.button("Save key", key="odds_save_btn", disabled=not new.strip()):
            app_settings.save_odds_key(new)
            st.success("Saved for both apps.")
            st.rerun()
    if not key:
        st.info("Add your Odds API key above to start.")
    elif sports.resume(key):
        st.toast("Sports collector started again (it was running when the app last closed).")

    leagues = st.multiselect("Leagues", list(sports.LEAGUES), default=ss.get("sports_leagues", DEFAULT_LEAGUES),
                             key="sports_leagues", help="Only leagues with a game in the next 24 hours, or in progress, "
                                                        "use credits.")
    b1, b2, b3, _ = st.columns([1, 1, 1.4, 2])
    running = col.state["running"]
    if b1.button("▶ Start collecting", key="sports_start", disabled=running or not key or not leagues,
                 type="primary" if not running else "secondary",
                 help="Runs in the app's server: it keeps collecting when this page is closed, until you press Stop. "
                      "It starts again by itself when the app is restarted."):
        col.start(sports.CollectConfig(key=key, leagues=list(leagues)))
        st.rerun()
    if b2.button("■ Stop", key="sports_stop", disabled=not running):
        col.stop()
        st.rerun()
    if b3.button("📸 One snapshot now", key="sports_once", disabled=not key or not leagues,
                 help="Take a snapshot of every chosen league right away (1 credit each)."):
        col.cfg = col.cfg or sports.CollectConfig(key=key, leagues=list(leagues))
        for lg in leagues:
            try:
                col.log(col.snapshot(lg))
            except Exception as e:
                col.log(f"{lg}: {e}")
                st.error(f"{lg}: {e}")
        st.rerun()

    @st.fragment(run_every=15.0)
    def status():
        s = col.state
        n = sports.counts()
        q = s.get("quota") or {}
        m = st.columns(5)
        m[0].metric("Collecting", "yes" if s["running"] else "no")
        m[1].metric("Credits left", q.get("remaining") or "–", help="The Odds API credits left this month.")
        m[2].metric("Snapshots", n["snapshots"])
        m[3].metric("Games", n["games"])
        m[4].metric("Matched on Kalshi", n["matched"], help="Games found on both the books and Kalshi.")
        if s.get("error"):
            st.warning(s["error"])
        nxt = {lg: datetime.fromtimestamp(t).strftime("%a %H:%M") for lg, t in s.get("next", {}).items()}
        if s["running"] and nxt:
            st.caption("Next snapshot: " + " · ".join(f"{lg} {t}" for lg, t in nxt.items()))
        with st.expander("Collection log"):
            st.code("\n".join(s["log"][:80]) or "(empty)", language=None)
    status()

    st.divider()
    st.markdown("#### Who leads")
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    lg = c1.selectbox("League", ["All"] + list(sports.LEAGUES), key="sports_an_league")
    window = c2.number_input("Window (min)", 5, 120, 30, step=5, key="sports_window",
                             help="How far before and after each bookmaker change Kalshi's price is compared.")
    gap = c3.number_input("Trade when gap ≥ (cents)", 1, 20, 3, key="sports_gap",
                          help="Trading test: buy the cheaper side on Kalshi when the books' fair price differs from "
                               "Kalshi's price by at least this much.")
    if c4.button("Analyse", key="sports_analyse", type="primary",
                 help="Reads Kalshi's 1-minute price history for every matched game (free) and runs the three tests."):
        with st.spinner("Reading Kalshi's price history and comparing…"):
            ss["sports_result"] = sports.analyse(None if lg == "All" else lg, window=int(window), min_gap=gap / 100)
    a = ss.get("sports_result")
    if a is None:
        st.caption("Press Analyse once some snapshots are saved. Every snapshot adds data; a few days of games give a "
                   "first answer.")
        return
    for note in a.notes[:5]:
        st.caption(note)
    if len(a.summary):
        st.dataframe(a.summary, width="stretch", hide_index=True)
        st.caption("**Kalshi closed % / Books closed %**: when the two disagreed at a snapshot, the share of the gap "
                   "each side closed by the next snapshot. The side that closes the gap is following the other. "
                   "**Kalshi moved before / after**: when a bookmaker changed its price, how far Kalshi had already "
                   f"moved the same way in the {int(window)} minutes before, and how far it moved in the "
                   f"{int(window)} minutes after. **Kalshi closes in N min**: share of the gap Kalshi closed within "
                   "N minutes of a snapshot.")
    if len(a.trades):
        t = a.trades
        st.markdown("**Trading test** (Kalshi taker fees included, nothing is sent)")
        rows = []
        for colname in [c for c in t.columns if c.startswith("pnl_")]:
            x = t[colname].dropna()
            if len(x):
                rows.append({"Exit": colname.replace("pnl_", "after ").replace("after result", "at the result"),
                             "Trades": len(x), "Avg profit (cents / contract)": round(x.mean() * 100, 2),
                             "Win rate %": round((x > 0).mean() * 100, 1), "Total ($ per contract)": round(x.sum(), 2)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        with st.expander(f"All {len(t)} test trades"):
            st.dataframe(t, width="stretch", hide_index=True)
    if len(a.events):
        with st.expander(f"{len(a.events)} bookmaker price changes"):
            st.dataframe(a.events.drop(columns=["prev_changed"], errors="ignore"), width="stretch", hide_index=True)
