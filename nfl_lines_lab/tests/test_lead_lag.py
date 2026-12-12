"""The Measured lead-lag strategy: reading Strategy Lab's hand-off files, trading the gap, and the holding-time exits.

    python -m pytest nfl_lines_lab/tests
"""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflbet import db  # noqa: E402
from nflbet.config import Config  # noqa: E402
from nflbet.trading import engine, leadlag, strategies  # noqa: E402

NOW = datetime.now(timezone.utc)
KICKOFF = (NOW + timedelta(hours=5)).isoformat()


def iso(minutes_ago):
    return (NOW - timedelta(minutes=minutes_ago)).isoformat()


def contract(ticker, team, bid, ask):
    return {"ticker": ticker, "kind": "game", "team": team, "strike": None, "volume": 5000, "yes_bid": bid,
            "yes_ask": ask, "yes_bid_size": 500, "yes_ask_size": 500, "game_id": "g1", "pair": ("KC", "BUF"),
            "time": None}


class LeadLagTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        self.sports = tmp / "sports_data"
        self.sports.mkdir()
        self.patches = [mock.patch.object(Config, "DB_PATH", tmp / "nfl.db"),
                        mock.patch.dict(os.environ, {"SPORTS_DATA_DIR": str(self.sports)})]
        for p in self.patches:
            p.start()
        db.init_db()
        self.games = {"g1": {"id": "g1", "home": "KC", "away": "BUF", "kickoff": KICKOFF}}

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def write(self, leader="Sportsbooks lead", best=15, books_age=5, kc=0.60, days_old=1):
        (self.sports / "lead_lag.json").write_text(json.dumps({"NFL": {
            "computed_at": (NOW - timedelta(days=days_old)).isoformat(), "min_gap": 0.03,
            "phases": {"pre": {"leader": leader, "snapshots": 40, "games": 12, "best_hold_min": best,
                               "test": {"15": {"trades": 20, "avg_cents": 1.2, "win_share": 0.6}}}}}}))
        (self.sports / "latest_books.json").write_text(json.dumps({"NFL": {"snap_ts": iso(books_age), "games": [
            {"event_id": "e1", "commence": KICKOFF, "home": "Kansas City Chiefs", "away": "Buffalo Bills",
             "fair": {"Kansas City Chiefs": kc, "Buffalo Bills": round(1 - kc, 4)}, "books": 8,
             "last_change": iso(6)}]}}))

    def env(self, contracts):
        return {"contracts": {c["ticker"]: c for c in contracts}, "games": self.games, "model_p": {}, "market": {},
                "fee_take": 0.07, "fee_make": 0.0175, "news": {}, "hist": {}}

    def cfg(self, **over):
        return {**strategies.settings()["lead_lag"], "enabled": True, **over}

    def test_reads_hand_off_files(self):
        self.write()
        v = leadlag.verdict()
        self.assertEqual(v["leader"], "Sportsbooks lead")
        self.assertEqual(v["best_hold_min"], 15)
        bk = leadlag.books()
        g = bk["games"][frozenset(("KC", "BUF"))]
        self.assertAlmostEqual(g["KC"], 0.60)
        self.assertEqual(g["books"], 8)
        self.assertIn("Sportsbooks lead", leadlag.status(self.cfg()))
        self.assertIsNone(leadlag.verdict("NBA"))

    def test_strategy_lab_writes_what_this_app_reads(self):
        import pandas as pd
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "strategy_app"))
        import sports
        with mock.patch.object(sports, "FOLDER", self.sports):
            game = {"id": "e1", "commence_time": KICKOFF, "home_team": "Kansas City Chiefs", "away_team": "Buffalo Bills",
                    "bookmakers": [{"key": b, "markets": [{"key": "h2h", "last_update": iso(9), "outcomes": [
                        {"name": "Kansas City Chiefs", "price": 1.60}, {"name": "Buffalo Bills", "price": 2.40}]}]}
                        for b in ("dk", "fd", "mgm")]}
            sports.write_latest("NFL", [game], NOW)
            a = sports.Analysis()
            a.summary = pd.DataFrame([{"League": "NFL", "Phase": "before the game", "Snapshots": 30, "Games": 9,
                                       "Leader": "Sportsbooks lead"}])
            a.trades = pd.DataFrame({"league": ["NFL"] * 6, "live": [False] * 6,
                                     "pnl_15m": [0.02, 0.01, 0.03, -0.01, 0.02, 0.01], "pnl_30m": [-0.01] * 6})
            sports.save_verdicts(a, (15, 30), 0.03)
        v = leadlag.verdict()
        self.assertEqual((v["leader"], v["games"], v["best_hold_min"]), ("Sportsbooks lead", 9, 15))
        self.assertEqual(v["test"]["15"]["trades"], 6)
        g = leadlag.books()["games"][frozenset(("KC", "BUF"))]
        self.assertAlmostEqual(g["KC"], 0.6, places=3)                # 1/1.6 and 1/2.4 with the margin removed
        self.assertEqual(g["books"], 3)

    def test_buys_the_cheap_side_only_while_books_lead(self):
        self.write()
        kc = contract("KXNFLGAME-X-KC", "KC", 0.53, 0.54)        # books 60c, Kalshi asks 54c -> buy YES
        buf = contract("KXNFLGAME-X-BUF", "BUF", 0.45, 0.46)     # books 40c, Kalshi bid 45c -> buy NO
        out = strategies.run_lead_lag(self.cfg(), self.env([kc, buf]))
        sides = {(o["ticker"], o["side"]) for o in out if o["edge"] >= o["min_edge"]}
        self.assertEqual(sides, {("KXNFLGAME-X-KC", "YES"), ("KXNFLGAME-X-BUF", "NO")})
        self.assertTrue(all(o["hold_min"] == 15 and not o["needs_model"] for o in out))
        self.write(leader="Kalshi leads")
        self.assertEqual(strategies.run_lead_lag(self.cfg(), self.env([kc, buf])), [])
        self.assertTrue(strategies.run_lead_lag(self.cfg(require_lead=0), self.env([kc, buf])))
        self.write(days_old=30)                                    # measurement too old
        self.assertEqual(strategies.run_lead_lag(self.cfg(), self.env([kc, buf])), [])
        self.write(books_age=60)                                   # sportsbook snapshot too old
        self.assertEqual(strategies.run_lead_lag(self.cfg(), self.env([kc, buf])), [])

    def test_hold_exits_in_paper(self):
        self.write(best=30)
        strategies.set_enabled("lead_lag", True)
        eng = engine.Engine()
        eng.games = self.games
        eng.contracts = {c["ticker"]: c for c in (contract("T-OLD", "KC", 0.55, 0.56), contract("T-NEW", "KC", 0.55, 0.56),
                                                  contract("T-CAUGHT", "KC", 0.60, 0.62))}
        eng.env = self.env(list(eng.contracts.values()))
        with db.connect() as cx:
            for t, mins, strat in (("T-OLD", 40, "lead_lag"), ("T-NEW", 5, "lead_lag"), ("T-CAUGHT", 5, "lead_lag")):
                cx.execute("INSERT INTO paper_positions(ticker, side, game_id, kind, team, strike, description, count, "
                           "cost, fees, opened_at, strategy) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                           (t, "YES", "g1", "game", "KC", None, t, 10, 5.4, 0.2, iso(mins), strat))
        s = eng.settings()
        done = eng.run_hold_exits(s, eng.portfolio())
        closed = {r["ticker"] for r in done}
        self.assertEqual(closed, {"T-OLD", "T-CAUGHT"})           # held 40 > 30 min; mid 61c >= books 60c
        whys = [r["why"] for r in db.query("SELECT why FROM trade_orders WHERE description LIKE 'CLOSE %' ORDER BY id")]
        self.assertTrue(any("hold of 30 min" in w for w in whys))
        self.assertTrue(any("caught up" in w for w in whys))
        left = {p["ticker"] for p in eng.portfolio()["positions"]}
        self.assertEqual(left, {"T-NEW"})


if __name__ == "__main__":
    unittest.main()
