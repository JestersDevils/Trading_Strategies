"""What Strategy Lab's Sports lead-lag tab measured, for the "Measured lead-lag" strategy.

Strategy Lab (strategy_app/, same repo) collects sportsbook odds and Kalshi prices side by side and writes two files in
strategy_app/sports_data/ (set SPORTS_DATA_DIR to use another folder):
  lead_lag.json      per league and phase: who leads, and its trading test per holding time
  latest_books.json  per league: the books' consensus fair win chance for every game at the latest snapshot
Both are plain JSON written atomically, so reading them never blocks or breaks the other app.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .. import teams
from ..config import BASE_DIR

LEAGUE = "NFL"
BOOKS_LEAD = "Sportsbooks lead"


def folder() -> Path:
    env = os.getenv("SPORTS_DATA_DIR", "").strip()
    return Path(env) if env else BASE_DIR.parent / "strategy_app" / "sports_data"


def _read(name):
    try:
        return json.loads((folder() / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _when(text):
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def verdict(league=LEAGUE, phase="pre"):
    """-> {leader, snapshots, games, test, best_hold_min, computed_at, age_days} or None when nothing is measured."""
    e = _read("lead_lag.json").get(league) or {}
    ph = (e.get("phases") or {}).get(phase)
    at = _when(e.get("computed_at"))
    if not ph or not at:
        return None
    age = (datetime.now(timezone.utc) - at).total_seconds() / 86400
    return {**ph, "computed_at": at, "age_days": age}


def books(league=LEAGUE):
    """-> {"snap_ts": datetime, "games": {frozenset({home, away}): {"commence", "books", HOME: p, AWAY: p}}}, with
    team names mapped to this app's abbreviations. Empty dict when there is no snapshot."""
    e = _read("latest_books.json").get(league) or {}
    snap = _when(e.get("snap_ts"))
    if not snap:
        return {}
    games = {}
    for g in e.get("games") or []:
        h, a = teams.team_abbr(g.get("home")), teams.team_abbr(g.get("away"))
        if not h or not a:
            continue
        fair = {teams.team_abbr(k): v for k, v in (g.get("fair") or {}).items()}
        if h not in fair or a not in fair:
            continue
        games[frozenset((h, a))] = {"commence": _when(g.get("commence")), "books": g.get("books") or 0,
                                    h: fair[h], a: fair[a]}
    return {"snap_ts": snap, "games": games}


def status(cfg):
    """One line for the Tuning page: what the strategy will do with the current measurement."""
    v = verdict()
    if not v:
        return "No measurement yet: start collecting NFL in Strategy Lab → 🏈 Sports lead-lag."
    hold = v.get("best_hold_min")
    line = (f"Measured {v['age_days']:.1f} days ago over {v['games']} games: {v['leader']}"
            + (f"; best holding time {hold} min" if hold else "; no holding time profitable yet"))
    if cfg.get("require_lead") and (v["leader"] != BOOKS_LEAD or v["age_days"] > cfg.get("max_verdict_days", 7)):
        line += " → not trading (needs a recent 'Sportsbooks lead')."
    return line
