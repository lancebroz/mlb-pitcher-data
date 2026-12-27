#!/usr/bin/env python3
"""
Official season pitching lines for the PITCHf/x era, from the MLB Stats API.

The pitch files cannot give earned runs, and their outs miss a few (caught stealing,
pickoffs), so ERA, IP and the counting stats behind FIP come from here.

    python src/fetch_pitchfx_lines.py              # 2008-2016
    python src/fetch_pitchfx_lines.py 2010 2011

Writes data/pitchfx/season_lines.csv, one row per pitcher-season (regular season).
A pitcher traded mid-season gets one combined row; `team` is the club he threw the
most outs for.
"""

import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://statsapi.mlb.com/api/v1"
OUT = Path("data/pitchfx/season_lines.csv")
FIELDS = {"gamesPlayed": "g", "gamesStarted": "gs", "wins": "w", "losses": "l", "saves": "sv", "outs": "outs", "battersFaced": "bf",
          "strikeOuts": "so", "baseOnBalls": "bb", "intentionalWalks": "ibb", "hitByPitch": "hbp", "homeRuns": "hr", "earnedRuns": "er",
          "hits": "h", "runs": "r", "numberOfPitches": "pitches"}


def get(url, **params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise SystemExit(f"failed: {url} {params}")


def splits(season, **extra):
    out, offset = [], 0
    while True:
        js = get(f"{API}/stats", stats="season", group="pitching", season=season, sportId=1, gameType="R", playerPool="ALL",
                 limit=1000, offset=offset, **extra)
        s = js["stats"][0]
        out += s.get("splits", [])
        offset += 1000
        if offset >= s.get("totalSplits", 0) or not s.get("splits"):
            return out


def season_rows(season):
    teams = {t["id"]: t.get("abbreviation", "") for t in get(f"{API}/teams", sportId=1, season=season)["teams"]}
    rows = {}
    for sp in splits(season):
        st, pid = sp["stat"], sp["player"]["id"]
        row = {"season": season, "pitcher_id": pid, "name": sp["player"].get("fullName", ""), "teams_n": sp.get("numTeams", 1),
               "team_id": sp.get("team", {}).get("id"), "era": st.get("era"), "ip": st.get("inningsPitched")}
        row.update({v: st.get(k, 0) for k, v in FIELDS.items()})
        rows[pid] = row
    # Traded pitchers: the combined row may carry no club, so take the one he threw the most outs for.
    multi = [pid for pid, r in rows.items() if (r["teams_n"] or 1) > 1 or not r["team_id"]]
    if multi:
        best = {}
        for tid in teams:
            for sp in splits(season, teamId=tid):
                pid, outs = sp["player"]["id"], sp["stat"].get("outs", 0)
                if pid in multi and outs >= best.get(pid, (-1, None))[0]:
                    best[pid] = (outs, tid)
        for pid, (_, tid) in best.items():
            rows[pid]["team_id"] = tid
    df = pd.DataFrame(rows.values())
    df["team"] = df.team_id.map(teams).fillna("")
    return df


def main():
    seasons = [int(a) for a in sys.argv[1:]] or list(range(2008, 2017))
    prev = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    parts = [prev[~prev.season.isin(seasons)]] if len(prev) else []
    for season in seasons:
        df = season_rows(season)
        print(f"{season}: {len(df)} pitchers, {int(df.outs.sum()) / 3:.0f} IP, {int((df.team == '').sum())} without a club", flush=True)
        parts.append(df)
    cols = ["season", "pitcher_id", "name", "team", "team_id", "teams_n", "g", "gs", "w", "l", "sv", "ip", "outs", "bf", "so", "bb", "ibb",
            "hbp", "hr", "h", "r", "er", "era", "pitches"]
    pd.concat(parts)[cols].sort_values(["season", "pitcher_id"]).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
