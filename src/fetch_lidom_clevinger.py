"""One-off: pull Mike Clevinger's LIDOM (Licey) pitch-level data from MLB StatsAPI.

Finds Licey's 2026-27 winter league games (sportId=17), scans each GUMBO feed for
Clevinger as pitcher, writes every pitch to data/lidom/clevinger_pitches.csv and a
pitch-type aggregate to data/lidom/clevinger_summary.csv.
"""
import csv
import os
import time
from datetime import date

import requests

API = "https://statsapi.mlb.com/api/v1"
OUT_DIR = "data/lidom"
PITCHER_NAME = "Clevinger"


def get(url, **params):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def find_licey(season):
    teams = get(f"{API}/teams", sportId=17, season=season).get("teams", [])
    for t in teams:
        if "licey" in t.get("name", "").lower():
            return t["id"], t["name"]
    raise SystemExit(f"Licey not found in sportId=17 season={season}: "
                     f"{[t.get('name') for t in teams]}")


def licey_game_pks():
    pks = []
    for season in (2026, 2027):
        try:
            team_id, name = find_licey(season)
        except SystemExit:
            continue
        sched = get(f"{API}/schedule", sportId=17, teamId=team_id,
                    startDate="2026-10-01", endDate=str(date.today()))
        for d in sched.get("dates", []):
            for g in d.get("games", []):
                if g.get("status", {}).get("codedGameState") == "F":
                    pks.append((g["gamePk"], d["date"]))
        if pks:
            print(f"season {season}: {name} ({team_id}), {len(pks)} final games")
            break
    return pks


def extract_pitches(game_pk, game_date):
    feed = get(f"https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live")
    rows = []
    for play in feed.get("liveData", {}).get("plays", {}).get("allPlays", []):
        pitcher = play.get("matchup", {}).get("pitcher", {})
        if PITCHER_NAME.lower() not in pitcher.get("fullName", "").lower():
            continue
        bat_side = play.get("matchup", {}).get("batSide", {}).get("code", "")
        for ev in play.get("playEvents", []):
            if not ev.get("isPitch"):
                continue
            det = ev.get("details", {})
            pd = ev.get("pitchData", {})
            br = pd.get("breaks", {})
            rows.append({
                "game_date": game_date,
                "game_pk": game_pk,
                "pitcher": pitcher.get("fullName", ""),
                "batter_side": bat_side,
                "pitch_type": (det.get("type") or {}).get("code", ""),
                "pitch_name": (det.get("type") or {}).get("description", ""),
                "start_speed": pd.get("startSpeed", ""),
                "ivb": br.get("breakVerticalInduced", ""),
                "hb": br.get("breakHorizontal", ""),
                "spin_rate": br.get("spinRate", ""),
                "extension": pd.get("extension", ""),
                "rel_x": (pd.get("coordinates") or {}).get("x0", ""),
                "rel_z": (pd.get("coordinates") or {}).get("z0", ""),
                "plate_x": (pd.get("coordinates") or {}).get("pX", ""),
                "plate_z": (pd.get("coordinates") or {}).get("pZ", ""),
                "zone": pd.get("zone", ""),
                "call_code": (det.get("call") or {}).get("code", ""),
                "description": det.get("description", ""),
                "is_in_play": det.get("isInPlay", False),
                "is_strike": det.get("isStrike", False),
                "is_ball": det.get("isBall", False),
                "balls": (ev.get("count") or {}).get("balls", ""),
                "strikes": (ev.get("count") or {}).get("strikes", ""),
            })
    return rows


WHIFF_DESCS = {"Swinging Strike", "Swinging Strike (Blocked)", "Foul Tip",
               "Missed Bunt"}
SWING_DESCS = WHIFF_DESCS | {"Foul", "Foul Bunt", "In play, out(s)",
                             "In play, no out", "In play, run(s)",
                             "Foul Pitchout"}


def summarize(rows):
    by_type = {}
    for r in rows:
        by_type.setdefault(r["pitch_name"] or "Unknown", []).append(r)
    total = len(rows)
    out = []
    for name, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        def avg(key):
            vals = [float(r[key]) for r in rs if r[key] not in ("", None)]
            return round(sum(vals) / len(vals), 1) if vals else ""
        whiffs = sum(1 for r in rs if r["description"] in WHIFF_DESCS)
        swings = sum(1 for r in rs if r["description"] in SWING_DESCS)
        called = sum(1 for r in rs if r["description"] == "Called Strike")
        out.append({
            "pitch_name": name,
            "pitches": len(rs),
            "usage_pct": round(100 * len(rs) / total, 1),
            "velo": avg("start_speed"),
            "ivb": avg("ivb"),
            "hb": avg("hb"),
            "spin": avg("spin_rate"),
            "extension": avg("extension"),
            "tracked_pct": round(100 * sum(1 for r in rs if r["start_speed"]
                                           not in ("", None)) / len(rs), 1),
            "whiffs": whiffs,
            "swings": swings,
            "whiff_pct": round(100 * whiffs / swings, 1) if swings else "",
            "csw_pct": round(100 * (whiffs + called) / len(rs), 1),
            "vs_LHH": sum(1 for r in rs if r["batter_side"] == "L"),
            "vs_RHH": sum(1 for r in rs if r["batter_side"] == "R"),
        })
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = []
    for pk, gdate in licey_game_pks():
        rows = extract_pitches(pk, gdate)
        if rows:
            print(f"{gdate} game {pk}: {len(rows)} Clevinger pitches")
            all_rows.extend(rows)
        time.sleep(0.5)
    if not all_rows:
        raise SystemExit("No Clevinger pitches found in any Licey game feed.")
    all_rows.sort(key=lambda r: (r["game_date"], r["game_pk"]))
    with open(f"{OUT_DIR}/clevinger_pitches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    summary = summarize(all_rows)
    with open(f"{OUT_DIR}/clevinger_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {len(all_rows)} pitches, {len(summary)} pitch types")


if __name__ == "__main__":
    main()
