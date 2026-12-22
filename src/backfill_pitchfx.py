#!/usr/bin/env python3
"""
Backfill a PITCHf/x-era season (2008-2016) into data/pitchfx/, one file per season.

Same source as the live pipeline (the Stats API live feed), but kept separate from
data/raw/ because the old seasons differ in what the feed carries:

  * No extension, no induced-break fields before 2015 (and only on part of 2015-16).
  * startSpeed is the speed at 50 ft, not out of hand.
  * release_x / release_z are the trajectory fit's position at y = 50 ft (this is
    also what the live pipeline stores for current seasons).

So this script recomputes, from the nine-parameter trajectory fit, on every pitch:

  release_speed   speed (mph) at an assumed release distance of REL_Y ft
  pfx_x, pfx_z    movement (ft), 0.5 * a * t^2 from REL_Y to the front of the plate,
                  gravity removed from pfx_z; catcher's-view sign like data/raw/

REL_Y = 54.07 ft is the 2023-26 league-average release distance (60.5 - 6.43 ft of
extension). Whatever the feed itself reported is kept alongside, untouched:
pfx_x_orig_in / pfx_z_orig_in (PITCHf/x's own movement, inches) and, where present,
extension, plate_time, ivb_feed_in / hb_feed_in.

Usage (from repo root):
    python src/backfill_pitchfx.py --season 2010
    python src/backfill_pitchfx.py --season 2015 --start 2015-06-15 --end 2015-06-16 --out-dir smoke_out

Writes:
    {out-dir}/{season}.parquet          every pitch, regular season + postseason
    {out-dir}/_logs/{season}.json       run summary (games, failures, null rates)
"""

import argparse
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

API = "https://statsapi.mlb.com"
GAME_TYPES = {"R", "F", "D", "L", "W"}   # regular season + postseason
REL_Y = 54.07                             # assumed release distance from the plate (ft)
PLATE_Y = 17.0 / 12.0                     # front of home plate (ft)
G = 32.174

_local = threading.local()


def _session():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "mlb-pitcher-data backfill (github.com/lancebroz/mlb-pitcher-data)"
        _local.s = s
    return s


def get_json(url, timeout=45, attempts=4):
    for attempt in range(attempts):
        try:
            r = _session().get(url, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def _f(v):
    try:
        if v is None:
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _i(v):
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _height_in(s):
    m = re.match(r"\s*(\d+)\D+(\d+)", s or "")
    return int(m.group(1)) * 12 + int(m.group(2)) if m else None


def season_games(start, end):
    """{gamePk: (officialDate, gameType)} for Final games in the window."""
    games = {}
    d = start
    while d <= end:
        chunk_end = min(end, d + timedelta(days=20))
        url = f"{API}/api/v1/schedule?sportId=1&startDate={d.isoformat()}&endDate={chunk_end.isoformat()}"
        data = get_json(url, timeout=60)
        if data is None:
            raise SystemExit(f"schedule fetch failed for {d} - {chunk_end}")
        for de in data.get("dates", []):
            for g in de.get("games", []):
                if g.get("gameType") not in GAME_TYPES:
                    continue
                if (g.get("status") or {}).get("abstractGameState") != "Final":
                    continue
                games[g["gamePk"]] = (g.get("officialDate") or de.get("date") or "", g.get("gameType"))
        d = chunk_end + timedelta(days=1)
    return games


CALL_MAP = {
    "called_strike": "called_strike", "swinging_strike": "swinging_strike",
    "swinging_strike_blocked": "swinging_strike_blocked", "foul": "foul", "foul_tip": "foul_tip",
    "foul_bunt": "foul_bunt", "ball": "ball", "ball_in_dirt": "blocked_ball",
    "blocked_ball": "blocked_ball", "hit_by_pitch": "hit_by_pitch", "missed_bunt": "missed_bunt",
    "in_play_outs": "hit_into_play", "in_play_out_s": "hit_into_play",
    "in_play_runs": "hit_into_play_score", "in_play_run_s": "hit_into_play_score",
    "in_play_no_out": "hit_into_play_no_out", "pitchout": "pitchout", "intent_ball": "intent_ball",
}

SCHEMA = pa.schema([
    ("season", pa.int16()), ("game_pk", pa.int32()), ("game_date", pa.string()), ("game_type", pa.string()),
    ("venue", pa.string()), ("home_team", pa.string()), ("away_team", pa.string()),
    ("inning", pa.int8()), ("top_bottom", pa.string()), ("at_bat_number", pa.int16()), ("pitch_number", pa.int16()),
    ("play_id", pa.string()),
    ("pitcher_id", pa.int32()), ("pitcher_name", pa.string()), ("pitcher_hand", pa.string()),
    ("pitcher_height_in", pa.int16()),
    ("batter_id", pa.int32()), ("batter_name", pa.string()), ("batter_hand", pa.string()),
    ("balls", pa.int8()), ("strikes", pa.int8()), ("outs", pa.int8()),
    ("pitch_type", pa.string()), ("type_confidence", pa.float32()),
    ("start_speed", pa.float32()), ("end_speed", pa.float32()), ("release_speed", pa.float32()),
    ("plate_x", pa.float32()), ("plate_z", pa.float32()), ("zone", pa.int8()),
    ("sz_top", pa.float32()), ("sz_bottom", pa.float32()),
    ("release_x", pa.float32()), ("release_y", pa.float32()), ("release_z", pa.float32()),
    ("extension", pa.float32()), ("plate_time", pa.float32()),
    ("pfx_x", pa.float32()), ("pfx_z", pa.float32()),
    ("pfx_x_orig_in", pa.float32()), ("pfx_z_orig_in", pa.float32()),
    ("ivb_feed_in", pa.float32()), ("hb_feed_in", pa.float32()),
    ("vx0", pa.float32()), ("vy0", pa.float32()), ("vz0", pa.float32()),
    ("ax", pa.float32()), ("ay", pa.float32()), ("az", pa.float32()),
    ("spin_rate", pa.float32()), ("spin_direction", pa.float32()),
    ("break_angle", pa.float32()), ("break_length", pa.float32()),
    ("call_code", pa.string()), ("call_description", pa.string()),
    ("is_strike", pa.bool_()), ("is_ball", pa.bool_()), ("is_in_play", pa.bool_()),
    ("events", pa.string()),
    ("launch_speed", pa.float32()), ("launch_angle", pa.float32()), ("trajectory", pa.string()),
])


def _derived(y0, vx0, vy0, vz0, ax, ay, az):
    """(release_speed mph, pfx_x ft, pfx_z ft) from the trajectory fit, or Nones."""
    if None in (y0, vx0, vy0, vz0, ax, ay, az) or not ay:
        return None, None, None

    def t_at(y):
        disc = vy0 * vy0 - 2.0 * ay * (y0 - y)
        return None if disc < 0 else (-vy0 - math.sqrt(disc)) / ay

    t_rel, t_plate = t_at(REL_Y), t_at(PLATE_Y)
    if t_rel is None or t_plate is None:
        return None, None, None
    v = math.sqrt((vx0 + ax * t_rel) ** 2 + (vy0 + ay * t_rel) ** 2 + (vz0 + az * t_rel) ** 2) * 0.681818
    T = t_plate - t_rel
    return round(v, 2), round(0.5 * ax * T * T, 4), round(0.5 * (az + G) * T * T, 4)


def extract(game_pk, sched_date, game_type, season):
    """All pitches of one game as a pyarrow table, or None if the feed failed."""
    data = get_json(f"{API}/api/v1.1/game/{game_pk}/feed/live")
    if data is None:
        return None
    gd = data.get("gameData") or {}
    game_date = (gd.get("datetime") or {}).get("officialDate") or sched_date
    teams = gd.get("teams") or {}
    home = (teams.get("home") or {}).get("abbreviation", "")
    away = (teams.get("away") or {}).get("abbreviation", "")
    venue = (gd.get("venue") or {}).get("name", "")
    heights = {}
    for p in (gd.get("players") or {}).values():
        if p.get("id") is not None:
            heights[p["id"]] = _height_in(p.get("height"))

    rows = []
    for play in ((data.get("liveData") or {}).get("plays") or {}).get("allPlays", []):
        matchup = play.get("matchup") or {}
        about = play.get("about") or {}
        pitcher = matchup.get("pitcher") or {}
        batter = matchup.get("batter") or {}
        half = about.get("halfInning", "")
        events = (play.get("result") or {}).get("eventType", "")
        pre_b, pre_s = 0, 0
        for ev in play.get("playEvents", []):
            balls, strikes = pre_b, pre_s
            c = ev.get("count") or {}
            if c.get("balls") is not None and c.get("strikes") is not None:
                pre_b, pre_s = min(int(c["balls"]), 3), min(int(c["strikes"]), 2)
            if not ev.get("isPitch", False):
                continue
            det = ev.get("details") or {}
            pd_ = ev.get("pitchData") or {}
            co = pd_.get("coordinates") or {}
            br = pd_.get("breaks") or {}
            hd = ev.get("hitData") or {}
            y0, vx0, vy0, vz0 = _f(co.get("y0")), _f(co.get("vX0")), _f(co.get("vY0")), _f(co.get("vZ0"))
            ax, ay, az = _f(co.get("aX")), _f(co.get("aY")), _f(co.get("aZ"))
            rel_v, pfx_x, pfx_z = _derived(y0, vx0, vy0, vz0, ax, ay, az)
            desc = (det.get("description") or "").lower().replace(" ", "_").replace(",", "").replace("(", "").replace(")", "")
            rows.append({
                "season": season, "game_pk": game_pk, "game_date": game_date, "game_type": game_type,
                "venue": venue, "home_team": home, "away_team": away,
                "inning": _i(about.get("inning")),
                "top_bottom": "Top" if half == "top" else ("Bot" if half == "bottom" else ""),
                "at_bat_number": _i(play.get("atBatIndex")), "pitch_number": _i(ev.get("pitchNumber")),
                "play_id": ev.get("playId") or "",
                "pitcher_id": pitcher.get("id"), "pitcher_name": pitcher.get("fullName", ""),
                "pitcher_hand": (matchup.get("pitchHand") or {}).get("code", ""),
                "pitcher_height_in": heights.get(pitcher.get("id")),
                "batter_id": batter.get("id"), "batter_name": batter.get("fullName", ""),
                "batter_hand": (matchup.get("batSide") or {}).get("code", ""),
                "balls": balls, "strikes": strikes, "outs": _i(c.get("outs")),
                "pitch_type": (det.get("type") or {}).get("code", "") or "",
                "type_confidence": _f(pd_.get("typeConfidence")),
                "start_speed": _f(pd_.get("startSpeed")), "end_speed": _f(pd_.get("endSpeed")),
                "release_speed": rel_v,
                "plate_x": _f(co.get("pX")), "plate_z": _f(co.get("pZ")), "zone": _i(pd_.get("zone")),
                "sz_top": _f(pd_.get("strikeZoneTop")), "sz_bottom": _f(pd_.get("strikeZoneBottom")),
                "release_x": _f(co.get("x0")), "release_y": y0, "release_z": _f(co.get("z0")),
                "extension": _f(pd_.get("extension")), "plate_time": _f(pd_.get("plateTime")),
                "pfx_x": pfx_x, "pfx_z": pfx_z,
                "pfx_x_orig_in": _f(co.get("pfxX")), "pfx_z_orig_in": _f(co.get("pfxZ")),
                "ivb_feed_in": _f(br.get("breakVerticalInduced")), "hb_feed_in": _f(br.get("breakHorizontal")),
                "vx0": vx0, "vy0": vy0, "vz0": vz0, "ax": ax, "ay": ay, "az": az,
                "spin_rate": _f(br.get("spinRate")), "spin_direction": _f(br.get("spinDirection")),
                "break_angle": _f(br.get("breakAngle")), "break_length": _f(br.get("breakLength")),
                "call_code": (det.get("call") or {}).get("code", "") or det.get("code", "") or "",
                "call_description": CALL_MAP.get(desc, desc),
                "is_strike": bool(det.get("isStrike", False)), "is_ball": bool(det.get("isBall", False)),
                "is_in_play": bool(det.get("isInPlay", False)),
                "events": events or "",
                "launch_speed": _f(hd.get("launchSpeed")), "launch_angle": _f(hd.get("launchAngle")),
                "trajectory": hd.get("trajectory") or "",
            })
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--start", help="YYYY-MM-DD, default Mar 1")
    ap.add_argument("--end", help="YYYY-MM-DD, default Nov 15")
    ap.add_argument("--out-dir", default="data/pitchfx")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    season = args.season
    start = date.fromisoformat(args.start) if args.start else date(season, 3, 1)
    end = date.fromisoformat(args.end) if args.end else date(season, 11, 15)
    out_dir = Path(args.out_dir)
    (out_dir / "_logs").mkdir(parents=True, exist_ok=True)

    games = season_games(start, end)
    print(f"{season}: {len(games)} final games between {start} and {end}", flush=True)
    if not games:
        raise SystemExit("no games found")

    tables, failed = {}, []
    done = [0]
    lock = threading.Lock()

    def work(pk):
        sched_date, gtype = games[pk]
        try:
            t = extract(pk, sched_date, gtype, season)
        except Exception as e:  # one bad game must not sink the season
            print(f"  game {pk}: {type(e).__name__}: {e}", flush=True)
            t = None
        with lock:
            if t is None:
                failed.append(pk)
            else:
                tables[pk] = t
            done[0] += 1
            if done[0] % 200 == 0:
                print(f"  {done[0]}/{len(games)} games", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, sorted(games)))

    if failed:  # second pass, one at a time
        retry, failed[:] = list(failed), []
        print(f"retrying {len(retry)} failed games", flush=True)
        for pk in retry:
            time.sleep(1)
            work(pk)

    table = pa.concat_tables([tables[pk] for pk in sorted(tables)])
    table = table.sort_by([("game_date", "ascending"), ("game_pk", "ascending"),
                           ("at_bat_number", "ascending"), ("pitch_number", "ascending")])
    out = out_dir / f"{season}.parquet"
    pq.write_table(table, out, compression="zstd", compression_level=9)

    n = table.num_rows
    filled = {f.name: round(1 - table[f.name].null_count / n, 4) for f in SCHEMA}
    types = table["pitch_type"].value_counts().to_pylist()
    summary = {
        "season": season, "window": [start.isoformat(), end.isoformat()],
        "games_expected": len(games), "games_written": len(tables), "games_failed": sorted(failed),
        "pitches": n, "file_mb": round(out.stat().st_size / 1e6, 1),
        "by_game_type": {d["values"]: d["counts"] for d in table["game_type"].value_counts().to_pylist()},
        "pitch_types": {d["values"]: d["counts"] for d in sorted(types, key=lambda d: -d["counts"])},
        "share_filled": filled,
    }
    (out_dir / "_logs" / f"{season}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if failed:
        print(f"WARNING: {len(failed)} games could not be fetched: {sorted(failed)}")


if __name__ == "__main__":
    main()
