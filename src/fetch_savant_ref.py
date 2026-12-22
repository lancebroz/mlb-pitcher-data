#!/usr/bin/env python3
"""
Pull Baseball Savant's own pitch-level values for one season as a reference table.

data/pitchfx/ is built from the Stats API live feed, which carries almost no
extension for 2015-16 (about 0.1-0.3% of pitches). Savant has it, so this pulls
Savant's Statcast-search export day by day and keeps the columns needed to
(a) supply measured extension for 2015-16 and (b) check the feed-derived velocity,
movement and pitch types against Savant's published numbers.

Join to data/pitchfx/{season}.parquet on
    game_pk, at_bat_number (Savant is 1-based: feed at_bat_number + 1), pitch_number

Usage:
    python src/fetch_savant_ref.py --season 2015

Writes:
    data/pitchfx/savant_ref/{season}.parquet
    data/pitchfx/savant_ref/_logs/{season}.json
"""

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

URL = ("https://baseballsavant.mlb.com/statcast_search/csv?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium="
       "&hfBBL=&hfNewZones=&hfGT=R%7CPO%7C&hfSea={season}%7C&hfSit=&player_type=pitcher&hfOuts=&opponent="
       "&pitcher_throws=&batter_stands=&hfSA=&game_date_gt={d}&game_date_lt={d}&team=&position=&hfRO="
       "&home_road=&hfFlag=&metric_1=&hfInn=&min_pitches=0&min_results=0&group_by=name&sort_col=pitches"
       "&player_event_sort=h_launch_speed&sort_order=desc&min_abs=0&type=details&")

KEEP = ["game_pk", "game_date", "game_type", "at_bat_number", "pitch_number", "pitcher", "player_name",
        "p_throws", "pitch_type", "release_speed", "effective_speed", "release_pos_x", "release_pos_y",
        "release_pos_z", "release_extension", "pfx_x", "pfx_z", "release_spin_rate", "spin_axis",
        "plate_x", "plate_z", "vx0", "vy0", "vz0", "ax", "ay", "az"]


def fetch_day(season, d):
    url = URL.format(season=season, d=d.isoformat())
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0 (mlb-pitcher-data reference pull)"})
            if r.status_code == 200:
                text = r.content.decode("utf-8-sig", errors="replace")
                if not text.strip():
                    return d, pd.DataFrame()
                df = pd.read_csv(io.StringIO(text), low_memory=False)
                if "game_pk" not in df.columns:
                    raise ValueError("unexpected response")
                return d, df[[c for c in KEEP if c in df.columns]]
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(5 * (attempt + 1))
    return d, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    season = args.season
    start = date.fromisoformat(args.start) if args.start else date(season, 3, 20)
    end = date.fromisoformat(args.end) if args.end else date(season, 11, 10)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    frames, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (d, df) in enumerate(ex.map(lambda d: fetch_day(season, d), days)):
            if df is None:
                failed.append(d.isoformat())
            elif len(df):
                frames.append(df)
                if len(df) >= 24900:
                    print(f"WARNING {d}: {len(df)} rows, may be truncated", flush=True)
            if (i + 1) % 30 == 0:
                print(f"  {i + 1}/{len(days)} days", flush=True)

    if not frames:
        raise SystemExit("no rows returned")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    df = df.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].round(4).astype("float32")
    out_dir = Path("data/pitchfx/savant_ref")
    (out_dir / "_logs").mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{season}.parquet"
    df.to_parquet(out, compression="zstd", compression_level=9, index=False)
    summary = {
        "season": season, "window": [start.isoformat(), end.isoformat()], "days_failed": failed,
        "pitches": int(len(df)), "games": int(df.game_pk.nunique()), "file_mb": round(out.stat().st_size / 1e6, 1),
        "by_game_type": {k: int(v) for k, v in df.game_type.value_counts().items()} if "game_type" in df else {},
        "share_filled": {c: round(float(df[c].notna().mean()), 4) for c in df.columns},
    }
    (out_dir / "_logs" / f"{season}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if failed:
        print(f"WARNING: {len(failed)} days failed: {failed}")


if __name__ == "__main__":
    main()
