#!/usr/bin/env python3
"""
Pull Baseball Savant's published per-pitch values for one season as a slim companion
to data/pitchfx/{season}.parquet.

The season files come from the Stats API live feed. Savant publishes a few things the
feed does not carry, or carries on a different convention:

  pfx_x, pfx_z        movement (ft) on Savant's convention, the same one data/raw/ uses
  release_speed       Savant's out-of-hand velocity
  release_extension   measured extension (2015 on; the feed has it on ~0.2% of pitches)
  release_spin_rate   measured spin (2015 on; the feed's spin_rate is inferred from movement)

Everything else Savant shows for these seasons is already in the season file: pitch
types match pitch for pitch, and Savant's release_pos_x / release_pos_z are the season
file's trajectory fit evaluated at y = 54.5 ft.

Join on game_pk, at_bat_number, pitch_number. at_bat_number here is already shifted to
the feed's 0-based numbering.

Usage:
    python src/fetch_savant_ref.py --season 2015

Writes:
    data/pitchfx/savant/{season}.parquet
    data/pitchfx/savant/_logs/{season}.json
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

KEEP = ["game_pk", "game_date", "game_type", "at_bat_number", "pitch_number",
        "release_speed", "pfx_x", "pfx_z", "release_extension", "release_spin_rate"]
OUT = ["game_pk", "at_bat_number", "pitch_number",
       "release_speed", "pfx_x", "pfx_z", "release_extension", "release_spin_rate"]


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
    df["at_bat_number"] = df["at_bat_number"] - 1          # Savant is 1-based, the feed 0-based
    by_type = {k: int(v) for k, v in df.game_type.value_counts().items()} if "game_type" in df else {}
    df = df[[c for c in OUT if c in df.columns]].astype({"game_pk": "int32", "at_bat_number": "int16", "pitch_number": "int16"})
    out_dir = Path("data/pitchfx/savant")
    (out_dir / "_logs").mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{season}.parquet"
    df.to_parquet(out, compression="zstd", compression_level=9, index=False)
    summary = {
        "season": season, "window": [start.isoformat(), end.isoformat()], "days_failed": failed,
        "pitches": int(len(df)), "games": int(df.game_pk.nunique()), "file_mb": round(out.stat().st_size / 1e6, 1),
        "by_game_type": by_type,
        "share_filled": {c: round(float(df[c].notna().mean()), 4) for c in df.columns},
    }
    (out_dir / "_logs" / f"{season}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if failed:
        print(f"WARNING: {len(failed)} days failed: {failed}")


if __name__ == "__main__":
    main()
