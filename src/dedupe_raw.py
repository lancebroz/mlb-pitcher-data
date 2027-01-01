#!/usr/bin/env python3
"""
Remove pitches that are stored twice in data/raw.

Why they exist: a postponed game stays on the MLB schedule of its original date, and a
suspended game is also listed on the date it resumed. Fetching either date returns the
whole game, so the game's pitches were written under two dates.

Rule: a game belongs to its official date (the `game_date` on its own rows). A copy under
any other date is removed, but only when the copy under the official date exists, so a
game can never be lost.

Usage:
    python src/dedupe_raw.py                 # every season under data/raw
    python src/dedupe_raw.py --season 2025   # one season
    python src/dedupe_raw.py --dry-run       # report only, write nothing
"""
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

KEY = ['game_pk', 'at_bat_number', 'pitch_number']


def clean_daily(daily_dir, dry_run=False, log=print):
    """Drop stray games from daily files. Returns (files_changed, rows_removed).

    A daily file that held nothing but stray games is kept as an empty file with the same
    columns, so the updater still sees that day as fetched."""
    daily_dir = Path(daily_dir)
    files = sorted(daily_dir.glob('*.parquet'))
    home = set()                                   # games that have a copy under their own official date
    for f in files:
        try:
            t = pq.read_table(f, columns=['game_pk', 'game_date'])
        except Exception as e:
            log(f"  [dedupe] could not scan {f.name}: {e}")
            continue
        for pk, gd in set(zip(t.column('game_pk').to_pylist(), t.column('game_date').to_pylist())):
            if gd == f.stem and pk is not None:
                home.add(pk)
    if not home:
        return 0, 0
    home_arr = pa.array(sorted(home))
    changed = removed = 0
    for f in files:
        try:
            t = pq.read_table(f)
            own = pc.fill_null(pc.equal(t.column('game_date'), f.stem), False)
            elsewhere = pc.fill_null(pc.is_in(t.column('game_pk'), value_set=home_arr), False)
            keep = pc.or_(own, pc.invert(elsewhere))
            n_drop = t.num_rows - pc.sum(keep).as_py() if t.num_rows else 0
            if n_drop:
                changed += 1
                removed += n_drop
                log(f"  [dedupe] {f.name}: removed {n_drop} pitches from games that belong to another date")
                if not dry_run:
                    pq.write_table(t.filter(keep), f)
        except Exception as e:
            log(f"  [dedupe] could not clean {f.name}: {e}")
    return changed, removed


def clean_monthly(monthly_dir, dry_run=False, log=print):
    """Drop repeated pitches from monthly files. Returns (files_changed, rows_removed).

    For a pitch stored more than once, the copy kept is the one in the month of the game's
    official date; rows without a full game / at-bat / pitch number are never touched."""
    import pandas as pd
    monthly_dir = Path(monthly_dir)
    files = sorted(monthly_dir.glob('*.parquet'))
    parts = []
    for i, f in enumerate(files):
        try:
            d = pq.read_table(f, columns=KEY + ['game_date']).to_pandas()
        except Exception as e:
            log(f"  [dedupe] could not scan {f.name}: {e}")
            continue
        d['_file'] = i
        d['_row'] = range(len(d))
        d['_own'] = d['game_date'].astype(str).str[5:7] == f.name[:2]      # files are named MM_monthname.parquet
        parts.append(d)
    if not parts:
        return 0, 0
    a = pd.concat(parts, ignore_index=True)
    known = a[KEY].notna().all(axis=1) & (a['game_pk'] != 0)
    k = a[known].sort_values(KEY + ['_own', '_file', '_row'], ascending=[True, True, True, False, True, True], kind='stable')
    drop = k[k.duplicated(KEY, keep='first')]
    changed = removed = 0
    for i, f in enumerate(files):
        rows = drop.loc[drop['_file'] == i, '_row'].to_numpy()
        if not len(rows):
            continue
        changed += 1
        removed += len(rows)
        log(f"  [dedupe] {f.name}: removed {len(rows)} repeated pitches")
        if not dry_run:
            t = pq.read_table(f)
            mask = pa.array([True] * t.num_rows).to_numpy(zero_copy_only=False)
            mask[rows] = False
            pq.write_table(t.filter(pa.array(mask)), f)
    return changed, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--season', action='append', help='season folder under data/raw (repeatable); default: all')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    raw = Path(__file__).resolve().parent.parent / 'data' / 'raw'
    seasons = args.season or sorted(p.name for p in raw.iterdir() if p.is_dir() and p.name.isdigit())
    for s in seasons:
        print(f"Season {s}")
        if (raw / s / 'daily').is_dir():
            c, r = clean_daily(raw / s / 'daily', args.dry_run)
            print(f"  daily: {r} pitches removed from {c} files")
        if (raw / s / 'monthly').is_dir():
            c, r = clean_monthly(raw / s / 'monthly', args.dry_run)
            print(f"  monthly: {r} pitches removed from {c} files")


if __name__ == '__main__':
    main()
