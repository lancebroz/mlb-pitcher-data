#!/usr/bin/env python3
"""
Correct the pre-pitch strike count on two-strike fouls in data/raw.

Why it was wrong: the seasons stored before fetch_pitches.py tracked the count directly
(2023, 2024, 2025) backed the pre-pitch count out of the post-pitch count. A foul with
two strikes leaves the count at two, so it was filed as a one-strike pitch: `strikes` = 1
and `count` = "b-1" instead of 2 and "b-2". About 49,000 pitches a season.

Rule: within a plate appearance strikes never go down, and every strike event (called,
swinging, foul tip, foul, bunt foul or miss) adds one until there are two. The count
before each pitch is rebuilt from that, never below the stored value, so automatic
strikes already in the data are kept. Only a foul stored with one strike whose rebuilt
count is two is rewritten; nothing else in the file changes.

Safe to run again: a corrected file has nothing left to change.

Usage:
    python src/fix_two_strike_fouls.py                 # every season under data/raw
    python src/fix_two_strike_fouls.py --season 2025   # one season
    python src/fix_two_strike_fouls.py --dry-run       # report only, write nothing
    python src/fix_two_strike_fouls.py --raw /some/copy/of/data/raw
"""
import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

KEY = ['game_pk', 'at_bat_number', 'pitch_number']
STRIKE_EVENTS = ['called_strike', 'swinging_strike', 'swinging_strike_blocked', 'foul_tip',
                 'bunt_foul_tip', 'foul', 'foul_bunt', 'missed_bunt', 'swinging_pitchout']
NEEDED = KEY + ['balls', 'strikes', 'count', 'call_description']


def rows_to_fix(table):
    """Return (row positions to rewrite, count of other rows whose rebuilt count differs)."""
    d = table.select(KEY + ['strikes', 'call_description']).to_pandas()
    d['_row'] = np.arange(len(d))
    ok = d[KEY].notna().all(axis=1) & (d['game_pk'] != 0) & d['strikes'].notna()
    d = d[ok].sort_values(KEY, kind='stable')
    if d.empty:
        return np.array([], dtype=int), 0
    pa_key = [d['game_pk'], d['at_bat_number']]
    ev = d['call_description'].isin(STRIKE_EVENTS).astype(int)
    before = ev.groupby(pa_key).cumsum() - ev                  # strike events earlier in the plate appearance
    floor = (d['strikes'] - before).groupby(pa_key).cummax()   # carries forward any strike the stored counts show
    rebuilt = np.minimum(2, np.maximum(d['strikes'], floor + before))
    differs = rebuilt != d['strikes']
    fix = differs & (d['strikes'] == 1) & (rebuilt == 2) & (d['call_description'] == 'foul')
    return np.sort(d.loc[fix, '_row'].to_numpy()), int((differs & ~fix).sum())


def fix_file(path, dry_run=False, log=print):
    """Rewrite one parquet file if it has two-strike fouls filed with one strike. Returns rows fixed."""
    path = Path(path)
    try:
        names = pq.read_schema(path).names
    except Exception as e:
        log(f"  [strikes] could not read {path.name}: {e}")
        return 0
    if any(c not in names for c in NEEDED):
        return 0
    table = pq.read_table(path)
    if table.num_rows == 0:
        return 0
    rows, other = rows_to_fix(table)
    if other:
        log(f"  [strikes] {path.name}: {other} other rows differ from the rebuilt count and were left alone")
    if not len(rows) or dry_run:
        return len(rows)
    strikes = table.column('strikes').to_numpy(zero_copy_only=False).copy()
    counts = np.array(table.column('count').to_pylist(), dtype=object)
    balls = table.column('balls').to_pylist()
    strikes[rows] = 2
    for r in rows:
        counts[r] = f"{balls[r]}-2"
    for name, values in (('strikes', strikes), ('count', counts)):
        i = table.schema.get_field_index(name)
        field = table.schema.field(i)
        table = table.set_column(i, field, pa.array(values.tolist(), type=field.type))
    pq.write_table(table, path)
    return len(rows)


def fix_dir(folder, dry_run=False, log=print):
    """Fix every parquet file in a folder. Returns (files_changed, rows_fixed)."""
    changed = fixed = 0
    for f in sorted(Path(folder).glob('*.parquet')):
        n = fix_file(f, dry_run, log)
        if n:
            changed += 1
            fixed += n
    return changed, fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--season', action='append', help='season folder under data/raw (repeatable); default: all')
    ap.add_argument('--raw', help='raw data folder; default: data/raw in this repo')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    raw = Path(args.raw) if args.raw else Path(__file__).resolve().parent.parent / 'data' / 'raw'
    seasons = args.season or sorted(p.name for p in raw.iterdir() if p.is_dir() and p.name.isdigit())
    total = 0
    for s in seasons:
        print(f"Season {s}")
        for kind in ('daily', 'monthly'):
            if (raw / s / kind).is_dir():
                c, n = fix_dir(raw / s / kind, args.dry_run)
                total += n
                print(f"  {kind}: {n} two-strike fouls corrected in {c} files")
    print(f"{'Would correct' if args.dry_run else 'Corrected'} {total} pitches")


if __name__ == '__main__':
    main()
