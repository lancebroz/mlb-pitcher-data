# PITCHf/x-era pitch data, 2008-2016

Separate from `data/raw/` (2023 on). One file per season, every pitch, regular season
and postseason (`game_type`: R, F, D, L, W).

| File | Source | Built by |
|---|---|---|
| `{season}.parquet` | Stats API live feed (same as `data/raw/`) | `src/backfill_pitchfx.py` |
| `savant/{season}.parquet` | Baseball Savant Statcast search | `src/fetch_savant_ref.py` |
| `extension.csv` | model, see below | `src/pitchfx_extension.py` |
| `_logs/` | run summaries: games, pitch counts, share of each column filled | |

Join the two parquet files on `game_pk, at_bat_number, pitch_number` (both 0-based
at-bat numbering).

## What differs from `data/raw/`

- `release_x`, `release_z`: trajectory fit at y = 50 ft, as in `data/raw/`. Savant's
  `release_pos_x/z` for these seasons are the same fit evaluated at y = 54.5 ft.
- `start_speed`: speed at 50 ft, about 0.6 mph below an out-of-hand reading.
  `release_speed` is recomputed from the fit at 54.07 ft; Savant's own value is in the
  companion file (the two differ by 0.1 mph, one standard deviation).
- `pfx_x`, `pfx_z` (ft): `0.5 * a * t^2` from 54.07 ft to the front of the plate, gravity
  removed. This runs about 4-7% larger than Savant's convention. **For movement on the
  same convention as `data/raw/`, use `pfx_x`, `pfx_z` from the companion file.**
- `pfx_x_orig_in`, `pfx_z_orig_in`: PITCHf/x's own movement in inches, measured over
  the last 40 ft only. Not comparable to modern movement.
- `spin_rate`, `spin_direction`: inferred from movement, not measured. Measured spin
  (2015-16 only) is `release_spin_rate` in the companion file.
- `extension`: empty before 2015 and on 99.7%+ of 2015-16 pitches. Measured extension
  for 2015-16 is `release_extension` in the companion file.
- Pitches the cameras missed are kept, with an empty `pitch_type` and no tracking
  values (3.4% in 2008, 1.2% in 2009, under 1% after).
- `pitcher_height_in` comes from the feed's player record.

## extension.csv

One row per pitcher-season. `extension` is the headline number:

- 2015-16: `measured`, Savant's season average.
- 2008-14: `calculated`, a model trained on 2015-16 (PITCHf/x trajectories against
  measured extension) and applied backward. Needs 100+ tracked pitches.

`ext_carryback` is the pitcher's 2015 (else 2016) measured value, kept for reference;
the calculated value is used when the two differ. Accuracy and checks are in
`_logs/extension.json`. With the pitcher held out, the calculated value lands within
0.25 ft of measured 58% of the time and within 0.5 ft 88% of the time, and it
understates pitchers far from average.

Values are on the 2015-16 TrackMan scale (league average about 6.0 ft), which reads
lower than current Hawk-Eye extension (about 6.4 ft).
