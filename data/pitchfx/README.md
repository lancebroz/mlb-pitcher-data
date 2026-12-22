# PITCHf/x-era pitch data, 2008-2016

Separate from `data/raw/` (2023 on). One file per season, every pitch, regular season
and postseason (`game_type`: R, F, D, L, W).

| File | Source | Built by |
|---|---|---|
| `{season}.parquet` | Stats API live feed (same as `data/raw/`) | `src/backfill_pitchfx.py` |
| `savant/{season}.parquet` | Baseball Savant Statcast search | `src/fetch_savant_ref.py` |
| `extension.csv` | measured where it exists, model otherwise, see below | `src/pitchfx_extension.py` |
| `park_adjust.csv` | per-game camera offset and per-park-season scale, see below | `src/pitchfx_park.py` |
| (helpers) | movement formula, season loader | `src/pitchfx_tools.py` |
| `_logs/` | run summaries: games, pitch counts, share of each column filled | |

Join the two parquet files on `game_pk, at_bat_number, pitch_number` (both 0-based
at-bat numbering).

## What differs from `data/raw/`

- `release_x`, `release_z`: trajectory fit at y = 50 ft, as in `data/raw/`. Savant's
  `release_pos_x/z` for these seasons are the same fit evaluated at y = 54.5 ft.
- `start_speed`: speed at 50 ft, about 0.6 mph below an out-of-hand reading.
  `release_speed` is recomputed from the fit at 54.07 ft; Savant's own value is in the
  companion file (the two differ by 0.1 mph, one standard deviation).
- `pfx_x`, `pfx_z` (ft) in the season file are a plain `0.5 * a * t^2` and run 4-7% larger
  than Savant's convention. **Do not use them for analysis.** Use the companion file's
  `pfx_x`, `pfx_z` (Savant's published values, same convention as `data/raw/`), or
  `load_season()` in `src/pitchfx_tools.py`, which swaps them in and fills the few gaps
  with the formula below.
- Savant's movement formula for these seasons, recovered and checked pitch by pitch
  (`savant_movement()` in `src/pitchfx_tools.py`): spin-induced deflection from
  y = 54.5 ft to the front of the plate, with gravity removed and drag removed along the
  velocity direction at 54.5 ft. It matches Savant's vertical movement within 0.12 in
  (the rounding step) on 97% of pitches and within 0.25 in on 99.4-99.7%.
- Park and camera effects are large (see "Park adjustment" below). `pfx_x_adj`,
  `pfx_z_adj`, `release_pos_x_adj` and `release_pos_z_adj` from `load_season()` remove
  them; the published columns stay as they are.
- `pfx_x_orig_in`, `pfx_z_orig_in`: PITCHf/x's own movement in inches, measured over
  the last 40 ft only. Not comparable to modern movement.
- `spin_rate`, `spin_direction`: inferred from movement, not measured. Measured spin
  (2015-16 only) is `release_spin_rate` in the companion file.
- `extension`: empty before 2015 and on 99.7%+ of 2015-16 pitches. Measured extension
  for 2015-16 is `release_extension` in the companion file.
- Pitches the cameras missed are kept, with an empty `pitch_type` and no tracking
  values (3.4% in 2008, 1.2% in 2009, under 1% after).
- `pitcher_height_in` comes from the feed's player record.

## Park adjustment

PITCHf/x movement depends on where the pitch was thrown, for two separate reasons:

- **Scale (air).** Coors Field reads 19-21% low on every pitch type, every season, on
  both vertical and horizontal movement. No other park's scale is far from zero.
- **Offset (cameras).** A park's cameras add or subtract the same number of inches on
  every pitch type, and the number drifts from game to game. Safeco Field ran 3-6 in
  low on vertical movement from 2011 to 2016.

`park_adjust.csv` has one row per game: `scale_z`, `offset_z_in`, `scale_x`,
`offset_x_in` for movement, and `offset_rel_z_in`, `offset_rel_x_in` for the release
point at 54.5 ft (offset only; a scale term did not help in testing). Each pitcher's own pitch types are the yardstick (what his pitch does
across all parks), scale is fitted per park-season, and offset per game from every
pitcher in that game.

    adjusted = (published - offset) / scale        # inches; load_season() does this

Adjusted movement is the neutral-park equivalent, so it also removes the real altitude
effect at Coors. It will not match Savant's published numbers.

Hold-out test (effects estimated from half the pitchers, scored on the other half's
four-seamers), by season: a pitcher's start-to-start spread in vertical movement falls
from 1.6-2.5 in to 1.0-1.6 in, and his home/away gap from 1.1-1.7 in to 0.5-0.8 in.
Season averages for four-seam vertical movement change by more than 1 in for 19% of
pitcher-seasons.

Release point, same test: start-to-start spread in release height falls from
1.3-2.4 in to 0.9-1.3 in and the home/away gap from 0.9-1.7 in to 0.3-0.4 in. Release
side improves less (start-to-start 2.1-3.2 in to 1.9-2.4 in, home/away 0.8-1.6 in to
0.5-0.7 in), because much of a pitcher's side-to-side variation is real: where he
stands on the rubber. The adjustment also removes any real difference between mounds.
Details in `_logs/park_adjust.json`.

## extension.csv

One row per pitcher-season. `extension` is the headline number and `basis` says where
it came from:

| basis | Meaning |
|---|---|
| `measured` | 2015-16: Savant's measured average for that season |
| `later_season` | 2008-14: his measured average from 2015 (else 2016). `basis_season` holds the season used, so a display can note the later date |
| `calculated` | 2008-14: he was never measured, so the model's estimate |
| `none` | fewer than 100 tracked pitches and no measured season |

For 2008-14 that is 2,176 measured-later, 2,082 calculated and 386 none. `ext_calc` is
kept on every row.

The model is trained on 2015-16 (PITCHf/x trajectories against measured extension).
With the pitcher held out it lands within 0.25 ft of measured 59% of the time and within
0.5 ft 89% of the time (0.32 ft typical miss, against 0.42 ft for assuming league
average). It understates pitchers far from average: for the 170 pitcher-seasons more
than 0.6 ft from average, the typical miss is 0.49 ft. Details in `_logs/extension.json`.

Measured extension is very stable for a pitcher (r = 0.97 one year apart, 0.92 three
years apart in 2023-26 data), which is why a later measured season beats the model.

Values are on the 2015-16 TrackMan scale (league average about 6.0 ft), which reads
lower than current Hawk-Eye extension (about 6.4 ft).
