# PITCHf/x-era pitch data, 2008-2016

Separate from `data/raw/` (2023 on). One file per season, every pitch, regular season
and postseason (`game_type`: R, F, D, L, W).

| File | Source | Built by |
|---|---|---|
| `{season}.parquet` | Stats API live feed (same as `data/raw/`) | `src/backfill_pitchfx.py` |
| `savant/{season}.parquet` | Baseball Savant Statcast search | `src/fetch_savant_ref.py` |
| `extension.csv` | measured where it exists, model otherwise, see below | `src/pitchfx_extension.py` |
| `park_adjust.csv` | per-game camera offset and per-park-season scale, see below | `src/pitchfx_park.py` |
| `types/{season}.parquet`, `pitch_types.csv` | rebuilt pitch types, see below | `src/pitchfx_types.py` |
| `spin.csv` | a Statcast-scale spin rate per pitcher-season-pitch, see below | `src/pitchfx_spin.py` |
| `spin_efficiency.csv` | estimated active spin % for every fastball (FF, SI, FC) with 100+ pitches, see below | `src/pitchfx_spin_eff.py` |
| `ref/savant_active_spin.csv` | Savant active spin, 2025-26 fastballs: the training target for the estimate | from the Command Center's `overviewData.js` |
| `season_shift.csv` | league-wide corrections by season: inches added to park-adjusted vertical movement (2008-10) and to horizontal movement (every season), see below | `src/pitchfx_season_shift.py` |
| `ESTIMATES.md` | one-page plain-language summary of every estimated number; the Throwback tab links to it | by hand |
| `season_lines.csv` | official season pitching lines (ERA, IP, BF, SO, BB, HBP, HR, team) from the Stats API | `src/fetch_pitchfx_lines.py` (workflow: Fetch PITCHf/x-era Season Lines) |
| `throwback/` | static files behind the Command Center's Throwback tab, see below | `src/pitchfx_throwback.py` |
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

## Pitch types

MLBAM's tags from these seasons are not reliable enough for pitcher profiles: one
fastball is often split into "four-seam" and "sinker" (Tim Lincecum, 2008: 42% FF and
23% SI for a single fastball), the rules changed mid-season, and there is no sweeper.
`src/pitchfx_types.py` rebuilds them from the pitches:

1. **Cluster.** For each pitcher-season with 100+ tracked pitches, find his pitch groups
   in velocity and park-adjusted movement. Neighbouring groups are merged unless the
   data show a dip between them, or they are thrown to left- and right-handed batters
   at clearly different rates.
2. **Name.** A model trained on 2023-26 pitch groups names each one from its shape
   relative to his fastball, usage, location and the rest of his arsenal. Among cutter,
   slider, sweeper and curve, MLBAM's tags for that group break close calls.

Both models learn on 2023-26 data degraded to PITCHf/x noise levels, so training looks
like these seasons.

`types/{season}.parquet` has one row per pitch: `game_pk, at_bat_number, pitch_number,
pitch_type, basis`. `load_season()` joins it: `pitch_type` becomes the rebuilt type,
`pitch_type_mlbam` keeps the original and `pitch_type_basis` is one of

- `cluster`: pitcher-season clustered and named (98.7% of pitches)
- `pitch`: pitcher-season under 100 tracked pitches, each pitch named on its own
- `kept`: MLBAM's tag kept (untracked pitches, pitchouts, intentional balls, eephus,
  and knuckleballers' whole seasons)

`pitch_types.csv` has one row per pitcher-season-pitch: usage, velocity, movement
(inches, arm side positive, park-adjusted), what MLBAM called those pitches, and the
naming model's confidence.

Conventions:

- Names follow the 2023+ taxonomy, so sweepers (`ST`) exist: about 2% of pitches, around
  110 pitchers a season.
- Splitter vs changeup and knuckle curve vs curve are grip names that movement cannot
  separate. Those follow MLBAM's tag for the group.
- Two fastballs that overlap in this tracking become one. About one pitcher-season in
  five (500+ pitches) that MLBAM gave both a four-seamer and a sinker now has a single
  fastball, named for where the combined group sits (David Price 2012, Jake Arrieta 2016).

Accuracy, measured where the truth is known: 2023-26 pitches degraded to PITCHf/x noise,
tags hidden, every pitcher held out of training.

| | Agreement with MLB's tag |
|---|---|
| All pitches | 89% (90% on 2026) |
| Counting cutter / slider / sweeper / curve as one family | 96% |
| Four-seam 96%, changeup 97%, sinker 90% | |
| Sweeper 85%, curve 84%, slider 80%, cutter 71% | |
| Median pitcher | 95%; half of pitchers at 95%+, 18% under 80% |

The misses are mostly names inside the breaking-ball family, where MLB's own tag often
follows what the pitcher calls the pitch. The MLBAM tie-break is not part of this test
(modern tags are the answer key), so naming on the real seasons should run a little
better than the table. Agreement with MLBAM's original tags is 76% for 2008, 80% for
2009-11 and 82-85% for 2012-16; most of the gap is the fastball clean-up.

Rebuild: `python src/pitchfx_types.py --train` (about 12 min, needs `data/raw/`), then
`python src/pitchfx_types.py` (about 10 min). `types/models.joblib` holds the trained
models (scikit-learn 1.9.1). Details in `_logs/pitch_types.json`.

## Season shift (2008-2010)

The park adjustment centres each season on its own league average, so it cannot see a change
that hit every park at once. The same pitcher's pitch in consecutive seasons can
(`src/pitchfx_season_shift.py`, 200+ pitches each season, 640-720 pairs per pair of seasons):

| Seasons | Change in park-adjusted vertical movement (in) | Fastball / breaking / offspeed |
|---|---|---|
| 2008 to 2009 | -0.22 | -0.16 / -0.23 / -0.39 |
| 2009 to 2010 | -0.96 | -0.98 / -0.81 / -1.26 |
| 2010 to 2011 | -0.20 | -0.30 / -0.05 / -0.36 |
| 2011 to 2016, each pair | -0.02 to +0.20 (mean +0.09) | |

It is an offset, the same on every pitch type (no slope against the size of the movement).
Horizontal movement changes by 0.25 in or less with no consistent direction across pitch types and
is not touched. `season_shift.csv` holds what is added to put a season on the 2011-16 scale, after
taking out the ordinary +0.09: **2008 -1.65 in, 2009 -1.34 in, 2010 -0.29 in**. The size is good
to about 0.2 in.

`load_season()` adds it to `pfx_z_adj` (pass `season_shift=False` for the park adjustment alone).
`pfx_z` (published) is untouched. Pitch types for 2008-10 were re-run on the shifted scale
(Dec 27, 2026): 3-6% of pitches changed name, mostly a second fastball separating from the
four-seamer, and the league fastball mix is now steady across all nine seasons. Measuring the
shift again on the new types gives -1.68 / -1.39 / -0.33; the file keeps the original values.

### Sideways offset (every season)

The same script measures a second league-wide error, this one between hands. Right- and
left-handers' pitches are mirror images on average: on 2023-26 tracking the midpoint of the two
hands' mean horizontal movement (catcher's view) is 0.0-0.2 in for every pitch type but the curve
(0.4). In PITCHf/x that midpoint, less the modern one, is:

| Season | FF | SI | FC | SL | CU | CH | Removed (`hb_add_in`) |
|---|---|---|---|---|---|---|---|
| 2008 | 0.62 | 0.32 | -0.13 | 0.31 | 0.83 | 1.04 | -0.57 |
| 2009 | 0.33 | 0.43 | -0.08 | 0.51 | 0.40 | 0.97 | -0.47 |
| 2010 | 0.55 | 0.76 | -0.05 | 0.59 | 0.96 | 0.90 | -0.66 |
| 2011 | 1.14 | 1.35 | 1.09 | 1.33 | 1.32 | 1.79 | -1.32 |
| 2012 | 0.92 | 1.49 | 1.12 | 1.48 | 1.86 | 1.56 | -1.33 |
| 2013 | 1.45 | 1.39 | 1.40 | 1.20 | 1.12 | 1.94 | -1.45 |
| 2014 | 1.31 | 1.22 | 1.48 | 1.02 | 1.33 | 1.88 | -1.34 |
| 2015 | 1.13 | 1.11 | 1.33 | 1.19 | 1.98 | 1.71 | -1.30 |
| 2016 | 1.51 | 1.17 | 1.60 | 1.34 | 1.43 | 1.80 | -1.48 |

So all movement sat toward the first-base side: right-handers showed less arm-side run than they
had and left-handers more. It is additive (fastballs and curves move the same way), and it is in
the published values too. `load_season()` adds `hb_add_in` to `pfx_x_adj` for both hands;
`pfx_x` is untouched.

How sure: the pitch-type midpoints depend a little on where the type boundaries fall. Measured
again after re-running pitch types on corrected movement they are about 0.1 in larger (0.2 in
2016). A type-free version (each pitcher's FF + SI pooled, MLBAM tags) gives about 0.3 in less
(0.0-0.3 in 2008-10, 0.85-1.2 in 2011-15, 1.5 in 2016), but pooled midpoints wander by 0.15 in
from year to year on modern data because pitch mix differs by hand. Treat the size as good to
about 0.3 in.

Pitch types for all nine seasons were re-run on the corrected movement (Dec 28, 2026): 3-5% of
pitches changed name per season, mostly FF to SI for right-handers; agreement with MLBAM's tags
moved by less than half a point either way.

`pitchfx_spin_eff.py` does not use `pfx_x_adj`; it measures and removes the same offset itself, in
ft/s^2 on the trajectory-fit acceleration, and also evens out a vertical difference between
hands on fastballs (right-handers about 1 ft/s^2 lower in 2011-14) that is not a clean offset
across pitch types and is not applied to displayed movement.

## Spin rate

The `spin_rate` column in the season files is inferred from movement, so it only counts spin
that moves the ball. Against Savant's measured spin in 2015-16 it averages 96-98% for
four-seamers, sinkers and changeups (but tracks individual pitchers poorly: r = 0.2 for
four-seamers), 57% for curves, 51% for cutters and 34% for sliders. Do not show it as a spin rate.

`spin.csv` gives one spin rate per pitcher-season-pitch on the Statcast scale, with a `basis`:

- `measured`: 2015-16, his own readings that season.
- `later_season`: 2008-14, his measured value for the same pitch in 2016 (else 2015), carried
  back unchanged; `basis_season` is the source year. 57% of 2008-14 pitches (29% in 2008,
  88% in 2014).
- `estimated`: never measured; a model from pitch type, velocity, movement and his fastball.
  Held-out error is 134-251 rpm by pitch, barely better than league-average spin for that pitch
  at his velocity, so it is a placeholder, not a measurement.

Readings are averaged after dropping misreads (under 75% of the pitch's own 75th percentile).
2015 needs this: 15% of its slider readings are under 1,200 rpm. After trimming, the same
pitcher's pitch agrees between 2015 and 2016 to 56 rpm (four-seam), 82 (slider), 102 (curve),
106 (changeup). 2016 is preferred as the source for that reason. Carrying back is not scaled by
velocity: on 2023-26 data scaling made it worse. The Throwback tab ranks spin against measured
2015-16 values for the same pitch and pitcher hand.

## Spin efficiency (estimated)

Nothing measured the spin axis in these seasons, so `spin_efficiency.csv` is a model estimate of
Savant's active spin %. It is trained on 2025-26 fastballs (Savant publishes the answer) using only
inputs that exist for 2008-16: season-mean spin-induced acceleration (size and direction),
velocity, and a spin rate where `spin.csv` has one. `basis` follows `spin.csv`:

| `basis` | Spin rate used | Typical miss, four-seam (points) | Sinker | Cutter |
|---|---|---|---|---|
| `measured` (2015-16) | his own that season | 2.8 | 4.9 | 5.8 |
| `later_season` (2008-14) | carried back from 2016 / 2015 | 3.3 at one season back, 4.1 at eight | 4.5-5.0 | 4.9-6.2 |
| `estimated` | none: movement and velocity only | 4.4 | 5.5 | 6.9 |

Typical miss is RMSE against Savant on 2025-26 pitchers held out of the model, with old-era
movement noise added (0.4 ft/s^2 on the season mean); it is repeated per row as `expected_error`.
Gaps of four to eight seasons are imitated by adding the expected extra spin change to
three-season pairs. For scale: Savant's four-seam values have an SD of 7.7 across pitchers and
move 2.8 for the same pitcher from one season to the next. Movement-only estimates are
compressed: true values under 80 come out about 4 high, values over 94 about 2 low.
`eff_movement_only` is on every row for comparison.

Two adjustments matter:

- Movement is park-adjusted in both eras. Savant's active spin does not fall at Coors; raw
  movement does (about 20%).
- 2008-10 are moved to the 2011-16 tracking scale first (vertical only; see "Season shift"). The
  script measures the shift itself on the trajectory-fit acceleration: -1.75 ft/s^2 for 2008,
  -1.50 for 2009, -0.37 for 2010 (1 ft/s^2 is about 1 in of movement).

- Hands are made mirror images, as they are on modern tracking (right- and left-handers' mean
  fastball movement mirrors within 0.2 ft/s^2 in 2023-26). PITCHf/x movement sits toward the
  first-base side for everyone: 0.3-0.6 ft/s^2 in 2008-10, 1.2-1.5 from 2011, on every pitch type
  (in inches of Savant-convention movement: about 0.6, then 1.4). Right-handers' fastballs also
  read about 1 ft/s^2 lower than left-handers' in 2011-14. Both are removed here, per season.
  Without this, left-handed four-seamers averaged 92.5 against 87.6 for right-handers; Savant's
  2025-26 values are 91.1 and 90.0. Displayed movement has the sideways offset removed separately (see "Sideways offset").

Checks on the real seasons: league four-seam mean 91.1-91.3 in 2015-16 (Savant 2025-26: 90.3), 88.0
in 2008; by hand, four-seam 90.4 left / 89.6 right, sinker 86.8 / 84.7, cutter 44.5 / 49.2 (Savant
2025-26: 91.1 / 90.0, 86.2 / 85.3, 45.9 / 47.8); same pitch 2015 vs 2016, r 0.84 and RMSE 3.9
(four-seam); 107 fastballs thrown in both 2015-16 and 2025-26 are 1.1 above Savant's modern value on
average (r 0.76 across ten years). Seasons where two fastballs were merged into one pitch type get a
blended value.

Rebuild: `python src/pitchfx_spin_eff.py --modern-root data/raw` (under a minute).

## Throwback tab files

`throwback/` is what the Command Center's Throwback tab reads, straight from this repo
(`raw.githubusercontent.com/.../data/pitchfx/throwback/`). Nothing on the backend.

| File | Contents |
|---|---|
| `index.json` | every pitcher with a page, and his seasons (`[season, team, tracked pitches]`) |
| `{season}/league.json` | league references for both pitcher hands (release, results percentiles, rates and run value by pitch × batter side × count, velocity and spin pools) and one record per pitcher: official line, pitch list, release-model inputs, three-line summary |
| `{season}/p/{id}.json` | his typed, tracked regular-season pitches, packed |
| `{season}/rvbase.json` | league-average run value by location for the Success map's "Vs League" view, fetched when that view is first opened |

A pitcher-season gets a page with 100+ tracked, typed pitches (5,462 pages, 1,624 pitchers).

Packed pitch file: one character per pitch for pitch type (`t`, index into `types`), count and
batter side (`c` = 12 × left-handed batter + 3 × balls + strikes) and batted-ball result (`e`: 0
none, 1 single … 4 home run); two characters per pitch (12 bits, base 64, `A-Za-z0-9-_`) for the
flags (`f`) and for plate x/z, movement, velocity, movement-based spin and run value, each scaled
across a fixed range (4095 = missing). Movement is park-adjusted; `g` lists each game with its
camera offset and park scale so the published value can be rebuilt. `decodePitches()` in
`pitcher-live-hub/frontend/src/throwbackView.js` is the reader.

`rvbase.json`: for each pitch type × pitcher hand × batter side with 2,500+ pitches across the
season and its two neighbours, the league's average run value per pitch (runs × 1,000,
batter-positive) in 32 × 32 cells of 1.5 in (`plate_x` from -2 ft, catcher's view; `plate_z` from
0.5 ft; row-major from the bottom), the same grid as the modern tab's table. The modern table
averages expected run value cell by cell. These seasons have only actual results, which are too
noisy for that: in a held-out test a smoothed surface predicted better than any cell average for
every pitch type. So each table is the season's own mean for that pitch type and matchup plus a
Gaussian-smoothed surface of the deviation from the mean, pooled over three seasons and smoothed
more for rarer matchups (1.5 in for the commonest, 3.6 in for the rarest). 35-37 tables a season;
99.8% of pitches have one. Check on 2013: across the league the average pitch misses the table by
0.005 runs per cell, against 0.018 for the flat per-type baseline; pitches more than 1 ft off
the centre of the plate read about 0.005 runs worse than the table says, for everyone.

The three-line summary scores every fact about a pitcher against league norms for the same
season, pitcher hand, pitch type and batter side (usage, two-strike usage, velocity, movement,
whiffs, chases, ground balls, release point, strikeout / walk / ground-ball / zone rates, and
the strikeout gap between batter sides), then writes one line of each kind: a shape line (velocity,
movement or release point), a usage line and a results line. Within each kind the most unusual
trait wins, with a small edge for facts about one batter side or his results as a whole, and
the three are ordered most unusual first. A pitch that already has a line counts for less in
the next, so the lines are not all about one pitch. A kind with nothing unusual (under 0.9 SD)
gets a plain line: his main pitch's velocity, what he throws most, or his strikeout and walk rates.

Rebuild: `python src/pitchfx_throwback.py` (about 3 minutes). After a change to the summary
wording only, `--no-pitches` rewrites the league files and leaves the 5,462 pitch files alone.
