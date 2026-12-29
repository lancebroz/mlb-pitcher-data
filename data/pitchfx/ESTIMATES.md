# Throwback tab: how the estimated numbers are made

PITCHf/x (2008–2016) tracked each pitch's path, speed and location. It did not track extension, arm angle, spin rate or spin axis. Those are filled in as below. On the tab, **amber** marks any number that was not measured that season: a year (’16) means measured that year and carried back, **est** means modeled.

"Typical miss" is how far the estimate lands from the real value for a typical pitcher (root-mean-square error), from tests where the real value is known. About two in three land inside it.

| Number | Where it comes from | Typical miss |
|---|---|---|
| Pitch types | Re-sorted from velocity and movement: each pitcher's pitches are clustered, then named by a model trained on 2023–26 pitches. | 89% of pitches match MLB's tag in testing; 96% if cutter / slider / sweeper / curve count as one family |
| Movement | Park-adjusted: per-game camera offsets and thin air (Coors) removed. | Start-to-start scatter drops from 1.6–2.5 in to 1.0–1.6 in |
| Movement, 2008–10 | Vertical break lowered 1.65 in (2008), 1.34 in (2009), 0.29 in (2010) to match 2011–16 tracking. | About ±0.2 in on the size of the shift |
| Movement, sideways | A sideways offset that hit every pitcher is removed from horizontal break: 0.5–0.7 in (2008–10), 1.3–1.5 in (2011–16). Right-handers get that much arm-side run back; left-handers lose it. | About ±0.3 in on the size of the offset |
| Release height and side | Park-adjusted, taken at his release distance. | — |
| Extension | His 2015 or 2016 measurement, carried back (’15 / ’16). Otherwise calculated from where his pitch paths converge (est). | Carried back: 0.12 ft one year back, 0.29 ft seven years back. Calculated: 0.32 ft |
| Arm angle | From release point and height. Never measured in this era. | About 5° |
| Spin rate | His measured rate that season (2015–16), else his 2016 or 2015 rate carried back (’16 / ’15), else modeled from pitch type, velocity and movement (est, no percentile shown). | Carried back: 60–120 rpm. Modeled: 130–250 rpm, close to league-typical |
| Spin efficiency | Fastballs only, always an estimate. A model of Savant's active spin, trained on 2025–26, from movement, velocity and spin rate. | Four-seam: 2.8 points with his own spin rate, 3.3–4.1 carried back, 4.4 on movement alone. Sinker 4.5–5.5. Cutter 5–7 |

## Things to know

- **Merged fastballs.** When a four-seamer and sinker overlap in this tracking they become one pitch (about 1 in 5 pitchers MLB gave both). Its movement and efficiency are a blend.
- **Pitch names can change** between a pitcher's seasons (a cutter one year, four-seamer the next).
- **2008–10 shift.** The same pitcher's pitches read 0.96 in less vertical in 2010 than in 2009, on every pitch type, with smaller steps in 2009 and 2011. Ordinary seasons differ by about 0.1 in. "Published" on the Break plot shows the original values.
- **Sideways offset.** Right- and left-handers' pitches mirror each other on modern tracking. In PITCHf/x everything sat toward the first-base side, by the same amount on every pitch type. It is now removed from the Break plot and from the data the pitch types are sorted on; "Published" shows the original values. A second way of measuring it gives about 0.3 in less, hence the ±0.3.
- **Carried-back numbers assume he did not change.** A pitcher who lost velocity by 2016 probably had a little more spin earlier (a few dozen rpm on a fastball).
- **Movement-only efficiency is compressed.** True values under 80% come out about 4 points high; values over 94% about 2 low.
- **Not available for these seasons:** exit velocity, barrels, expected stats (xwOBA, xRV), Stuff+ and Location+. FIP and xFIP use FanGraphs constants for the season; run values use that season's league.

Full method and test results: [README.md](README.md).
