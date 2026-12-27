"""League-wide tracking shift in vertical movement, 2008-2010.

The park adjustment (pitchfx_park.py) centres every season on its own league average, so a change
that hit every park at once is invisible to it. This script finds it from the same pitcher's
pitch in consecutive seasons (200+ pitches each, every pitch type): in an ordinary pair of
seasons the average change in park-adjusted vertical movement is about +0.1 in; from 2009 to
2010 it is -0.96 in, on fastballs, breaking balls and offspeed alike, with smaller steps either
side. Horizontal movement shows no consistent step and is left alone.

Writes data/pitchfx/season_shift.csv: `ivb_add_in` is added to park-adjusted vertical movement
to put that season on the 2011-16 scale (zero from 2011 on). pitchfx_tools.load_season()
applies it. Run from the repo root (about 2 minutes):

    python src/pitchfx_season_shift.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import pitchfx_tools as T

ROOT = Path("data/pitchfx")
REF_FROM, MIN_N = 2011, 200
FAM = {"FF": "fastball", "SI": "fastball", "FC": "cutter", "SL": "breaking", "ST": "breaking", "CU": "breaking", "KC": "breaking", "CH": "offspeed", "FS": "offspeed"}


def main():
    rows = []
    for y in range(2008, 2017):
        d = T.load_season(y, ROOT, season_shift=False)
        d = d[d.pfx_z_adj.notna() & d.pitch_type.isin(list(FAM))]
        s = np.where(d.pitcher_hand == "R", -1.0, 1.0)
        d = d.assign(hb=s * d.pfx_x_adj * 12, ivb=d.pfx_z_adj * 12)
        g = d.groupby(["pitcher_id", "pitch_type"]).agg(n=("hb", "size"), hb=("hb", "mean"), ivb=("ivb", "mean")).reset_index()
        rows.append(g[g.n >= MIN_N].assign(season=y)); print(y, flush=True)
    g = pd.concat(rows, ignore_index=True)
    pairs = {}
    for y in range(2008, 2016):
        a = g[g.season == y].merge(g[g.season == y + 1], on=["pitcher_id", "pitch_type"], suffixes=("_a", "_b"))
        dz, dx, fam = a.ivb_b - a.ivb_a, a.hb_b - a.hb_a, a.pitch_type.map(FAM)
        pairs[y] = {"pairs": len(a), "d_ivb_in": round(float(dz.mean()), 3), "se": round(float(dz.std() / np.sqrt(len(a))), 3), "d_hb_arm_side_in": round(float(dx.mean()), 3),
                    "d_ivb_by_family": {f: round(float(dz[fam == f].mean()), 2) for f in ("fastball", "cutter", "breaking", "offspeed")}}
    base = float(np.mean([pairs[y]["d_ivb_in"] for y in range(REF_FROM, 2016)]))     # ordinary year-to-year change for returning pitchers
    add, c = {y: 0.0 for y in range(2008, 2017)}, 0.0
    for y in range(REF_FROM - 1, 2007, -1):
        c += pairs[y]["d_ivb_in"] - base; add[y] = round(c, 2)
    out = pd.DataFrame({"season": list(add), "ivb_add_in": list(add.values())})
    out.to_csv(ROOT / "season_shift.csv", index=False)
    (ROOT / "_logs" / "season_shift.json").write_text(json.dumps({"ordinary_change_in": round(base, 3), "ivb_add_in": {str(k): v for k, v in add.items()},
                                                                   "same_pitch_next_season": {f"{y}->{y + 1}": v for y, v in pairs.items()}}, indent=1))
    print(out.to_string(index=False)); print("ordinary year-to-year change:", round(base, 3))


if __name__ == "__main__":
    main()
