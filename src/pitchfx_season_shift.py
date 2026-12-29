"""League-wide tracking shift in vertical movement, 2008-2010.

The park adjustment (pitchfx_park.py) centres every season on its own league average, so a change
that hit every park at once is invisible to it. This script finds it from the same pitcher's
pitch in consecutive seasons (200+ pitches each, every pitch type): in an ordinary pair of
seasons the average change in park-adjusted vertical movement is about +0.1 in; from 2009 to
2010 it is -0.96 in, on fastballs, breaking balls and offspeed alike, with smaller steps either
side. Horizontal movement shows no consistent step and is left alone.

Sideways there IS a league-wide offset, but it shows up between hands, not between seasons.
Right- and left-handers' pitches are mirror images on average: on 2023-26 tracking the midpoint
of the two hands' mean horizontal movement (catcher's view) is within 0.2 in of zero for every
pitch type but the curve. In PITCHf/x that midpoint is about +0.6 in in 2008-10 and +1.4 in from
2011, on every pitch type, so everything sits toward the first-base side. `hb_add_in` removes
it (after subtracting the small modern midpoint for each pitch type).

Writes data/pitchfx/season_shift.csv: `ivb_add_in` is added to park-adjusted vertical movement
to put that season on the 2011-16 scale (zero from 2011 on), and `hb_add_in` is added to
park-adjusted horizontal movement (`pfx_x`, catcher's view, same sign for both hands).
pitchfx_tools.load_season() applies both. Run from the repo root (about 3 minutes):

    python src/pitchfx_season_shift.py --modern-root data/raw [--keep-vertical]

--keep-vertical leaves `ivb_add_in` as it is in the file and only re-measures the sideways offset.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import pitchfx_tools as T

ROOT = Path("data/pitchfx")
REF_FROM, MIN_N = 2011, 200
FAM = {"FF": "fastball", "SI": "fastball", "FC": "cutter", "SL": "breaking", "ST": "breaking", "CU": "breaking", "KC": "breaking", "CH": "offspeed", "FS": "offspeed"}


HAND_TYPES = ["FF", "SI", "FC", "SL", "CH", "CU"]


def midpoints(g):
    """Midpoint of right- and left-handers' mean horizontal movement (in, catcher's view) by season and pitch type."""
    m = g[g.pitch_type.isin(HAND_TYPES)].groupby(["season", "pitch_type", "pitcher_hand"]).x.agg(["mean", "size"]).unstack()
    return pd.DataFrame({"mid": (m[("mean", "R")] + m[("mean", "L")]) / 2, "w": np.minimum(m[("size", "R")], m[("size", "L")])}).reset_index()


def modern_midpoints(root):
    fr = []
    for f in sorted(glob.glob(f"{root}/*/monthly/*.parquet")):
        y = int(Path(f).parts[-3])
        if y >= 2023:
            d = pd.read_parquet(f, columns=["pitcher_id", "pitcher_hand", "pitch_type", "pfx_x"])
            fr.append(d[d.pitch_type.isin(HAND_TYPES) & d.pfx_x.notna()].assign(season=y))
    m = pd.concat(fr)
    g = m.groupby(["season", "pitcher_id", "pitcher_hand", "pitch_type"]).pfx_x.agg(n="size", x="mean").reset_index()
    g["x"] *= 12                                   # the modern files hold feet
    mp = midpoints(g[g.n >= MIN_N])
    return mp.groupby("pitch_type").apply(lambda d: float(np.average(d.mid, weights=d.w)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modern-root", default="data/raw")
    ap.add_argument("--keep-vertical", action="store_true")
    args = ap.parse_args()
    rows = []
    for y in range(2008, 2017):
        d = T.load_season(y, ROOT, season_shift=False)
        d = d[d.pfx_z_adj.notna() & d.pitch_type.isin(list(FAM))]
        s = np.where(d.pitcher_hand == "R", -1.0, 1.0)
        d = d.assign(hb=s * d.pfx_x_adj * 12, ivb=d.pfx_z_adj * 12, x=d.pfx_x_adj * 12)
        g = d.groupby(["pitcher_id", "pitcher_hand", "pitch_type"]).agg(n=("hb", "size"), hb=("hb", "mean"), ivb=("ivb", "mean"), x=("x", "mean")).reset_index()
        rows.append(g[g.n >= MIN_N].assign(season=y)); print(y, flush=True)
    g = pd.concat(rows, ignore_index=True)
    base = modern_midpoints(args.modern_root)
    mp = midpoints(g); mp["excess"] = mp.mid - mp.pitch_type.map(base)
    side = {int(y): round(float(np.average(d.excess, weights=d.w)), 2) for y, d in mp.groupby("season")}
    side_by_type = {int(y): {r.pitch_type: round(float(r.excess), 2) for r in d.itertuples()} for y, d in mp.groupby("season")}
    pairs = {}
    for y in range(2008, 2016):
        a = g[g.season == y].merge(g[g.season == y + 1], on=["pitcher_id", "pitch_type"], suffixes=("_a", "_b"))
        dz, dx, fam = a.ivb_b - a.ivb_a, a.hb_b - a.hb_a, a.pitch_type.map(FAM)
        pairs[y] = {"pairs": len(a), "d_ivb_in": round(float(dz.mean()), 3), "se": round(float(dz.std() / np.sqrt(len(a))), 3), "d_hb_arm_side_in": round(float(dx.mean()), 3),
                    "d_ivb_by_family": {f: round(float(dz[fam == f].mean()), 2) for f in ("fastball", "cutter", "breaking", "offspeed")}}
    base_v = float(np.mean([pairs[y]["d_ivb_in"] for y in range(REF_FROM, 2016)]))   # ordinary year-to-year change for returning pitchers
    add, c = {y: 0.0 for y in range(2008, 2017)}, 0.0
    for y in range(REF_FROM - 1, 2007, -1):
        c += pairs[y]["d_ivb_in"] - base_v; add[y] = round(c, 2)
    log_path = ROOT / "_logs" / "season_shift.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    if args.keep_vertical and (ROOT / "season_shift.csv").exists():
        add = pd.read_csv(ROOT / "season_shift.csv").set_index("season").ivb_add_in.to_dict()
    else:
        log.update({"ordinary_change_in": round(base_v, 3), "ivb_add_in": {str(k): v for k, v in add.items()}, "same_pitch_next_season": {f"{y}->{y + 1}": v for y, v in pairs.items()}})
    out = pd.DataFrame({"season": list(add), "ivb_add_in": list(add.values()), "hb_add_in": [-side[y] for y in add]})
    out.to_csv(ROOT / "season_shift.csv", index=False)
    log.update({"hb_add_in": {str(y): -v for y, v in side.items()}, "hand_midpoint_excess_by_pitch_type_in": {str(y): v for y, v in side_by_type.items()},
                "modern_hand_midpoint_in": {k: round(float(v), 2) for k, v in base.items()}})
    log_path.write_text(json.dumps(log, indent=1))
    print(out.to_string(index=False)); print("modern midpoints:", base.round(2).to_dict()); print(pd.DataFrame(side_by_type).T.to_string())


if __name__ == "__main__":
    main()
