#!/usr/bin/env python3
"""
A spin rate for every pitcher-season-pitch in the PITCHf/x era (2008-2016), on the Statcast scale.

The `spin_rate` in the season files is inferred from movement, so it only counts the spin that
moves the ball. It runs near the measured figure for four-seamers, sinkers and changeups on
average (though not pitcher by pitcher) and far below it for anything with gyro spin: about
a third of the real number for sliders, half for cutters, 57% for curves. It is not a spin rate.

Measured spin exists for 2015-16 only (Savant, in the companion files). So, per pitch:

  measured       2015-16, his own readings that season (20+)
  later_season   2008-14: his measured value for the same pitch in 2016, else 2015, carried back
                 as is. `basis_season` says which year.
  estimated      never measured: a model from the pitch's type, velocity, movement and his
                 fastball. Little better than the league-average spin for that pitch at his
                 velocity, so treat it as a placeholder.

Readings are averaged after dropping misreads (anything under 75% of the pitch's own 75th
percentile). 2015 needs it: 15% of that year's slider readings are under 1,200 rpm.

Carrying a value back is done without scaling for velocity; on 2023-26 data scaling made it
worse (it over-corrects for pitchers who threw harder when younger).

    python src/pitchfx_spin.py        # about 4 minutes, needs scikit-learn

Writes data/pitchfx/spin.csv and data/pitchfx/_logs/spin.json.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pitchfx_tools as T  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path("data/pitchfx")
SEASONS = list(range(2008, 2017))
FAMILY = {"FF": "fb", "SI": "fb", "FC": "fb", "SL": "br", "ST": "br", "CU": "br", "KC": "br", "CH": "off", "FS": "off"}
FEATS = ["tcode", "velo", "hb", "ivb", "feed", "mag", "relz", "relx", "fb_velo", "fb_feed", "fb_hb", "fb_ivb", "dv", "lgbu"]
MIN_READ, MIN_GROUP = 20, 30


def trimmed(x):
    """Mean of the readings after dropping misreads, which sit far below the rest."""
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return np.nan
    return float(x[x >= 0.75 * np.quantile(x, 0.75)].mean())


def groups():
    parts = []
    for season in SEASONS:
        d = T.load_season(season, ROOT)
        d = d[(d.game_type == "R") & d.vy0.notna() & (d.pitch_type != "") & ~d.pitch_type.isin(["PO", "IN", "UN", "AB"])]
        d = d.assign(hb=np.where(d.pitcher_hand == "R", -1.0, 1.0) * d.pfx_x_adj * 12, ivb=d.pfx_z_adj * 12, relx=d.release_pos_x_adj.abs(),
                     meas=d.spin_rate_measured if season >= 2015 else np.nan)
        g = d.groupby(["pitcher_id", "pitch_type"]).agg(
            name=("pitcher_name", "first"), hand=("pitcher_hand", "first"), n=("hb", "size"), velo=("release_speed", "mean"), hb=("hb", "mean"),
            ivb=("ivb", "mean"), feed=("spin_rate", "mean"), relz=("release_pos_z_adj", "mean"), relx=("relx", "mean"),
            n_read=("meas", "count"), spin_read=("meas", lambda x: trimmed(x.values))).reset_index()
        g["season"] = season
        parts.append(g[g.n >= MIN_GROUP])
        print(season, len(parts[-1]), flush=True)
    g = pd.concat(parts, ignore_index=True)
    g["mag"] = np.hypot(g.hb, g.ivb)
    fb = g[g.pitch_type.isin(["FF", "SI"])].sort_values("n").groupby(["season", "pitcher_id"]).tail(1).set_index(["season", "pitcher_id"])
    g = g.join(fb[["velo", "feed", "hb", "ivb"]].add_prefix("fb_"), on=["season", "pitcher_id"])
    g["dv"] = g.velo - g.fb_velo
    return g


def carry_back(g):
    """For each pitch without its own reading, his measured value for the matching pitch in 2016, else 2015."""
    have = g[(g.n_read >= MIN_READ) & g.spin_read.notna()]
    by = {k: v for k, v in have.groupby("pitcher_id")}
    spin, basis, src = [], [], []
    for r in g.itertuples():
        if r.n_read >= MIN_READ and np.isfinite(r.spin_read):
            spin.append(r.spin_read); basis.append("measured"); src.append(r.season)
            continue
        found = None
        cand = by.get(r.pitcher_id)
        if cand is not None:
            for yr in (2016, 2015):
                c = cand[(cand.season == yr) & (cand.season != r.season)]
                if not len(c):
                    continue
                dist = np.hypot(c.hb - r.hb, c.ivb - r.ivb).values
                dvel = np.abs(c.velo - r.velo).values
                same = (c.pitch_type == r.pitch_type).values & (dvel <= 7) & (dist <= 7)
                near = (c.pitch_type.map(FAMILY) == FAMILY.get(r.pitch_type, "x")).values & (dvel <= 3) & (dist <= 4.5)
                pick = np.where(same)[0] if same.any() else np.where(near)[0]
                if len(pick):
                    i = pick[np.argmin(dist[pick])]
                    found = (float(c.spin_read.iloc[i]), yr)
                    break
        if found:
            spin.append(found[0]); basis.append("later_season"); src.append(found[1])
        else:
            spin.append(np.nan); basis.append("estimated"); src.append(np.nan)
    return np.array(spin), np.array(basis), np.array(src)


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    g = groups()
    g["tcode"] = g.pitch_type.astype("category").cat.codes
    tr = g[(g.n_read >= 40) & g.spin_read.notna()].copy()
    bu = (tr.spin_read / tr.velo).groupby(tr.pitch_type).mean()
    g["lgbu"] = g.velo * g.pitch_type.map(bu)
    tr["lgbu"] = tr.velo * tr.pitch_type.map(bu)
    kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, categorical_features=[0], random_state=0)
    rm = lambda e: round(float(np.sqrt(np.mean(np.square(e)))), 1)

    # held-out check of the model, and of 2015 against 2016 for the same pitcher and pitch
    pred = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, groups=tr.pitcher_id):
        pred[b] = HistGradientBoostingRegressor(**kw).fit(tr.iloc[a][FEATS], tr.spin_read.iloc[a]).predict(tr.iloc[b][FEATS])
    tr["pred"] = pred
    check = {pt: {"groups": int(len(x)), "model_rmse": rm(x.pred - x.spin_read), "league_avg_rmse": rm(x.lgbu - x.spin_read),
                  "movement_spin_rmse": rm(x.feed - x.spin_read), "mean_measured": round(float(x.spin_read.mean())),
                  "mean_movement_spin": round(float(x.feed.mean()))} for pt, x in tr.groupby("pitch_type") if len(x) >= 50}
    j = tr[tr.season == 2015].merge(tr[tr.season == 2016], on=["pitcher_id", "pitch_type"], suffixes=("_a", "_b"))
    yoy = {pt: {"pairs": int(len(x)), "rmse": rm(x.spin_read_a - x.spin_read_b)} for pt, x in j.groupby("pitch_type") if len(x) >= 30}

    model = HistGradientBoostingRegressor(**kw).fit(tr[FEATS], tr.spin_read)
    spin, basis, src = carry_back(g)
    est = basis == "estimated"
    ok = est & g.pitch_type.isin(tr.pitch_type.unique()).values & g.fb_velo.notna().values
    spin[ok] = model.predict(g.loc[ok, FEATS])
    g["spin"], g["basis"], g["basis_season"] = np.round(spin), np.where(est & ~ok, "none", basis), src
    out = g[["season", "pitcher_id", "name", "hand", "pitch_type", "n", "spin", "basis", "basis_season", "n_read", "feed"]].rename(
        columns={"n": "pitches", "n_read": "readings", "feed": "movement_spin"})
    out["movement_spin"] = out.movement_spin.round()
    out.sort_values(["season", "pitcher_id", "pitches"], ascending=[True, True, False]).to_csv(ROOT / "spin.csv", index=False)

    old = g[g.season <= 2014]
    share = (old.groupby("basis").n.sum() / old.n.sum()).round(3).to_dict()
    log = {"rows": int(len(g)), "basis_counts": g.basis.value_counts().to_dict(), "pitch_share_2008_2014": share,
           "pitch_share_by_season": {int(s): (x.groupby("basis").n.sum() / x.n.sum()).round(3).to_dict() for s, x in g.groupby("season")},
           "model_check_pitcher_held_out": check, "same_pitch_2015_vs_2016": yoy}
    (ROOT / "_logs" / "spin.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: log[k] for k in ("rows", "basis_counts", "pitch_share_2008_2014", "pitch_share_by_season", "same_pitch_2015_vs_2016")}, indent=1))


if __name__ == "__main__":
    main()
