#!/usr/bin/env python3
"""
One extension number per pitcher-season for the PITCHf/x era (2008-2016).

PITCHf/x never measured release distance. This trains a model on 2015-16, where the
same PITCHf/x trajectory fits exist alongside Savant's measured (TrackMan) extension,
and applies it to 2008-2014.

Inputs per pitcher-season, all from the trajectory fit plus height:
  * where his pitches' back-projected paths bunch most tightly (several variants:
    all pitches, within game, within pitch type, within game and pitch type,
    horizontal only, vertical only), and how tight that bunch is
  * the same idea scored by the area of the release-point ellipse, with stray
    pitches trimmed and with home games only (after Matthew Mata's Hardball Times
    method)
  * the within-game-and-pitch-type variances and covariance of position at 50 ft
    and trajectory slope
  * mean release position and release angles at 55 ft, velocity, their spreads,
    fastball share, height

Reads:
    data/pitchfx/{season}.parquet           2008-2016
    data/pitchfx/savant/{season}.parquet    2015-2016 (measured extension)
Writes:
    data/pitchfx/extension.csv
    data/pitchfx/_logs/extension.json

`extension` in the output is the headline number, and `basis` says where it came from:

    measured       his measured average for that season (2015-16)
    later_season   2008-14, his measured average from 2015 (else 2016); the season
                   used is in `basis_season`, so displays can note the later date
    calculated     2008-14, no measured season exists, so the model's estimate
    none           fewer than 100 tracked pitches and no measured season

`ext_calc` is kept for every pitcher-season, whatever the headline uses.

Usage (from repo root):
    python src/pitchfx_extension.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path("data/pitchfx")
SEASONS = range(2008, 2017)
TRAIN_SEASONS = (2015, 2016)
MIN_TRAIN = 300     # pitches for a pitcher-season to train or be scored in validation
MIN_CALC = 100      # pitches for a calculated value to be written at all
DROP_TYPES = {"", "PO", "IN", "EP", "FA", "UN", "AB"}
FB = {"FF", "SI", "FC"}
COLS = ["season", "game_pk", "at_bat_number", "pitch_number", "pitcher_id", "pitcher_name", "pitcher_hand",
        "pitcher_height_in", "pitch_type", "top_bottom", "release_x", "release_y", "release_z",
        "vx0", "vy0", "vz0", "ax", "ay", "az"]

GEOM = ["x55s", "z55", "vra", "hras", "v55"]
SPREAD = ["x55_sd", "z55_sd", "vra_sd", "hra_sd", "fb_share"]
CLUS = ["v_x50", "v_thx", "c_xth", "piv_x", "v_z50", "v_thz", "c_zth", "piv_z",
        "yc_all", "yc_game", "yc_type", "yc_gametype", "yc_xgt", "yc_zgt",
        "min_gametype", "min_zgt", "min_xgt"]
ELLIPSE = [f"m_{tag}_{nm}" for nm in ("all", "trim", "home", "hometrim") for tag in ("det", "tr", "z")]
FEATURES = ["hft", "zrel", "xrel"] + GEOM + SPREAD + CLUS + ELLIPSE


def load():
    frames = []
    for yr in SEASONS:
        df = pd.read_parquet(ROOT / f"{yr}.parquet", columns=COLS)
        sv = ROOT / "savant" / f"{yr}.parquet"
        if yr in TRAIN_SEASONS and sv.exists():
            s = pd.read_parquet(sv, columns=["game_pk", "at_bat_number", "pitch_number", "release_extension"])
            df = df.merge(s, on=["game_pk", "at_bat_number", "pitch_number"], how="left")
        else:
            df["release_extension"] = np.nan
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["vx0", "vy0", "vz0", "ax", "ay", "az", "release_x", "release_z", "pitcher_id"])
    df = df[(df.vy0 < -80) & (df.ay > 0) & ~df.pitch_type.isin(DROP_TYPES)].reset_index(drop=True)
    return df


def features(df):
    """One row per pitcher-season."""
    n = len(df)
    x0, z0, y0 = (df[c].values.astype(float) for c in ("release_x", "release_z", "release_y"))
    vx, vy, vz, ax, ay, az = (df[c].values.astype(float) for c in ("vx0", "vy0", "vz0", "ax", "ay", "az"))

    def at(Y):
        t = (-vy - np.sqrt(vy * vy - 2 * ay * (y0 - Y))) / ay
        return x0 + vx * t + 0.5 * ax * t * t, z0 + vz * t + 0.5 * az * t * t, t

    ps_key = df.pitcher_id.astype(np.int64).astype(str) + "_" + df.season.astype(str)
    ps, psi = np.unique(ps_key.values, return_inverse=True)
    P = len(ps)
    game = ps_key + "_" + df.game_pk.astype(str)
    gk, gki = np.unique(game.values, return_inverse=True)
    tk, tki = np.unique((ps_key + "_" + df.pitch_type).values, return_inverse=True)
    gtk, gtki = np.unique((game + "_" + df.pitch_type).values, return_inverse=True)
    cnt = np.bincount(psi, minlength=P)

    def gmean(v, idx, k):
        return np.bincount(idx, v, minlength=k) / np.maximum(np.bincount(idx, minlength=k), 1)

    def wvar(v, idx, k):
        r = v - gmean(v, idx, k)[idx]
        return np.bincount(psi, r * r, minlength=P) / np.maximum(cnt, 1)

    def wcov(a, b, idx, k):
        ra, rb = a - gmean(a, idx, k)[idx], b - gmean(b, idx, k)[idx]
        return np.bincount(psi, ra * rb, minlength=P) / np.maximum(cnt, 1)

    Ys = np.arange(50, 62.01, 0.1)
    S = {k: np.zeros((len(Ys), P)) for k in ("all", "game", "type", "gametype", "xgt", "zgt")}
    for i, Y in enumerate(Ys):
        x, z, _ = at(Y)
        S["all"][i] = wvar(x, psi, P) + wvar(z, psi, P)
        S["game"][i] = wvar(x, gki, len(gk)) + wvar(z, gki, len(gk))
        S["type"][i] = wvar(x, tki, len(tk)) + wvar(z, tki, len(tk))
        S["xgt"][i] = wvar(x, gtki, len(gtk))
        S["zgt"][i] = wvar(z, gtki, len(gtk))
        S["gametype"][i] = S["xgt"][i] + S["zgt"][i]

    res = pd.DataFrame({"ps": ps, "pitches": cnt})
    cols = np.arange(P)
    for k, v in S.items():
        j = np.argmin(v, axis=0)
        est = Ys[j].astype(float)
        ok = (j > 0) & (j < len(Ys) - 1)
        a, b, c = v[j[ok] - 1, cols[ok]], v[j[ok], cols[ok]], v[j[ok] + 1, cols[ok]]
        den = a - 2 * b + c
        est[ok] += np.where(den > 0, 0.5 * (a - c) / np.where(den > 0, den, 1), 0) * 0.1
        res["yc_" + k] = est
        res["min_" + k] = np.sqrt(v[j, cols])

    thx, thz = vx / vy, vz / vy
    for nm, pos, th in (("x", x0, thx), ("z", z0, thz)):
        res["v_" + nm + "50"] = wcov(pos, pos, gtki, len(gtk))
        res["v_th" + nm] = wcov(th, th, gtki, len(gtk))
        res["c_" + nm + "th"] = wcov(pos, th, gtki, len(gtk))
        res["piv_" + nm] = 50 - res["c_" + nm + "th"] / res["v_th" + nm].replace(0, np.nan)

    # Ellipse-area variants: within game and pitch type, optionally trimmed to the 95%
    # ellipse of his release cloud at 55 ft, optionally home games only.
    def demean(v, m):
        sm = np.bincount(gtki[m], v[m], minlength=len(gtk))
        c = np.bincount(gtki[m], minlength=len(gtk))
        return v - (sm / np.maximum(c, 1))[gtki]

    allm = np.ones(n, bool)
    x55, z55, t55 = at(55.0)
    rx, rz = demean(x55, allm), demean(z55, allm)
    fc = np.maximum(cnt, 1).astype(float)
    sxx, szz, sxz = (np.bincount(psi, a * b, minlength=P) / fc for a, b in ((rx, rx), (rz, rz), (rx, rz)))
    det = np.maximum(sxx * szz - sxz ** 2, 1e-12)[psi]
    keep = (szz[psi] * rx * rx - 2 * sxz[psi] * rx * rz + sxx[psi] * rz * rz) / det < 5.99
    home = df.top_bottom.values == "Top"
    masks = {"all": allm, "trim": keep, "home": home, "hometrim": home & keep}
    Ye = np.arange(50, 62.01, 0.2)
    V = {(nm, tag): np.zeros((len(Ye), P)) for nm in masks for tag in ("det", "tr", "z")}
    for i, Y in enumerate(Ye):
        x, z, _ = at(Y)
        for nm, m in masks.items():
            c = np.maximum(np.bincount(psi[m], minlength=P), 1).astype(float)
            ex, ez = demean(x, m), demean(z, m)
            a = np.bincount(psi[m], (ex * ex)[m], minlength=P) / c
            b = np.bincount(psi[m], (ez * ez)[m], minlength=P) / c
            ab = np.bincount(psi[m], (ex * ez)[m], minlength=P) / c
            V[(nm, "det")][i], V[(nm, "tr")][i], V[(nm, "z")][i] = a * b - ab ** 2, a + b, b
    for (nm, tag), v in V.items():
        j = np.argmin(v, axis=0)
        est = Ye[j].astype(float)
        ok = (j > 0) & (j < len(Ye) - 1)
        a, b, c = v[j[ok] - 1, cols[ok]], v[j[ok], cols[ok]], v[j[ok] + 1, cols[ok]]
        den = a - 2 * b + c
        est[ok] += np.where(den > 0, 0.5 * (a - c) / np.where(den > 0, den, 1), 0) * 0.2
        res[f"m_{tag}_{nm}"] = est

    vxr, vyr, vzr = vx + ax * t55, vy + ay * t55, vz + az * t55
    sign = np.where(df.pitcher_hand.values == "L", -1.0, 1.0)
    d = pd.DataFrame({
        "ps": ps_key.values, "x55": x55, "z55": z55, "x55s": x55 * sign,
        "vra": np.degrees(np.arctan2(vzr, -vyr)), "hra": np.degrees(np.arctan2(vxr, -vyr)),
        "v55": np.sqrt(vxr ** 2 + vyr ** 2 + vzr ** 2) * 0.681818,
        "is_fb": df.pitch_type.isin(FB).values, "ext": df.release_extension.values,
        "pitcher_id": df.pitcher_id.values.astype(np.int64), "season": df.season.values,
        "pitcher_name": df.pitcher_name.values, "hand": df.pitcher_hand.values,
        "height_in": df.pitcher_height_in.values, "game_pk": df.game_pk.values,
    })
    d["hras"] = d.hra * sign
    agg = d.groupby("ps").agg(
        pitcher_id=("pitcher_id", "first"), season=("season", "first"), pitcher_name=("pitcher_name", "first"),
        hand=("hand", "first"), height_in=("height_in", "first"), games=("game_pk", "nunique"),
        ext_measured=("ext", "mean"), ext_n=("ext", "count"),
        x55s=("x55s", "mean"), z55=("z55", "mean"), vra=("vra", "mean"), hras=("hras", "mean"), v55=("v55", "mean"),
        x55_sd=("x55", "std"), z55_sd=("z55", "std"), vra_sd=("vra", "std"), hra_sd=("hra", "std"),
        fb_share=("is_fb", "mean")).reset_index()
    res = res.merge(agg, on="ps")
    res["hft"] = res.height_in / 12.0
    res["zrel"] = res.z55 / res.hft
    res["xrel"] = res.x55s / res.hft
    return res


def make_model():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_depth=4,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def score(pred, y):
    e = pred - y
    return {"n": int(len(y)), "r": round(float(np.corrcoef(pred, y)[0, 1]), 3),
            "rmse_ft": round(float(np.sqrt((e ** 2).mean())), 3), "mae_ft": round(float(np.abs(e).mean()), 3),
            "bias_ft": round(float(e.mean()), 3),
            "within_0.25ft": round(float((np.abs(e) < 0.25).mean()), 3),
            "within_0.5ft": round(float((np.abs(e) < 0.5).mean()), 3)}


def main():
    df = load()
    print(f"{len(df):,} tracked pitches loaded", flush=True)
    r = features(df)
    r.loc[r.ext_n < 0.5 * r.pitches, "ext_measured"] = np.nan    # need extension on most of his pitches
    log = {}

    train = r[r.season.isin(TRAIN_SEASONS) & (r.pitches >= MIN_TRAIN) & r.ext_measured.notna()].reset_index(drop=True)
    X, y, g = train[FEATURES].values, train.ext_measured.values, train.pitcher_id.values

    # Honest accuracy: every pitcher is predicted by a model that never saw him.
    cv = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        cv[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
    log["train_pitcher_seasons"] = int(len(train))
    log["measured_sd_ft"] = round(float(y.std()), 3)
    log["cv_pitcher_held_out"] = score(cv, y)
    log["baseline_league_average"] = score(np.full(len(y), y.mean()) + 1e-9 * np.arange(len(y)), y)
    far = np.abs(y - y.mean()) > 0.6
    log["cv_pitchers_over_0.6ft_from_average"] = score(cv[far], y[far])
    log["baseline_pitchers_over_0.6ft_from_average"] = {"n": int(far.sum()), "rmse_ft": round(float(np.sqrt(((y[far] - y.mean()) ** 2).mean())), 3)}

    model = make_model().fit(X, y)
    ok = r.pitches >= MIN_CALC
    r["ext_calc"] = np.nan
    r.loc[ok, "ext_calc"] = model.predict(r.loc[ok, FEATURES].values)
    # In the training seasons, report the held-out prediction so ext_calc is never a self-fit.
    held = dict(zip(train.ps, cv))
    r.loc[r.ps.isin(held), "ext_calc"] = r.loc[r.ps.isin(held), "ps"].map(held)

    # Later measured season for 2008-14 pitchers: 2015, else 2016.
    meas = r[r.ext_measured.notna() & (r.pitches >= MIN_CALC)].sort_values("season")
    first = meas.drop_duplicates("pitcher_id")[["pitcher_id", "season", "ext_measured"]]
    first.columns = ["pitcher_id", "carryback_from", "ext_carryback"]
    r = r.merge(first, on="pitcher_id", how="left")
    pre = r.season < TRAIN_SEASONS[0]
    r.loc[~pre, ["ext_carryback", "carryback_from"]] = np.nan

    # Era check: calculated value for an earlier season against the same pitcher's 2015 measurement.
    era = {}
    for yr in range(2008, 2015):
        t = r[(r.season == yr) & (r.pitches >= MIN_TRAIN) & r.ext_carryback.notna() & r.ext_calc.notna()]
        if len(t) >= 30:
            era[str(yr)] = score(t.ext_calc.values, t.ext_carryback.values)
    log["calc_vs_later_measured_by_season"] = era
    log["calc_mean_by_season"] = {str(k): round(float(v), 3) for k, v in
                                   r[r.pitches >= MIN_TRAIN].groupby("season").ext_calc.mean().items()}
    small = r[r.season.isin(TRAIN_SEASONS) & (r.pitches >= MIN_CALC) & (r.pitches < MIN_TRAIN) & r.ext_measured.notna()]
    if len(small) >= 30:
        log["small_samples_100_to_299_pitches"] = score(small.ext_calc.values, small.ext_measured.values)

    # Headline: a real measurement whenever one exists (same season, else his later
    # season), and the calculated value only for pitchers who were never measured.
    same = ~pre & r.ext_measured.notna()
    later = pre & r.ext_carryback.notna()
    r["extension"] = np.where(same, r.ext_measured, np.where(later, r.ext_carryback, r.ext_calc))
    r["basis"] = np.where(same, "measured", np.where(later, "later_season",
                          np.where(r.ext_calc.notna(), "calculated", "none")))
    r["basis_season"] = np.where(same, r.season, np.where(later, r.carryback_from, np.nan))

    out = r[["season", "pitcher_id", "pitcher_name", "hand", "height_in", "pitches", "games",
             "extension", "basis", "basis_season", "ext_calc", "ext_measured", "ext_carryback",
             "carryback_from"]].copy()
    for c in ("extension", "ext_calc", "ext_measured", "ext_carryback"):
        out[c] = out[c].round(2)
    out["carryback_from"] = out.carryback_from.astype("Int64")
    out["basis_season"] = out.basis_season.astype("Int64")
    out["height_in"] = out.height_in.astype("Int64")
    out = out.sort_values(["season", "pitcher_name", "pitcher_id"])
    out.to_csv(ROOT / "extension.csv", index=False)
    log["rows"] = int(len(out))
    log["basis_counts"] = {f"{s}_{b}": int(n) for (s, b), n in out.groupby(["season", "basis"]).size().items()}
    (ROOT / "_logs").mkdir(exist_ok=True)
    (ROOT / "_logs" / "extension.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
