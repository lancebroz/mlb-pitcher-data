#!/usr/bin/env python3
"""
Park and camera adjustment for PITCHf/x-era movement and release point (2008-2016).

PITCHf/x movement depends on where the pitch was thrown, for two different reasons:

  scale    thin air moves the ball less. Coors Field reads about 20% low on every
           pitch type, in proportion to how much the pitch moves.
  offset   camera calibration. A park's cameras add or subtract the same number of
           inches from every pitch, whatever its type, and that number drifts from
           game to game (Safeco Field 2014 ran about 6 in low on vertical movement).

Both are estimated with every pitcher's own pitch types as the yardstick:

    observed = (1 + scale[park, season]) * typical[pitcher, pitch type, season] + offset[game]

`typical` is what that pitcher's pitch does in a league-average park. Scale is fitted
per park-season. Offset is fitted per game, from all pitchers in the game, and pulled
toward the park-season average in proportion to how little the game tells us.

Adjusted movement is the neutral-park equivalent:

    adjusted = (observed - offset[game]) / (1 + scale[park, season])

Note this removes the real altitude effect too, so a Coors pitch is shown as it would
move in an average park. Unadjusted values are never overwritten.

Release point (the fit at 54.5 ft, Savant's release_pos_x / release_pos_z) gets the
same treatment with an offset only: air does not move a release point, and a scale
term did not help in testing. Game offsets for release use a robust average, because
a pitcher who moves on the rubber or changes slot mid-season would otherwise drag the
estimate for every game he appears in.

Reads   data/pitchfx/{season}.parquet
Writes  data/pitchfx/park_adjust.csv        one row per game
        data/pitchfx/_logs/park_adjust.json park-season summary and hold-out test

Usage (from repo root):
    python src/pitchfx_park.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pitchfx_tools import SAVANT_RELEASE_Y, release_at, savant_movement  # noqa: E402

ROOT = Path("data/pitchfx")
SEASONS = range(2008, 2017)
DROP_TYPES = {"", "PO", "IN", "EP", "FA", "UN", "AB", "KN", "SC", "FO"}
MIN_PARK = 3000      # pitches for a park-season to get its own scale
MIN_GAME = 60        # pitches for a game to get its own offset
ITERS = 80


def prep(season):
    cols = ["game_pk", "game_date", "venue", "top_bottom", "pitcher_id", "pitch_type",
            "release_x", "release_y", "release_z", "vx0", "vy0", "vz0", "ax", "ay", "az"]
    f = pd.read_parquet(ROOT / f"{season}.parquet", columns=cols).dropna(subset=["vy0"])
    f = f[~f.pitch_type.isin(DROP_TYPES)].reset_index(drop=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, mz = savant_movement(*[f[c].values for c in ("release_y", "vx0", "vy0", "vz0", "ax", "ay", "az")])
        rx, rz, _ = release_at(SAVANT_RELEASE_Y, f.release_y.values, f.release_x.values, f.release_z.values,
                               *[f[c].values for c in ("vx0", "vy0", "vz0", "ax", "ay", "az")])
    f["z"], f["x"], f["rz"], f["rx"] = mz * 12.0, mx * 12.0, rz * 12.0, rx * 12.0
    ok = np.isfinite(f.z) & np.isfinite(f.x) & (f.z.abs() < 40) & (f.x.abs() < 40)
    ok &= np.isfinite(f.rz) & np.isfinite(f.rx) & f.rz.between(12, 108) & (f.rx.abs() < 72)
    return f[ok].reset_index(drop=True)


def fit(y, gi, vi, ji, pj, est=None, scale=True, robust=False):
    """Fit y = (1 + k[park]) * mu[group] + c[game]  (k fixed at 0 when scale=False).

    gi, vi, ji, pj: integer codes per pitch for pitcher-pitch-type group, park, game and
    pitcher-game. est: boolean mask of pitches allowed to inform scale and offset (all by
    default); mu is always estimated from every pitch.
    Returns mu[group], k[park], c[game], se[game], tau[park].
    """
    n = len(y)
    est = np.ones(n, bool) if est is None else est
    V, J, PJ = vi.max() + 1, ji.max() + 1, pj.max() + 1
    game_park = np.zeros(J, int)
    game_park[ji] = vi
    pj_game = np.zeros(PJ, int)
    pj_game[pj] = ji
    wv = np.bincount(vi[est], minlength=V).astype(float)
    okv = wv >= MIN_PARK
    nj = np.bincount(ji[est], minlength=J).astype(float)
    npj = np.bincount(pj[est], minlength=PJ).astype(float)
    ng = np.maximum(np.bincount(gi), 1)
    k, c = np.zeros(V), np.zeros(J)
    se, tau = np.full(J, np.nan), np.zeros(V)
    for _ in range(ITERS):
        mu = np.bincount(gi, (y - c[ji]) / (1 + k[vi])) / ng
        m = mu[gi]
        # scale per park: slope of (y - game offset) on mu, with a park intercept
        yy = y - c[ji]
        e = est
        sm, sy = np.bincount(vi[e], m[e], minlength=V), np.bincount(vi[e], yy[e], minlength=V)
        smm, smy = np.bincount(vi[e], (m * m)[e], minlength=V), np.bincount(vi[e], (m * yy)[e], minlength=V)
        den = wv * smm - sm * sm
        s = np.where(okv & (den > 0), (wv * smy - sm * sy) / np.where(den > 0, den, 1), 1.0)
        s = np.where(okv, s / np.average(s[okv], weights=wv[okv]), 1.0)
        k = s - 1 if scale else np.zeros(V)
        # offset per game: precision-weighted mean of pitcher-game residual means
        r = y - (1 + k[vi]) * m
        mpj = np.bincount(pj[e], r[e], minlength=PJ) / np.maximum(npj, 1)
        within = np.bincount(pj[e], ((r - mpj[pj]) ** 2)[e], minlength=PJ).sum() / max(npj.sum() - (npj > 0).sum(), 1)
        cj_plain = np.bincount(ji[e], r[e], minlength=J) / np.maximum(nj, 1)
        big = npj >= 15
        day = max(np.mean((mpj[big] - cj_plain[pj_game[big]]) ** 2 - within / npj[big]), 0.15 ** 2)
        w = np.where(npj > 0, 1.0 / (day + within / np.maximum(npj, 1)), 0.0)
        sw = np.bincount(pj_game, w, minlength=J)
        raw = np.bincount(pj_game, w * mpj, minlength=J) / np.maximum(sw, 1e-12)
        if robust:      # Huber: down-weight pitcher-games far from the rest of their game
            for _h in range(3):
                d = np.abs(mpj - raw[pj_game])
                sc = 1.4826 * np.median(d[npj >= 15]) + 1e-9
                wh = w * np.minimum(1.0, 1.5 * sc / np.maximum(d, 1e-9))
                sw = np.bincount(pj_game, wh, minlength=J)
                raw = np.bincount(pj_game, wh * mpj, minlength=J) / np.maximum(sw, 1e-12)
        se2 = 1.0 / np.maximum(sw, 1e-12)
        okj = nj >= MIN_GAME
        # park-season mean offset, then shrink each game toward it
        pw = np.where(okj, 1.0 / se2, 0.0)
        cbar = np.bincount(game_park, pw * raw, minlength=V) / np.maximum(np.bincount(game_park, pw, minlength=V), 1e-12)
        dev = raw - cbar[game_park]
        cntv = np.maximum(np.bincount(game_park, okj.astype(float), minlength=V), 1)
        tau2 = np.maximum(np.bincount(game_park, np.where(okj, dev ** 2 - se2, 0.0), minlength=V) / cntv, 0.0)
        shrink = np.where(okj, tau2[game_park] / (tau2[game_park] + se2), 0.0)
        cc = cbar[game_park] + shrink * dev
        cc = np.where(okv[game_park], cc, 0.0)
        c = cc - np.average(cc, weights=np.maximum(nj, 1e-9))
        se, tau = np.sqrt(se2 * shrink), np.sqrt(tau2)
    return mu, k, c, se, tau


def codes(f):
    gi = pd.factorize(f.pitcher_id.astype(str) + "_" + f.pitch_type)[0]
    vi, vn = pd.factorize(f.venue)
    ji, jn = pd.factorize(f.game_pk)
    pj = pd.factorize(f.pitcher_id.astype(str) + "_" + f.game_pk.astype(str))[0]
    return gi, vi, vn, ji, jn, pj


def holdout(f, col, seed=0, scale=True, robust=False):
    """Estimate park and game effects from half the pitchers, score them on the other half."""
    gi, vi, vn, ji, jn, pj = codes(f)
    pid = f.pitcher_id.values
    ids = np.unique(pid)
    a_ids = np.random.default_rng(seed).permutation(ids)[: len(ids) // 2]
    in_a = np.isin(pid, a_ids)
    y = f[col].values
    mu, k, c, _, _ = fit(y, gi, vi, ji, pj, est=in_a, scale=scale, robust=robust)
    adj = (y - c[ji]) / (1 + k[vi])
    b = f[~in_a & (f.pitch_type == "FF")].assign(raw=y[~in_a & (f.pitch_type == "FF").values],
                                               adj=adj[~in_a & (f.pitch_type == "FF").values])
    out = {}
    pg = b.groupby(["pitcher_id", "game_pk"]).agg(raw=("raw", "mean"), adj=("adj", "mean"), n=("raw", "size")).reset_index()
    pg = pg[pg.n >= 20]
    cnt = pg.groupby("pitcher_id").n.transform("size")
    pg = pg[cnt >= 8]
    for c_ in ("raw", "adj"):
        d = pg[c_] - pg.groupby("pitcher_id")[c_].transform("mean")
        out[f"game_to_game_sd_{c_}"] = round(float(np.sqrt((d ** 2).mean())), 2)
    b = b.assign(home=(b.top_bottom == "Top"))
    ha = b.groupby(["pitcher_id", "home"]).agg(raw=("raw", "mean"), adj=("adj", "mean"), n=("raw", "size")).reset_index()
    ha = ha[ha.n >= 150].pivot(index="pitcher_id", columns="home", values=["raw", "adj"]).dropna()
    for c_ in ("raw", "adj"):
        out[f"home_away_gap_{c_}"] = round(float((ha[c_][True] - ha[c_][False]).abs().mean()), 2)
    out["pitchers_scored"] = int(len(ha))
    return out


def main():
    games, parks, log = [], [], {"holdout_four_seam": {}}
    REL = {"rz": "release_height", "rx": "release_side"}
    for season in SEASONS:
        f = prep(season)
        gi, vi, vn, ji, jn, pj = codes(f)
        res = {}
        for col in ("z", "x"):
            mu, k, c, se, tau = fit(f[col].values, gi, vi, ji, pj)
            res[col] = (k, c, se, tau)
        for col in REL:
            mu, k, c, se, tau = fit(f[col].values, gi, vi, ji, pj, scale=False, robust=True)
            res[col] = (k, c, se, tau)
        nj = np.bincount(ji)
        gp = np.zeros(len(jn), int)
        gp[ji] = vi
        first = f.drop_duplicates("game_pk").set_index("game_pk").game_date
        g = pd.DataFrame({
            "season": season, "game_pk": jn, "game_date": first.reindex(jn).values, "venue": vn[gp], "pitches": nj,
            "scale_z": 1 + res["z"][0][gp], "offset_z_in": res["z"][1], "scale_x": 1 + res["x"][0][gp],
            "offset_x_in": res["x"][1], "offset_rel_z_in": res["rz"][1], "offset_rel_x_in": res["rx"][1]})
        games.append(g)
        wv = np.bincount(vi)
        for v in range(len(vn)):
            if wv[v] < MIN_PARK:
                continue
            gm = g[g.venue == vn[v]]
            parks.append({
                "season": season, "venue": vn[v], "pitches": int(wv[v]),
                "scale_z_pct": round(100 * float(res["z"][0][v]), 1),
                "offset_z_in": round(float(np.average(gm.offset_z_in, weights=gm.pitches)), 2),
                "offset_z_game_sd_in": round(float(res["z"][3][v]), 2),
                "scale_x_pct": round(100 * float(res["x"][0][v]), 1),
                "offset_x_in": round(float(np.average(gm.offset_x_in, weights=gm.pitches)), 2),
                "offset_x_game_sd_in": round(float(res["x"][3][v]), 2),
                "offset_rel_z_in": round(float(np.average(gm.offset_rel_z_in, weights=gm.pitches)), 2),
                "offset_rel_z_game_sd_in": round(float(res["rz"][3][v]), 2),
                "offset_rel_x_in": round(float(np.average(gm.offset_rel_x_in, weights=gm.pitches)), 2),
                "offset_rel_x_game_sd_in": round(float(res["rx"][3][v]), 2)})
        log["holdout_four_seam"][str(season)] = {
            "vertical": holdout(f, "z"), "horizontal": holdout(f, "x"),
            "release_height": holdout(f, "rz", scale=False, robust=True),
            "release_side": holdout(f, "rx", scale=False, robust=True)}
        print(season, log["holdout_four_seam"][str(season)], flush=True)

    out = pd.concat(games, ignore_index=True)
    for c_ in ("scale_z", "scale_x"):
        out[c_] = out[c_].round(4)
    for c_ in ("offset_z_in", "offset_x_in", "offset_rel_z_in", "offset_rel_x_in"):
        out[c_] = out[c_].round(2)
    out.sort_values(["season", "game_date", "game_pk"]).to_csv(ROOT / "park_adjust.csv", index=False)
    log["park_seasons"] = parks
    (ROOT / "_logs").mkdir(exist_ok=True)
    (ROOT / "_logs" / "park_adjust.json").write_text(json.dumps(log, indent=1))
    p = pd.DataFrame(parks)
    pd.set_option("display.width", 250)
    for c_ in ("offset_rel_z_in", "offset_rel_x_in"):
        q = p.sort_values(c_)
        print(pd.concat([q.head(4), q.tail(4)])[["season", "venue", c_, c_.replace("_in", "_game_sd_in")]].to_string(index=False))


if __name__ == "__main__":
    main()
