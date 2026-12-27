#!/usr/bin/env python3
"""
Pitch types for the PITCHf/x era (2008-2016), rebuilt from the pitches themselves.

MLBAM's tags from these seasons split one fastball into "four-seam" and "sinker",
changed rules mid-season, and predate the sweeper. This replaces them in two steps:

  1. Cluster. For each pitcher-season, find his natural pitch groups in velocity and
     park-adjusted movement. A pitch-level model trained on 2023-26 tags seeds the groups,
     a Gaussian mixture fits them to the pitcher, and neighbouring groups are merged unless
     the data show a dip between them or they are thrown to left- and right-handed batters
     at clearly different rates.
  2. Name. A second model, trained on 2023-26 pitch groups, names each group from its shape
     relative to his fastball, usage, location and the rest of his arsenal. Among cutter /
     slider / sweeper / curve, MLBAM's own tags for that group break close calls.

Splitter vs changeup and knuckle curve vs curve are grip names that movement cannot
separate, so those follow MLBAM's tag for the group. Knuckleballers, pitchouts,
intentional balls and eephus pitches keep their MLBAM tags, as do untracked pitches.

The modern training data is first degraded to PITCHf/x noise levels (per-game offset plus
per-pitch scatter, sized so within-pitch spread matches these seasons), so the models learn
on data that looks like what they are applied to.

    python src/pitchfx_types.py --train --modern-root data/raw     # ~12 min, writes the models
    python src/pitchfx_types.py                                    # ~10 min, all nine seasons
    python src/pitchfx_types.py 2008 2009

Writes data/pitchfx/types/{season}.parquet (one row per pitch), data/pitchfx/pitch_types.csv
(one row per pitcher-season-pitch) and data/pitchfx/_logs/pitch_types.json.
Needs scikit-learn, scipy, joblib. Models are pickled with the scikit-learn version noted in
the log; retrain with --train if that version is not available.
"""

import argparse
import glob
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pitchfx_tools as T  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path("data/pitchfx")
MODEL_PATH = ROOT / "types" / "models.joblib"
SEASONS = list(range(2008, 2017))

MAP = {"FA": "FF", "FO": "FS", "CS": "CU", "SC": "CH", "FT": "SI"}          # tag clean-up
CLASSES = ["FF", "SI", "FC", "SL", "ST", "SV", "CU", "KC", "CH", "FS"]        # pitch-level model
COLL = {"FS": "CH", "KC": "CU", "SV": "CU"}                                   # names the naming model uses
FEATS = ["dv", "hb", "ivb", "dhb", "divb", "ref_velo", "ref_hb", "ref_ivb", "relz", "relside", "bat_same"]
XC = ["velo", "hb", "ivb"]
S0 = np.diag([1.3 ** 2, 2.0 ** 2, 2.0 ** 2])                                  # typical within-pitch spread
BFAM = ["FC", "SL", "ST", "CU"]                                               # names where MLBAM's tag breaks close calls
KEEP = {"PO", "IN", "AB", "EP"}
FLOOR = 0.3                                                                   # weight on a name MLBAM never used for the group
THR, VETO, MIN_N = 0.95, (0.2, 4.0), 100
NOISE = (("velo", 0.35, 0.60), ("hb", 0.80, 1.40), ("ivb", 0.90, 1.55))       # (column, per-game sd, per-pitch sd)
DERIVED = ["ang", "mag", "ref_ang", "ref_mag", "dang", "dmag", "dvp", "slot", "dist"]
CFEATS = ["use", "use_same", "use_opp", "velo", "hb", "ivb", "dv", "dhb", "divb", "sd_v", "sd_hb", "sd_ivb", "ref_velo",
          "ref_hb", "ref_ivb", "relz", "relside", "vrank", "n_fast", "n_slower", "k", "nn_d", "nn_dv", "nn_dhb", "nn_divb",
          "nn_use", "bb_vmax", "bb_vmin", "bb_hbmin", "bb_ivbmin", "loc_z", "loc_x", "zone", "dloc_z", "dzone",
          "loc_x_same", "loc_x_opp"] + DERIVED


# ---------------------------------------------------------------- features

def _frame(season, game_pk, pid, name, hand, bat_hand, fit, rel, pfx_x, pfx_z, plate_x, plate_z, tag):
    """Common per-pitch frame: speed and release point at 54.5 ft, movement in inches with arm side positive."""
    with np.errstate(invalid="ignore", divide="ignore"):
        rx, rz, sp = T.release_at(54.5, fit[0], rel[0], rel[1], *fit[1:])
    s = np.where(np.asarray(hand) == "R", -1.0, 1.0)
    return pd.DataFrame({"season": season, "game_pk": game_pk, "pid": pid, "name": name, "hand": hand,
                         "bat_same": (np.asarray(bat_hand) == np.asarray(hand)).astype(float),
                         "velo": sp, "hb": s * pfx_x * 12, "ivb": pfx_z * 12, "rz": rz, "rside": s * rx,
                         "px": s * plate_x, "pz": plate_z, "tag": pd.Series(tag).fillna("").replace(MAP).values})


def modern(root):
    """2023+ pitches from data/raw/{season}/monthly, with movement recomputed the way Savant shows the old seasons."""
    cols = ["game_pk", "pitcher_id", "pitcher_name", "pitcher_hand", "batter_hand", "pitch_type", "plate_x", "plate_z",
            "release_x", "release_y", "release_z", "vx0", "vy0", "vz0", "ax", "ay", "az"]
    frames = []
    for f in sorted(glob.glob(f"{root}/*/monthly/*.parquet")):
        season = int(Path(f).parts[-3])
        if season >= 2023:
            frames.append(pd.read_parquet(f, columns=cols).assign(season=season))
    p = pd.concat(frames, ignore_index=True)
    fit = [p[c].values for c in ("release_y", "vx0", "vy0", "vz0", "ax", "ay", "az")]
    px, pz = T.savant_movement(*fit)
    out = _frame(p.season.values, p.game_pk.values, p.pitcher_id.values, p.pitcher_name.values, p.pitcher_hand.values,
                 p.batter_hand.values, fit, (p.release_x.values, p.release_z.values), px, pz, p.plate_x.values,
                 p.plate_z.values, p.pitch_type.values)
    return out[np.isfinite(out.velo) & np.isfinite(out.hb) & np.isfinite(out.ivb)].reset_index(drop=True)


def old(season):
    """One PITCHf/x season with park-adjusted movement and release point."""
    d = T.load_season(season, ROOT, types=False, season_shift=False)   # the stored types were built before season_shift.csv existed; set True to rebuild on the shifted scale
    fit = [d[c].values for c in ("release_y", "vx0", "vy0", "vz0", "ax", "ay", "az")]
    out = _frame(season, d.game_pk.values, d.pitcher_id.values, d.pitcher_name.values, d.pitcher_hand.values,
                 d.batter_hand.values, fit, (d.release_x.values, d.release_z.values), d.pfx_x_adj.values,
                 d.pfx_z_adj.values, d.plate_x.values, d.plate_z.values, d.pitch_type.values)
    s = np.where(d.pitcher_hand.values == "R", -1.0, 1.0)
    out["rz"], out["rside"] = d.release_pos_z_adj.values, s * d.release_pos_x_adj.values
    out["at_bat_number"], out["pitch_number"] = d.at_bat_number.values, d.pitch_number.values
    out["tag_orig"] = d.pitch_type.fillna("").values
    out["tracked"] = np.isfinite(out.velo) & np.isfinite(out.hb) & np.isfinite(out.ivb)
    return out


def degrade(df, seed=0):
    """Add PITCHf/x-sized measurement noise to modern pitches."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    g, inv = np.unique(df.game_pk.values, return_inverse=True)
    for col, sg, sp in NOISE:
        df[col] = df[col].values + rng.normal(0, sg, len(g))[inv] + rng.normal(0, sp, len(df))
    return df


def add_ref(df):
    """Tag-free fastball reference per pitcher-season: pitches within 2.5 mph of his 90th-percentile velocity."""
    g = df.groupby(["season", "pid"])
    p90 = g.velo.transform(lambda x: np.nanpercentile(x, 90))
    ref = df[df.velo >= p90 - 2.5].groupby(["season", "pid"]).agg(
        ref_velo=("velo", "median"), ref_hb=("hb", "median"), ref_ivb=("ivb", "median"))
    rel = g.agg(relz=("rz", "median"), relside=("rside", "median"))
    df = df.join(ref, on=["season", "pid"]).join(rel, on=["season", "pid"])
    df["dv"], df["dhb"], df["divb"] = df.velo - df.ref_velo, df.hb - df.ref_hb, df.ivb - df.ref_ivb
    return df


# ---------------------------------------------------------------- clustering

def _logn(X, mu, S):
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (z * z).sum(0) - np.log(np.diag(L)).sum() - 1.5 * np.log(2 * np.pi)


def _mstep(X, r, kappa=8.0):
    n = r.sum(0) + 1e-9
    mu = (r.T @ X) / n[:, None]
    S = []
    for k in range(r.shape[1]):
        d = X - mu[k]
        S.append(((d * r[:, k:k + 1]).T @ d + kappa * S0) / (n[k] + kappa))
    return n / n.sum(), mu, np.array(S)


def _side_lw(r, side):
    """log mixing weights by batter side (same-handed or not), lightly shrunk to the overall mix."""
    pi = r.sum(0) + 1e-9
    pi = pi / pi.sum()
    lw = np.zeros_like(r)
    for v in (True, False):
        m = side == v
        w = r[m].sum(0) + 20.0 * pi
        lw[m] = np.log(w / w.sum())
    return lw


def _estep(X, mu, S, lw):
    lr = np.stack([_logn(X, mu[k], S[k]) for k in range(len(mu))], 1) + lw
    lr -= lr.max(1, keepdims=True)
    r = np.exp(lr)
    return r / r.sum(1, keepdims=True)


def valley(X, a, b):
    """Density dip between two groups along their discriminant axis: 1 = no dip, 0 = clean gap."""
    Xa, Xb = X[a], X[b]
    if len(Xa) < 8 or len(Xb) < 8:
        return 1.0
    Sw = (np.cov(Xa.T) * (len(Xa) - 1) + np.cov(Xb.T) * (len(Xb) - 1)) / (len(Xa) + len(Xb) - 2) + 0.05 * S0
    w = np.linalg.solve(Sw, Xa.mean(0) - Xb.mean(0))
    za, zb = Xa @ w, Xb @ w
    z = np.concatenate([za, zb])
    sw = np.sqrt(w @ Sw @ w)
    ma, mb = max(za.mean(), zb.mean()), min(za.mean(), zb.mean())
    h = 0.45 * sw * (min(len(za), len(zb)) / 50.0) ** -0.2
    h = min(max(h, 0.2 * sw), 0.6 * sw)
    g = np.linspace(mb, ma, 41)
    dens = np.exp(-0.5 * ((g[:, None] - z[None, :]) / h) ** 2).sum(1)
    i = dens.argmin()
    if i == 0 or i == 40:
        return 1.0
    return float(dens[i] / min(dens[:i].max(), dens[i:].max()))


def side_gap(z, i, j, side):
    """Gap, and its z-score, in how often two groups are thrown to same-handed batters."""
    a, b = side[z == i], side[z == j]
    if len(a) < 15 or len(b) < 15:
        return 0.0, 0.0
    pa, pb = a.mean(), b.mean()
    p = (a.sum() + b.sum()) / (len(a) + len(b))
    se = np.sqrt(max(p * (1 - p), 1e-6) * (1 / len(a) + 1 / len(b)))
    return abs(pa - pb), abs(pa - pb) / se


def cluster(X, logp, side, thr=THR, veto=VETO, min_frac=0.012, min_n=10, iters=25, split_thr=0.5):
    """X: (n, 3) velocity, horizontal and vertical movement. logp: (n, C) log class probabilities from the
    pitch-level model, used only to seed the groups. side: True where the batter is same-handed.
    Returns the group index per pitch."""
    from sklearn.mixture import GaussianMixture

    n = len(X)
    need = max(min_n, min_frac * n)
    cnt = np.bincount(logp.argmax(1), minlength=logp.shape[1])
    cls = [c for c in np.argsort(-cnt) if cnt[c] >= need] or [int(cnt.argmax())]
    seed = np.stack([logp[:, c] for c in cls], 1)
    r = np.eye(len(cls))[seed.argmax(1)]

    def run(r, it):
        for _ in range(it):
            _, mu, S = _mstep(X, r)
            r = _estep(X, mu, S, _side_lw(r, side))
        return r

    r = run(r, iters)
    for _ in range(2):                                   # split a group that plainly holds two pitches
        z = r.argmax(1)
        new = []
        for k in range(r.shape[1]):
            ix = np.where(z == k)[0]
            if len(ix) < 2.5 * need or len(ix) < 40:
                continue
            Xs = X[ix] / np.sqrt(np.diag(S0))
            s2 = GaussianMixture(2, covariance_type="full", n_init=3, reg_covar=0.02, random_state=0).fit(Xs).predict(Xs)
            if min((s2 == 0).sum(), (s2 == 1).sum()) < need:
                continue
            if valley(X[ix], s2 == 0, s2 == 1) < split_thr:
                new.append((k, ix[s2 == 1]))
        if not new:
            break
        for k, ix1 in new:
            col = np.zeros((n, 1))
            col[ix1, 0] = r[ix1, k]
            r[ix1, k] = 0
            r = np.hstack([r, col])
        r = run(r, 12)
    while r.shape[1] > 1:                                # merge groups the data cannot tell apart
        z = r.argmax(1)
        sizes = np.bincount(z, minlength=r.shape[1])
        small = [k for k in range(r.shape[1]) if sizes[k] < need * 0.6]
        best = None
        if small:
            k = small[0]
            mu = _mstep(X, r)[1]
            d = ((mu - mu[k]) ** 2 / np.diag(S0)).sum(1)
            d[k] = 1e9
            best = (k, int(d.argmin()))
        else:
            vals = []
            for i in range(r.shape[1]):
                for j in range(i):
                    gap, zs = side_gap(z, i, j, side)
                    if gap >= veto[0] and zs >= veto[1]:
                        continue
                    vals.append((valley(X, z == i, z == j), i, j))
            if vals:
                v, i, j = max(vals)
                if v > thr:
                    best = (i, j)
        if best is None:
            break
        i, j = best
        r[:, j] += r[:, i]
        r = np.delete(r, i, 1)
        r = run(r, 8)
    return r.argmax(1)


def cluster_table(df, lp):
    """Cluster every pitcher-season with MIN_N+ pitches. Returns (cluster id per pitch, -1 where the
    pitcher-season is too small; one row of features per cluster)."""
    cid = np.full(len(df), -1)
    rows, nxt = [], 0
    X, same = df[XC].values, df.bat_same.values > 0.5
    px, pz = df.px.values, df.pz.values
    zn = ((np.abs(px) < 0.83) & (pz > 1.5) & (pz < 3.5)).astype(float)
    for (season, pid), ix in df.groupby(["season", "pid"]).indices.items():
        if len(ix) < MIN_N:
            continue
        z = cluster(X[ix], lp[ix], same[ix])
        ks = np.unique(z)
        Xi, s = X[ix], same[ix]
        mu = np.array([Xi[z == k].mean(0) for k in ks])
        sz = np.array([(z == k).sum() for k in ks])
        f0 = df.iloc[ix[0]]
        for i, k in enumerate(ks):
            m = z == k
            cid[ix[m]] = nxt
            oth = np.delete(np.arange(len(ks)), i)
            r = {"cid": nxt, "season": season, "pid": pid, "n": int(sz[i]), "N": len(ix), "k": len(ks), "use": sz[i] / len(ix),
                 "use_same": (m & s).sum() / max(s.sum(), 1), "use_opp": (m & ~s).sum() / max((~s).sum(), 1),
                 "velo": mu[i, 0], "hb": mu[i, 1], "ivb": mu[i, 2], "dv": mu[i, 0] - f0.ref_velo,
                 "dhb": mu[i, 1] - f0.ref_hb, "divb": mu[i, 2] - f0.ref_ivb,
                 "sd_v": Xi[m, 0].std(), "sd_hb": Xi[m, 1].std(), "sd_ivb": Xi[m, 2].std(),
                 "ref_velo": f0.ref_velo, "ref_hb": f0.ref_hb, "ref_ivb": f0.ref_ivb, "relz": f0.relz, "relside": f0.relside,
                 "vrank": (mu[:, 0] > mu[i, 0]).sum(), "n_fast": (mu[:, 0] - f0.ref_velo > -3.5).sum(),
                 "n_slower": (mu[:, 0] < mu[i, 0] - 1.5).sum(),
                 "loc_z": np.nanmean(pz[ix][m]), "loc_x": np.nanmean(px[ix][m]), "zone": np.nanmean(zn[ix][m]),
                 "dloc_z": np.nanmean(pz[ix][m]) - np.nanmean(pz[ix]), "dzone": np.nanmean(zn[ix][m]) - np.nanmean(zn[ix]),
                 "loc_x_same": np.nanmean(px[ix][m & s]) if (m & s).sum() > 4 else np.nanmean(px[ix][m]),
                 "loc_x_opp": np.nanmean(px[ix][m & ~s]) if (m & ~s).sum() > 4 else np.nanmean(px[ix][m])}
            if len(oth):
                d = (((mu[oth] - mu[i]) / np.array([1.3, 2.0, 2.0])) ** 2).sum(1)
                j = oth[d.argmin()]
                nf = oth[(mu[oth, 0] - f0.ref_velo) < -3.5]
                r.update(nn_d=np.sqrt(d.min()), nn_dv=mu[j, 0] - mu[i, 0], nn_dhb=mu[j, 1] - mu[i, 1],
                         nn_divb=mu[j, 2] - mu[i, 2], nn_use=sz[j] / len(ix),
                         bb_vmax=(mu[nf, 0] - mu[i, 0]).max() if len(nf) else 0.0,
                         bb_vmin=(mu[nf, 0] - mu[i, 0]).min() if len(nf) else 0.0,
                         bb_hbmin=(mu[nf, 1] - mu[i, 1]).min() if len(nf) else 0.0,
                         bb_ivbmin=(mu[nf, 2] - mu[i, 2]).min() if len(nf) else 0.0)
            else:
                r.update(nn_d=99.0, nn_dv=0.0, nn_dhb=0.0, nn_divb=0.0, nn_use=0.0, bb_vmax=0.0, bb_vmin=0.0,
                         bb_hbmin=0.0, bb_ivbmin=0.0)
            rows.append(r)
            nxt += 1
    return cid, derive(pd.DataFrame(rows))


def derive(d):
    d = d.copy()
    d["ang"], d["mag"] = np.degrees(np.arctan2(d.ivb, d.hb)), np.hypot(d.ivb, d.hb)
    d["ref_ang"], d["ref_mag"] = np.degrees(np.arctan2(d.ref_ivb, d.ref_hb)), np.hypot(d.ref_ivb, d.ref_hb)
    d["dang"] = (d.ang - d.ref_ang + 180) % 360 - 180
    d["dmag"], d["dvp"] = d.mag - d.ref_mag, d.dv / d.ref_velo
    d["slot"] = np.degrees(np.arctan2(d.relz - 4.0, d.relside.clip(lower=0.05)))
    d["dist"] = np.sqrt(d.dhb ** 2 + d.divb ** 2)
    return d


def assign(ct, proba, classes, prior=None, floor=0.08):
    """Name each cluster: one name per pitcher-season where a second choice is plausible, otherwise
    clusters share a name (which merges them)."""
    out = np.empty(len(ct), dtype=object)
    if prior is not None:
        proba = proba * prior
        proba = proba / proba.sum(1, keepdims=True)
    for _, ix in ct.groupby(["season", "pid"]).indices.items():
        P = proba[ix]
        lab = P.argmax(1)
        if len(ix) > 1 and len(set(lab)) < len(ix):
            w = np.sqrt(ct.n.values[ix])[:, None]
            r, c = linear_sum_assignment(-(np.log(np.clip(P, 1e-9, 1)) * w))
            alt = lab.copy()
            alt[r] = c
            for i in range(len(ix)):
                if alt[i] != lab[i] and P[i, alt[i]] < floor:
                    alt[i] = lab[i]
            lab = alt
        out[ix] = np.array(classes)[lab]
    return out, proba.max(1)


# ---------------------------------------------------------------- training

def _hgb(**kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(random_state=0, **kw)


P_KW = dict(max_iter=150, learning_rate=0.15, max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.05)
L_KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=2.0)


def train(modern_root):
    import joblib
    import sklearn

    t0 = time.time()
    m = add_ref(degrade(modern(modern_root)))
    m = m[m.tag.isin(CLASSES)].reset_index(drop=True)
    m["tag2"] = m.tag.replace(COLL)
    C = sorted(CLASSES)
    fold = (m.pid.values * 2654435761 % 1000) // 250
    print(f"modern pitches {len(m):,} ({time.time() - t0:.0f}s)", flush=True)

    # Every pitcher is seeded by a pitch-level model that never saw him, as the old seasons will be.
    lp = np.zeros((len(m), len(C)), dtype="float32")
    for f in range(4):
        tr = m[fold != f].sample(1000000, random_state=f)
        clf = _hgb(**P_KW).fit(tr[FEATS].values, tr.tag.values)
        lp[fold == f] = np.log(np.clip(clf.predict_proba(m.loc[fold == f, FEATS].values), 1e-6, 1))
        print(f"  fold {f} ({time.time() - t0:.0f}s)", flush=True)
    cid, ct = cluster_table(m, lp)
    ok = cid >= 0
    by = m[ok].assign(cid=cid[ok]).groupby("cid").tag2
    ct["y"] = ct.cid.map(by.agg(lambda x: x.value_counts().index[0]))
    ct["purity"] = ct.cid.map(by.agg(lambda x: x.value_counts(normalize=True).iloc[0]))
    ct["fold"] = (ct.pid.values * 2654435761 % 1000) // 250
    print(f"clusters {len(ct):,} ({time.time() - t0:.0f}s)", flush=True)

    # Held-out check: name each pitcher's clusters with a model trained on the other pitchers.
    K = sorted(ct.y.unique())
    oof = np.zeros((len(ct), len(K)))
    for f in range(4):
        d = ct[ct.fold != f]
        g = (d.purity > 0.6).values
        clf = _hgb(**L_KW).fit(d[CFEATS].values[g], d.y.values[g], sample_weight=np.sqrt(d.n.values[g]))
        oof[(ct.fold == f).values] = clf.predict_proba(ct.loc[ct.fold == f, CFEATS].values)
    lab, _ = assign(ct, oof, K)
    t = m[ok].assign(lab=pd.Series(cid[ok]).map(pd.Series(lab, index=ct.cid.values)).values)
    fam = {c: "B" for c in BFAM}
    last = t.season == t.season.max()
    per = t[last].groupby("pid").apply(lambda d: (d.lab == d.tag2).mean())
    check = {
        "what": "2023+ pitches degraded to PITCHf/x noise, tags hidden, every pitcher held out",
        "cluster_purity": round(float((ct.purity * ct.n).sum() / ct.n.sum()), 4),
        "agree_all": round(float((t.lab == t.tag2).mean()), 4),
        "agree_latest_season": round(float((t.lab[last] == t.tag2[last]).mean()), 4),
        "agree_family_level": round(float((t.lab.replace(fam) == t.tag2.replace(fam)).mean()), 4),
        "by_tag": {k: round(float((t.lab[t.tag2 == k] == k).mean()), 3) for k in K},
        "pitchers_latest_season": int(len(per)), "pitcher_median": round(float(per.median()), 4),
        "pitchers_95_plus": round(float((per >= 0.95).mean()), 3), "pitchers_under_80": round(float((per < 0.80).mean()), 3),
    }
    print(json.dumps(check, indent=1), flush=True)

    P = _hgb(**P_KW).fit(*(lambda tr: (tr[FEATS].values, tr.tag.values))(m.sample(1300000, random_state=0)))
    g = (ct.purity > 0.6).values
    L = _hgb(**L_KW).fit(ct[CFEATS].values[g], ct.y.values[g], sample_weight=np.sqrt(ct.n.values[g]))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"P": P, "L": L, "C": C, "K": list(L.classes_), "check": check, "sklearn": sklearn.__version__},
                MODEL_PATH, compress=3)
    print(f"wrote {MODEL_PATH} ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- apply

def run(season, M):
    P, L, C, K = M["P"], M["L"], M["C"], M["K"]
    d = old(season)
    d["tag7"] = d.tag.replace(COLL)
    d["new"] = d.tag_orig.replace({"FT": "SI", "FA": "FF"})
    d["how"], d["conf"] = "kept", np.nan
    kn = d[d.tracked].groupby("pid").tag_orig.apply(lambda x: (x == "KN").mean())
    use = d.tracked & ~d.tag_orig.isin(KEEP) & ~d.pid.isin(set(kn[kn >= 0.25].index))
    t = add_ref(d[use].copy())
    lp = np.log(np.clip(P.predict_proba(t[FEATS].values), 1e-6, 1))
    cid, ct = cluster_table(t, lp)
    t["cid"] = cid
    ok = t.cid >= 0
    pr = L.predict_proba(ct[CFEATS].values)

    # What MLBAM's tags called each cluster's pitches breaks close calls among cutter / slider / sweeper / curve.
    sh = pd.crosstab(t.cid[ok], t.tag7[ok], normalize="index").reindex(ct.cid.values).fillna(0)
    share = {c: (sh[c].values if c in sh else np.zeros(len(ct))) for c in ("FC", "SL", "CU")}
    share["ST"] = share["SL"] + 0.3 * share["CU"]        # no sweeper tag existed; a slider tag supports it, a curve tag less so
    b = np.stack([FLOOR + (1 - FLOOR) * np.clip(share[c], 0, 1) for c in BFAM], 1)
    b = b / b.max(1, keepdims=True)
    pri = np.ones_like(pr)
    for j, c in enumerate(BFAM):
        pri[:, K.index(c)] = b[:, j]
    ct["name"], ct["conf"] = assign(ct, pr, K, prior=pri)
    raw = pd.crosstab(t.cid[ok], t.tag_orig[ok], normalize="index").reindex(ct.cid.values).fillna(0)
    ct.loc[(ct.name == "CH") & ((raw["FS"].values if "FS" in raw else 0) > 0.5), "name"] = "FS"
    ct.loc[(ct.name == "CU") & ((raw["KC"].values if "KC" in raw else 0) > 0.5), "name"] = "KC"
    new = t.cid.map(ct.set_index("cid").name).astype(object)
    conf = t.cid.map(ct.set_index("cid").conf)

    sm = ~ok.values                                       # too few pitches to cluster: pitch-level call
    if sm.any():
        p7 = pd.DataFrame(np.exp(lp[sm]), columns=C).T.groupby(lambda c: COLL.get(c, c)).sum().T[K].values.copy()
        own, o = t.tag7.values[sm], t.tag_orig.values[sm]
        for j, c in enumerate(K):
            if c in BFAM:
                p7[:, j] *= np.where((own == c) | ((c == "ST") & (own == "SL")), 1.0, FLOOR)
        p7 = p7 / p7.sum(1, keepdims=True)
        n2 = np.array(K, dtype=object)[p7.argmax(1)]
        n2 = np.where((n2 == "CH") & (o == "FS"), "FS", n2)
        n2 = np.where((n2 == "CU") & (o == "KC"), "KC", n2)
        new[sm], conf[sm] = n2, p7.max(1)
    d.loc[t.index, "new"], d.loc[t.index, "conf"] = new.values, conf.values
    d.loc[t.index, "how"] = np.where(sm, "pitch", "cluster")
    return d


def summarise(d):
    t = d[d.tracked & (d.new != "") & ~d.new.isin(["PO", "IN", "AB", "UN"])]
    tot = t.groupby("pid").size().rename("N")
    rows = []
    for (pid, typ), g in t.groupby(["pid", "new"]):
        tags = g.tag_orig.replace("", "none").value_counts(normalize=True)
        rows.append({"season": int(g.season.iloc[0]), "pitcher_id": pid, "pitcher_name": g.name.iloc[0], "hand": g.hand.iloc[0],
                     "pitch_type": typ, "pitches": len(g), "usage": round(len(g) / tot[pid], 4),
                     "velo": round(g.velo.mean(), 2), "hb_in": round(g.hb.mean(), 2), "ivb_in": round(g.ivb.mean(), 2),
                     "mlbam_tags": ", ".join(f"{k} {v:.0%}" for k, v in tags.head(3).items()),
                     "basis": g.how.mode().iloc[0], "confidence": round(float(g.conf.mean()), 3) if g.conf.notna().any() else ""})
    return pd.DataFrame(rows).sort_values(["pitcher_id", "pitches"], ascending=[True, False])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons", nargs="*", type=int)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--modern-root", default="data/raw")
    a = ap.parse_args()
    if a.train:
        train(a.modern_root)
        return
    import joblib

    M = joblib.load(MODEL_PATH)
    seasons = a.seasons or SEASONS
    log_path = ROOT / "_logs" / "pitch_types.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log.update(validation=M["check"], sklearn=M["sklearn"], seasons=log.get("seasons", {}))
    csv_path = ROOT / "pitch_types.csv"
    prev = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    parts = []
    for season in seasons:
        t0 = time.time()
        d = run(season, M)
        out = d[["game_pk", "at_bat_number", "pitch_number"]].copy()
        out["pitch_type"] = d.new.astype("category")
        out["basis"] = d.how.astype("category")
        out.to_parquet(ROOT / "types" / f"{season}.parquet", compression="zstd", index=False)
        parts.append(summarise(d))
        tr = d[d.how != "kept"]
        o = tr.tag_orig.replace({"FT": "SI", "FA": "FF"})
        ps = tr.groupby("pid").new.agg(n="size", ff=lambda v: (v == "FF").mean(), si=lambda v: (v == "SI").mean())
        log["seasons"][str(season)] = {
            "pitches": int(len(d)), "retyped": int(len(tr)), "clustered": int((d.how == "cluster").sum()),
            "agree_with_mlbam": round(float((tr.new == o).mean()), 4),
            "shares": {k: round(float(v), 4) for k, v in tr.new.value_counts(normalize=True).items()},
            "two_fastballs_500_plus": round(float(((ps.ff >= .05) & (ps.si >= .05))[ps.n >= 500].mean()), 3)}
        print(f"{season}: {len(tr):,} retyped, agree with MLBAM {log['seasons'][str(season)]['agree_with_mlbam']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    if len(prev):
        parts.append(prev[~prev.season.isin(seasons)])
    pd.concat(parts).sort_values(["season", "pitcher_id", "pitches"], ascending=[True, True, False]).to_csv(csv_path, index=False)
    log_path.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
