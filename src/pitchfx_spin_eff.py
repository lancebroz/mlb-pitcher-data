"""Spin efficiency (active spin %) for fastballs in the PITCHf/x era, 2008-2016.

Nothing measured the spin axis before Hawk-Eye, so this is an estimate. It is trained on
2025-26 pitches, where Savant publishes active spin for every fastball, and learns

    Savant active spin %  =  f(size and direction of the spin-induced movement, velocity, spin rate)

using only inputs that also exist for the old seasons. Three models, one per spin source in
data/pitchfx/spin.csv:

    measured       2015-16: his measured spin rate that season
    later_season   2008-14: his measured spin rate carried back from 2016 / 2015
    estimated      never measured: movement and velocity only, no spin rate

Movement is the season-mean Magnus acceleration from the nine-parameter fit (gravity and drag
removed), park-adjusted in both eras: Savant's active spin does not drop at Coors, raw movement does.
Old seasons are also put on the 2011-16 tracking scale first (see season_shift: the same pitchers'
fastballs read about 1.5 ft/s^2 more vertical in 2008-09 than from 2011 on). Vertical only.
They are then made mirror images by hand, as modern tracking is: PITCHf/x movement sits 0.3-1.5 ft/s^2
toward the first-base side for everyone (hand_offset), and right-handers' fastballs read up to
1 ft/s^2 lower than left-handers' (hand_vertical). Without this left-handers come out 5 points higher.

Run from the repo root (about 4 minutes):

    python src/pitchfx_spin_eff.py --modern-root data/raw

Writes data/pitchfx/spin_efficiency.csv and data/pitchfx/_logs/spin_efficiency.json.
"""
import argparse, glob, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import pitchfx_tools as T

warnings.filterwarnings("ignore")
ROOT = Path("data/pitchfx")
G, R_BALL, K_AIR = 32.174, 0.121, 5.2e-3
FB = ["FF", "SI", "FC"]
MIN_TRAIN, MIN_OUT = 150, 100
NOISE = 0.40          # ft/s^2: what is left in a season-mean movement after the park adjustment (about 0.4 in)
BASE = ["amag", "amv", "v", "velo", "mx", "mz", "ang", "isFF", "isSI", "isFC"]
SPIN = ["ratio", "spin_u", "bu"]
KEY = ["season", "pitcher_id", "pitch_type"]
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))


def magnus(vx0, vy0, vz0, ax, ay, az, y0=50.0):
    """Spin-induced acceleration (x, z; ft/s^2) and mean speed (ft/s) from a fit given at y0."""
    t = (-vy0 - np.sqrt(vy0 ** 2 - 2 * ay * (y0 - 17 / 12))) / ay
    vx, vy, vz = vx0 + ax * t / 2, vy0 + ay * t / 2, vz0 + az * t / 2
    v = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    par = (ax * vx + ay * vy + (az + G) * vz) / v
    return ax - par * vx / v, az + G - par * vz / v, v


def active_rpm(amag, v):
    """Transverse spin implied by the movement (Nathan's lift model). Used only as a model input."""
    cl = amag / (K_AIR * v ** 2)
    s = -np.log(np.clip(1 - cl / 0.336, 1e-3, None)) / 6.041
    return s * v / R_BALL * 60 / (2 * np.pi)


def trimmed(x):
    x = x[np.isfinite(x)]
    return float(x[x >= 0.75 * np.quantile(x, 0.75)].mean()) if len(x) >= 5 else np.nan


def feats(d, spin=None):
    d = d.copy()
    d["amag"] = np.hypot(d.mx, d.mz); d["ang"] = np.degrees(np.arctan2(d.mz, d.mx)); d["amv"] = d.amag / d.v ** 2 * 1000
    for c in FB:
        d["is" + c] = (d.pitch_type == c).astype(int)
    if spin is not None:
        d["spin_u"] = np.asarray(spin, float); d["ratio"] = 100 * active_rpm(d.amag.values, d.v.values) / d.spin_u; d["bu"] = d.spin_u / d.velo
    return d


def hgb():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=350, learning_rate=0.04, max_depth=4, min_samples_leaf=20, l2_regularization=1.0,
                                         early_stopping=False, random_state=0)    # same answer on every run


# ---------------------------------------------------------------- 2023+ training table

def modern(root):
    cols = ["game_pk", "venue", "pitcher_id", "pitcher_hand", "pitch_type", "start_speed", "vx0", "vy0", "vz0", "ax", "ay", "az", "spin_rate"]
    fr = [pd.read_parquet(f, columns=cols).assign(season=int(Path(f).parts[-3])) for f in sorted(glob.glob(f"{root}/*/monthly/*.parquet")) if int(Path(f).parts[-3]) >= 2023]
    p = pd.concat(fr, ignore_index=True)
    p = p[p.pitch_type.isin(FB) & p.ax.notna() & p.spin_rate.notna()].reset_index(drop=True)
    mx, mz, v = magnus(*[p[c].values for c in ("vx0", "vy0", "vz0", "ax", "ay", "az")])
    p["mx"] = -mx * np.where(p.pitcher_hand == "L", -1, 1); p["mz"] = mz; p["v"] = v; p["am"] = np.hypot(mx, mz)
    # venue scale: movement size there against the same pitcher's pitch everywhere else that season
    tot = p.groupby(KEY).am.agg(["sum", "size"]).rename(columns={"sum": "S", "size": "N"})
    pv = p.groupby(KEY + ["venue"]).am.agg(["sum", "size"]).reset_index().join(tot, on=KEY)
    pv = pv[(pv["size"] >= 40) & (pv.N - pv["size"] >= 150)]
    pv["r"] = (pv["sum"] / pv["size"]) / ((pv.S - pv["sum"]) / (pv.N - pv["size"]))
    sc = pv.groupby(["season", "venue"]).apply(lambda x: pd.Series({"scale": np.average(x.r, weights=x["size"]), "n": x["size"].sum()})).reset_index()
    p = p.merge(sc[sc.n >= 3000][["season", "venue", "scale"]], on=["season", "venue"], how="left")
    p["scale"] = p.scale.fillna(1.0); p["mx"] /= p.scale; p["mz"] /= p.scale
    g = p.groupby(KEY).agg(n=("v", "size"), mx=("mx", "mean"), mz=("mz", "mean"), v=("v", "mean"), velo=("start_speed", "mean"),
                           spin=("spin_rate", lambda x: trimmed(x.values)), pitcher_hand=("pitcher_hand", "first")).reset_index()
    return g[g.n >= MIN_TRAIN].reset_index(drop=True), sc


def training(g, truth, rng):
    """Targets (2025-26 pitches with Savant active spin) and their spin taken from other seasons."""
    t = g.merge(truth, on=KEY).reset_index(drop=True)
    pr, allp = [], []
    for k in (1, 2, 3):
        for sign in (-1, 1):                       # spin measured k seasons later / earlier than the target season
            a = g[KEY + ["spin"]].copy(); a["season"] += sign * k
            pr.append(t.merge(a, on=KEY, suffixes=("", "_src")).assign(gap=k))
        a = g[KEY + ["spin"]].copy(); a["season"] -= k
        allp.append(g.merge(a, on=KEY, suffixes=("", "_src")).assign(gap=k))
    pr, allp = pd.concat(pr, ignore_index=True), pd.concat(allp)
    var = allp.assign(d2=(allp.spin_src - allp.spin) ** 2).groupby(["pitch_type", "gap"]).d2.mean().unstack()
    fit = {pt: np.polyfit([1, 2, 3], var.loc[pt].values, 1) for pt in var.index}
    vark = lambda pt, k: max(float(np.polyval(fit[pt], k)), 100.0)
    syn = []                                       # gaps of 4-8 seasons: a 3-season pair plus the extra spin change expected by then
    for k in range(4, 9):
        b = pr[pr.gap == 3].copy()
        b["spin_src"] += rng.normal(0, 1, len(b)) * np.array([np.sqrt(max(vark(pt, k) - vark(pt, 3), 0)) for pt in b.pitch_type])
        syn.append(b.assign(gap=k))
    spin_rmse = {pt: {str(k): round(vark(pt, k) ** 0.5) for k in range(1, 9)} for pt in fit}
    return t, pd.concat([pr] + syn, ignore_index=True), spin_rmse


def noisy(d, rng):
    d = d.copy()
    d["mx"] += rng.normal(0, NOISE, len(d)); d["mz"] += rng.normal(0, NOISE, len(d)); d["velo"] += rng.normal(0, 0.1, len(d))
    return d


def fit_and_score(D, cols, spincol, rng, reps=4):
    """Held-out error (every pitcher out of the model that scores him), then a model on everything."""
    from sklearn.model_selection import GroupKFold
    D = D.reset_index(drop=True); X = feats(noisy(D, rng), None if spincol is None else D[spincol].values)
    pred = np.zeros(len(D))
    for a, b in GroupKFold(5).split(X, groups=X.pitcher_id):
        pred[b] = np.clip(hgb().fit(X.loc[a, cols], X.active_spin[a]).predict(X.loc[b, cols]), 0, 100)
    D["err"] = pred - D.active_spin.values
    full = pd.concat([feats(noisy(D, rng), None if spincol is None else D[spincol].values) for _ in range(reps)], ignore_index=True)
    return hgb().fit(full[cols], full.active_spin), D


# ---------------------------------------------------------------- 2008-2016

def old_table():
    pa = pd.read_csv(ROOT / "park_adjust.csv")[["game_pk", "scale_z", "offset_z_in", "scale_x", "offset_x_in"]]
    rows = []
    for y in range(2008, 2017):
        d = T.load_season(y, ROOT, season_shift=False)     # movement here comes from the trajectory fit; the shift is measured below in the same units
        tot = d.groupby("pitcher_id").size()
        d = d[d.pitch_type.isin(FB) & d.ax.notna() & d.pfx_x.notna()].merge(pa, on="game_pk", how="left")
        mx, mz, v = magnus(*[d[c].values for c in ("vx0", "vy0", "vz0", "ax", "ay", "az")])
        tt = T._t_at(17 / 12, 50.0, d.vy0.values, d.ay.values) - T._t_at(54.5, 50.0, d.vy0.values, d.ay.values)
        c = 2 / (12 * tt ** 2)                     # park offsets are inches of movement from 54.5 ft; this turns them into ft/s^2
        d["mx"] = -((mx - d.offset_x_in.fillna(0).values * c) / d.scale_x.fillna(1).values) * np.where(d.pitcher_hand == "L", -1, 1)
        d["mz"] = (mz - d.offset_z_in.fillna(0).values * c) / d.scale_z.fillna(1).values
        d["v"] = v
        g = d.groupby(["pitcher_id", "pitcher_hand", "pitch_type"]).agg(n=("v", "size"), mx=("mx", "mean"), mz=("mz", "mean"), v=("v", "mean"),
                                                                        velo=("release_speed", "mean"), name=("pitcher_name", "first")).reset_index()
        g["season"] = y; g["share"] = g.n / g.pitcher_id.map(tot); rows.append(g)
        print(f"{y}: {len(g)} fastballs", flush=True)
    return pd.concat(rows, ignore_index=True)


def season_shift(g, ref_from=2011):
    """League-wide tracking shift by season, from the same pitcher's fastball in consecutive seasons (300+ pitches each).

    Returns the amount to add to each season's mean mz to put it on the 2011-16 scale. Only the vertical
    is moved: across all pitch types the horizontal change is small and not consistent (see
    pitchfx_season_shift.py, which does the same job in inches for the displayed movement).
    """
    x = g[g.n >= 300]; d = {}
    for y in range(2008, 2016):
        a = x[x.season == y].merge(x[x.season == y + 1], on=["pitcher_id", "pitch_type"], suffixes=("_a", "_b"))
        d[y] = (float((a.mx_b - a.mx_a).mean()), float((a.mz_b - a.mz_a).mean()), len(a))
    base = np.mean([d[y][:2] for y in range(ref_from, 2016)], axis=0)      # ordinary year-to-year change (ageing)
    add, cx, cz = {}, 0.0, 0.0
    for y in range(ref_from - 1, 2007, -1):
        cz += d[y][1] - base[1]; add[y] = (0.0, round(cz, 3))
    return add, {str(y): {"d_horizontal": round(v[0], 3), "d_vertical": round(v[1], 3), "pairs": v[2]} for y, v in d.items()}


def hand_offset(g, min_n=300):
    """League-wide sideways offset in the tracking, by season (ft/s^2, catcher's view).

    Right- and left-handers' fastballs should be mirror images on average; on 2023-26 Hawk-Eye data they are,
    within 0.2 ft/s^2. So the midpoint between the two hands' mean horizontal movement, in the catcher's
    frame, is the offset. In PITCHf/x it is about +0.6 in 2008-10 and +1.4 from 2011, on every pitch type.
    """
    x = g[g.n >= min_n].assign(c=lambda d: d.mx * np.where(d.pitcher_hand == "L", 1.0, -1.0))
    out = {}
    for y, d in x.groupby("season"):
        m = d.groupby(["pitch_type", "pitcher_hand"]).c.agg(["mean", "size"]).unstack()
        mid = (m[("mean", "R")] + m[("mean", "L")]) / 2; w = np.minimum(m[("size", "R")], m[("size", "L")])
        out[int(y)] = float(np.average(mid, weights=w))
    return out


def hand_vertical(g, min_n=300):
    """Right-handers' minus left-handers' mean vertical movement, by season and fastball type (ft/s^2).

    About zero for four-seamers and sinkers on 2023-26 tracking. In PITCHf/x right-handers read about
    1 ft/s^2 lower than left-handers from 2011 to 2014.
    """
    m = g[g.n >= min_n].groupby(["season", "pitch_type", "pitcher_hand"]).mz.agg(["mean", "size"]).unstack()
    return (m[("mean", "R")] - m[("mean", "L")]).rename("d").to_frame().assign(w=np.minimum(m[("size", "R")], m[("size", "L")])).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modern-root", default="data/raw")
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    truth = pd.read_csv(ROOT / "ref" / "savant_active_spin.csv")
    g, venue = modern(a.modern_root)
    t, pr, spin_rmse = training(g, truth, rng)
    print(f"training targets: {len(t)} ({t.pitch_type.value_counts().to_dict()}); other-season spin rows: {len(pr)}", flush=True)
    M, E = {}, {}
    M["measured"], E["measured"] = fit_and_score(t.assign(s0=t.spin), BASE + SPIN, "s0", rng)
    M["later_season"], E["later_season"] = fit_and_score(pr, BASE + SPIN + ["gap"], "spin_src", rng)
    M["estimated"], E["estimated"] = fit_and_score(t, BASE, None, rng)
    prim = g.loc[g.groupby(["season", "pitcher_id"]).n.idxmax(), KEY].assign(primary=1)
    acc = {"savant_sd": {pt: round(float(x.active_spin.std()), 1) for pt, x in t.groupby("pitch_type")}}
    for k, D in E.items():
        acc[k] = {pt: {"n": len(x), "rmse": round(rms(x.err), 2), "within_3": round(float((x.err.abs() <= 3).mean()), 3), "within_5": round(float((x.err.abs() <= 5).mean()), 3),
                       "p80_abs": round(float(x.err.abs().quantile(0.8)), 1)} for pt, x in D.groupby("pitch_type")}
        x = D.merge(prim, on=KEY)
        acc[k]["primary"] = {"n": len(x), "rmse": round(rms(x.err), 2), "within_5": round(float((x.err.abs() <= 5).mean()), 3)}
    acc["later_season_by_gap"] = {pt: {str(k): round(rms(y.err), 2) for k, y in x.groupby("gap")} for pt, x in E["later_season"].groupby("pitch_type")}
    ff = E["estimated"][E["estimated"].pitch_type == "FF"]
    acc["estimated_ff_by_true_level"] = {str(k): {"n": len(x), "bias": round(float(x.err.mean()), 1), "rmse": round(rms(x.err), 1)} for k, x in ff.groupby(pd.cut(ff.active_spin, [0, 80, 88, 94, 101]))}
    print(json.dumps(acc, indent=1), flush=True)

    o = old_table()
    add, shifts = season_shift(o)
    for y, (dx, dz) in add.items():
        o.loc[o.season == y, "mx"] += dx; o.loc[o.season == y, "mz"] += dz
    print("season shift added (horizontal, vertical ft/s^2):", add, flush=True)
    base = float(np.mean(list(hand_offset(g).values())))                 # what mirror-image hands look like on modern tracking
    off = {y: round(v - base, 3) for y, v in hand_offset(o).items()}
    for y, dlt in off.items():                                           # arm side is -x for a right-hander, +x for a left-hander
        m = o.season == y
        o.loc[m, "mx"] -= dlt * np.where(o.pitcher_hand[m] == "L", 1.0, -1.0)
    print("sideways offset removed (ft/s^2, catcher's view):", off, "| modern midpoint:", round(base, 3), flush=True)
    hv_m = hand_vertical(g).groupby("pitch_type").apply(lambda d: np.average(d.d, weights=d.w))      # modern gap by pitch type
    hv = hand_vertical(o); hv["excess"] = hv.d - hv.pitch_type.map(hv_m)
    vgap = {int(y): round(float(np.average(d.excess, weights=d.w)), 3) for y, d in hv.groupby("season")}
    for y, dlt in vgap.items():                                          # split so the season's pitch-weighted mean does not move
        m = o.season == y; wl = float(o.n[m & (o.pitcher_hand == "L")].sum() / o.n[m].sum())
        o.loc[m, "mz"] += np.where(o.pitcher_hand[m] == "L", dlt * (1 - wl), -dlt * wl)
    print("right minus left vertical gap removed (ft/s^2):", vgap, flush=True)
    sp = pd.read_csv(ROOT / "spin.csv")[KEY + ["spin", "basis", "basis_season"]]
    o = o.merge(sp, on=KEY, how="left")
    o = o[o.n >= MIN_OUT].reset_index(drop=True)
    o["basis"] = o.basis.where(o.basis.isin(["measured", "later_season"]) & o.spin.notna(), "estimated")
    o["gap"] = (o.basis_season - o.season).where(o.basis == "later_season")
    X0 = feats(o)
    o["eff_movement_only"] = np.clip(M["estimated"].predict(X0[BASE]), 0, 100)
    o["efficiency"] = o.eff_movement_only
    for b, cols in (("measured", BASE + SPIN), ("later_season", BASE + SPIN + ["gap"])):
        m = o.basis == b
        if m.any():
            o.loc[m, "efficiency"] = np.clip(M[b].predict(feats(o[m], o.spin[m].values)[cols]), 0, 100)
    exp = []
    for r in o.itertuples():
        if r.basis == "later_season":
            exp.append(acc["later_season_by_gap"][r.pitch_type][str(int(min(max(r.gap, 1), 8)))])
        else:
            exp.append(acc[r.basis][r.pitch_type]["rmse"])
    o["expected_error"] = exp
    o["primary"] = (o.n == o.groupby(["season", "pitcher_id"]).n.transform("max")).astype(int)
    out = o.rename(columns={"n": "pitches", "pitcher_hand": "hand"})[["season", "pitcher_id", "name", "hand", "pitch_type", "pitches", "primary", "efficiency", "basis",
                                                                       "basis_season", "expected_error", "eff_movement_only", "velo", "spin"]]
    out["basis_season"] = out.basis_season.where(out.basis == "later_season").astype("Int64")
    out["spin"] = out.spin.where(out.basis != "estimated").round(0)
    for c in ("efficiency", "eff_movement_only", "velo"):
        out[c] = out[c].round(1)
    out.sort_values(["season", "name", "pitcher_id", "pitches"], ascending=[True, True, True, False]).to_csv(ROOT / "spin_efficiency.csv", index=False)

    chk = {}
    ff = out[(out.pitch_type == "FF") & (out.pitches >= 300)]
    chk["league_ff_by_season"] = {str(y): round(float(x.efficiency.mean()), 1) for y, x in ff.groupby("season")}
    chk["league_ff_by_basis"] = {b: round(float(x.efficiency.mean()), 1) for b, x in ff.groupby("basis")}
    chk["modern_savant_ff_mean"] = round(float(t[t.pitch_type == "FF"].active_spin.mean()), 1)
    m = out[(out.basis == "measured") & (out.pitches >= 300)]
    j = m[m.season == 2015].merge(m[m.season == 2016], on=["pitcher_id", "pitch_type"], suffixes=("_a", "_b"))
    chk["2015_vs_2016_same_pitch"] = {pt: {"n": len(x), "r": round(float(np.corrcoef(x.efficiency_a, x.efficiency_b)[0, 1]), 2), "rmse": round(rms(x.efficiency_a - x.efficiency_b), 1)} for pt, x in j.groupby("pitch_type")}
    chk["2015_16_movement_only_vs_with_spin"] = {pt: {"n": len(x), "r": round(float(np.corrcoef(x.efficiency, x.eff_movement_only)[0, 1]), 2), "rmse": round(rms(x.efficiency - x.eff_movement_only), 1)} for pt, x in m.groupby("pitch_type")}
    chk["by_hand_300_plus"] = {pt: {h: round(float(x.efficiency.mean()), 1) for h, x in d.groupby("hand")} for pt, d in out[out.pitches >= 300].groupby("pitch_type")}
    th = t.groupby(["pitch_type", "pitcher_hand"]).active_spin.mean()
    chk["savant_2025_26_by_hand"] = {pt: {h: round(float(th[(pt, h)]), 1) for h in ("L", "R")} for pt in FB}
    ffh = out[(out.pitch_type == "FF") & (out.pitches >= 300)].groupby(["season", "hand"]).efficiency.mean().unstack()
    chk["ff_left_minus_right_by_season"] = {str(y): round(float(v), 1) for y, v in (ffh.L - ffh.R).items()}
    log = {"rows": len(out), "basis": out.basis.value_counts().to_dict(), "noise_ft_s2": NOISE, "sideways_offset_removed": {str(k): v for k, v in off.items()}, "modern_hand_midpoint": round(base, 3),
           "right_minus_left_vertical_removed": {str(k): v for k, v in vgap.items()}, "accuracy_on_2025_26": acc, "spin_change_rmse_by_gap": spin_rmse,
           "season_shift_added": {str(k): v for k, v in add.items()}, "year_to_year_same_pitcher": shifts, "checks": chk}
    (ROOT / "_logs" / "spin_efficiency.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(chk, indent=1))


if __name__ == "__main__":
    main()
