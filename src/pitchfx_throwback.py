#!/usr/bin/env python3
"""
Throwback tab data: everything the Command Center needs to show a 2008-2016 pitcher-season,
as static files the site reads straight from this repo.

    python src/pitchfx_throwback.py                # all nine seasons (about 2 min each)
    python src/pitchfx_throwback.py 2010 2011
    python src/pitchfx_throwback.py --no-pitches   # league files and summaries only (after a wording change)

Writes under data/pitchfx/throwback/:

    index.json              search index: every pitcher with the seasons he has a page for
    {season}/league.json    league references for both pitcher hands, plus one record per pitcher:
                            official line, pitch list, release model inputs and the three-line summary
    {season}/p/{id}.json    his pitches, packed (see pack() below)

A pitcher-season gets a page with 100+ tracked, typed regular-season pitches.

Inputs: the season files through pitchfx_tools.load_season() (rebuilt pitch types, park-adjusted
movement and release point), extension.csv, park_adjust.csv, and season_lines.csv (official lines
from src/fetch_pitchfx_lines.py). Constants are FanGraphs' "Guts!" values.

The pitch files only change when the pitches do. Summary wording lives in league.json, so
`--no-pitches` rewrites about 1 MB a season instead of 13.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pitchfx_tools as T  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path("data/pitchfx")
OUT = ROOT / "throwback"
SEASONS = list(range(2008, 2017))
MIN_PITCHES = 100

# FanGraphs "Guts!" constants: wOBA, wOBAScale, cFIP, then wBB, wHBP, w1B, w2B, w3B, wHR
GUTS = {
    2008: (.328, 1.211, 3.132, .708, .739, .896, 1.259, 1.587, 2.024),
    2009: (.329, 1.210, 3.097, .707, .737, .895, 1.258, 1.585, 2.023),
    2010: (.321, 1.251, 3.078, .701, .732, .895, 1.270, 1.608, 2.072),
    2011: (.316, 1.264, 3.025, .694, .726, .890, 1.270, 1.611, 2.086),
    2012: (.315, 1.245, 3.094, .691, .722, .884, 1.257, 1.593, 2.058),
    2013: (.314, 1.277, 3.048, .690, .722, .888, 1.271, 1.616, 2.101),
    2014: (.310, 1.304, 3.132, .689, .722, .892, 1.283, 1.635, 2.135),
    2015: (.313, 1.251, 3.134, .687, .718, .881, 1.256, 1.594, 2.065),
    2016: (.318, 1.212, 3.147, .691, .721, .878, 1.242, 1.569, 2.015),
}
OUT_EVENTS = ["strikeout", "strikeout_double_play", "field_out", "flyout", "groundout", "lineout", "pop_out", "force_out", "forceout",
              "sac_fly", "sac_bunt", "fielders_choice", "fielders_choice_out", "field_error", "double_play", "grounded_into_double_play",
              "sac_fly_double_play", "sac_bunt_double_play", "triple_play"]
OUTS = {"strikeout": 1, "strikeout_double_play": 2, "field_out": 1, "force_out": 1, "sac_fly": 1, "sac_bunt": 1, "fielders_choice": 1,
        "fielders_choice_out": 1, "double_play": 2, "grounded_into_double_play": 2, "sac_bunt_double_play": 2, "sac_fly_double_play": 2,
        "triple_play": 3}
AB_OUTS = ["strikeout", "strikeout_double_play", "field_out", "force_out", "fielders_choice", "fielders_choice_out", "field_error",
           "double_play", "grounded_into_double_play", "triple_play"]
HITS = ["single", "double", "triple", "home_run"]
NAMES = {"FF": "4-Seam Fastball", "SI": "Sinker", "FC": "Cutter", "CH": "Changeup", "CU": "Curveball", "KC": "Knuckle Curve", "SL": "Slider",
         "ST": "Sweeper", "FS": "Split-Finger", "KN": "Knuckleball", "EP": "Eephus", "SC": "Screwball", "FO": "Forkball"}
IMP = dict(intercept=10.8506, relZ=20.7891, heightFt=-22.3478, side=-3.8044, ext=8.5466)    # the app's arm-angle imputer
A64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
RANGES = {"px": (-5, 5), "pz": (-2, 8), "hb": (-40, 40), "ivb": (-40, 40), "vel": (40, 110), "sp": (0, 4094), "rv": (-2, 2)}
RESULT_KEYS = ["k", "bb", "kbb", "hr9", "swstr", "cstr", "strike", "zone", "chase", "izwhiff", "gb"]


def arm_angle(rz, hin, rx, ex):
    return float(np.clip(IMP["intercept"] + IMP["relZ"] * rz + IMP["heightFt"] * hin / 12 + IMP["side"] * abs(rx) + IMP["ext"] * ex, -10, 90))


def primary_fb(cnt):
    """Four-seamer if he throws one, otherwise his most-used fastball (the live Overview's rule)."""
    tot = cnt.sum()
    if cnt.get("FF", 0) >= max(40, 0.05 * tot):
        return "FF"
    return next((c for c in cnt.index if c in ("SI", "FC", "FA")), "FF" if "FF" in cnt else None)


def q21(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [round(float(v), 3) for v in np.quantile(x, np.linspace(0, 1, 21))] if len(x) else None


def enc1(codes):
    return "".join(A64[int(c)] for c in codes)


def enc12(values, lo, hi):
    """Two characters per value: 0-4094 across [lo, hi], 4095 for missing."""
    v = np.asarray(values, float)
    q = np.where(np.isfinite(v), np.clip(np.rint((v - lo) / (hi - lo) * 4094), 0, 4094), 4095).astype(int)
    return "".join(A64[a] + A64[b] for a, b in zip(q >> 6, q & 63))


# ---------------------------------------------------------------- season frame

def season_frame(season):
    lg, scale, cfip, wbb, whbp, w1, w2, w3, whr = GUTS[season]
    W = {"walk": wbb, "hit_by_pitch": whbp, "single": w1, "double": w2, "triple": w3, "home_run": whr}
    outv = -lg / scale
    LW = {e: outv for e in OUT_EVENTS}
    LW.update({e: (w - lg) / scale for e, w in W.items()})
    LW["catcher_interf"] = LW["walk"]
    LW["intent_walk"] = 0.0

    d = T.load_season(season, ROOT)
    d = d[d.game_type == "R"].reset_index(drop=True)
    desc = d.call_description.fillna("")
    mb = desc.str.contains("missed_bunt")
    d["hbp"] = desc.str.contains("hit_by_pitch")
    d["inplay"] = d.is_in_play | desc.str.contains("into_play")
    d["swing"] = desc.str.contains("swing") | desc.str.contains("foul") | desc.str.contains("into_play") | mb
    d["whiff"] = desc.str.contains("foul_tip") | (desc.str.contains("swinging") & desc.str.contains("strike")) | mb
    d["cstr"] = desc.str.contains("called") & desc.str.contains("strike")
    d["haszone"] = d.zone.notna()
    d["inzone"] = d.zone.between(1, 9)
    d["ooz"] = d.haszone & ~d.inzone
    d["ball"] = d.is_ball.fillna(False) & ~d.hbp
    d["gb"] = d.trajectory == "ground_ball"
    d["fb"] = d.trajectory == "fly_ball"
    d["pu"] = d.trajectory == "popup"
    d["pa"] = d.game_pk.astype(str) + "-" + d.at_bat_number.astype(str)
    d["last"] = ~d.duplicated("pa", keep="last")

    # count run values measured on this season's plate appearances
    term = d[d["last"]]
    pa_val = term.assign(val=term.events.map(LW)).dropna(subset=["val"]).set_index("pa").val
    vis = d[["pa", "balls", "strikes"]].drop_duplicates()
    vis = vis[vis.pa.isin(pa_val.index)]
    re_tab = vis.assign(val=vis.pa.map(pa_val)).groupby(["balls", "strikes"]).val.mean()
    RE = {(int(b), int(s)): float(v - re_tab[(0, 0)]) for (b, s), v in re_tab.items()}
    b = d.balls.clip(0, 3).astype(int).values
    s = d.strikes.clip(0, 2).astype(int).values
    cur = np.array([RE[(x, y)] for x, y in zip(b, s)])
    nb = np.array([LW["walk"] if x == 3 else RE[(x + 1, y)] for x, y in zip(b, s)])
    ns = np.array([LW["strikeout"] if y == 2 else RE[(x, y + 1)] for x, y in zip(b, s)])
    ev = d.events.map(LW).fillna(outv).values
    ip_, hb_, bl_, ws_, sw_, cs_ = (d[c].values for c in ("inplay", "hbp", "ball", "whiff", "swing", "cstr"))
    foul = sw_ & ~ws_ & ~ip_
    d["rv"] = np.where(ip_, ev - cur, np.where(hb_, LW["hit_by_pitch"] - cur, np.where(bl_, nb - cur, np.where(
        ws_ | cs_, ns - cur, np.where(foul, np.where(s >= 2, 0.0, ns - cur), 0.0)))))     # batter's side
    d["ecode"] = np.where(d.inplay, d.events.map({h: i + 1 for i, h in enumerate(HITS)}).fillna(0), 0).astype(int)
    kend = (d.whiff | d.cstr) & (d.strikes == 2) & d.events.isin(["strikeout", "strikeout_double_play"])
    d["ab"] = kend | (d.inplay & (d.events.isin(HITS) | d.events.isin(AB_OUTS)))
    d["tb"] = d.ecode

    # release at the hand: the fit evaluated at 60.5 - extension, park-adjusted
    ext = pd.read_csv(ROOT / "extension.csv")
    ext = ext[ext.season == season].set_index("pitcher_id")
    d["ext"] = d.pitcher_id.map(ext.extension).fillna(ext.extension.median())
    fit = [d[c].values.astype(float) for c in ("vx0", "vy0", "vz0", "ax", "ay", "az")]
    with np.errstate(invalid="ignore", divide="ignore"):
        hx, hz, _ = T.release_at(60.5 - d.ext.values, d.release_y.values, d.release_x.values, d.release_z.values, *fit)
    d["rel_x"] = hx + (d.release_pos_x_adj - d.release_pos_x).values
    d["rel_z"] = hz + (d.release_pos_z_adj - d.release_pos_z).values
    d["hb"] = -d.pfx_x_adj * 12            # pitcher's view, inches
    d["ivb"] = d.pfx_z_adj * 12
    arm = np.where(d.pitcher_hand == "R", 1.0, -1.0)
    d["hb_arm"] = d.hb * arm               # arm side positive, for the summaries
    d["valid"] = (d.pitch_type != "") & ~d.pitch_type.isin(["PO", "IN", "UN", "AB"]) & d.vy0.notna() & d.hb.notna()
    consts = {"cfip": cfip, "w": [0, w1, w2, w3, whr]}
    return d, ext, consts


# ---------------------------------------------------------------- league references

def result_sums(d):
    """Counting stats per pitcher x batter side: plate-appearance outcomes from every pitch, rates from typed, tracked ones."""
    t = d[d["last"]]
    ev = t.events.fillna("")
    pa = pd.DataFrame({"pid": t.pitcher_id.values, "bh": t.batter_hand.values, "pa": 1, "so": ev.str.contains("strikeout").values,
                       "bbn": (ev == "walk").values, "ibb": (ev == "intent_walk").values, "hbp": (ev == "hit_by_pitch").values,
                       "hr": (ev == "home_run").values, "outs": ev.map(OUTS).fillna(0).values})
    pa = pa.groupby(["pid", "bh"]).sum()
    v = d[d.valid]
    r = pd.DataFrame({"pid": v.pitcher_id.values, "bh": v.batter_hand.values, "n": 1, "wh": v.whiff.values, "cs": v.cstr.values,
                      "st": (v.swing | v.cstr).values, "iz": v.inzone.values, "oz": v.ooz.values, "ozs": (v.ooz & v.swing).values,
                      "izs": (v.inzone & v.swing).values, "izw": (v.inzone & v.whiff).values, "ip": v.inplay.values,
                      "gbn": (v.inplay & v.gb).values, "flies": (v.inplay & (v.fb | v.pu)).values})
    r = r.groupby(["pid", "bh"]).sum()
    s = pa.join(r, how="outer").fillna(0).reset_index()
    return pd.concat([s, s.groupby("pid").sum(numeric_only=True).reset_index().assign(bh="all")], ignore_index=True)


def add_rates(s, cfip, hrfb):
    pc = lambda a, b: np.where(b > 0, 100 * a / b.replace(0, np.nan), np.nan)
    s = s.copy()
    s["k"], s["bb"] = pc(s.so, s.pa), pc(s.bbn, s.pa)
    s["kbb"] = s.k - s.bb
    s["hr9"] = np.where(s.outs > 0, 27 * s.hr / s.outs.replace(0, np.nan), np.nan)
    s["swstr"], s["cstr"], s["strike"], s["zone"] = pc(s.wh, s.n), pc(s.cs, s.n), pc(s.st, s.n), pc(s.iz, s.n)
    s["chase"], s["izwhiff"], s["gb"] = pc(s.ozs, s.oz), pc(s.izw, s.izs), pc(s.gbn, s.ip)
    ip = (s.outs / 3).replace(0, np.nan)
    core = 3 * (s.bbn + s.ibb + s.hbp) - 2 * s.so
    s["fip"], s["xfip"] = (13 * s.hr + core) / ip + cfip, (13 * s.flies * hrfb + core) / ip + cfip
    return s


def rate_row(v):
    c = len(v)
    if c == 0:
        return [None] * 12
    oz, iz, inp = v[v.ooz], v[v.inzone], v[v.inplay]
    r = lambda n, den, m=100: round(float(m * n / den), 3 if m == 1 else 1) if den >= 100 else None
    return [r((v.swing | v.cstr).sum(), c), r(v.inzone.sum(), c), r((v.cstr | v.whiff).sum(), c), r(v.cstr.sum(), c), r(v.whiff.sum(), c),
            r(v.whiff.sum(), v.swing.sum()), r(oz.swing.sum(), len(oz)), r(iz.whiff.sum(), iz.swing.sum()),
            r(inp.gb.sum(), len(inp)), r(inp.fb.sum(), len(inp)), None, r(v.tb.sum(), v.ab.sum(), 1)]


def hand_refs(d, res, hand, fbrel, spinref):
    """Everything the page colours or ranks against, for one pitcher hand."""
    v = d[d.valid & (d.pitcher_hand == hand)]
    hands = d.groupby("pitcher_id").pitcher_hand.first()
    rs = res[res.pid.map(hands) == hand]
    pools, base = {}, {}
    for side in ("all", "L", "R"):
        p = rs[(rs.bh == side) & (rs.pa >= (120 if side == "all" else 50))]
        pools[side] = {"n": int(len(p)), **{k: q21(p[k]) for k in RESULT_KEYS}}
        base[side] = {"n": int(len(p)), **{k: [round(float(p[k].mean()), 2), round(float(p[k].std()), 2)] for k in ("k", "bb", "kbb")}}
        if side == "all":
            for k in ("fip", "xfip"):
                base[side][k] = [round(float(p[k].mean()), 2), round(float(p[k].std()), 2)]
    pitch = {}
    for pt, g in v.groupby("pitch_type"):
        a = g.groupby("pitcher_id").agg(n=("release_speed", "size"), v=("release_speed", "mean"), s=("spin_rate", "mean"))
        a = a[a.n >= 50]
        if len(a) >= 12:
            ref = spinref.get((hand, pt))                  # measured spin, 2015-16, pitchers with 50+ readings
            pitch[pt] = {"n": int(len(a)), "v": [round(float(a.v.mean()), 2), round(float(a.v.std()), 2)],
                         "s": q21(ref) if ref is not None and len(ref) >= 12 else None, "sn": int(len(ref)) if ref is not None else 0}
    rate_ref, value_ref, rv_mean = {}, {}, {}
    bucket = {"all": lambda x: x, "pre": lambda x: x[x.strikes < 2], "two": lambda x: x[x.strikes == 2]}
    for pt, g in v.groupby("pitch_type"):
        if len(g) < 1200:
            continue
        rate_ref[pt], value_ref[pt] = {}, {}
        for side in ("A", "L", "R"):
            gs = g if side == "A" else g[g.batter_hand == side]
            rate_ref[pt][side] = {bk: rate_row(f(gs)) for bk, f in bucket.items()}
            if side != "A":
                value_ref[pt][side] = {bk: [round(float(-100 * f(gs).rv.mean()), 2)] for bk, f in bucket.items()}
                rv_mean[f"{pt}|{side}"] = round(float(gs.rv.mean()), 5)
    lg = fbrel[(fbrel.hand == hand) & (fbrel.n >= 150)]
    league = {"n": int(len(lg)), "avg": {k: round(float(lg[k].mean()), 3) for k in ("relZ", "relX", "ext", "armAngle")},
              "dist": {k: [round(float(x), 2) for x in lg[k]] for k in ("relZ", "relX", "ext", "armAngle")},
              "avgHeightIn": round(float(lg.h.mean()), 1)}
    return {"league": league, "pools": {"stats": pools, "pitch": pitch}, "base": base, "rateRef": rate_ref, "valueRef": value_ref,
            "rvMean": rv_mean}


# ---------------------------------------------------------------- summaries

PNAME = {"FF": "four-seamer", "SI": "sinker", "FC": "cutter", "SL": "slider", "ST": "sweeper", "CU": "curveball", "KC": "knuckle curve",
         "CH": "changeup", "FS": "splitter", "KN": "knuckleball"}
GLOVE = {"SL", "ST", "CU", "KC", "FC"}
WHO = {"L": "lefties", "R": "righties", "A": "hitters"}
SHRINK = {"whiff": 60, "chase": 80, "gbp": 50, "use2k": 30}
FAMILY = {"use": "usage", "use2k": "usage", "velo": "shape", "ivb": "shape", "hb": "shape", "relz": "shape", "relx": "shape", "whiff": "results",
          "chase": "results", "gbp": "results", "k": "results", "bb": "results", "gb": "results", "zone": "results", "platoon": "results"}
WEIGHT = {"use": 1.0, "use2k": 1.0, "velo": 1.0, "ivb": 0.9, "hb": 0.9, "whiff": 1.0, "chase": 0.8, "gbp": 0.8, "relz": 1.0, "relx": 0.9,
          "k": 0.9, "bb": 0.7, "gb": 0.8, "zone": 0.7, "platoon": 0.85}


def split_table(d):
    v = d[d.valid]
    base = pd.DataFrame({"pid": v.pitcher_id.values, "hand": v.pitcher_hand.values, "bh": v.batter_hand.values, "pt": v.pitch_type.values,
                         "n": 1, "n2k": (v.strikes == 2).values, "velo": v.release_speed.values, "hb": v.hb_arm.values, "ivb": v.ivb.values,
                         "swing": v.swing.values, "whiff": v.whiff.values, "ooz": v.ooz.values, "chase": (v.ooz & v.swing).values,
                         "bip": v.inplay.values, "gbn": (v.inplay & v.gb).values})
    agg = dict(n=("n", "sum"), n2k=("n2k", "sum"), velo=("velo", "mean"), hb=("hb", "mean"), ivb=("ivb", "mean"), swing=("swing", "sum"),
               whiff=("whiff", "sum"), ooz=("ooz", "sum"), chase=("chase", "sum"), bip=("bip", "sum"), gbn=("gbn", "sum"))
    parts = []
    for side, keys in (("LR", ["pid", "hand", "bh", "pt"]), ("A", ["pid", "hand", "pt"])):
        g = base.groupby(keys).agg(**agg).reset_index()
        tk = ["pid", "bh"] if side == "LR" else ["pid"]
        tot = base.groupby(tk).agg(N=("n", "sum"), N2k=("n2k", "sum")).reset_index()
        g = g.merge(tot, on=tk)
        if side == "A":
            g["bh"] = "A"
        parts.append(g)
    s = pd.concat(parts, ignore_index=True)
    s["use"], s["use2k"] = 100 * s.n / s.N, 100 * s.n2k / s.N2k.replace(0, np.nan)
    s["whiff_r"], s["chase_r"], s["gbp"] = 100 * s.whiff / s.swing.replace(0, np.nan), 100 * s.chase / s.ooz.replace(0, np.nan), 100 * s.gbn / s.bip.replace(0, np.nan)
    return s


def split_pools(s):
    """League mean and spread per pitcher hand x batter side x pitch, among pitchers who throw it enough."""
    ok = s[s.n >= np.where(s.bh == "A", 100, 80)]
    out = {}
    for key, g in ok.groupby(["hand", "bh", "pt"]):
        if len(g) < 12:
            continue
        m = {"use": g.use, "use2k": g.use2k[g.N2k >= 60], "velo": g.velo, "hb": g.hb, "ivb": g.ivb, "whiff": g.whiff_r[g.swing >= 50],
             "chase": g.chase_r[g.ooz >= 60], "gbp": g.gbp[g.bip >= 30]}
        out[key] = {k: (float(x.mean()), float(max(x.std(), 1e-6))) for k, x in m.items() if x.notna().sum() >= 10}
    return out


def _num(x, d=0):
    return f"{x:.{d}f}"


def pitch_facts(rows, pools, usage, conf):
    """Scored candidate lines about single pitches. rows: this pitcher's split table."""
    facts = []
    for r in rows.itertuples():
        pt, side = r.pt, r.bh
        if pt not in PNAME or usage.get(pt, 0) < 6 or r.n < (100 if side == "A" else 60):
            continue
        pool = pools.get((r.hand, side, pt))
        if not pool:
            continue
        name, who = PNAME[pt], WHO[side]

        def add(metric, value, z, text, low_ok=1.0):
            if not np.isfinite(z):
                return
            score = abs(z) * WEIGHT[metric] * (1.0 if z > 0 else low_ok)
            facts.append({"pt": pt, "side": side, "metric": metric, "z": float(z), "score": float(score), "text": text, "value": float(value)})

        if "use" in pool and r.N >= 150:
            mu, sd = pool["use"]
            add("use", r.use, (r.use - mu) / sd,
                f"Throws the {name} {_num(r.use)}% of the time" + ("" if side == "A" else f" to {who}") + f" (league {_num(mu)}%).", 0.5)
        if "use2k" in pool and r.N2k >= 60:
            mu, sd = pool["use2k"]
            k = SHRINK["use2k"]
            z = ((r.n2k + k * mu / 100) / (r.N2k + k) * 100 - mu) / sd
            lead = "With two strikes" + ("" if side == "A" else f" on {who}")
            add("use2k", r.use2k, z, f"{lead}, {_num(r.use2k)}% of his pitches are {name}s (league {_num(mu)}%).", 0.4)
        if side == "A" and usage.get(pt, 0) >= 12 and conf.get(pt, 1.0) >= 0.75:   # shape: same pitch to both sides
            if "velo" in pool:
                mu, sd = pool["velo"]
                add("velo", r.velo, (r.velo - mu) / sd, f"His {name} averages {_num(r.velo)} mph (league {_num(mu)}).", 0.7)
            if "ivb" in pool:
                mu, sd = pool["ivb"]
                gap = r.ivb - mu
                if pt in ("SL", "ST", "CU", "KC"):
                    how = "more drop" if gap < 0 else "less drop"
                elif pt in ("FF", "FC"):
                    how = "more ride" if gap > 0 else "less ride"
                else:
                    how = "more ride" if gap > 0 else "more drop"
                add("ivb", r.ivb, gap / sd, f"His {name} has {_num(abs(gap))} in. {how} than most.")
            if "hb" in pool:
                mu, sd = pool["hb"]
                gap = r.hb - mu
                if pt in GLOVE:
                    verb = "cuts" if pt == "FC" else "sweeps"
                    txt = f"His {name} {verb} {_num(abs(gap))} in. {'more' if gap < 0 else 'less'} than most."
                else:
                    txt = f"His {name} has {_num(abs(gap))} in. {'more' if gap > 0 else 'less'} run than most."
                add("hb", r.hb, gap / sd, txt)
        if "whiff" in pool and r.swing >= 50:
            mu, sd = pool["whiff"]
            k = SHRINK["whiff"]
            z = ((r.whiff + k * mu / 100) / (r.swing + k) * 100 - mu) / sd
            add("whiff", r.whiff_r, z, f"{who.capitalize()} miss on {_num(r.whiff_r)}% of their swings at his {name} (league {_num(mu)}%).", 0.4)
        if "chase" in pool and r.ooz >= 60:
            mu, sd = pool["chase"]
            k = SHRINK["chase"]
            z = ((r.chase + k * mu / 100) / (r.ooz + k) * 100 - mu) / sd
            add("chase", r.chase_r, z, f"{who.capitalize()} chase his {name} {_num(r.chase_r)}% of the time (league {_num(mu)}%).", 0.4)
        if "gbp" in pool and r.bip >= 30:
            mu, sd = pool["gbp"]
            k = SHRINK["gbp"]
            z = ((r.gbn + k * mu / 100) / (r.bip + k) * 100 - mu) / sd
            add("gbp", r.gbp, z, f"{who.capitalize()} hit his {name} on the ground {_num(r.gbp)}% of the time (league {_num(mu)}%).", 0.4)
    # Usage and two-strike usage of a pitch to the same side: say the two-strike one only when he clearly saves it for then.
    byps = {}
    for f in facts:
        if f["metric"] in ("use", "use2k"):
            byps.setdefault((f["pt"], f["side"]), {})[f["metric"]] = f
    drop = set()
    for pair in byps.values():
        u, k = pair.get("use"), pair.get("use2k")
        if u and k:
            drop.add(id(u) if (k["value"] >= 1.25 * u["value"] and k["z"] >= 1.3) else id(k))
    facts = [f for f in facts if id(f) not in drop]
    # A fact that holds against both sides is said once, about all hitters; otherwise the one-side version stands.
    keep = []
    by = {}
    for f in facts:
        by.setdefault((f["pt"], f["metric"]), {})[f["side"]] = f
    for (pt, metric), sides in by.items():
        l, r_, a = sides.get("L"), sides.get("R"), sides.get("A")
        if metric in ("velo", "ivb", "hb"):
            keep.append(a)
        elif a and l and r_ and l["z"] * r_["z"] > 0 and min(abs(l["z"]), abs(r_["z"])) >= 1.2:
            keep.append(a)
        else:
            keep += [f for f in (l, r_) if f]
            if a and not (l or r_):
                keep.append(a)
    return [f for f in keep if f]


def summarise(pid, hand, rows, pools, usage, conf, rel, relpool, res, respool, platoon):
    """Up to three plain lines on what is unusual about him, most unusual first."""
    facts = pitch_facts(rows, pools, usage, conf)
    lead = []
    if usage.get("KN", 0) >= 40:                           # a knuckleballer: that is the story, and his other pitches are not comparable
        kn = rows[(rows.bh == "A") & (rows.pt == "KN")]
        lead = [{"pt": "KN", "metric": "kn", "z": 9.0, "score": 9.0, "text": f"Throws the knuckleball {_num(usage['KN'])}% of the time."}]
        kn_velo = float(kn.velo.iloc[0])
        facts = []

    def whole(metric, z, text, pt=None, low_ok=1.0):
        if np.isfinite(z):
            facts.append({"pt": pt, "side": "A", "metric": metric, "z": float(z), "score": abs(z) * WEIGHT[metric] * (1.0 if z > 0 else low_ok), "text": text})

    if rel is not None and relpool is not None and len(relpool) >= 20:
        mu, sd = relpool.relZ.mean(), relpool.relZ.std()
        whole("relz", (rel["relZ"] - mu) / sd, f"Releases the ball {_num(rel['relZ'], 1)} ft off the ground (league {_num(mu, 1)}).")
        ax, mu, sd = abs(rel["relX"]), relpool.relX.abs().mean(), relpool.relX.abs().std()
        whole("relx", (ax - mu) / sd, f"Releases the ball {_num(ax, 1)} ft off center (league {_num(mu, 1)}).", low_ok=0.7)
    a = res.get("all")
    if a is not None and a.pa >= 100 and respool is not None and len(respool) >= 20:
        for key, lab, low in (("k", "Struck out {v}% of hitters (league {m}%).", 0.4), ("bb", "Walked {v}% of hitters (league {m}%).", 1.0),
                              ("gb", "Got ground balls on {v}% of balls in play (league {m}%).", 0.5),
                              ("zone", "Threw {v}% of his pitches in the strike zone (league {m}%).", 0.5)):
            mu, sd = respool[key].mean(), respool[key].std()
            if np.isfinite(a[key]) and sd > 0:
                whole(key, (a[key] - mu) / sd, lab.format(v=_num(a[key]), m=_num(mu)), low_ok=low)
        l, r_ = res.get("L"), res.get("R")
        if l is not None and r_ is not None and l.pa >= 120 and r_.pa >= 120:
            same, opp = (r_, l) if hand == "R" else (l, r_)
            sw, ow = ("righties", "lefties") if hand == "R" else ("lefties", "righties")
            whole("platoon", (same.k - opp.k - platoon[0]) / platoon[1], f"Struck out {_num(same.k)}% of {sw} but {_num(opp.k)}% of {ow}.", low_ok=0.9)

    for f in facts:
        f["fam"] = FAMILY[f["metric"]]
        f["raw"] = f["score"]
        if f["side"] in ("L", "R") or f["metric"] in ("platoon", "k", "bb", "gb", "zone"):
            f["score"] *= 1.15                           # one batter side, or his results as a whole, are the most useful to know

    # One line of each kind: how his stuff looks, what he throws to whom, what happens. Within each kind the oddest
    # trait wins; a kind with nothing odd gets a plain line instead. Kinds are filled oddest first, and a pitch that
    # already has a line counts for less in the next one, so the three lines are not all about the same pitch.
    allrows = rows[rows.bh == "A"]
    top = max(usage, key=usage.get) if usage else None
    kn = bool(lead)

    def plain(fam):
        if fam == "usage":
            if kn:
                return dict(lead[0])
            v = allrows[allrows.pt == top]
            if top in PNAME and len(v):
                pool = pools.get((hand, "A", top), {}).get("use")
                lg = f" (league {_num(pool[0])}%)" if pool else ""
                return {"pt": top, "metric": "lead", "z": 0.0, "text": f"Throws the {PNAME[top]} most: {_num(usage[top])}% of his pitches{lg}."}
        if fam == "shape" and kn:
            return {"pt": "KN", "metric": "velo", "z": 0.0, "text": f"His knuckleball averages {_num(kn_velo)} mph."}
        if fam == "shape" and not kn:
            v = allrows[allrows.pt == top]
            pool = pools.get((hand, "A", top), {}).get("velo")
            if top in PNAME and len(v) and pool:
                return {"pt": top, "metric": "velo", "z": 0.0, "text": f"His {PNAME[top]} averages {_num(v.velo.iloc[0])} mph (league {_num(pool[0])})."}
        if fam == "results":
            if a is not None and a.pa >= 60 and respool is not None and len(respool) >= 20:
                return {"pt": None, "metric": "kline", "z": 0.0,
                        "text": f"Struck out {_num(a.k)}% of hitters and walked {_num(a.bb)}% (league {_num(respool.k.mean())}% and {_num(respool.bb.mean())}%)."}
            w = allrows[(allrows.swing >= 40) & allrows.pt.isin(PNAME)]
            if len(w):
                bst = w.loc[w.whiff_r.idxmax()]
                return {"pt": bst.pt, "metric": "best", "z": 0.0, "text": f"His {PNAME[bst.pt]} gets the most misses: {_num(bst.whiff_r)}% of swings."}
        return None

    by_fam = {fam: sorted([f for f in facts if f["fam"] == fam and f["raw"] >= 0.9], key=lambda f: -f["score"]) for fam in ("shape", "usage", "results")}
    if kn:
        by_fam["usage"] = []
    picked, used = [], {}
    for fam in sorted(by_fam, key=lambda k: -(by_fam[k][0]["score"] if by_fam[k] else 0)):
        cands = by_fam[fam]
        for f in cands:
            f["adj"] = f["score"] * (0.7 ** used.get(f["pt"], 0) if f["pt"] else 1.0)
        best = max(cands, key=lambda f: f["adj"]) if cands else None
        if best is None or best["adj"] < 0.9:
            best = plain(fam)
            if best is not None:
                best["adj"] = best.get("score", 0.0)
        if best is None:
            continue
        picked.append(best)
        if best["pt"]:
            used[best["pt"]] = used.get(best["pt"], 0) + 1
    picked.sort(key=lambda f: -f.get("adj", 0.0))
    return [{"t": f["pt"], "text": f["text"], "z": round(f.get("z", 0.0), 2), "m": f["metric"], "k": f.get("fam") or FAMILY.get(f["metric"], "usage" if f["metric"] in ("lead", "kn") else "results")} for f in picked[:3]]


# ---------------------------------------------------------------- build

def pack(me, types, park, shift=0.0, xshift=0.0):
    tix = {t: i for i, t in enumerate(types)}
    games = []
    for gpk, g in me.groupby("game_pk", sort=False):
        p = park.get(gpk, (1.0, 0.0, 1.0, 0.0))
        # shown value = (published - offset) / scale + season shift, so published = shown * scale + (offset - shift * scale), on both axes
        games.append([g.game_date.iloc[0][5:], int(len(g)), round(p[0], 4), round(p[1] - xshift * p[0], 2), round(p[2], 4), round(p[3] - shift * p[2], 2)])
    flags = (me.swing * 1 + me.whiff * 2 + me.cstr * 4 + me.inzone * 8 + me.inplay * 16 + me.ball * 32 + me.gb * 64 + me.fb * 128
             + me.hbp * 256 + me.ooz * 512 + me.ab * 1024).astype(int).values
    count = ((me.batter_hand == "L").astype(int) * 12 + me.balls.clip(0, 3).astype(int) * 3 + me.strikes.clip(0, 2).astype(int)).values
    out = {"v": 1, "n": int(len(me)), "types": types, "g": games, "t": enc1(me.pitch_type.map(tix).values), "c": enc1(count),
           "e": enc1(me.ecode.values), "f": "".join(A64[a] + A64[b] for a, b in zip(flags >> 6, flags & 63))}
    for key, col in (("px", "plate_x"), ("pz", "plate_z"), ("hb", "hb"), ("ivb", "ivb"), ("vel", "release_speed"), ("sp", "spin_rate"), ("rv", "rv")):
        out[key] = enc12(me[col].values, *RANGES[key])
    return out


def build(season, write_pitches=True):
    t0 = time.time()
    d, ext, consts = season_frame(season)
    lg_hr = int((d[d["last"]].events == "home_run").sum())
    hrfb = lg_hr / int((d.inplay & (d.fb | d.pu)).sum())
    res = add_rates(result_sums(d), consts["cfip"], hrfb)
    lga = res[res.bh == "all"].sum(numeric_only=True)
    consts.update(hrfb=round(hrfb, 4), lgEra=round(float((13 * lga.hr + 3 * (lga.bbn + lga.ibb + lga.hbp) - 2 * lga.so) / (lga.outs / 3) + consts["cfip"]), 2))

    v = d[d.valid]
    info = v.groupby("pitcher_id").agg(name=("pitcher_name", "first"), hand=("pitcher_hand", "first"), h=("pitcher_height_in", "first"), tracked=("rv", "size"))
    allp = d.groupby("pitcher_id").agg(pitches=("rv", "size"), games=("game_pk", "nunique"))
    # each pitcher's release model inputs, from his primary fastball
    rows = []
    for pid, g in v.groupby("pitcher_id"):
        code = primary_fb(g.pitch_type.value_counts())
        if code is None:
            continue
        f = g[g.pitch_type == code]
        rz, rx, hin = f.rel_z.mean(), f.rel_x.mean(), info.h[pid]
        if not np.isfinite(rz) or pd.isna(hin):
            continue
        ex = float(f.ext.iloc[0])
        rows.append((pid, info.hand[pid], code, len(f), rz, rx, ex, arm_angle(rz, hin, rx, ex), hin))
    fbrel = pd.DataFrame(rows, columns=["pid", "hand", "code", "n", "relZ", "relX", "ext", "armAngle", "h"]).set_index("pid", drop=False)
    spin = pd.read_csv(ROOT / "spin.csv")
    meas = spin[(spin.basis == "measured") & (spin.readings >= 50)]
    spinref = {k: g.spin.values for k, g in meas.groupby(["hand", "pitch_type"])}
    spin = spin[spin.season == season]
    spin_by = {pid: {r.pitch_type: {"v": int(r.spin), "b": r.basis[0], "y": int(r.basis_season) if pd.notna(r.basis_season) else None}
                     for r in g.itertuples() if pd.notna(r.spin)} for pid, g in spin.groupby("pitcher_id")}
    hands = {h: hand_refs(d, res, h, fbrel, spinref) for h in ("R", "L")}

    ptc = pd.read_csv(ROOT / "pitch_types.csv")
    ptc = ptc[ptc.season == season].assign(c=lambda x: pd.to_numeric(x.confidence, errors="coerce").fillna(1.0))
    conf_by = {pid: dict(zip(g.pitch_type, g.c)) for pid, g in ptc.groupby("pitcher_id")}
    lines = pd.read_csv(ROOT / "season_lines.csv")
    lines = lines[lines.season == season].set_index("pitcher_id")
    park = pd.read_csv(ROOT / "park_adjust.csv")
    park = {r.game_pk: (r.scale_x, r.offset_x_in, r.scale_z, r.offset_z_in) for r in park[park.season == season].itertuples()}
    sh = ROOT / "season_shift.csv"
    sht = pd.read_csv(sh).set_index("season") if sh.exists() else None
    shift = float(sht.ivb_add_in.get(season, 0.0)) if sht is not None else 0.0
    xshift = float(sht.hb_add_in.get(season, 0.0)) if sht is not None and "hb_add_in" in sht.columns else 0.0
    eff = pd.read_csv(ROOT / "spin_efficiency.csv") if (ROOT / "spin_efficiency.csv").exists() else None
    eff_by = {}
    if eff is not None:
        lg_eff = eff[(eff.season == season) & (eff.pitches >= 300)].groupby(["hand", "pitch_type"]).efficiency.mean()
        for h in hands:
            hands[h]["effAvg"] = {pt: round(float(v), 1) for (hh, pt), v in lg_eff.items() if hh == h}
        eff_by = {pid: {r.pitch_type: {"v": round(float(r.efficiency)), "e": int(np.ceil(r.expected_error - 0.25)), "b": r.basis[0], "y": int(r.basis_season) if pd.notna(r.basis_season) else None}
                        for r in g.itertuples()} for pid, g in eff[eff.season == season].groupby("pitcher_id")}
    splits = split_table(d)
    pools = split_pools(splits)
    by_split = dict(tuple(splits.groupby("pid")))
    res_ix = res.set_index(["pid", "bh"])
    respool = {h: res[(res.bh == "all") & (res.pa >= 120) & (res.pid.map(info.hand) == h)] for h in ("R", "L")}
    relpool = {h: fbrel[(fbrel.hand == h) & (fbrel.n >= 150)] for h in ("R", "L")}
    wide = res[res.bh.isin(["L", "R"]) & (res.pa >= 120)].pivot(index="pid", columns="bh", values="k").dropna()
    platoon = {}
    for h in ("R", "L"):                                   # strikeout-rate gap, same side minus opposite side
        w = wide[wide.index.map(info.hand) == h]
        gap = (w.R - w.L) if h == "R" else (w.L - w.R)
        platoon[h] = (float(gap.mean()), float(gap.std()))

    players, pending = {}, {}
    (OUT / str(season) / "p").mkdir(parents=True, exist_ok=True)
    order = ["game_date", "game_pk", "at_bat_number", "pitch_number"]
    for pid, me in v.groupby("pitcher_id"):
        if len(me) < MIN_PITCHES or pid not in fbrel.index:
            continue
        cnt = me.pitch_type.value_counts()
        types = [t for t, n in cnt.items() if n / len(me) >= 0.01]
        me = me[me.pitch_type.isin(types)].sort_values(order)
        usage = {t: 100 * cnt[t] / len(me) for t in types}
        fr = fbrel.loc[pid]
        hand, hin = info.hand[pid], int(info.h[pid])
        er = ext.loc[pid] if pid in ext.index else None
        basis = er.basis if er is not None else "none"
        fb = {"type": fr.code, "name": NAMES.get(fr.code, fr.code), "n": int(fr.n), "relZ": round(float(fr.relZ), 3), "relX": round(float(fr.relX), 3),
              "ext": round(float(fr.ext), 2), "extBasis": basis,
              "extSeason": int(er.basis_season) if er is not None and pd.notna(er.basis_season) else None}
        r = {s: res_ix.loc[(pid, s)] if (pid, s) in res_ix.index else None for s in ("all", "L", "R")}
        side = lambda s: {"k": _f(r[s].k), "bb": _f(r[s].bb), "hr9": _f(r[s].hr9)} if r[s] is not None else {"k": None, "bb": None, "hr9": None}
        calc = {"flies": int(r["all"].flies), "L": side("L"), "R": side("R")}
        if pid in lines.index:
            ln = lines.loc[pid]
            box = {"era": _f(ln.era, 2), "ip": str(ln.ip), "outs": int(ln.outs), "bf": int(ln.bf), "so": int(ln.so), "bb": int(ln.bb),
                   "hbp": int(ln.hbp), "hr": int(ln.hr), "w": int(ln.w), "l": int(ln.l), "sv": int(ln.sv), "g": int(ln.g), "gs": int(ln.gs)}
            team, team_id = ln.team, int(ln.team_id) if pd.notna(ln.team_id) else None
        else:                                              # no official line: counts from the pitch data, no ERA
            a = r["all"]
            box = {"era": None, "ip": f"{int(a.outs) // 3}.{int(a.outs) % 3}", "outs": int(a.outs), "bf": int(a.pa), "so": int(a.so),
                   "bb": int(a.bbn + a.ibb), "hbp": int(a.hbp), "hr": int(a.hr)}
            team, team_id = "", None
        pending[int(pid)] = (pid, hand, by_split[pid][by_split[pid].pt.isin(types)], usage, conf_by.get(pid, {}), fb, relpool[hand], r, respool[hand], platoon[hand])
        players[int(pid)] = {
            "meta": {"name": info.name[pid], "id": int(pid), "team": team, "teamId": team_id, "hand": hand, "heightIn": hin, "season": season,
                     "pitches": int(allp.pitches[pid]), "tracked": int(len(me)), "games": int(allp.games[pid])},
            "box": box, "calc": calc, "fb": fb, "armAngle": round(float(fr.armAngle), 1),
            "types": [{"type": t, "name": NAMES.get(t, t), "usage": round(usage[t], 2), "spin": spin_by.get(pid, {}).get(t), "eff": eff_by.get(pid, {}).get(t)} for t in types],
            "summary": []}
        if write_pitches:
            (OUT / str(season) / "p" / f"{int(pid)}.json").write_text(json.dumps(pack(me, types, park, shift, xshift), separators=(",", ":")))
    consts["ivbShift"] = shift                          # inches added to vertical movement to put this season on the 2011-16 scale
    consts["hbShift"] = -xshift                         # inches of league-wide sideways offset removed (it sat toward the first-base side)
    league = {"season": season, "consts": consts, "hands": hands, "players": players}
    print(f"{season}: {len(players)} pitchers ({time.time() - t0:.0f}s)", flush=True)
    return league, pending, pools, splits, rv_cells(v)


# ---------------------------------------------------------------- league run value by location ("Vs League" Success view)
RVB = dict(x0=-2.0, z0=0.5, d=0.125, nx=32, nz=32)          # same grid as the modern tab's table (frontend overviewRvBase.js)
RVB_MIN, RVB_WINDOW = 2500, 1                               # pitches a key needs across the window; seasons either side that are pooled


def rv_cells(v):
    """Per pitch type x pitcher hand x batter side: run-value sums and pitch counts by location cell, for one season."""
    v = v[v.plate_x.notna() & v.plate_z.notna() & v.rv.notna()]
    xi = np.clip(np.floor((v.plate_x.values - RVB["x0"]) / RVB["d"]), 0, RVB["nx"] - 1).astype(int)
    zi = np.clip(np.floor((v.plate_z.values - RVB["z0"]) / RVB["d"]), 0, RVB["nz"] - 1).astype(int)
    out = {}
    for key, ix in v.assign(_i=np.arange(len(v))).groupby(["pitch_type", "pitcher_hand", "batter_hand"])._i:
        sm = np.zeros((RVB["nz"], RVB["nx"])); ct = np.zeros_like(sm)
        np.add.at(sm, (zi[ix.values], xi[ix.values]), v.rv.values[ix.values]); np.add.at(ct, (zi[ix.values], xi[ix.values]), 1)
        out["|".join(key)] = (sm, ct)
    return out


def write_rvbase(season, cells):
    """League-average run value (batter-positive, runs x 1000) by location for the season's Success maps.

    The modern table averages expected run value cell by cell. These seasons only have actual results, which are
    too noisy for that (held-out tests: a smooth surface predicts better than any cell average, for every pitch),
    so each table is a Gaussian-smoothed surface of the deviation from the key's mean, pooled over the season and
    its neighbours, added to the season's own mean for that pitch type and matchup. Smoothing is wider for rarer keys.
    """
    from scipy.ndimage import gaussian_filter
    win = [y for y in range(season - RVB_WINDOW, season + RVB_WINDOW + 1) if y in cells]
    t = {}
    for key, (sm0, ct0) in cells[season].items():
        sm = sum(cells[y][key][0] for y in win if key in cells[y]); ct = sum(cells[y][key][1] for y in win if key in cells[y])
        n = ct.sum()
        if n < RVB_MIN or ct0.sum() < 200:
            continue
        sig = 1.0 if n >= 150000 else 1.3 if n >= 60000 else 1.7 if n >= 20000 else 2.4      # cells of 1.5 in
        dev = sm - (sm.sum() / n) * ct
        surf = gaussian_filter(dev, sig, mode="nearest") / (gaussian_filter(ct, sig, mode="nearest") + 25 / (2 * np.pi * sig * sig))
        t[key] = [int(round(x * 1000)) for x in (sm0.sum() / ct0.sum() + surf).flatten()]
    (OUT / str(season) / "rvbase.json").write_text(json.dumps({"v": 1, **RVB, "seasons": win, "t": t}, separators=(",", ":")))
    return len(t)


def finish(league, pending, pools, pooled):
    """Write the summaries (same-season league norms, all-season ones where a pitch is too rare that year) and the league file."""
    norms = {**pooled, **pools}
    for pid, (p, hand, rows, usage, conf, fb, relpool, r, respool, platoon) in pending.items():
        league["players"][pid]["summary"] = summarise(p, hand, rows, norms, usage, conf, fb, relpool, r, respool, platoon)
    (OUT / str(league["season"]) / "league.json").write_text(json.dumps(_clean(league), separators=(",", ":"), allow_nan=False, ensure_ascii=False))


def _f(x, n=3):
    return None if x is None or not np.isfinite(float(x)) else round(float(x), n)


def _clean(o):
    """Plain JSON types, with NaN and infinity as null."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def write_index():
    idx = {}
    for season in SEASONS:
        p = OUT / str(season) / "league.json"
        if not p.exists():
            continue
        for pid, pl in json.loads(p.read_text())["players"].items():
            m = pl["meta"]
            e = idx.setdefault(pid, {"id": m["id"], "name": m["name"], "hand": m["hand"], "s": []})
            e["name"] = m["name"]
            e["s"].append([season, m["team"], m["tracked"]])
    rows = sorted(idx.values(), key=lambda e: -sum(s[2] for s in e["s"]))
    (OUT / "index.json").write_text(json.dumps({"v": 1, "pitchers": rows}, separators=(",", ":"), ensure_ascii=False))
    print(f"index: {len(rows)} pitchers, {sum(len(e['s']) for e in rows)} pitcher-seasons")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons", nargs="*", type=int)
    ap.add_argument("--no-pitches", action="store_true")
    ap.add_argument("--pitches-for", nargs="*", type=int, help="rewrite pitch files only for these seasons")
    a = ap.parse_args()
    built = [build(season, write_pitches=not a.no_pitches and (a.pitches_for is None or season in a.pitches_for)) for season in a.seasons or SEASONS]
    pooled = split_pools(pd.concat([b[3] for b in built], ignore_index=True))
    cells = {b[0]["season"]: b[4] for b in built}
    for league, pending, pools, _, _ in built:
        finish(league, pending, pools, pooled)
        print(f"{league['season']}: rvbase.json with {write_rvbase(league['season'], cells)} tables", flush=True)
    write_index()


if __name__ == "__main__":
    main()
