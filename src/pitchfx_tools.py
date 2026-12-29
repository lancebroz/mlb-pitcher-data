#!/usr/bin/env python3
"""
Helpers for the PITCHf/x-era data in data/pitchfx/.

savant_movement()   Savant's pfx_x / pfx_z, recomputed from the trajectory fit
load_season()       one season with Savant-convention columns filled in, plus
                    park-adjusted movement

Savant's movement for these seasons is the spin-induced (Magnus) deflection between
y = 54.5 ft and the front of the plate: take the fitted acceleration, remove gravity,
remove drag along the velocity direction at 54.5 ft, and apply 0.5 * a * t^2 over that
flight. Checked pitch by pitch against Savant for 2008, 2010, 2013, 2015 and 2016:
vertical movement within 0.12 in (Savant's rounding step) on 97% of pitches and
within 0.25 in on 99.4-99.7%. With the measured release distance in place of 54.5 ft,
the same formula lands within 0.3 in (one standard deviation) of the 2026 feed's
induced break.
"""

from pathlib import Path

import numpy as np
import pandas as pd

G = 32.174
SAVANT_RELEASE_Y = 54.5
PLATE_Y = 17.0 / 12.0
ROOT = Path("data/pitchfx")


def _t_at(y, y0, vy0, ay):
    return (-vy0 - np.sqrt(vy0 * vy0 - 2.0 * ay * (y0 - y))) / ay


def savant_movement(y0, vx0, vy0, vz0, ax, ay, az, release_y=SAVANT_RELEASE_Y, plate_y=PLATE_Y):
    """(pfx_x, pfx_z) in feet, catcher's view, on Savant's convention.

    Inputs are the nine-parameter fit as the feed gives it (position and velocity at
    y0, normally 50 ft). release_y may be a scalar or an array of per-pitch distances.
    """
    y0, vx0, vy0, vz0, ax, ay, az = (np.asarray(v, dtype=float) for v in (y0, vx0, vy0, vz0, ax, ay, az))
    t_rel = _t_at(release_y, y0, vy0, ay)
    T = _t_at(plate_y, y0, vy0, ay) - t_rel
    vx, vy, vz = vx0 + ax * t_rel, vy0 + ay * t_rel, vz0 + az * t_rel
    v = np.sqrt(vx * vx + vy * vy + vz * vz)
    drag = -(ax * vx + ay * vy + az * vz) / v
    return 0.5 * (ax + drag * vx / v) * T * T, 0.5 * (az + G + drag * vz / v) * T * T


def release_at(y, y0, x0, z0, vx0, vy0, vz0, ax, ay, az):
    """(x, z, speed_mph) of the fitted trajectory at distance y from the plate."""
    y0, x0, z0, vx0, vy0, vz0, ax, ay, az = (np.asarray(v, dtype=float) for v in (y0, x0, z0, vx0, vy0, vz0, ax, ay, az))
    t = _t_at(y, y0, vy0, ay)
    speed = np.sqrt((vx0 + ax * t) ** 2 + (vy0 + ay * t) ** 2 + (vz0 + az * t) ** 2) * 0.681818
    return x0 + vx0 * t + 0.5 * ax * t * t, z0 + vz0 * t + 0.5 * az * t * t, speed


def load_season(season, root=ROOT, types=True, season_shift=True):
    """Season file joined to its Savant companion, with these columns on Savant's convention:

    pitch_type               rebuilt pitch type (see src/pitchfx_types.py) when types=True and
                             data/pitchfx/types/{season}.parquet exists; MLBAM's original tag is
                             kept as pitch_type_mlbam, and pitch_type_basis says how the new one
                             was made (cluster / pitch / kept)
    pfx_x, pfx_z             Savant's published value; the formula above where Savant has none
    release_speed            Savant's published value; the season file's where Savant has none
    release_pos_x/_z         trajectory fit at 54.5 ft (what Savant shows for these seasons)
    extension                Savant's measured extension (2015-16), else empty
    spin_rate_measured       Savant's measured spin (2015-16), else empty
    pfx_x_adj, pfx_z_adj     movement adjusted to a league-average park (see add_park_adjusted)
    release_pos_x_adj/_z_adj release point adjusted the same way

    The season file's own formula columns are kept as pfx_x_simple / pfx_z_simple.
    """
    root = Path(root)
    df = pd.read_parquet(root / f"{season}.parquet")
    sv = pd.read_parquet(root / "savant" / f"{season}.parquet").rename(columns={
        "pfx_x": "sv_pfx_x", "pfx_z": "sv_pfx_z", "release_speed": "sv_release_speed",
        "release_extension": "sv_extension", "release_spin_rate": "spin_rate_measured"})
    df = df.merge(sv, on=["game_pk", "at_bat_number", "pitch_number"], how="left")
    fit = [df[c].values for c in ("release_y", "vx0", "vy0", "vz0", "ax", "ay", "az")]
    with np.errstate(invalid="ignore", divide="ignore"):
        fx, fz = savant_movement(*fit)
        rx, rz, _ = release_at(SAVANT_RELEASE_Y, df.release_y.values, df.release_x.values, df.release_z.values, *fit[1:])
    df = df.rename(columns={"pfx_x": "pfx_x_simple", "pfx_z": "pfx_z_simple"})
    df["pfx_x"] = df.sv_pfx_x.where(df.sv_pfx_x.notna(), fx).astype("float32")
    df["pfx_z"] = df.sv_pfx_z.where(df.sv_pfx_z.notna(), fz).astype("float32")
    df["release_speed"] = df.sv_release_speed.where(df.sv_release_speed.notna(), df.release_speed)
    df["release_pos_x"], df["release_pos_z"] = rx.astype("float32"), rz.astype("float32")
    df["extension"] = df.sv_extension.where(df.sv_extension.notna(), df.extension)
    df = df.drop(columns=["sv_pfx_x", "sv_pfx_z", "sv_release_speed", "sv_extension"])
    tpath = root / "types" / f"{season}.parquet"
    if types and tpath.exists():
        ty = pd.read_parquet(tpath).rename(columns={"pitch_type": "pitch_type_new", "basis": "pitch_type_basis"})
        df = df.merge(ty, on=["game_pk", "at_bat_number", "pitch_number"], how="left")
        df["pitch_type_mlbam"] = df.pitch_type
        new = df.pitch_type_new.astype(object)
        df["pitch_type"] = new.where(new.notna(), df.pitch_type)
        df["pitch_type_basis"] = df.pitch_type_basis.astype(object).fillna("kept")
        df = df.drop(columns=["pitch_type_new"])
    return add_park_adjusted(df, root, season_shift)


def add_park_adjusted(df, root=ROOT, season_shift=True):
    """Add park-adjusted columns (ft), as the pitch would read in a league-average park:

    pfx_x_adj, pfx_z_adj                    movement
    release_pos_x_adj, release_pos_z_adj    release point at 54.5 ft

    Uses data/pitchfx/park_adjust.csv (built by src/pitchfx_park.py): a per-game camera
    offset, plus a per-park-season scale for movement. Pitches from games with no entry
    are left as is.

    With season_shift, vertical movement for 2008-2010 is also moved onto the 2011-16 tracking
    scale (data/pitchfx/season_shift.csv, built by src/pitchfx_season_shift.py): the whole
    league read 1.3-1.7 in higher in 2008-09 and 0.3 in higher in 2010. And the league-wide
    sideways offset is removed from horizontal movement in every season (0.5-0.7 in toward the
    first-base side in 2008-10, 1.3-1.5 in from 2011), which makes the two hands mirror images.
    """
    path = Path(root) / "park_adjust.csv"
    if not path.exists():
        return df
    adj = pd.read_csv(path)
    use = ["game_pk", "scale_z", "offset_z_in", "scale_x", "offset_x_in", "offset_rel_z_in", "offset_rel_x_in"]
    adj = adj[[c for c in use if c in adj.columns]]
    df = df.merge(adj, on="game_pk", how="left")
    sz, sx = df.scale_z.fillna(1.0), df.scale_x.fillna(1.0)
    oz, ox = df.offset_z_in.fillna(0.0) / 12.0, df.offset_x_in.fillna(0.0) / 12.0
    df["pfx_z_adj"] = ((df.pfx_z - oz) / sz).astype("float32")
    df["pfx_x_adj"] = ((df.pfx_x - ox) / sx).astype("float32")
    shift = Path(root) / "season_shift.csv"
    if season_shift and shift.exists() and "season" in df.columns:
        sh = pd.read_csv(shift).set_index("season")
        df["pfx_z_adj"] = (df.pfx_z_adj + df.season.map(sh.ivb_add_in).fillna(0.0) / 12.0).astype("float32")
        if "hb_add_in" in sh.columns:      # league-wide sideways offset: catcher's view, same sign for both hands
            df["pfx_x_adj"] = (df.pfx_x_adj + df.season.map(sh.hb_add_in).fillna(0.0) / 12.0).astype("float32")
    if "offset_rel_z_in" in df.columns and "release_pos_z" in df.columns:
        df["release_pos_z_adj"] = (df.release_pos_z - df.offset_rel_z_in.fillna(0.0) / 12.0).astype("float32")
        df["release_pos_x_adj"] = (df.release_pos_x - df.offset_rel_x_in.fillna(0.0) / 12.0).astype("float32")
    return df.drop(columns=[c for c in use[1:] if c in df.columns])
