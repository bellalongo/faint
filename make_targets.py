#!/usr/bin/env python3
"""
Turn the He et al. (2025) AGN flare catalogs (github.com/Lyle0831/AGN-Flares) into the target CSV
that ztf_download.py reads:  name, ra, dec, mjd_peak (+ a few useful extra columns).

    python make_targets.py AGNFRC.csv --out targets_agn.csv --max-n 900

AGNFRC.csv  = refined catalog (1984 flares, all quality flags clear)  <- recommended
AGNFCC.csv  = coarse catalog (28,504 flares, many flagged)

Default cuts: drop objects the catalog or ALeRCE labels as blazars / supernovae / bogus, and require
the peak time to fall inside the ZTF imaging baseline.

To add TDEs, make a CSV with the same four columns (name, ra, dec, mjd_peak) and concatenate. Peak
times must be MJD (BTS lists JD: subtract 2400000.5).
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catalog")
    ap.add_argument("--out", default="targets_agn.csv")
    ap.add_argument("--exclude-types", nargs="*", default=["SN", "Blazar"], help="values of the catalog 'type' column to drop")
    ap.add_argument("--exclude-alerce", nargs="*", default=["bogus", "SN", "SLSN", "SNIa", "SNII", "SNIbc", "CV/Nova", "YSO", "Blazar", "VS", "asteroid"],
                    help="ALeRCE classes to drop")
    ap.add_argument("--min-mjd", type=float, default=58300.0)
    ap.add_argument("--max-mjd", type=float, default=60500.0)
    ap.add_argument("--min-dec", type=float, default=-28.0)
    ap.add_argument("--max-z", type=float, default=0.0, help="keep z <= this (0 = no cut); low z = host galaxy visible")
    ap.add_argument("--require-alerce", action="store_true", help="keep only flares whose AGN has an ALeRCE class (alert object)")
    ap.add_argument("--max-n", type=int, default=0, help="random subsample size (0 = keep all)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    d = pd.read_csv(a.catalog)
    n0 = len(d)
    d = d[~d["type"].isin(a.exclude_types)]
    d = d[~d["ALeRCE"].isin(a.exclude_alerce)]
    d = d[(d.t0 >= a.min_mjd) & (d.t0 <= a.max_mjd) & (d.DEC >= a.min_dec)]
    if a.require_alerce:
        d = d[d["ALeRCE"].notna()]
    if a.max_z:
        d = d[d["z"] <= a.max_z]
    print(f"{n0} flares -> {len(d)} after cuts")
    if a.max_n and len(d) > a.max_n:
        d = d.sample(a.max_n, random_state=a.seed)

    out = pd.DataFrame({
        "name": d["AGN_name"], "ra": d["RA"], "dec": d["DEC"], "mjd_peak": d["t0"],
        "z": d["z"], "alerce": d["ALeRCE"], "has_alerce": d["ALeRCE"].notna(), "cat_type": d["type"],
        "te_days": d["te"], "tg_days": d["tg"],
        "amp_over_base_g": d["A_g"] / d["r0_g"], "amp_over_base_r": d["A_r"] / d["r0_r"],
    })
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out)} targets -> {a.out}")
    print("flare duration (te+tg) median/10th pct, days:", float(np.median(out.te_days + out.tg_days)),
          float(np.percentile(out.te_days + out.tg_days, 10)))


if __name__ == "__main__":
    main()