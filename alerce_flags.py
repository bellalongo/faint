#!/usr/bin/env python3
"""
Add ALeRCE information to the manifest written by ztf_download.py.

For every target, find its ZTF object in ALeRCE (cone search on the catalog position), fetch all its
detections, and for each downloaded epoch record whether ZTF's alert pipeline detected the source in
that exposure and what the difference-image magnitude was:

    alerce_oid      ZTF object id (NaN = no ALeRCE object: 'has_alert' is then uninformative, exclude those rows)
    has_alert       True if a detection in the same band lies within --tol-days of the epoch
    diff_mag        magpsf of that detection (difference-image PSF magnitude)
    diff_magerr     sigmapsf
    diff_sign       +1 if the difference is positive (brighter than the template), -1 if negative
    alert_candid    candid, usable with Alerce().get_stamps(oid, measurement_id=candid) for the stamps

    pip install alerce
    python alerce_flags.py data/ztf/manifest.csv --out data/ztf/manifest_alerce.csv

NOT tested against the live ALeRCE service by the author (no network access from the build sandbox).
The mapping fid -> band (1=g, 2=r, 3=i) is the ZTF convention; check it on one object.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FID_TO_BAND = {1: "zg", 2: "zr", 3: "zi"}


def _sign(v):
    s = str(v).strip().lower()
    return 1 if s in ("t", "true", "1", "1.0", "+1") else (-1 if s in ("f", "false", "-1", "-1.0", "0") else np.nan)


def find_oid(client, ra, dec, radius=3.0):
    """Nearest ALeRCE ZTF object within `radius` arcsec (same cone-search call iinuclear uses)."""
    objs = client.query_objects(survey="ztf", ra=ra, dec=dec, radius=radius, format="pandas")
    if objs is None or len(objs) == 0:
        return None
    if {"meanra", "meandec"} <= set(objs.columns):
        d = np.hypot((objs["meanra"] - ra) * np.cos(np.deg2rad(dec)), objs["meandec"] - dec)
        return str(objs.loc[d.idxmin(), "oid"]) if "oid" in objs.columns else str(objs.index[int(np.argmin(d.values))])
    return str(objs["oid"].iloc[0]) if "oid" in objs.columns else str(objs.index[0])


def get_detections(client, oid, cache_dir):
    cache = Path(cache_dir) / f"{oid}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    det = client.query_detections(oid, survey="ztf", format="pandas")
    det = det.reset_index() if "candid" not in det.columns else det
    keep = [c for c in ("candid", "mjd", "fid", "magpsf", "sigmapsf", "isdiffpos") if c in det.columns]
    det = det[keep]
    cache.parent.mkdir(parents=True, exist_ok=True)
    det.to_csv(cache, index=False)
    return det


def annotate(man, client, tol_days=0.002, radius=3.0, cache_dir="alerce_cache"):
    cols = ["alerce_oid", "has_alert", "diff_mag", "diff_magerr", "diff_sign", "alert_candid"]
    for c in cols:
        man[c] = np.nan
    man["alerce_oid"] = None
    man["has_alert"] = False
    for name, g in man.groupby("name"):
        ra, dec = float(g["ra"].iloc[0]), float(g["dec"].iloc[0])
        try:
            oid = find_oid(client, ra, dec, radius)
            det = get_detections(client, oid, cache_dir) if oid else None
        except Exception as e:                                    # network / API error: leave as NaN
            print(f"[{name}] ALeRCE error: {e}")
            continue
        if oid is None or det is None or det.empty:
            print(f"[{name}] no ALeRCE object / detections")
            continue
        det = det.assign(band=det["fid"].map(FID_TO_BAND))
        man.loc[g.index, "alerce_oid"] = oid
        for i, r in g.iterrows():
            d = det[(det["band"] == r["filtercode"]) & ((det["mjd"] - r["obsmjd"]).abs() < tol_days)]
            if len(d):
                d = d.loc[(d["mjd"] - r["obsmjd"]).abs().idxmin()]
                man.loc[i, ["has_alert", "diff_mag", "diff_magerr", "diff_sign", "alert_candid"]] = [
                    True, d.get("magpsf"), d.get("sigmapsf"), _sign(d.get("isdiffpos")), d.get("candid")]
        print(f"[{name}] {oid}: {int(man.loc[g.index, 'has_alert'].sum())}/{len(g)} epochs have an alert")
    man["has_alert"] = man["has_alert"].astype(bool)
    return man


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tol-days", type=float, default=0.002, help="max |mjd_alert - mjd_epoch| (0.002 d ~ 3 min)")
    ap.add_argument("--radius", type=float, default=3.0, help="cone-search radius in arcsec")
    ap.add_argument("--cache-dir", default="alerce_cache")
    a = ap.parse_args()
    from alerce.core import Alerce
    man = pd.read_csv(a.manifest)
    out = annotate(man, Alerce(), a.tol_days, a.radius, a.cache_dir)
    path = a.out or a.manifest.replace(".csv", "_alerce.csv")
    out.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()