#!/usr/bin/env python3
"""
BACKUP data source: download ALeRCE alert stamps (science / template / difference) for the targets in a CSV.
Use this when the IRSA image service (ztf_download.py) is not answering.

One ALeRCE alert = one ZTF epoch in which the source was detected in the difference image, so every
stamp comes with a MEASURED brightness (difference-image PSF magnitude, `magpsf`) instead of the model
proxy used by ztf_download.py.  The stamps are the same single-epoch images the IRSA route would give,
only smaller (about 63 x 63 pixels, 1"/px) and centered on the alert position.

Limits you must keep in mind (say them in the talk):
  * Only epochs where ZTF fired an alert exist.  There are NO non-detections, so this data cannot give
    the faint end of the detection-limit curve; it shows the pipeline and the CNN on real images.
  * The template stamp (deep coadd, different seeing and noise) is a host-only image and can serve as a
    "no flare" example, but a CNN can learn "template vs science" from noise texture alone, so do not
    use template-vs-science accuracy as a science result without checking for that shortcut.
  * Targets with no ALeRCE object are skipped (use  make_targets.py ... --require-alerce).

Input CSV: same targets file as ztf_download.py (name, ra, dec; optional mjd_peak, te_days, tg_days).

Selection (per target, per band): --n-per-band detections spread evenly in difference magnitude from the
brightest to the faintest detection.  By default only POSITIVE differences are kept (source brighter than
the template, isdiffpos == +1); --include-negative-diff keeps fading epochs as well.

Output
    <outdir>/<name>/<oid>_<candid>_<band>.fits   primary header: OID, CANDID, MJD, BAND, MAGPSF, ...
                                                  extensions: SCI, TEMP, DIFF
    <outdir>/manifest.csv                         one row per stamp (role = 'alert')
    <outdir>/preview.png                          with --preview N: N random stamps, for a visual check

    pip install alerce tqdm
    python alerce_stamps.py targets_alerce.csv --outdir data/alerce_stamps --preview 8

NOT tested against the live ALeRCE service by the author (no access from the build sandbox); the offline
tests use a mocked client.  If the real column names differ, the check at the first detection query says so.
"""
import argparse
import socket
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import alerce_flags as af
from ztf_download import flare_fraction

_LOCAL = threading.local()
_BAR = None            # optional tqdm bar: counts stamps, description shows the current step
KEEP_COLS = ["z", "alerce", "has_alerce", "cat_type", "amp_over_base_g", "amp_over_base_r", "te_days", "tg_days"]
STAMP_NAMES = ("SCI", "TEMP", "DIFF")
NEEDED_DET_COLS = {"candid", "mjd", "fid", "magpsf"}


def status(msg):
    """Show what the script is doing right now on the second progress bar."""
    if _BAR is not None:
        _BAR.set_description_str(msg[:60].ljust(60))


def describe_detections(det, bands):
    """Why select_detections found nothing: counts at each filter stage."""
    d = det.copy()
    d["band"] = d["fid"].map(af.FID_TO_BAND)
    in_band = d[d["band"].isin(bands)]
    ok = in_band.dropna(subset=["candid", "mjd", "magpsf"])
    sign = ok["isdiffpos"].map(af._sign) if "isdiffpos" in ok.columns else pd.Series(dtype=float)
    return (f"{len(d)} detections, fid values {sorted(d['fid'].dropna().unique().tolist())[:5]}, "
            f"{len(in_band)} in bands {bands}, {len(ok)} with magpsf, {int((sign == 1).sum())} positive-difference; "
            f"isdiffpos values {sorted(map(str, d['isdiffpos'].unique()))[:4] if 'isdiffpos' in d.columns else 'n/a'}")


def _call(fn, *args, **kw):
    """Call an alerce client method with survey='ztf'; older client versions do not take that argument."""
    try:
        return fn(*args, survey="ztf", **kw)
    except TypeError:
        return fn(*args, **kw)


def get_client():
    if not hasattr(_LOCAL, "client"):
        from alerce.core import Alerce
        _LOCAL.client = Alerce()
    return _LOCAL.client


def retry(fn, tries=3, pause=3.0):
    last = None
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:                       # network error, bad gzip from a 404, ...
            last = exc
            time.sleep(pause * (k + 1))
    raise RuntimeError(f"{type(last).__name__}: {last}")


def select_detections(det, bands, n_per_band, include_negative_diff=False):
    """det: ALeRCE detections.  Per band, n detections spread evenly in difference magnitude."""
    det = det.drop_duplicates("candid").copy()
    det["band"] = det["fid"].map(af.FID_TO_BAND)
    det = det[det["band"].isin(bands)].dropna(subset=["candid", "mjd", "magpsf"])
    if "isdiffpos" in det.columns:
        det["diff_sign"] = det["isdiffpos"].map(af._sign)
        if not include_negative_diff:
            det = det[det["diff_sign"] == 1]
    else:
        det["diff_sign"] = np.nan
    chosen = []
    for _, g in det.groupby("band"):
        mags = g["magpsf"].to_numpy(float)
        taken = np.zeros(len(g), dtype=bool)
        for target in np.linspace(mags.min(), mags.max(), min(n_per_band, len(g))):
            d = np.abs(mags - target)
            d[taken] = np.inf
            taken[int(np.argmin(d))] = True
        chosen.append(g[taken])
    return pd.concat(chosen) if chosen else det.iloc[0:0]


def fetch_stamps(client, oid, candid):
    """[science, template, difference] arrays, or None."""
    out = retry(lambda: _call(client.get_stamps, oid, candid=int(candid), format="numpy"))
    if out is None or len(out) != 3:
        return None
    arrs = [np.asarray(a, dtype=np.float32) for a in out]
    if any(a.ndim != 2 or a.size == 0 for a in arrs):
        return None
    return arrs


def write_stamp_file(path, arrays, meta):
    from astropy.io import fits
    hdr = fits.Header()
    for k, v in meta.items():
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            continue
        hdr[k[:8].upper()] = v.item() if hasattr(v, "item") else v
    hdus = [fits.PrimaryHDU(header=hdr)] + [fits.ImageHDU(a, name=n) for n, a in zip(STAMP_NAMES, arrays)]
    fits.HDUList(hdus).writeto(path, overwrite=True)


def process_target(row, a):
    name, ra, dec = str(row["name"]), float(row["ra"]), float(row["dec"])
    client = get_client()
    status(f"{name[:18]}: looking up ALeRCE object")
    try:
        oid = retry(lambda: af.find_oid(client, ra, dec, a.radius))
    except RuntimeError as exc:
        return name, [], f"ALeRCE query failed: {exc}"
    if oid is None:
        return name, [], "no ALeRCE object"
    status(f"{name[:18]}: fetching detections")
    try:
        det = retry(lambda: af.get_detections(client, oid, a.cache_dir))
    except RuntimeError as exc:
        return name, [], f"detections failed: {exc}"
    if det is None or det.empty:
        return name, [], f"{oid}: no detections"
    if not NEEDED_DET_COLS <= set(det.columns):
        return name, [], f"{oid}: unexpected detection columns {list(det.columns)}"

    picks = select_detections(det, a.bands, a.n_per_band, a.include_negative_diff)
    if picks.empty:
        return name, [], f"{oid}: no usable detections ({describe_detections(det, a.bands)})"
    mjd0 = row.get("mjd_peak", np.nan)
    te, tg = row.get("te_days", np.nan), row.get("tg_days", np.nan)
    extra = {c: row[c] for c in a.keep_cols if c in row.index}
    tdir = Path(a.outdir) / name
    rows = []
    for _, d in picks.sort_values(["band", "magpsf"]).iterrows():
        fn = tdir / f"{oid}_{int(d['candid'])}_{d['band']}.fits"
        arrays = None if not fn.exists() else "cached"
        if arrays is None:
            status(f"{name[:18]}: stamp {len(rows) + 1}/{len(picks)}")
            try:
                arrays = fetch_stamps(client, oid, d["candid"])
            except RuntimeError:
                arrays = None
            time.sleep(a.sleep)
            if arrays is None:
                continue
            tdir.mkdir(parents=True, exist_ok=True)
            write_stamp_file(fn, arrays, dict(target=name, oid=oid, candid=int(d["candid"]), mjd=float(d["mjd"]),
                                              band=d["band"], magpsf=float(d["magpsf"]),
                                              sigmapsf=float(d.get("sigmapsf", np.nan)),
                                              isdiffpos=int(d["diff_sign"]) if pd.notna(d["diff_sign"]) else 0))
        if _BAR is not None:
            _BAR.update(1)
        frac = (float(flare_fraction(d["mjd"], mjd0, te, tg))
                if all(pd.notna(v) for v in (mjd0, te, tg)) else np.nan)
        rows.append({"name": name, "ra": ra, "dec": dec, "mjd_peak": mjd0, "role": "alert", "oid": oid,
                     "candid": int(d["candid"]), "obsmjd": float(d["mjd"]), "filtercode": d["band"],
                     "diff_mag": float(d["magpsf"]), "diff_magerr": float(d.get("sigmapsf", np.nan)),
                     "diff_sign": d["diff_sign"], "flare_frac": frac, "file": str(fn), **extra})
    return name, rows, f"{oid}: {len(rows)} stamps"


def preview(man, path, n=8, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.io import fits
    sub = man.sample(min(n, len(man)), random_state=seed)
    fig, axs = plt.subplots(len(sub), 3, figsize=(6.6, 2.2 * len(sub)), squeeze=False)
    for r, (_, m) in enumerate(sub.iterrows()):
        with fits.open(m["file"]) as h:
            for c, nm in enumerate(STAMP_NAMES):
                img = np.nan_to_num(h[nm].data.astype(float))
                s = np.nanstd(img) or 1.0
                axs[r, c].imshow(np.arcsinh((img - np.median(img)) / s), origin="lower", cmap="gray")
                axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
                if r == 0:
                    axs[r, c].set_title(nm)
        axs[r, 0].set_ylabel(f"{m['name'][:10]}\n{m['filtercode']} {m['diff_mag']:.1f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--outdir", default="data/alerce_stamps")
    ap.add_argument("--bands", nargs="+", default=["zg", "zr"])
    ap.add_argument("--n-per-band", type=int, default=15, help="detections per band, spread evenly in diff magnitude")
    ap.add_argument("--include-negative-diff", action="store_true", help="also keep epochs fainter than the template")
    ap.add_argument("--radius", type=float, default=3.0, help="cone-search radius in arcsec")
    ap.add_argument("--cache-dir", default="alerce_cache")
    ap.add_argument("--keep-cols", nargs="*", default=KEEP_COLS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sleep", type=float, default=0.2, help="seconds between stamp requests per worker")
    ap.add_argument("--preview", type=int, default=0, help="write preview.png with this many random stamps")
    a = ap.parse_args()
    socket.setdefaulttimeout(60)                      # a stalled request must fail (and be retried), not hang
    warnings.filterwarnings("ignore", category=FutureWarning, module="alerce_flags")

    src = pd.read_csv(a.csv)
    missing = {"name", "ra", "dec"} - set(src.columns)
    if missing:
        sys.exit(f"CSV is missing columns: {sorted(missing)}")
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    all_rows, n_ok = [], 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process_target, r, a) for _, r in src.iterrows()]
        global _BAR
        bar = tqdm(total=len(futs), unit="target", dynamic_ncols=True, position=0) if tqdm else None
        _BAR = tqdm(unit="stamp", dynamic_ncols=True, position=1, leave=False, bar_format="{desc} {n_fmt} stamps [{elapsed}]") if tqdm else None
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, rows, msg = f.result()
            except Exception as exc:
                name, rows, msg = "?", [], f"FAILED: {exc}"
            all_rows += rows
            n_ok += bool(rows)
            line = f"[{i}/{len(futs)}] {name}: {msg}"
            if bar is not None:
                bar.write(line)
                bar.set_postfix(stamps=len(all_rows), ok=n_ok)
                bar.update(1)
            else:
                print(line, flush=True)
        if bar is not None:
            _BAR.close()
            _BAR = None
            bar.close()

    man = pd.DataFrame(all_rows)
    path = Path(a.outdir) / "manifest.csv"
    if path.exists() and not man.empty:
        man = pd.concat([pd.read_csv(path), man]).drop_duplicates(subset="file")
    man.to_csv(path, index=False)
    print(f"Done. {n_ok}/{len(src)} targets with stamps, {len(man)} stamps total -> {path}")
    if a.preview and not man.empty:
        preview(man, Path(a.outdir) / "preview.png", a.preview)
        print(f"wrote {Path(a.outdir) / 'preview.png'}")


if __name__ == "__main__":
    main()