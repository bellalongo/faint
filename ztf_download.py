#!/usr/bin/env python3
"""
Download single-epoch ZTF science-image cutouts from IRSA to build a CNN training set
(one image = one epoch, no drizzling).

Input CSV (header required):
    name, ra, dec                      # decimal degrees
    mjd_peak, te_days, tg_days         # flare targets: peak MJD and the catalog's decay / rise times
Extra columns listed in --keep-cols (default: z, alerce, has_alerce, cat_type, amp_over_base_g/r) are
copied into the manifest.

Modes
  --mode flare       (default) accreting-source targets with a flare. Epoch selection (--select auto):
                       * stratified  if te_days / tg_days are present: every epoch gets a model flare
                         fraction f(t)  (He et al. 2025, Eq. 5: Gaussian rise exp(-(t-t0)^2/2tg^2) for
                         t<=t0, exponential decay exp(-(t-t0)/te) after).  We keep --n-flare epochs
                         spread evenly in log f between 1 and --f-min   (role = 'flare'), plus --n-baseline
                         epochs with f < --f-base spread over time        (role = 'baseline').
                       * window      otherwise: all epochs within [peak - window_before, peak + window_after].
  --mode negative    targets WITHOUT an accreting source (e.g. inactive galaxies): --n-negative epochs
                     spread over the full ZTF baseline (role = 'negative').  mjd_peak is ignored.

Fixed filters (applied by IRSA): bands (--bands), infobits < --max-infobits (default 1 => == 0),
seeing < --max-seeing-arcsec (IRSA metadata column is in ARCSEC; the FITS header SEEING is in pixels).

Output
    <outdir>/<name>/ztf_<filefracday>_<field>_<filter>_c<ccd>_<type>_q<q>_sciimg_ra<RA>_dec<DEC>_asec<SIZE>.fits
    <outdir>/manifest.csv  one row per image: name, band, obsmjd, role, flare_frac, seeing, infobits, file, ...

Example
    python ztf_download.py targets_agn.csv --outdir data/ztf --workers 4
    python ztf_download.py negatives.csv --mode negative --outdir data/ztf_neg

Cutouts default to 100" (~99 px): small enough for a laptop-scale CNN and ~40 kB each.

NOT tested against the live IRSA service by the author (no access from the build sandbox).
Run  python ztf_download.py --check-columns  first.  See "Things to verify" at the bottom.
"""
import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

IBE_SEARCH_SCI = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
IBE_DATA = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products"
MJD_TO_JD = 2400000.5
_CUTOUT_BAR = None          # optional tqdm bar, ticks once per saved cutout
KEEP_COLS = ["z", "alerce", "has_alerce", "cat_type", "amp_over_base_g", "amp_over_base_r", "te_days", "tg_days"]


# --------------------------------------------------------------------------- paths
def sci_path(filefracday, field, filtercode, ccdid, imgtypecode, qid, suffix="sciimg.fits"):
    """URL of a science-image product, built from IRSA metadata columns.

    Reproduces the IRSA doc example
    .../sci/2018/0411/467847/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits
    """
    ffd = str(int(filefracday))
    return (f"{IBE_DATA}/sci/{ffd[:4]}/{ffd[4:8]}/{ffd[8:]}/"
            f"ztf_{ffd}_{int(field):06d}_{filtercode}_c{int(ccdid):02d}_{imgtypecode}_q{int(qid)}_{suffix}")


def cutout_name(m, ra, dec, size):
    ffd = int(m["filefracday"])
    return (f"ztf_{ffd}_{int(m['field']):06d}_{m['filtercode']}_c{int(m['ccdid']):02d}_{m['imgtypecode']}"
            f"_q{int(m['qid'])}_sciimg_ra{ra:.4f}_dec{dec:.4f}_asec{int(size)}.fits")


# --------------------------------------------------------------------------- http / query
def get(url, params=None, tries=4, pause=2.0, timeout=180):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (400, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(pause * (k + 1))
    return None


def query_epochs(ra, dec, bands, jd_lo, jd_hi, max_infobits, max_seeing_arcsec, retries=6, pause=5.0):
    """Metadata rows (one per CCD-quadrant image) covering (ra, dec); filters run server-side."""
    where = [f"filtercode IN ({','.join(repr(b) for b in bands)})",
             f"infobits < {int(max_infobits)}",
             f"seeing < {float(max_seeing_arcsec)}"]
    if jd_lo is not None:
        where.append(f"obsjd >= {jd_lo:.5f}")
    if jd_hi is not None:
        where.append(f"obsjd <= {jd_hi:.5f}")
    params = {"POS": f"{ra:.6f},{dec:.6f}", "WHERE": " AND ".join(where), "ct": "csv"}
    r = None
    for attempt in range(retries):
        r = get(IBE_SEARCH_SCI, params=params)
        # IRSA reports transient server trouble (e.g. "remaining connection slots are reserved...") as a
        # HTTP 200 VOTable with QUERY_STATUS=ERROR, so look in the body and wait before retrying.
        if r is not None and 'name="QUERY_STATUS" value="ERROR"' in r.text and attempt < retries - 1:
            time.sleep(pause * 2 ** attempt)
            continue
        break
    if r is None or not r.text.strip():
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.StringIO(r.text))
    except Exception:
        df = pd.DataFrame()
    need = {"obsjd", "filtercode", "filefracday", "field", "ccdid", "qid", "imgtypecode", "seeing", "infobits"}
    if not need <= set(df.columns):
        # IRSA answered, but not with a metadata table (usually an error message): show it.
        raise RuntimeError(f"unexpected IRSA response for {r.url}\n--- first 400 chars ---\n{r.text[:400]}\n"
                           f"--- columns parsed: {list(df.columns)[:12]}")
    return df


def check_columns():
    r = get(IBE_SEARCH_SCI, params={"FORMAT": "METADATA", "ct": "csv"})
    print(r.text if r is not None else "FAILED to reach IRSA")


# --------------------------------------------------------------------------- epoch selection
def flare_fraction(obsmjd, t0, te, tg):
    """Model flare flux as a fraction of the peak amplitude (He et al. 2025, Eq. 5, without baseline)."""
    t = np.asarray(obsmjd, dtype=float)
    return np.where(t <= t0, np.exp(-((t - t0) ** 2) / (2.0 * tg ** 2)), np.exp(-(t - t0) / te))


def _spread(idx_sorted, n):
    """n indices spread evenly over a sorted index list."""
    if len(idx_sorted) <= n:
        return list(idx_sorted)
    pos = np.unique(np.round(np.linspace(0, len(idx_sorted) - 1, n)).astype(int))
    return [idx_sorted[p] for p in pos]


def select_stratified(exp, n_flare, n_base, f_min, f_base):
    """exp: one row per exposure with columns obsmjd, flare_frac.  Returns list of (row_index, role)."""
    out = []
    flare = exp[exp["flare_frac"] >= f_min]
    if len(flare):
        logf = np.log(flare["flare_frac"].clip(lower=1e-12).values)
        taken = np.zeros(len(flare), dtype=bool)
        for tf in np.linspace(0.0, np.log(f_min), n_flare):     # peak ... f_min, evenly in log f
            d = np.abs(logf - tf)
            d[taken] = np.inf
            j = int(np.argmin(d))
            if np.isfinite(d[j]):
                taken[j] = True
        out += [(i, "flare") for i in flare.index[taken]]
    base = exp[exp["flare_frac"] < f_base].sort_values("obsmjd")
    out += [(i, "baseline") for i in _spread(list(base.index), n_base)]
    return out


def select_negative(exp, n_neg):
    return [(i, "negative") for i in _spread(list(exp.sort_values("obsmjd").index), n_neg)]


# --------------------------------------------------------------------------- cutouts
def target_inside(path, ra, dec, margin_pix, min_finite=0.5, box=20):
    """True if the target lies >= margin_pix from every edge and the data around it are finite."""
    try:
        from astropy.io import fits
        from astropy.wcs import WCS
        with fits.open(path) as h:
            data, hdr = h[0].data, h[0].header
        x, y = WCS(hdr).all_world2pix(ra, dec, 0)
        ny, nx = data.shape
        if not (margin_pix <= x < nx - margin_pix and margin_pix <= y < ny - margin_pix):
            return False
        xi, yi = int(round(float(x))), int(round(float(y)))
        sub = data[max(yi - box, 0):yi + box + 1, max(xi - box, 0):xi + box + 1]
        return bool(np.isfinite(sub).mean() >= min_finite)
    except Exception:
        return False


def fetch_cutout(m, ra, dec, size, out, margin_pix):
    if out.exists() and out.stat().st_size > 0:
        return True
    url = sci_path(m["filefracday"], m["field"], m["filtercode"], m["ccdid"], m["imgtypecode"], m["qid"])
    r = get(url, params={"center": f"{ra:.6f},{dec:.6f}", "size": f"{size}arcsec", "gzip": "false"})
    if r is None or len(r.content) < 3000:
        return False
    out.write_bytes(r.content)
    if not target_inside(out, ra, dec, margin_pix):
        out.unlink(missing_ok=True)
        return False
    return True


# --------------------------------------------------------------------------- per-target job
def process_target(row, a):
    name, ra, dec = str(row["name"]), float(row["ra"]), float(row["dec"])
    mjd = row.get("mjd_peak", np.nan)
    has_peak = pd.notna(mjd)
    te, tg = row.get("te_days", np.nan), row.get("tg_days", np.nan)
    stratified = (a.mode == "flare" and has_peak and pd.notna(te) and pd.notna(tg)
                  and a.select in ("auto", "stratified"))
    if a.select == "stratified" and a.mode == "flare" and not stratified:
        return name, [], "stratified selection needs mjd_peak, te_days and tg_days"

    jd_lo = jd_hi = None
    if a.mode == "flare" and not stratified:
        if not has_peak:
            return name, [], "no mjd_peak"
        wb = float(row["window_before"]) if "window_before" in row and pd.notna(row["window_before"]) else a.window_before
        wa = float(row["window_after"]) if "window_after" in row and pd.notna(row["window_after"]) else a.window_after
        jd_lo, jd_hi = (mjd - wb) + MJD_TO_JD, (mjd + wa) + MJD_TO_JD

    meta = query_epochs(ra, dec, a.bands, jd_lo, jd_hi, a.max_infobits, a.max_seeing_arcsec)
    if meta.empty:
        return name, [], "no images"
    meta = meta.copy()
    meta["obsmjd"] = meta["obsjd"] - MJD_TO_JD

    tdir = Path(a.outdir) / name
    extra = {c: row[c] for c in a.keep_cols if c in row.index}
    rows = []
    for band, mb in meta.groupby("filtercode"):
        # one entry per exposure; keep all quadrant rows of an exposure as download fall-backs
        groups = {ffd: g for ffd, g in mb.groupby("filefracday")}
        exp = pd.DataFrame([{"ffd": ffd, "obsmjd": g["obsmjd"].iloc[0]} for ffd, g in groups.items()])
        if len(exp) < a.min_epochs:
            continue
        if stratified:
            exp["flare_frac"] = flare_fraction(exp["obsmjd"], mjd, te, tg)
            picks = select_stratified(exp, a.n_flare, a.n_baseline, a.f_min, a.f_base)
        elif a.mode == "negative":
            exp["flare_frac"] = np.nan
            picks = select_negative(exp, a.n_negative)
        else:                                                  # fixed window
            exp = exp.sort_values("obsmjd")
            exp["flare_frac"] = np.nan
            picks = [(i, "flare") for i in _spread(list(exp.index), a.max_per_band)]
        if len(picks) < a.min_epochs:
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        for i, role in picks:
            e = exp.loc[i]
            for _, m in groups[int(e["ffd"])].iterrows():     # try each quadrant row until one works
                out = tdir / cutout_name(m, ra, dec, a.size)
                if fetch_cutout(m, ra, dec, a.size, out, a.edge_margin):
                    rows.append({"name": name, "ra": ra, "dec": dec, "mjd_peak": mjd, "role": role,
                                 "flare_frac": e["flare_frac"], "obsmjd": m["obsjd"] - MJD_TO_JD,
                                 "dt_from_peak": (m["obsjd"] - MJD_TO_JD - mjd) if has_peak else np.nan,
                                 "filtercode": band, "field": m["field"], "ccdid": m["ccdid"], "qid": m["qid"],
                                 "seeing_arcsec": m["seeing"], "infobits": m["infobits"], "file": str(out), **extra})
                    if _CUTOUT_BAR is not None:
                        _CUTOUT_BAR.update(1)
                    break
            time.sleep(a.sleep)
    return name, rows, f"{len(rows)} cutouts"


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--mode", choices=["flare", "negative"], default="flare")
    ap.add_argument("--select", choices=["auto", "stratified", "window"], default="auto")
    ap.add_argument("--n-flare", type=int, default=20, help="stratified: epochs per band spread in log flare fraction")
    ap.add_argument("--n-baseline", type=int, default=8, help="stratified: epochs per band with f < f-base")
    ap.add_argument("--f-min", type=float, default=0.03, help="stratified: faintest model flare fraction to sample")
    ap.add_argument("--f-base", type=float, default=0.01, help="stratified: 'baseline' means model fraction below this")
    ap.add_argument("--n-negative", type=int, default=20, help="negative mode: epochs per band")
    ap.add_argument("--window-before", type=float, default=15.0, help="window mode: days before peak")
    ap.add_argument("--window-after", type=float, default=15.0, help="window mode: days after peak")
    ap.add_argument("--max-per-band", type=int, default=30, help="window mode: cap per band")
    ap.add_argument("--bands", nargs="+", default=["zg", "zr"], help="ZTF filter codes (zi has far fewer epochs)")
    ap.add_argument("--max-infobits", type=int, default=1, help="keep infobits < this (1 => infobits == 0)")
    ap.add_argument("--max-seeing-arcsec", type=float, default=3.5, help="seeing FWHM cut, in arcsec (IRSA metadata units; ZTF median is ~2 arcsec)")
    ap.add_argument("--min-epochs", type=int, default=3, help="skip a band with fewer epochs than this")
    ap.add_argument("--size", type=int, default=100, help="cutout side in arcsec (~pixels)")
    ap.add_argument("--edge-margin", type=int, default=33, help="target must be >= this many pixels from the cutout edge")
    ap.add_argument("--keep-cols", nargs="*", default=KEEP_COLS)
    ap.add_argument("--outdir", default="data/ztf")
    ap.add_argument("--workers", type=int, default=4, help="targets processed in parallel")
    ap.add_argument("--sleep", type=float, default=0.2, help="seconds between requests per worker")
    ap.add_argument("--check-columns", action="store_true", help="print IRSA metadata columns and exit")
    a = ap.parse_args()

    if a.check_columns:
        check_columns()
        return
    if not a.csv:
        ap.error("csv is required")

    src = pd.read_csv(a.csv)
    missing = {"name", "ra", "dec"} - set(src.columns)
    if missing:
        sys.exit(f"CSV is missing columns: {sorted(missing)}")
    Path(a.outdir).mkdir(parents=True, exist_ok=True)

    try:
        from tqdm import tqdm
    except ImportError:                                   # pip install tqdm for a progress bar
        tqdm = None

    all_rows, n_ok = [], 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process_target, r, a) for _, r in src.iterrows()]
        bar = tqdm(total=len(futs), unit="target", dynamic_ncols=True, position=0) if tqdm else None
        global _CUTOUT_BAR
        _CUTOUT_BAR = tqdm(unit="cutout", dynamic_ncols=True, position=1, leave=False) if tqdm else None
        for i, f in enumerate(as_completed(futs), 1):     # report targets as they finish
            try:
                name, rows, msg = f.result()
            except Exception as exc:                       # one bad target must not stop the batch
                name, rows, msg = "?", [], f"FAILED: {exc}"
            all_rows += rows
            n_ok += bool(rows)
            line = f"[{i}/{len(futs)}] {name}: {msg}"
            if bar is not None:
                bar.write(line)
                bar.set_postfix(cutouts=len(all_rows), ok=n_ok)
                bar.update(1)
            else:
                print(line, flush=True)
        if bar is not None:
            _CUTOUT_BAR.close()
            _CUTOUT_BAR = None
            bar.close()

    man = pd.DataFrame(all_rows)
    path = Path(a.outdir) / "manifest.csv"
    if path.exists() and not man.empty:               # append on re-runs, drop duplicates
        man = pd.concat([pd.read_csv(path), man]).drop_duplicates(subset="file")
    man.to_csv(path, index=False)
    print(f"Done. {n_ok}/{len(src)} targets with images, {len(man)} cutouts total -> {path}")


if __name__ == "__main__":
    main()

# ----------------------------------------------------------------------------- Things to verify
# 1. `--check-columns`: confirm the metadata has filefracday, field, ccdid, qid, filtercode,
#    imgtypecode, obsjd, seeing, infobits.
# 2. 'seeing' units: CONFIRMED with --check-columns: the IRSA metadata column is in arcsec, while the
#    FITS header SEEING is in pixels (~1.012"/px). The cut and the manifest column use arcsec.
# 3. sci_path() reproduces the IRSA doc example exactly (see test_paths.py).
# 4. The flare model is the catalog's mean function (paper Eq. 5). Real AGN also vary stochastically,
#    so flare_frac is a proxy for the epoch's true flare brightness, not a measurement.
# 5. The stratified query has no time filter, so each target returns every ZTF epoch in the chosen bands
#    (hundreds to a few thousand metadata rows); only the selected epochs are downloaded.