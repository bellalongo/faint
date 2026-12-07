#!/usr/bin/env python3
"""
How imperfect are the REAL ALeRCE templates?  (seconds, no training, no network)

The injection experiments (train_cnn.py --inject --template-channel) assume a template that is perfect except for
a flux-scale error (--gain-jitter) and, optionally, a blur (--template-blur) and shift (--template-shift).  This script
measures the real mismatch from the alert stamps you already have, so those flags can be set from data instead of guessed.

For every alert it takes the science stamp S, the template stamp T and ZTF's own difference stamp D (all from the
FITS files written by alerce_stamps.py), subtracts a background (median of the outer region), and looks only at an
ANNULUS around the nucleus (3.5 <= r <= 10 px by default), where a flare (a point source in the middle) contributes little:

  k_plain  = sum((S - T) * T) / sum(T^2)   fractional flux-scale mismatch between the science and the template stamps
             (S ~ (1 + k) T; 0 for a perfect match).  Includes the effect of a seeing difference, which also changes the
             annulus flux.
  k_ztf    = sum(D * T) / sum(T^2)         the flux-scale error LEFT IN ZTF's own difference stamp (what plain difference
             imaging really has after ZTF's PSF-matching and flux scaling).  Needs D to be in the same flux units as S and T.
  The noise alone gives a scatter of k (printed as "expected from noise"); the intrinsic scatter is the quadrature
  difference between the measured scatter and the noise.

  blur: the second-moment width (px, after removing a pedestal measured at 7 to 10 px) of the core of S and of T within 4.5 px.  If
  the template core is the sharper one, sqrt(w_S^2 - w_T^2) is the Gaussian width that would blur it to the science width
  (what --template-blur simulates); if the template is the broader one the blur is 0 and the alert is counted as "template
  broader".  CAUTION: the flare itself sits in the science core and narrows it (the raw width AUC in the shortcut check was
  0.45 for this reason), so the template looks BROADER than it is; moment widths are also noisy for faint nuclei.  Treat the
  blur numbers as a rough scale, not a measurement.

It prints suggested values for  --gain-jitter  (intrinsic scatter of k_plain) and  --template-blur  (the 90th percentile of the
width needed to blur the template).  Limits: annulus fits from single stamps are noisy and a flare's wings leak a little into
the annulus; the simulation blurs the template only (one-sided), real mismatch goes both ways; there is no estimate of a
registration shift (a shift of a point-like nucleus leaves a dipole that this annulus statistic does not separate cleanly),
so --template-shift has to be chosen by judgement (0.2 px is a modest value).

    python measure_mismatch.py data/alerce_stamps_big/manifest.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd

ANN_IN, ANN_OUT, HALF = 3.5, 10.0, 12


def _bg_sub(img, mask_half=HALF):
    img = np.asarray(img, float)
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2
    keep = np.isfinite(img)
    keep[max(cy - mask_half, 0):cy + mask_half + 1, max(cx - mask_half, 0):cx + mask_half + 1] = False
    b = img[keep]
    med = np.median(b)
    sig = 1.4826 * np.median(np.abs(b - med))
    return np.nan_to_num(img - med, nan=0.0), float(sig)


def measure_one(S, T, D=None):
    """Returns a dict: k_plain, sig_k_plain (noise expectation), k_ztf, sig_k_ztf, w_S, w_T (core widths, px), blur (px)."""
    from scipy.ndimage import gaussian_filter
    S, sS = _bg_sub(S)
    T, sT = _bg_sub(T)
    c = S.shape[0] // 2
    sl = slice(c - HALF, c + HALF + 1)
    s_, t_ = S[sl, sl], T[sl, sl]
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
    rr = np.hypot(yy, xx)
    ann = (rr >= ANN_IN) & (rr <= ANN_OUT)
    out = {}
    tt = (t_[ann] ** 2).sum()
    if tt <= 0:
        return None
    npix = int(ann.sum())
    # the noise in T is correlated with T itself, which biases a regression of (S - T) on T low by sigma_T^2 * N / sum(T^2); corrected here
    out["k_plain"] = float((((s_[ann] - t_[ann]) * t_[ann]).sum() + npix * sT ** 2) / tt)
    out["sig_k_plain"] = float(np.hypot(sS, sT) * np.sqrt(tt) / tt)
    if D is not None:
        d_, sD = _bg_sub(D)
        d_ = d_[sl, sl]
        out["k_ztf"] = float(((d_[ann] * t_[ann]).sum() + npix * sT ** 2) / tt)      # same noise-in-T correction (approximate: D contains the reference noise too)
        out["sig_k_ztf"] = float(sD * np.sqrt(tt) / tt)

    def width(img):
        """second-moment width (px) of the core, after removing the pedestal measured in the ring 7 to 10 px"""
        ring = (rr >= 7.0) & (rr <= 10.0)
        core = rr <= 4.5
        v = img - img[ring].mean()
        w = np.clip(v[core], 0, None)
        return float(np.sqrt((w * rr[core] ** 2).sum() / max(w.sum(), 1e-9) / 2.0)) if w.sum() > 0 else np.nan
    wS, wT = width(s_), width(t_)
    out["w_S"], out["w_T"] = wS, wT
    d2 = wS ** 2 - wT ** 2                      # > 0: the template core is the sharper one
    out["blur"] = float(np.sqrt(d2)) if d2 > 0 else 0.0           # Gaussian width that would blur the template to the science width
    out["side"] = "template sharper (blur T)" if d2 > 0 else "template broader (blur S)"
    return out


def run(man, verbose=True):
    from astropy.io import fits
    rows = []
    for _, m in man.iterrows():
        try:
            with fits.open(m["file"]) as h:
                S, T = np.array(h["SCI"].data, float), np.array(h["TEMP"].data, float)
                D = np.array(h["DIFF"].data, float) if "DIFF" in h else None
        except Exception as exc:
            print(f"skipped {m['file']}: {exc}", file=sys.stderr)
            continue
        if S.shape != T.shape or min(S.shape) < 2 * HALF + 1:
            continue
        r = measure_one(S, T, D)
        if r is None:
            continue
        r["band"] = str(m.get("filtercode", ""))
        r["diff_mag"] = float(m["diff_mag"]) if "diff_mag" in m and pd.notna(m["diff_mag"]) else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    res = dict(table=df)
    if len(df) == 0:
        return res
    rob = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    for key in ("k_plain", "k_ztf"):
        if key in df:
            x = df[key].to_numpy()
            noise = float(np.median(df["sig_" + key]))
            meas = float(rob(x))
            res[key] = dict(median=float(np.median(x)), robust_sigma=meas, noise=noise,
                            intrinsic=float(np.sqrt(max(meas ** 2 - noise ** 2, 0.0))),
                            frac3=float((np.abs(x - np.median(x)) > 0.03).mean()), frac10=float((np.abs(x - np.median(x)) > 0.10).mean()))
    # noise check: split the alerts into quartiles by the per-stamp noise of k (bright nuclei = low noise).  If the measured scatter of k
    # FALLS with the noise, it is mostly noise; the value it levels off at in the lowest-noise quartile is the real mismatch (upper bound).
    res["bins"] = {}
    for key in ("k_plain", "k_ztf"):
        if key in df and len(df) >= 40:
            q = pd.qcut(df["sig_" + key], 4, labels=False, duplicates="drop")
            rows_ = []
            for b_ in sorted(set(q)):
                d_ = df[q == b_]
                meas_, noise_ = float(rob(d_[key].to_numpy())), float(np.median(d_["sig_" + key]))
                rows_.append(dict(n=len(d_), noise=noise_, measured=meas_, median=float(np.median(d_[key])),
                                  intrinsic=float(np.sqrt(max(meas_ ** 2 - noise_ ** 2, 0.0)))))
            res["bins"][key] = pd.DataFrame(rows_)
    bl = df["blur"].to_numpy()
    res["blur"] = dict(median=float(np.median(bl)), p90=float(np.percentile(bl, 90)),
                       frac_template_sharper=float((df["side"][bl > 0] == "template sharper (blur T)").mean()) if (bl > 0).any() else float("nan"),
                       frac_zero=float((bl == 0).mean()))
    if verbose:
        print(f"{len(df)} alerts measured (annulus {ANN_IN:g} to {ANN_OUT:g} px; the flare in the middle is excluded)\n")
        for key, lab in (("k_plain", "science vs template stamp (S ~ (1 + k) T)"),
                         ("k_ztf", "flux-scale error left in ZTF's own difference stamp (D ~ k T)")):
            if key in res:
                r = res[key]
                print(f"{key}: {lab}")
                print(f"  median {100 * r['median']:+.1f}%   robust scatter {100 * r['robust_sigma']:.1f}%   expected from noise alone {100 * r['noise']:.1f}%"
                      f"   => intrinsic scatter about {100 * r['intrinsic']:.1f}%")
                print(f"  fraction of alerts more than 3% / 10% from the median: {100 * r['frac3']:.0f}% / {100 * r['frac10']:.0f}%")
        b = res["blur"]
        print(f"\nseeing mismatch (Gaussian width that would blur the template to the science core width; 0 where the template is the broader one): median {b['median']:.2f} px, 90th percentile {b['p90']:.2f} px;"
              f" {100 * b['frac_zero']:.0f}% need no blur; of the others the template is the sharper image in {100 * b['frac_template_sharper']:.0f}% (by best fit)")
        for key in ("k_plain", "k_ztf"):
            if key in res["bins"]:
                print(f"\n{key} by noise quartile (quietest first): does the scatter fall with the noise?")
                for _, r_ in res["bins"][key].iterrows():
                    print(f"    n {int(r_['n']):4d}   noise {100 * r_['noise']:5.1f}%   measured scatter {100 * r_['measured']:5.1f}%   median {100 * r_['median']:+5.1f}%   intrinsic {100 * r_['intrinsic']:5.1f}%")
        best = res["bins"].get("k_plain")
        gj = float(best["measured"].iloc[0]) if best is not None and len(best) else res["k_plain"]["intrinsic"]
        print(f"\nSuggested starting values for the injection run (judgement, not a fit): --gain-jitter {gj:.2f} (measured scatter of k_plain in the quietest quartile: an UPPER bound on the\n"
              f"real flux-scale mismatch, since it still contains noise)   --template-blur {b['p90']:.1f}   --template-shift 0.2")
        print("Reading rules:\n"
              "  - the per-quartile table is the check: if the measured scatter shrinks as the noise shrinks, most of the all-alert scatter is noise and the all-alert\n"
              "    'intrinsic' number is not reliable (it is a small difference of two large numbers); use the quietest quartile.\n"
              "  - a positive median k_plain does not mean a flux-scale error by itself: the science stamp contains the FLARE, whose wings fall in the annulus, and the\n"
              "    source may simply be brighter in the science epoch.\n"
              "  - k_ztf is only meaningful if ZTF's difference stamp is in the same flux units as the science and template stamps (not verified). If k_ztf scatter is\n"
              "    larger than k_plain's, assume the units or normalisation differ and IGNORE k_ztf; do not conclude that ZTF's subtraction is worse than a raw difference.\n"
              "  - single-stamp fits are noisy; the flare narrows the science core (the template looks broader than it is, so the blur is a lower scale); the simulation blurs\n"
              "    the template only; shift is not measured.")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--csv", default="", help="optional: save the per-alert table")
    a = ap.parse_args()
    man = pd.read_csv(a.manifest)
    res = run(man)
    if a.csv and len(res["table"]):
        res["table"].to_csv(a.csv, index=False)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()