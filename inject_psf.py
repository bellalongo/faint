#!/usr/bin/env python3
"""
Inject synthetic point sources (flares) of KNOWN brightness into the TEMPLATE stamps of ALeRCE alerts.

Why  A science stamp and a template stamp differ in depth, noise spectrum and (maybe) seeing, and a CNN finds
     those differences (train_cnn.py: the blanked-centre control scores 0.73 on 125 hosts).  If instead
        class 0 = a template stamp                         (host + quiescent nucleus, NO flare)
        class 1 = the SAME template stamp + a point source (host + quiescent nucleus + synthetic flare)
     both classes have identical backgrounds by construction, so the only thing a classifier can learn is the
     source, and its brightness is known exactly, also below the alert threshold.
     The template shows the host as it is without the flare; an AGN nucleus is still there (it is persistent),
     so "class 1" means "a flare is present on top of the quiescent nucleus", not "an accreting source is present".

How  * PSF: an empirical Moffat profile per band, fitted to the stack of the real flares in the DIFF stamps
       (alerts with a bright flare; each stamp re-centred on its measured centroid before stacking).  A 63x63
       stamp has too few stars for an ePSF per image, so the width of each injected source is the stack
       width times a factor drawn from the measured spread of the real flares' widths, and its position offset
       from the nucleus is drawn from the measured centroid offsets.  This is an approximation: check it with
       the validation printed below, which compares injected and real flares.
     * Flux scale: zero point per band from the real alerts, zp = diff_mag + 2.5 log10(flux), flux from the
       aperture sum (r <= 4 px) of the DIFF stamp divided by the Moffat encircled energy.  Median over alerts,
       the scatter is printed.  The ZTF difference image is on the photometric scale of the science image, so
       one zero point per band is an approximation (the scatter shows how good).
     * Injection happens AFTER noise matching (noise_match.match_noise), in the units of the normalized stamp
       (flux / the background sigma the stamp was divided by), so the source light is never filtered.

Validation  (printed every time)  re-inject each real alert's measured magnitude into its own template and compare
       with the real science stamp: the central flux gained (5x5 mean, in sigma units) and the central-width
       statistic should agree.  If they do not, the PSF or the flux scale is wrong.

    python inject_psf.py data/alerce_stamps_big/manifest.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd

import noise_match as nm
import shortcut_check as sc

HALF = 10                 # half-width of the PSF stack (21 x 21)
AP_R = 4.0                # aperture radius (px) for the flux scale
SNR_MIN = 8.0             # a flare must be this bright in the DIFF stamp to shape the PSF


# ----------------------------------------------------------------------------------------------- data
def load_stamps(man):
    """SCI, TEMP and DIFF arrays of every alert (one row per file) with its band and measured diff_mag."""
    from astropy.io import fits
    info = man.drop_duplicates("file")
    out = []
    for _, m in info.iterrows():
        try:
            with fits.open(m["file"]) as h:
                s, t, d = (np.array(h[k].data, dtype=float) for k in ("SCI", "TEMP", "DIFF"))
        except Exception as exc:
            print(f"skipped {m['file']}: {exc}", file=sys.stderr)
            continue
        if not (s.shape == t.shape == d.shape):
            continue
        dm = float(m["diff_mag"]) if "diff_mag" in info.columns and pd.notna(m["diff_mag"]) else np.nan
        out.append(dict(name=m["name"], file=m["file"], band=str(m.get("filtercode", "")), sci=s, tmp=t, diff=d, diff_mag=dm))
    if out:
        shape = pd.Series([r["sci"].shape for r in out]).value_counts().index[0]
        out = [r for r in out if r["sci"].shape == shape]
    return out


def box_sum(img, half=2):
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2
    return float(np.nansum(img[cy - half:cy + half + 1, cx - half:cx + half + 1]))


def diff_stats(diff, mask_half=12):
    """Background median and robust sigma of a DIFF stamp, and its 5x5 aperture S/N."""
    keep = nm.background_mask(diff, mask_half)
    bg = diff[keep & np.isfinite(diff)]
    med = float(np.median(bg))
    sig = float(1.4826 * np.median(np.abs(bg - med)))
    snr = box_sum(diff - med) / (sig * 5.0) if sig > 0 else np.nan
    return med, sig, snr


# ----------------------------------------------------------------------------------------------- PSF
def moffat_image(shape, x0, y0, alpha, beta, oversample=5):
    """Unit-flux Moffat profile integrated over pixels (analytic total flux pi alpha^2 / (beta - 1))."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    off = (np.arange(oversample) + 0.5) / oversample - 0.5
    img = np.zeros(shape)
    for dy in off:
        for dx in off:
            img += (1.0 + ((xx + dx - x0) ** 2 + (yy + dy - y0) ** 2) / alpha ** 2) ** (-beta)
    return img / oversample ** 2 * (beta - 1.0) / (np.pi * alpha ** 2)


def moffat_fwhm(alpha, beta):
    return 2.0 * alpha * np.sqrt(2.0 ** (1.0 / beta) - 1.0)


def fit_moffat(stack):
    from scipy.optimize import curve_fit
    ny, nx = stack.shape
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0

    def model(_, amp, x0, y0, alpha, beta):
        return (amp * moffat_image(stack.shape, x0, y0, alpha, beta, 3)).ravel()
    p0 = [max(stack.sum(), 1e-3), cx, cy, 2.0, 3.0]
    lo = [0.0, cx - 3, cy - 3, 0.5, 1.2]
    hi = [np.inf, cx + 3, cy + 3, 8.0, 10.0]
    p, _ = curve_fit(model, None, stack.ravel(), p0=p0, bounds=(lo, hi), maxfev=4000)
    return dict(amp=p[0], alpha=p[3], beta=p[4])


def encircled(alpha, beta, radius, shape=(63, 63)):
    """Fraction of the unit-flux Moffat inside `radius` px of its centre (numerical, on a stamp-sized grid)."""
    ny, nx = shape
    img = moffat_image(shape, (nx - 1) / 2.0, (ny - 1) / 2.0, alpha, beta)
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - (nx - 1) / 2.0, yy - (ny - 1) / 2.0)
    return float(img[r <= radius].sum())


class InjectionModel:
    """Per-band Moffat PSF, zero point, and the empirical spreads of the real flares' widths and offsets."""

    def __init__(self, psf, zp, zp_scatter, width_ratio, offsets, shape):
        self.psf, self.zp, self.zp_scatter = psf, zp, zp_scatter
        self.width_ratio = np.asarray(width_ratio, float)
        self.offsets = np.asarray(offsets, float).reshape(-1, 2)
        self.shape = shape

    def _band(self, band):
        return band if band in self.psf else sorted(self.psf)[0]

    def flux(self, mag, band):
        return 10.0 ** (0.4 * (self.zp[self._band(band)] - mag))

    def source(self, mag, band, rng, shape=None, width=None, offset=None):
        """Flux image (raw count units) of one injected source of magnitude `mag`."""
        shape = shape or self.shape
        p = self.psf[self._band(band)]
        s = width if width is not None else (rng.choice(self.width_ratio) if len(self.width_ratio) else 1.0)
        s = float(np.clip(s, 0.7, 1.6))
        if offset is None:
            offset = self.offsets[rng.integers(len(self.offsets))] if len(self.offsets) else rng.normal(0, 0.5, 2)
        ny, nx = shape
        return self.flux(mag, band) * moffat_image(shape, nx // 2 + offset[0], ny // 2 + offset[1], p["alpha"] * s, p["beta"])

    def box_fraction(self, band, half=2):
        """Fraction of a source's flux inside the central (2*half+1)^2 box (no offset, median width)."""
        p = self.psf[self._band(band)]
        img = moffat_image(self.shape, self.shape[1] // 2, self.shape[0] // 2, p["alpha"], p["beta"])
        ny, nx = self.shape
        return float(img[ny // 2 - half:ny // 2 + half + 1, nx // 2 - half:nx // 2 + half + 1].sum())


def build_model(stamps, snr_min=SNR_MIN, verbose=True):
    """Fit the PSF, zero point, width and offset distributions from the real flares in the DIFF stamps."""
    from scipy.ndimage import shift as nd_shift
    shape = stamps[0]["sci"].shape
    cy, cx = shape[0] // 2, shape[1] // 2
    per_band, rows = {}, []
    for r in stamps:
        med, sig, snr = diff_stats(r["diff"])
        d = np.nan_to_num(r["diff"] - med, nan=0.0)
        sub = d[cy - 3:cy + 4, cx - 3:cx + 4]
        pos = np.clip(sub, 0, None)
        if pos.sum() > 0:
            yy, xx = np.mgrid[-3:4, -3:4]
            ox, oy = (pos * xx).sum() / pos.sum(), (pos * yy).sum() / pos.sum()
        else:
            ox = oy = 0.0
        rows.append(dict(rec=r, med=med, sig=sig, snr=snr, ox=ox, oy=oy, width=nm.central_width(d, half=3), d=d))
    good = [x for x in rows if np.isfinite(x["snr"]) and x["snr"] >= snr_min and abs(x["ox"]) < 2 and abs(x["oy"]) < 2]
    if len(good) < 5:
        raise RuntimeError(f"only {len(good)} flares with S/N >= {snr_min} in the DIFF stamps: cannot build a PSF "
                           "(lower snr_min or download more alerts)")
    w0 = np.median([x["width"] for x in good])
    ratios = [x["width"] / w0 for x in good if np.isfinite(x["width"])]
    offsets = [(x["ox"], x["oy"]) for x in good]
    psf, zp, zsc, nzp = {}, {}, {}, {}
    allstack = None
    for band in sorted(set(x["rec"]["band"] for x in rows)):
        gb = [x for x in good if x["rec"]["band"] == band]
        use = gb if len(gb) >= 5 else good                      # too few in this band: use all bands for the shape
        stack = []
        for x in use:
            im = nd_shift(x["d"], (-x["oy"], -x["ox"]), order=1, mode="nearest")
            cut = im[cy - HALF:cy + HALF + 1, cx - HALF:cx + HALF + 1]
            tot = cut.sum()
            if tot > 0:
                stack.append(cut / tot)
        stk = np.median(np.array(stack), axis=0)
        psf[band] = fit_moffat(stk)
        ee = encircled(psf[band]["alpha"], psf[band]["beta"], AP_R, shape)
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        ap = np.hypot(xx - (shape[1] - 1) / 2.0, yy - (shape[0] - 1) / 2.0) <= AP_R
        z = []
        for x in rows:
            if x["rec"]["band"] != band or not np.isfinite(x["rec"]["diff_mag"]) or not np.isfinite(x["snr"]) or x["snr"] < 5:
                continue
            f = x["d"][ap].sum() / ee
            if f > 0:
                z.append(x["rec"]["diff_mag"] + 2.5 * np.log10(f))
        zp[band] = float(np.median(z)) if z else np.nan
        zsc[band] = float(1.4826 * np.median(np.abs(np.array(z) - np.median(z)))) if len(z) > 3 else np.nan
        nzp[band] = len(z)
    model = InjectionModel(psf, zp, zsc, ratios, offsets, shape)
    if verbose:
        print(f"PSF and flux scale from {len(good)} flares with DIFF S/N >= {snr_min:g} (of {len(rows)} alerts)")
        for b in sorted(psf):
            print(f"  band {b}: Moffat FWHM {moffat_fwhm(psf[b]['alpha'], psf[b]['beta']):.2f} px (alpha {psf[b]['alpha']:.2f}, "
                  f"beta {psf[b]['beta']:.2f});  zero point {zp[b]:.2f} +- {zsc[b]:.2f} (robust scatter, {nzp[b]} alerts)")
        print(f"  width spread of real flares (ratio to median): 16-84% {np.percentile(ratios, 16):.2f} to {np.percentile(ratios, 84):.2f};  "
              f"centroid offsets: rms {np.sqrt(np.mean(np.square(offsets))):.2f} px")
    model.diag = dict(rows=rows, good=good)
    return model


# ----------------------------------------------------------------------------------------------- injection
def make_injected(stamps, model, mags, mask_half=12, seed=0, matched=None):
    """Noise-match each alert's pair, then add one source (magnitude mags[i]) to each matched TEMPLATE stamp.
    Returns dict with sci_m, tmp_m (normalized), tmp_inj (normalized, injected), sigma (raw units per alert)
    and the aperture S/N the source would have in the DIFF-stamp convention."""
    rng = np.random.default_rng(seed)
    if matched is None:
        matched = nm.match_noise([r["sci"] for r in stamps], [r["tmp"] for r in stamps], mask_half=mask_half, return_scale=True)
    sci_m, tmp_m, sig_s, sig_t = matched
    inj, snr = [], []
    for i, r in enumerate(stamps):
        t = tmp_m[i]
        if t is None or not np.isfinite(sig_t[i]) or not np.isfinite(mags[i]):
            inj.append(None)
            snr.append(np.nan)
            continue
        src = model.source(mags[i], r["band"], rng, shape=t.shape)
        inj.append(np.nan_to_num(t, nan=0.0) + src / sig_t[i])
        _, sd, _ = diff_stats(r["diff"], mask_half)
        snr.append(box_sum(src) / (sd * 5.0) if sd > 0 else np.nan)
    return dict(sci_m=sci_m, tmp_m=tmp_m, tmp_inj=inj, sig_t=sig_t, snr=np.array(snr), matched=matched)


def validate(stamps, model, matched=None, seed=0, verbose=True):
    """Inject each alert's own measured magnitude into its template; compare with the real science stamp."""
    mags = np.array([r["diff_mag"] for r in stamps])
    d = make_injected(stamps, model, mags, seed=seed, matched=matched)
    ok = [i for i, (a, b, c) in enumerate(zip(d["sci_m"], d["tmp_m"], d["tmp_inj"])) if a is not None and b is not None and c is not None]
    c5 = lambda x: float(np.nanmean(x[x.shape[0] // 2 - 2:x.shape[0] // 2 + 3, x.shape[1] // 2 - 2:x.shape[1] // 2 + 3]))
    real_gain = np.array([c5(d["sci_m"][i]) - c5(d["tmp_m"][i]) for i in ok])
    inj_gain = np.array([c5(d["tmp_inj"][i]) - c5(d["tmp_m"][i]) for i in ok])
    w_real = np.array([nm.central_width(np.nan_to_num(d["sci_m"][i])) for i in ok])
    w_inj = np.array([nm.central_width(np.nan_to_num(d["tmp_inj"][i])) for i in ok])
    w_tmp = np.array([nm.central_width(np.nan_to_num(d["tmp_m"][i])) for i in ok])
    res = dict(real_gain=float(np.median(real_gain)), inj_gain=float(np.median(inj_gain)),
               w_real=float(np.nanmedian(w_real)), w_inj=float(np.nanmedian(w_inj)), w_tmp=float(np.nanmedian(w_tmp)),
               auc_width=sc.auc_score(np.r_[w_inj[np.isfinite(w_inj)], w_real[np.isfinite(w_real)]],
                                      np.r_[np.zeros(np.isfinite(w_inj).sum()), np.ones(np.isfinite(w_real).sum())]))
    if verbose:
        print("Validation: each alert's measured flare re-injected into its own (noise-matched) template, vs the real science stamp")
        print(f"  central 5x5 flux gained over the template (units of background sigma), median:  real {res['real_gain']:.2f}   injected {res['inj_gain']:.2f}")
        print(f"  central-source width (px), median:  template {res['w_tmp']:.2f}   real science {res['w_real']:.2f}   injected {res['w_inj']:.2f};"
              f"  AUC injected vs real science {res['auc_width']:.2f} (0.5 = same)")
        if res["real_gain"] > 0 and not (0.67 < res["inj_gain"] / res["real_gain"] < 1.5):
            print("  WARNING: the injected flux differs from the real flux by more than 50%: the flux scale (zero point) is off.")
        if abs(res["w_inj"] - res["w_real"]) > 0.15:
            print("  WARNING: the injected source is not as wide as the real one: the PSF model is off.")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--snr-min", type=float, default=SNR_MIN)
    ap.add_argument("--png", default="inject_psf.png")
    a = ap.parse_args()
    man = pd.read_csv(a.manifest)
    stamps = load_stamps(man)
    print(f"{len(stamps)} alerts")
    model = build_model(stamps, a.snr_min)
    validate(stamps, model)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for b in sorted(model.psf):
        p = model.psf[b]
        rr = np.linspace(0, 12, 200)
        axes[0].semilogy(rr, (1 + rr ** 2 / p["alpha"] ** 2) ** (-p["beta"]), label=f"{b} FWHM {moffat_fwhm(p['alpha'], p['beta']):.1f} px")
    axes[0].set_xlabel("radius (px)"); axes[0].set_ylabel("relative flux"); axes[0].legend(fontsize=7); axes[0].set_title("Moffat PSF", fontsize=9)
    for b in sorted(model.psf):
        x = [(r["rec"]["diff_mag"], model.zp[b]) for r in model.diag["rows"] if r["rec"]["band"] == b]
        axes[1].hist([r["rec"]["diff_mag"] for r in model.diag["rows"] if r["rec"]["band"] == b], bins=15, alpha=0.5, label=b)
    axes[1].set_xlabel("diff_mag of the real alerts"); axes[1].legend(fontsize=7)
    axes[2].hist(model.width_ratio, bins=15); axes[2].set_xlabel("flare width / median width"); axes[2].set_title("width spread used", fontsize=9)
    fig.tight_layout(); fig.savefig(a.png, dpi=120)
    print(f"wrote {a.png}")


if __name__ == "__main__":
    main()