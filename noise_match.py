#!/usr/bin/env python3
"""
Noise matching for ALeRCE stamps: give science and template stamps the SAME noise level and the SAME noise
power spectrum WITHOUT changing the light of the sources, so that a classifier cannot separate them from the
background texture and the nucleus keeps the same brightness scale in both.

Why: science and template stamps differ in noise level and in how correlated neighbouring pixels are
(the template is a resampled deep coadd).  shortcut_check.py shows that this alone separates them perfectly.

Method (match_noise): ADD noise, never filter.
  0. (degrade, on by default) DEPTH: in raw flux units, add white Gaussian noise to the less noisy stamp of each
     science/template pair until both have the same background sigma.  Otherwise the deeper template shows faint
     background sources that the science image hides, and per-stamp normalization makes them look brighter.
  1. Normalize each stamp by its own background (median, robust sigma; centre and bright pixels left out) and
     measure the radially averaged noise power spectrum p_type(k), median over all stamps of that type.
  2. p_max(k) = max(p_sci(k), p_tmp(k)).  Add to every stamp of a type Gaussian noise with spectrum
     p_max(k) - p_type(k) (never negative), scaled by that stamp's own sigma.  Both types now have the same
     noise spectrum, in expectation, and the source light passes through unchanged (transfer function 1).
  3. Optional common Gaussian low-pass (smooth > 0, same for both types), then re-normalize.

The older whitening filter (G(k)/sqrt(P_type(k)), removed in this version) matched the noise but scaled the
light of the nucleus differently in the two types: in a synthetic test with NO flare the central flux then
separated science from template with AUC 0.33 (0.5 = identical), and on the real stamps it flipped the
width of the central source from slightly sharper to slightly broader.  Do not reintroduce a per-type filter.

What it costs: the stamps end up noisier than either original, so the faintest sources are harder to see.
What it does NOT fix: differences in sharpness (seeing) between the science image and the coadd, i.e. the
shape of the nucleus itself.  shortcut_check.py reports the width of the central source for both types.

Use:   from noise_match import match_noise;  sci_m, tmp_m = match_noise(sci_list, tmp_list)
"""
import numpy as np

N_BINS = 8


def background_mask(img, mask_half=12):
    img = np.asarray(img, dtype=float)
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2
    keep = np.isfinite(img)
    keep[max(cy - mask_half, 0):cy + mask_half + 1, max(cx - mask_half, 0):cx + mask_half + 1] = False
    return keep


def normalize(img, mask_half=12, clip=4.0):
    """Returns (x, keep): x = (img - median) / robust sigma, NaN -> 0; keep = background pixels used."""
    img = np.asarray(img, dtype=float)
    keep = background_mask(img, mask_half)
    bg = img[keep]
    if bg.size < 100:
        return None, None
    med = np.median(bg)
    sigma = 1.4826 * np.median(np.abs(bg - med))
    if not np.isfinite(sigma) or sigma <= 0:
        return None, None
    x = np.where(np.isfinite(img), (img - med) / sigma, 0.0)
    keep = keep & (np.abs(x) <= clip)                             # leave stars out of the background
    return x, keep


def _kgrid(shape):
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.hypot(fx, fy)                                        # cycles per pixel, 0 ... 0.707


def radial_psd(x, keep, n_bins=N_BINS, max_lag=24):
    """Radially averaged noise power spectrum of the background, from the MASKED AUTOCORRELATION (pairs of
    background pixels only, corrected for the number of pairs at each lag), so the hole left by the masked
    centre does not leak power between frequencies.  White unit-variance noise gives about 1 in every bin."""
    x = np.where(keep, np.asarray(x, float), 0.0)
    m = keep.astype(float)
    if m.sum() < 100:
        return np.full(n_bins, np.nan)
    ny, nx = x.shape
    s = (2 * ny, 2 * nx)
    num = np.fft.ifft2(np.abs(np.fft.fft2(x, s)) ** 2).real
    den = np.fft.ifft2(np.abs(np.fft.fft2(m, s)) ** 2).real
    c = np.where(den > 0.2 * den[0, 0], num / np.clip(den, 1e-9, None), 0.0)
    ly = np.fft.fftfreq(s[0], 1.0 / s[0])[:, None]
    lx = np.fft.fftfreq(s[1], 1.0 / s[1])[None, :]
    r = np.hypot(ly, lx)
    c = c * np.where(r < max_lag, 0.5 * (1.0 + np.cos(np.pi * np.clip(r, 0, max_lag) / max_lag)), 0.0)
    f = np.fft.fft2(c).real
    k = _kgrid(s)
    edges = np.linspace(0.0, 0.5 * np.sqrt(2), n_bins + 1)
    out = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sel = (k > 0) & (k >= edges[i]) & (k < edges[i + 1] if i < n_bins - 1 else k <= edges[i + 1])
        if sel.any():
            out[i] = max(float(f[sel].mean()), 1e-3)
    return out


def bin_centers(n_bins=N_BINS):
    edges = np.linspace(0.0, 0.5 * np.sqrt(2), n_bins + 1)
    return 0.5 * (edges[:-1] + edges[1:])


def central_width(x, half=4):
    """Flux-weighted rms radius (pixels) of the positive light in the central (2*half+1)^2 box:
    a simple measure of how sharp the central source is."""
    ny, nx = x.shape
    cy, cx = ny // 2, nx // 2
    sub = np.clip(x[cy - half:cy + half + 1, cx - half:cx + half + 1], 0, None)
    if sub.sum() <= 0:
        return np.nan
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    return float(np.sqrt((sub * (xx ** 2 + yy ** 2)).sum() / sub.sum()))


def class_psd(images, mask_half=12):
    psds = []
    for im in images:
        x, keep = normalize(im, mask_half)
        if x is not None:
            psds.append(radial_psd(x, keep))
    return np.nanmedian(np.array(psds), axis=0)


def robust_sigma(img, mask_half=12):
    keep = background_mask(img, mask_half)
    bg = np.asarray(img, float)[keep]
    if bg.size < 100:
        return np.nan
    return float(1.4826 * np.median(np.abs(bg - np.median(bg))))


def degrade_pairs(sci_images, tmp_images, mask_half=12, seed=0, tol=0.01, max_iter=8):
    """Add white noise (raw units) to the less noisy stamp of each science/template pair until both have the same
    robust background sigma (within tol, relative).  Iterated because the robust sigma of a background that holds
    faint sources does not add in quadrature.  Returns new lists; the inputs are not changed."""
    rng = np.random.default_rng(seed)
    out_s, out_t = [], []
    for s, t in zip(sci_images, tmp_images):
        s, t = np.array(s, dtype=float), np.array(t, dtype=float)
        for _ in range(max_iter):
            ss, st = robust_sigma(s, mask_half), robust_sigma(t, mask_half)
            if not (np.isfinite(ss) and np.isfinite(st)) or abs(ss / st - 1.0) < tol:
                break
            if st < ss:
                t = t + rng.normal(0.0, np.sqrt(0.8 * (ss ** 2 - st ** 2)), t.shape)
            else:
                s = s + rng.normal(0.0, np.sqrt(0.8 * (st ** 2 - ss ** 2)), s.shape)
        out_s.append(s)
        out_t.append(t)
    return out_s, out_t


def _colored_noise(shape, q, rng):
    """Gaussian noise with radial power spectrum q (same convention as radial_psd: white unit noise has q = 1)."""
    k = _kgrid(shape)
    amp = np.sqrt(np.clip(np.interp(k, bin_centers(len(q)), q), 0.0, None))
    amp[0, 0] = 0.0                                                 # no change of the mean level
    return np.fft.ifft2(np.fft.fft2(rng.normal(0.0, 1.0, shape)) * amp).real


def match_noise(sci_images, tmp_images, smooth=0.0, mask_half=12, degrade=True, seed=0, n_iter=3, return_scale=False):
    """Return (science_matched, template_matched) lists of arrays with the same depth, noise level and noise
    spectrum, with the source light unchanged.  Each output is normalized (median 0, background sigma 1).
    The two lists must be paired (stamp i of each comes from the same alert).  The noise spectra are
    re-measured and topped up n_iter times, because one pass leaves a small residual."""
    if degrade:
        sci_images, tmp_images = degrade_pairs(sci_images, tmp_images, mask_half, seed)
    sci = [np.where(np.isfinite(i), np.asarray(i, float), np.nanmedian(i)) for i in sci_images]
    tmp = [np.where(np.isfinite(i), np.asarray(i, float), np.nanmedian(i)) for i in tmp_images]
    rng = np.random.default_rng(seed + 1)

    def top_up(imgs, p, p_max):
        out = []
        for img in imgs:
            sigma = robust_sigma(img, mask_half)
            out.append(img if not np.isfinite(sigma) or sigma <= 0 else
                       img + sigma * _colored_noise(img.shape, np.clip(p_max - p, 0.0, None), rng))
        return out

    for _ in range(n_iter):
        p_sci, p_tmp = class_psd(sci, mask_half), class_psd(tmp, mask_half)
        p_max = np.fmax(p_sci, p_tmp)
        sci, tmp = top_up(sci, p_sci, p_max), top_up(tmp, p_tmp, p_max)

    scales_s, scales_t = [], []

    def finish(img, scales):
        y = img
        if smooth > 0:
            k = _kgrid(y.shape)
            y = np.fft.ifft2(np.fft.fft2(y) * np.exp(-2.0 * np.pi ** 2 * smooth ** 2 * k ** 2)).real
        bg = y[background_mask(y, mask_half)]
        if bg.size < 100:
            scales.append(np.nan)
            return None
        sig = 1.4826 * np.median(np.abs(bg - np.median(bg)))
        scales.append(float(sig) if sig > 0 else 1.0)           # raw-units sigma that the stamp was divided by
        return (y - np.median(bg)) / (sig if sig > 0 else 1.0)
    out_s = [finish(i, scales_s) for i in sci]
    out_t = [finish(i, scales_t) for i in tmp]
    if return_scale:
        return out_s, out_t, np.array(scales_s), np.array(scales_t)
    return out_s, out_t