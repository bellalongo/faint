#!/usr/bin/env python3
"""
Shortcut check for the ALeRCE stamps: can SCIENCE be told apart from TEMPLATE using only the BACKGROUND
noise, without looking at the nucleus?

If yes, a CNN trained on "science (flare) vs template (no flare)" can score well by learning the noise
texture of the two image types, not the flare, and its accuracy says nothing about detecting accreting
sources.  This script measures that, and (with --match) whether noise_match.py removes it.

What it does
  * For every stamp file written by alerce_stamps.py, masks the central box (default 25 x 25 px, where the
    nucleus and flare are) and measures the background of the SCI and TEMP extensions:
        sigma      robust noise level (1.4826 * MAD)
        median     background level
        autocorr   lag-1 pixel autocorrelation of the normalized background (correlated noise)
        skew       skewness of the normalized background
        nan_frac   fraction of non-finite pixels in the whole stamp
        psd0..7    log radially averaged noise power spectrum of the normalized background (8 bins)
  * Single-feature AUC for SCI vs TEMP (0.5 = identical, 1.0 = perfectly separable).
  * Logistic regression on those features with cross-validation GROUPED BY TARGET (all stamps of one host
    stay on the same side of the split), for
        raw features         (what a CNN sees if you do not normalize)
        normalized features  (median and sigma removed: autocorr, skew, nan_frac, psd bins)
  * With --match: applies noise_match.match_noise (adds noise until both types have the same depth and noise spectrum; the source light is not filtered) to the stamps first and
    repeats the test on the matched stamps.
  * Reports the width of the central source (flux-weighted rms radius, 9 x 9 box) for both types.  AUC above 0.5
    means the template core is wider.  A flare in the science stamp makes its core narrower, so a high AUC is
    expected when flares are present and is not a shortcut by itself.  A TEMPLATE core that is sharper than the
    science core (AUC below about 0.35) is the opposite of the flare effect and points to a seeing or depth
    difference, which noise matching does not fix.
  * Writes shortcut_check.png (noise level of science vs template per stamp).

Reading the result
  AUC near 0.5      the background does not give the class away.
  AUC above ~0.65   the background alone separates the classes.
  A passed check is necessary, not sufficient: a CNN can use cues these few features do not capture.

    pip install scikit-learn matplotlib scipy
    python shortcut_check.py data/alerce_stamps/manifest.csv --match
"""
import argparse
import sys

import numpy as np
import pandas as pd

import noise_match as nm

PSD_COLS = [f"psd{i}" for i in range(nm.N_BINS)]
FEATURES_NORM = ["autocorr", "skew", "nan_frac"] + PSD_COLS
FEATURES_RAW = ["log_sigma", "median"] + FEATURES_NORM


def stamp_features(img, mask_half=12, clip=4.0):
    img = np.asarray(img, dtype=float)
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2
    finite = np.isfinite(img)
    keep = finite.copy()
    keep[max(cy - mask_half, 0):cy + mask_half + 1, max(cx - mask_half, 0):cx + mask_half + 1] = False
    bg = img[keep]
    if bg.size < 100:
        return None
    med = float(np.median(bg))
    sigma = float(1.4826 * np.median(np.abs(bg - med)))
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    x = np.where(keep, (img - med) / sigma, np.nan)
    x[np.abs(x) > clip] = np.nan                                  # drop stars and other bright pixels
    vals = x[np.isfinite(x)]
    pairs = []
    for a, b in ((x[:, :-1], x[:, 1:]), (x[:-1, :], x[1:, :])):   # horizontal and vertical neighbours
        ok = np.isfinite(a) & np.isfinite(b)
        pairs.append(np.column_stack([a[ok], b[ok]]))
    p = np.vstack(pairs)
    ac = float(np.corrcoef(p[:, 0], p[:, 1])[0, 1]) if len(p) > 50 else np.nan
    out = dict(log_sigma=np.log10(sigma), median=med, autocorr=ac,
               skew=float(np.mean(vals ** 3)), nan_frac=float(1.0 - finite.mean()))
    xn, kp = nm.normalize(img, mask_half)
    if xn is not None:
        psd = nm.radial_psd(xn, kp)
        for i, v in enumerate(psd):
            out[f"psd{i}"] = float(np.log10(v)) if np.isfinite(v) and v > 0 else np.nan
        out["central_width"] = nm.central_width(xn)
    return out


def auc_score(score, label):
    """Rank-based AUC; label 1 = template."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = int(label.sum()), int((1 - label).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def grouped_cv_auc(table, features, n_splits=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t = table.dropna(subset=features)
    groups = t["name"].to_numpy()
    k = min(n_splits, len(set(groups)))
    if k < 2:
        return np.nan
    X, y = t[features].to_numpy(float), t["is_template"].to_numpy(int)
    oof = np.zeros(len(t))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return auc_score(oof, y)


def load_arrays(man):
    from astropy.io import fits
    recs = []
    for _, m in man.iterrows():
        try:
            with fits.open(m["file"]) as h:
                recs.append(dict(name=m["name"], file=m["file"], band=m.get("filtercode", ""),
                                 sci=np.array(h["SCI"].data, dtype=float), tmp=np.array(h["TEMP"].data, dtype=float)))
        except Exception as exc:
            print(f"skipped {m['file']}: {exc}", file=sys.stderr)
    return recs


def build_table(recs, mask_half=12, match=False, smooth=0.0, degrade=True):
    sci = [r["sci"] for r in recs]
    tmp = [r["tmp"] for r in recs]
    if match:
        sci_m, tmp_m = nm.match_noise(sci, tmp, smooth, mask_half, degrade)
    else:
        sci_m, tmp_m = sci, tmp
    rows = []
    for r, s, t, s0, t0 in zip(recs, sci_m, tmp_m, sci, tmp):
        for img, orig, tmpl in ((s, s0, 0), (t, t0, 1)):
            if img is None:
                continue
            f = stamp_features(img, mask_half)
            if f is not None:
                f["nan_frac"] = float(1.0 - np.isfinite(orig).mean())   # NaN pattern comes from the original stamp
                rows.append(dict(name=r["name"], file=r["file"], band=r["band"], is_template=tmpl, **f))
    return pd.DataFrame(rows)


def run(man, out_png=None, mask_half=12, match=False, smooth=0.0, degrade=True, verbose=True):
    recs = load_arrays(man)
    t = build_table(recs, mask_half)
    if t.empty or t["is_template"].nunique() < 2:
        raise SystemExit("no usable stamps")
    res = {"n_stamps": int(t["file"].nunique()), "n_targets": int(t["name"].nunique())}
    res["single"] = {f: auc_score(t[f], t["is_template"]) for f in ["log_sigma", "median", "autocorr", "skew", "nan_frac"]}
    res["auc_raw"] = grouped_cv_auc(t, FEATURES_RAW)
    res["auc_norm"] = grouped_cv_auc(t, FEATURES_NORM)
    cw = t.groupby("is_template")["central_width"].median()
    res["central_width"] = (float(cw.get(0, np.nan)), float(cw.get(1, np.nan)))
    res["auc_central_width"] = auc_score(t["central_width"], t["is_template"])
    if match:
        tm = build_table(recs, mask_half, match=True, smooth=smooth, degrade=degrade)
        res["auc_matched"] = grouped_cv_auc(tm, FEATURES_NORM)
        res["single_matched"] = {f: auc_score(tm[f], tm["is_template"]) for f in FEATURES_NORM}
        cwm = tm.groupby("is_template")["central_width"].median()
        res["central_width_matched"] = (float(cwm.get(0, np.nan)), float(cwm.get(1, np.nan)))
        res["auc_central_width_matched"] = auc_score(tm["central_width"], tm["is_template"])
    if verbose:
        print(f"{res['n_stamps']} stamps from {res['n_targets']} targets; central {2 * mask_half + 1}x{2 * mask_half + 1} px masked\n")
        print("Single-feature AUC, science vs template (0.5 = no difference; below 0.5 means template is lower):")
        for f, v in res["single"].items():
            print(f"  {f:10s} {v:.2f}")
        print("\nLogistic regression on background features, cross-validated by target:")
        print(f"  raw features                      AUC = {res['auc_raw']:.2f}")
        print(f"  normalized features               AUC = {res['auc_norm']:.2f}   (median and sigma removed; psd bins included)")
        if match:
            print(f"  after depth + noise matching (smooth={smooth:g} px{'' if degrade else ', no depth matching'})  AUC = {res['auc_matched']:.2f}")
            worst = sorted(res["single_matched"].items(), key=lambda kv: -abs(kv[1] - 0.5))[:3]
            print("    strongest single features after matching: " + ", ".join(f"{k} {v:.2f}" for k, v in worst))
        print(f"\nWidth of the central source (rms radius, px), median science / template: "
              f"{res['central_width'][0]:.2f} / {res['central_width'][1]:.2f}   AUC = {res['auc_central_width']:.2f}")
        if match:
            print(f"  after noise matching: {res['central_width_matched'][0]:.2f} / {res['central_width_matched'][1]:.2f}"
                  f"   AUC = {res['auc_central_width_matched']:.2f}")
        print()
        bad = lambda v: v > 0.65
        if not bad(res["auc_norm"]):
            print("VERDICT: the background does not separate the classes (with this many stamps).")
        elif match and not bad(res["auc_matched"]):
            print("VERDICT: noise matching removes the background shortcut (AUC back near 0.5).")
        elif match:
            print("VERDICT: the background still separates the classes after noise matching: do not use template stamps as a class.")
        else:
            print("VERDICT: the background separates the classes. Re-run with --match to test noise matching.")
        w_auc = res["auc_central_width_matched"] if match else res["auc_central_width"]
        if w_auc < 0.35:
            print("NOTE:    the TEMPLATE core is sharper than the science core. A flare makes the science core sharper, so\n"
                  "         this is the opposite direction: probably a seeing or depth difference, i.e. a second shortcut\n"
                  "         that noise matching does not remove.")
        elif w_auc > 0.65:
            print("NOTE:    the science core is narrower than the template core (AUC above 0.5 = template wider). That is the\n"
                  "         direction a real flare produces (a point source on an extended host; synthetic test: no flare 0.51,\n"
                  "         faint flares 0.63, brighter flares 0.87), so it is expected here and is not by itself a shortcut.\n"
                  "         Decide with the blanked-centre control in train_cnn.py, which must stay near chance.")
    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = t.pivot_table(index="file", columns="is_template", values="log_sigma")
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.scatter(p[0], p[1], s=12, alpha=0.7)
        lo, hi = np.nanmin(p.to_numpy()), np.nanmax(p.to_numpy())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel("log10 noise sigma, science stamp")
        ax.set_ylabel("log10 noise sigma, template stamp")
        ax.set_title("points below the line: template is less noisy", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_png, dpi=120)
        plt.close(fig)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--mask-half", type=int, default=12, help="half-width of the masked central box in pixels")
    ap.add_argument("--match", action="store_true", help="also test after noise matching (noise_match.py)")
    ap.add_argument("--smooth", type=float, default=0.0, help="optional common Gaussian low-pass width in pixels for --match (default 0: none)")
    ap.add_argument("--no-degrade", action="store_true", help="with --match: skip the depth matching step")
    ap.add_argument("--png", default="shortcut_check.png")
    a = ap.parse_args()
    man = pd.read_csv(a.manifest)
    if "file" not in man.columns or "name" not in man.columns:
        sys.exit("manifest needs columns 'name' and 'file' (use the manifest written by alerce_stamps.py)")
    run(man, a.png, a.mask_half, a.match, a.smooth, not a.no_degrade)
    print(f"\nwrote {a.png}")


if __name__ == "__main__":
    main()