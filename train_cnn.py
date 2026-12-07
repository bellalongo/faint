#!/usr/bin/env python3
"""
Practice CNN on ALeRCE stamps: is there a flare in this image?

Data   one FITS per alert (alerce_stamps.py).  Every alert gives TWO images of the same host:
         science stamp  (the epoch with the alert: host + flare)      label 1
         template stamp (the deep reference: host without the flare)  label 0
       Before training, noise_match.match_noise gives both types the same depth, noise level and noise
       spectrum, so the background cannot give the class away (shortcut_check.py --match checks that).

Split  by TARGET (host), never by image: 5-fold GroupKFold.  Both stamps of one alert, and all alerts of one
       host, are always on the same side of the split.  Every number below comes from held-out hosts.

Model  the same CNN as the class notebooks (lec13 galaxy_cnn, lec14 galaxy_classifier): `features` = three blocks of
       (3x3 conv, ReLU, 2x2 max-pool) with 16, 32, 64 channels, global average pool, then a `head` of
       Dropout + one Linear(64, 1) (about 23,500 parameters).  Only two things differ from the notebooks: the input
       has 2 channels (asinh of the matched stamp in units of background sigma, plus a constant band channel) and
       the output is a LOGIT trained with binary cross-entropy (lec14: "output logits"), because the task is binary.
       Training is the notebooks' `fit`: Adam (lr 1e-3), minibatches of 64, `augment` (random 90-degree rotation and
       left-right flip per minibatch), per-channel whitening with the training set's mean and std, and early stopping
       on a validation loss with the best weights kept.  Split: 5 outer folds by host (the test hosts), and inside
       every fold a validation set of hosts (20%) used only for early stopping, so nothing is tuned on the test hosts.

Control  (--control, on by default) the same CNN is trained again on stamps whose central box is blanked.
       If the control also scores well, the CNN is using something other than the nucleus (a leftover
       background difference) and the result is not about detecting flares.  Chance for the control is AUC 0.5.

Baseline  mean flux in the central 5x5 pixels of the matched stamp (no learning).  A CNN that does not beat
       this has learned nothing beyond "the middle is brighter".

Reported  held-out AUC (pooled, per fold, bootstrap 68% interval over hosts), paired AUC (how often the
       science stamp scores higher than the template stamp of the same alert), and recall of the flare
       vs the measured difference magnitude (diff_mag) and vs the flare's aperture S/N in the difference stamp, at a
       fixed 10% false-positive rate on templates, plus the rank correlation of the score with that S/N.  If the CNN
       really sees the flare, recall must rise with S/N; a flat curve means it may be using something else.

    pip install torch scikit-learn matplotlib scipy
    python train_cnn.py data/alerce_stamps/manifest.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd

import noise_match as nm
import shortcut_check as sc

CENTRE_BOX = 5            # half-width 2: central 5x5 for the aperture baseline


# --------------------------------------------------------------------------------------------- data
def build_dataset(man, smooth=0.0, degrade=True, mask_half=12):
    """Matched, normalized stamps: arrays X (N,H,W), y (1 science, 0 template), groups, band, diff_mag, pair."""
    recs = sc.load_arrays(man)
    info = man.drop_duplicates("file").set_index("file")
    keep = [r for r in recs if r["sci"].shape == r["tmp"].shape]
    if len(keep) < len(recs):
        print(f"skipped {len(recs) - len(keep)} stamps whose science and template shapes differ", file=sys.stderr)
    shapes = pd.Series([r["sci"].shape for r in keep]).value_counts()
    shape = shapes.index[0]
    keep = [r for r in keep if r["sci"].shape == shape]
    sci_m, tmp_m = nm.match_noise([r["sci"] for r in keep], [r["tmp"] for r in keep], smooth, mask_half, degrade)
    X, y, g, b, dm, pair, files = [], [], [], [], [], [], []
    for i, (r, s, t) in enumerate(zip(keep, sci_m, tmp_m)):
        if s is None or t is None:
            continue
        row = info.loc[r["file"]]
        band = 1.0 if str(r["band"]) in ("zr", "r", "2") else 0.0
        dmag = float(row["diff_mag"]) if "diff_mag" in info.columns else np.nan
        for img, lab in ((s, 1), (t, 0)):
            X.append(np.nan_to_num(img, nan=0.0))
            y.append(lab); g.append(r["name"]); b.append(band); dm.append(dmag); pair.append(i); files.append(r["file"])
    snr, contrast = flare_metrics(files)
    return dict(X=np.array(X, dtype=np.float32), y=np.array(y), group=np.array(g), band=np.array(b, dtype=np.float32),
                diff_mag=np.array(dm, dtype=float), pair=np.array(pair), file=np.array(files),
                snr=np.array([snr[f] for f in files], dtype=float), contrast=np.array([contrast[f] for f in files], dtype=float))


def flare_metrics(files, half=2):
    """Per alert, measured from the DIFF and TEMP stamps (never fed to the CNN): the flare's aperture S/N in the
    difference image, and its flux relative to the host core in the template (central (2*half+1)^2 box, each
    stamp background-subtracted with the median and the robust sigma of its outer region)."""
    from astropy.io import fits

    def aper(img):
        img = np.asarray(img, float)
        ny, nx = img.shape
        cy, cx = ny // 2, nx // 2
        bg = img[np.isfinite(img)]
        keep = np.isfinite(img)
        keep[max(cy - 12, 0):cy + 13, max(cx - 12, 0):cx + 13] = False
        b = img[keep]
        med = np.median(b)
        sig = 1.4826 * np.median(np.abs(b - med))
        box = img[cy - half:cy + half + 1, cx - half:cx + half + 1] - med
        return float(np.nansum(box)), float(sig * np.sqrt(box.size))
    snr, contrast = {}, {}
    for f in sorted(set(files)):
        try:
            with fits.open(f) as h:
                fd, nd = aper(h["DIFF"].data)
                ft, _ = aper(h["TEMP"].data)
            snr[f] = fd / nd if nd > 0 else np.nan
            contrast[f] = fd / ft if ft > 0 else np.nan
        except Exception:
            snr[f] = contrast[f] = np.nan
    return snr, contrast


def to_input(X, band, blank_half=None, ref=None):
    """asinh of the sigma-normalized stamp; optional blanked centre; plus a constant band channel.
    With `ref` (the unmodified template in the same flux units) the input has 3 channels: stamp, template, band."""
    x = np.arcsinh(X).astype(np.float32)
    if blank_half is not None:
        h, w = x.shape[1:]
        cy, cx = h // 2, w // 2
        x[:, cy - blank_half:cy + blank_half + 1, cx - blank_half:cx + blank_half + 1] = 0.0
    ch = np.broadcast_to(band[:, None, None], x.shape).astype(np.float32)
    if ref is not None:
        return np.stack([x, np.arcsinh(ref).astype(np.float32), ch], axis=1)
    return np.stack([x, ch], axis=1)


# --------------------------------------------------------------------------------------------- model
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def make_net(p_drop=0.0, in_ch=2):
    """Same layout as GalaxyCNN in the class notebooks (features + head); 2 input channels (3 with the template
    channel), logit output."""
    torch, nn, F = _torch()

    class StampCNN(nn.Module):
        def __init__(self, p_drop=0.0):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # 63 -> 31
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 31 -> 15
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten())                           # global average pool
            self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(64, 1))

        def forward(self, x):
            return self.head(self.features(x)).squeeze(1)                        # logit (use sigmoid for p)

    return StampCNN(p_drop)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def augment(x):
    """Random rotation by 0/90/180/270 degrees and random left-right flip, per minibatch (as in lec13)."""
    torch, _, _ = _torch()
    x = torch.rot90(x, int(np.random.randint(4)), dims=(2, 3))
    return torch.flip(x, dims=(3,)) if np.random.rand() < 0.5 else x


def fit(model, X, Y, i_tr, i_va, epochs=150, lr=1e-3, weight_decay=0.0, aug=True, patience=15, batch=64, seed=1):
    """Train `model` on X[i_tr] (Adam + minibatches + early stopping on the validation loss over X[i_va]);
    leaves the best weights loaded.  Same structure as `fit` in the lec13 notebook, with binary cross-entropy."""
    import copy
    torch, _, F = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_loss, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(i_tr))
        train_loss = 0.0
        for k in range(0, len(i_tr), batch):
            j = i_tr[order[k:k + batch].numpy()]
            if len(j) < 2:
                continue
            xb = augment(X[j]) if aug else X[j]
            loss = F.binary_cross_entropy_with_logits(model(xb), Y[j])
            opt.zero_grad(); loss.backward(); opt.step()
            train_loss += loss.item() * len(j)
        model.eval()
        with torch.no_grad():
            val_loss = F.binary_cross_entropy_with_logits(model(X[i_va]), Y[i_va]).item()
        history.append((train_loss / len(i_tr), val_loss))
        if val_loss < best_loss:                                    # early stopping on the validation loss
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return np.array(history), best_epoch


def train_predict(Xtr, ytr, gtr, Xte, epochs=150, seed=0, patience=15, val_frac=0.2, p_drop=0.0):
    """One CNN for one fold: split the training hosts into train / validation (by host), whiten each channel with
    the training set's mean and std (as in the notebooks), `fit`, and return the logits of Xte."""
    torch, _, _ = _torch()
    rng = np.random.default_rng(seed)
    hosts = np.array(sorted(set(gtr)))
    val_hosts = set(rng.choice(hosts, max(1, int(round(val_frac * len(hosts)))), replace=False))
    is_va = np.array([g in val_hosts for g in gtr])
    X = torch.from_numpy(Xtr)
    Y = torch.from_numpy(ytr.astype(np.float32))
    i_tr, i_va = np.flatnonzero(~is_va), np.flatnonzero(is_va)
    mu = X[i_tr].mean(dim=(0, 2, 3), keepdim=True)
    sd = X[i_tr].std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)       # a constant band channel has std 0
    Xn = (X - mu) / sd
    torch.manual_seed(seed)
    model = make_net(p_drop, in_ch=Xtr.shape[1])
    hist, best = fit(model, Xn, Y, i_tr, i_va, epochs=epochs, patience=patience, seed=seed + 1)
    model.eval()
    with torch.no_grad():
        return model(((torch.from_numpy(Xte) - mu) / sd)).numpy()


def cross_validate(inp, y, groups, folds=5, epochs=150, seeds=1, patience=15):
    from sklearn.model_selection import GroupKFold
    k = min(folds, len(set(groups)))
    oof = np.zeros(len(y))
    fold_id = np.zeros(len(y), int)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=k).split(inp, y, groups)):
        s = np.mean([train_predict(inp[tr], y[tr], groups[tr], inp[te], epochs, seed=1000 * sd + f, patience=patience)
                     for sd in range(seeds)], axis=0)
        oof[te], fold_id[te] = s, f
    return oof, fold_id


# --------------------------------------------------------------------------------------------- metrics
def paired_auc(score, y, pair):
    s = pd.DataFrame(dict(score=score, y=y, pair=pair)).pivot(index="pair", columns="y", values="score").dropna()
    d = s[1] - s[0]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def boot_interval(score, y, groups, n=300, seed=0):
    rng = np.random.default_rng(seed)
    names = np.array(sorted(set(groups)))
    idx = {nm_: np.where(groups == nm_)[0] for nm_ in names}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[a] for a in rng.choice(names, len(names))])
        a = sc.auc_score(score[pick], y[pick])
        if np.isfinite(a):
            vals.append(a)
    return tuple(np.percentile(vals, [16, 84])) if vals else (np.nan, np.nan)


def science_auc(score, y):
    """AUC with label 1 = science (sc.auc_score expects label 1 = the high class)."""
    return sc.auc_score(score, y)


def recall_table(score, y, diff_mag, fpr=0.10, bins=4):
    """Recall of the science stamps in quantile bins of `diff_mag` (any per-alert quantity) at a fixed false-positive rate."""
    thr = np.quantile(score[y == 0], 1 - fpr)
    m = (y == 1) & np.isfinite(diff_mag)
    if m.sum() < bins * 3:
        return thr, pd.DataFrame()
    cut = pd.qcut(pd.Series(diff_mag[m]), bins, duplicates="drop")
    df = pd.DataFrame(dict(bin=cut.to_numpy(), hit=score[m] > thr, mag=diff_mag[m]))
    out = df.groupby("bin", observed=True).agg(n=("hit", "size"), recall=("hit", "mean"), mag=("mag", "median")).reset_index()
    out["err"] = np.sqrt(out["recall"] * (1 - out["recall"]) / out["n"])
    return thr, out


# --------------------------------------------------------------------------------------------- main
def run(man, smooth=0.0, degrade=True, mask_half=12, folds=5, epochs=150, seeds=1, control=True,
        blank_half=12, out_png=None, verbose=True, patience=15):
    d = build_dataset(man, smooth, degrade, mask_half)
    y, groups = d["y"], d["group"]
    n_pairs, n_targets = len(y) // 2, len(set(groups))
    if verbose:
        print(f"{n_pairs} alerts (science + template stamp each) from {n_targets} hosts; "
              f"{min(folds, n_targets)}-fold split by host, up to {epochs} epochs (early stopping, patience {patience}), {seeds} seed(s)\n")
    res = {"n_pairs": n_pairs, "n_targets": n_targets}

    c = CENTRE_BOX // 2
    h, w = d["X"].shape[1:]
    flux = d["X"][:, h // 2 - c:h // 2 + c + 1, w // 2 - c:w // 2 + c + 1].mean(axis=(1, 2))
    res["auc_aperture"] = science_auc(flux, y)

    runs = {"full stamps": to_input(d["X"], d["band"])}
    if control:
        runs[f"control (centre {2 * blank_half + 1}x{2 * blank_half + 1} blanked)"] = to_input(d["X"], d["band"], blank_half)
    res["runs"] = {}
    for label, inp in runs.items():
        oof, fold = cross_validate(inp, y, groups, folds, epochs, seeds, patience)
        r = dict(score=oof, fold=fold, auc=science_auc(oof, y), paired=paired_auc(oof, y, d["pair"]),
                 fold_auc=[science_auc(oof[fold == f], y[fold == f]) for f in sorted(set(fold))])
        r["interval"] = boot_interval(oof, y, groups)
        r["thr"], r["recall"] = recall_table(oof, y, d["diff_mag"])
        r["recall_snr"] = recall_table(oof, y, d["snr"])[1]
        sel = (y == 1) & np.isfinite(d["snr"])
        from scipy.stats import spearmanr
        r["rho_snr"] = float(spearmanr(oof[sel], d["snr"][sel])[0]) if sel.sum() > 5 else np.nan
        res["runs"][label] = r

    if verbose:
        print(f"Baseline, mean flux in the central {CENTRE_BOX}x{CENTRE_BOX} pixels (no learning):  AUC = {res['auc_aperture']:.2f}\n")
        for label, r in res["runs"].items():
            lo, hi = r["interval"]
            print(f"CNN, {label}")
            print(f"  held-out AUC {r['auc']:.2f}  (68% over hosts: {lo:.2f} to {hi:.2f});  per fold: "
                  + " ".join(f"{a:.2f}" for a in r["fold_auc"]))
            print(f"  paired AUC (science scores above its own template): {r['paired']:.2f}")
            if len(r["recall"]):
                print("  recall at 10% false positives on templates, by difference magnitude (brightest first):")
                for _, row in r["recall"].sort_values("mag").iterrows():
                    print(f"    diff_mag about {row['mag']:.2f}   n={int(row['n']):3d}   recall {row['recall']:.2f} +- {row['err']:.2f}")
            if len(r["recall_snr"]):
                print("  recall at 10% false positives, by the flare's S/N in the difference stamp (faintest first):")
                for _, row in r["recall_snr"].sort_values("mag").iterrows():
                    print(f"    S/N about {row['mag']:5.1f}   n={int(row['n']):3d}   recall {row['recall']:.2f} +- {row['err']:.2f}")
            print(f"  rank correlation between the CNN score and the flare S/N, science stamps: {r['rho_snr']:+.2f}")
            print()
        full = res["runs"]["full stamps"]
        ctrl = [v for k, v in res["runs"].items() if k.startswith("control")]
        if ctrl:
            c_auc = ctrl[0]["auc"]
            if c_auc > 0.65:
                print("CONTROL FAILED: the CNN scores well even with the centre blanked, so it is using a background\n"
                      "difference between science and template. Do not report the full-stamp number as flare detection.")
            elif full["auc"] > 0.65:
                print("Control ok (blanked-centre CNN is near chance) and the full-stamp CNN scores above chance:\n"
                      "it is using the central source. Report the full-stamp AUC together with the control.")
            else:
                print("Control ok, but the full-stamp CNN is also near chance: with this much data it has not learned the flare.")
        if full["auc"] <= res["auc_aperture"] + 0.02:
            print("NOTE: the CNN does not beat the simple central-flux baseline.")
        if ctrl and full["auc"] > 0.65 and not (full["rho_snr"] > 0.2):
            print("CAUTION: the CNN separates science from template but its score does not rise with the flare S/N.\n"
                  "         It may be responding to a core difference other than the flare (for example a seeing difference\n"
                  "         between the single epoch and the coadd). The blanked-centre control cannot rule that out.")
    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for ax, key, xl, inv in ((axes[0], "recall", "difference magnitude of the flare (brighter to the right)", True),
                                 (axes[1], "recall_snr", "flare S/N in the difference stamp (aperture)", False)):
            for label, r in res["runs"].items():
                if len(r[key]):
                    t = r[key].sort_values("mag")
                    ax.errorbar(t["mag"], t["recall"], yerr=t["err"], marker="o", capsize=2, label=label)
            ax.axhline(0.10, color="k", ls="--", lw=0.8)
            if inv:
                ax.invert_xaxis()
            ax.set_xlabel(xl)
            ax.set_ylabel("recall at 10% false positives")
            ax.set_ylim(0, 1.02)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
    res["data"] = d
    return res


# --------------------------------------------------------------------------------------------- injection mode
def _completeness_mag(mag, hit, level=0.5, width=0.5):
    """Magnitude where the recall falls through `level` (linear interpolation between bins of `width` mag)."""
    mag, hit = np.asarray(mag, float), np.asarray(hit, float)
    edges = np.arange(np.floor(mag.min()), np.ceil(mag.max()) + width, width)
    cen, rec = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mag >= lo) & (mag < hi)
        if m.sum() >= 8:
            cen.append(mag[m].mean())
            rec.append(hit[m].mean())
    for k in range(1, len(cen)):
        if rec[k - 1] >= level > rec[k]:
            return float(cen[k - 1] + (rec[k - 1] - level) / (rec[k - 1] - rec[k]) * (cen[k] - cen[k - 1]))
    return float("nan")


def run_inject(man, mag_lo=18.5, mag_hi=22.5, n_inject=1, folds=5, epochs=150, seeds=1, patience=15,
               mask_half=12, out_png=None, verbose=True, seed=0, template_channel=False, gain_jitter=0.0):
    """Train on  template (class 0)  vs  the same template + an injected point source (class 1); never on real
    science stamps.  Held-out hosts give (a) recall vs the injected magnitude (the detection-limit curve) and
    (b) the score of the REAL science stamps, which must follow the same recall-vs-S/N curve if the injected
    sources look like real flares.

    template_channel=True adds the UNMODIFIED (deep) template of each alert as a second image channel, in the same
    flux units as the noise-matched stamp (learned difference imaging).  Class 0 is then the degraded template + the
    template, class 1 the degraded template + a source + the template; the real science stamps get their own
    template.  The injected recall is then a bound for a perfectly registered, flux-matched, PSF-matched template;
    real alerts also differ from their template in seeing and flux scale, which the injections do not include.
    gain_jitter multiplies the template channel of every injected-class row by (1 + N(0, gain_jitter)), a model of an
    imperfect flux scale between the two images (the real science stamps are never jittered)."""
    import inject_psf as ip
    from sklearn.model_selection import GroupKFold
    from scipy.stats import spearmanr
    stamps = ip.load_stamps(man)
    model = ip.build_model(stamps, verbose=verbose)
    matched = nm.match_noise([r["sci"] for r in stamps], [r["tmp"] for r in stamps], mask_half=mask_half, return_scale=True)
    val = ip.validate(stamps, model, matched=matched, verbose=verbose)
    rng = np.random.default_rng(seed)
    draws = [rng.uniform(mag_lo, mag_hi, len(stamps)) for _ in range(n_inject)]      # injected magnitude of every alert
    injs = [ip.make_injected(stamps, model, draws[j], mask_half, seed=seed + 1 + j, matched=matched) for j in range(n_inject)]
    sci_m, tmp_m = matched[0], matched[1]
    ok = [i for i in range(len(stamps)) if sci_m[i] is not None and tmp_m[i] is not None
          and all(inj["tmp_inj"][i] is not None for inj in injs)]
    if len(ok) < 10:
        raise RuntimeError("too few usable alerts")
    X, kind, alert, mag, snr, band, R = [], [], [], [], [], [], []
    sig_t = matched[3]                      # the unmodified template in the flux units of the matched stamp (used as the
    ref_a = []                              # second CNN channel when template_channel is on, and always by the
    for i in ok:                            # stamp-minus-template baseline below)
        raw = np.asarray(stamps[i]["tmp"], float)
        med = np.nanmedian(raw[nm.background_mask(raw, mask_half)])
        ref_a.append(np.nan_to_num((raw - med) / sig_t[i], nan=0.0))
    ref_a = np.array(ref_a, dtype=np.float32)
    rj = np.random.default_rng(seed + 99)
    real_snr = np.array([ip.diff_stats(stamps[i]["diff"], mask_half)[2] for i in ok])
    real_mag = np.array([stamps[i]["diff_mag"] for i in ok])
    host = np.array([stamps[i]["name"] for i in ok])
    bnd = np.array([1.0 if stamps[i]["band"] in ("zr", "r", "2") else 0.0 for i in ok], dtype=np.float32)
    for a, i in enumerate(ok):
        for j in range(n_inject):
            X.append(np.nan_to_num(tmp_m[i], nan=0.0)); kind.append(0); alert.append(a); mag.append(np.nan); snr.append(np.nan); band.append(bnd[a])
            X.append(injs[j]["tmp_inj"][i].astype(np.float32)); kind.append(1); alert.append(a); mag.append(draws[j][i]); snr.append(injs[j]["snr"][i]); band.append(bnd[a])
            if template_channel:
                R.append(ref_a[a] * np.float32(1.0 + rj.normal(0.0, gain_jitter)))
                R.append(ref_a[a] * np.float32(1.0 + rj.normal(0.0, gain_jitter)))
        X.append(np.nan_to_num(sci_m[i], nan=0.0)); kind.append(2); alert.append(a); mag.append(real_mag[a]); snr.append(real_snr[a]); band.append(bnd[a])
        if template_channel:
            R.append(ref_a[a])
    X = np.array(X, dtype=np.float32)
    kind, alert, mag, snr, band = map(np.array, (kind, alert, mag, snr, band))
    inp = to_input(X, band.astype(np.float32), ref=np.array(R, dtype=np.float32) if template_channel else None)
    y = (kind >= 1).astype(int)
    score = np.zeros(len(kind))
    fold_of = np.zeros(len(kind), int)
    k = min(folds, len(set(host)))
    for f, (atr, ate) in enumerate(GroupKFold(n_splits=k).split(np.arange(len(ok)), groups=host)):
        tr = np.isin(alert, atr) & (kind <= 1)
        te = np.isin(alert, ate)
        s = np.mean([train_predict(inp[tr], y[tr], host[alert[tr]], inp[te], epochs, seed=1000 * sd + f, patience=patience)
                     for sd in range(seeds)], axis=0)
        score[te], fold_of[te] = s, f
    tm, ij, rl = kind == 0, kind == 1, kind == 2
    thr = np.quantile(score[tm], 0.90)
    auc_inj = sc.auc_score(np.r_[score[tm], score[ij]], np.r_[np.zeros(tm.sum()), np.ones(ij.sum())])
    auc_real = sc.auc_score(np.r_[score[tm], score[rl]], np.r_[np.zeros(tm.sum()), np.ones(rl.sum())])
    hit_inj, hit_real = score[ij] > thr, score[rl] > thr
    res = dict(auc_inj=auc_inj, auc_real=auc_real, thr=thr, validation=val, n_alerts=len(ok), n_hosts=len(set(host)),
               template_channel=template_channel, gain_jitter=gain_jitter)
    # recall vs injected magnitude, per band and overall
    mi, bi = mag[ij], band[ij]
    edges = np.arange(np.floor(mi.min() * 2) / 2, mi.max() + 0.5, 0.5)
    tab = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mi >= lo) & (mi < hi)
        if m.sum() >= 8:
            r_ = hit_inj[m].mean()
            tab.append(dict(lo=lo, hi=hi, mag=mi[m].mean(), n=int(m.sum()), recall=r_, err=np.sqrt(r_ * (1 - r_) / m.sum()),
                            g=hit_inj[m & (bi == 0)].mean() if (m & (bi == 0)).sum() >= 5 else np.nan,
                            r=hit_inj[m & (bi == 1)].mean() if (m & (bi == 1)).sum() >= 5 else np.nan))
    res["recall_mag"] = pd.DataFrame(tab)
    res["mag50"] = _completeness_mag(mi, hit_inj)
    res["mag50_g"] = _completeness_mag(mi[bi == 0], hit_inj[bi == 0]) if (bi == 0).sum() > 40 else np.nan
    res["mag50_r"] = _completeness_mag(mi[bi == 1], hit_inj[bi == 1]) if (bi == 1).sum() > 40 else np.nan
    # recall vs S/N: injected and real in the same S/N bins (bins from the real flares)
    sr = snr[rl]
    qs = np.unique(np.nanquantile(sr, np.linspace(0, 1, 5)))
    rows = []
    for lo, hi in zip(qs[:-1], qs[1:]):
        mr = (sr >= lo) & (sr <= hi)
        mj = (snr[ij] >= lo) & (snr[ij] <= hi)
        if mr.sum() >= 5:
            r1 = hit_real[mr].mean()
            r2 = hit_inj[mj].mean() if mj.sum() >= 5 else np.nan
            rows.append(dict(lo=lo, hi=hi, snr=float(np.median(sr[mr])), n_real=int(mr.sum()), real=r1,
                             err_real=np.sqrt(r1 * (1 - r1) / mr.sum()), n_inj=int(mj.sum()), inj=r2))
    res["recall_snr"] = pd.DataFrame(rows)
    res["rho_real"] = float(spearmanr(score[rl], sr)[0])
    tab2 = res["recall_snr"].dropna()
    res["consistent"] = None
    if len(tab2):
        dev = (tab2["real"] - tab2["inj"]) / np.sqrt(tab2["err_real"] ** 2 + 0.03 ** 2)
        res["consistent"] = bool((dev.abs() < 2.5).all())
    # real flares by magnitude
    rm = mag[rl]
    qm = np.unique(np.nanquantile(rm, np.linspace(0, 1, 5)))
    rr = []
    for lo, hi in zip(qm[:-1], qm[1:]):
        m = (rm >= lo) & (rm <= hi)
        if m.sum() >= 5:
            r1 = hit_real[m].mean()
            rr.append(dict(mag=float(np.median(rm[m])), n=int(m.sum()), recall=r1, err=np.sqrt(r1 * (1 - r1) / m.sum())))
    res["recall_real_mag"] = pd.DataFrame(rr)
    # ---- no-learning baselines on exactly the same rows (same templates = same false-positive threshold logic):
    #   central flux of the single stamp, and the classical difference-imaging statistic (stamp minus the template, central
    #   5x5 mean) with a relative flux-scale error between the two images of 0, 3 and 10%.  The error is drawn per row for
    #   the template and injected rows (like --gain-jitter); the real science stamps carry their own real mismatch.
    c0, hb = X.shape[-1] // 2, CENTRE_BOX // 2
    cen = lambda A: A[:, c0 - hb:c0 + hb + 1, c0 - hb:c0 + hb + 1].mean(axis=(1, 2))
    base = {"central flux, one stamp": cen(X)}
    rb = np.random.default_rng(seed + 7)
    for gj in (0.0, 0.03, 0.10):
        e = rb.normal(0.0, gj, len(X)).astype(np.float32)
        e[rl] = 0.0
        base[f"stamp - template, {int(round(gj * 100))}% flux-scale error"] = cen(X - (1.0 + e)[:, None, None] * ref_a[alert])
    bl = {}
    for nme, sb in base.items():
        tb = np.quantile(sb[tm], 0.90)
        hb_inj, hb_real = sb[ij] > tb, sb[rl] > tb
        bl[nme] = dict(
            auc_inj=sc.auc_score(np.r_[sb[tm], sb[ij]], np.r_[np.zeros(tm.sum()), np.ones(ij.sum())]),
            auc_real=sc.auc_score(np.r_[sb[tm], sb[rl]], np.r_[np.zeros(tm.sum()), np.ones(rl.sum())]),
            rec_mag=[hb_inj[(mi >= r_["lo"]) & (mi < r_["hi"])].mean() for _, r_ in res["recall_mag"].iterrows()],
            rec_snr_real=[hb_real[(sr >= r_["lo"]) & (sr <= r_["hi"])].mean() for _, r_ in res["recall_snr"].iterrows()],
            rec_snr_inj=[hb_inj[(snr[ij] >= r_["lo"]) & (snr[ij] <= r_["hi"])].mean() if ((snr[ij] >= r_["lo"]) & (snr[ij] <= r_["hi"])).sum() >= 5 else np.nan
                         for _, r_ in res["recall_snr"].iterrows()])
    res["baselines"] = bl
    res["data"] = dict(score=score, kind=kind, alert=alert, mag=mag, snr=snr, host=host, band=band, base=base)
    if verbose:
        print(f"\n{len(ok)} alerts from {len(set(host))} hosts; trained ONLY on template vs template + injected source "
              f"(magnitudes {mag_lo:g} to {mag_hi:g}); {k}-fold split by host\n")
        if template_channel:
            print(f"TEMPLATE CHANNEL ON: the network also sees the unmodified template of each alert (gain jitter {gain_jitter:g}). The injected "
                  "recall below is therefore a bound\nfor a perfectly registered, flux-matched, PSF-matched reference; it is not the single-stamp "
                  "detection limit and it must not be compared with it\nas if it were the same experiment.\n")
        print(f"held-out injected sources vs templates: AUC {auc_inj:.2f}")
        print(f"threshold at 10% false positives on the held-out templates; recall of injected sources, by magnitude:")
        for _, r_ in res["recall_mag"].iterrows():
            g_, rb = ("  g %.2f" % r_["g"]) if np.isfinite(r_["g"]) else "", ("  r %.2f" % r_["r"]) if np.isfinite(r_["r"]) else ""
            print(f"    mag {r_['mag']:5.2f}   n={int(r_['n']):4d}   recall {r_['recall']:.2f} +- {r_['err']:.2f}{g_}{rb}")
        print(f"  50% recall at mag {res['mag50']:.2f}  (g band {res['mag50_g']:.2f}, r band {res['mag50_r']:.2f})")
        names = list(bl)
        print("\nBASELINES with no learning, same stamps, recall of injected sources at 10% false positives, by magnitude:")
        print("    mag     CNN    " + "  ".join(f"[{k + 1}]" for k in range(len(names))))
        for j, (_, r_) in enumerate(res["recall_mag"].iterrows()):
            print(f"    {r_['mag']:5.2f}   {r_['recall']:.2f}   " + "  ".join(f"{bl[n_]['rec_mag'][j]:.2f}" for n_ in names))
        for k, n_ in enumerate(names):
            print(f"    [{k + 1}] {n_}:  injected AUC {bl[n_]['auc_inj']:.2f}, real science stamps vs templates AUC {bl[n_]['auc_real']:.2f}")
        print(f"    CNN: injected AUC {auc_inj:.2f}, real {auc_real:.2f}")
        print("  Reading: [1] is what ONE stamp gives with no learning; if the CNN is not clearly above it, the limit is the scatter of the nucleus, not\n"
              "  the network. [2]-[4] add the template (difference imaging, central 5x5 flux): [2] is the ideal case, [3] and [4] show how fast a small\n"
              "  flux-scale error between the two images (it scales with the nucleus brightness) erodes it. A single-stamp detector is useful where\n"
              "  there is no template, or where the subtraction is no better than [3] or [4].")
        print("\nREAL alert flares scored by the same networks (never trained on):")
        print(f"  AUC of real science stamps vs templates {auc_real:.2f};  rank correlation of the score with the flare S/N {res['rho_real']:+.2f}")
        print("  recall by flare S/N in the DIFF stamp:  real flares  |  injected sources in the same S/N range")
        for _, r_ in res["recall_snr"].iterrows():
            inj = "  n/a" if not np.isfinite(r_["inj"]) else f"{r_['inj']:.2f}"
            print(f"    S/N {r_['lo']:5.1f} to {r_['hi']:5.1f}   real {r_['real']:.2f} +- {r_['err_real']:.2f} (n={int(r_['n_real'])})   injected {inj} (n={int(r_['n_inj'])})")
        print("  the same real alerts scored by the no-learning baselines [1]-[4] (real recall by S/N bin; injected in brackets):")
        for k, n_ in enumerate(names):
            print(f"    [{k + 1}] " + "   ".join(f"{a:.2f} ({b:.2f})" for a, b in zip(bl[n_]["rec_snr_real"], bl[n_]["rec_snr_inj"])))
        print("  real flares by difference magnitude (brightest first):")
        for _, r_ in res["recall_real_mag"].sort_values("mag").iterrows():
            print(f"    diff_mag about {r_['mag']:.2f}   n={int(r_['n']):3d}   recall {r_['recall']:.2f} +- {r_['err']:.2f}")
        if template_channel:
            print("\nTEMPLATE MODE reading: class 0 has an exactly zero difference apart from noise, and the injected sources sit on a "
                  "perfectly matched\nreference. Real alerts also differ from their template in seeing and in flux scale (the zero points), "
                  "so a real flare can look brighter\nor fainter to this network than an injected one of the same S/N; the real-vs-injected "
                  "rows above measure how much that matters.")
        if res["consistent"] is not None:
            if res["consistent"]:
                print("\nThe real flares are recovered about as often as injected sources of the same S/N: the injected sources look like "
                      "real flares to the network.\nThe 50% magnitude above is then a fair detection limit for these hosts and noise levels.")
            else:
                print("\nCAUTION: the real flares are recovered at a different rate than injected sources of the same S/N. The injected sources "
                      "do not look\nlike the real flares (PSF, flux scale or host seeing; see the validation lines above), so do not quote the "
                      "50% magnitude as a detection limit yet.")
    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
        t = res["recall_mag"]
        axes[0].errorbar(t["mag"], t["recall"], yerr=t["err"], marker="o", capsize=2, label="injected (all)")
        for col, lab in (("g", "g band"), ("r", "r band")):
            axes[0].plot(t["mag"], t[col], ls=":", marker=".", label=lab)
        tr_ = res["recall_real_mag"]
        if len(tr_):
            axes[0].errorbar(tr_["mag"], tr_["recall"], yerr=tr_["err"], marker="s", color="k", ls="none", capsize=2, label="real flares")
        axes[0].axhline(0.10, color="k", ls="--", lw=0.8)
        axes[0].invert_xaxis()
        axes[0].set_xlabel("flare difference magnitude (brighter to the right)"); axes[0].set_ylabel("recall at 10% false positives")
        axes[0].set_ylim(0, 1.02); axes[0].legend(fontsize=7)
        t2 = res["recall_snr"]
        if len(t2):
            axes[1].errorbar(t2["snr"], t2["real"], yerr=t2["err_real"], marker="s", color="k", capsize=2, label="real flares")
            axes[1].plot(t2["snr"], t2["inj"], marker="o", label="injected, same S/N")
        axes[1].axhline(0.10, color="k", ls="--", lw=0.8)
        axes[1].set_xlabel("flare S/N in the difference stamp (aperture)"); axes[1].set_ylim(0, 1.02); axes[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--epochs", type=int, default=150, help="maximum epochs (early stopping on a validation set of hosts)")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1, help="average this many CNNs per fold")
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--no-degrade", action="store_true")
    ap.add_argument("--mask-half", type=int, default=12, help="background mask used for noise matching")
    ap.add_argument("--blank-half", type=int, default=12, help="half-width of the blanked centre in the control")
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--scores", default="", help="optional CSV with the held-out score of every stamp")
    ap.add_argument("--png", default="cnn_recall.png")
    ap.add_argument("--inject", action="store_true", help="train on template vs template + injected source (inject_psf.py); the detection-limit mode")
    ap.add_argument("--mag-lo", type=float, default=18.5, help="brightest injected magnitude")
    ap.add_argument("--mag-hi", type=float, default=22.5, help="faintest injected magnitude")
    ap.add_argument("--n-inject", type=int, default=1, help="injected copies per alert in the training set")
    ap.add_argument("--template-channel", action="store_true",
                    help="(with --inject) give the network the unmodified template as a second image channel (learned difference imaging)")
    ap.add_argument("--gain-jitter", type=float, default=0.0,
                    help="(with --template-channel) random relative flux-scale error of the template channel in training, e.g. 0.02")
    a = ap.parse_args()
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.exit("needs PyTorch:  pip install torch")
    man = pd.read_csv(a.manifest)
    if "file" not in man.columns or "name" not in man.columns:
        sys.exit("manifest needs columns 'name' and 'file' (use the manifest written by alerce_stamps.py)")
    if a.inject:
        png = a.png if a.png != "cnn_recall.png" else ("cnn_inject_template.png" if a.template_channel else "cnn_inject.png")
        res = run_inject(man, a.mag_lo, a.mag_hi, a.n_inject, a.folds, a.epochs, a.seeds, a.patience, a.mask_half, png,
                         template_channel=a.template_channel, gain_jitter=a.gain_jitter)
        if a.scores:
            d = res["data"]
            out = pd.DataFrame(dict(kind=np.array(["template", "injected", "real_science"])[d["kind"]], alert=d["alert"], host=d["host"][d["alert"]],
                                    mag=d["mag"], snr=d["snr"], score=d["score"]))
            for k_, v_ in enumerate(d["base"].values()):
                out[f"base{k_ + 1}"] = v_
            out.to_csv(a.scores, index=False)
            print(f"wrote {a.scores}")
        print(f"wrote {png}")
        return
    res = run(man, a.smooth, not a.no_degrade, a.mask_half, a.folds, a.epochs, a.seeds, not a.no_control, a.blank_half, a.png, patience=a.patience)
    if a.scores:
        d = res["data"]
        df = pd.DataFrame(dict(file=d["file"], name=d["group"], is_science=d["y"], diff_mag=d["diff_mag"],
                               flare_snr=d["snr"], flare_to_host=d["contrast"]))
        for label, r in res["runs"].items():
            df["score_" + label.split()[0]] = r["score"]
        df.to_csv(a.scores, index=False)
        print(f"wrote {a.scores}")
    print(f"wrote {a.png}")


if __name__ == "__main__":
    main()