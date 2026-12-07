#!/usr/bin/env python3
"""
Follow-up to `train_cnn.py --inject`, using ONLY the saved scores CSV (no retraining, a few seconds).

Why: the CAUTION in the injection run compares real and injected recall in four S/N bins, but the top bin
spans S/N 11.9 to 151.9, so the injected and the real sources inside it can have very different S/N.  This script
asks whether the real-vs-injected gap survives when the S/N is matched properly.

Input   inj_scores.csv from `train_cnn.py ... --inject --scores inj_scores.csv`
        columns: kind (template / injected / real_science), alert, host, mag, snr, score
        (held-out scores: every stamp was scored by a CNN that never saw its host).

Prints  1. recall at 10% false positives in finer S/N bins, real vs injected, with the median S/N of each group
        2. injected recall re-weighted to the real S/N distribution (all S/N, and S/N >= 12 only)
        3. rank correlation of the score with S/N, real vs injected (injected restricted to the real S/N range)
        4. AUC against templates for the real stamps vs injected sources of the same magnitude range
        and writes inject_snr_check.png (x axis: bright on the RIGHT, labelled correctly).

    python inject_snr_check.py inj_scores.csv
"""
import argparse

import numpy as np
import pandas as pd


def auc(pos, neg):
    """Probability that a random positive scores above a random negative (ties count half)."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def binom_err(p, n):
    return float(np.sqrt(max(p * (1 - p), 1e-12) / max(n, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores")
    ap.add_argument("--edges", default="0,6,8,10,12,15,20,30,60,1000", help="S/N bin edges, comma separated")
    ap.add_argument("--png", default="inject_snr_check.png")
    a = ap.parse_args()
    from scipy.stats import spearmanr

    df = pd.read_csv(a.scores)
    tm, ij, rl = (df[df.kind == k].copy() for k in ("template", "injected", "real_science"))
    thr = np.quantile(tm.score, 0.90)
    ij["hit"], rl["hit"] = ij.score > thr, rl.score > thr
    ij, rl = ij[np.isfinite(ij.snr)], rl[np.isfinite(rl.snr)]
    edges = np.array([float(x) for x in a.edges.split(",")])
    print(f"{len(tm)} templates, {len(ij)} injected, {len(rl)} real science stamps; threshold (10% false positives) = {thr:.3f}\n")

    # ---- 1. finer S/N bins
    print("1. recall at 10% false positives by flare S/N in the DIFF stamp (median S/N of each group in brackets)")
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mr, mj = (rl.snr >= lo) & (rl.snr < hi), (ij.snr >= lo) & (ij.snr < hi)
        nr, nj = int(mr.sum()), int(mj.sum())
        if nr < 5 and nj < 5:
            continue
        pr, pj = rl.hit[mr].mean() if nr else np.nan, ij.hit[mj].mean() if nj else np.nan
        rows.append(dict(lo=lo, hi=hi, nr=nr, nj=nj, real=pr, inj=pj, er=binom_err(pr, nr), ej=binom_err(pj, nj),
                         sr=rl.snr[mr].median() if nr else np.nan, sj=ij.snr[mj].median() if nj else np.nan))
        r = rows[-1]
        dev = (pr - pj) / np.hypot(r["er"], r["ej"]) if nr >= 5 and nj >= 5 else np.nan
        print(f"   S/N {lo:6.1f} to {min(hi, 999):6.1f}   real {pr:.2f} +- {r['er']:.2f} (n={nr:3d}, median {r['sr']:5.1f})"
              f"   injected {pj:.2f} +- {r['ej']:.2f} (n={nj:3d}, median {r['sj']:5.1f})   difference {dev:+.1f} sigma")
    tab = pd.DataFrame(rows)

    # ---- 2. injected recall re-weighted to the real S/N distribution
    print("\n2. injected recall re-weighted so that its S/N distribution equals the real one (same bins as above)")
    for label, lo_cut in (("all S/N", 0.0), ("S/N >= 12 only", 12.0)):
        t = tab[(tab.lo >= lo_cut) & (tab.nr >= 5) & (tab.nj >= 5)]
        if not len(t):
            continue
        w = t.nr / t.nr.sum()
        rw = float((w * t.inj).sum())
        rr = float((w * t.real).sum())
        err = float(np.sqrt((w ** 2 * (t.er ** 2 + t.ej ** 2)).sum()))
        print(f"   {label:15s} real {rr:.2f}   injected (re-weighted) {rw:.2f}   difference {rr - rw:+.2f} +- {err:.2f}")

    # ---- 3. rank correlation with S/N
    lo_s, hi_s = rl.snr.quantile(0.05), rl.snr.quantile(0.95)
    ijr = ij[(ij.snr >= lo_s) & (ij.snr <= hi_s)]
    rlr = rl[(rl.snr >= lo_s) & (rl.snr <= hi_s)]
    print(f"\n3. rank correlation of the score with the flare S/N, restricted to S/N {lo_s:.1f} to {hi_s:.1f} (the real 5-95% range)")
    print(f"   real {spearmanr(rlr.score, rlr.snr)[0]:+.2f} (n={len(rlr)})    injected {spearmanr(ijr.score, ijr.snr)[0]:+.2f} (n={len(ijr)})")
    print(f"   all real {spearmanr(rl.score, rl.snr)[0]:+.2f}    all injected {spearmanr(ij.score, ij.snr)[0]:+.2f}")

    # ---- 4. AUC against templates over comparable ranges
    mmax = rl.mag.quantile(0.99)
    print(f"\n4. AUC against templates (0.5 = no separation)")
    print(f"   real science stamps (all)                           {auc(rl.score, tm.score):.2f}")
    print(f"   injected, mag <= {mmax:.1f} (the real magnitude range)       {auc(ij.score[ij.mag <= mmax], tm.score):.2f}")
    print(f"   injected, S/N in the real 5-95% range               {auc(ijr.score, tm.score):.2f}")
    print(f"   injected, all magnitudes                            {auc(ij.score, tm.score):.2f}")

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    t = tab[(tab.nr >= 5) & (tab.nj >= 5)]
    axes[0].errorbar(t.sr, t.real, yerr=t.er, marker="s", color="k", capsize=2, label="real flares")
    axes[0].errorbar(t.sj, t.inj, yerr=t.ej, marker="o", capsize=2, label="injected, same S/N bin")
    axes[0].axhline(0.10, color="k", ls="--", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("flare S/N in the difference stamp (median of each group in the bin)")
    axes[0].set_ylabel("recall at 10% false positives"); axes[0].set_ylim(0, 1.02); axes[0].legend(fontsize=7)
    me = np.arange(np.floor(ij.mag.min() * 2) / 2, ij.mag.max() + 0.5, 0.5)
    xs, ys, es = [], [], []
    for lo, hi in zip(me[:-1], me[1:]):
        m = (ij.mag >= lo) & (ij.mag < hi)
        if m.sum() >= 8:
            xs.append(ij.mag[m].mean()); ys.append(ij.hit[m].mean()); es.append(binom_err(ys[-1], m.sum()))
    axes[1].errorbar(xs, ys, yerr=es, marker="o", capsize=2, label="injected")
    qs = np.unique(np.quantile(rl.mag.dropna(), np.linspace(0, 1, 5)))
    rx, ry, re = [], [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (rl.mag >= lo) & (rl.mag <= hi)
        if m.sum() >= 5:
            rx.append(rl.mag[m].median()); ry.append(rl.hit[m].mean()); re.append(binom_err(ry[-1], m.sum()))
    axes[1].errorbar(rx, ry, yerr=re, marker="s", color="k", ls="none", capsize=2, label="real flares")
    axes[1].axhline(0.10, color="k", ls="--", lw=0.8)
    axes[1].invert_xaxis()
    axes[1].set_xlabel("flare difference magnitude (brighter to the right)")
    axes[1].set_ylim(0, 1.02); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(a.png, dpi=130); plt.close(fig)
    print(f"\nwrote {a.png}")


if __name__ == "__main__":
    main()