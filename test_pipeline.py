"""Offline tests with synthetic ZTF-like frames (no network).
   1. drizzle_ztf.py: target lands on the central pixel, zero-point scaling recovers the flux,
      sky is removed, header keywords are written.
   2. ztf_download.py: selection logic (min epochs, quadrant de-duplication, naming, manifest)
      with the IRSA calls mocked out.
Run:  python3 -I test_pipeline.py
"""
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).parent))
RA0, DEC0 = 208.5113, 14.7297
SCALE = 1.012
rng = np.random.default_rng(7)


def make_frame(zp, seeing_pix, shift_arcsec, rot_deg, n=301, f_ref=8000.0, sky=250.0, zp_true=26.0, mjd=58600.0,
               extra_stars=((40.0, -55.0, 5000.0), (-70.0, 30.0, 3000.0), (90.0, 80.0, 12000.0))):
    th = np.deg2rad(rot_deg)
    s = SCALE / 3600.0
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    cosd = np.cos(np.deg2rad(DEC0))
    w.wcs.crval = [RA0 + shift_arcsec[0] / 3600.0 / cosd, DEC0 + shift_arcsec[1] / 3600.0]
    w.wcs.crpix = [(n + 1) / 2.0, (n + 1) / 2.0]
    w.wcs.cd = np.array([[-s * np.cos(th), s * np.sin(th)], [s * np.sin(th), s * np.cos(th)]])
    yy, xx = np.mgrid[0:n, 0:n]
    img = np.full((n, n), sky, dtype=np.float64)
    sig = seeing_pix / 2.355
    stars = [(0.0, 0.0, f_ref)] + list(extra_stars)            # (dRA", dDec", flux at zp_true)
    for dra, ddec, f in stars:
        ra = RA0 + dra / 3600.0 / cosd
        dec = DEC0 + ddec / 3600.0
        x, y = w.all_world2pix(ra, dec, 0)
        flux = f * 10 ** (0.4 * (zp - zp_true))
        img += flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2)) / (2 * np.pi * sig ** 2)
    img += rng.normal(0, np.sqrt(sky) , img.shape)
    hdr = w.to_header()
    hdr.update(EXPTIME=30.0, MAGZP=zp, SEEING=seeing_pix, OBSMJD=mjd, FILTER="ZTF_r", INFOBITS=0, GAIN=6.2)
    return img.astype(np.float32), hdr


def write_target(root, name, n_frames=9):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    zps = 26.0 + rng.normal(0, 0.12, n_frames)
    for i in range(n_frames):
        img, hdr = make_frame(zps[i], rng.uniform(2.0, 3.0), rng.uniform(-6, 6, 2), rng.uniform(-0.3, 0.3),
                              sky=rng.uniform(150, 400), mjd=58600 + 3 * i)
        fn = f"ztf_2019{5130 + i:04d}331331_000528_zr_c14_o_q2_sciimg_ra{RA0:.4f}_dec{DEC0:.4f}_asec305.fits"
        fits.writeto(d / fn, img, hdr, overwrite=True)
    return zps


def test_drizzle():
    import drizzle_ztf as dz
    tmp = Path(tempfile.mkdtemp())
    zps = write_target(tmp / "data", "FAKE")
    o = type("O", (), dict(out_root=str(tmp / "out"), bands=None, out_size=0, edge_trim=16, scale=SCALE, pixfrac=0.8,
                           zp="median", no_sky_sub=False, weight="uniform", min_frames=3, max_seeing_pix=0.0,
                           require_infobits0=True, delete_raw=False))
    res = dz.process_target(("FAKE", tmp / "data" / "FAKE", None, None, o))
    assert res[0]["status"] == "ok", res
    img = fits.getdata(tmp / "out" / "FAKE" / "ztf_zr_stack.fits")
    hdr = fits.getheader(tmp / "out" / "FAKE" / "ztf_zr_stack.fits")
    n = img.shape[0]
    assert img.shape == (n, n) and n % 2 == 1, img.shape
    c = (n - 1) // 2
    # centroid of the target star
    h = 6
    sub = img[c - h:c + h + 1, c - h:c + h + 1]
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    cx, cy = (sub * xx).sum() / sub.sum(), (sub * yy).sum() / sub.sum()
    # flux (counts at ZPREF), aperture radius 9 px
    r = np.hypot(*np.mgrid[-15:16, -15:16])
    box = img[c - 15:c + 16, c - 15:c + 16]
    flux_counts = box[r <= 9].sum() * hdr["EXPREF"]
    expected = 8000.0 * 10 ** (0.4 * (hdr["ZPREF"] - 26.0))
    print(f"stack {img.shape}, NCOMBINE={hdr['NCOMBINE']}, centroid offset=({cx:.3f},{cy:.3f}) px")
    print(f"flux in 9px aperture={flux_counts:.0f}  expected~{expected:.0f}  ratio={flux_counts / expected:.3f}  (ZPREF={hdr['ZPREF']:.3f}, MAGZPCPS={hdr['MAGZPCPS']:.3f})")
    sky_med = np.median(img[img != 0])
    print(f"median sky in stack = {sky_med:.4f} counts/s (input skies 150-400 counts)")
    assert abs(cx) < 0.2 and abs(cy) < 0.2, (cx, cy)
    assert abs(flux_counts / expected - 1) < 0.04, flux_counts / expected
    assert abs(sky_med) < 0.5
    assert hdr["NCOMBINE"] == 9
    # without zero-point scaling the same measurement is off, which is the reason for scaling
    o2 = type("O", (), dict(vars(o)))
    o2.zp, o2.out_root = "none", str(tmp / "out_nozp")
    dz.process_target(("FAKE", tmp / "data" / "FAKE", None, None, o2))
    img2 = fits.getdata(tmp / "out_nozp" / "FAKE" / "ztf_zr_stack.fits")
    f2 = img2[c - 15:c + 16, c - 15:c + 16][r <= 9].sum() * 30.0
    print(f"(for comparison, no ZP scaling: flux={f2:.0f}; per-frame ZP scatter in this test = {np.std(zps):.2f} mag)")
    shutil.rmtree(tmp)
    print("drizzle test ok")


def test_downloader():
    import ztf_download as zd
    tmp = Path(tempfile.mkdtemp())
    buf = io.BytesIO()
    img, hdr = make_frame(26.0, 2.5, (0, 0), 0.0)
    fits.HDUList([fits.PrimaryHDU(img, hdr)]).writeto(buf)
    fake_bytes = buf.getvalue()

    def fake_get(url, params=None, **k):
        class R:
            content = fake_bytes
            status_code = 200
        return R()

    def fake_query(ra, dec, bands, jd_lo, jd_hi, max_infobits, max_seeing_arcsec):
        rows = []
        for i in range(4):                                       # r band: 4 exposures, one seen on two quadrants
            rows.append(dict(filefracday=20190513331331 + i * 1000, field=528, ccdid=14, qid=2, filtercode="zr",
                             imgtypecode="o", obsjd=2458616.8 + i, seeing=2.2, infobits=0))
        rows.append(dict(filefracday=20190513331331, field=528, ccdid=14, qid=3, filtercode="zr",
                         imgtypecode="o", obsjd=2458616.8, seeing=2.2, infobits=0))      # duplicate exposure
        for i in range(2):                                       # g band: only 2 epochs -> skipped (min 3)
            rows.append(dict(filefracday=20190514331331 + i * 1000, field=528, ccdid=14, qid=2, filtercode="zg",
                             imgtypecode="o", obsjd=2458617.8 + i, seeing=2.2, infobits=0))
        return pd.DataFrame(rows)

    zd.get, zd.query_epochs = fake_get, fake_query
    targets = tmp / "t.csv"
    pd.DataFrame([dict(name="AGN_A", ra=RA0, dec=DEC0, mjd_peak=58616.0),
                  dict(name="NOPEAK", ra=RA0, dec=DEC0)]).to_csv(targets, index=False)
    sys.argv = ["x", str(targets), "--outdir", str(tmp / "ztf"), "--workers", "2", "--size", "305", "--sleep", "0"]
    zd.main()
    files = sorted((tmp / "ztf" / "AGN_A").glob("*.fits"))
    man = pd.read_csv(tmp / "ztf" / "manifest.csv")
    print(f"{len(files)} files; example name: {files[0].name}")
    print(man[["name", "filtercode", "seeing_arcsec", "infobits", "dt_from_peak"]].to_string(index=False))
    assert len(files) == 4, len(files)                          # 4 r exposures, quadrant duplicate dropped, g skipped
    assert set(man["filtercode"]) == {"zr"}
    assert files[0].name.endswith("_sciimg_ra208.5113_dec14.7297_asec305.fits")
    assert not (tmp / "ztf" / "NOPEAK").exists() or not list((tmp / "ztf" / "NOPEAK").glob("*.fits"))
    shutil.rmtree(tmp)
    print("downloader test ok")


def _fake_epochs(n_r=400, n_g=300, seed=3):
    r = np.random.default_rng(seed)
    rows, k = [], 0
    for band, n in (("zr", n_r), ("zg", n_g)):
        for mjd in np.sort(r.uniform(58200, 60600, n)):
            k += 1
            rows.append(dict(filefracday=20180401100000 + k, field=528, ccdid=14, qid=2, filtercode=band,
                             imgtypecode="o", obsjd=mjd + 2400000.5, seeing=2.3, infobits=0))
            if k % 25 == 0:                                      # same exposure also seen on a second quadrant
                rows.append(dict(rows[-1], qid=3))
    return pd.DataFrame(rows)


def test_stratified_selection():
    import ztf_download as zd
    t0, te, tg = 59400.0, 80.0, 40.0
    exp = pd.DataFrame({"obsmjd": np.sort(np.random.default_rng(1).uniform(58200, 60600, 400))})
    exp["flare_frac"] = zd.flare_fraction(exp["obsmjd"], t0, te, tg)
    picks = zd.select_stratified(exp, n_flare=20, n_base=8, f_min=0.03, f_base=0.01)
    fl = exp.loc[[i for i, r in picks if r == "flare"], "flare_frac"].values
    ba = exp.loc[[i for i, r in picks if r == "baseline"], "flare_frac"].values
    print(f"stratified: {len(fl)} flare epochs, f from {fl.max():.3f} down to {fl.min():.3f}; {len(ba)} baseline epochs (max f={ba.max():.4f})")
    assert len(fl) == 20 and len(ba) == 8
    assert fl.min() >= 0.03 and fl.max() > 0.5 and ba.max() < 0.01
    lf = np.sort(np.log(fl))
    assert np.diff(lf).max() < 0.8                                # no big holes in log f
    # model shape: both branches equal 1 at peak, rise is Gaussian, decay exponential
    assert abs(zd.flare_fraction(t0, t0, te, tg) - 1) < 1e-12
    assert abs(zd.flare_fraction(t0 + te, t0, te, tg) - np.exp(-1)) < 1e-12
    assert abs(zd.flare_fraction(t0 - tg, t0, te, tg) - np.exp(-0.5)) < 1e-12
    print("stratified selection ok")


def test_downloader_stratified_and_negative():
    import ztf_download as zd
    tmp = Path(tempfile.mkdtemp())
    buf = io.BytesIO()
    img, hdr = make_frame(26.0, 2.5, (0, 0), 0.0)
    fits.HDUList([fits.PrimaryHDU(img, hdr)]).writeto(buf)
    fb = buf.getvalue()

    class R:
        content, status_code = fb, 200
    zd.get = lambda *a, **k: R()
    zd.query_epochs = lambda *a, **k: _fake_epochs()
    pd.DataFrame([dict(name="AGN_A", ra=RA0, dec=DEC0, mjd_peak=59400.0, te_days=80.0, tg_days=40.0,
                       z=0.2, alerce="AGN", has_alerce=True, amp_over_base_r=0.5)]).to_csv(tmp / "t.csv", index=False)
    sys.argv = ["x", str(tmp / "t.csv"), "--outdir", str(tmp / "pos"), "--workers", "1", "--sleep", "0", "--size", "305"]
    zd.main()
    man = pd.read_csv(tmp / "pos" / "manifest.csv")
    print(man.groupby(["filtercode", "role"]).size().to_dict())
    assert set(man["role"]) == {"flare", "baseline"}
    assert (man.groupby(["filtercode", "role"]).size().loc[[("zr", "flare"), ("zg", "flare")]] == 20).all()
    assert man["has_alerce"].all() and "amp_over_base_r" in man.columns and man["flare_frac"].notna().all()
    assert man["file"].nunique() == len(man)                      # quadrant duplicates were not downloaded twice

    pd.DataFrame([dict(name="GAL_1", ra=RA0, dec=DEC0)]).to_csv(tmp / "n.csv", index=False)
    sys.argv = ["x", str(tmp / "n.csv"), "--mode", "negative", "--outdir", str(tmp / "neg"), "--workers", "1",
                "--sleep", "0", "--size", "305", "--n-negative", "12"]
    zd.main()
    neg = pd.read_csv(tmp / "neg" / "manifest.csv")
    print(neg.groupby(["filtercode", "role"]).size().to_dict())
    assert set(neg["role"]) == {"negative"} and (neg.groupby("filtercode").size() == 12).all()
    shutil.rmtree(tmp)
    print("stratified + negative downloader test ok")


def test_alerce_flags():
    import alerce_flags as af

    class FakeClient:
        def query_objects(self, **k):
            return pd.DataFrame({"oid": ["ZTF19abc", "ZTF19zzz"], "meanra": [RA0 + 0.0001, RA0 + 0.0005],
                                 "meandec": [DEC0, DEC0 + 0.0004]}).set_index("oid", drop=False)

        def query_detections(self, oid, **k):
            return pd.DataFrame({"candid": [111, 222], "mjd": [58600.10000, 58610.0], "fid": [2, 1],
                                 "magpsf": [18.5, 19.1], "sigmapsf": [0.05, 0.08], "isdiffpos": ["t", "f"]})

    man = pd.DataFrame({"name": ["A"] * 4, "ra": RA0, "dec": DEC0,
                        "filtercode": ["zr", "zr", "zg", "zg"],
                        "obsmjd": [58600.10100, 58605.0, 58610.0005, 58600.1]})
    out = af.annotate(man, FakeClient(), tol_days=0.002, cache_dir=tempfile.mkdtemp())
    print(out[["filtercode", "obsmjd", "has_alert", "diff_mag", "diff_sign", "alerce_oid"]].to_string(index=False))
    assert list(out["has_alert"]) == [True, False, True, False]   # r near 58600.10, g near 58610.0; wrong band/far epochs False
    assert out.loc[0, "alerce_oid"] == "ZTF19abc" and out.loc[0, "diff_sign"] == 1 and out.loc[2, "diff_sign"] == -1
    print("alerce annotation ok (mocked client)")


def test_alerce_stamps():
    import alerce_stamps as ast
    from astropy.io import fits
    r = np.random.default_rng(5)
    calls = {"stamps": 0}

    class FakeClient:
        def query_objects(self, **k):
            return pd.DataFrame({"oid": ["ZTF19abc"], "meanra": [RA0], "meandec": [DEC0]}).set_index("oid", drop=False)

        def query_detections(self, oid, **k):
            n = 40
            mags = np.concatenate([np.linspace(16.0, 20.5, n), np.linspace(17.0, 20.0, n)])
            return pd.DataFrame({"candid": np.arange(1000, 1000 + 2 * n), "mjd": 58600 + np.arange(2 * n) * 0.7,
                                 "fid": [1] * n + [2] * n, "magpsf": mags, "sigmapsf": 0.1,
                                 "isdiffpos": ["t"] * (2 * n - 6) + ["f"] * 6})   # last 6 r detections are negative

        def get_stamps(self, oid, candid=None, format="HDUList", survey=None):
            assert format == "numpy"
            calls["stamps"] += 1
            if candid % 11 == 0 and calls["stamps"] < 4:                          # a few transient failures
                raise OSError("Not a gzipped file")
            return [r.normal(size=(63, 63)), r.normal(size=(63, 63)), r.normal(size=(63, 63))]

    ast.get_client = lambda: FakeClient()
    ast.time.sleep = lambda *a, **k: None
    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame([dict(name="AGN_A", ra=RA0, dec=DEC0, mjd_peak=58620.0, te_days=30.0, tg_days=10.0, has_alerce=True),
                  dict(name="NOOBJ", ra=RA0 + 1, dec=DEC0)]).to_csv(tmp / "t.csv", index=False)
    sys.argv = ["x", str(tmp / "t.csv"), "--outdir", str(tmp / "st"), "--cache-dir", str(tmp / "cache"),
                "--n-per-band", "10", "--workers", "1", "--sleep", "0", "--preview", "4"]
    # second target: no ALeRCE object
    orig = FakeClient.query_objects
    FakeClient.query_objects = lambda self, **k: (orig(self) if abs(k["ra"] - RA0) < 0.1 else pd.DataFrame())
    ast.main()
    man = pd.read_csv(tmp / "st" / "manifest.csv")
    print(man.groupby("filtercode").agg(n=("diff_mag", "size"), bright=("diff_mag", "min"), faint=("diff_mag", "max")))
    assert set(man["name"]) == {"AGN_A"} and set(man["filtercode"]) == {"zg", "zr"}
    assert (man["diff_sign"] == 1).all()                                           # negative differences dropped
    g = man[man["filtercode"] == "zg"]
    assert len(g) == 10 and g["diff_mag"].min() < 16.1 and g["diff_mag"].max() > 20.4   # spans the magnitude range
    assert np.diff(np.sort(g["diff_mag"])).max() < 1.0                              # no big holes
    assert man["flare_frac"].notna().all() and man["file"].nunique() == len(man)
    with fits.open(man["file"].iloc[0]) as h:
        assert [x.name for x in h[1:]] == ["PRIMARY"][:0] + ["SCI", "TEMP", "DIFF"], [x.name for x in h]
        assert h["SCI"].data.shape == (63, 63) and h[0].header["OID"] == "ZTF19abc" and "MAGPSF" in h[0].header
    assert (tmp / "st" / "preview.png").stat().st_size > 1000
    n_calls = calls["stamps"]
    sys.argv = sys.argv[:-2]                                                        # re-run without preview: cached files are reused
    ast.main()
    assert calls["stamps"] == n_calls, "re-run must not download cached stamps again"
    shutil.rmtree(tmp)
    print("alerce stamps ok (mocked client)")


def test_shortcut_check():
    import tempfile as _tf
    import alerce_stamps as ast
    import shortcut_check as sc
    from scipy.ndimage import uniform_filter

    def make(scenario, n_targets=15, per=6, seed=0):
        r = np.random.default_rng(seed)
        tmp = Path(_tf.mkdtemp())
        rows = []
        yy, xx = np.mgrid[-31:32, -31:32]
        psf = np.exp(-(xx ** 2 + yy ** 2) / (2 * 1.3 ** 2))
        for t in range(n_targets):
            for k in range(per):
                sig = r.uniform(0.8, 1.4)
                sci = r.normal(0, sig, (63, 63)) + 30 * psf
                if scenario == "A":                                   # template: same texture, less noise
                    tmpl = r.normal(0, 0.5 * sig, (63, 63)) + 30 * psf
                elif scenario == "B":                                 # template: smoothed (correlated) noise
                    tmpl = uniform_filter(r.normal(0, 1.0, (63, 63)), 2) * sig * 2.0 + 30 * psf
                elif scenario == "E":                                 # correlated noise AND a sharper nucleus
                    yy2, xx2 = np.mgrid[-31:32, -31:32]
                    sharp = np.exp(-(xx2 ** 2 + yy2 ** 2) / (2 * 1.0 ** 2))
                    tmpl = uniform_filter(r.normal(0, 1.0, (63, 63)), 2) * sig * 1.2 + 30 * sharp
                elif scenario == "F":                                 # deeper template; SAME faint background stars in both
                    faint = sum(r.uniform(0.8, 2.0) * sig * 3 * np.exp(-((xx - r.uniform(-30, 30)) ** 2 + (yy - r.uniform(-30, 30)) ** 2) / (2 * 1.4 ** 2))
                                for _ in range(25))
                    sci = r.normal(0, sig, (63, 63)) + faint + 30 * psf
                    tmpl = r.normal(0, 0.4 * sig, (63, 63)) + faint + 30 * psf
                else:                                                 # identical statistics
                    tmpl = r.normal(0, sig, (63, 63)) + 30 * psf
                fn = tmp / f"t{t}_{k}.fits"
                ast.write_stamp_file(fn, [sci, tmpl, sci - tmpl], dict(target=f"T{t}"))
                rows.append(dict(name=f"T{t}", file=str(fn), filtercode="zr"))
        return pd.DataFrame(rows)

    a = sc.run(make("A"), match=True, verbose=False)
    b = sc.run(make("B"), match=True, verbose=False)
    c = sc.run(make("C"), match=True, verbose=False)
    print(f"shortcut check AUC raw/normalized/matched: A {a['auc_raw']:.2f}/{a['auc_norm']:.2f}/{a['auc_matched']:.2f}  "
          f"B {b['auc_raw']:.2f}/{b['auc_norm']:.2f}/{b['auc_matched']:.2f}  C {c['auc_raw']:.2f}/{c['auc_norm']:.2f}/{c['auc_matched']:.2f}")
    assert a["auc_raw"] > 0.9 and a["auc_norm"] < 0.65            # noise level only: normalization removes it
    assert b["auc_norm"] > 0.9 and b["auc_matched"] < 0.65        # correlated noise: normalization does not, noise matching does
    assert c["auc_raw"] < 0.65 and c["auc_norm"] < 0.65 and c["auc_matched"] < 0.65   # nothing to find
    # a sharper template nucleus is a second shortcut that noise matching must not hide
    e = sc.run(make("E"), match=True, verbose=False)
    assert e["auc_matched"] < 0.65 and e["auc_central_width_matched"] < 0.4, (e["auc_matched"], e["auc_central_width_matched"])
    # a deeper template shows faint background sources the science image hides: only depth matching removes that
    f_no = sc.run(make("F"), match=True, degrade=False, verbose=False)
    f_yes = sc.run(make("F"), match=True, degrade=True, verbose=False)
    print(f"scenario F (deeper template): normalized {f_yes['auc_norm']:.2f}, matched without depth step {f_no['auc_matched']:.2f}, "
          f"with depth step {f_yes['auc_matched']:.2f}")
    assert f_yes["auc_norm"] > 0.9 and f_no["auc_matched"] > 0.9 and f_yes["auc_matched"] < 0.65
    # the light of the nucleus must pass through matching unchanged: with NO flare, the central flux (in units of
    # the background sigma) must not separate science from template (the old per-type whitening failed this)
    import noise_match as nm
    recs = sc.load_arrays(make("B"))
    sm_, tm_ = nm.match_noise([r["sci"] for r in recs], [r["tmp"] for r in recs])
    cf = lambda L: np.array([x[29:34, 29:34].mean() for x in L])
    auc_c = sc.auc_score(np.r_[cf(sm_), cf(tm_)], np.r_[np.zeros(len(sm_)), np.ones(len(tm_))])
    print(f"central flux after matching, science vs template AUC {auc_c:.2f} (0.5 = identical)")
    assert 0.4 < auc_c < 0.6, auc_c
    print("shortcut check ok")


def test_train_cnn():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("train_cnn test skipped (no PyTorch)")
        return
    import tempfile as _tf
    import alerce_stamps as ast
    import train_cnn as tc
    from scipy.ndimage import uniform_filter

    def make(flare, n_targets=12, per=8, seed=0):
        r = np.random.default_rng(seed)
        tmp, rows = Path(_tf.mkdtemp()), []
        yy, xx = np.mgrid[-31:32, -31:32]
        for t in range(n_targets):
            hw = r.uniform(3, 6)
            host = r.uniform(2, 6) * np.exp(-(xx ** 2 + yy ** 2) / (2 * hw ** 2)) + r.uniform(2, 8) * np.exp(-(xx ** 2 + yy ** 2) / (2 * 1.4 ** 2))
            for k in range(per):
                sig = r.uniform(0.8, 1.4)
                amp = 10 ** r.uniform(0.0, 1.5) if flare else 0.0
                sci = r.normal(0, sig, (63, 63)) + host + amp * np.exp(-(xx ** 2 + yy ** 2) / (2 * 1.5 ** 2))
                tm = uniform_filter(r.normal(0, 1.0, (63, 63)), 2) * sig * 0.8 + host     # deeper, correlated noise
                fn = tmp / f"t{t}_{k}.fits"
                ast.write_stamp_file(fn, [sci, tm, sci - tm], dict(target=f"T{t}"))
                rows.append(dict(name=f"T{t}", file=str(fn), filtercode="zr" if k % 2 else "zg",
                                 diff_mag=21.0 - 2.5 * np.log10(max(amp, 1e-3) / sig)))
        return pd.DataFrame(rows)

    real = tc.run(make(True), epochs=150, verbose=False)
    full, ctrl = real["runs"]["full stamps"], [v for k, v in real["runs"].items() if k.startswith("control")][0]
    rec = full["recall"].sort_values("mag")
    print(f"train_cnn, strong synthetic flares: AUC full {full['auc']:.2f}, control {ctrl['auc']:.2f}, baseline {real['auc_aperture']:.2f}; "
          f"recall brightest/faintest bin {rec['recall'].iloc[0]:.2f}/{rec['recall'].iloc[-1]:.2f}")
    assert full["auc"] > 0.75 and ctrl["auc"] < 0.65, (full["auc"], ctrl["auc"])
    assert rec["recall"].iloc[0] > 0.7 and rec["recall"].iloc[0] > rec["recall"].iloc[-1] + 0.3
    rs = full["recall_snr"].sort_values("mag")                   # recall must rise with the flare S/N when the flare is real
    print(f"  recall by flare S/N, faintest to brightest: {' '.join(f'{v:.2f}' for v in rs['recall'])}; rank correlation {full['rho_snr']:+.2f}")
    assert full["rho_snr"] > 0.5 and rs["recall"].iloc[-1] > rs["recall"].iloc[0] + 0.4
    null = tc.run(make(False), epochs=150, verbose=False)
    nf, nc = null["runs"]["full stamps"]["auc"], [v for k, v in null["runs"].items() if k.startswith("control")][0]["auc"]
    print(f"train_cnn, NO flare in the data: AUC full {nf:.2f}, control {nc:.2f}, baseline {null['auc_aperture']:.2f}")
    assert nf < 0.65 and nc < 0.65 and 0.35 < null["auc_aperture"] < 0.65
    print("train_cnn ok")


def test_inject():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("inject test skipped (no PyTorch)")
        return
    import tempfile as _tf
    import alerce_stamps as ast
    import inject_psf as ip
    import train_cnn as tc
    from scipy.ndimage import uniform_filter

    ZP, FWHM, BETA = 25.0, 3.2, 3.0

    def make(n_targets=20, per=6, seed=0):
        r = np.random.default_rng(seed)
        alpha = FWHM / (2 * np.sqrt(2 ** (1 / BETA) - 1))
        tmp_dir, rows = Path(_tf.mkdtemp()), []
        yy, xx = np.mgrid[-31:32, -31:32]
        for t in range(n_targets):
            hw = r.uniform(3, 6)
            host = r.uniform(2, 6) * np.exp(-(xx ** 2 + yy ** 2) / (2 * hw ** 2)) + r.uniform(2, 8) * np.exp(-(xx ** 2 + yy ** 2) / (2 * 1.4 ** 2))
            for k in range(per):
                sig, mag = r.uniform(0.8, 1.4), r.uniform(18.8, 20.6)
                off = r.normal(0, 0.4, 2)
                src = 10 ** (0.4 * (ZP - mag)) * ip.moffat_image((63, 63), 31 + off[0], 31 + off[1], alpha * r.uniform(0.9, 1.15), BETA)
                sci = r.normal(0, sig, (63, 63)) + host + src
                tm = uniform_filter(r.normal(0, 1, (63, 63)), 2) * sig * 0.8 + host
                fn = tmp_dir / f"t{t}_{k}.fits"
                ast.write_stamp_file(fn, [sci, tm, sci - tm], dict(target=f"T{t}"))
                rows.append(dict(name=f"T{t}", file=str(fn), filtercode="zr" if k % 2 else "zg", diff_mag=mag))
        return pd.DataFrame(rows)

    man = make()
    st = ip.load_stamps(man)
    m = ip.build_model(st, verbose=False)
    fw = {b: ip.moffat_fwhm(p["alpha"], p["beta"]) for b, p in m.psf.items()}
    print(f"inject: recovered zero point {m.zp['zg']:.2f} / {m.zp['zr']:.2f} (true {ZP}), FWHM {fw['zg']:.2f} / {fw['zr']:.2f} px (true {FWHM})")
    assert all(abs(z - ZP) < 0.15 for z in m.zp.values()) and all(abs(f - FWHM) < 0.5 for f in fw.values())
    v = ip.validate(st, m, verbose=False)
    print(f"inject validation: flux gained real {v['real_gain']:.2f} injected {v['inj_gain']:.2f}; width real {v['w_real']:.2f} injected {v['w_inj']:.2f}")
    assert 0.8 < v["inj_gain"] / v["real_gain"] < 1.25 and abs(v["w_real"] - v["w_inj"]) < 0.15
    res = tc.run_inject(man, epochs=150, verbose=False)
    rm = res["recall_mag"]
    print(f"inject, train on injections: AUC {res['auc_inj']:.2f}; recall brightest/faintest {rm['recall'].iloc[0]:.2f}/{rm['recall'].iloc[-1]:.2f}; "
          f"real flares: rho {res['rho_real']:+.2f}, consistent with injected: {res['consistent']}")
    assert res["auc_inj"] > 0.6 and rm["recall"].iloc[0] > rm["recall"].iloc[-1] + 0.3
    assert res["rho_real"] > 0.2 and res["consistent"] is True
    # a PSF that is too wide must be caught: real flares are then found much more easily than the injected sources
    orig = ip.build_model

    def bad(stamps, *a, **k):
        mm = orig(stamps, *a, **k)
        for p in mm.psf.values():
            p["alpha"] *= 2.0
        return mm
    ip.build_model = bad
    try:
        res2 = tc.run_inject(man, epochs=150, verbose=False)
    finally:
        ip.build_model = orig
    print(f"inject, deliberately wrong PSF (2x too wide): consistent with real flares: {res2['consistent']}")
    assert res2["consistent"] is False
    print("inject ok")


def test_inject_template():
    """Template channel: on registered, flux-matched synthetic stamps the injected sources must be recovered much
    better with the template than from the single stamp, and a flux-scale error (gain jitter) must cost sensitivity."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print("inject template test skipped (no PyTorch)")
        return
    import tempfile as _tf
    import alerce_stamps as ast
    import inject_psf as ip
    import train_cnn as tc
    from scipy.ndimage import uniform_filter

    ZP, FWHM, BETA = 25.0, 3.2, 3.0
    r = np.random.default_rng(0)
    alpha = FWHM / (2 * np.sqrt(2 ** (1 / BETA) - 1))
    tmp_dir, rows = Path(_tf.mkdtemp()), []
    yy, xx = np.mgrid[-31:32, -31:32]
    for t in range(20):
        hw = r.uniform(3, 6)
        host = r.uniform(2, 6) * np.exp(-(xx ** 2 + yy ** 2) / (2 * hw ** 2)) + 10 ** r.uniform(0.3, 1.6) * np.exp(-(xx ** 2 + yy ** 2) / (2 * 1.4 ** 2))
        for k in range(6):
            sig, mag = r.uniform(0.8, 1.4), r.uniform(18.8, 20.6)
            src = 10 ** (0.4 * (ZP - mag)) * ip.moffat_image((63, 63), 31 + r.normal(0, 0.4), 31 + r.normal(0, 0.4), alpha * r.uniform(0.9, 1.15), BETA)
            sci = r.normal(0, sig, (63, 63)) + host + src
            tm = uniform_filter(r.normal(0, 1, (63, 63)), 2) * sig * 0.8 + host
            fn = tmp_dir / f"t{t}_{k}.fits"
            ast.write_stamp_file(fn, [sci, tm, sci - tm], dict(target=f"T{t}"))
            rows.append(dict(name=f"T{t}", file=str(fn), filtercode="zr" if k % 2 else "zg", diff_mag=mag))
    man = pd.DataFrame(rows)
    single = tc.run_inject(man, mag_lo=19.0, mag_hi=22.0, epochs=150, verbose=False)
    templ = tc.run_inject(man, mag_lo=19.0, mag_hi=22.0, epochs=150, verbose=False, template_channel=True)
    jit = tc.run_inject(man, mag_lo=19.0, mag_hi=22.0, epochs=150, verbose=False, template_channel=True, gain_jitter=0.10)
    print(f"inject template: injected AUC single stamp {single['auc_inj']:.2f}, with template {templ['auc_inj']:.2f}, "
          f"with template + 10% gain jitter {jit['auc_inj']:.2f}; real stamps vs templates AUC {single['auc_real']:.2f} / {templ['auc_real']:.2f} / {jit['auc_real']:.2f}")
    assert templ["auc_inj"] > single["auc_inj"] + 0.05, (single["auc_inj"], templ["auc_inj"])
    assert jit["auc_inj"] < templ["auc_inj"] - 0.02, (templ["auc_inj"], jit["auc_inj"])
    assert templ["template_channel"] is True and single["template_channel"] is False
    # no-learning baselines: stamp minus template must beat the single-stamp central flux, and a flux-scale error must cost
    bk = list(single["baselines"])
    ba = {k: v["auc_inj"] for k, v in single["baselines"].items()}
    print("inject template, baselines (injected AUC): " + ", ".join(f"{k} {v:.2f}" for k, v in ba.items()))
    assert ba[bk[1]] > ba[bk[0]] + 0.03 and ba[bk[1]] > ba[bk[3]] + 0.03, ba
    print("inject template ok")


if __name__ == "__main__":
    test_drizzle()
    test_downloader()
    test_stratified_selection()
    test_downloader_stratified_and_negative()
    test_alerce_flags()
    test_alerce_stamps()
    test_shortcut_check()
    test_train_cnn()
    test_inject()
    test_inject_template()