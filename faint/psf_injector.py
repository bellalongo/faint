import astropy.io.fits as fits
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import shift as nd_shift
from scipy.optimize import curve_fit

from .noise_matcher import NoiseMatcher
from .stamp_data import StampData

# ------------------------------
# Constants
# ------------------------------
STACK_HALF = 10  # Half-width in pixels of the stack of flares that gives the PSF (21 x 21 pixels)
APERTURE_RADIUS = 4.0  # Radius in pixels of the aperture that sets the flux scale
SNR_MIN = 8.0  # A flare must be this bright (S/N) in the difference stamp to shape the PSF
CENTROID_HALF = 3  # Half-width in pixels of the box in which the center of a flare is measured
MAX_OFFSET = 2  # Flares whose center is more than this many pixels from the stamp center are not used for the PSF
MIN_FLARES = 5  # Fewest flares needed to build the PSF (also the fewest per band before all bands are used)
ZERO_POINT_SNR_MIN = 5  # A flare must be this bright (S/N) to be used for the zero point
MIN_ZERO_POINTS = 3  # More than this many alerts are needed to report the scatter of the zero point
BOX_HALF = 2  # Half-width in pixels of the central box that measures flux (2 gives 5x5 pixels)
BOX_NOISE_FACTOR = 5.0  # Square root of the 25 pixels of the 5x5 box, the noise of a sum of pixels is sigma times this
OVERSAMPLE = 5  # Sub-pixels per pixel side when a Moffat profile is integrated over pixels
FIT_OVERSAMPLE = 3  # The same, but while the Moffat profile is fitted (faster)
FIT_MAX_EVAL = 4000  # Most function evaluations of the Moffat fit
FIT_CENTER_RANGE = 3  # The fitted center may move this many pixels from the middle of the stack
ALPHA_RANGE = (0.5, 8.0)  # Allowed range of the Moffat width alpha in pixels
BETA_RANGE = (1.2, 10.0)  # Allowed range of the Moffat slope beta
WIDTH_FACTOR_RANGE = (0.7, 1.6)  # An injected source is never narrower or wider than this factor times the stack width
DEFAULT_OFFSET_SIGMA = 0.5  # Pixels, spread of the offset of a source if there are no measured offsets
WIDTH_HALF = 3  # Half-width in pixels of the box that measures the width of a flare
FLUX_RATIO_RANGE = (0.67, 1.5)  # Injected over real flux gain outside this range triggers a warning
WIDTH_DIFFERENCE_LIMIT = 0.15  # Pixels, injected and real widths further apart than this trigger a warning
MAD_TO_SIGMA = 1.4826  # Turns a median absolute deviation into a Gaussian sigma
PLOT_DPI = 120  # Resolution of the figure

# ------------------------------
# PSFInjector Class
# ------------------------------
class PSFInjector(object):
    """
        This class injects synthetic point sources (flares) of KNOWN brightness into the TEMPLATE
        stamps of the ALeRCE alerts.
        Why: a science stamp and a template stamp differ in depth, noise spectrum and (maybe)
        seeing, and a CNN finds those differences (the blanked-center control scored 0.73 on 125
        hosts). If instead
            class 0 = a template stamp                          (host + quiescent nucleus, NO flare)
            class 1 = the SAME template stamp + a point source  (host + quiescent nucleus + synthetic flare)
        both classes have identical backgrounds by construction, so the only thing a classifier can
        learn is the source, and its brightness is known exactly, also below the alert threshold.
        The template shows the host as it is without the flare. An AGN nucleus is still there (it
        is persistent), so "class 1" means "a flare is present on top of the quiescent nucleus",
        not "an accreting source is present".
        How:
            PSF: an empirical Moffat profile per band, fitted to the stack of the real flares in
            the DIFF stamps (alerts with a bright flare; each stamp is re-centerd on its measured
            centroid before stacking). A 63x63 stamp has too few stars for an ePSF per image, so
            the width of each injected source is the stack width times a factor drawn from the
            measured spread of the real flares' widths, and its position offset from the nucleus is
            drawn from the measured centroid offsets. This is an approximation: check it with the
            validation, which compares injected and real flares.
            Flux scale: a zero point per band from the real alerts, zp = diff_mag + 2.5 log10(flux),
            with the flux from the aperture sum (r <= 4 px) of the DIFF stamp divided by the Moffat
            encircled energy. The median over the alerts is used and the scatter is printed. The ZTF
            difference image is on the photometric scale of the science image, so one zero point per
            band is an approximation (the scatter shows how good).
            Injection happens AFTER noise matching (NoiseMatcher), in the units of the normalized
            stamp (flux / the background sigma the stamp was divided by), so the source light is
            never filtered.
        Validation (printed every time): each real alert's measured magnitude is injected into its
        own template and compared with the real science stamp: the central flux gained (5x5 mean,
        in sigma units) and the central-width statistic should agree. If they do not, the PSF or
        the flux scale is wrong.
        Attributes:
            table_dir (str): Path to the table of stamps (table.csv written by AlerceStamps)
            mask_half (int): Half-width of the central region left out of the background (pixels)
            snr_min (int or float): Smallest S/N in the difference stamp of a flare that shapes the PSF
            plot_file (str): File of the figure of the PSF and the zero points ('' = no figure)

            stamp_data (StampData): Reads the table
            matcher (NoiseMatcher): Gives the science and template stamps the same noise
            stamps (list): One dictionary per alert (name, file, band, sci, tmp, diff, diff_mag)
            psf (dict): Per band, the Moffat parameters of the PSF (amp, alpha, beta)
            zp (dict): Per band, the zero point
            zp_scatter (dict): Per band, the robust scatter of the zero point
            width_ratio (ndarray): Widths of the real flares divided by the median width
            offsets (ndarray): Measured center offsets (x, y) of the real flares in pixels
            shape (tuple): Shape of a stamp
            diagnostics (dict): The measurements of every alert (rows) and those used for the PSF (good)
            validation (dict): The numbers of the validation
    """
    def __init__(self, data_config, injection_config):
        """
            Initializes the PSFInjector with configuration settings.
            Arguments:
                data_config (dict): Dictionary containing data configuration values
                injection_config (dict): Dictionary containing injection configuration values
        """
        # Where the stamps are and how the background is measured
        self.table_dir = data_config['table_dir']
        self.mask_half = data_config['mask_half']

        # Which flares shape the PSF, and where the figure of the PSF is saved
        self.snr_min = injection_config['snr_min']
        self.plot_file = injection_config['psf_plot_file']

        # The objects that read the table and match the noise
        self.stamp_data = StampData(data_config)
        self.matcher = NoiseMatcher(data_config)

        # Filled in by load_stamps, build_model and validate
        self.stamps = None
        self.psf = None
        self.zp = None
        self.zp_scatter = None
        self.width_ratio = None
        self.offsets = None
        self.shape = None
        self.diagnostics = None
        self.validation = None

    # ------------------------------
    # Public Functions
    # ------------------------------
    @staticmethod
    def auc_score(score, label):
        """
            Computes the rank-based AUC: the chance that a stamp of class 1 scores higher than a
            stamp of class 0. Pairs with a NaN score are left out. It is used here to compare the
            widths of injected and real flares, and by InjectionExperiment for every AUC.
            Arguments:
                score (array-like): The score of every stamp
                label (array-like): The class of every stamp, 1 or 0
            Returns:
                float: The AUC, or NaN if one of the classes is empty
        """
        # Only stamps with a finite score count
        score, label = np.asarray(score, float), np.asarray(label, int)
        finite = np.isfinite(score)
        score, label = score[finite], label[finite]

        # Number of stamps of each class, AUC is not defined if one is empty
        n1, n0 = int(label.sum()), int((1 - label).sum())
        if n1 == 0 or n0 == 0:
            return np.nan

        # Mann-Whitney form of the AUC from the ranks of the scores
        ranks = pd.Series(score).rank().to_numpy()

        return float((ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

    @staticmethod
    def box_sum(image, half=BOX_HALF):
        """
            Sums the pixels in the central box of a stamp.
            Arguments:
                image (ndarray): The stamp
                half (int): Half-width of the box in pixels
            Returns:
                float: The sum, NaN pixels count as zero
        """
        # The center of the stamp, where the source is
        ny, nx = image.shape
        cy, cx = ny // 2, nx // 2

        return float(np.nansum(image[cy - half:cy + half + 1, cx - half:cx + half + 1]))

    @staticmethod
    def moffat_image(shape, x0, y0, alpha, beta, oversample=OVERSAMPLE):
        """
            Makes a unit-flux Moffat profile integrated over the pixels (the analytic total flux is
            pi alpha^2 / (beta - 1)).
            Arguments:
                shape (tuple): Shape of the image
                x0 (float): x position of the center in pixels
                y0 (float): y position of the center in pixels
                alpha (float): Width of the profile in pixels
                beta (float): Slope of the wings
                oversample (int): Sub-pixels per pixel side used for the integration
            Returns:
                ndarray: The image, its sum is about 1
        """
        # Pixel coordinates
        ny, nx = shape
        yy, xx = np.mgrid[0:ny, 0:nx].astype(float)

        # Offsets of the sub-pixels inside a pixel, from -0.5 to 0.5
        offsets = (np.arange(oversample) + 0.5) / oversample - 0.5

        # Add the profile at every sub-pixel position, then average
        image = np.zeros(shape)
        for dy in offsets:
            for dx in offsets:
                image += (1.0 + ((xx + dx - x0) ** 2 + (yy + dy - y0) ** 2) / alpha ** 2) ** (-beta)

        # Divide by the number of sub-pixels and normalize to unit flux
        return image / oversample ** 2 * (beta - 1.0) / (np.pi * alpha ** 2)

    @staticmethod
    def moffat_fwhm(alpha, beta):
        """
            Computes the full width at half maximum of a Moffat profile.
            Arguments:
                alpha (float): Width of the profile in pixels
                beta (float): Slope of the wings
            Returns:
                float: The FWHM in pixels
        """
        return 2.0 * alpha * np.sqrt(2.0 ** (1.0 / beta) - 1.0)

    def create_injector(self):
        """
            Runs the full workflow: reads the stamps, fits the PSF and the zero points, validates
            the injection against the real flares, and saves the figure.
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns, or there are too few bright flares
            Returns:
                None
        """
        # Read the stamps of the table
        self.load_stamps()
        print(f"{len(self.stamps)} alerts")

        # Fit the PSF and the zero points, and compare injected with real flares
        self.build_model()
        self.validate()

        # Save the figure
        if self.plot_file:
            self.create_plot()
            print(f"wrote {self.plot_file}")

    def load_stamps(self):
        """
            Reads the SCI, TEMP and DIFF stamps of every alert in the table, with its band and
            measured difference magnitude. A file that cannot be read, or whose three stamps differ
            in shape, is skipped. Only the most common stamp shape is kept.
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns
            Returns:
                None
        """
        # StampData checks the table
        self.stamp_data.load_table()

        # One row per stamp file
        info = self.stamp_data.table.drop_duplicates('file')
        stamps = []

        # Go through the stamp files
        for _, row in info.iterrows():
            try:
                # Read the science, template and difference stamps as double precision arrays
                with fits.open(row['file']) as hdul:
                    sci, tmp, diff = (np.array(hdul[k].data, dtype=float) for k in ('SCI', 'TEMP', 'DIFF'))

            # A missing or damaged file must not stop the others
            except Exception as exc:
                print(f"skipped {row['file']}: {exc}")
                continue

            # The three stamps must have the same shape
            if not (sci.shape == tmp.shape == diff.shape):
                continue

            # Difference magnitude of the alert (NaN if the table has none)
            diff_mag = float(row['diff_mag']) if 'diff_mag' in info.columns and pd.notna(row['diff_mag']) else np.nan
            stamps.append(dict(name=row['name'], file=row['file'], band=str(row.get('filtercode', '')),
                               sci=sci, tmp=tmp, diff=diff, diff_mag=diff_mag))

        # Keep only the most common shape, so that all stamps can go in one array
        if stamps:
            shape = pd.Series([r['sci'].shape for r in stamps]).value_counts().index[0]
            stamps = [r for r in stamps if r['sci'].shape == shape]

        self.stamps = stamps

    def diff_stats(self, diff):
        """
            Measures the background of a difference stamp and the S/N of its central box.
            Arguments:
                diff (ndarray): The difference stamp
            Returns:
                tuple: (median, sigma, snr) The background median, the robust background sigma and the
                       aperture S/N of the central 5x5 box (NaN if the sigma is zero)
        """
        # The background pixels, finite and outside the central region
        keep = self.matcher.background_mask(diff)
        background = diff[keep & np.isfinite(diff)]

        # Median level and robust sigma of the background
        median = float(np.median(background))
        sigma = float(MAD_TO_SIGMA * np.median(np.abs(background - median)))

        # S/N of the central box: its flux over the noise of a sum of 25 pixels
        snr = self.box_sum(diff - median) / (sigma * BOX_NOISE_FACTOR) if sigma > 0 else np.nan

        return median, sigma, snr

    def build_model(self):
        """
            Fits the PSF, the zero point, and the distributions of the widths and the center offsets
            from the real flares in the DIFF stamps, and prints them.
            Raises:
                ValueError: If there are no stamps, or too few flares are bright enough
            Returns:
                None
        """
        # The stamps must have been read
        if not self.stamps:
            raise ValueError("There are no stamps: run load_stamps() first, and check the table")

        # The center of the stamps
        self.shape = self.stamps[0]['sci'].shape
        cy, cx = self.shape[0] // 2, self.shape[1] // 2

        # Measure every flare: background, S/N, center and width
        rows = [self._measure_flare(r) for r in self.stamps]

        # The flares that are bright and well centerd enough to shape the PSF
        good = [x for x in rows if np.isfinite(x['snr']) and x['snr'] >= self.snr_min
                and abs(x['ox']) < MAX_OFFSET and abs(x['oy']) < MAX_OFFSET]
        if len(good) < MIN_FLARES:
            raise ValueError(f"only {len(good)} flares with S/N >= {self.snr_min} in the DIFF stamps: cannot build a PSF "
                             "(lower snr_min or download more alerts)")

        # The spread of the widths and the center offsets of the real flares, which the injected sources copy
        median_width = np.median([x['width'] for x in good])
        ratios = [x['width'] / median_width for x in good if np.isfinite(x['width'])]
        offsets = [(x['ox'], x['oy']) for x in good]

        # PSF and zero point of every band
        psf, zp, zero_scatter, n_zero = {}, {}, {}, {}
        for band in sorted(set(x['rec']['band'] for x in rows)):
            # Flares of this band, or of all bands if this band has too few
            in_band = [x for x in good if x['rec']['band'] == band]
            use = in_band if len(in_band) >= MIN_FLARES else good

            # The Moffat profile that fits the stack of the flares
            psf[band] = self._fit_moffat(self._stack_flares(use))

            # Fraction of the flux inside the aperture, and the pixels of the aperture
            encircled = self._encircled(psf[band]['alpha'], psf[band]['beta'], APERTURE_RADIUS)
            yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]]
            aperture = np.hypot(xx - (self.shape[1] - 1) / 2.0, yy - (self.shape[0] - 1) / 2.0) <= APERTURE_RADIUS

            # Zero point of every alert of this band that has a magnitude and is bright enough
            zeros = []
            for x in rows:
                if x['rec']['band'] != band or not np.isfinite(x['rec']['diff_mag']) or not np.isfinite(x['snr']) or x['snr'] < ZERO_POINT_SNR_MIN:
                    continue

                # Total flux from the aperture sum, and the zero point that gives the measured magnitude
                flux = x['d'][aperture].sum() / encircled
                if flux > 0:
                    zeros.append(x['rec']['diff_mag'] + 2.5 * np.log10(flux))

            # The median is the zero point, the robust scatter shows how good one zero point per band is
            zp[band] = float(np.median(zeros)) if zeros else np.nan
            zero_scatter[band] = float(MAD_TO_SIGMA * np.median(np.abs(np.array(zeros) - np.median(zeros)))) if len(zeros) > MIN_ZERO_POINTS else np.nan
            n_zero[band] = len(zeros)

        # Keep the model
        self.psf, self.zp, self.zp_scatter = psf, zp, zero_scatter
        self.width_ratio = np.asarray(ratios, float)
        self.offsets = np.asarray(offsets, float).reshape(-1, 2)
        self.diagnostics = dict(rows=rows, good=good)

        # Print what was fitted
        print(f"PSF and flux scale from {len(good)} flares with DIFF S/N >= {self.snr_min:g} (of {len(rows)} alerts)")
        for band in sorted(psf):
            print(f"  band {band}: Moffat FWHM {self.moffat_fwhm(psf[band]['alpha'], psf[band]['beta']):.2f} px (alpha {psf[band]['alpha']:.2f}, "
                  f"beta {psf[band]['beta']:.2f});  zero point {zp[band]:.2f} +- {zero_scatter[band]:.2f} (robust scatter, {n_zero[band]} alerts)")
        print(f"  width spread of real flares (ratio to median): 16-84% {np.percentile(ratios, 16):.2f} to {np.percentile(ratios, 84):.2f};  "
              f"centroid offsets: rms {np.sqrt(np.mean(np.square(offsets))):.2f} px")

    def flux(self, mag, band):
        """
            Converts a magnitude to a flux with the zero point of the band.
            Arguments:
                mag (float): The magnitude
                band (str): The band
            Returns:
                float: The flux in raw count units
        """
        return 10.0 ** (0.4 * (self.zp[self._band(band)] - mag))

    def source(self, mag, band, rng, shape=None, width=None, offset=None):
        """
            Makes the flux image of one injected source. Its width and its offset from the center are
            drawn from the measured spreads of the real flares, unless they are given.
            Arguments:
                mag (float): Magnitude of the source
                band (str): The band
                rng (Generator): Random number generator
                shape (tuple): Shape of the image (default: the stamp shape)
                width (float): Width of the source as a factor of the stack width (default: drawn)
                offset (tuple): Offset (x, y) of the source from the center in pixels (default: drawn)
            Returns:
                ndarray: The image of the source in raw count units
        """
        # Moffat parameters of the band
        shape = shape or self.shape
        psf = self.psf[self._band(band)]

        # Width factor, drawn from the real flares and kept in a sensible range
        factor = width if width is not None else (rng.choice(self.width_ratio) if len(self.width_ratio) else 1.0)
        factor = float(np.clip(factor, *WIDTH_FACTOR_RANGE))

        # Offset from the nucleus, drawn from the real flares
        if offset is None:
            offset = self.offsets[rng.integers(len(self.offsets))] if len(self.offsets) else rng.normal(0, DEFAULT_OFFSET_SIGMA, 2)

        # The profile has unit flux, so multiplying by the flux of the magnitude sets the brightness
        ny, nx = shape

        return self.flux(mag, band) * self.moffat_image(shape, nx // 2 + offset[0], ny // 2 + offset[1], psf['alpha'] * factor, psf['beta'])

    def box_fraction(self, band, half=BOX_HALF):
        """
            Computes the fraction of the flux of a source inside the central (2*half+1)^2 box (no
            offset, median width).
            Arguments:
                band (str): The band
                half (int): Half-width of the box in pixels
            Returns:
                float: The fraction
        """
        # A source at the center with the stack width
        psf = self.psf[self._band(band)]
        ny, nx = self.shape
        image = self.moffat_image(self.shape, nx // 2, ny // 2, psf['alpha'], psf['beta'])

        return float(image[ny // 2 - half:ny // 2 + half + 1, nx // 2 - half:nx // 2 + half + 1].sum())

    def make_injected(self, mags, seed=0, matched=None):
        """
            Noise matches the pair of every alert, then adds one source (magnitude mags[i]) to each
            matched TEMPLATE stamp.
            Arguments:
                mags (array-like): Magnitude of the source injected in every alert
                seed (int): Seed of the random widths and offsets
                matched (tuple): The output of NoiseMatcher.match_noise with return_scale=True, if it
                                 was computed already (it takes a while)
            Returns:
                dict: sci_m and tmp_m (the matched stamps, normalized), tmp_inj (the matched template
                      with the source, normalized; None where it could not be made), sig_t (the sigma
                      in raw units the template was divided by), snr (the aperture S/N the source
                      would have in the difference stamp, NaN where it could not be made), and matched
        """
        # One random stream for the widths and offsets of all sources
        rng = np.random.default_rng(seed)

        # Match the noise of every pair, unless that was done already
        if matched is None:
            matched = self.matcher.match_noise([r['sci'] for r in self.stamps], [r['tmp'] for r in self.stamps], return_scale=True)
        sci_m, tmp_m, sigma_sci, sigma_tmp = matched

        # Add a source to every matched template
        injected, snr = [], []
        for i, r in enumerate(self.stamps):
            template = tmp_m[i]

            # Skip alerts whose noise matching failed or that have no magnitude
            if template is None or not np.isfinite(sigma_tmp[i]) or not np.isfinite(mags[i]):
                injected.append(None)
                snr.append(np.nan)
                continue

            # The source in raw flux units is divided by the sigma of the template, to get the units of the normalized stamp
            source = self.source(mags[i], r['band'], rng, shape=template.shape)
            injected.append(np.nan_to_num(template, nan=0.0) + source / sigma_tmp[i])

            # S/N the source would have in the difference stamp of this alert
            _, sigma, _ = self.diff_stats(r['diff'])
            snr.append(self.box_sum(source) / (sigma * BOX_NOISE_FACTOR) if sigma > 0 else np.nan)

        return dict(sci_m=sci_m, tmp_m=tmp_m, tmp_inj=injected, sig_t=sigma_tmp, snr=np.array(snr), matched=matched)

    def validate(self, matched=None, seed=0):
        """
            Injects the measured magnitude of every alert into its own template and compares the
            result with the real science stamp: the central flux gained, and the width of the central
            source. Prints the comparison, with a warning if the flux scale or the PSF is off.
            Arguments:
                matched (tuple): The output of NoiseMatcher.match_noise with return_scale=True, if it
                                 was computed already
                seed (int): Seed of the random widths and offsets
            Returns:
                None
        """
        # Inject the real magnitude of every alert into its template
        mags = np.array([r['diff_mag'] for r in self.stamps])
        data = self.make_injected(mags, seed=seed, matched=matched)

        # Alerts for which the science, the template and the injected stamp all exist
        ok = [i for i, (a, b, c) in enumerate(zip(data['sci_m'], data['tmp_m'], data['tmp_inj']))
              if a is not None and b is not None and c is not None]

        # Flux gained over the template: the real science stamp and the injected template
        real_gain = np.array([self._central_mean(data['sci_m'][i]) - self._central_mean(data['tmp_m'][i]) for i in ok])
        injected_gain = np.array([self._central_mean(data['tmp_inj'][i]) - self._central_mean(data['tmp_m'][i]) for i in ok])

        # Width of the central source in the real science, the injected and the plain template stamps
        width_real = np.array([self.matcher.central_width(np.nan_to_num(data['sci_m'][i])) for i in ok])
        width_injected = np.array([self.matcher.central_width(np.nan_to_num(data['tmp_inj'][i])) for i in ok])
        width_template = np.array([self.matcher.central_width(np.nan_to_num(data['tmp_m'][i])) for i in ok])

        # AUC of the width, injected against real science (0.5 means the widths are the same)
        finite_injected, finite_real = np.isfinite(width_injected), np.isfinite(width_real)
        auc_width = self.auc_score(np.r_[width_injected[finite_injected], width_real[finite_real]],
                                   np.r_[np.zeros(finite_injected.sum()), np.ones(finite_real.sum())])

        # Keep the numbers
        self.validation = dict(real_gain=float(np.median(real_gain)), inj_gain=float(np.median(injected_gain)),
                               w_real=float(np.nanmedian(width_real)), w_inj=float(np.nanmedian(width_injected)),
                               w_tmp=float(np.nanmedian(width_template)), auc_width=auc_width)
        val = self.validation

        # Print the comparison
        print("Validation: each alert's measured flare re-injected into its own (noise-matched) template, vs the real science stamp")
        print(f"  central 5x5 flux gained over the template (units of background sigma), median:  real {val['real_gain']:.2f}   injected {val['inj_gain']:.2f}")
        print(f"  central-source width (px), median:  template {val['w_tmp']:.2f}   real science {val['w_real']:.2f}   injected {val['w_inj']:.2f};"
              f"  AUC injected vs real science {val['auc_width']:.2f} (0.5 = same)")

        # Warn if the flux scale or the PSF is off
        if val['real_gain'] > 0 and not (FLUX_RATIO_RANGE[0] < val['inj_gain'] / val['real_gain'] < FLUX_RATIO_RANGE[1]):
            print("  WARNING: the injected flux differs from the real flux by more than 50%: the flux scale (zero point) is off.")
        if abs(val['w_inj'] - val['w_real']) > WIDTH_DIFFERENCE_LIMIT:
            print("  WARNING: the injected source is not as wide as the real one: the PSF model is off.")

    def create_plot(self):
        """
            Plots the fitted PSF of every band, the difference magnitudes of the real alerts, and the
            spread of the flare widths, and saves the figure in plot_file.
            Returns:
                None
        """
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))

        # The radial profile of the PSF of every band
        for band in sorted(self.psf):
            p = self.psf[band]
            radius = np.linspace(0, 12, 200)
            axes[0].semilogy(radius, (1 + radius ** 2 / p['alpha'] ** 2) ** (-p['beta']),
                             label=f"{band} FWHM {self.moffat_fwhm(p['alpha'], p['beta']):.1f} px")
        axes[0].set_xlabel("radius (px)")
        axes[0].set_ylabel("relative flux")
        axes[0].legend(fontsize=7)
        axes[0].set_title("Moffat PSF", fontsize=9)

        # The difference magnitudes of the real alerts, per band
        for band in sorted(self.psf):
            axes[1].hist([r['rec']['diff_mag'] for r in self.diagnostics['rows'] if r['rec']['band'] == band], bins=15, alpha=0.5, label=band)
        axes[1].set_xlabel("diff_mag of the real alerts")
        axes[1].legend(fontsize=7)

        # The spread of the widths of the real flares, which the injected sources copy
        axes[2].hist(self.width_ratio, bins=15)
        axes[2].set_xlabel("flare width / median width")
        axes[2].set_title("width spread used", fontsize=9)

        # Save the figure and close it to free the memory
        fig.tight_layout()
        fig.savefig(self.plot_file, dpi=PLOT_DPI)
        plt.close(fig)

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _band(self, band):
        """
            Chooses the band whose PSF and zero point are used. A band that was never fitted
            uses the first band that was.
            Arguments:
                band (str): The band of the alert
            Returns:
                str: The band that is used
        """
        return band if band in self.psf else sorted(self.psf)[0]

    def _central_mean(self, image):
        """
            Computes the mean of the central 5x5 box of a stamp, ignoring NaN pixels.
            Arguments:
                image (ndarray): The stamp
            Returns:
                float: The mean
        """
        # The center of the stamp
        ny, nx = image.shape

        return float(np.nanmean(image[ny // 2 - BOX_HALF:ny // 2 + BOX_HALF + 1, nx // 2 - BOX_HALF:nx // 2 + BOX_HALF + 1]))

    def _measure_flare(self, record):
        """
            Measures the flare in the difference stamp of one alert: background, S/N, center and width.
            Arguments:
                record (dict): One alert from self.stamps
            Returns:
                dict: rec (the alert), med and sig (background), snr, ox and oy (center offset in
                      pixels), width (rms radius in pixels) and d (the background-subtracted stamp)
        """
        # The center of the stamp
        cy, cx = self.shape[0] // 2, self.shape[1] // 2

        # Background-subtracted difference stamp, NaN pixels set to zero
        median, sigma, snr = self.diff_stats(record['diff'])
        d = np.nan_to_num(record['diff'] - median, nan=0.0)

        # Centroid of the positive light in a small box around the center
        box = d[cy - CENTROID_HALF:cy + CENTROID_HALF + 1, cx - CENTROID_HALF:cx + CENTROID_HALF + 1]
        positive = np.clip(box, 0, None)
        if positive.sum() > 0:
            yy, xx = np.mgrid[-CENTROID_HALF:CENTROID_HALF + 1, -CENTROID_HALF:CENTROID_HALF + 1]
            ox, oy = (positive * xx).sum() / positive.sum(), (positive * yy).sum() / positive.sum()
        else:
            ox = oy = 0.0

        return dict(rec=record, med=median, sig=sigma, snr=snr, ox=ox, oy=oy,
                    width=self.matcher.central_width(d, half=WIDTH_HALF), d=d)

    def _stack_flares(self, flares):
        """
            Stacks the flares into one profile: each is shifted to put its center in the middle,
            cut out, normalized to unit sum, and the median over the flares is taken.
            Arguments:
                flares (list): Measurements made by _measure_flare
            Returns:
                ndarray: The stacked profile, shape (2 * STACK_HALF + 1, 2 * STACK_HALF + 1)
        """
        # The center of the stamp
        cy, cx = self.shape[0] // 2, self.shape[1] // 2

        stack = []
        for x in flares:
            # Shift the flare to the center and cut out the stack region
            image = nd_shift(x['d'], (-x['oy'], -x['ox']), order=1, mode='nearest')
            cut = image[cy - STACK_HALF:cy + STACK_HALF + 1, cx - STACK_HALF:cx + STACK_HALF + 1]

            # Normalize to unit sum, so every flare weighs the same
            total = cut.sum()
            if total > 0:
                stack.append(cut / total)

        # The median is robust against a neighbouring star in one stamp
        return np.median(np.array(stack), axis=0)

    def _fit_moffat(self, stack):
        """
            Fits a Moffat profile to a stacked flare.
            Arguments:
                stack (ndarray): The stacked profile
            Returns:
                dict: amp, alpha (width in pixels) and beta (slope) of the best fit
        """
        # Middle of the stack
        ny, nx = stack.shape
        cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0

        # The function that is fitted, flattened because curve_fit wants a vector
        def model(_, amp, x0, y0, alpha, beta):
            return (amp * self.moffat_image(stack.shape, x0, y0, alpha, beta, FIT_OVERSAMPLE)).ravel()

        # Starting values and bounds of amplitude, x, y, alpha, beta
        p0 = [max(stack.sum(), 1e-3), cx, cy, 2.0, 3.0]
        lower = [0.0, cx - FIT_CENTER_RANGE, cy - FIT_CENTER_RANGE, ALPHA_RANGE[0], BETA_RANGE[0]]
        upper = [np.inf, cx + FIT_CENTER_RANGE, cy + FIT_CENTER_RANGE, ALPHA_RANGE[1], BETA_RANGE[1]]
        p, _ = curve_fit(model, None, stack.ravel(), p0=p0, bounds=(lower, upper), maxfev=FIT_MAX_EVAL)

        return dict(amp=p[0], alpha=p[3], beta=p[4])

    def _encircled(self, alpha, beta, radius):
        """
            Computes the fraction of a unit-flux Moffat profile inside a radius of its center
            (numerically, on a grid the size of a stamp).
            Arguments:
                alpha (float): Width of the profile in pixels
                beta (float): Slope of the wings
                radius (int or float): Radius in pixels
            Returns:
                float: The fraction of the flux inside the radius
        """
        # The profile, centerd in the stamp
        ny, nx = self.shape
        image = self.moffat_image(self.shape, (nx - 1) / 2.0, (ny - 1) / 2.0, alpha, beta)

        # Distance of every pixel from the center
        yy, xx = np.mgrid[0:ny, 0:nx]
        distance = np.hypot(xx - (nx - 1) / 2.0, yy - (ny - 1) / 2.0)

        return float(image[distance <= radius].sum())