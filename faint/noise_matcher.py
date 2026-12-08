import numpy as np

# ------------------------------
# Constants
# ------------------------------
N_BINS = 8  # Number of radial frequency bins of the noise power spectrum
MAX_LAG = 24  # Largest pixel lag of the autocorrelation that is used for the power spectrum
MIN_BACKGROUND = 100  # Fewest background pixels a stamp must have to be measured
MIN_POWER = 1e-3  # Smallest power in a bin of the power spectrum (keeps the spectrum positive)
CLIP = 4.0  # Pixels brighter than this many sigma are left out of the background (stars)
CORE_HALF = 4  # Half-width in pixels of the box that measures the width of the central source
SEED = 0  # Seed of the random noise that is added
N_ITER = 3  # Number of times the noise spectra are measured and topped up
DEPTH_TOLERANCE = 0.01  # Relative difference of the background sigmas at which the depth counts as matched
DEPTH_MAX_ITER = 8  # Most attempts to match the depth of one pair
DEPTH_FRACTION = 0.8  # Fraction of the missing noise variance added per depth attempt (keeps the match from overshooting)
MAD_TO_SIGMA = 1.4826  # Turns a median absolute deviation into a Gaussian sigma

# ------------------------------
# NoiseMatcher Class
# ------------------------------
class NoiseMatcher(object):
    """
        This class gives the science and the template stamp of every alert the same noise level
        and the same noise power spectrum, WITHOUT changing the light of the sources, so that a
        classifier cannot separate them from the background texture and the nucleus keeps the
        same brightness scale in both. Science and template stamps differ in noise level and in
        how correlated neighbouring pixels are (the template is a resampled deep coadd), and that
        alone separates them perfectly (AUC 1.00 in the shortcut check on the real stamps).
        Method: noise is ADDED, never filtered.
            0. Depth (degrade): in raw flux units, white Gaussian noise is added to the less noisy
               stamp of each pair until both have the same background sigma. Otherwise the deeper
               template shows faint background sources that the science image hides.
            1. Each stamp is normalized by its own background (median and robust sigma, center
               and bright pixels left out) and the radially averaged noise power spectrum of every
               stamp type is measured (median over all stamps of that type).
            2. The larger of the two spectra is the target. Gaussian noise with the spectrum
               (target - spectrum of the type) is added to every stamp (never negative), scaled by
               the sigma of that stamp. Both types then have the same noise spectrum in
               expectation, and the source light passes through unchanged.
            3. Optionally a common Gaussian low-pass (smooth > 0, the same for both types), then
               every stamp is normalized again.
        An older whitening filter matched the noise but scaled the light of the nucleus differently
        in the two types (a synthetic test with no flare gave a central-flux AUC of 0.33, where
        0.5 means identical). Do not bring back a filter that is different for each type.
        What it costs: the stamps end up noisier than either original, so the faintest sources are
        harder to see. What it does NOT fix: differences in sharpness (seeing) between the science
        image and the coadd, that is the shape of the nucleus itself (see central_width).
        Attributes:
            mask_half (int): Half-width of the central region left out of the background (pixels)
            smooth (int or float): Width in pixels of the optional common Gaussian low-pass (0 = none)
            degrade (bool): Whether to match the depth of each science and template pair first
    """
    def __init__(self, data_config):
        """
            Initializes the NoiseMatcher with configuration settings.
            Arguments:
                data_config (dict): Dictionary containing data configuration values
        """
        # How the background is measured and how the stamps are matched
        self.mask_half = data_config['mask_half']
        self.smooth = data_config['smooth']
        self.degrade = data_config['degrade']

    # ------------------------------
    # Public Functions
    # ------------------------------
    def match_noise(self, sci_images, tmp_images, return_scale=False):
        """
            Gives every science and template stamp the same depth, noise level and noise spectrum,
            with the source light unchanged. Each output is normalized (median 0, background
            sigma 1). The two lists must be paired: stamp i of each comes from the same alert. The
            noise spectra are measured and topped up N_ITER times, because one pass leaves a small
            residual.
            Arguments:
                sci_images (list): Science stamps (2D arrays)
                tmp_images (list): Template stamps (2D arrays), in the same order
                return_scale (bool): Whether to also return the sigma every stamp was divided by
            Returns:
                tuple: (science_matched, template_matched), two lists of arrays (None for a stamp
                       with too few background pixels). With return_scale also (scale_science,
                       scale_template), two arrays of the sigma in raw flux units that each stamp
                       was divided by (NaN where the stamp is None).
        """
        # Match the depth of every pair first, in raw flux units
        if self.degrade:
            sci_images, tmp_images = self.degrade_pairs(sci_images, tmp_images)

        # Replace NaN pixels by the median of the stamp, the Fourier transforms cannot handle them
        sci = [np.where(np.isfinite(i), np.asarray(i, float), np.nanmedian(i)) for i in sci_images]
        tmp = [np.where(np.isfinite(i), np.asarray(i, float), np.nanmedian(i)) for i in tmp_images]

        # One random stream for all the noise that is added here
        rng = np.random.default_rng(SEED + 1)

        # Measure the two noise spectra and add noise to the one that is lower, several times
        for _ in range(N_ITER):
            # The spectrum of each type and the larger one of the two, which is the target
            p_sci, p_tmp = self.class_psd(sci), self.class_psd(tmp)
            p_max = np.fmax(p_sci, p_tmp)

            # Add the missing noise to every stamp of each type
            sci = self._top_up(sci, p_sci, p_max, rng)
            tmp = self._top_up(tmp, p_tmp, p_max, rng)

        # Smooth if wanted, normalize, and keep the sigma that each stamp was divided by
        scales_sci, scales_tmp = [], []
        out_sci = [self._finish(i, scales_sci) for i in sci]
        out_tmp = [self._finish(i, scales_tmp) for i in tmp]

        # Return the scales as well if they are wanted
        if return_scale:
            return out_sci, out_tmp, np.array(scales_sci), np.array(scales_tmp)

        return out_sci, out_tmp

    def degrade_pairs(self, sci_images, tmp_images):
        """
            Adds white noise (raw units) to the less noisy stamp of each science and template pair
            until both have the same robust background sigma (within DEPTH_TOLERANCE). This is
            repeated because the robust sigma of a background that holds faint sources does not add
            in quadrature. The inputs are not changed.
            Arguments:
                sci_images (list): Science stamps (2D arrays)
                tmp_images (list): Template stamps (2D arrays), in the same order
            Returns:
                tuple: (science, template) Two new lists of arrays
        """
        # One random stream for all pairs
        rng = np.random.default_rng(SEED)
        out_sci, out_tmp = [], []

        # Go through the pairs
        for sci, tmp in zip(sci_images, tmp_images):
            # Work on copies in double precision
            sci, tmp = np.array(sci, dtype=float), np.array(tmp, dtype=float)

            # Repeat until the two background sigmas agree
            for _ in range(DEPTH_MAX_ITER):
                sigma_sci, sigma_tmp = self.robust_sigma(sci), self.robust_sigma(tmp)

                # Stop if a sigma cannot be measured, or if the two agree already
                if not (np.isfinite(sigma_sci) and np.isfinite(sigma_tmp)) or abs(sigma_sci / sigma_tmp - 1.0) < DEPTH_TOLERANCE:
                    break

                # Add white noise to the stamp that is less noisy
                if sigma_tmp < sigma_sci:
                    tmp = tmp + rng.normal(0.0, np.sqrt(DEPTH_FRACTION * (sigma_sci ** 2 - sigma_tmp ** 2)), tmp.shape)
                else:
                    sci = sci + rng.normal(0.0, np.sqrt(DEPTH_FRACTION * (sigma_tmp ** 2 - sigma_sci ** 2)), sci.shape)

            out_sci.append(sci)
            out_tmp.append(tmp)

        return out_sci, out_tmp

    def background_mask(self, image):
        """
            Finds the pixels that are used as background: finite pixels outside the central region.
            Arguments:
                image (ndarray): The stamp
            Returns:
                ndarray: Boolean mask, True for a background pixel
        """
        # The center of the stamp, where the nucleus and the flare are
        image = np.asarray(image, dtype=float)
        ny, nx = image.shape
        cy, cx = ny // 2, nx // 2

        # Finite pixels only, with the central region removed
        keep = np.isfinite(image)
        keep[max(cy - self.mask_half, 0):cy + self.mask_half + 1, max(cx - self.mask_half, 0):cx + self.mask_half + 1] = False

        return keep

    def robust_sigma(self, image):
        """
            Measures the background noise of a stamp as a robust sigma of its background pixels.
            Arguments:
                image (ndarray): The stamp
            Returns:
                float: The sigma, or NaN if there are too few background pixels
        """
        # The background pixels
        keep = self.background_mask(image)
        background = np.asarray(image, float)[keep]

        # Too few pixels to measure
        if background.size < MIN_BACKGROUND:
            return np.nan

        return float(MAD_TO_SIGMA * np.median(np.abs(background - np.median(background))))

    def normalize(self, image, clip=CLIP):
        """
            Normalizes a stamp with its own background: subtracts the median and divides by the
            robust sigma. NaN pixels become 0.
            Arguments:
                image (ndarray): The stamp
                clip (int or float): Pixels brighter than this many sigma are left out of the background
            Returns:
                tuple: (x, keep) The normalized stamp and the mask of the background pixels that
                       were used, or (None, None) if the background cannot be measured
        """
        # The background pixels
        image = np.asarray(image, dtype=float)
        keep = self.background_mask(image)
        background = image[keep]

        # Too few pixels to measure
        if background.size < MIN_BACKGROUND:
            return None, None

        # Median level and robust sigma of the background
        median = np.median(background)
        sigma = MAD_TO_SIGMA * np.median(np.abs(background - median))

        # A zero or undefined sigma cannot be used to normalize
        if not np.isfinite(sigma) or sigma <= 0:
            return None, None

        # Normalize and leave the stars out of the background
        x = np.where(np.isfinite(image), (image - median) / sigma, 0.0)
        keep = keep & (np.abs(x) <= clip)

        return x, keep

    def radial_psd(self, x, keep, n_bins=N_BINS, max_lag=MAX_LAG):
        """
            Measures the radially averaged noise power spectrum of the background from the MASKED
            AUTOCORRELATION (pairs of background pixels only, corrected for the number of pairs at
            each lag), so the hole left by the masked center does not leak power between
            frequencies. White unit-variance noise gives about 1 in every bin.
            Arguments:
                x (ndarray): The normalized stamp
                keep (ndarray): Boolean mask of the background pixels
                n_bins (int): Number of radial frequency bins
                max_lag (int or float): Largest pixel lag that is used
            Returns:
                ndarray: The power in every bin, NaN everywhere if there are too few pixels
        """
        # Zero outside the background, and the mask as numbers
        x = np.where(keep, np.asarray(x, float), 0.0)
        mask = keep.astype(float)

        # Too few background pixels to measure a spectrum
        if mask.sum() < MIN_BACKGROUND:
            return np.full(n_bins, np.nan)

        # Autocorrelation by Fourier transform, on a grid twice as large so it does not wrap around
        ny, nx = x.shape
        size = (2 * ny, 2 * nx)
        numerator = np.fft.ifft2(np.abs(np.fft.fft2(x, size)) ** 2).real
        denominator = np.fft.ifft2(np.abs(np.fft.fft2(mask, size)) ** 2).real

        # Divide by the number of pairs at each lag, and ignore lags with few pairs
        corr = np.where(denominator > 0.2 * denominator[0, 0], numerator / np.clip(denominator, 1e-9, None), 0.0)

        # Distance of every lag from zero lag
        lag_y = np.fft.fftfreq(size[0], 1.0 / size[0])[:, None]
        lag_x = np.fft.fftfreq(size[1], 1.0 / size[1])[None, :]
        radius = np.hypot(lag_y, lag_x)

        # Taper the autocorrelation smoothly to zero at max_lag
        corr = corr * np.where(radius < max_lag, 0.5 * (1.0 + np.cos(np.pi * np.clip(radius, 0, max_lag) / max_lag)), 0.0)

        # The power spectrum is the Fourier transform of the autocorrelation
        power = np.fft.fft2(corr).real
        k = self._kgrid(size)

        # Average the power in rings of constant frequency
        edges = np.linspace(0.0, 0.5 * np.sqrt(2), n_bins + 1)
        out = np.full(n_bins, np.nan)
        for i in range(n_bins):
            # The last ring includes its upper edge
            ring = (k > 0) & (k >= edges[i]) & (k < edges[i + 1] if i < n_bins - 1 else k <= edges[i + 1])
            if ring.any():
                out[i] = max(float(power[ring].mean()), MIN_POWER)

        return out

    def class_psd(self, images):
        """
            Measures the noise power spectrum of a whole type of stamps, as the median over the
            stamps of the spectrum of each one.
            Arguments:
                images (list): Stamps of one type (2D arrays)
            Returns:
                ndarray: The power in every frequency bin
        """
        # The spectrum of every stamp whose background can be measured
        psds = []
        for image in images:
            x, keep = self.normalize(image)
            if x is not None:
                psds.append(self.radial_psd(x, keep))

        # The median over the stamps
        return np.nanmedian(np.array(psds), axis=0)

    def central_width(self, x, half=CORE_HALF):
        """
            Measures how sharp the central source is: the flux-weighted rms radius in pixels of
            the positive light in the central (2*half+1)^2 box.
            Arguments:
                x (ndarray): The stamp
                half (int): Half-width of the box in pixels
            Returns:
                float: The width in pixels, or NaN if there is no positive light
        """
        # The central box, with negative pixels set to zero
        ny, nx = x.shape
        cy, cx = ny // 2, nx // 2
        box = np.clip(x[cy - half:cy + half + 1, cx - half:cx + half + 1], 0, None)

        # No light, no width
        if box.sum() <= 0:
            return np.nan

        # Distance of every pixel from the center, and the light-weighted mean square distance
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]

        return float(np.sqrt((box * (xx ** 2 + yy ** 2)).sum() / box.sum()))

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _kgrid(self, shape):
        """
            Gives the spatial frequency of every pixel of the Fourier transform of an image.
            Arguments:
                shape (tuple): Shape of the image
            Returns:
                ndarray: Frequencies in cycles per pixel, from 0 to 0.707
        """
        # Frequencies along each axis, combined into a distance from zero frequency
        fy = np.fft.fftfreq(shape[0])[:, None]
        fx = np.fft.fftfreq(shape[1])[None, :]

        return np.hypot(fx, fy)

    def _bin_centers(self, n_bins=N_BINS):
        """
            Gives the center frequency of every bin of the radial power spectrum.
            Arguments:
                n_bins (int): Number of radial frequency bins
            Returns:
                ndarray: center of every bin in cycles per pixel
        """
        # Bin edges from zero to the highest frequency, and the middle of every bin
        edges = np.linspace(0.0, 0.5 * np.sqrt(2), n_bins + 1)

        return 0.5 * (edges[:-1] + edges[1:])

    def _colored_noise(self, shape, power, rng):
        """
            Makes Gaussian noise with a given radial power spectrum (white unit noise has a power of 1).
            Arguments:
                shape (tuple): Shape of the noise image
                power (ndarray): Power in every radial frequency bin
                rng (Generator): Random number generator
            Returns:
                ndarray: The noise image
        """
        # Amplitude at every frequency, interpolated from the bins
        k = self._kgrid(shape)
        amplitude = np.sqrt(np.clip(np.interp(k, self._bin_centers(len(power)), power), 0.0, None))

        # No change of the mean level
        amplitude[0, 0] = 0.0

        # White noise shaped in Fourier space
        return np.fft.ifft2(np.fft.fft2(rng.normal(0.0, 1.0, shape)) * amplitude).real

    def _top_up(self, images, power, power_max, rng):
        """
            Adds noise to every stamp of one type until its noise spectrum reaches the target.
            Arguments:
                images (list): Stamps of one type (2D arrays)
                power (ndarray): Noise spectrum of this type
                power_max (ndarray): Target spectrum
                rng (Generator): Random number generator
            Returns:
                list: New stamps with the noise added (a stamp whose sigma cannot be measured is unchanged)
        """
        out = []
        for image in images:
            # The noise that is added is scaled by the sigma of this stamp
            sigma = self.robust_sigma(image)
            if not np.isfinite(sigma) or sigma <= 0:
                out.append(image)
            else:
                out.append(image + sigma * self._colored_noise(image.shape, np.clip(power_max - power, 0.0, None), rng))

        return out

    def _finish(self, image, scales):
        """
            Smooths a stamp if wanted and normalizes it with its background.
            Arguments:
                image (ndarray): The stamp
                scales (list): List the sigma that the stamp is divided by is appended to
            Returns:
                ndarray: The normalized stamp, or None if there are too few background pixels
        """
        # Optional common Gaussian low-pass, done in Fourier space
        y = image
        if self.smooth > 0:
            k = self._kgrid(y.shape)
            y = np.fft.ifft2(np.fft.fft2(y) * np.exp(-2.0 * np.pi ** 2 * self.smooth ** 2 * k ** 2)).real

        # Too few background pixels to normalize
        background = y[self.background_mask(y)]
        if background.size < MIN_BACKGROUND:
            scales.append(np.nan)
            return None

        # Robust sigma of the background, and the raw-units sigma that the stamp is divided by
        sigma = MAD_TO_SIGMA * np.median(np.abs(background - np.median(background)))
        scales.append(float(sigma) if sigma > 0 else 1.0)

        return (y - np.median(background)) / (sigma if sigma > 0 else 1.0)