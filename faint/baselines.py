import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift

# ------------------------------
# Constants
# ------------------------------
CENTER_HALF = 2  # Half-width in pixels of the central box that every baseline measures (2 gives 5x5 pixels)
FLUX_SCALE_ERRORS = (0.0, 0.03, 0.10)  # Relative flux-scale errors of baselines [2], [3] and [4]
FIT_HALF = 12  # Half-width in pixels of the crop used by the fitted baselines (25x25 pixels)
ANNULUS_INNER = 3.5  # Inner radius in pixels of the annulus that fixes the flux scale (keeps the flare out)
ANNULUS_OUTER = 10.0  # Outer radius in pixels of the annulus that fixes the flux scale
N_BLURS = 4  # Number of blur widths searched by baseline [6], from 0 to template_blur
SHIFT_STEPS = (-1.5, -0.75, 0.0, 0.75, 1.5)  # Shifts searched by baseline [6] per axis, in units of template_shift
MIN_BLUR = 1e-3  # Blurs narrower than this (pixels) are skipped, they change nothing
MIN_POWER = 1e-6  # Smallest sum of squares of the reference allowed in a fit (stops a division by zero)
BLUR_ORDER = 3  # Spline order of the shift that perturbs the reference (cubic)
FIT_SHIFT_ORDER = 1  # Spline order of the shifts searched by baseline [6] (linear, it is called many times)
ERROR_SEED_OFFSET = 7  # Added to the seed that draws the flux-scale errors of baselines [2] to [4]
NAME_STAMP = 'central flux, one stamp'  # Name of baseline [1]
NAME_DIFFERENCE = 'stamp - template, {percent}% flux-scale error'  # Name of baselines [2] to [4]
NAME_FITTED = 'stamp - scaled template (flux scale fitted, prior = the flux-scale error)'  # Name of baseline [5]
NAME_MATCHED = 'stamp - matched template (scale with prior, blur, shift fitted per stamp)'  # Name of baseline [6]

# ------------------------------
# Baselines Class
# ------------------------------
class Baselines(object):
    """
        This class holds the baselines that the CNN is compared with. None of them learns anything.
        A CNN that does not beat them has not learned more than classical difference imaging. Every
        baseline gives one score per stamp (higher means more likely a flare). The experiment turns
        a score into a recall by putting a threshold at 10% false positives on the template rows,
        the same rule that is used for the CNN.
            [1]  Mean flux of the central 5x5 pixels of the single stamp (no template).
            [2]  Mean flux of the central 5x5 pixels of stamp minus template, no flux-scale error.
            [3]  The same with a relative flux-scale error between the two images of 3%.
            [4]  The same with a relative flux-scale error of 10%.
            [5]  Stamp minus a template whose flux scale is fitted per stamp. The fit uses an
                 annulus around the nucleus, with a Gaussian prior around 1 of the width of the
                 simulated flux-scale error (as zero points would give in a real pipeline).
            [6]  Only when the structured mismatch is on (template_blur or template_shift above 0):
                 as [5], and the blur of the stamp and the shift of the template are fitted too,
                 on a grid, per stamp.
        A fit from a single stamp is noisy and partly degenerate with a point-source flare when
        the nucleus is itself a point source (the annulus cannot tell a scale error from an extra
        point source), so [5] and [6] can do worse than the plain difference [2] to [4]. The fair
        question for the CNN is whether it is above the best of [2] to [6] at the same flux-scale error.
        The class also makes the structured mismatch between the stamp and its reference that the
        template_blur and template_shift settings describe (perturb_reference).
        Attributes:
            gain_jitter (float): Relative flux-scale error of the template channel (also the width of the prior of [5] and [6])
            template_blur (float): Largest Gaussian blur in pixels of the reference (seeing mismatch)
            template_shift (float): Width in pixels of the random shift of the reference (registration error)

            names (list): Name of every baseline, in the order [1], [2], ...
            scores (dict): Score of every stamp for every baseline, keyed by name
    """
    def __init__(self, injection_config):
        """
            Initializes the Baselines with configuration settings.
            Arguments:
                injection_config (dict): Dictionary containing injection configuration values
        """
        # How imperfect the reference is: flux scale, seeing and registration
        self.gain_jitter = injection_config['gain_jitter']
        self.template_blur = injection_config['template_blur']
        self.template_shift = injection_config['template_shift']

        # Filled in by create_baselines
        self.names = None
        self.scores = None

    # ------------------------------
    # Public Functions
    # ------------------------------
    @staticmethod
    def central_flux(images, half=CENTER_HALF):
        """
            Measures the mean flux in the central box of every image. This is baseline [1] when the
            images are the stamps, and the core of baselines [2] to [4] when they are differences.
            Arguments:
                images (ndarray): Images, shape (N, height, width)
                half (int): Half-width of the box in pixels (2 gives 5x5 pixels)
            Returns:
                ndarray: Mean flux of the central box of every image, shape (N,)
        """
        # The center of the stamps, where the nucleus and the flare are
        cy, cx = images.shape[1] // 2, images.shape[2] // 2

        # Mean of the central box
        return images[:, cy - half:cy + half + 1, cx - half:cx + half + 1].mean(axis=(1, 2))

    @staticmethod
    def difference_flux(images, references, errors, half=CENTER_HALF):
        """
            The classical difference-imaging statistic: mean flux of the central box of the stamp
            minus the reference, where the reference is scaled by (1 + error) to model a flux-scale
            error between the two images. This is baselines [2] to [4].
            Arguments:
                images (ndarray): Stamps, shape (N, height, width)
                references (ndarray): Reference (template) of every stamp, shape (N, height, width)
                errors (ndarray): Relative flux-scale error of every stamp, shape (N,)
                half (int): Half-width of the box in pixels (2 gives 5x5 pixels)
            Returns:
                ndarray: Mean flux of the central box of every difference image, shape (N,)
        """
        # Scale every reference by its own flux-scale error, subtract it, and measure the center
        scale = (1.0 + errors)[:, None, None]

        return Baselines.central_flux(images - scale * references, half)

    def create_baselines(self, X, perturbed, jittered, real, seed=0):
        """
            Scores every stamp with baselines [1] to [6] (see the class description). [6] is only
            made when template_blur or template_shift is above 0.
            Arguments:
                X (ndarray): Matched, normalized stamps, shape (N, height, width)
                perturbed (ndarray): Reference of every stamp after the structured mismatch (perturb_reference)
                    but before any flux-scale error, shape (N, height, width). Used by [2] to [4]
                jittered (ndarray): Reference of every stamp as the CNN sees it (the perturbed reference
                    times its random flux-scale error), shape (N, height, width). Used by [5] and [6]
                real (ndarray): True for the rows that are real science stamps, shape (N,). They carry
                    their own real mismatch, so no simulated flux-scale error is added to them in [2] to [4]
                seed (int): Seed of the random flux-scale errors of [2] to [4]
            Raises:
                ValueError: If the arrays do not have the same number of rows
            Returns:
                None
        """
        # All arrays describe the same stamps
        if not (len(X) == len(perturbed) == len(jittered) == len(real)):
            raise ValueError('X, perturbed, jittered and real must have the same number of rows')

        # Baseline [1]: central flux of the single stamp
        self.names = [NAME_STAMP]
        self.scores = {NAME_STAMP: self.central_flux(X)}

        # Baselines [2] to [4]: stamp minus template, with a flux-scale error drawn per row.
        # One random generator is shared by the three, so the draws follow each other
        generator = np.random.default_rng(seed + ERROR_SEED_OFFSET)
        for error_width in FLUX_SCALE_ERRORS:
            # Random relative flux-scale error of every row, zero for the real science stamps
            errors = generator.normal(0.0, error_width, len(X)).astype(np.float32)
            errors[real] = 0.0

            # Score the stamps
            name = NAME_DIFFERENCE.format(percent=int(round(error_width * 100)))
            self.names.append(name)
            self.scores[name] = self.difference_flux(X, perturbed, errors)

        # Baseline [5]: the flux scale is fitted per stamp, with a prior of the width of the simulated error
        jittered = np.array(jittered, dtype=np.float32)
        self.names.append(NAME_FITTED)
        self.scores[NAME_FITTED] = self.matched_subtraction(X, jittered, prior=self.gain_jitter)

        # Baseline [6]: the blur and the shift are fitted too, but only if the mismatch has any
        if self.template_blur > 0 or self.template_shift > 0:
            blurs, shifts = self._search_grid()
            self.names.append(NAME_MATCHED)
            self.scores[NAME_MATCHED] = self.matched_subtraction(X, jittered, blurs, shifts, prior=self.gain_jitter)

    def perturb_reference(self, reference, generator):
        """
            Makes the structured mismatch between a stamp and its reference. The reference is
            blurred by a Gaussian of random width U(0, template_blur) pixels (seeing mismatch, the
            stamp is the sharper image) and shifted by N(0, template_shift) pixels per axis
            (registration error). Unlike a flux-scale error, the residual of a subtraction then
            has structure (a ring or a dipole around the nucleus) that scales with the nucleus flux.
            Arguments:
                reference (ndarray): The reference (template) image, shape (height, width)
                generator (numpy.random.Generator): Random numbers for the blur and the shift
            Returns:
                ndarray: The perturbed reference, float32, same shape
        """
        # Blur of random width (a width that is too small to matter is skipped)
        out = reference
        if self.template_blur > 0:
            width = generator.uniform(0.0, self.template_blur)
            if width > MIN_BLUR:
                out = gaussian_filter(out, width, mode='nearest')

        # Shift of random size in both axes
        if self.template_shift > 0:
            dy, dx = generator.normal(0.0, self.template_shift, 2)
            out = nd_shift(out, (dy, dx), order=BLUR_ORDER, mode='nearest')

        return np.asarray(out, dtype=np.float32)

    def matched_subtraction(self, X, R, blurs=(0.0,), shifts=((0.0, 0.0),), rin=ANNULUS_INNER, rout=ANNULUS_OUTER,
                            half=FIT_HALF, prior=None):
        """
            No-learning classical difference imaging with the nuisance parameters fitted per stamp.
            For every row it searches a grid of blurs of the stamp (to match a broader reference)
            and shifts of the reference. For each combination it fits the flux scale k by least
            squares in an annulus around the nucleus (rin <= r <= rout pixels, so the flare, which
            sits in the middle, does not drive the fit), and it keeps the combination with the
            smallest residual in the annulus. The score is the mean of (stamp - k * reference) in
            the central box. blurs=(0,) and shifts=((0, 0),) is a scale-only fit.
            Arguments:
                X (ndarray): Stamps, shape (N, height, width)
                R (ndarray): Reference of every stamp as the CNN sees it, shape (N, height, width)
                blurs (tuple): Blur widths of the stamp to search, in pixels
                shifts (tuple): (dy, dx) shifts of the reference to search, in pixels
                rin (float): Inner radius of the annulus in pixels
                rout (float): Outer radius of the annulus in pixels
                half (int): Half-width of the crop that is fitted, in pixels
                prior (float): Width of a Gaussian prior on k around 1 (the flux scale is known from
                    the zero points to about this accuracy). None is an unconstrained fit and 0 fixes
                    k to 1. An unconstrained fit from a single stamp is degenerate with the flare
                    when the nucleus is a point source, which is why a prior is the sensible baseline
            Returns:
                ndarray: Score of every stamp, float32, shape (N,)
        """
        # The crop that is fitted, around the center of the stamps
        c = X.shape[-1] // 2
        crop = slice(c - half, c + half + 1)
        X_crop, R_crop = X[:, crop, crop], R[:, crop, crop]

        # Distance of every crop pixel from the center, and the annulus that fixes the flux scale
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        radius = np.hypot(yy, xx)
        annulus = (radius >= rin) & (radius <= rout)

        # The central box inside the crop, where the score is measured
        box = slice(half - CENTER_HALF, half + CENTER_HALF + 1)

        # One score per stamp
        out = np.zeros(len(X), dtype=np.float32)
        for i in range(len(X)):
            # The best (smallest annulus residual) combination of blur, shift and scale so far
            best = None
            for blur in blurs:
                # Blur of the stamp, to match a reference that is broader
                x_blur = gaussian_filter(X_crop[i], blur, mode='nearest') if blur > 0 else X_crop[i]
                for dy, dx in shifts:
                    # Shift of the reference, to match a registration error
                    r_shift = nd_shift(R_crop[i], (dy, dx), order=FIT_SHIFT_ORDER, mode='nearest') if (dy or dx) else R_crop[i]

                    # Stamp and reference inside the annulus
                    a, b = x_blur[annulus], r_shift[annulus]

                    # Flux scale by least squares, with the prior if there is one
                    k = self._fit_scale(a, b, prior)

                    # Residual of the annulus after the scaled reference is subtracted
                    residual = ((a - k * b) ** 2).sum()
                    if best is None or residual < best[0]:
                        best = (residual, x_blur, r_shift, k)

            # Score: mean of the central box of the difference with the best combination
            _, x_blur, r_shift, k = best
            out[i] = (x_blur - k * r_shift)[box, box].mean()

        return out

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _search_grid(self):
        """
            Makes the grid of blurs and shifts that baseline [6] searches.
            Returns:
                tuple: (blurs, shifts) The blur widths, and the (dy, dx) shifts, in pixels
        """
        # Blurs from 0 to the largest blur of the mismatch (only 0 if there is no blur)
        blurs = tuple(np.linspace(0.0, self.template_blur, N_BLURS)) if self.template_blur > 0 else (0.0,)

        # Shifts on a square grid, in steps of the width of the shift of the mismatch (only 0 if there is no shift)
        if self.template_shift > 0:
            steps = [step * self.template_shift for step in SHIFT_STEPS]
            shifts = tuple((dy, dx) for dy in steps for dx in steps)
        else:
            shifts = ((0.0, 0.0),)

        return blurs, shifts

    def _fit_scale(self, a, b, prior):
        """
            Fits the flux scale k of the reference b to the stamp a by least squares.
            Arguments:
                a (ndarray): Stamp pixels in the annulus
                b (ndarray): Reference pixels in the annulus
                prior (float): Width of a Gaussian prior on k around 1 (None = no prior, 0 = k fixed to 1)
            Returns:
                float: The flux scale k
        """
        # No prior: plain least squares
        if prior is None:
            return (a * b).sum() / max((b * b).sum(), MIN_POWER)

        # A prior of zero width fixes the flux scale to 1
        if prior <= 0:
            return 1.0

        # Least squares with a Gaussian prior around 1 (weight w = 1 / prior^2)
        w = 1.0 / prior ** 2

        return ((a * b).sum() + w) / ((b * b).sum() + w)