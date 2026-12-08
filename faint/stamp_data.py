import astropy.io.fits as fits
import numpy as np
import pandas as pd

from .noise_matcher import NoiseMatcher

# ------------------------------
# Constants
# ------------------------------
REQUIRED_TABLE_COLUMNS = ['name', 'file']  # Columns the table written by alerce_stamps.py must have
SCIENCE_EXTENSION = 'SCI'  # Extension of a stamp file that holds the science stamp
TEMPLATE_EXTENSION = 'TEMP'  # Extension of a stamp file that holds the template stamp
DIFFERENCE_EXTENSION = 'DIFF'  # Extension of a stamp file that holds the difference stamp
R_BAND_CODES = ('zr', 'r', '2')  # Values of the band column that mean the r band (anything else is g)
FLARE_HALF = 2  # Half-width in pixels of the box that measures the flare (2 gives 5x5 pixels)
FLARE_BACKGROUND_HALF = 12  # Half-width in pixels of the central region left out of the background measurement

# ------------------------------
# StampData Class
# ------------------------------
class StampData(object):
    """
        This class turns the table of ALeRCE stamps (written by AlerceStamps) into the arrays
        that the CNN and the baselines use. Every alert gives two images of the same host: the
        science stamp (the epoch with the alert, host + flare, label 1) and the template stamp
        (the deep reference, host without the flare, label 0). Before anything else the two
        stamps of every alert are noise matched (NoiseMatcher), so the background cannot give
        the class away. Stamps are normalized: median 0 and background sigma 1.
        Per alert it also measures, from the difference and template stamps (these two are never
        given to the CNN): the flare's aperture S/N in the difference stamp, and its flux relative
        to the host core in the template.
        Output (the dictionary self.dataset, one entry per stamp, science and template of an
        alert next to each other):
            X          Matched, normalized stamps, shape (N, height, width)
            y          1 for a science stamp, 0 for a template stamp
            group      Name of the host (used to split the data, never split by image)
            band       1.0 for the r band, 0.0 for the g band
            diff_mag   Difference magnitude of the alert (NaN if the table has none)
            pair       Index of the alert, the same for its science and its template stamp
            file       Stamp file the stamp comes from
            snr        Aperture S/N of the flare in the difference stamp
            contrast   Flare flux relative to the host core in the template stamp
        Attributes:
            table_dir (str): Path to the table of stamps (table.csv written by AlerceStamps)
            mask_half (int): Half-width of the central region left out of the noise measurement
            smooth (int or float): Width in pixels of the optional common Gaussian low-pass (0 = none)
            degrade (bool): Whether to match the depth of each science and template pair first

            matcher (NoiseMatcher): Gives the science and template stamps the same noise
            table (DataFrame): One row per stamp file
            stamps (list): One dictionary per stamp file (name, file, band, sci, tmp)
            dataset (dict): The arrays described above
    """
    def __init__(self, data_config):
        """
            Initializes the StampData with configuration settings.
            Arguments:
                data_config (dict): Dictionary containing data configuration values
        """
        # Where the table of stamps is and how the stamps are noise matched
        self.table_dir = data_config['table_dir']
        self.mask_half = data_config['mask_half']
        self.smooth = data_config['smooth']
        self.degrade = data_config['degrade']

        # The object that matches the noise of the science and template stamps
        self.matcher = NoiseMatcher(data_config)

        # Filled in by load_table, load_arrays and build_dataset
        self.table = None
        self.stamps = None
        self.dataset = None

    # ------------------------------
    # Public Functions
    # ------------------------------
    @staticmethod
    def to_input(X, band, blank_half=None, ref=None):
        """
            Makes the input of the CNN: the asinh of the sigma-normalized stamp, optionally with a
            blanked centre, and a constant band channel. With ref (the unmodified template in the
            same flux units) the input has three channels: stamp, template, band.
            Arguments:
                X (ndarray): Normalized stamps, shape (N, height, width)
                band (ndarray): Band of every stamp, 1.0 for r and 0.0 for g, shape (N,)
                blank_half (int): Half-width of the central box set to zero (None = no blanking)
                ref (ndarray): Unmodified template of every stamp, shape (N, height, width)
            Returns:
                ndarray: The CNN input, shape (N, 2, height, width) or (N, 3, height, width) with ref
        """
        # The asinh keeps faint noise linear and tames the bright nucleus
        x = np.arcsinh(X).astype(np.float32)

        # Blank the centre, this is the control that tests whether the CNN uses the nucleus
        if blank_half is not None:
            h, w = x.shape[1:]
            cy, cx = h // 2, w // 2
            x[:, cy - blank_half:cy + blank_half + 1, cx - blank_half:cx + blank_half + 1] = 0.0

        # The band becomes an image channel that is the same value in every pixel
        ch = np.broadcast_to(band[:, None, None], x.shape).astype(np.float32)

        # Stamp, template and band channels
        if ref is not None:
            return np.stack([x, np.arcsinh(ref).astype(np.float32), ch], axis=1)

        # Stamp and band channels
        return np.stack([x, ch], axis=1)

    def create_dataset(self):
        """
            Runs the full workflow: loads the table, reads the stamp files and builds the
            noise-matched dataset.
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns or no stamp can be used
            Returns:
                None
        """
        # Read the table, then the stamps it lists, then match and normalize them
        self.load_table()
        self.load_arrays()
        self.build_dataset()

    def load_table(self):
        """
            Loads the table of stamps and checks that it has the columns that are used.
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns
            Returns:
                None
        """
        # Read the table
        self.table = pd.read_csv(self.table_dir)

        # Check that the table has the columns that are used
        for column in REQUIRED_TABLE_COLUMNS:
            if column not in self.table.columns:
                raise ValueError(f"The table {self.table_dir} needs a column '{column}' (use the table written by alerce_stamps.py)")

    def load_arrays(self):
        """
            Reads the science and template stamp of every file in the table. A file that cannot
            be read is skipped with a message.
            Returns:
                None
        """
        # One dictionary per stamp file
        self.stamps = []

        # Go through the stamp files of the table
        for _, row in self.table.iterrows():
            try:
                # Read the science and template stamps as double precision arrays
                with fits.open(row['file']) as hdul:
                    self.stamps.append(dict(name=row['name'], file=row['file'], band=row.get('filtercode', ''),
                                            sci=np.array(hdul[SCIENCE_EXTENSION].data, dtype=float),
                                            tmp=np.array(hdul[TEMPLATE_EXTENSION].data, dtype=float)))

            # A missing or damaged file must not stop the others
            except Exception as exc:
                print(f"skipped {row['file']}: {exc}")

    def build_dataset(self):
        """
            Noise matches the science and template stamp of every alert and puts all stamps in
            one dictionary (see the class description). Alerts whose science and template shapes
            differ, or whose shape is not the most common one, are left out.
            Raises:
                ValueError: If load_arrays has not been run, or no stamp can be used
            Returns:
                None
        """
        # The stamps must have been read
        if not self.stamps:
            raise ValueError("There are no stamps: run load_table() and load_arrays() first, and check the table")

        # Per file information of the table, such as the difference magnitude
        info = self.table.drop_duplicates('file').set_index('file')

        # Keep the stamps whose science and template shapes agree
        keep = [r for r in self.stamps if r['sci'].shape == r['tmp'].shape]
        if len(keep) < len(self.stamps):
            print(f"skipped {len(self.stamps) - len(keep)} stamps whose science and template shapes differ")

        # Keep only the most common shape, so that all stamps can go in one array
        shapes = pd.Series([r['sci'].shape for r in keep]).value_counts()
        if shapes.empty:
            raise ValueError("No stamp has a science and a template array of the same shape")
        keep = [r for r in keep if r['sci'].shape == shapes.index[0]]

        # Give the science and template stamp of every alert the same noise, and normalize them
        sci_matched, tmp_matched = self.matcher.match_noise([r['sci'] for r in keep], [r['tmp'] for r in keep])

        # One entry per stamp: two per alert, science first
        X, y, group, band, diff_mag, pair, files = [], [], [], [], [], [], []
        for i, (r, sci, tmp) in enumerate(zip(keep, sci_matched, tmp_matched)):
            # The matching fails for a stamp without enough background pixels, so skip that alert
            if sci is None or tmp is None:
                continue

            # Band as a number, and the difference magnitude of the alert
            row = info.loc[r['file']]
            band_value = 1.0 if str(r['band']) in R_BAND_CODES else 0.0
            dmag = float(row['diff_mag']) if 'diff_mag' in info.columns else np.nan

            # The science stamp is class 1, the template stamp class 0, both belong to the same alert
            for image, label in ((sci, 1), (tmp, 0)):
                X.append(np.nan_to_num(image, nan=0.0))
                y.append(label)
                group.append(r['name'])
                band.append(band_value)
                diff_mag.append(dmag)
                pair.append(i)
                files.append(r['file'])

        # Measure the flare in the difference and template stamps (not seen by the CNN)
        snr, contrast = self.flare_metrics(files)

        # Put everything in one dictionary
        self.dataset = dict(X=np.array(X, dtype=np.float32), y=np.array(y), group=np.array(group),
                            band=np.array(band, dtype=np.float32), diff_mag=np.array(diff_mag, dtype=float),
                            pair=np.array(pair), file=np.array(files),
                            snr=np.array([snr[f] for f in files], dtype=float),
                            contrast=np.array([contrast[f] for f in files], dtype=float))

    def flare_metrics(self, files, half=FLARE_HALF):
        """
            Measures, per alert, from the difference and template stamps: the flare's aperture S/N
            in the difference image, and its flux relative to the host core in the template. The
            aperture is the central (2*half+1)^2 box, and each stamp is background subtracted with
            the median and the robust sigma of its outer region.
            Arguments:
                files (list): Stamp files, repeated names are measured once
                half (int): Half-width of the aperture box in pixels
            Returns:
                tuple: (snr, contrast) Two dictionaries from file name to value (NaN if it could not be measured)
        """
        snr, contrast = {}, {}

        # Measure every file once
        for file in sorted(set(files)):
            try:
                # Aperture flux of the flare in the difference stamp and of the host core in the template
                with fits.open(file) as hdul:
                    flux_diff, noise_diff = self._aperture(hdul[DIFFERENCE_EXTENSION].data, half)
                    flux_temp, _ = self._aperture(hdul[TEMPLATE_EXTENSION].data, half)

                # Signal to noise of the flare, and the flare relative to the core of the host
                snr[file] = flux_diff / noise_diff if noise_diff > 0 else np.nan
                contrast[file] = flux_diff / flux_temp if flux_temp > 0 else np.nan

            # A file that cannot be read gets NaN and does not stop the others
            except Exception:
                snr[file] = contrast[file] = np.nan

        return snr, contrast

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _aperture(self, image, half):
        """
            Measures the flux in the central box of a stamp and the noise of that box.
            Arguments:
                image (ndarray): The stamp
                half (int): Half-width of the box in pixels
            Returns:
                tuple: (flux, noise) Background-subtracted sum of the box, and the noise of that sum
        """
        # The centre of the stamp, where the nucleus and the flare are
        image = np.asarray(image, float)
        ny, nx = image.shape
        cy, cx = ny // 2, nx // 2

        # The background is every finite pixel outside the central region
        keep = np.isfinite(image)
        keep[max(cy - FLARE_BACKGROUND_HALF, 0):cy + FLARE_BACKGROUND_HALF + 1,
             max(cx - FLARE_BACKGROUND_HALF, 0):cx + FLARE_BACKGROUND_HALF + 1] = False
        background = image[keep]

        # Median level and robust sigma of the background (1.4826 turns the MAD into a sigma)
        median = np.median(background)
        sigma = 1.4826 * np.median(np.abs(background - median))

        # Sum of the box after the background is removed, and the noise of a sum of that many pixels
        box = image[cy - half:cy + half + 1, cx - half:cx + half + 1] - median

        return float(np.nansum(box)), float(sigma * np.sqrt(box.size))