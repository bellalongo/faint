import numpy as np
import pandas as pd

# ------------------------------
# Constants
# ------------------------------
CATALOG_COLUMNS = ['AGN_name', 
                   'RA', 'DEC', 
                   'z', 
                   'type', 
                   'ALeRCE', 
                   't0', 'te', 'tg',
                   'A_g', 'A_r', 
                   'r0_g', 'r0_r']  # Columns of the He et al. (2025) catalog that are used
DURATION_PERCENTILE = 10  # Percentile of the flare duration printed in the summary

# ------------------------------
# TargetList Class
# ------------------------------
class TargetList(object):
    """
        This class turns the He et al. (2025) AGN flare catalog (github.com/Lyle0831/AGN-Flares)
        into the list of targets that alerce_stamps.py reads. It drops objects labelled as
        blazars, supernovae or bogus, requires the flare peak to fall inside the ZTF baseline,
        applies optional redshift and ALeRCE cuts, and saves the targets to a CSV file.
        To add TDEs, make a CSV with the columns name, ra, dec and mjd_peak and concatenate it
        with the saved targets. Peak times must be MJD
        Attributes:
            catalog_dir (str): Path to the catalog CSV (AGNFRC.csv is recommended)
            targets_file (str): Path of the targets CSV to write

            exclude_types (list): Values of the catalog 'type' column to drop
            exclude_alerce (list): ALeRCE classes to drop
            min_mjd (int or float): Earliest allowed flare peak (MJD)
            max_mjd (int or float): Latest allowed flare peak (MJD)
            min_dec (int or float): Lowest allowed declination in degrees
            max_z (int or float): Keep flares with z <= max_z (0 = no cut)
            require_alerce (bool): Whether to keep only flares whose AGN has an ALeRCE class
            max_n (int): Size of a random subsample (0 = keep all)
            seed (int): Random seed of the subsample

            catalog (DataFrame): The catalog after cuts
            catalog_size (int): Number of flares in the catalog before cuts
            targets (DataFrame): The target table that is saved
    """
    def __init__(self, target_config):
        """
            Initializes the TargetList with configuration settings.
            Arguments:
                target_config (dict): Dictionary containing target configuration values
        """
        self.catalog_dir = target_config['catalog_dir']
        self.targets_file = target_config['targets_file']

        self.exclude_types = target_config['exclude_types']
        self.exclude_alerce = target_config['exclude_alerce']
        self.min_mjd = target_config['min_mjd']
        self.max_mjd = target_config['max_mjd']
        self.min_dec = target_config['min_dec']
        self.max_z = target_config['max_z']
        self.require_alerce = target_config['require_alerce']
        self.max_n = target_config['max_n']
        self.seed = target_config['seed']

        self.catalog = None
        self.catalog_size = None
        self.targets = None

    # ------------------------------
    # Public Functions
    # ------------------------------
    @staticmethod
    def flare_fraction(obsmjd, t0, te, tg):
        """
            Calculates the model flare flux as a fraction of the peak amplitude
            (He et al. 2025, Eq. 5, without the baseline).
            Arguments:
                obsmjd (float or ndarray): Observation time(s) in MJD
                t0 (float): Flare peak time in MJD
                te (float): Decay time in days
                tg (float): Rise time in days
            Returns:
                ndarray: Flare flux divided by the peak amplitude, 1 at t0
        """
        t = np.asarray(obsmjd, dtype=float)

        # Gaussian rise before the peak, exponential decay after it
        return np.where(t <= t0, np.exp(-((t - t0) ** 2) / (2.0 * tg ** 2)), np.exp(-(t - t0) / te))

    def create_targets(self):
        """
            Runs the full workflow: loads the catalog, applies the cuts, takes the subsample,
            builds the target table and saves it.
            Raises:
                FileNotFoundError: If the catalog file does not exist
                ValueError: If the catalog lacks required columns or no flares are left after the cuts
            Returns:
                None
        """
        self.load_catalog()
        self.apply_cuts()
        self.subsample()
        self.build_targets()
        self.save_targets()

    def load_catalog(self):
        """
            Loads the catalog and checks that it has the columns that are used.
            Raises:
                FileNotFoundError: If the catalog file does not exist
                ValueError: If the catalog lacks required columns
            Returns:
                None
        """
        # Read the catalog
        self.catalog = pd.read_csv(self.catalog_dir)
        self.catalog_size = len(self.catalog)

        # Check that the catalog has the columns that are used
        for column in CATALOG_COLUMNS:
            if column not in self.catalog.columns:
                raise ValueError(f"The catalog {self.catalog_dir} needs a column '{column}'")

    def apply_cuts(self):
        """
            Drops unwanted object types, flares outside the ZTF baseline and, if requested,
            flares without an ALeRCE class or above the redshift limit.
            Raises:
                ValueError: If no flares are left after the cuts
            Returns:
                None
        """
        catalog = self.catalog

        # Drop objects the catalog or ALeRCE labels as blazars, supernovae or bogus
        catalog = catalog[~catalog['type'].isin(self.exclude_types)]
        catalog = catalog[~catalog['ALeRCE'].isin(self.exclude_alerce)]

        # Require the flare peak to fall inside the ZTF baseline
        catalog = catalog[(catalog['t0'] >= self.min_mjd) & (catalog['t0'] <= self.max_mjd) & (catalog['DEC'] >= self.min_dec)]

        # Optional cuts
        if self.require_alerce:
            catalog = catalog[catalog['ALeRCE'].notna()]

        if self.max_z:
            catalog = catalog[catalog['z'] <= self.max_z]

        print(f"{self.catalog_size} flares -> {len(catalog)} after cuts")

        if len(catalog) == 0:
            raise ValueError("No flares are left after the cuts")

        self.catalog = catalog

    def subsample(self):
        """
            Takes a random subsample of the flares if max_n is set and smaller than the catalog.
            Returns:
                None
        """
        if self.max_n and len(self.catalog) > self.max_n:
            self.catalog = self.catalog.sample(self.max_n, random_state=self.seed)

    def build_targets(self):
        """
            Builds the target table, with the columns that alerce_stamps.py reads.
            Returns:
                None
        """
        catalog = self.catalog

        self.targets = pd.DataFrame({
            'name': catalog['AGN_name'], 'ra': catalog['RA'], 'dec': catalog['DEC'], 'mjd_peak': catalog['t0'],
            'z': catalog['z'], 'alerce': catalog['ALeRCE'], 'has_alerce': catalog['ALeRCE'].notna(), 'cat_type': catalog['type'],
            'te_days': catalog['te'], 'tg_days': catalog['tg'],
            'amp_over_base_g': catalog['A_g'] / catalog['r0_g'], 'amp_over_base_r': catalog['A_r'] / catalog['r0_r'],
        })

    def save_targets(self):
        """
            Saves the target table to targets_file and prints a short summary.
            Returns:
                None
        """
        self.targets.to_csv(self.targets_file, index=False)
        print(f"wrote {len(self.targets)} targets -> {self.targets_file}")

        # Flare duration (rise + decay)
        duration = self.targets['te_days'] + self.targets['tg_days']
        print(f"flare duration (te+tg) median/{DURATION_PERCENTILE}th pct, days:",
              float(np.median(duration)), float(np.percentile(duration, DURATION_PERCENTILE)))