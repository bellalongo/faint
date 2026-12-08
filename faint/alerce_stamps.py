from alerce.core import Alerce
from concurrent.futures import ThreadPoolExecutor, as_completed
import astropy.io.fits as fits
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import pandas as pd
import socket
import threading
import time
from tqdm import tqdm
import warnings

from .targets import TargetList

# ------------------------------
# Constants
# ------------------------------
FID_TO_BAND = {1: 'zg', 2: 'zr', 3: 'zi'}  # ZTF filter id to band name
STAMP_NAMES = ('SCI', 'TEMP', 'DIFF')  # Extensions of a stamp file: science, template, difference
NEEDED_DET_COLUMNS = {'candid', 'mjd', 'fid', 'magpsf'}  # Detection columns that must exist
DETECTION_COLUMNS = ('candid', 'mjd', 'fid', 'magpsf', 'sigmapsf', 'isdiffpos')  # Detection columns that are kept
TRUE_SIGNS = ('t', 'true', '1', '1.0', '+1')  # Values of isdiffpos for a positive difference
FALSE_SIGNS = ('f', 'false', '-1', '-1.0', '0')  # Values of isdiffpos for a negative difference
TABLE_FILE = 'table.csv'  # Name of the table of stamps written in out_dir
PREVIEW_FILE = 'preview.png'  # Name of the preview figure written in out_dir
SOCKET_TIMEOUT = 60  # Seconds before a stalled request fails and is retried
RETRY_TRIES = 3  # Attempts per ALeRCE request
RETRY_PAUSE = 3.0  # Seconds, multiplied by the attempt number between attempts
REQUIRED_TARGET_COLUMNS = ['name', 'ra', 'dec']  # Columns the targets file must have

# ------------------------------
# AlerceStamps Class
# ------------------------------
class AlerceStamps(object):
    """
        This class downloads ALeRCE alert stamps (science, template and difference images) for
        the targets in a CSV file. One ALeRCE alert is one ZTF epoch in which the source was
        detected in the difference image, so every stamp comes with a measured brightness
        (difference-image PSF magnitude, magpsf). Per target and band, n_per_band detections are
        chosen spread evenly in difference magnitude from the brightest to the faintest.
        By default only positive differences (source brighter than the template) are kept.
        Limits to keep in mind: only epochs where ZTF fired an alert exist, so there are no
        non-detections and no faint end, and targets with no ALeRCE object are skipped.
        Output:
            out_dir/name/oid_candid_band.fits   Primary header with OID, CANDID, MJD, BAND, MAGPSF
                                                and the extensions SCI, TEMP, DIFF
            out_dir/table.csv                   One row per stamp (role = 'alert')
            out_dir/preview.png                 n_preview random stamps, for a visual check
        Attributes:
            targets_file (str): Path to the targets CSV (name, ra, dec; optional mjd_peak, te_days, tg_days)
            out_dir (str): Folder for the stamps, the table and the preview
            bands (list): Bands to download ('zg', 'zr', 'zi')
            n_per_band (int): Detections per band, spread evenly in difference magnitude
            include_negative_diff (bool): Whether to keep epochs fainter than the template
            radius (int or float): Cone-search radius in arcsec
            cache_dir (str): Folder where the detections of each object are cached
            keep_cols (list): Target columns copied into the table
            workers (int): Number of targets processed at the same time
            sleep (int or float): Seconds between stamp requests per worker
            n_preview (int): Number of random stamps in the preview (0 = no preview)

            targets (DataFrame): The targets that are downloaded
            table (DataFrame): One row per stamp
    """
    def __init__(self, alerce_config):
        """
            Initializes the AlerceStamps with configuration settings.
            Arguments:
                alerce_config (dict): Dictionary containing ALeRCE download configuration values
        """
        # Where the targets come from and where the output goes
        self.targets_file = alerce_config['targets_file']
        self.out_dir = alerce_config['out_dir']

        # Which detections are chosen
        self.bands = alerce_config['bands']
        self.n_per_band = alerce_config['n_per_band']
        self.include_negative_diff = alerce_config['include_negative_diff']

        # How ALeRCE is queried
        self.radius = alerce_config['radius']
        self.cache_dir = alerce_config['cache_dir']
        self.keep_cols = alerce_config['keep_cols']
        self.workers = alerce_config['workers']
        self.sleep = alerce_config['sleep']

        # How many stamps are drawn in the preview
        self.n_preview = alerce_config['n_preview']

        # Filled in by load_targets and save_table
        self.targets = None
        self.table = None

        # One ALeRCE client per thread, and the progress bar that shows the current step
        self._local = threading.local()
        self._bar = None

    # ------------------------------
    # Public Functions
    # ------------------------------
    @staticmethod
    def write_stamp_file(path, arrays, meta):
        """
            Writes one stamp file: a primary header with the metadata and one extension per image.
            Arguments:
                path (str or Path): File to write
                arrays (list): The science, template and difference arrays, in that order
                meta (dict): Values for the primary header (keys are cut to 8 upper-case letters)
            Returns:
                None
        """
        # Start with an empty header
        header = fits.Header()

        # Go through every value that should be stored in the header
        for key, value in meta.items():
            # A header cannot hold NaN or inf, so those values are skipped
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                continue

            # Header keys are at most 8 upper-case letters, and numpy values become plain python values
            header[key[:8].upper()] = value.item() if hasattr(value, 'item') else value

        # Make the primary HDU (header only) and one image HDU per array
        hdus = [fits.PrimaryHDU(header=header)] + [fits.ImageHDU(a, name=n) for n, a in zip(STAMP_NAMES, arrays)]

        # Write all of them to one file
        fits.HDUList(hdus).writeto(path, overwrite=True)

    def download_stamps(self):
        """
            Runs the full workflow: loads the targets, downloads the stamps of every target,
            saves the table and, if requested, the preview. Stamps that already exist are
            not downloaded again, and a new table is appended to an existing one.
            Raises:
                FileNotFoundError: If the targets file does not exist
                ValueError: If the targets file lacks required columns
            Returns:
                None
        """
        # A stalled request must fail (and be retried), not hang
        socket.setdefaulttimeout(SOCKET_TIMEOUT)

        # Hide the FutureWarning that this module triggers when it reads the detections
        warnings.filterwarnings('ignore', category=FutureWarning, module=__name__)

        # Read the targets and make the output folder
        self.load_targets()
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)

        # First bar counts the targets, second bar shows the step that is running now
        bar = tqdm(total=len(self.targets), unit='target', dynamic_ncols=True, position=0)
        self._bar = tqdm(unit='stamp', dynamic_ncols=True, position=1, leave=False,
                         bar_format='{desc} {n_fmt} stamps [{elapsed}]')

        # Collect the table rows of all targets, and count the targets that got stamps
        all_rows, n_ok = [], 0

        # Process several targets at the same time
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            # Start the download of every target
            futures = [executor.submit(self.process_target, row) for _, row in self.targets.iterrows()]

            # Handle each target as soon as it is finished
            for i, future in enumerate(as_completed(futures), 1):
                # A target that crashed must not stop the others
                try:
                    name, rows, message = future.result()
                except Exception as exc:
                    name, rows, message = '?', [], f"FAILED: {exc}"

                # Keep the rows and count the target if it got any stamps
                all_rows += rows
                n_ok += bool(rows)

                # Print the result above the bars and move the target bar one step
                bar.write(f"[{i}/{len(futures)}] {name}: {message}")
                bar.set_postfix(stamps=len(all_rows), ok=n_ok)
                bar.update(1)

        # Close the bars
        self._bar.close()
        self._bar = None
        bar.close()

        # Save the table of stamps
        self.save_table(all_rows)
        print(f"Done. {n_ok}/{len(self.targets)} targets with stamps, {len(self.table)} stamps total -> {Path(self.out_dir) / TABLE_FILE}")

        # Make the preview, if it is wanted and there is something to show
        if self.n_preview and not self.table.empty:
            self.create_preview()
            print(f"wrote {Path(self.out_dir) / PREVIEW_FILE}")

    def load_targets(self):
        """
            Loads the targets file and checks that it has the columns that are used.
            Raises:
                FileNotFoundError: If the targets file does not exist
                ValueError: If the targets file lacks required columns
            Returns:
                None
        """
        # Read the targets file
        self.targets = pd.read_csv(self.targets_file)

        # Check that the targets file has the columns that are used
        for column in REQUIRED_TARGET_COLUMNS:
            if column not in self.targets.columns:
                raise ValueError(f"The targets file {self.targets_file} needs a column '{column}'")

    def process_target(self, row):
        """
            Finds the ALeRCE object of one target, chooses its detections and downloads the stamps.
            Arguments:
                row (Series): One row of the targets file
            Returns:
                tuple: (name, rows, message) The target name, a list of table rows and a short status message
        """
        # Read the name and position of the target
        name, ra, dec = str(row['name']), float(row['ra']), float(row['dec'])

        # Each thread uses its own ALeRCE client
        client = self._get_client()

        # Find the ALeRCE object at the position of the target
        self._status(f"{name[:18]}: looking up ALeRCE object")
        try:
            oid = self._retry(lambda: self._find_oid(client, ra, dec))
        except RuntimeError as exc:
            return name, [], f"ALeRCE query failed: {exc}"

        # A target without an ALeRCE object is skipped
        if oid is None:
            return name, [], "no ALeRCE object"

        # Get all detections of the object
        self._status(f"{name[:18]}: fetching detections")
        try:
            detections = self._retry(lambda: self._get_detections(client, oid))
        except RuntimeError as exc:
            return name, [], f"detections failed: {exc}"

        # An object without detections has nothing to download
        if detections is None or detections.empty:
            return name, [], f"{oid}: no detections"

        # The detections must have the columns that the selection needs
        if not NEEDED_DET_COLUMNS <= set(detections.columns):
            return name, [], f"{oid}: unexpected detection columns {list(detections.columns)}"

        # Choose the detections that are downloaded
        picks = self._select_detections(detections)
        if picks.empty:
            return name, [], f"{oid}: no usable detections ({self._describe_detections(detections)})"

        # Read the flare model of the target, if it has one (NaN if it has none)
        mjd_peak = row.get('mjd_peak', np.nan)
        te, tg = row.get('te_days', np.nan), row.get('tg_days', np.nan)

        # Copy the extra target columns that were asked for into every table row
        extra = {c: row[c] for c in self.keep_cols if c in row.index}

        # Every target gets its own folder of stamps
        target_dir = Path(self.out_dir) / name

        # Go through the chosen detections, band by band, from bright to faint
        rows = []
        for _, d in picks.sort_values(['band', 'magpsf']).iterrows():
            # The file name holds the object id, the alert id and the band
            file = target_dir / f"{oid}_{int(d['candid'])}_{d['band']}.fits"

            # Skip the download if the file is already there
            if not file.exists():
                # Download the three stamps of this alert
                self._status(f"{name[:18]}: stamp {len(rows) + 1}/{len(picks)}")
                try:
                    arrays = self._fetch_stamps(client, oid, d['candid'])
                except RuntimeError:
                    arrays = None

                # Wait a moment so that ALeRCE is not flooded with requests
                time.sleep(self.sleep)

                # A stamp that could not be downloaded or is unusable is skipped
                if arrays is None:
                    continue

                # Write the stamp, with the alert in the header
                target_dir.mkdir(parents=True, exist_ok=True)
                self.write_stamp_file(file, arrays, dict(target=name, oid=oid, candid=int(d['candid']), mjd=float(d['mjd']),
                                                         band=d['band'], magpsf=float(d['magpsf']),
                                                         sigmapsf=float(d.get('sigmapsf', np.nan)),
                                                         isdiffpos=int(d['diff_sign']) if pd.notna(d['diff_sign']) else 0))

            # Move the stamp counter of the second bar
            if self._bar is not None:
                self._bar.update(1)

            # Model flare flux at this epoch as a fraction of the peak (NaN if the target has no flare model)
            flare_frac = (float(TargetList.flare_fraction(d['mjd'], mjd_peak, te, tg))
                          if all(pd.notna(v) for v in (mjd_peak, te, tg)) else np.nan)

            # Add the row of this stamp to the table
            rows.append({'name': name, 'ra': ra, 'dec': dec, 'mjd_peak': mjd_peak, 'role': 'alert', 'oid': oid,
                         'candid': int(d['candid']), 'obsmjd': float(d['mjd']), 'filtercode': d['band'],
                         'diff_mag': float(d['magpsf']), 'diff_magerr': float(d.get('sigmapsf', np.nan)),
                         'diff_sign': d['diff_sign'], 'flare_frac': flare_frac, 'file': str(file), **extra})

        return name, rows, f"{oid}: {len(rows)} stamps"

    def save_table(self, rows):
        """
            Builds the table of stamps and saves it in out_dir. If a table already exists the
            new rows are appended to it, and a stamp that is in both is kept once.
            Arguments:
                rows (list): Table rows, one dictionary per stamp
            Returns:
                None
        """
        # Make the table from the new rows and set where it is saved
        table = pd.DataFrame(rows)
        path = Path(self.out_dir) / TABLE_FILE

        # Append to an existing table, and keep a stamp that is in both only once
        if path.exists() and not table.empty:
            table = pd.concat([pd.read_csv(path), table]).drop_duplicates(subset='file')

        # Save the table and keep it
        table.to_csv(path, index=False)
        self.table = table

    def create_preview(self, seed=0):
        """
            Plots the science, template and difference stamp of n_preview random alerts,
            for a visual check, and saves the figure in out_dir.
            Arguments:
                seed (int): Random seed of the choice of alerts
            Returns:
                None
        """
        # Choose the alerts that are shown, and make one row of three panels per alert
        sample = self.table.sample(min(self.n_preview, len(self.table)), random_state=seed)
        fig, axs = plt.subplots(len(sample), 3, figsize=(6.6, 2.2 * len(sample)), squeeze=False)

        # Go through the chosen alerts, one row of panels each
        for r, (_, m) in enumerate(sample.iterrows()):
            # Open the stamp file
            with fits.open(m['file']) as hdul:
                # Go through science, template and difference
                for c, extension in enumerate(STAMP_NAMES):
                    # Read the image, with NaN pixels set to zero, and measure its scatter
                    image = np.nan_to_num(hdul[extension].data.astype(float))
                    sigma = np.nanstd(image) or 1.0

                    # Show the stamp on an arcsinh scale in units of its own scatter
                    axs[r, c].imshow(np.arcsinh((image - np.median(image)) / sigma), origin='lower', cmap='gray')

                    # Remove the axis ticks, they carry no information
                    axs[r, c].set_xticks([])
                    axs[r, c].set_yticks([])

                    # Name the columns in the first row only
                    if r == 0:
                        axs[r, c].set_title(extension)

            # Label the row with the target name, the band and the difference magnitude
            axs[r, 0].set_ylabel(f"{m['name'][:10]}\n{m['filtercode']} {m['diff_mag']:.1f}", fontsize=7)

        # Save the figure and close it to free the memory
        fig.tight_layout()
        fig.savefig(Path(self.out_dir) / PREVIEW_FILE, dpi=110)
        plt.close(fig)

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _status(self, message):
        """
            Shows what is happening right now on the second progress bar.
            Arguments:
                message (str): Text to show (cut to 60 characters)
            Returns:
                None
        """
        # Only possible while the bar exists. The text is padded so that a shorter text covers a longer one
        if self._bar is not None:
            self._bar.set_description_str(message[:60].ljust(60))

    def _get_client(self):
        """
            Gets the ALeRCE client of the current thread, making it the first time.
            Returns:
                Alerce: The ALeRCE client
        """
        # Make a client the first time this thread asks for one
        if not hasattr(self._local, 'client'):
            self._local.client = Alerce()

        return self._local.client

    def _retry(self, function, tries=RETRY_TRIES, pause=RETRY_PAUSE):
        """
            Calls a function and tries again, with growing pauses, if it raises an error
            (network error, bad gzip from a 404, ...).
            Arguments:
                function (callable): Function without arguments
                tries (int): Number of attempts
                pause (float): Seconds, multiplied by the attempt number between attempts
            Raises:
                RuntimeError: If every attempt failed
            Returns:
                any: What the function returns
        """
        # Remember the last error, to report it if every attempt fails
        last = None

        # Try the call up to `tries` times
        for k in range(tries):
            try:
                return function()
            except Exception as exc:
                last = exc

                # Wait longer after every failed attempt
                time.sleep(pause * (k + 1))

        raise RuntimeError(f"{type(last).__name__}: {last}")

    def _call(self, function, *args, **kwargs):
        """
            Calls an ALeRCE client method with survey='ztf'. Older client versions do not
            take that argument, so the call is repeated without it.
            Arguments:
                function (callable): Client method
            Returns:
                any: What the method returns
        """
        # Newer client versions need to be told which survey to use
        try:
            return function(*args, survey='ztf', **kwargs)

        # Older client versions do not have the survey argument and only know ZTF
        except TypeError:
            return function(*args, **kwargs)

    def _sign(self, value):
        """
            Converts an isdiffpos value to +1 (brighter than the template) or -1 (fainter).
            Arguments:
                value (any): The isdiffpos value, for example 't', 'f', 1 or -1
            Returns:
                int or float: +1, -1, or NaN if the value is not recognised
        """
        # ALeRCE writes the sign in several ways, so compare it as lower-case text
        text = str(value).strip().lower()

        # Brighter than the template
        if text in TRUE_SIGNS:
            return 1

        # Fainter than the template
        if text in FALSE_SIGNS:
            return -1

        # Anything else is unknown
        return np.nan

    def _find_oid(self, client, ra, dec):
        """
            Finds the nearest ALeRCE ZTF object within the cone-search radius.
            Arguments:
                client (Alerce): The ALeRCE client
                ra (float): Right ascension in degrees
                dec (float): Declination in degrees
            Returns:
                str: The object id, or None if there is no object
        """
        # Search for the objects around the position
        objects = client.query_objects(survey='ztf', ra=ra, dec=dec, radius=self.radius, format='pandas')

        # No object in the cone
        if objects is None or len(objects) == 0:
            return None

        # Take the object closest to the target
        if {'meanra', 'meandec'} <= set(objects.columns):
            # Distance on the sky in degrees, with the RA difference scaled by cos(dec)
            distance = np.hypot((objects['meanra'] - ra) * np.cos(np.deg2rad(dec)), objects['meandec'] - dec)

            # The object id is a column in some client versions and the index in others
            if 'oid' in objects.columns:
                return str(objects.loc[distance.idxmin(), 'oid'])
            return str(objects.index[int(np.argmin(distance.values))])

        # Without positions the first object is used
        return str(objects['oid'].iloc[0]) if 'oid' in objects.columns else str(objects.index[0])

    def _get_detections(self, client, oid):
        """
            Gets the detections of an object, from the cache if they were downloaded before.
            Arguments:
                client (Alerce): The ALeRCE client
                oid (str): The object id
            Returns:
                DataFrame: The detections, with the columns in DETECTION_COLUMNS that exist
        """
        # Use the cached detections if they are there
        cache = Path(self.cache_dir) / f"{oid}.csv"
        if cache.exists():
            return pd.read_csv(cache)

        # Download the detections of the object
        detections = client.query_detections(oid, survey='ztf', format='pandas')

        # The alert id is the index in some client versions, so make it a column
        detections = detections.reset_index() if 'candid' not in detections.columns else detections

        # Keep only the columns that are used
        detections = detections[[c for c in DETECTION_COLUMNS if c in detections.columns]]

        # Cache the detections for the next run
        cache.parent.mkdir(parents=True, exist_ok=True)
        detections.to_csv(cache, index=False)

        return detections

    def _select_detections(self, detections):
        """
            Chooses, per band, n_per_band detections spread evenly in difference magnitude.
            Arguments:
                detections (DataFrame): The detections of one object
            Returns:
                DataFrame: The chosen detections, with the columns band and diff_sign added
        """
        # Remove repeated alerts and name the band of every detection
        detections = detections.drop_duplicates('candid').copy()
        detections['band'] = detections['fid'].map(FID_TO_BAND)

        # Keep the bands that are wanted and the detections that have all the values that are needed
        detections = detections[detections['band'].isin(self.bands)].dropna(subset=['candid', 'mjd', 'magpsf'])

        # Find the sign of the difference of every detection
        if 'isdiffpos' in detections.columns:
            detections['diff_sign'] = detections['isdiffpos'].map(self._sign)

            # Keep positive differences, unless fading epochs are wanted too
            if not self.include_negative_diff:
                detections = detections[detections['diff_sign'] == 1]

        # Without the sign the difference is unknown
        else:
            detections['diff_sign'] = np.nan

        # Choose the detections of every band separately
        chosen = []
        for _, group in detections.groupby('band'):
            # Magnitudes of this band, and which detections are already taken
            mags = group['magpsf'].to_numpy(float)
            taken = np.zeros(len(group), dtype=bool)

            # n evenly spaced magnitudes from the brightest to the faintest detection
            for target in np.linspace(mags.min(), mags.max(), min(self.n_per_band, len(group))):
                # Take the detection closest to this magnitude that is not taken yet
                distance = np.abs(mags - target)
                distance[taken] = np.inf
                taken[int(np.argmin(distance))] = True

            chosen.append(group[taken])

        # Put the bands together, or return an empty table if there was nothing to choose from
        return pd.concat(chosen) if chosen else detections.iloc[0:0]

    def _describe_detections(self, detections):
        """
            Explains why _select_detections found nothing, with the counts at each filter stage.
            Arguments:
                detections (DataFrame): The detections of one object
            Returns:
                str: Counts after each filter
        """
        # Name the band of every detection
        d = detections.copy()
        d['band'] = d['fid'].map(FID_TO_BAND)

        # Count what is left after each filter: bands, then valid values, then positive differences
        in_band = d[d['band'].isin(self.bands)]
        ok = in_band.dropna(subset=['candid', 'mjd', 'magpsf'])
        sign = ok['isdiffpos'].map(self._sign) if 'isdiffpos' in ok.columns else pd.Series(dtype=float)

        # Show a few of the isdiffpos values, in case ALeRCE writes them in a new way
        isdiffpos_values = sorted(map(str, d['isdiffpos'].unique()))[:4] if 'isdiffpos' in d.columns else 'n/a'

        return (f"{len(d)} detections, fid values {sorted(d['fid'].dropna().unique().tolist())[:5]}, "
                f"{len(in_band)} in bands {self.bands}, {len(ok)} with magpsf, {int((sign == 1).sum())} positive-difference; "
                f"isdiffpos values {isdiffpos_values}")

    def _fetch_stamps(self, client, oid, candid):
        """
            Downloads the science, template and difference stamps of one alert.
            Arguments:
                client (Alerce): The ALeRCE client
                oid (str): The object id
                candid (int): The alert id
            Raises:
                RuntimeError: If every attempt to download failed
            Returns:
                list: The science, template and difference arrays, or None if they are unusable
        """
        # Download the stamps as numpy arrays, trying again if the request fails
        out = self._retry(lambda: self._call(client.get_stamps, oid, candid=int(candid), format='numpy'))

        # There must be exactly three stamps
        if out is None or len(out) != 3:
            return None

        # Use single precision, it is enough for the images and halves the file size
        arrays = [np.asarray(a, dtype=np.float32) for a in out]

        # Every stamp must be a non-empty image
        if any(a.ndim != 2 or a.size == 0 for a in arrays):
            return None

        return arrays