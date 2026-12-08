from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .noise_matcher import NoiseMatcher, N_BINS
from .stamp_data import StampData

# ------------------------------
# Constants
# ------------------------------
PSD_COLUMNS = [f"psd{i}" for i in range(N_BINS)]  # Names of the power spectrum features (one per frequency bin)
FEATURES_NORM = ['autocorr', 'skew', 'nan_frac'] + PSD_COLUMNS  # Features that remain after the stamp is normalized
FEATURES_RAW = ['log_sigma', 'median'] + FEATURES_NORM  # Features of the raw stamp (what a CNN sees without normalizing)
SINGLE_FEATURES = ['log_sigma', 'median', 'autocorr', 'skew', 'nan_frac']  # Features tested one at a time
MIN_BACKGROUND = 100  # Fewest background pixels a stamp must have to be measured
MIN_PAIRS = 50  # Fewest pairs of neighbouring pixels needed to measure the autocorrelation
CLIP = 4.0  # Pixels brighter than this many sigma are left out of the background (stars)
MAD_TO_SIGMA = 1.4826  # Turns a median absolute deviation into a Gaussian sigma
N_SPLITS = 5  # Number of cross-validation folds (split by host)
LOGISTIC_C = 1.0  # Inverse regularization strength of the logistic regression
LOGISTIC_MAX_ITER = 2000  # Most iterations of the logistic regression
AUC_LIMIT = 0.65  # AUC above this means the background separates the classes
WIDTH_LOW_LIMIT = 0.35  # Width AUC below this means the template core is sharper than the science core
WIDTH_HIGH_LIMIT = 0.65  # Width AUC above this means the science core is narrower than the template core
PLOT_DPI = 120  # Resolution of the figure

# ------------------------------
# ShortcutCheck Class
# ------------------------------
class ShortcutCheck(object):
    """
        This class tests whether SCIENCE can be told apart from TEMPLATE using only the
        BACKGROUND noise, without looking at the nucleus. If it can, a CNN trained on
        "science (flare) vs template (no flare)" can score well by learning the noise texture
        of the two image types, not the flare, and its accuracy says nothing about detecting
        accreting sources. The class measures that, and (with match = True) whether
        NoiseMatcher removes it.
        What it does:
            For every stamp file written by AlerceStamps, the central box (25 x 25 pixels by
            default, where the nucleus and flare are) is masked and the background of the SCI
            and TEMP extensions is measured:
                sigma      robust noise level (1.4826 * MAD)
                median     background level
                autocorr   lag-1 pixel autocorrelation of the normalized background (correlated noise)
                skew       skewness of the normalized background
                nan_frac   fraction of non-finite pixels in the whole stamp
                psd0..7    log radially averaged noise power spectrum of the normalized background
            Then, for science vs template (0.5 = identical, 1.0 = perfectly separable):
                single-feature AUC of every feature
                logistic regression on the features with cross-validation GROUPED BY HOST (all
                stamps of one host stay on the same side of the split), for the raw features
                and for the normalized features (median and sigma removed)
                with match = True, the same test after NoiseMatcher added noise until both types
                have the same depth and noise spectrum (the source light is not filtered)
                the width of the central source (flux-weighted rms radius, 9 x 9 box) of both
                types: an AUC above 0.5 means the template core is wider
        Reading the width: a flare in the science stamp makes its core narrower, so a high AUC is
        expected when flares are present and is not a shortcut by itself. A TEMPLATE core that is
        sharper than the science core (AUC below about 0.35) is the opposite of the flare effect
        and points to a seeing or depth difference, which noise matching does not fix.
        Reading the result:
            AUC near 0.5      the background does not give the class away
            AUC above 0.65    the background alone separates the classes
            A passed check is necessary, not sufficient: a CNN can use cues that these few
            features do not capture.
        Attributes:
            mask_half (int): Half-width of the masked central box in pixels
            smooth (int or float): Width in pixels of the optional low-pass of the noise matching (0 = none)
            degrade (bool): Whether the noise matching first matches the depth of each pair
            match (bool): Whether to also test after noise matching
            plot_file (str): File of the figure of the noise levels ('' = no figure)

            stamp_data (StampData): Reads the table and the stamps
            matcher (NoiseMatcher): Matches the noise and measures the background
            features (DataFrame): One row per stamp (science and template), the background features
            results (dict): The numbers that are printed
    """
    def __init__(self, data_config, shortcut_config):
        """
            Initializes the ShortcutCheck with configuration settings.
            Arguments:
                data_config (dict): Dictionary containing data configuration values
                shortcut_config (dict): Dictionary containing shortcut check configuration values
        """
        # How the background is measured, and whether the noise matching is tested too
        self.mask_half = data_config['mask_half']
        self.smooth = data_config['smooth']
        self.degrade = data_config['degrade']
        self.match = shortcut_config['match']
        self.plot_file = shortcut_config['plot_file']

        # The objects that read the stamps and match their noise
        self.stamp_data = StampData(data_config)
        self.matcher = NoiseMatcher(data_config)

        # Filled in by check_shortcut
        self.features = None
        self.results = None

    # ------------------------------
    # Public Functions
    # ------------------------------
    @staticmethod
    def auc_score(score, label):
        """
            Computes the rank-based AUC: the chance that a stamp of class 1 scores higher than a
            stamp of class 0. Pairs with a NaN score are left out.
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

    def check_shortcut(self):
        """
            Runs the full workflow: reads the stamps, measures the background features, computes
            the AUCs (also after noise matching if match is True), prints the report and saves
            the figure.
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns or there are no usable stamps
            Returns:
                None
        """
        # Read the table and the stamps
        self.load_stamps()

        # Background features of the raw stamps, both classes must be present
        features = self.build_features(match=False)
        if features.empty or features['is_template'].nunique() < 2:
            raise ValueError("There are no usable stamps")
        self.features = features

        # Number of stamps and hosts
        results = {'n_stamps': int(features['file'].nunique()), 'n_targets': int(features['name'].nunique())}

        # AUC of every feature on its own, and of the logistic regression on all of them
        results['single'] = {f: self.auc_score(features[f], features['is_template']) for f in SINGLE_FEATURES}
        results['auc_raw'] = self.grouped_cv_auc(features, FEATURES_RAW)
        results['auc_norm'] = self.grouped_cv_auc(features, FEATURES_NORM)

        # Width of the central source in the two types
        results['central_width'] = self._central_widths(features)
        results['auc_central_width'] = self.auc_score(features['central_width'], features['is_template'])

        # Repeat the tests after the noise of the science and template stamps was matched
        if self.match:
            matched = self.build_features(match=True)
            results['auc_matched'] = self.grouped_cv_auc(matched, FEATURES_NORM)
            results['single_matched'] = {f: self.auc_score(matched[f], matched['is_template']) for f in FEATURES_NORM}
            results['central_width_matched'] = self._central_widths(matched)
            results['auc_central_width_matched'] = self.auc_score(matched['central_width'], matched['is_template'])

        # Show the numbers and the figure
        self.results = results
        self.print_report()
        if self.plot_file:
            self.create_plot()
            print(f"\nwrote {self.plot_file}")

    def load_stamps(self):
        """
            Reads the table of stamps and the science and template stamp of every file in it.
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns
            Returns:
                None
        """
        # StampData checks the table and skips the files that cannot be read
        self.stamp_data.load_table()
        self.stamp_data.load_arrays()

    def build_features(self, match=False):
        """
            Measures the background features of the science and the template stamp of every file.
            Arguments:
                match (bool): Whether to noise match the stamps first
            Returns:
                DataFrame: One row per stamp with the columns name, file, band, is_template (1 for
                           a template stamp) and the features
        """
        # The science and template stamps, in the same order
        stamps = self.stamp_data.stamps
        sci = [r['sci'] for r in stamps]
        tmp = [r['tmp'] for r in stamps]

        # Give both types the same noise, or use the stamps as they are
        if match:
            sci_matched, tmp_matched = self.matcher.match_noise(sci, tmp)
        else:
            sci_matched, tmp_matched = sci, tmp

        # Go through the files, science stamp first
        rows = []
        for r, s, t, s0, t0 in zip(stamps, sci_matched, tmp_matched, sci, tmp):
            for image, original, is_template in ((s, s0, 0), (t, t0, 1)):
                # The noise matching fails for a stamp without enough background pixels
                if image is None:
                    continue

                # Measure the background of the stamp
                features = self.stamp_features(image)
                if features is not None:
                    # The NaN pattern comes from the original stamp, matching fills the NaN pixels
                    features['nan_frac'] = float(1.0 - np.isfinite(original).mean())
                    rows.append(dict(name=r['name'], file=r['file'], band=r['band'], is_template=is_template, **features))

        return pd.DataFrame(rows)

    def stamp_features(self, image, clip=CLIP):
        """
            Measures the noise features of the background of one stamp (the central box is left out).
            Arguments:
                image (ndarray): The stamp
                clip (int or float): Pixels brighter than this many sigma are left out
            Returns:
                dict: The features (log_sigma, median, autocorr, skew, nan_frac, psd0 to psd7, and
                      central_width), or None if the background cannot be measured
        """
        # The background is every finite pixel outside the central box
        image = np.asarray(image, dtype=float)
        finite = np.isfinite(image)
        keep = self.matcher.background_mask(image)
        background = image[keep]

        # Too few pixels to measure
        if background.size < MIN_BACKGROUND:
            return None

        # Median level and robust sigma of the background
        median = float(np.median(background))
        sigma = float(MAD_TO_SIGMA * np.median(np.abs(background - median)))

        # A zero or undefined sigma cannot be used to normalize
        if not np.isfinite(sigma) or sigma <= 0:
            return None

        # Normalize the background and drop stars and other bright pixels
        x = np.where(keep, (image - median) / sigma, np.nan)
        x[np.abs(x) > clip] = np.nan
        values = x[np.isfinite(x)]

        # Pairs of horizontal and vertical neighbours, for the autocorrelation at lag 1
        pairs = []
        for a, b in ((x[:, :-1], x[:, 1:]), (x[:-1, :], x[1:, :])):
            ok = np.isfinite(a) & np.isfinite(b)
            pairs.append(np.column_stack([a[ok], b[ok]]))
        pairs = np.vstack(pairs)

        # Correlation of neighbouring pixels (correlated noise), if there are enough pairs
        autocorr = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]) if len(pairs) > MIN_PAIRS else np.nan

        # The features that are measured directly
        out = dict(log_sigma=np.log10(sigma), median=median, autocorr=autocorr,
                   skew=float(np.mean(values ** 3)), nan_frac=float(1.0 - finite.mean()))

        # The noise power spectrum and the width of the central source, from the normalized stamp
        normalized, background_mask = self.matcher.normalize(image)
        if normalized is not None:
            psd = self.matcher.radial_psd(normalized, background_mask)
            for i, value in enumerate(psd):
                out[f"psd{i}"] = float(np.log10(value)) if np.isfinite(value) and value > 0 else np.nan
            out['central_width'] = self.matcher.central_width(normalized)

        return out

    def grouped_cv_auc(self, features, columns, n_splits=N_SPLITS):
        """
            Trains a logistic regression to tell template from science with the given features
            and returns its AUC on held-out hosts. All stamps of one host are on the same side of
            the split, so the AUC is not inflated by seeing the same host in training.
            Arguments:
                features (DataFrame): The table made by build_features
                columns (list): Names of the features that are used
                n_splits (int): Number of folds (reduced to the number of hosts if that is smaller)
            Returns:
                float: The AUC (0.5 = the features do not separate the classes), NaN if there are
                       fewer than two hosts
        """
        # Stamps with all the features, and the host of each
        table = features.dropna(subset=columns)
        groups = table['name'].to_numpy()

        # Cross-validation by host needs at least two hosts
        k = min(n_splits, len(set(groups)))
        if k < 2:
            return np.nan

        # Features and class of every stamp, and the held-out score of every stamp
        X, y = table[columns].to_numpy(float), table['is_template'].to_numpy(int)
        oof = np.zeros(len(table))

        # Train on the other hosts, score the held-out hosts
        for train, test in GroupKFold(n_splits=k).split(X, y, groups):
            classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=LOGISTIC_MAX_ITER, C=LOGISTIC_C))
            classifier.fit(X[train], y[train])
            oof[test] = classifier.predict_proba(X[test])[:, 1]

        return self.auc_score(oof, y)

    def print_report(self):
        """
            Prints the numbers in self.results, with a verdict on whether the background
            separates science from template.
            Returns:
                None
        """
        res = self.results

        # How many stamps and hosts, and how big the masked centre is
        print(f"{res['n_stamps']} stamps from {res['n_targets']} targets; central {2 * self.mask_half + 1}x{2 * self.mask_half + 1} px masked\n")

        # AUC of every feature on its own
        print("Single-feature AUC, science vs template (0.5 = no difference; below 0.5 means template is lower):")
        for name, value in res['single'].items():
            print(f"  {name:10s} {value:.2f}")

        # AUC of the logistic regression on all features
        print("\nLogistic regression on background features, cross-validated by target:")
        print(f"  raw features                      AUC = {res['auc_raw']:.2f}")
        print(f"  normalized features               AUC = {res['auc_norm']:.2f}   (median and sigma removed; psd bins included)")

        # The same after the noise matching, with the three features that still differ most
        if self.match:
            print(f"  after depth + noise matching (smooth={self.smooth:g} px{'' if self.degrade else ', no depth matching'})  AUC = {res['auc_matched']:.2f}")
            worst = sorted(res['single_matched'].items(), key=lambda kv: -abs(kv[1] - 0.5))[:3]
            print("    strongest single features after matching: " + ", ".join(f"{k} {v:.2f}" for k, v in worst))

        # Width of the central source, before and after the matching
        print(f"\nWidth of the central source (rms radius, px), median science / template: "
              f"{res['central_width'][0]:.2f} / {res['central_width'][1]:.2f}   AUC = {res['auc_central_width']:.2f}")
        if self.match:
            print(f"  after noise matching: {res['central_width_matched'][0]:.2f} / {res['central_width_matched'][1]:.2f}"
                  f"   AUC = {res['auc_central_width_matched']:.2f}")
        print()

        # Verdict on the background
        if not res['auc_norm'] > AUC_LIMIT:
            print("VERDICT: the background does not separate the classes (with this many stamps).")
        elif self.match and not res['auc_matched'] > AUC_LIMIT:
            print("VERDICT: noise matching removes the background shortcut (AUC back near 0.5).")
        elif self.match:
            print("VERDICT: the background still separates the classes after noise matching: do not use template stamps as a class.")
        else:
            print("VERDICT: the background separates the classes. Run again with match = True to test noise matching.")

        # Note on the width of the central source
        width_auc = res['auc_central_width_matched'] if self.match else res['auc_central_width']
        if width_auc < WIDTH_LOW_LIMIT:
            print("NOTE:    the TEMPLATE core is sharper than the science core. A flare makes the science core sharper, so\n"
                  "         this is the opposite direction: probably a seeing or depth difference, i.e. a second shortcut\n"
                  "         that noise matching does not remove.")
        elif width_auc > WIDTH_HIGH_LIMIT:
            print("NOTE:    the science core is narrower than the template core (AUC above 0.5 = template wider). That is the\n"
                  "         direction a real flare produces (a point source on an extended host; synthetic test: no flare 0.51,\n"
                  "         faint flares 0.63, brighter flares 0.87), so it is expected here and is not by itself a shortcut.\n"
                  "         Decide with the blanked-centre control CNN, which must stay near chance.")

    def create_plot(self):
        """
            Plots the noise level of the science stamp against that of the template stamp of every
            file, and saves the figure in plot_file.
            Returns:
                None
        """
        # Noise level of the science (0) and template (1) stamp of every file
        pivot = self.features.pivot_table(index='file', columns='is_template', values='log_sigma')

        # One point per file, with the line where the two noise levels are equal
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.scatter(pivot[0], pivot[1], s=12, alpha=0.7)
        low, high = np.nanmin(pivot.to_numpy()), np.nanmax(pivot.to_numpy())
        ax.plot([low, high], [low, high], 'k--', lw=0.8)

        # Labels
        ax.set_xlabel("log10 noise sigma, science stamp")
        ax.set_ylabel("log10 noise sigma, template stamp")
        ax.set_title("points below the line: template is less noisy", fontsize=8)

        # Save the figure and close it to free the memory
        fig.tight_layout()
        fig.savefig(self.plot_file, dpi=PLOT_DPI)
        plt.close(fig)

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _central_widths(self, features):
        """
            Finds the median width of the central source for the science and the template stamps.
            Arguments:
                features (DataFrame): The table made by build_features
            Returns:
                tuple: (science, template) The median widths in pixels
        """
        # Median over the stamps of each type, NaN if a type has none
        widths = features.groupby('is_template')['central_width'].median()

        return float(widths.get(0, np.nan)), float(widths.get(1, np.nan))