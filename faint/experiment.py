import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from .baselines import Baselines
from .cnn import StampCNN, fit, logits_of
from .noise_matcher import NoiseMatcher
from .psf_injector import PSFInjector
from .shortcut_check import ShortcutCheck
from .stamp_data import R_BAND_CODES, StampData

# ------------------------------
# Constants
# ------------------------------
SEED = 0  # Default seed of the injected magnitudes, the widths and offsets, and the mismatch of the reference
MIN_ALERTS = 10  # Fewest usable alerts an experiment needs
VALIDATION_FRACTION = 0.2  # Fraction of the training hosts that is kept for early stopping
FALSE_POSITIVE_RATE = 0.10  # Every recall is measured at this false-positive rate on the held-out templates
SUB_ALERT_MAG = 20.7  # Faint edge of the real alerts: injected sources fainter than this are the sub-alert part
PERTURB_SEED_OFFSET = 123  # Added to the seed that draws the blur and shift of the reference (separate random stream)
JITTER_SEED_OFFSET = 99  # Added to the seed that draws the flux-scale error of the reference (separate random stream)
FOLD_SEED_STEP = 1000  # The CNN of ensemble member m in fold f is seeded with FOLD_SEED_STEP * m + f
MAG_BIN_WIDTH = 0.5  # Width in magnitudes of the bins of the recall-vs-magnitude table
MIN_PER_MAG_BIN = 8  # Fewest injected sources in a magnitude bin for the bin to be reported
MIN_PER_BAND_BIN = 5  # Fewest injected sources in a magnitude bin of one band for that band to be reported
MIN_BAND_STAMPS = 40  # Fewest injected sources of a band for its 50% magnitude to be measured
N_SNR_BINS = 4  # Number of bins (quantiles of the real flares) of the recall-vs-S/N table
MIN_PER_SNR_BIN = 5  # Fewest sources in a S/N bin for the bin to be reported
N_REAL_MAG_BINS = 4  # Number of bins (quantiles) of the table of real flares by difference magnitude
COMPLETENESS_LEVEL = 0.5  # Recall at which the completeness magnitude is measured
CONSISTENCY_LIMIT = 2.5  # Real and injected recall in a S/N bin agree if they differ by less than this many sigma
INJECTED_RECALL_ERROR = 0.03  # Error added in quadrature to the real recall error in that comparison (the injected recall's)
SCORE_KINDS = ('template', 'injected', 'real_science')  # Name of kind 0, 1 and 2 of a row in the scores file

# ------------------------------
# InjectionExperiment Class
# ------------------------------
class InjectionExperiment(object):
    """
        This class runs the detection-limit experiment. A CNN is trained on
            class 0 = a template stamp (host + quiescent nucleus, no flare)
            class 1 = the same template + an injected point source of known magnitude
        and never sees a real science stamp. The recall of the held-out injected sources at a fixed
        false-positive rate, as a function of the injected magnitude, is the detection-limit curve.
        The real science stamps of the alerts are scored by the same networks as a check.
        Optionally (template_channel) the network also gets the unmodified template of every alert as a
        second image channel (learned difference imaging). The injected recall is then a bound for a
        perfectly registered, flux-matched, PSF-matched reference, plus whatever mismatch is simulated:
            gain_jitter     relative flux-scale error between the stamp and its reference
            template_blur   seeing mismatch (Gaussian blur of the reference)
            template_shift  registration error (shift of the reference)
        Every number is compared with the no-learning baselines [1] to [6] (Baselines) on exactly the same
        rows, and every recall uses the same rule: a threshold at a 10% false-positive rate on the
        held-out template rows. Split by host (never by image): 5-fold GroupKFold, and inside every fold
        a validation set of hosts (20%) that is used only for early stopping.
        Output (the dictionary self.results):
            auc_inj, auc_real      AUC of the held-out injected sources, and of the real science stamps, against the templates
            thr                    Score threshold at 10% false positives
            validation             The numbers of the PSF validation (PSFInjector.validation)
            n_alerts, n_hosts, n_folds    How many alerts, hosts and folds were used
            recall_mag             DataFrame, recall of the injected sources by magnitude (all, g, r)
            mag50, mag50_g, mag50_r        Magnitude of 50% recall (all, g, r)
            recall_snr             DataFrame, recall by flare S/N for real flares and injected sources
            rho_real               Rank correlation of the score of the real flares with their S/N
            consistent             Whether real and injected recall agree in every S/N bin (None if they cannot be compared)
            recall_real_mag        DataFrame, recall of the real flares by difference magnitude
            baselines              Per baseline, AUCs and recall tables
            confusion              Confusion matrices of the CNN and of the baselines
            template_channel, gain_jitter, template_blur, template_shift    The settings of the run
        Attributes:
            mask_half (int): Half-width of the central region left out of the background (pixels)
            scores_file (str): File that the score of every stamp is written to ('' = no file)
            mag_lo (float): Brightest injected magnitude
            mag_hi (float): Faintest injected magnitude
            n_inject (int): Injected copies of every alert in the training set
            template_channel (bool): Whether the network also sees the unmodified template
            gain_jitter (float): Relative flux-scale error of the template channel
            template_blur (float): Largest blur in pixels of the template channel
            template_shift (float): Width in pixels of the random shift of the template channel
            folds (int): Number of cross-validation folds
            epochs (int): Largest number of epochs of one CNN
            patience (int): Epochs without a better validation loss before training stops
            seeds (int): Number of CNNs averaged in every fold
            lr (float): Learning rate of Adam
            batch_size (int): Minibatch size
            p_drop (float): Dropout probability of the CNN head

            injector (PSFInjector): Fits the PSF and injects the sources
            matcher (NoiseMatcher): Gives the science and template stamps the same noise
            baselines (Baselines): The no-learning baselines
            dataset (dict): The rows of the experiment: X, inputs, y, kind (0 template, 1 injected,
                            2 real science stamp), alert, mag, snr, band, host (one per alert), R and
                            Rp (the reference with and without the flux-scale error)
            score (ndarray): Held-out CNN score of every row
            fold (ndarray): Fold of every row
            results (dict): The results described above
    """
    def __init__(self, data_config, injection_config, cnn_config):
        """
            Initializes the InjectionExperiment with configuration settings.
            Arguments:
                data_config (dict): Dictionary containing data configuration values
                injection_config (dict): Dictionary containing injection configuration values
                cnn_config (dict): Dictionary containing CNN configuration values
        """
        # Where the scores are saved and how the background is measured
        self.mask_half = data_config['mask_half']
        self.scores_file = data_config['scores_file']

        # The injected sources, and the imperfect reference
        self.mag_lo = injection_config['mag_lo']
        self.mag_hi = injection_config['mag_hi']
        self.n_inject = injection_config['n_inject']
        self.template_channel = injection_config['template_channel']
        self.gain_jitter = injection_config['gain_jitter']
        self.template_blur = injection_config['template_blur']
        self.template_shift = injection_config['template_shift']

        # How the CNN is trained
        self.folds = cnn_config['folds']
        self.epochs = cnn_config['epochs']
        self.patience = cnn_config['patience']
        self.seeds = cnn_config['seeds']
        self.lr = cnn_config['lr']
        self.batch_size = cnn_config['batch_size']
        self.p_drop = cnn_config['p_drop']

        # The objects that inject the sources, match the noise and score the baselines
        self.injector = PSFInjector(data_config, injection_config)
        self.matcher = NoiseMatcher(data_config)
        self.baselines = Baselines(injection_config)

        # Filled in by run_inject
        self.dataset = None
        self.score = None
        self.fold = None
        self.results = None

    # ------------------------------
    # Public Functions
    # ------------------------------
    @staticmethod
    def confusion(neg, pos, threshold):
        """
            Makes the confusion matrix of a binary detector. A stamp is called a flare when its
            score is above the threshold.
            Arguments:
                neg (ndarray): Scores of the class 0 rows (templates)
                pos (ndarray): Scores of the class 1 rows (injected sources)
                threshold (float): Score above which a stamp is called a flare
            Returns:
                dict: tn, fp, fn, tp (counts), recall, fpr (false-positive rate), precision, balanced_acc and accuracy
        """
        # Counts of the four outcomes
        tn, fp = int((neg <= threshold).sum()), int((neg > threshold).sum())
        tp, fn = int((pos > threshold).sum()), int((pos <= threshold).sum())

        # Rates (max(..., 1) keeps an empty class from dividing by zero)
        recall = tp / max(tp + fn, 1)
        fpr = fp / max(tn + fp, 1)

        return dict(tn=tn, fp=fp, fn=fn, tp=tp, recall=recall, fpr=fpr, precision=tp / max(tp + fp, 1),
                    balanced_acc=0.5 * (recall + 1 - fpr), accuracy=(tp + tn) / max(tn + fp + fn + tp, 1))

    def create_experiment(self, seed=SEED):
        """
            Runs the full workflow: injects the sources, trains and tests the CNN, compares it with the
            baselines, prints the report and saves the scores. The figures are made by the Plotter.
            Arguments:
                seed (int): Seed of the injected magnitudes, widths, offsets and mismatch of the reference
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns, there are too few bright flares, or too few usable alerts
            Returns:
                None
        """
        # Inject, train, test, compare
        self.run_inject(seed)

        # Print and save
        self.print_report()
        self.save_scores()

    def run_inject(self, seed=SEED):
        """
            Trains on template vs template + injected source (never on real science stamps), and
            tests on held-out hosts. The held-out hosts give (a) the recall vs the injected magnitude
            (the detection-limit curve) and (b) the score of the real science stamps, which must follow
            the same recall-vs-S/N curve if the injected sources look like real flares. Everything is
            then compared with the baselines and written to self.results.
            Arguments:
                seed (int): Seed of the injected magnitudes, widths, offsets and mismatch of the reference
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns, there are too few bright flares, or too few usable alerts
            Returns:
                None
        """
        # The rows of the experiment (this prints the PSF calibration and validation)
        self.build_dataset(seed)

        # Train and test the CNN on held-out hosts
        self.cross_validate()

        # Recall tables, then the baselines and the confusion matrices
        self.evaluate()
        self.compare_baselines(seed)
        self.confusion_matrices()

    def build_dataset(self, seed=SEED):
        """
            Reads the stamps, fits the PSF, validates the injection, injects the sources, and builds
            the rows of the experiment. For every alert there are, in this order, n_inject pairs of
            (template, template + injected source), and then the real science stamp:
                kind 0   the noise-matched template
                kind 1   the noise-matched template + an injected source
                kind 2   the noise-matched real science stamp (never used for training)
            Arguments:
                seed (int): Seed of the injected magnitudes, widths, offsets and mismatch of the reference
            Raises:
                FileNotFoundError: If the table does not exist
                ValueError: If the table lacks required columns, there are too few bright flares, or too few usable alerts
            Returns:
                None
        """
        # Read the stamps, fit the PSF and the zero points (this prints the calibration)
        self.injector.load_stamps()
        stamps = self.injector.stamps
        self.injector.build_model()

        # Match the noise of every pair once, it takes a while, and check the injection against the real flares
        matched = self.matcher.match_noise([r['sci'] for r in stamps], [r['tmp'] for r in stamps], return_scale=True)
        self.injector.validate(matched=matched)

        # Magnitude of the source injected in every alert, and the injected stamps
        rng = np.random.default_rng(seed)
        draws = [rng.uniform(self.mag_lo, self.mag_hi, len(stamps)) for _ in range(self.n_inject)]
        injected = [self.injector.make_injected(draws[j], seed=seed + 1 + j, matched=matched) for j in range(self.n_inject)]
        sci_m, tmp_m = matched[0], matched[1]

        # Alerts for which every stamp could be made
        ok = [i for i in range(len(stamps)) if sci_m[i] is not None and tmp_m[i] is not None
              and all(inj['tmp_inj'][i] is not None for inj in injected)]
        if len(ok) < MIN_ALERTS:
            raise ValueError(f"Too few usable alerts ({len(ok)}), at least {MIN_ALERTS} are needed")

        # The unmodified template of every alert in the flux units of the matched stamp: (raw - median) / sigma.
        # It is the second CNN channel when template_channel is on, and the reference of the baselines always.
        # (The noise-matched template is NOT used, class 0 would then have an exactly zero difference, a leak)
        sigma_template = matched[3]
        reference = []
        for i in ok:
            raw = np.asarray(stamps[i]['tmp'], float)
            median = np.nanmedian(raw[self.matcher.background_mask(raw)])
            reference.append(np.nan_to_num((raw - median) / sigma_template[i], nan=0.0))
        reference = np.array(reference, dtype=np.float32)

        # What is known about every alert: the S/N and magnitude of the real flare, the host, and the band
        real_snr = np.array([self.injector.diff_stats(stamps[i]['diff'])[2] for i in ok])
        real_mag = np.array([stamps[i]['diff_mag'] for i in ok])
        host = np.array([stamps[i]['name'] for i in ok])
        band_of_alert = np.array([1.0 if stamps[i]['band'] in R_BAND_CODES else 0.0 for i in ok], dtype=np.float32)

        # Separate random streams for the mismatch of the reference, so that with no mismatch nothing else changes
        perturb_rng = np.random.default_rng(seed + PERTURB_SEED_OFFSET)
        jitter_rng = np.random.default_rng(seed + JITTER_SEED_OFFSET)

        # The rows
        X, kind, alert, mag, snr, band, R, Rp = [], [], [], [], [], [], [], []
        for a, i in enumerate(ok):
            for j in range(self.n_inject):
                # Template row (class 0) and injected row (class 1)
                X.append(np.nan_to_num(tmp_m[i], nan=0.0))
                kind.append(0)
                alert.append(a)
                mag.append(np.nan)
                snr.append(np.nan)
                band.append(band_of_alert[a])
                X.append(injected[j]['tmp_inj'][i].astype(np.float32))
                kind.append(1)
                alert.append(a)
                mag.append(draws[j][i])
                snr.append(injected[j]['snr'][i])
                band.append(band_of_alert[a])

                # The template row, then the injected row: each gets its own mismatch and flux-scale error
                for _ in range(2):
                    perturbed = self.baselines.perturb_reference(reference[a], perturb_rng)
                    Rp.append(perturbed)
                    R.append(perturbed * np.float32(1.0 + jitter_rng.normal(0.0, self.gain_jitter)))

            # The real science stamp (kind 2) with its own, unmodified template: the real mismatch is whatever it is
            X.append(np.nan_to_num(sci_m[i], nan=0.0))
            kind.append(2)
            alert.append(a)
            mag.append(real_mag[a])
            snr.append(real_snr[a])
            band.append(band_of_alert[a])
            Rp.append(reference[a])
            R.append(reference[a])

        # Arrays, and the CNN input (stamp and band, plus the template with its flux-scale error if the channel is on)
        X = np.array(X, dtype=np.float32)
        R = np.array(R, dtype=np.float32)
        Rp = np.array(Rp, dtype=np.float32)
        kind, alert, mag, snr, band = map(np.array, (kind, alert, mag, snr, band))
        inputs = StampData.to_input(X, band.astype(np.float32), ref=R if self.template_channel else None)

        # Class 0 = template, class 1 = injected source (the real stamps are not trained on)
        y = (kind >= 1).astype(int)
        self.dataset = dict(X=X, inputs=inputs, y=y, kind=kind, alert=alert, mag=mag, snr=snr, band=band,
                            host=host, R=R, Rp=Rp)

    def cross_validate(self):
        """
            Trains and tests the CNN with a 5-fold split by host. In every fold the networks are trained
            on the template and injected rows of the training hosts, and score every row of the test
            hosts, including the real science stamps. The score of a stamp is the mean over seeds CNNs.
            Raises:
                ValueError: If build_dataset was not run
            Returns:
                None
        """
        # The rows must exist
        if self.dataset is None:
            raise ValueError('Run build_dataset before cross_validate')
        d = self.dataset

        # The score and the fold of every row, and how many folds the hosts allow
        self.score = np.zeros(len(d['kind']))
        self.fold = np.zeros(len(d['kind']), int)
        n_folds = min(self.folds, len(set(d['host'])))

        # The split is by alert (so by host), and all the rows of an alert stay on the same side
        for f, (alerts_train, alerts_test) in enumerate(GroupKFold(n_splits=n_folds).split(np.arange(len(d['host'])), groups=d['host'])):
            # Train on the template and injected rows of the training alerts, test on every row of the test alerts
            train = np.isin(d['alert'], alerts_train) & (d['kind'] <= 1)
            test = np.isin(d['alert'], alerts_test)

            # Average the scores of several CNNs that differ only in their seed
            scores = [self.train_predict(d['inputs'][train], d['y'][train], d['host'][d['alert'][train]], d['inputs'][test],
                                         seed=FOLD_SEED_STEP * m + f) for m in range(self.seeds)]
            self.score[test] = np.mean(scores, axis=0)
            self.fold[test] = f

        # Start the results with what is known so far
        self.results = dict(n_alerts=len(d['host']), n_hosts=len(set(d['host'])), n_folds=n_folds,
                            validation=self.injector.validation, template_channel=self.template_channel,
                            gain_jitter=self.gain_jitter, template_blur=self.template_blur,
                            template_shift=self.template_shift)

    def train_predict(self, X_train, y_train, groups_train, X_test, seed=0):
        """
            Trains one CNN for one fold and scores the test stamps. The training hosts are split into
            train and validation hosts (by host), every channel is whitened with the training set's
            mean and std (as in the class notebooks), the CNN is trained with fit (early stopping on
            the validation loss), and the logits of the test stamps are returned.
            Arguments:
                X_train (ndarray): Training inputs, shape (N, channels, height, width)
                y_train (ndarray): Training labels, 1 for an injected source and 0 for a template
                groups_train (ndarray): Host of every training stamp
                X_test (ndarray): Inputs to score
                seed (int): Seed of the validation split, the initial weights and the training
            Returns:
                ndarray: The logit of every test stamp
        """
        # Split the training hosts into train and validation hosts
        rng = np.random.default_rng(seed)
        hosts = np.array(sorted(set(groups_train)))
        validation_hosts = set(rng.choice(hosts, max(1, int(round(VALIDATION_FRACTION * len(hosts)))), replace=False))
        in_validation = np.array([g in validation_hosts for g in groups_train])

        # Tensors, and the indices of the training and validation stamps
        X = torch.from_numpy(X_train)
        Y = torch.from_numpy(y_train.astype(np.float32))
        i_train, i_validation = np.flatnonzero(~in_validation), np.flatnonzero(in_validation)

        # Whiten every channel with the mean and std of the training stamps (a constant band channel has std 0)
        mean = X[i_train].mean(dim=(0, 2, 3), keepdim=True)
        std = X[i_train].std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
        X = (X - mean) / std

        # A new CNN with a seeded start, trained with early stopping
        torch.manual_seed(seed)
        model = StampCNN(self.p_drop, in_ch=X_train.shape[1])
        fit(model, X, Y, i_train, i_validation, epochs=self.epochs, lr=self.lr, patience=self.patience,
            batch=self.batch_size, seed=seed + 1)

        # The logits of the test stamps, whitened with the training mean and std
        return logits_of(model, (torch.from_numpy(X_test) - mean) / std).numpy()

    def evaluate(self):
        """
            Measures the held-out performance of the CNN: the threshold at 10% false positives, the
            AUCs, and the recall tables (by injected magnitude, by flare S/N, and for the real flares by
            difference magnitude).
            Raises:
                ValueError: If cross_validate was not run
            Returns:
                None
        """
        # The scores must exist
        if self.score is None:
            raise ValueError('Run cross_validate before evaluate')
        score = self.score
        template, injected, real = self._kinds()

        # Threshold at 10% false positives on the held-out templates, and the AUC of the injected and of the real stamps
        threshold = np.quantile(score[template], 1 - FALSE_POSITIVE_RATE)
        auc_injected = ShortcutCheck.auc_score(np.r_[score[template], score[injected]],
                                               np.r_[np.zeros(template.sum()), np.ones(injected.sum())])
        auc_real = ShortcutCheck.auc_score(np.r_[score[template], score[real]],
                                           np.r_[np.zeros(template.sum()), np.ones(real.sum())])
        self.results.update(auc_inj=auc_injected, auc_real=auc_real, thr=threshold)

        # Recall of the injected sources by magnitude, and the magnitude of 50% recall
        self.recall_table()

        # Recall by S/N for the real flares and for injected sources in the same S/N bins, and the real flares by magnitude
        self.snr_table()
        self.real_magnitude_table()

    def recall_table(self):
        """
            Makes the detection-limit curve: the recall of the held-out injected sources at the 10%
            false-positive threshold, in bins of the injected magnitude, for all sources and per band,
            and the magnitude where the recall falls through 50% (all, g, r).
            Returns:
                None
        """
        # Which injected sources are recovered, their magnitude and their band
        _, injected, _ = self._kinds()
        hit = self.score[injected] > self.results['thr']
        mag, band = self.dataset['mag'][injected], self.dataset['band'][injected]

        # Bins of MAG_BIN_WIDTH magnitudes that cover the injected range
        edges = np.arange(np.floor(mag.min() / MAG_BIN_WIDTH) * MAG_BIN_WIDTH, mag.max() + MAG_BIN_WIDTH, MAG_BIN_WIDTH)
        table = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            # Sources in this bin, and the fraction that was recovered with its binomial error
            in_bin = (mag >= lo) & (mag < hi)
            if in_bin.sum() >= MIN_PER_MAG_BIN:
                recall = hit[in_bin].mean()
                in_g, in_r = in_bin & (band == 0), in_bin & (band == 1)
                table.append(dict(lo=lo, hi=hi, mag=mag[in_bin].mean(), n=int(in_bin.sum()), recall=recall,
                                  err=np.sqrt(recall * (1 - recall) / in_bin.sum()),
                                  g=hit[in_g].mean() if in_g.sum() >= MIN_PER_BAND_BIN else np.nan,
                                  r=hit[in_r].mean() if in_r.sum() >= MIN_PER_BAND_BIN else np.nan))
        self.results['recall_mag'] = pd.DataFrame(table)

        # The magnitude where the recall falls through 50%, for all sources and per band
        self.results['mag50'] = self._completeness_mag(mag, hit)
        self.results['mag50_g'] = self._completeness_mag(mag[band == 0], hit[band == 0]) if (band == 0).sum() > MIN_BAND_STAMPS else np.nan
        self.results['mag50_r'] = self._completeness_mag(mag[band == 1], hit[band == 1]) if (band == 1).sum() > MIN_BAND_STAMPS else np.nan

    def snr_table(self):
        """
            Compares real flares and injected sources in the same bins of the flare S/N in the
            difference stamp (bins are quantiles of the real flares). If the injected sources look like
            real flares, their recall must agree. Also measures the rank correlation of the score of the
            real flares with their S/N, and whether the recall agrees in every bin.
            Returns:
                None
        """
        # Which real flares and injected sources are recovered
        _, injected, real = self._kinds()
        threshold = self.results['thr']
        hit_injected, hit_real = self.score[injected] > threshold, self.score[real] > threshold
        snr_real, snr_injected = self.dataset['snr'][real], self.dataset['snr'][injected]

        # Bins of the S/N, from the quantiles of the real flares
        edges = np.unique(np.nanquantile(snr_real, np.linspace(0, 1, N_SNR_BINS + 1)))
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            # Real flares and injected sources in this S/N bin
            in_real = (snr_real >= lo) & (snr_real <= hi)
            in_injected = (snr_injected >= lo) & (snr_injected <= hi)
            if in_real.sum() >= MIN_PER_SNR_BIN:
                recall_real = hit_real[in_real].mean()
                recall_injected = hit_injected[in_injected].mean() if in_injected.sum() >= MIN_PER_SNR_BIN else np.nan
                rows.append(dict(lo=lo, hi=hi, snr=float(np.median(snr_real[in_real])),
                                 snr_inj=float(np.median(snr_injected[in_injected])) if in_injected.sum() >= MIN_PER_SNR_BIN else np.nan,
                                 n_real=int(in_real.sum()), real=recall_real,
                                 err_real=np.sqrt(recall_real * (1 - recall_real) / in_real.sum()),
                                 n_inj=int(in_injected.sum()), inj=recall_injected))
        table = pd.DataFrame(rows)
        self.results['recall_snr'] = table

        # Rank correlation of the score of the real flares with their S/N
        self.results['rho_real'] = float(spearmanr(self.score[real], snr_real)[0])

        # The injected sources are consistent with the real flares if the recall agrees in every bin
        self.results['consistent'] = None
        table = table.dropna()
        if len(table):
            deviation = (table['real'] - table['inj']) / np.sqrt(table['err_real'] ** 2 + INJECTED_RECALL_ERROR ** 2)
            self.results['consistent'] = bool((deviation.abs() < CONSISTENCY_LIMIT).all())

    def real_magnitude_table(self):
        """
            Makes the recall of the real flares in bins of their difference magnitude (quantiles).
            Returns:
                None
        """
        # Which real flares are recovered, and their difference magnitude
        _, _, real = self._kinds()
        hit = self.score[real] > self.results['thr']
        mag = self.dataset['mag'][real]

        # Bins from the quantiles of the magnitude
        edges = np.unique(np.nanquantile(mag, np.linspace(0, 1, N_REAL_MAG_BINS + 1)))
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            in_bin = (mag >= lo) & (mag <= hi)
            if in_bin.sum() >= MIN_PER_SNR_BIN:
                recall = hit[in_bin].mean()
                rows.append(dict(mag=float(np.median(mag[in_bin])), n=int(in_bin.sum()), recall=recall,
                                 err=np.sqrt(recall * (1 - recall) / in_bin.sum())))
        self.results['recall_real_mag'] = pd.DataFrame(rows)

    def compare_baselines(self, seed=SEED):
        """
            Scores the same rows with the no-learning baselines [1] to [6] (Baselines) and measures them
            the way the CNN is measured: a threshold at 10% false positives on the template rows, then
            the AUCs and the recall by magnitude and by S/N.
            Arguments:
                seed (int): Seed of the random flux-scale errors of the baselines
            Raises:
                ValueError: If evaluate was not run
            Returns:
                None
        """
        # The tables of the CNN must exist, the baselines use the same bins
        if self.results is None or 'recall_snr' not in self.results:
            raise ValueError('Run evaluate before compare_baselines')
        d = self.dataset
        template, injected, real = self._kinds()
        mag_injected, snr_injected, snr_real = d['mag'][injected], d['snr'][injected], d['snr'][real]

        # Score every row with every baseline
        self.baselines.create_baselines(d['X'], d['Rp'], d['R'], real, seed=seed)

        # Measure every baseline like the CNN
        measured = {}
        for name, score in self.baselines.scores.items():
            # Threshold at 10% false positives on the template rows, and which sources are recovered
            threshold = np.quantile(score[template], 1 - FALSE_POSITIVE_RATE)
            hit_injected, hit_real = score[injected] > threshold, score[real] > threshold

            # AUC of the injected and of the real stamps against the templates
            auc_injected = ShortcutCheck.auc_score(np.r_[score[template], score[injected]],
                                                   np.r_[np.zeros(template.sum()), np.ones(injected.sum())])
            auc_real = ShortcutCheck.auc_score(np.r_[score[template], score[real]],
                                               np.r_[np.zeros(template.sum()), np.ones(real.sum())])

            # Recall in the magnitude bins of the CNN, and in its S/N bins for the real flares and the injected sources
            measured[name] = dict(
                auc_inj=auc_injected, auc_real=auc_real,
                rec_mag=[hit_injected[(mag_injected >= row['lo']) & (mag_injected < row['hi'])].mean()
                         for _, row in self.results['recall_mag'].iterrows()],
                rec_snr_real=[hit_real[(snr_real >= row['lo']) & (snr_real <= row['hi'])].mean()
                              for _, row in self.results['recall_snr'].iterrows()],
                rec_snr_inj=[hit_injected[(snr_injected >= row['lo']) & (snr_injected <= row['hi'])].mean()
                             if ((snr_injected >= row['lo']) & (snr_injected <= row['hi'])).sum() >= MIN_PER_SNR_BIN else np.nan
                             for _, row in self.results['recall_snr'].iterrows()])
        self.results['baselines'] = measured

    def confusion_matrices(self):
        """
            Makes the confusion matrices (class 0 = template, class 1 = template + injected source) of the
            CNN at the 10% false-positive threshold that every recall uses, and at its natural threshold
            (logit 0, probability 0.5), for all injected sources, for those in the alert range and for
            the sub-alert ones; and of every baseline at its own 10% false-positive threshold.
            Raises:
                ValueError: If compare_baselines was not run
            Returns:
                None
        """
        # The baselines must exist
        if self.results is None or 'baselines' not in self.results:
            raise ValueError('Run compare_baselines before confusion_matrices')
        template, injected, _ = self._kinds()

        # Which injected sources are in the alert range and which are sub-alert
        mag = self.dataset['mag'][injected]
        everything, faint, bright = np.ones(injected.sum(), bool), mag >= SUB_ALERT_MAG, mag < SUB_ALERT_MAG
        alert_label, sub_label = f"alert range (mag < {SUB_ALERT_MAG:g})", f"sub-alert (mag >= {SUB_ALERT_MAG:g})"

        # The CNN at the 10% false-positive threshold and at probability 0.5
        matrices = dict(cnn_10={}, cnn_nat={}, base={})
        for label, subset in (('all injected', everything), (alert_label, bright), (sub_label, faint)):
            matrices['cnn_10'][label] = self.confusion(self.score[template], self.score[injected][subset], self.results['thr'])
            matrices['cnn_nat'][label] = self.confusion(self.score[template], self.score[injected][subset], 0.0)

        # Every baseline at its own 10% false-positive threshold
        for name, score in self.baselines.scores.items():
            threshold = np.quantile(score[template], 1 - FALSE_POSITIVE_RATE)
            matrices['base'][name] = {label: self.confusion(score[template], score[injected][subset], threshold)
                                      for label, subset in (('all injected', everything), (sub_label, faint))}
        self.results['confusion'] = matrices

    def print_report(self):
        """
            Prints the results: the detection-limit curve, the baselines, the confusion matrices and the
            real flares scored by the same networks, with the readings that go with them.
            Raises:
                ValueError: If the experiment was not run
            Returns:
                None
        """
        # The experiment must have run
        if self.results is None or 'confusion' not in self.results:
            raise ValueError('Run run_inject before print_report')
        res = self.results
        recall_mag, baselines, confusion = res['recall_mag'], res['baselines'], res['confusion']
        names = list(baselines)

        # What was done
        print(f"\n{res['n_alerts']} alerts from {res['n_hosts']} hosts; trained ONLY on template vs template + injected source "
              f"(magnitudes {self.mag_lo:g} to {self.mag_hi:g}); {res['n_folds']}-fold split by host\n")
        if self.template_channel:
            print(f"TEMPLATE CHANNEL ON: the network also sees the unmodified template of each alert (gain jitter {self.gain_jitter:g}, template blur up to "
                  f"{self.template_blur:g} px, template shift rms {self.template_shift:g} px per axis). The injected "
                  "recall below is therefore a bound\nfor a perfectly registered, flux-matched, PSF-matched reference; it is not the single-stamp "
                  "detection limit and it must not be compared with it\nas if it were the same experiment.\n")

        # The detection-limit curve
        print(f"held-out injected sources vs templates: AUC {res['auc_inj']:.2f}")
        print("threshold at 10% false positives on the held-out templates; recall of injected sources, by magnitude:")
        for _, row in recall_mag.iterrows():
            g = ("  g %.2f" % row['g']) if np.isfinite(row['g']) else ""
            r = ("  r %.2f" % row['r']) if np.isfinite(row['r']) else ""
            print(f"    mag {row['mag']:5.2f}   n={int(row['n']):4d}   recall {row['recall']:.2f} +- {row['err']:.2f}{g}{r}")
        print(f"  50% recall at mag {res['mag50']:.2f}  (g band {res['mag50_g']:.2f}, r band {res['mag50_r']:.2f})")

        # The baselines
        print("\nBASELINES with no learning, same stamps, recall of injected sources at 10% false positives, by magnitude:")
        print("    mag     CNN    " + "  ".join(f"[{k + 1}]" for k in range(len(names))))
        for j, (_, row) in enumerate(recall_mag.iterrows()):
            print(f"    {row['mag']:5.2f}   {row['recall']:.2f}   " + "  ".join(f"{baselines[name]['rec_mag'][j]:.2f}" for name in names))
        for k, name in enumerate(names):
            print(f"    [{k + 1}] {name}:  injected AUC {baselines[name]['auc_inj']:.2f}, real science stamps vs templates AUC {baselines[name]['auc_real']:.2f}")
        print(f"    CNN: injected AUC {res['auc_inj']:.2f}, real {res['auc_real']:.2f}")
        print("  Reading: [1] is what ONE stamp gives with no learning; if the CNN is not clearly above it, the limit is the scatter of the nucleus, not\n"
              "  the network. [2]-[4] add the template (difference imaging, central 5x5 flux; with the structured mismatch of --template-blur/--template-shift\n"
              "  if on): [2] has no flux-scale error, [3] and [4] show how fast a flux-scale error between the two images (it scales with the nucleus\n"
              "  brightness) erodes it. [5] fits the flux scale from the stamp alone (with a prior of the size of the simulated flux-scale error, as zero points would give),\n"
              "  and, with blur or shift on, [6] also fits blur and shift from the stamp alone. Fits from one stamp are noisy and partly degenerate with the\n"
              "  flare, so [5] and [6] can do WORSE than the plain difference [2]-[4]; the fair question for the CNN is whether it is above the best of\n"
              "  [2]-[6] at the same flux-scale error (a detector that only ties them adds nothing over difference imaging in this simulation).")

        # The confusion matrices
        print("\nCONFUSION MATRICES (class 0 = template, class 1 = template + injected flare; held-out stamps, all folds pooled):")
        print("  Recall and false-positive rate do not depend on the class mix; precision and accuracy DO (they depend on how many injected\n"
              "  sources are faint, which is set by --mag-lo/--mag-hi), so quote recall and false-positive rate, not accuracy.")
        self._print_confusion("CNN at the 10% false-positive operating point (the threshold used for every recall above), all injected sources:",
                              confusion['cnn_10']['all injected'])
        for label in list(confusion['cnn_10'])[1:]:
            c = confusion['cnn_10'][label]
            print(f"    {label}: TP {c['tp']}  FN {c['fn']}  recall {c['recall']:.2f}  precision {c['precision']:.2f}  (same {c['tn']} TN and {c['fp']} FP)")
        self._print_confusion("CNN at its natural threshold (probability 0.5), all injected sources:", confusion['cnn_nat']['all injected'])
        print("  all methods at their own 10% false-positive threshold (counts: TP FN FP TN; recall; precision):")
        sub_label = f"sub-alert (mag >= {SUB_ALERT_MAG:g})"
        rows = [("CNN", confusion['cnn_10']['all injected'], confusion['cnn_10'][sub_label])] + \
               [(f"[{k + 1}]", confusion['base'][name]['all injected'], confusion['base'][name][sub_label]) for k, name in enumerate(names)]
        for tag, c_all, c_sub in rows:
            print(f"    {tag:>5}  all: {c_all['tp']:4d} {c_all['fn']:4d} {c_all['fp']:4d} {c_all['tn']:4d}  recall {c_all['recall']:.2f}  precision {c_all['precision']:.2f}"
                  f"   | sub-alert only: {c_sub['tp']:4d} {c_sub['fn']:4d}   recall {c_sub['recall']:.2f}  precision {c_sub['precision']:.2f}")

        # The real flares, scored by the same networks
        print("\nREAL alert flares scored by the same networks (never trained on):")
        print(f"  AUC of real science stamps vs templates {res['auc_real']:.2f};  rank correlation of the score with the flare S/N {res['rho_real']:+.2f}")
        print("  recall by flare S/N in the DIFF stamp:  real flares  |  injected sources in the same S/N range")
        for _, row in res['recall_snr'].iterrows():
            injected = "  n/a" if not np.isfinite(row['inj']) else f"{row['inj']:.2f}"
            print(f"    S/N {row['lo']:5.1f} to {row['hi']:5.1f}   real {row['real']:.2f} +- {row['err_real']:.2f} (n={int(row['n_real'])})   injected {injected} (n={int(row['n_inj'])})")
        print(f"  the same real alerts scored by the no-learning baselines [1]-[{len(names)}] (real recall by S/N bin; injected in brackets):")
        for k, name in enumerate(names):
            print(f"    [{k + 1}] " + "   ".join(f"{a:.2f} ({b:.2f})" for a, b in zip(baselines[name]['rec_snr_real'], baselines[name]['rec_snr_inj'])))
        print("  real flares by difference magnitude (brightest first):")
        for _, row in res['recall_real_mag'].sort_values('mag').iterrows():
            print(f"    diff_mag about {row['mag']:.2f}   n={int(row['n']):3d}   recall {row['recall']:.2f} +- {row['err']:.2f}")

        # How to read the real-vs-injected comparison
        if self.template_channel:
            print("\nTEMPLATE MODE reading: class 0 has an exactly zero difference apart from noise, and the injected sources sit on a "
                  "perfectly matched\nreference. Real alerts also differ from their template in seeing and in flux scale (the zero points), "
                  "so a real flare can look brighter\nor fainter to this network than an injected one of the same S/N; the real-vs-injected "
                  "rows above measure how much that matters.")
        if res['consistent'] is not None:
            if res['consistent'] and self.template_channel:
                print("\nIn template mode the real-vs-injected agreement is a WEAK check (real recall is near saturation for the simple difference "
                      "baselines too).\nThe 50% magnitude is a bound for the simulated mismatch, not a validated detection limit.")
            elif res['consistent']:
                print("\nThe real flares are recovered about as often as injected sources of the same S/N: the injected sources look like "
                      "real flares to the network.\nThe 50% magnitude above is then a fair detection limit for these hosts and noise levels.")
            else:
                print("\nCAUTION: the real flares are recovered at a different rate than injected sources of the same S/N. The injected sources "
                      "do not look\nlike the real flares (PSF, flux scale or host seeing; see the validation lines above), so do not quote the "
                      "50% magnitude as a detection limit yet.")

    def save_scores(self):
        """
            Saves the held-out score of every row, and of every baseline, to the scores file (nothing
            is written if the file name is empty). Columns: kind, alert, host, mag, snr, score and
            base1 to baseN.
            Raises:
                ValueError: If the experiment was not run
            Returns:
                None
        """
        # No file name, no file
        if not self.scores_file:
            return
        if self.baselines.scores is None:
            raise ValueError('Run run_inject before save_scores')
        d = self.dataset

        # One row per stamp, with the name of its kind and the host of its alert
        table = pd.DataFrame(dict(kind=np.array(SCORE_KINDS)[d['kind']], alert=d['alert'], host=d['host'][d['alert']],
                                  mag=d['mag'], snr=d['snr'], score=self.score))

        # The score of every baseline
        for k, score in enumerate(self.baselines.scores.values()):
            table[f"base{k + 1}"] = score

        table.to_csv(self.scores_file, index=False)
        print(f"wrote {self.scores_file}")

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _kinds(self):
        """
            Makes the masks of the three kinds of rows.
            Returns:
                tuple: (template, injected, real) Boolean masks over the rows of the experiment
        """
        kind = self.dataset['kind']

        return kind == 0, kind == 1, kind == 2

    def _completeness_mag(self, mag, hit, level=COMPLETENESS_LEVEL, width=MAG_BIN_WIDTH):
        """
            Finds the magnitude where the recall falls through a level, by linear interpolation
            between bins of the magnitude.
            Arguments:
                mag (ndarray): Magnitude of every injected source
                hit (ndarray): Whether each source was recovered
                level (float): The recall level
                width (float): Width of the magnitude bins
            Returns:
                float: The magnitude of the first crossing from above the level to below it (NaN if there is none)
        """
        # Bins that cover the magnitudes
        mag, hit = np.asarray(mag, float), np.asarray(hit, float)
        edges = np.arange(np.floor(mag.min()), np.ceil(mag.max()) + width, width)

        # Mean magnitude and recall of every bin that has enough sources
        centers, recalls = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            in_bin = (mag >= lo) & (mag < hi)
            if in_bin.sum() >= MIN_PER_MAG_BIN:
                centers.append(mag[in_bin].mean())
                recalls.append(hit[in_bin].mean())

        # Where the recall goes from above the level to below it, interpolate linearly
        for k in range(1, len(centers)):
            if recalls[k - 1] >= level > recalls[k]:
                return float(centers[k - 1] + (recalls[k - 1] - level) / (recalls[k - 1] - recalls[k]) * (centers[k] - centers[k - 1]))

        return float('nan')

    def _print_confusion(self, title, matrix):
        """
            Prints one confusion matrix.
            Arguments:
                title (str): What the matrix is
                matrix (dict): The output of confusion
        """
        print(f"  {title}")
        print("                          predicted: no flare   predicted: flare")
        print(f"    true: template         {matrix['tn']:8d} (TN)        {matrix['fp']:8d} (FP)     false-positive rate {matrix['fpr']:.2f}")
        print(f"    true: injected flare   {matrix['fn']:8d} (FN)        {matrix['tp']:8d} (TP)     recall {matrix['recall']:.2f}")
        print(f"    precision {matrix['precision']:.2f}   balanced accuracy {matrix['balanced_acc']:.2f}   accuracy {matrix['accuracy']:.2f}")