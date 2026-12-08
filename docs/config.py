"""
    Configuration settings for the catalog of flares and the list of targets (TargetList)

        catalog_dir: Path to the He et al. (2025) catalog (AGNFRC.csv is recommended)
        targets_file: Path of the targets CSV to write
        exclude_types: Values of the catalog 'type' column to drop
        exclude_alerce: ALeRCE classes to drop
        min_mjd/max_mjd: The flare peak must fall inside this range (the ZTF baseline)
        min_dec: Lowest allowed declination in degrees (ZTF does not see further south)
        max_z: Keep flares with z <= max_z (0 = no cut; a low z means the host galaxy is visible)
        require_alerce: True to keep only flares whose AGN has an ALeRCE class (an alert object)
        max_n: Size of a random subsample (0 = keep all); 150 gave the 125 hosts and 1,190 alerts of the big set
        seed: Random seed of the subsample
"""
TARGET_CONFIG = {
    'catalog_dir': 'AGNFRC.csv',
    'targets_file': 'targets_alerce.csv',
    'exclude_types': ['SN', 'Blazar'],
    'exclude_alerce': ['bogus', 'SN', 'SLSN', 'SNIa', 'SNII', 'SNIbc', 'CV/Nova', 'YSO', 'Blazar', 'VS', 'asteroid'],
    'min_mjd': 58300.0,
    'max_mjd': 60500.0,
    'min_dec': -28.0,
    'max_z': 0.0,
    'require_alerce': True,
    'max_n': 150,
    'seed': 1
}

"""
    Configuration settings for the download of the ALeRCE alert stamps (AlerceStamps)

        targets_file: Path to the targets CSV written by TargetList
        out_dir: Folder that the stamps and the table (table.csv) are written to
        bands: ZTF bands to download ('zg' and 'zr')
        n_per_band: Detections per band, spread evenly in difference magnitude
        include_negative_diff: True to also keep epochs where the source is fainter than the template
        radius: Cone-search radius in arcseconds
        cache_dir: Folder where the answers of ALeRCE are cached (a run can be resumed)
        keep_cols: Columns of the targets file that are copied into the table
        workers: Number of targets downloaded at the same time
        sleep: Seconds between the stamp requests of one worker
        n_preview: Number of random stamps in the preview montage (0 = no preview)
"""
ALERCE_CONFIG = {
    'targets_file': 'targets_alerce.csv',
    'out_dir': 'data/alerce_stamps_big',
    'bands': ['zg', 'zr'],
    'n_per_band': 15,
    'include_negative_diff': False,
    'radius': 3.0,
    'cache_dir': 'alerce_cache',
    'keep_cols': ['z', 'alerce', 'has_alerce', 'cat_type', 'amp_over_base_g', 'amp_over_base_r', 'te_days', 'tg_days'],
    'workers': 3,
    'sleep': 0.2,
    'n_preview': 8
}

"""
    Configuration settings for the stamps, the noise matching and the output files

        table_dir: Path to the table of stamps written by AlerceStamps (table.csv)
        mask_half: Half-width in pixels of the central region left out of every background measurement
        smooth: Width in pixels of an optional Gaussian low-pass of the matched stamps (0 = none, 0 is what was used)
        degrade: True to match the depth of every science and template pair before the noise spectra are matched
        scores_file: CSV that the held-out score of every stamp is written to ('' = do not save)
        plot_file: PNG of the recall curves; the confusion matrices go to the same name + _confusion.png
"""
DATA_CONFIG = {
    'table_dir': 'data/alerce_stamps_big/table.csv',
    'mask_half': 12,
    'smooth': 0.0,
    'degrade': True,
    'scores_file': 'inj_scores.csv',
    'plot_file': 'cnn_inject.png'
}

"""
    Configuration settings for the injected sources and the imperfect reference (PSFInjector, InjectionExperiment)

        mag_lo: Brightest injected magnitude
        mag_hi: Faintest injected magnitude
        n_inject: Injected copies of every alert in the training set (the run time grows in proportion)
        template_channel: True to give the CNN the unmodified template as a second image channel
        gain_jitter: Random relative flux-scale error between the stamp and the template channel, e.g. 0.03
        template_blur: Largest Gaussian blur in pixels of the template channel (seeing mismatch), e.g. 0.6
        template_shift: Width in pixels of the random shift of the template channel (registration error), e.g. 0.2
        snr_min: Smallest S/N of a flare in the difference stamp for it to shape the PSF
        psf_plot_file: PNG of the PSF and the zero points ('' = no figure)

    gain_jitter, template_blur and template_shift only act on the template channel, so they must be 0
    unless template_channel is True. The settings of the runs on the big set (1,190 alerts, 125 hosts):
        A    single stamp:                      mag_lo 16.5, mag_hi 21.5, template_channel False
        C3   stamp + template, 3% error:        mag_lo 18.5, mag_hi 22.5, template_channel True, gain_jitter 0.03
        C10  stamp + template, 10% error:       mag_lo 18.5, mag_hi 22.5, template_channel True, gain_jitter 0.10
        S1   structured mismatch (set from measure_mismatch.py):
                                                mag_lo 18.5, mag_hi 22.5, template_channel True, gain_jitter 0.10,
                                                template_blur 0.7, template_shift 0.2
"""
INJECTION_CONFIG = {
    'mag_lo': 18.5,
    'mag_hi': 22.5,
    'n_inject': 1,
    'template_channel': False,
    'gain_jitter': 0.0,
    'template_blur': 0.0,
    'template_shift': 0.0,
    'snr_min': 8.0,
    'psf_plot_file': 'inject_psf.png'
}

"""
    Configuration settings for the CNN and its training (InjectionExperiment)

        folds: Number of cross-validation folds (the split is by host, never by image)
        epochs: Largest number of epochs of one CNN (training stops earlier, see patience)
        patience: Epochs without a better validation loss before training stops
        seeds: Number of CNNs averaged in every fold (the run time grows in proportion)
        lr: Learning rate of Adam
        batch_size: Minibatch size
        p_drop: Dropout probability of the CNN head
"""
CNN_CONFIG = {
    'folds': 5,
    'epochs': 150,
    'patience': 15,
    'seeds': 1,
    'lr': 1e-3,
    'batch_size': 64,
    'p_drop': 0.0
}

"""
    Configuration settings for the shortcut check (ShortcutCheck)

        match: True to noise match the stamps first (False checks the raw stamps)
        plot_file: PNG of the check ('' = no figure)
"""
SHORTCUT_CONFIG = {
    'match': True,
    'plot_file': 'shortcut_check.png'
}