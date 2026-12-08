# FAINT

[![pytorch](https://img.shields.io/badge/pytorch-red?style=for-the-badge)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-orange?style=for-the-badge)](https://scikit-learn.org/)
[![matplotlib](https://img.shields.io/badge/matplotlib-yellow?style=for-the-badge)](https://matplotlib.org/stable/index.html)
[![alerce](https://img.shields.io/badge/alerce-yellowgreen?style=for-the-badge)](https://alerce.science/)
[![astropy](https://img.shields.io/badge/astropy-green?style=for-the-badge)](https://astropy.org/)
[![tqdm](https://img.shields.io/badge/tqdm-009688?style=for-the-badge)](https://tqdm.github.io/)
[![scipy](https://img.shields.io/badge/scipy-blue?style=for-the-badge)](https://scipy.org/)
[![numpy](https://img.shields.io/badge/numpy-blueviolet?style=for-the-badge)](https://numpy.org/doc/)
[![pandas](https://img.shields.io/badge/pandas-purple?style=for-the-badge)](https://pandas.pydata.org/docs/)

## Table of Contents
- [About](#about-faint)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Results](#results)
- [Output Files](#output-files)
- [Package Layout](#package-layout)
- [Limitations](#limitations)
- [AI Disclosure](#ai-disclosure)
- [References](#references)

## About FAINT

FAINT asks how faint a nuclear transient can get and still be found by a small convolutional neural network (CNN) in Zwicky Transient Facility (ZTF) images. A flare in a galaxy nucleus (an AGN flare or a tidal disruption event) sits on top of a nucleus that is already bright, so the question is one of contrast: can a flare be told apart from a nucleus that is only slightly brighter than usual?

The project was built for AST 384C (UT Austin). It uses the ALeRCE alert stamps of known AGN flares (125 host galaxies, 1,190 alerts) and trains the CNN on **injected** point sources of known brightness. This lets the test reach below the magnitude of the faintest real alerts. The label is "transient present", because a single image cannot separate a TDE from an AGN (that needs a light curve).

<p align="center">
  <img src="images/data_range.png" alt="Real alerts and injected range" width="700">
</p>

*Difference magnitudes of the 1,190 real alerts (green) and the range of the injected sources (blue). Almost every real alert is brighter than about mag 20.7, so injected sources fainter than that cannot be checked against real ones.*

### How It Works

The pipeline performs the following steps:

1. **Target Selection**: Turns the He et al. (2025) AGN flare catalog into a list of targets with cuts on flare type, ALeRCE class, peak time and declination
2. **Stamp Download**: Downloads the ALeRCE science, template and difference stamps of every alert, spread evenly in difference magnitude
3. **Noise Matching**: Adds noise (never filters) to every science and template pair until their depth and noise spectrum agree, which removes the background shortcut described under [Results](#results)
4. **PSF Injection**: Fits a Moffat PSF and a zero point per band to the real flares, then adds a point source of chosen magnitude to the noise-matched template
5. **CNN Training**: Trains a small CNN to tell the template from the template plus an injected source, with a 5-fold split by host galaxy
6. **Baselines and Plots**: Scores the same stamps with no-learning baselines (central flux, template subtraction) and writes recall curves and confusion matrices

## Installation

Clone the repository and install it in editable mode (this also installs the dependencies, including PyTorch):

```bash
git clone https://github.com/bellalongo/faint.git
cd faint
pip install -e .
```

The flare catalog is not part of the repository (`*.csv` is gitignored). Download it next to `docs/main.py`:

```bash
cd docs
curl -L -O https://raw.githubusercontent.com/Lyle0831/AGN-Flares/main/AGNFRC.csv
```

## Configuration

FAINT uses five configuration dictionaries, all in `docs/config.py`. Every path is relative to the folder you run `main.py` from.

### TARGET_CONFIG

```python
TARGET_CONFIG = {
    'catalog_dir': 'AGNFRC.csv',                # Path to the He et al. (2025) catalog
    'targets_file': 'targets_alerce.csv',       # Path of the targets CSV to write
    'exclude_types': ['SN', 'Blazar'],          # Catalog 'type' values to drop
    'exclude_alerce': ['bogus', 'SN', 'SLSN', 'SNIa', 'SNII', 'SNIbc',
                       'CV/Nova', 'YSO', 'Blazar', 'VS', 'asteroid'],  # ALeRCE classes to drop
    'min_mjd': 58300.0,                         # Flare peak must fall inside the ZTF baseline
    'max_mjd': 60500.0,
    'min_dec': -28.0,                           # Lowest declination ZTF can see (degrees)
    'max_z': 0.0,                               # Keep z <= max_z (0 = no cut)
    'require_alerce': True,                     # Keep only AGN that have an ALeRCE object
    'max_n': 150,                               # Random subsample size (0 = keep all)
    'seed': 1                                   # Seed of the subsample
}
```

### ALERCE_CONFIG

```python
ALERCE_CONFIG = {
    'targets_file': 'targets_alerce.csv',       # Targets CSV written by TargetList
    'out_dir': 'data/alerce_stamps_big',        # Folder for the stamps and table.csv
    'bands': ['zg', 'zr'],                      # ZTF bands to download
    'n_per_band': 15,                           # Detections per band, spread evenly in magnitude
    'include_negative_diff': False,             # True to also keep fading epochs
    'radius': 3.0,                              # Cone-search radius (arcsec)
    'cache_dir': 'alerce_cache',                # Cache of the ALeRCE answers (runs can be resumed)
    'keep_cols': ['z', 'alerce', 'has_alerce', 'cat_type', 'amp_over_base_g',
                  'amp_over_base_r', 'te_days', 'tg_days'],  # Target columns copied into the table
    'workers': 3,                               # Targets downloaded at the same time
    'sleep': 0.2,                               # Seconds between requests of one worker
    'n_preview': 8                              # Stamps in the preview montage (0 = none)
}
```

### DATA_CONFIG

```python
DATA_CONFIG = {
    'table_dir': 'data/alerce_stamps_big/table.csv',  # Table of stamps written by AlerceStamps
    'mask_half': 12,                            # Half-width (px) of the centre left out of background measurements
    'smooth': 0.0,                              # Optional Gaussian low-pass of the matched stamps (0 = none)
    'degrade': True,                            # Match the depth of every pair before the noise spectra
    'scores_file': 'inj_scores.csv',            # Held-out score of every stamp ('' = do not save)
    'plot_file': 'cnn_inject.png'               # Recall figure (confusion matrices go to *_confusion.png)
}
```

### INJECTION_CONFIG

```python
INJECTION_CONFIG = {
    'mag_lo': 18.5,                             # Brightest injected magnitude
    'mag_hi': 22.5,                             # Faintest injected magnitude
    'n_inject': 1,                              # Injected copies per alert in training (run time grows with it)
    'template_channel': False,                  # True to give the CNN the template as a second channel
    'gain_jitter': 0.0,                         # Random flux-scale error of the template channel (e.g. 0.03)
    'template_blur': 0.0,                       # Largest blur (px) of the template channel (seeing mismatch)
    'template_shift': 0.0,                      # Width (px) of its random shift (registration error)
    'snr_min': 8.0,                             # Smallest flare S/N used to fit the PSF
    'psf_plot_file': 'inject_psf.png'           # PSF and zero-point figure ('' = none)
}
```

`gain_jitter`, `template_blur` and `template_shift` only act on the template channel, so they must be 0 unless `template_channel` is `True`. The settings of the runs on the full set:

| Run | Description | `mag_lo` | `mag_hi` | `template_channel` | `gain_jitter` | `template_blur` | `template_shift` |
|---|---|---|---|---|---|---|---|
| A | Single stamp, no template | 16.5 | 21.5 | `False` | 0 | 0 | 0 |
| C3 | Stamp + template, 3% flux-scale error | 18.5 | 22.5 | `True` | 0.03 | 0 | 0 |
| C10 | Stamp + template, 10% flux-scale error | 18.5 | 22.5 | `True` | 0.10 | 0 | 0 |
| S1 | Structured mismatch (not yet run on the full set) | 18.5 | 22.5 | `True` | 0.10 | 0.7 | 0.2 |

The default dictionary is the single-stamp setting over mag 18.5 to 22.5, which is not exactly any of the four runs.

### CNN_CONFIG

```python
CNN_CONFIG = {
    'folds': 5,                                 # Cross-validation folds (split by host, never by image)
    'epochs': 150,                              # Largest number of epochs of one CNN
    'patience': 15,                             # Epochs without a better validation loss before stopping
    'seeds': 1,                                 # CNNs averaged in every fold (run time grows with it)
    'lr': 1e-3,                                 # Adam learning rate
    'batch_size': 64,                           # Minibatch size
    'p_drop': 0.0                               # Dropout probability of the CNN head
}
```

## Usage

`docs/main.py` wires the classes together. It is run from inside `docs/`, next to `config.py`:

```python
from config import TARGET_CONFIG, ALERCE_CONFIG, DATA_CONFIG, INJECTION_CONFIG, CNN_CONFIG

from pathlib import Path
import sys
sys.path.insert(0, '../')

import faint

def main():
    # Download the stamps only if the table does not exist yet (this needs the internet and takes a while)
    if not Path(DATA_CONFIG['table_dir']).exists():
        # Turn the He et al. (2025) flare catalog into the list of targets
        targets = faint.TargetList(TARGET_CONFIG)
        targets.create_targets()

        # Download the ALeRCE stamps of every target and write the table
        stamps = faint.AlerceStamps(ALERCE_CONFIG)
        stamps.download_stamps()

    # Check inputs (the table has to exist, so this comes after the download)
    faint.InputCheck(DATA_CONFIG, INJECTION_CONFIG, CNN_CONFIG)

    # Inject sources, train and test the CNN, compare it with the baselines and print the report
    experiment = faint.InjectionExperiment(DATA_CONFIG, INJECTION_CONFIG, CNN_CONFIG)
    experiment.create_experiment()

    # Plot the fitted PSF and the injected flares against the real ones
    if INJECTION_CONFIG['psf_plot_file']:
        experiment.injector.create_plot()

    # Plot the recall curves and the confusion matrices
    plotter = faint.Plotter(DATA_CONFIG)
    plotter.create_plots(experiment.results)

if __name__ == '__main__':
    main()
```

Your project directory should be organized as follows:

```
faint/
├── docs/
│   ├── main.py
│   ├── config.py
│   ├── AGNFRC.csv                  # downloaded, see Installation
│   └── data/                       # created by the download (gitignored)
│       └── alerce_stamps_big/
│           ├── table.csv
│           └── <target name>/*.fits
├── faint/                          # the package
├── images/
├── presentation/
├── pyproject.toml
└── requirements.txt
```

Run the pipeline:

```bash
cd docs
python main.py
```

The first run downloads the stamps (this takes a while). If the table already exists, the download is skipped and the run goes straight to the experiment, which takes roughly 25 to 40 minutes for one configuration (1 seed, 5 folds). To use stamps you already have, put them in the folder that `table_dir` points to, or run from the folder that holds `data/`. The `file` column of the table stores the stamp paths exactly as they were written.

## Results

All numbers are **recall at a fixed 10% false-positive rate** on held-out injected sources, in simulation. This is much looser than ZTF's own alert criteria, so it is not alert completeness. The grey region marks magnitudes fainter than the faintest real alerts (about mag 20.7), where the curves are extrapolations of the injection model that no real flare can check.

### 1. Injecting a Transient

<p align="center">
  <img src="images/injection_example.png" alt="Injection example" width="700">
</p>

A point source is added to a noise-matched template. The PSF is a Moffat profile fitted to a stack of real flares in the difference stamps (FWHM about 2.4 px in g and 2.1 px in r) and the brightness comes from a zero point fitted to the difference-image magnitudes (scatter about 0.16 mag). Re-injecting each real alert's own transient reproduces its science stamp in central flux and width.

### 2. The Template Shortcut

<p align="center">
  <img src="images/noise_difference.png" alt="Noise of science and template stamps" width="700">
</p>

Science and template stamps can be told apart from the background noise alone, with a cross-validated AUC of 1.00, because the template is a deeper, resampled coadd. A CNN trained on science versus template would score highly without ever seeing a flare. Noise matching lowers this to an AUC of about 0.62, and a control CNN that sees only the blanked-centre background still reached 0.73, so training on injected sources is used instead: both classes then share the same background by construction.

### 3. Recall of Injected Transients

<p align="center">
  <img src="images/recall.png" alt="Recall with a template" width="700">
</p>

With the template as a second input channel (3% flux-scale error), injected transients are recovered 50% of the time down to about mag 21.6, roughly 0.9 mag below the faintest real alerts. From a single stamp with no template, the 50% point is only about mag 19.3 and the CNN is at chance fainter than about mag 20.7.

<p align="center">
  <img src="images/template.png" alt="3% and 10% flux-scale error" width="700">
</p>

The limit depends on how well the template can be flux-matched to the stamp: with a 10% flux-scale error (the upper bound of the mismatch measured on the real stamps) the 50% point moves to about mag 21.2.

### 4. CNN versus a Plain Difference

<p align="center">
  <img src="images/cnn_vs_diff.png" alt="CNN versus plain difference flux" width="700">
</p>

The central flux of the stamp minus the template, with the same flux-scale error, recovers injected transients as often as the CNN (slightly more often at 3% error, about equal at 10%). The template is what makes fainter detections possible, and the CNN's added value over a plain difference is not shown. The case where a CNN might still win, structured subtraction residuals from seeing and alignment mismatch, is the next test.

### 5. g Band versus r Band

<p align="center">
  <img src="images/g_vs_r.png" alt="g and r band recall" width="700">
</p>

The g band is slightly more sensitive than the r band, by about 0.3 mag at the 50% point (g 21.7 and r 21.4 at 3% error; g 21.3 and r 21.0 at 10% error).

## Output Files

| File | Written by | Contents |
|---|---|---|
| `targets_alerce.csv` | `TargetList` | Targets after the cuts in `TARGET_CONFIG` |
| `<out_dir>/<name>/*.fits` | `AlerceStamps` | One FITS file per alert with science, template and difference stamps |
| `<out_dir>/table.csv` | `AlerceStamps` | One row per stamp (name, file, band, difference magnitude, flare fraction, ...) |
| `<out_dir>/preview.png` | `AlerceStamps` | Montage of random stamps for a visual check |
| `alerce_cache/` | `AlerceStamps` | Cached ALeRCE answers, so a download can be resumed |
| `inj_scores.csv` | `InjectionExperiment` | Held-out score of every stamp, plus the score of each baseline |
| `cnn_inject.png` | `Plotter` | Recall versus injected magnitude, and versus flare S/N |
| `cnn_inject_confusion.png` | `Plotter` | Confusion matrices at the 10% false-positive threshold |
| `inject_psf.png` | `PSFInjector` | Fitted PSF and zero points |

The printed report also lists the calibration, the recall tables per band, the baselines and the confusion matrices.

## Package Layout

| Module | Class | Purpose |
|---|---|---|
| `input_check.py` | `InputCheck` | Validates the configuration dictionaries and input files |
| `targets.py` | `TargetList` | Builds the target list from the flare catalog |
| `alerce_stamps.py` | `AlerceStamps` | Downloads the ALeRCE stamps and writes the table |
| `stamp_data.py` | `StampData` | Turns the table into the arrays the CNN and baselines use |
| `noise_matcher.py` | `NoiseMatcher` | Matches the depth and noise spectrum of science and template stamps |
| `psf_injector.py` | `PSFInjector` | Fits the PSF and zero point and injects sources |
| `cnn.py` | `StampCNN`, `fit`, `augment`, `n_params`, `logits_of` | The CNN and its training, laid out like the course notebooks |
| `baselines.py` | `Baselines` | No-learning baselines (central flux, template subtraction with and without a fitted flux scale) |
| `experiment.py` | `InjectionExperiment` | Runs the injection experiment end to end and prints the report |
| `plotter.py` | `Plotter` | Recall curves and confusion matrices |

The CNN has three blocks of a 3x3 convolution, ReLU and 2x2 max-pool (16, 32 and 64 channels), a global average pool and a linear head: 23,505 parameters with two input channels (the stamp and a constant band channel). Training uses Adam, rotation and flip augmentation, and early stopping on a validation set of host galaxies.

## Limitations

- Everything fainter than about mag 20.7 is a simulation result. The real alerts are the detections that difference imaging already made, so they cannot test the sub-alert regime
- With a template, the CNN is not shown to beat a plain difference flux statistic. The 21.2 to 21.6 limit is a bound for a perfectly registered and PSF-matched template with only a flux-scale error
- The label is "transient present". The training data are AGN flares only (no TDEs), and one image cannot separate a TDE from an AGN
- The sample is mostly high-redshift quasars (median z about 0.74), 125 hosts and 1,190 alerts, and every stamp is an alert (no non-detections)
- The PSF and zero point are fitted on the same alerts used for the validation, and a single Moffat per band is used
- The proper test would score non-alert epochs during flares predicted by the catalog light curves, which needs the ZTF single-epoch images

## AI Disclosure

Claude Code (Anthropic) helped me write the code in this repository. The data preparation code (target selection, stamp download, noise matching and the stamp tables) was written with Claude Code, with a good chunk adapted from my own earlier research code. Claude Code also helped write and debug the injection, CNN and baseline code and converted the scripts into the classes in `faint/`. Claude Code wrote the documentation and this README. The CNN follows the course notebooks (lec13 and lec14), and the class structure and configuration follow my [spec2flux](https://github.com/bellalongo/spec2flux) package. The project question, design decisions and interpretation of the results are my own.

## References

- He, et al. 2025, AGN flare catalog (AGNFRC), [arXiv:2507.20232](https://arxiv.org/abs/2507.20232). Data: [github.com/Lyle0831/AGN-Flares](https://github.com/Lyle0831/AGN-Flares)
- Bellm, E. C., et al. 2019, "The Zwicky Transient Facility: System Overview, Performance, and First Results," PASP, 131, 018002
- Masci, F. J., et al. 2019, "The Zwicky Transient Facility: Data Processing, Products, and Archive," PASP, 131, 018003
- ALeRCE alert broker: [alerce.science](https://alerce.science/)

## License

MIT
