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