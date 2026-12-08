import matplotlib.pyplot as plt
import numpy as np

# ------------------------------
# Constants
# ------------------------------
REQUIRED_RESULTS = ['recall_mag', 'recall_snr', 'recall_real_mag', 'confusion']  # Entries of the results that the figures need
RECALL_FIGURE_SIZE = (9.5, 3.8)  # Width and height in inches of the figure of the recall curves
CONFUSION_FIGURE_SIZE = (10.5, 3.6)  # Width and height in inches of the figure of the confusion matrices
CONFUSION_SUFFIX = '_confusion.png'  # Added to the name of the plot file (without its extension) for the confusion matrices
PLOT_DPI = 130  # Resolution of the figures
CHANCE_RECALL = 0.10  # Recall of a detector that guesses, equal to the false-positive rate every recall is measured at
RECALL_MAX = 1.02  # Top of the recall axes
LEGEND_FONT_SIZE = 7  # Font size of the legends
CAPSIZE = 2  # Size in points of the caps of the error bars
LINE_WIDTH = 0.8  # Width of the dashed line of chance recall
DARK_CELL = 0.5  # A confusion-matrix cell whose row fraction is above this is dark, so its text is white
CELL_FONT_SIZE = 10  # Font size of the numbers in the confusion matrices
TITLE_FONT_SIZE = 8  # Font size of the titles of the confusion matrices
SUPTITLE_FONT_SIZE = 9  # Font size of the title of the whole confusion figure

# ------------------------------
# Plotter Class
# ------------------------------
class Plotter(object):
    """
        This class makes the figures of the injection experiment (InjectionExperiment) from its results.
        Two figures are written, named after the plot file:
            plot_file                   Recall at 10% false positives, left: against the injected magnitude (all
                                        sources, g and r) with the real flares by difference magnitude; right: against
                                        the S/N of the flare in the difference stamp, real flares and injected sources.
                                        The magnitude axis is inverted: the BRIGHT end is on the RIGHT.
            plot_file + _confusion      The confusion matrices of the CNN at the 10% false-positive threshold (all
                                        injected sources, alert range, sub-alert), as counts and row percentages.
        Attributes:
            plot_file (str): File of the recall figure ('' = no figures). The confusion figure is named after it
    """
    def __init__(self, data_config):
        """
            Initializes the Plotter with configuration settings.
            Arguments:
                data_config (dict): Dictionary containing data configuration values
        """
        # Where the figures are saved
        self.plot_file = data_config['plot_file']

    # ------------------------------
    # Public Functions
    # ------------------------------
    def create_plots(self, results):
        """
            Makes both figures (nothing is written if the plot file name is empty).
            Arguments:
                results (dict): The results of InjectionExperiment (its attribute results)
            Raises:
                ValueError: If the results lack an entry that the figures need
            Returns:
                None
        """
        # No file name, no figures
        if not self.plot_file:
            return

        # The recall curves, then the confusion matrices
        self.create_recall_plot(results)
        self.create_confusion_plot(results)

    def create_recall_plot(self, results):
        """
            Makes the figure of the recall curves: against the injected magnitude (left), and against the
            S/N of the flare in the difference stamp (right).
            Arguments:
                results (dict): The results of InjectionExperiment (its attribute results)
            Raises:
                ValueError: If the results lack an entry that the figures need
            Returns:
                None
        """
        # The results must have what is plotted
        self._check_results(results)

        # Two panels next to each other
        fig, axes = plt.subplots(1, 2, figsize=RECALL_FIGURE_SIZE)

        # Left: recall of the injected sources by magnitude, for all sources and per band
        table = results['recall_mag']
        axes[0].errorbar(table['mag'], table['recall'], yerr=table['err'], marker='o', capsize=CAPSIZE, label='injected (all)')
        for column, label in (('g', 'g band'), ('r', 'r band')):
            axes[0].plot(table['mag'], table[column], ls=':', marker='.', label=label)

        # Left: the real flares, by their difference magnitude
        real_table = results['recall_real_mag']
        if len(real_table):
            axes[0].errorbar(real_table['mag'], real_table['recall'], yerr=real_table['err'], marker='s', color='k',
                             ls='none', capsize=CAPSIZE, label='real flares')

        # Left: chance level, and the bright end on the right
        axes[0].axhline(CHANCE_RECALL, color='k', ls='--', lw=LINE_WIDTH)
        axes[0].invert_xaxis()
        axes[0].set_xlabel('flare difference magnitude (brighter to the right)')
        axes[0].set_ylabel('recall at 10% false positives')
        axes[0].set_ylim(0, RECALL_MAX)
        axes[0].legend(fontsize=LEGEND_FONT_SIZE)

        # Right: recall of the real flares and of the injected sources by flare S/N
        snr_table = results['recall_snr']
        if len(snr_table):
            axes[1].errorbar(snr_table['snr'], snr_table['real'], yerr=snr_table['err_real'], marker='s', color='k',
                             capsize=CAPSIZE, label='real flares')
            axes[1].plot(snr_table['snr_inj'], snr_table['inj'], marker='o', label='injected (at its own median S/N)')

        # Right: chance level and labels
        axes[1].axhline(CHANCE_RECALL, color='k', ls='--', lw=LINE_WIDTH)
        axes[1].set_xlabel('flare S/N in the difference stamp (aperture)')
        axes[1].set_ylim(0, RECALL_MAX)
        axes[1].legend(fontsize=LEGEND_FONT_SIZE)

        # Save and close the figure
        fig.tight_layout()
        fig.savefig(self.plot_file, dpi=PLOT_DPI)
        plt.close(fig)

    def create_confusion_plot(self, results):
        """
            Makes the figure of the confusion matrices of the CNN at the 10% false-positive threshold
            (rows are the truth, columns the prediction; counts and row percentages), one panel for all
            injected sources, one for those in the alert range and one for the sub-alert ones.
            Arguments:
                results (dict): The results of InjectionExperiment (its attribute results)
            Raises:
                ValueError: If the results lack an entry that the figures need
            Returns:
                None
        """
        # The results must have what is plotted
        self._check_results(results)

        # One panel per group of injected sources
        matrices = results['confusion']['cnn_10']
        fig, axes = plt.subplots(1, len(matrices), figsize=CONFUSION_FIGURE_SIZE)
        for ax, label in zip(axes, matrices):
            # The matrix: rows are the truth (template, injected), columns the prediction (no flare, flare)
            c = matrices[label]
            counts = np.array([[c['tn'], c['fp']], [c['fn'], c['tp']]])

            # Colour by the fraction of the row
            ax.imshow(counts / counts.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap='Blues')

            # The count and the row percentage in every cell, in white on a dark cell
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{counts[i, j]}\n{100 * counts[i, j] / counts[i].sum():.0f}%", ha='center', va='center',
                            color='white' if counts[i, j] / counts[i].sum() > DARK_CELL else 'black', fontsize=CELL_FONT_SIZE)

            # Labels
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['no flare', 'flare'])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['template', 'injected'])
            ax.set_xlabel('predicted')
            ax.set_title(label, fontsize=TITLE_FONT_SIZE)

        # Title, then save and close the figure
        axes[0].set_ylabel('truth')
        fig.suptitle('CNN confusion matrices at the 10% false-positive threshold (held-out)', fontsize=SUPTITLE_FONT_SIZE)
        fig.tight_layout()
        fig.savefig(self._confusion_file(), dpi=PLOT_DPI)
        plt.close(fig)

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _check_results(self, results):
        """
            Checks that the results have every entry the figures need.
            Arguments:
                results (dict): The results of InjectionExperiment
            Raises:
                ValueError: If an entry is missing (the experiment was not run to the end)
        """
        # Entries that only exist once the experiment has run to the end
        for entry in REQUIRED_RESULTS:
            if entry not in results:
                raise ValueError(f"The results lack '{entry}', run InjectionExperiment.run_inject first")

    def _confusion_file(self):
        """
            Makes the name of the confusion figure: the plot file without its extension, plus a suffix.
            Returns:
                str: The file name
        """
        return str(self.plot_file).rsplit('.', 1)[0] + CONFUSION_SUFFIX