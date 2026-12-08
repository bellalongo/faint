import os
from os.path import exists
import pandas as pd

# ------------------------------
# Constants
# ------------------------------
TABLE_COLUMNS = ['name', 'file']  # Columns the table written by alerce_stamps.py must have
PLOT_EXTENSION = '.png'  # Figure file type
MIN_FOLDS = 2  # Smallest number of cross-validation folds (split by host)

# ------------------------------
# InputCheck Class
# ------------------------------
class InputCheck(object):
    """
        This class validates all configuration parameters to ensure they are properly
        formatted and contain valid values before the injection experiment is run.
        Attributes:
            table_dir (str): Path to the table CSV written by alerce_stamps.py
            mask_half (int): Half-width in pixels of the background mask used for noise matching
            smooth (int or float): Width in pixels of an optional common low-pass (0 = off)
            degrade (bool): Whether to add noise to match the depth of each science/template pair
            scores_file (str): Path of the CSV for the held-out score of every stamp ('' = do not save)
            plot_file (str): Path of the recall-vs-magnitude figure (must end in '.png')

            mag_lo (int or float): Brightest injected difference magnitude
            mag_hi (int or float): Faintest injected difference magnitude
            n_inject (int): Number of injected copies per alert in the training set
            template_channel (bool): Whether the unmodified template is a second input channel
            gain_jitter (int or float): Random relative flux-scale error of the template channel
            template_blur (int or float): Largest Gaussian blur in pixels of the template channel
            template_shift (int or float): Rms shift in pixels of the template channel

            folds (int): Number of cross-validation folds (split by host)
            epochs (int): Maximum number of training epochs
            patience (int): Epochs without improvement before early stopping
            seeds (int): Number of CNNs averaged per fold
            lr (int or float): Adam learning rate
            batch_size (int): Minibatch size
            p_drop (int or float): Dropout probability of the CNN head
    """
    def __init__(self, data_config, injection_config, cnn_config):
        """
            Initializes all values from the configuration files and validates them.
            Arguments:
                data_config (dict): Dictionary containing data configuration values
                injection_config (dict): Dictionary containing injection configuration values
                cnn_config (dict): Dictionary containing CNN configuration values
            Raises:
                TypeError: If any parameter has an incorrect data type
                FileNotFoundError: If any specified file or folder does not exist
                ValueError: If any parameter has an invalid value
        """
        # Extract from configs
        self.table_dir = data_config['table_dir']
        self.mask_half = data_config['mask_half']
        self.smooth = data_config['smooth']
        self.degrade = data_config['degrade']
        self.scores_file = data_config['scores_file']
        self.plot_file = data_config['plot_file']

        self.mag_lo = injection_config['mag_lo']
        self.mag_hi = injection_config['mag_hi']
        self.n_inject = injection_config['n_inject']
        self.template_channel = injection_config['template_channel']
        self.gain_jitter = injection_config['gain_jitter']
        self.template_blur = injection_config['template_blur']
        self.template_shift = injection_config['template_shift']

        self.folds = cnn_config['folds']
        self.epochs = cnn_config['epochs']
        self.patience = cnn_config['patience']
        self.seeds = cnn_config['seeds']
        self.lr = cnn_config['lr']
        self.batch_size = cnn_config['batch_size']
        self.p_drop = cnn_config['p_drop']

        # Check files
        self.check_files()

        # Check data inputs
        self.check_data()

        # Check booleans
        self.check_booleans()

        # Check injection inputs
        self.check_injection()

        # Check template channel inputs
        self.check_template_channel()

        # Check CNN inputs
        self.check_cnn()

    def check_files(self):
        """
            Checks if required files exist and the output paths are usable.
            Raises:
                TypeError: If any file path is not a string
                FileNotFoundError: If the table does not exist or an output folder is missing
                ValueError: If the table lacks required columns or the plot is not a png
            Returns:
                None
        """
        # Check types
        self._check_type('table_dir', self.table_dir, str)
        self._check_type('scores_file', self.scores_file, str)
        self._check_type('plot_file', self.plot_file, str)

        # Check values
        if not exists(self.table_dir):
            raise FileNotFoundError(f"The file for table_dir: {self.table_dir} does not exist")

        # Check that the table has the columns the experiment needs
        table_columns = pd.read_csv(self.table_dir, nrows=0).columns
        for column in TABLE_COLUMNS:
            if column not in table_columns:
                raise ValueError(f"The table {self.table_dir} needs a column '{column}' (use the table written by alerce_stamps.py)")

        # Check that the plot is a png
        if not self.plot_file.endswith(PLOT_EXTENSION):
            raise ValueError(f"plot_file {self.plot_file} must end in '{PLOT_EXTENSION}'")

        # Check that the output folders exist (an empty scores_file means do not save)
        for variable, path in [('scores_file', self.scores_file), ('plot_file', self.plot_file)]:
            folder = os.path.dirname(path)
            if path != '' and folder != '' and not exists(folder):
                raise FileNotFoundError(f"The folder for {variable}: {folder} does not exist")

    def check_data(self):
        """
            Checks if the noise matching inputs are of correct variable types and values.
            Raises:
                TypeError: If any parameter has an incorrect data type
                ValueError: If any parameter has an invalid value
            Returns:
                None
        """
        # Check types
        self._check_type('mask_half', self.mask_half, int)
        self._check_type('smooth', self.smooth, (int, float))

        # Check values
        if self.mask_half < 1:
            raise ValueError(f"mask_half {self.mask_half} must be at least 1 pixel")

        if self.smooth < 0:
            raise ValueError(f"smooth {self.smooth} cannot be negative")

    def check_booleans(self):
        """
            Checks if input booleans are of type bool.
            Raises:
                TypeError: If any boolean parameter is not of type bool
            Returns:
                None
        """
        # Check types
        self._check_type('degrade', self.degrade, bool)
        self._check_type('template_channel', self.template_channel, bool)

    def check_injection(self):
        """
            Checks if the injected source inputs are of correct variable types and values.
            Raises:
                TypeError: If any parameter has an incorrect data type
                ValueError: If any parameter has an invalid value
            Returns:
                None
        """
        # Check types
        self._check_type('mag_lo', self.mag_lo, (int, float))
        self._check_type('mag_hi', self.mag_hi, (int, float))
        self._check_type('n_inject', self.n_inject, int)

        # Check values (a larger magnitude is a fainter source)
        if self.mag_lo >= self.mag_hi:
            raise ValueError(f"mag_lo {self.mag_lo} (brightest) must be smaller than mag_hi {self.mag_hi} (faintest)")

        if self.n_inject < 1:
            raise ValueError(f"n_inject {self.n_inject} must be at least 1")

    def check_template_channel(self):
        """
            Checks if the template channel inputs are of correct variable types and values.
            The flux-scale error, blur and shift only act on the template channel, so they
            must be zero unless template_channel is True.
            Raises:
                TypeError: If any parameter has an incorrect data type
                ValueError: If any parameter has an invalid value
            Returns:
                None
        """
        # Check types
        self._check_type('gain_jitter', self.gain_jitter, (int, float))
        self._check_type('template_blur', self.template_blur, (int, float))
        self._check_type('template_shift', self.template_shift, (int, float))

        # Check values
        if self.gain_jitter < 0 or self.gain_jitter >= 1:
            raise ValueError(f"gain_jitter {self.gain_jitter} must be between 0 and 1 (0 = no flux-scale error)")

        if self.template_blur < 0:
            raise ValueError(f"template_blur {self.template_blur} cannot be negative")

        if self.template_shift < 0:
            raise ValueError(f"template_shift {self.template_shift} cannot be negative")

        # Check that the template perturbations have a template channel to act on
        if not self.template_channel:
            for variable, value in [('gain_jitter', self.gain_jitter),
                                    ('template_blur', self.template_blur),
                                    ('template_shift', self.template_shift)]:
                if value != 0:
                    raise ValueError(f"{variable} {value} only acts on the template channel, set template_channel to True or {variable} to 0")

    def check_cnn(self):
        """
            Checks if the CNN training inputs are of correct variable types and values.
            Raises:
                TypeError: If any parameter has an incorrect data type
                ValueError: If any parameter has an invalid value
            Returns:
                None
        """
        # Check types
        self._check_type('folds', self.folds, int)
        self._check_type('epochs', self.epochs, int)
        self._check_type('patience', self.patience, int)
        self._check_type('seeds', self.seeds, int)
        self._check_type('lr', self.lr, (int, float))
        self._check_type('batch_size', self.batch_size, int)
        self._check_type('p_drop', self.p_drop, (int, float))

        # Check values
        if self.folds < MIN_FOLDS:
            raise ValueError(f"folds {self.folds} must be at least {MIN_FOLDS}")

        if self.epochs < 1:
            raise ValueError(f"epochs {self.epochs} must be at least 1")

        if self.patience < 1:
            raise ValueError(f"patience {self.patience} must be at least 1")

        if self.seeds < 1:
            raise ValueError(f"seeds {self.seeds} must be at least 1")

        if self.lr <= 0:
            raise ValueError(f"lr {self.lr} must be positive")

        if self.batch_size < 2:
            raise ValueError(f"batch_size {self.batch_size} must be at least 2")

        if self.p_drop < 0 or self.p_drop >= 1:
            raise ValueError(f"p_drop {self.p_drop} must be between 0 and 1")

    # ------------------------------
    # Private Helper Functions
    # ------------------------------
    def _check_type(self, name, value, expected_type):
        """
            Checks that a configuration value has the expected type. A bool is not
            accepted as an int or float, since isinstance(True, int) is True in Python.
            Arguments:
                name (str): Name of the variable, used in the error message
                value (any): Value to check
                expected_type (type or tuple): Allowed type or types
            Raises:
                TypeError: If the value is not of the expected type
            Returns:
                None
        """
        # Check for a bool passed as a number
        if isinstance(value, bool) and expected_type is not bool:
            raise TypeError(f"Variable {name} must be of type {self._type_names(expected_type)}, not 'bool'")

        # Check type
        if not isinstance(value, expected_type):
            raise TypeError(f"Variable {name} must be of type {self._type_names(expected_type)}")

    def _type_names(self, expected_type):
        """
            Builds a readable list of type names for error messages.
            Arguments:
                expected_type (type or tuple): Allowed type or types
            Returns:
                str: Type names, for example "'int' or 'float'"
        """
        # Make a tuple so that one type and several types are handled the same way
        if not isinstance(expected_type, tuple):
            expected_type = (expected_type,)

        return ' or '.join(f"'{t.__name__}'" for t in expected_type)