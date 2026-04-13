"""
Model selection utilities
-------------------------

Utilities that help in model selection e.g. by splitting a dataset.
"""

from collections.abc import Sequence

from darts import TimeSeries
from darts.typing import TimeSeriesLike

MODEL_AWARE = "model-aware"
SIMPLE = "simple"


class SplitTimeSeriesSequence(Sequence):
    """
    This class is primarily meant to be instantiated from ``train_test_split()`` function.
    """

    def __init__(
        self,
        type: str,
        data: Sequence[TimeSeries],
        test_size: float | int | None = 0.25,
        axis: int | None = 0,
        input_size: int | None = None,
        horizon: int | None = None,
        vertical_split_type: str | None = SIMPLE,
    ):
        if type not in ["train", "test"]:
            raise AttributeError(
                "Value for type parameter should be either `train` or `test`"
            )

        if not data:
            raise AttributeError("The `data` parameter cannot be empty.")

        if axis not in [0, 1]:
            raise AttributeError("The `axis` parameter should be either 0 or 1.")

        if vertical_split_type not in [SIMPLE, MODEL_AWARE]:
            raise AttributeError(
                "`vertical_split_type` can be either `simple` or `model-aware`."
            )

        if (
            axis == 1
            and vertical_split_type == MODEL_AWARE
            and (horizon == 0 or input_size == 0)
        ):
            raise AttributeError(
                "You need to provide non-zero `horizon` and `input_size` parameters when axis=1"
            )

        self.type = type
        self.data = data
        self.test_size = test_size
        self.axis = axis
        self.input_size = input_size
        self.horizon = horizon
        self.vertical_split_type = vertical_split_type
        self._horizontal_split_index = None

    def _get_horizontal_split_index(self):
        pass

    def _get_vertical_split_indices(self, ts_length):
        pass

    def __getitem__(self, i: int) -> TimeSeries:
        if self.axis == 0:
            split_index = self._get_horizontal_split_index()
            if self.type == "train":
                if i >= split_index:
                    raise IndexError("Exceeded the size of the training sequence.")
                return self.data[i]
            else:
                if i + split_index >= len(self.data):
                    raise IndexError("Exceeded the size of the test sequence.")
                return self.data[split_index + i]
        else:  # axis == 1
            train_end_index, test_start_index = self._get_vertical_split_indices(
                len(self.data[i])
            )
            if self.type == "train":
                return self.data[i][:train_end_index]
            else:
                return self.data[i][test_start_index:]

    def __len__(self):
        if self.axis == 0:
            split_index = self._get_horizontal_split_index()
            if self.type == "train":
                return split_index
            else:
                return len(self.data) - split_index
        else:
            return len(self.data)

    @classmethod
    def make_splitter(
        cls,
        data: TimeSeriesLike,
        test_size: float | int | None = 0.25,
        axis: int | None = 0,
        input_size: int | None = 0,
        horizon: int | None = 0,
        vertical_split_type: str | None = SIMPLE,
        lazy: bool = False,
    ) -> (
        tuple[TimeSeries, TimeSeries]
        | tuple[Sequence[TimeSeries], Sequence[TimeSeries]]
    ):
        pass


def train_test_split(
    data: TimeSeriesLike,
    test_size: float | int | None = 0.25,
    axis: int | None = 0,
    input_size: int | None = 0,
    horizon: int | None = 0,
    vertical_split_type: str | None = SIMPLE,
    lazy: bool = False,
) -> tuple[TimeSeries, TimeSeries] | tuple[Sequence[TimeSeries], Sequence[TimeSeries]]:
    """
    Splits the provided series into training and test series.

    Supports splitting along the sample axis or time axis.
    If the input type is single TimeSeries, then only splitting over time axis is available, thus `input_size` and
    `horizon` have to be provided.

    When splitting over the time axis, splitter tries to greedy satisfy the requested test set size, i.e., when one of
    the timeseries in the sequence is too small, all samples will go to the test set and the exception will be raised.

    Time axis split with ``'model-aware'`` split type enabled tries to reclaim as many datapoints for training as
    possible by partially overlapping test and training set. This is possible because only the forecasted part of
    the test set cannot be used for training. The formula to calculate the last available timestep for the training
    set is the following:

        ``train end index = ts_length - horizon - test_size``

    And the formula to calculate the first timestep of the test dataset is:

        ``test start index = ts_length - horizon - test_size - input_size + 1``

    Parameters
    ----------
    data
        original dataset to split into training and test
    test_size
        size of the test set. If the value is between 0 and 1, parameter is treated as a split proportion. Otherwise,
        it is treated as an absolute number of samples from each timeseries that will be in the test set.
        [default = 0.25]
    axis
        Axis to split the dataset on. When 0 (default), it is split on samples. Otherwise, if `axis = 1`,
        timeseries are split along the time axis. Note that for single timeseries the default option is 1
        (0 makes no sense). [default: 0 for sequence of timeseries, 1 for timeseries]
    input_size
        size of the input. Only valid with ``vertical_split_type == 'model-aware'``. [default: None]
    horizon
        forecast horizon. Only valid with ``vertical_split_type == 'model-aware'``. [default: None]
    vertical_split_type
        can be either ``'simple'``, where the exact number from test size will be deducted from timeseries for test set
        and remaining will go to training set; or ``'model-aware'``, where you have to provide `input_size` and
        `horizon` as well. Note, that the second option is more efficient timestep-wise, since training and test sets
        will partially overlap. [default: ``'simple'``]
    lazy
        by default, train and test datasets are returned as a list of timeseries. This may be memory
        inefficient if the dataset is large, so setting this flag instead allows to return a ``Sequence`` object
        loading the data lazily. Warning: turning ``lazy`` on disables some sanity checks for the datasets
        that may result in exceptions during sample generation. [default: False]

    Returns
    -------
    tuple of two Sequence[TimeSeries], or tuple of two Timeseries
        Training and test datasets tuple.
    """
    pass
