"""
Base Torch Dataset
------------------
"""

from abc import ABC, abstractmethod

from torch.utils.data import Dataset

from darts import TimeSeries
from darts.logging import get_logger, raise_log
from darts.utils.data.torch_datasets.utils import (
    TorchInferenceDatasetOutput,
    TorchTrainingDatasetOutput,
)
from darts.utils.data.utils import (
    _SERIES_TYPES,
    FeatureType,
)

logger = get_logger(__name__)

_SampleIndexType = dict[FeatureType, tuple[int | None, int | None]]


class TorchDataset(ABC, Dataset):
    def __init__(self):
        """
        Abstract class for all datasets that can be used with Darts' `TorchForecastingModel`.

        Provides an efficient method to compute the feature index range to be extracted for any sample.
        """

        self._index_memory: dict = {}

    @abstractmethod
    def __len__(self) -> int:
        """The total number of samples that can be extracted."""

    @abstractmethod
    def __getitem__(
        self, idx: int
    ) -> TorchTrainingDatasetOutput | TorchInferenceDatasetOutput:
        """Returns a sample drawn from this dataset."""

    def _memory_indexer(
        self,
        series_idx: int,
        series: TimeSeries,
        shift: int,
        input_chunk_length: int,
        output_chunk_length: int,
        end_of_output_idx: int,
        past_covariates: TimeSeries | None,
        future_covariates: TimeSeries | None,
        sample_weight: TimeSeries | None,
        n: int | None,
    ) -> _SampleIndexType:
        """Returns dict with feature names and (start, end) index ranges.

        The features are (past target, future target, past cov, future past cov, historic future cov,
        future cov, sample weight)

        """
        pass
