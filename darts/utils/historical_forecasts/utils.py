"""
Optimized Historical Forecasts Utils
------------------------------------
"""

import inspect
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, Literal, TypeAlias, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from darts.dataprocessing.pipeline import Pipeline
from darts.dataprocessing.transformers import (
    BaseDataTransformer,
    FittableDataTransformer,
)
from darts.logging import get_logger, raise_log
from darts.timeseries import TimeSeries, slice_intersect
from darts.typing import TimeIndex, TimeSeriesLike
from darts.utils.ts_utils import (
    SeriesType,
    get_series_seq_type,
    get_single_series,
    series2seq,
)
from darts.utils.utils import n_steps_between

logger = get_logger(__name__)

T = TypeVar("T")

ExtendedTimeIndex: TypeAlias = (
    TimeIndex | tuple[int, int] | tuple[pd.Timestamp, pd.Timestamp]
)


def _historical_forecasts_general_checks(
    model, series, kwargs, is_conformal: bool = False
):
    """
    Performs checks common to ForecastingModel and SKLearnModel backtest() methods

    Parameters
    ----------
    model
        The forecasting model.
    series
        Either series when called from ForecastingModel, or target_series if called from SKLearnModel
    kwargs
        Params specified by the caller of backtest(), they take precedence over the arguments' default values
    """
    pass


def _historical_forecasts_sanitize_kwargs(
    model,
    fit_kwargs: dict[str, Any] | None,
    predict_kwargs: dict[str, Any] | None,
    retrain: bool,
    val_length: int,
    show_warnings: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert kwargs to dictionary, check that their content is compatible with called methods."""
    pass


def _historical_forecasts_check_kwargs(
    hfc_args: set[str],
    name_kwargs: str,
    dict_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """
    Return the kwargs dict without the arguments unsupported by the model method.

    Raise a warning if some argument are not supported and an exception if some arguments interfere with
    historical_forecasts logic.
    """
    pass


def _get_start_index(
    series: TimeSeries,
    series_idx: int,
    start: pd.Timestamp | int | float,
    start_format: Literal["value", "position"],
    stride: int,
    historical_forecasts_time_index: ExtendedTimeIndex | None = None,
):
    """Finds a valid historical forecast start point within either `series` or `historical_forecasts_time_index`
    (depending on whether `historical_forecasts_time_index` is passed, denoted as `ref`).

    - If `start` is larger or equal to the first index of `ref`, uses `start` directly.
    - If `start` is before the first index of `ref`, tries to find a start point within `ref` that lies a
      round-multiple `stride` time steps ahead of `start`.

    Raises an error if the new start index from above is larger than the last index in `ref`.

    Parameters
    ----------
    series
        A time series. If `historical_forecasts_time_index` is `None`, will use this series' time index as a reference
        index.
    series_idx
        The sequence index of the `series`.
    start
        The start point for historical forecasts.
    start_format
        The start format for historical forecasts.
    stride
        The stride for historical forecasts.
    historical_forecasts_time_index
        Optionally, the historical forecast index (or the boundaries only) to use as the reference index.
    """
    series_start, series_end = series._time_index[0], series._time_index[-1]
    has_dti = series._has_datetime_index
    # find start position relative to the series start time
    if isinstance(start, float):
        # fraction of series
        rel_start = series.get_index_at_point(start)
    elif start_format == "value" and not (isinstance(start, int) and has_dti):
        # start is a time stamp for DatetimeIndex, and integer for RangeIndex
        rel_start = n_steps_between(start, series_start, freq=series.freq)
    else:
        # start is a positional index
        start: int
        rel_start = start if start >= 0 else len(series) - abs(start)

    # find actual start time
    start_idx = _adjust_start(rel_start, stride)
    _check_start(
        series=series,
        start_idx=start_idx,
        start=start,
        start_format=start_format,
        series_start=series_start,
        ref_start=series_start,
        ref_end=series_end,
        stride=stride,
        series_idx=series_idx,
        is_historical_forecast=False,
    )
    if historical_forecasts_time_index is not None:
        hfc_start, hfc_end = (
            historical_forecasts_time_index[0],
            historical_forecasts_time_index[-1],
        )
        # at this point, we know that `start_idx` is within `series`. Now, find the position of that time step
        # relative to the first forecastable point
        rel_start_hfc = n_steps_between(
            series._time_index[start_idx], hfc_start, freq=series.freq
        )
        # get the positional index of `hfc_start` in `series`
        hfc_start_idx = start_idx - rel_start_hfc
        # potentially, adjust the position to be inside the forecastable points
        hfc_start_idx += _adjust_start(rel_start_hfc, stride)
        _check_start(
            series=series,
            start_idx=hfc_start_idx,
            start=start,
            start_format=start_format,
            series_start=series_start,
            ref_start=hfc_start,
            ref_end=hfc_end,
            stride=stride,
            series_idx=series_idx,
            is_historical_forecast=True,
        )
        start_idx = hfc_start_idx
    return start_idx, rel_start


def _adjust_start(rel_start, stride):
    """If relative start position `rel_start` is negative, then adjust it to the first non-negative index that lies a
    round-multiple of `stride` ahead of `rel_start`
    """
    if rel_start >= 0:
        start_idx = rel_start
    else:
        # if `start` lies before the start time of `series` -> check if there is a valid start point in
        # `series` that is a round-multiple of `stride` ahead of `start`
        start_idx = (
            rel_start
            + (abs(rel_start) // stride + int(abs(rel_start) % stride > 0)) * stride
        )
    return start_idx


def _check_start(
    series: TimeSeries,
    start_idx: int,
    start: pd.Timestamp | int | float,
    start_format: Literal["value", "position"],
    series_start: pd.Timestamp | int,
    ref_start: pd.Timestamp | int,
    ref_end: pd.Timestamp | int,
    stride: int,
    series_idx: int,
    is_historical_forecast: bool,
):
    """Raises an error if the start index (position) is not within the series."""
    if start_idx < len(series):
        return

    if start_format == "position" or (
        not isinstance(start, pd.Timestamp) and series._has_datetime_index
    ):
        start_format_msg = f"position `{start}` corresponding to time "
        if isinstance(start, float):
            # fraction of series
            start = series.get_index_at_point(start)
        elif start >= 0:
            # start >= 0 is relative to the start
            start = series.start_time() + start * series.freq
        else:
            # start < 0 is relative to the end
            start = series.end_time() + (start + 1) * series.freq
    else:
        start_format_msg = "time "
    ref_msg = "" if not is_historical_forecast else "historical forecastable "
    start_new = series_start + start_idx * series.freq
    raise_log(
        ValueError(
            f"`start` {start_format_msg}`{start}` is smaller than the first {ref_msg}time index "
            f"`{ref_start}` for series at index: {series_idx}, and could not find a valid start "
            f"point within the {ref_msg}time index that lies a round-multiple of `stride={stride}` "
            f"ahead of `start` (first inferred start is `{start_new}`, but last {ref_msg}time index "
            f"is `{ref_end}`."
        ),
        logger=logger,
    )


def _get_historical_forecasts_setup(
    model,
    series: TimeSeries,
    past_covariates: TimeSeries | None,
    future_covariates: TimeSeries | None,
    series_idx: int,
    forecast_horizon: int,
    start: pd.Timestamp | int | float,
    start_format: Literal["value", "position"],
    stride: int,
    overlap_end: bool,
    retrain: bool | int | Callable[..., bool],
    train_length: int | None,
    val_length: int,
    show_warnings: bool,
) -> tuple[
    tuple[int, int] | tuple[pd.Timestamp, pd.Timestamp] | None,
    TimeSeries,
    int | None,
    int,
]:
    # get the first and last historical forecast start points for either (re)training or (zero shot) prediction
    # mode
    historical_forecasts_time_index = _get_maximum_historical_forecastable_time_index(
        model=model,
        series=series,
        forecast_horizon=forecast_horizon,
        overlap_end=overlap_end,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        is_training=bool(retrain),
    )

    if historical_forecasts_time_index is None:
        raise_log(
            ValueError(
                f"Cannot build any dataset {'to train the model' if retrain else 'for prediction'} "
                f"with the provided `series` and `*_covariates` at series index: {series_idx}. "
                f"The minimum {'training' if retrain else 'prediction'} input time index requirements "
                f"were not met. Please check the time index of `series` and `*_covariates`."
            ),
            logger,
        )

    if retrain:
        # trainable time indexes (considering lags and available covariates)
        # We need the first value timestamp to be used in order to properly shift the series
        # Look at both past and future, since the target lags must be taken in consideration
        min_timestamp_series = (
            historical_forecasts_time_index[0]
            - model.min_train_series_length * series.freq
        )
    else:
        # predictable time indexes (assuming model is already trained)
        # we are only predicting: start of the series does not have to change
        min_timestamp_series = series.start_time()

    # based on `retrain`, historical_forecasts_time_index is based either on train or predict
    (
        historical_forecasts_time_index,
        train_length,
        val_length,
    ) = _adjust_historical_forecasts_time_index_training(
        model=model,
        historical_forecasts_time_index=historical_forecasts_time_index,
        series=series,
        series_idx=series_idx,
        retrain=retrain,
        train_length=train_length,
        val_length=val_length,
        show_warnings=show_warnings,
    )

    # based on `forecast_horizon` and `overlap_end`, historical_forecasts_time_index is shortened
    historical_forecasts_time_index = _adjust_historical_forecasts_time_index(
        series=series,
        series_idx=series_idx,
        historical_forecasts_time_index=historical_forecasts_time_index,
        start=start,
        start_format=start_format,
        stride=stride,
        show_warnings=show_warnings,
    )

    # adjust the start of the series depending on whether we train (at some point), or predict only
    # must be performed after the operation on historical_forecasts_time_index
    if min_timestamp_series > series.start_time():
        series = series.drop_before(min_timestamp_series, keep_point=True)

    return historical_forecasts_time_index, series, train_length, val_length


def _get_maximum_historical_forecastable_time_index(
    model,
    series: TimeSeries,
    forecast_horizon: int,
    overlap_end: bool,
    past_covariates: TimeSeries | None = None,
    future_covariates: TimeSeries | None = None,
    is_training: bool | None = False,
) -> ExtendedTimeIndex | None:
    """Computes the maximum historical forecastable time index for training or prediction mode.

    Only accounts for `is_training`, `forecast_horizon`, `overlap_end`.

    Returns the largest time_index representing the subset of each timestamps for which historical forecasts can be
    made, given the model's properties, the training series
    and the covariates.
        - If ``None`` is returned, there is no point where a forecast can be made.

        - If ``is_training=False``, it returns the time_index subset of predictable timestamps.

        - If ``is_training=True``, it returns the time_index subset of trainable timestamps. A trainable
        timestamp is a timestamp that has a training sample of length at least ``self.training_sample_length``
            preceding it.

    Additionally, it accounts for auto-regression (forecast_horizon > model.output_chunk_length , and overlap_end.
        - In case of auto-regression, we have to step back the last possible predictable/trainable time step if the
          covariates are too short
        - In case overlap_end=False, the latest possible predictable/trainable time step is shifted back if a
          prediction starting from that point would go beyond the end of `series`.


    Parameters
    ----------
    series
        A target series.
    forecast_horizon
        The forecast horizon for the predictions.
    overlap_end
        Whether the returned forecasts can go beyond the series' end or not.
    past_covariates
        Optionally, a past covariates.
    future_covariates
        Optionally, a future covariates.
    is_training
        Whether the returned time_index should be taking into account the training.
    Returns
    -------
    pd.DatetimeIndex | pd.RangeIndex | tuple[int, int] | tuple[pd.Timestamp, pd.Timestamp] | None
        The longest time_index that can be used for historical forecasting, either as a range or a tuple.

    Examples
    --------
    >>> model = LinearRegressionModel(lags=3, output_chunk_length=2)
    >>> model.fit(train_series)
    >>> series = TimeSeries.from_times_and_values(pd.date_range('2000-01-01', '2000-01-10'), np.arange(10))
    >>> model._get_maximum_historical_forecastable_time_index(series=series, is_training=False, forecast_horizon=1)
    DatetimeIndex(
            ['2000-01-04', '2000-01-05', '2000-01-06', '2000-01-07', '2000-01-08', '2000-01-09', '2000-01-10'],
            dtype='datetime64[ns]', freq='D'
    )
    >>> model._get_maximum_historical_forecastable_time_index(series=series, is_training=True)
    DatetimeIndex(['2000-01-06', '2000-01-08', '2000-01-09', '2000-01-10'], dtype='datetime64[ns]', freq='D')
    >>> model = NBEATSModel(input_chunk_length=3, output_chunk_length=3)
    >>> model.fit(train_series, train_past_covariates)
    >>> series = TimeSeries.from_times_and_values(pd.date_range('2000-10-01', '2000-10-09'), np.arange(8))
    >>> past_covariates = TimeSeries.from_times_and_values(
    >>>     pd.date_range('2000-10-03', '2000-10-20'),
    >>>     np.arange(18)
    >>> )
    >>> model._get_maximum_historical_forecastable_time_index(
    >>>     series=series,
    >>>     past_covariates=past_covariates,
    >>>     is_training=False,
    >>>     forecast_horizon=1,
    >>> )
    DatetimeIndex(['2000-10-06', '2000-10-07', '2000-10-08', '2000-10-09'], dtype='datetime64[ns]', freq='D')
    >>>  # Only one point is trainable; it corresponds to the first point after we reach a common subset of
    >>> # timestamps of training_sample_length length.
    >>> model._get_maximum_historical_forecastable_time_index(
    >>>     series=series,
    >>>     past_covariates=past_covariates,
    >>>     is_training=True,
    >>> )
    DatetimeIndex(['2000-10-09'], dtype='datetime64[ns]', freq='D')
    """

    (
        min_target_lag,
        max_target_lag,
        min_past_cov_lag,
        max_past_cov_lag,
        min_future_cov_lag,
        max_future_cov_lag,
        output_chunk_shift,
    ) = model.extreme_lags

    # max_target_lag < 0 are local models which can predict for n (horizon) -> infinity (no auto-regression)
    is_autoregression = (
        max_target_lag >= 0
        and forecast_horizon > max_target_lag - output_chunk_shift + 1
    )

    if min_target_lag is None:
        min_target_lag = 0

    # if SKLearnModel is not multi_models, prediction steps < output_chunk_length must look further into the past
    is_single_sklearn_model = getattr(model, "multi_models", None) is False
    if is_single_sklearn_model:
        extra_lookback = model.output_chunk_length - 1
    else:
        extra_lookback = 0

    # longest possible time index for target
    if is_training:
        start = (
            series.start_time() + (max_target_lag - min_target_lag + 1) * series.freq
        )
    else:
        start = series.start_time() + (extra_lookback - min_target_lag) * series.freq
    end = series.end_time() + 1 * series.freq

    intersect_ = (start, end)

    # longest possible time index for past covariates
    if (min_past_cov_lag is not None) and (past_covariates is not None):
        if is_training:
            start_pc = (
                past_covariates.start_time()
                + (max_target_lag - min_past_cov_lag + 1) * past_covariates.freq
            )
        else:
            start_pc = (
                past_covariates.start_time()
                + (extra_lookback - min_past_cov_lag) * past_covariates.freq
            )

        shift_pc_end = max_past_cov_lag
        if is_autoregression:
            # we step back in case of auto-regression
            shift_pc_end += forecast_horizon - (max_target_lag - output_chunk_shift + 1)
        end_pc = past_covariates.end_time() - shift_pc_end * past_covariates.freq

        intersect_ = (
            max([intersect_[0], start_pc]),
            min([intersect_[1], end_pc]),
        )

    # longest possible time index for future covariates
    if (min_future_cov_lag is not None) and (future_covariates is not None):
        if is_training:
            start_fc = (
                future_covariates.start_time()
                + (max_target_lag - min_future_cov_lag + 1) * future_covariates.freq
            )
        else:
            start_fc = (
                future_covariates.start_time()
                + (extra_lookback - min_future_cov_lag) * future_covariates.freq
            )

        shift_fc_end = max_future_cov_lag
        if is_autoregression:
            # we step back in case of auto-regression
            shift_fc_end += forecast_horizon - (max_target_lag - output_chunk_shift + 1)
        elif max_target_lag < 0:
            # local models have no fixed output window but still need future
            # covariates for the full forecast horizon
            shift_fc_end += forecast_horizon - 1
        end_fc = future_covariates.end_time() - shift_fc_end * future_covariates.freq

        intersect_ = (
            max([intersect_[0], start_fc]),
            min([intersect_[1], end_fc]),
        )

    # overlap_end = False -> predictions must not go beyond end of target series
    if (
        not overlap_end
        and intersect_[1] + (forecast_horizon + output_chunk_shift - 1) * series.freq
        > series.end_time()
    ):
        intersect_ = (
            intersect_[0],
            end - (forecast_horizon + output_chunk_shift) * series.freq,
        )

    # more than one training sample is required; start later
    if is_training and model.min_train_samples > 1:
        intersect_ = (
            intersect_[0] + (model.min_train_samples - 1) * series.freq,
            intersect_[1],
        )

    # end comes before the start
    if intersect_[1] < intersect_[0]:
        return None

    return intersect_


def _adjust_historical_forecasts_time_index(
    series: TimeSeries,
    series_idx: int,
    historical_forecasts_time_index: ExtendedTimeIndex,
    start: pd.Timestamp | float | int | None,
    start_format: Literal["position", "value"],
    stride: int,
    show_warnings: bool,
) -> ExtendedTimeIndex:
    """
    Shrink the beginning and end of the historical forecasts time index based on the value of `start`.
    """
    # retrieve actual start
    # when applicable, shift the start of the forecastable index based on `start`
    if start is not None:
        # find valid start position relative to the hfc start time, otherwise raise an error
        start_idx, start_idx_orig = _get_start_index(
            series=series,
            series_idx=series_idx,
            start=start,
            start_format=start_format,
            stride=stride,
            historical_forecasts_time_index=historical_forecasts_time_index,
        )
        start_time = series._time_index[start_idx]

        if start_idx != start_idx_orig and show_warnings:
            if start_idx_orig >= 0:
                start_time_orig = series._time_index[start_idx_orig]
            else:
                start_time_orig = series.start_time() + start_idx_orig * series.freq

            if start_format == "position" or (
                not isinstance(start, pd.Timestamp) and series._has_datetime_index
            ):
                start_value_msg = (
                    f"position `{start}` corresponding to time `{start_time_orig}`"
                )
            else:
                start_value_msg = f"time `{start_time_orig}`"
            logger.warning(
                f"`start` {start_value_msg} is before the first predictable/trainable historical "
                f"forecasting point for series at index: {series_idx}. Using the first historical forecasting "
                f"point `{start_time}` that lies a round-multiple of `stride={stride}` "
                f"ahead of `start`. To hide these warnings, set `show_warnings=False`."
            )
        historical_forecasts_time_index = (
            max(historical_forecasts_time_index[0], start_time),
            historical_forecasts_time_index[1],
        )
    return historical_forecasts_time_index


def _adjust_historical_forecasts_time_index_training(
    model,
    historical_forecasts_time_index: ExtendedTimeIndex,
    series: TimeSeries,
    series_idx: int,
    retrain: bool | int | Callable[..., bool],
    train_length: int | None,
    val_length: int,
    show_warnings: bool,
) -> tuple[ExtendedTimeIndex, int | None, int]:
    """
    Shrink the beginning of the historical forecasts time index based on the value of `retrain`, `train_length`
    and `val_length`.
    """
    # if not retraining and model is already fitted, ignore train_length and val_length
    effective_train_length = None
    effective_val_length = 0

    if not (retrain or (not model._fit_called)):
        return (
            historical_forecasts_time_index,
            effective_train_length,
            effective_val_length,
        )

    # adjust start time based on train_length
    warn_train_length = False
    start_time = historical_forecasts_time_index[0]
    if train_length is not None:
        # hfc start might already be shifted from target-only start due to shorter covariates;
        # we want `train_length` to start from the first target step that is used for training
        start_shifted = n_steps_between(
            end=historical_forecasts_time_index[0],
            start=series.start_time() + model.min_train_series_length * series.freq,
            freq=series.freq,
        )
        train_length_adjusted = train_length + start_shifted
        if train_length_adjusted < len(series):
            train_length_start = series._time_index[train_length_adjusted]
        else:
            train_length_start = (
                series.start_time() + train_length_adjusted * series.freq
            )

        if train_length_start > historical_forecasts_time_index[-1]:
            # train_length extends beyond available data
            warn_train_length = True
        else:
            # train_length is valid
            effective_train_length = train_length
            if train_length_start > historical_forecasts_time_index[0]:
                start_time = train_length_start

    historical_forecasts_time_index = (start_time, historical_forecasts_time_index[1])

    # adjust start time based on val_length
    warn_val_length = False
    start_time = historical_forecasts_time_index[0]
    if val_length:
        # adjust for val_length
        val_length_start = historical_forecasts_time_index[0] + val_length * series.freq
        if val_length_start > historical_forecasts_time_index[-1]:
            # val_length extends beyond available data
            warn_val_length = True
        else:
            # val_length is valid
            effective_val_length = val_length
            start_time = val_length_start

            if not model.supports_transferable_series_prediction:
                # if the model cannot be trained on partial history, ignore val_length but still
                if show_warnings:
                    logger.warning(
                        "`val_length` is ignored (no validation set will be created) since "
                        "the model must be trained on the entire series history ending just "
                        "before the prediction start time. To hide these warnings, set "
                        "`show_warnings=False`."
                    )
                effective_val_length = 0

    historical_forecasts_time_index = (start_time, historical_forecasts_time_index[1])

    if warn_train_length and show_warnings:
        logger.warning(
            f"`train_length` is too large for the historical forecasts of the series at index: {series_idx}. "
            f"Ignoring `train_length` and using default behavior where all available time steps up "
            f"until the end of the expanding training set. To hide these warnings, set `show_warnings=False`."
        )
    if warn_val_length and show_warnings:
        logger.warning(
            f"`val_length` is too large for the historical forecasts of the series at index: {series_idx}. "
            f"Ignoring `val_length` and will not pass an evaluation set to fit the model. To hide these "
            f"warnings, set `show_warnings=False`."
        )

    return historical_forecasts_time_index, effective_train_length, effective_val_length


def _get_historical_forecast_boundaries(
    model,
    series: TimeSeries,
    series_idx: int,
    past_covariates: TimeSeries | None,
    future_covariates: TimeSeries | None,
    start: pd.Timestamp | float | int | None,
    start_format: Literal["position", "value"],
    forecast_horizon: int,
    overlap_end: bool,
    stride: int,
    freq: pd.DateOffset,
    show_warnings: bool = True,
) -> tuple[Any, ...]:
    """
    Based on the boundaries of the forecastable time index, generates the boundaries of each covariates using the lags.

    For TimeSeries with a RangeIndex, the boundaries are converted to positional indexes to slice the array
    appropriately when start > 0.

    When applicable, move the start boundaries to the value provided by the user.
    """
    # obtain forecastable indexes boundaries, as values from the time index
    historical_forecasts_time_index, _, _, _ = _get_historical_forecasts_setup(
        model=model,
        series=series,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        series_idx=series_idx,
        forecast_horizon=forecast_horizon,
        start=start,
        start_format=start_format,
        stride=stride,
        overlap_end=overlap_end,
        retrain=False,
        train_length=None,
        val_length=0,
        show_warnings=show_warnings,
    )

    # re-adjust the slicing indexes to account for the lags
    (
        min_target_lag,
        max_target_lag,
        min_past_cov_lag,
        max_past_cov_lag,
        min_future_cov_lag,
        max_future_cov_lag,
        output_chunk_shift,
    ) = model.extreme_lags

    # SKLearn models with `multi_models=False` require additional lookback
    if not getattr(model, "multi_models", True) and model.output_chunk_length > 1:
        shift_start = model.output_chunk_length - 1
    else:
        shift_start = 0

    # check for auto-regression, to extract additional covariates;
    # max_target_lag < 0 are local models which can predict for n (horizon) -> infinity (no auto-regression)
    if (
        max_target_lag >= 0
        and forecast_horizon > max_target_lag - output_chunk_shift + 1
    ):
        auto_reg_steps = max(
            forecast_horizon - (max_target_lag - output_chunk_shift + 1), 0
        )
    else:
        auto_reg_steps = 0

    # target lags are < 0
    hist_fct_tgt_start, hist_fct_tgt_end = historical_forecasts_time_index
    if min_target_lag is not None:
        hist_fct_tgt_start += (min_target_lag - shift_start) * freq

    # target lag has a gap between the max lag and the present;
    if hasattr(model, "lags") and model.lags.get("target"):
        # for SKLearnModel we use the 'lags' and ignore component lags since we are only
        # interested in the maximum lags
        hist_fct_tgt_end += 1 * freq * model.lags.get("target")[-1]
    else:
        hist_fct_tgt_end -= 1 * freq

    # past covariate lags are < 0
    hist_fct_pc_start, hist_fct_pc_end = historical_forecasts_time_index
    if min_past_cov_lag is not None:
        hist_fct_pc_start += (min_past_cov_lag - shift_start) * freq
    if max_past_cov_lag is not None:
        hist_fct_pc_end += (max_past_cov_lag + auto_reg_steps) * freq

    # future lags can be anything
    hist_fct_fc_start, hist_fct_fc_end = historical_forecasts_time_index
    if min_future_cov_lag is not None:
        hist_fct_fc_start += (min_future_cov_lag - shift_start) * freq
    if max_future_cov_lag is not None:
        hist_fct_fc_end += (max_future_cov_lag + auto_reg_steps) * freq

    # convert actual integer index values (points) to positional index, make end bound inclusive
    if series.has_range_index:
        hist_fct_tgt_start = series.get_index_at_point(hist_fct_tgt_start)
        hist_fct_tgt_end = series.get_index_at_point(hist_fct_tgt_end) + 1
        if past_covariates is not None:
            hist_fct_pc_start = past_covariates.get_index_at_point(hist_fct_pc_start)
            hist_fct_pc_end = past_covariates.get_index_at_point(hist_fct_pc_end) + 1
        else:
            hist_fct_pc_start, hist_fct_pc_end = None, None
        if future_covariates is not None:
            hist_fct_fc_start = future_covariates.get_index_at_point(hist_fct_fc_start)
            hist_fct_fc_end = future_covariates.get_index_at_point(hist_fct_fc_end) + 1
        else:
            hist_fct_fc_start, hist_fct_fc_end = None, None

    return (
        historical_forecasts_time_index[0],
        historical_forecasts_time_index[1],
        hist_fct_tgt_start,
        hist_fct_tgt_end,
        hist_fct_pc_start,
        hist_fct_pc_end,
        hist_fct_fc_start,
        hist_fct_fc_end,
    )


def _check_optimizable_historical_forecasts_global_models(
    retrain: bool | int | Callable[..., bool],
) -> bool:
    """
    Historical forecast can be optimized only if `retrain=False`.
    """
    return (retrain is False) or (retrain == 0)


def _process_historical_forecast_input(
    model,
    series: Sequence[TimeSeries],
    past_covariates: Sequence[TimeSeries] | None = None,
    future_covariates: Sequence[TimeSeries] | None = None,
    forecast_horizon: int = 1,
) -> Sequence[TimeSeries] | Sequence[TimeSeries] | None | Sequence[TimeSeries] | None:
    if not model._fit_called:
        raise_log(
            ValueError("Model has not been fit yet."),
            logger,
        )

    # manage covariates, usually handled by SKLearnModel.predict()
    if past_covariates is None and model.past_covariate_series is not None:
        past_covariates = [model.past_covariate_series] * len(series)
    if future_covariates is None and model.future_covariate_series is not None:
        future_covariates = [model.future_covariate_series] * len(series)

    if model.uses_static_covariates:
        model._verify_static_covariates(series[0].static_covariates)

    if model.encoders.encoding_available:
        past_covariates, future_covariates = model.generate_fit_predict_encodings(
            n=forecast_horizon,
            series=series,
            past_covariates=past_covariates,
            future_covariates=future_covariates,
        )
    return series, past_covariates, future_covariates


def _process_predict_start_points_bounds(
    series: Sequence[TimeSeries], bounds: ArrayLike, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Processes the historical forecastable time index bounds (earliest, and latest possible prediction
    start points).

    Parameters
    ----------
    bounds
        An array of shape (n series, 2), with the left and right prediction start point bounds per series.
    stride
        The number of time steps between two consecutive predictions.

    Returns
    -------
    (np.ndarray, np.ndarray)
        The adjusted bounds: the right bounds are adjusted to be a multiple of 'stride' ahead of the left bounds.
        The number of resulting predicted series per input series respecting stride and bounds.
    """
    bounds = bounds if isinstance(bounds, np.ndarray) else np.array(bounds)
    if not bounds.shape == (len(series), 2):
        raise_log(
            ValueError(
                "`bounds` must be an array like with shape `(n target series, 2)`, "
                "with the start and end bounds of each series"
            ),
            logger=logger,
        )
    # we might have some steps that are too long considering stride
    steps_too_long = (bounds[:, 1] - bounds[:, 0]) % stride
    bounds[:, 1] -= steps_too_long
    cum_lengths = np.cumsum(np.diff(bounds) // stride + 1)
    return bounds, cum_lengths


def _convert_data_transformers(
    data_transformers: dict[str, BaseDataTransformer | Pipeline] | None,
    copy: bool,
) -> dict[str, Pipeline]:
    if data_transformers is None:
        return dict()
    else:
        return {
            key_: val_
            if isinstance(val_, Pipeline)
            else Pipeline(transformers=[val_], copy=copy)
            for key_, val_ in data_transformers.items()
        }


def _apply_data_transformers(
    series: Sequence[TimeSeries],
    pred_series: Sequence[TimeSeries] | None,
    past_covariates: Sequence[TimeSeries] | None,
    future_covariates: Sequence[TimeSeries] | None,
    data_transformers: dict[str, Pipeline],
    max_future_cov_lag: int,
    fit_transformers: bool,
) -> tuple[
    Sequence[TimeSeries],
    Sequence[TimeSeries] | None,
    Sequence[TimeSeries] | None,
    Sequence[TimeSeries] | None,
]:
    """Transform each series using the corresponding Pipeline.

    If the Pipeline is fittable and `fit_transformers=True`, the series are sliced to correspond to the information
    available at model training time.

    If the sequences contain more than one series, the series are expected to have the same time index (e.g. when
    running global historical forecasts with `apply_globally=True`). With this, we can avoid any look-ahead bias.
    """
    transformed_ts = []

    series_0 = get_single_series(series)
    freq = series_0.freq
    series_end = series_0.end_time()
    for ts_type, apply_fit, ts in zip(
        ["series", "series", "past_covariates", "future_covariates"],
        [True, False, True, True],
        [
            series,
            pred_series,
            past_covariates,
            future_covariates,
        ],  # mind the order, `pred_series` after `series`
    ):
        if ts is None or data_transformers.get(ts_type) is None:
            transformed_ts.append(ts)
        else:
            if fit_transformers and data_transformers[ts_type].fittable:
                # must slice the ts to distinguish accessible information from future information
                if ts_type == "past_covariates":
                    # information is known until the end of the target series
                    tmp_ts = [ts_.drop_after(series_end, keep_point=True) for ts_ in ts]
                elif ts_type == "future_covariates":
                    # information is known until `max_future_cov_lag` steps after the end of the target series
                    tmp_ts = [
                        ts_.drop_after(
                            series_end + max(0, max_future_cov_lag + 1) * freq,
                            keep_point=True,
                        )
                        for ts_ in ts
                    ]
                else:  # "series" and "pred_series"
                    # nothing to do, the target series is already sliced appropriately
                    tmp_ts = ts

                if apply_fit:
                    data_transformers[ts_type].fit(tmp_ts)
            # transforming the series
            transformed_ts.append(data_transformers[ts_type].transform(ts))
    return tuple(transformed_ts)


def _apply_inverse_data_transformers(
    series: TimeSeriesLike,
    forecasts: TimeSeries | list[TimeSeries] | list[list[TimeSeries]],
    data_transformers: dict[str, Pipeline],
    series_idx: int | None = None,
) -> TimeSeries | list[TimeSeries] | list[list[TimeSeries]]:
    """
    Apply the inverse transform to the forecasts when defined.

    `series_idx` is used to retrieve the appropriate transformer when the data transformer was
    fitted with several series and global_fit=False.
    """
    if "series" in data_transformers and data_transformers["series"].invertible:
        called_with_single_series = get_series_seq_type(series) == SeriesType.SINGLE
        if called_with_single_series:
            forecasts = [forecasts]
        forecasts = data_transformers["series"].inverse_transform(
            forecasts, series_idx=series_idx
        )
        return forecasts[0] if called_with_single_series else forecasts
    else:
        return forecasts


def _slice_intersect_series(
    series: Sequence[TimeSeries],
    past_covariates: Sequence[TimeSeries] | None,
    future_covariates: Sequence[TimeSeries] | None,
    sample_weight: str | Sequence[TimeSeries] | None,
) -> tuple[
    Sequence[TimeSeries],
    Sequence[TimeSeries] | None,
    Sequence[TimeSeries] | None,
    str | Sequence[TimeSeries] | None,
]:
    """Computes the slice intersection of all series sequences.

    Raises an error if the intersection is empty for any of the sequences.
    """
    series = slice_intersect(series)
    past_covariates = (
        slice_intersect(past_covariates) if past_covariates is not None else None
    )
    future_covariates = (
        slice_intersect(future_covariates) if future_covariates is not None else None
    )
    if not isinstance(sample_weight, str):
        sample_weight = (
            slice_intersect(sample_weight) if sample_weight is not None else None
        )

    for s_, name in zip(
        [series, past_covariates, future_covariates, sample_weight],
        ["series", "past_covariates", "future_covariates", "sample_weight"],
    ):
        if s_ is not None and not isinstance(s_, str) and len(s_[0]) == 0:
            raise_log(
                ValueError(
                    f"The slice intersection of the `{name}` is empty. "
                    f"Cannot apply historical forecasts globally."
                ),
                logger=logger,
            )
    return series, past_covariates, future_covariates, sample_weight


def _pack_series_in_list(
    series: T, past_covariates: T, future_covariates: T, sample_weight: T
) -> tuple[
    T | list[T],
    T | list[T],
    T | list[T],
    T | list[T],
]:
    """Packs each provided input into a list (or str in case of sample weight)."""
    series = [series]
    past_covariates = [past_covariates] if past_covariates else None
    future_covariates = [future_covariates] if future_covariates else None
    if isinstance(sample_weight, str):
        sample_weight = sample_weight
    else:
        sample_weight = [sample_weight] if sample_weight else None
    return series, past_covariates, future_covariates, sample_weight


def _process_historical_forecast_for_backtest(
    series: TimeSeriesLike,
    historical_forecasts: TimeSeries
    | Sequence[TimeSeries]
    | Sequence[Sequence[TimeSeries]],
    last_points_only: bool,
):
    """Checks that the `historical_forecasts` have the correct format based on the input `series` and
    `last_points_only`. If all checks have passed, it converts `series` and `historical_forecasts` format into a
    multiple series case with `last_points_only=False`.
    """
    # remember input series type
    series_seq_type = get_series_seq_type(series)
    series = series2seq(series)

    # check that `historical_forecasts` have correct type
    expected_seq_type = None
    forecast_seq_type = get_series_seq_type(historical_forecasts)
    if last_points_only and not series_seq_type == forecast_seq_type:
        # lpo=True -> fc sequence type must be the same
        expected_seq_type = series_seq_type
    elif not last_points_only and forecast_seq_type != series_seq_type + 1:
        # lpo=False -> fc sequence type must be one order higher
        expected_seq_type = series_seq_type + 1

    if expected_seq_type is not None:
        raise_log(
            ValueError(
                f"Expected `historical_forecasts` of type {expected_seq_type} "
                f"with `last_points_only={last_points_only}` and `series` of type "
                f"{series_seq_type}. However, received `historical_forecasts` of type "
                f"{forecast_seq_type}. Make sure to pass the same `last_points_only` "
                f"value that was used to generate the historical forecasts."
            ),
            logger=logger,
        )

    # we must wrap each fc in a list if `last_points_only=True`
    nested = last_points_only and forecast_seq_type == SeriesType.SEQ
    historical_forecasts = series2seq(
        historical_forecasts, seq_type_out=SeriesType.SEQ_SEQ, nested=nested
    )

    # check that the number of series-specific forecasts corresponds to the
    # number of series in `series`
    if len(series) != len(historical_forecasts):
        error_msg = (
            f"Mismatch between the number of series-specific `historical_forecasts` "
            f"(n={len(historical_forecasts)}) and the number of  `TimeSeries` in `series` "
            f"(n={len(series)}). For `last_points_only={last_points_only}`, expected "
        )
        expected_seq_type = series_seq_type if last_points_only else series_seq_type + 1
        if expected_seq_type == SeriesType.SINGLE:
            error_msg += f"a single `historical_forecasts` of type {expected_seq_type}."
        else:
            error_msg += f"`historical_forecasts` of type {expected_seq_type} with length n={len(series)}."
        raise_log(
            ValueError(error_msg),
            logger=logger,
        )
    return series, historical_forecasts


def _extend_series_for_overlap_end(
    series: Sequence[TimeSeries],
    historical_forecasts: Sequence[Sequence[TimeSeries]],
):
    """Extends each target `series` to the end of the last historical forecast for that series.
    Fills the values all missing dates with `np.nan`.

    Assumes the input meets the multiple `series` case with `last_points_only=False` (e.g. the output of
    `darts.utils.historical_forecasts.utils_process_historical_forecast_for_backtest()`).
    """
    series_extended = []
    append_vals = [np.nan] * series[0].n_components
    for series_, hfcs_ in zip(series, historical_forecasts):
        # find number of missing target time steps based on the last forecast
        missing_steps = n_steps_between(
            hfcs_[-1].end_time(), series[0].end_time(), freq=series[0].freq
        )
        # extend the target if it is too short
        if missing_steps > 0:
            series_extended.append(
                series_.append_values(np.array([append_vals] * missing_steps))
            )
        else:
            series_extended.append(series_)
    return series_extended
