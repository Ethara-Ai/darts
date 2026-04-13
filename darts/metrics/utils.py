"""
Metric Utils
------------
"""

import inspect
from collections.abc import Callable, Sequence
from enum import Enum
from functools import wraps
from inspect import signature
from typing import Any

import numpy as np
import pandas as pd

from darts import TimeSeries
from darts.logging import get_logger, raise_log
from darts.utils.likelihood_models.base import (
    likelihood_component_names,
    quantile_names,
)
from darts.utils.ts_utils import SeriesType, get_series_seq_type, series2seq
from darts.utils.utils import (
    _build_tqdm_iterator,
    _parallel_apply,
    n_steps_between,
)

logger = get_logger(__name__)
TIME_AX = 0
COMP_AX = 1
SMPL_AX = 2

# (True / False Positive / Negative) indices in the confusion matrix
_TN_IDX = (slice(None), slice(None), 0, 0)
_FP_IDX = (slice(None), slice(None), 0, 1)
_FN_IDX = (slice(None), slice(None), 1, 0)
_TP_IDX = (slice(None), slice(None), 1, 1)

# parameter names
_PARAM_Q = "q"
_PARAM_Q_INTERVAL = "q_interval"
_PARAM_LABELS = "labels"
_PARAM_LABEL_REDUCTION = "label_reduction"
_PARAM_SERIES_REDUCTION = "series_reduction"
_PARAM_TIME_REDUCTION = "time_reduction"
_PARAM_COMPONENT_REDUCTION = "component_reduction"

# class probabilities suffix
PROBA_SUFFIX = "_p"


# class label reduction methods
class _LabelReduction(Enum):
    NONE = None
    MACRO = "macro"
    MICRO = "micro"
    WEIGHTED = "weighted"

    @classmethod
    def has_value(cls, value):
        pass


# Note: for new metrics added to this module to be able to leverage the two decorators, it is required both having
# the `actual_series` and `pred_series` parameters, and not having other ``Sequence`` as args (since these decorators
# don't "unpack" parameters different from `actual_series` and `pred_series`). In those cases, the new metric must take
# care of dealing with Sequence[TimeSeries] and multivariate TimeSeries on its own (See mase() implementation).
METRIC_OUTPUT_TYPE = float | list[float] | np.ndarray | list[np.ndarray]
METRIC_TYPE = Callable[
    ...,
    METRIC_OUTPUT_TYPE,
]


def interval_support(func) -> Callable[..., METRIC_OUTPUT_TYPE]:
    """
    This decorator adds support for quantile interval metrics with sanity checks, processing, and extraction of
    quantiles from the intervals.
    """
    pass


def classification_support(func) -> Callable[..., METRIC_OUTPUT_TYPE]:
    """
    This decorator adds support for classification metrics including sanity checks and handling of class
    probabilities and categorical samples.
    """
    pass


def multi_ts_support(func) -> Callable[..., METRIC_OUTPUT_TYPE]:
    """
    This decorator further adapts the metrics that took as input two (or three for scaled metrics with `insample`)
    univariate/multivariate ``TimeSeries`` instances, adding support for equally-sized sequences of ``TimeSeries``
    instances. The decorator computes the pairwise metric for ``TimeSeries`` with the same indices, and returns a float
    value that is computed as a function of all the pairwise metrics using a `series_reduction` subroutine passed as
    argument to the metric function.

    If a 'Sequence[TimeSeries]' is passed as input, this decorator provides also parallelisation of the metric
    evaluation regarding different ``TimeSeries`` (if the `n_jobs` parameter is not set 1).
    """
    pass


def multivariate_support(func) -> Callable[..., METRIC_OUTPUT_TYPE]:
    """
    This decorator transforms a metric function that takes as input two univariate TimeSeries instances
    into a function that takes two equally-sized multivariate TimeSeries instances, computes the pairwise univariate
    metrics for components with the same indices, and returns a float value that is computed as a function of all the
    univariate metrics using a `component_reduction` subroutine passed as argument to the metric function.
    """
    pass


def _regression_handling(actual_series, pred_series, params, kwargs):
    """Handles the regression metrics input parameters and checks."""
    pass


def _classification_handling(actual_series, pred_series):
    """Handles the classification metrics input parameters and checks."""
    pass


def _get_values(
    vals: np.ndarray,
    vals_components: pd.Index,
    actual_components: pd.Index,
    q: tuple[Sequence[float], pd.Index | None] | None = None,
    is_classification: bool = False,
) -> np.ndarray:
    """
    Returns a deterministic or probabilistic numpy array from the values of a time series of shape
    (times, components, samples / quantiles).
    To extract quantile (sample) values from quantile or stochastic `vals`, use `q`.

    Parameters
    ----------
    vals
        A numpy array with the values of a TimeSeries (actual values or predictions).
    vals_components
        The components of the `vals` TimeSeries.
    actual_components
        The components of the actual TimeSeries.
    q
        Optionally, for stochastic or quantile series/values, return deterministic quantile values.
        If not `None`, must a tuple with (quantile values,
        `None` if `pred_series` is stochastic else the quantile component names).
    """
    # classification metrics
    if is_classification:
        if vals.shape[SMPL_AX] != 1:  # sampled class labels
            vals = _get_highest_count_label(vals)
        elif vals.shape[COMP_AX] != len(actual_components):  # class label probabilities
            vals = _get_highest_probability_label(
                vals=vals,
                vals_components=vals_components,
                actual_components=actual_components,
            )
        return vals

    # return values as is (times, components, samples)
    if q is None:
        return vals

    q, q_names = q
    if vals.shape[SMPL_AX] == 1:  # deterministic (or quantile components) input
        if q_names is not None:
            # `q_names` are the component names of the predicted quantile parameters
            # we extract the relevant quantile components with shape (times, components * quantiles)
            vals = vals[:, vals_components.get_indexer(q_names)]
            # rearrange into (times, components, quantiles)
            vals = vals.reshape((len(vals), len(actual_components), -1))
        return vals

    # probabilistic input
    # compute multiple quantiles for all times and components; with shape: (quantiles, times, components)
    out = np.quantile(vals, q, axis=SMPL_AX)
    # rearrange into (times, components, quantiles)
    return out.transpose((1, 2, 0))


def _get_values_or_raise(
    actual_series: TimeSeries,
    pred_series: TimeSeries,
    intersect: bool,
    q: tuple[Sequence[float], pd.Index | None] | None = None,
    remove_nan_union: bool = False,
    is_insample: bool = False,
    is_classification: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the processed numpy values of two time series. Processing can be customized with arguments
    `intersect, q, remove_nan_union, is_classification`.

    Parameters
    ----------
    actual_series
        A deterministic ``TimeSeries`` instance. If `is_insample=False`, it is the `actual_series`.
        Otherwise, it is the `insample` series.
    pred_series
        A deterministic or stochastic ``TimeSeries`` instance (the predictions `pred_series`).
    intersect
        A boolean for whether to only consider the time intersection between `actual_series` and `pred_series`
    q
        Optionally, for predicted stochastic or quantile series, return deterministic quantile values.
        If not `None`, must a tuple with (quantile values,
        `None` if `pred_series` is stochastic else the quantile component names).
    remove_nan_union
        By setting `remove_non_union` to True, sets all values from `actual_series` and `pred_series` to `np.nan` at
        indices where any of the two series contain a NaN value. Only effective when `is_insample=False`.
    is_insample
        Whether `actual_series` corresponds to the `insample` series for scaled metrics.
    is_classification
        Whether the metric is a classification metric. If `True`, the values are processed as class labels.
        If `pred_series` contains class probabilities, it will extract the class label with the highest
        probability for each time step and component.
        If `pred_series` contains sampled class labels, it will extract the class label with the highest frequency.
        If `pred_series` is deterministic and has the same number of components as `actual_series`, it will return the
        class labels as is.

    Raises
    ------
    ValueError
        If `is_insample=False` and the two time series do not have at least a partially overlapping time index.
    """
    make_copy = False
    if not is_insample:
        # get the time intersection and values of the two series (corresponds to `actual_series` and `pred_series`
        if actual_series.has_same_time_as(pred_series) or not intersect:
            vals_actual_common = actual_series.all_values(copy=make_copy)
            vals_pred_common = pred_series.all_values(copy=make_copy)
        else:
            vals_actual_common = actual_series.slice_intersect_values(
                pred_series, copy=make_copy
            )
            vals_pred_common = pred_series.slice_intersect_values(
                actual_series, copy=make_copy
            )

        vals_b = _get_values(
            vals=vals_pred_common,
            vals_components=pred_series.components,
            actual_components=actual_series.components,
            q=q,
            is_classification=is_classification,
        )
    else:
        # for `insample` series we extract only values up until before start of `pred_series`
        # find how many steps `insample` overlaps into `pred_series`
        end = (
            n_steps_between(
                end=pred_series.start_time(),
                start=actual_series.end_time(),
                freq=actual_series.freq,
            )
            - 1
        )
        if end > 0 or abs(end) >= len(actual_series):
            raise_log(
                ValueError(
                    "The `insample` series must start before the `pred_series` and "
                    "extend at least until one time step before the start of `pred_series`."
                ),
                logger=logger,
            )
        end = end or None
        vals_actual_common = actual_series.all_values(copy=make_copy)[:end]
        vals_b = None
    vals_a = _get_values(
        vals=vals_actual_common,
        vals_components=actual_series.components,
        actual_components=actual_series.components,
        q=([0.5], None),
    )

    if not remove_nan_union or is_insample:
        return vals_a, vals_b

    isnan_mask = np.expand_dims(
        np.logical_or(np.isnan(vals_a), np.isnan(vals_b)).any(axis=SMPL_AX), axis=-1
    )
    isnan_mask_pred = np.repeat(isnan_mask, vals_b.shape[SMPL_AX], axis=SMPL_AX)
    return np.where(isnan_mask, np.nan, vals_a), np.where(
        isnan_mask_pred, np.nan, vals_b
    )


def _get_quantile_intervals(
    vals: np.ndarray,
    q: tuple[Sequence[float], Any],
    q_interval: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the lower and upper bound values from `vals` for all quantile intervals in `q_interval`.

    Parameters
    ----------
    vals
        A numpy array with predicted quantile values of shape (n times, n components, n quantiles).
    q
        A tuple with (quantile values, any).
    q_interval
        A numpy array with the lower and upper quantile interval bound of shape (n intervals, 2).
    """
    pass


def _mode(vals: np.ndarray) -> np.ndarray:
    """Computes the mode (value with the highest frequency) of a 1D numpy array.

    Parameters
    ----------
    arr
        A numpy array representing the predicted samples of a specific time step and component.
    """
    pass


def _get_highest_count_label(vals: np.ndarray) -> np.ndarray:
    """Computes the mode (value with the highest frequency) for all time steps and components.

    Parameters
    ----------
    vals
        A numpy array with predicted class label samples of shape (n times, n components, n samples).
    """
    return np.apply_along_axis(func1d=_mode, axis=SMPL_AX, arr=vals).reshape(
        vals.shape[:SMPL_AX] + (1,)
    )


def _get_highest_probability_label(
    vals: np.ndarray,
    vals_components: Sequence[str],
    actual_components: Sequence[str],
) -> np.ndarray:
    """Computes the class label with highest probability for all time steps and components.

    Parameters
    ----------
    vals
        A numpy array with predicted class label probabilities of shape (n times, n components * n class labels, 1).
    vals_components
        The class probability component names, which must follow the naming convention
        "<component_name: str>_p<label: int>".
    actual_components
        The components of the actual TimeSeries.
    """
    names_indices_label = []
    for idx, name in enumerate(vals_components):
        # format {component_name: unique str}_p{class label: int}
        name_split = name.split(PROBA_SUFFIX)
        c_name = PROBA_SUFFIX.join(name_split[:-1])
        label = name_split[-1]
        try:
            label = int(label)
        except Exception:
            raise_log(
                ValueError(
                    f"Could not parse class label from name: {name}. "
                    f"The component names must follow the naming convention: '<component_name: str>_p<label: int>'."
                ),
            )
        names_indices_label.append((c_name, idx, label))

    # get label with highest probability for each component and time step
    comp_labels = np.zeros((len(vals), len(actual_components), 1), dtype=vals.dtype)
    for comp_idx, component_name in enumerate(actual_components):
        labels, indices = [], []
        for name, param_idx, label in names_indices_label:
            if name == component_name:
                labels.append(label)
                indices.append(param_idx)

        comp_labels[:, comp_idx, :] = np.take(
            labels, np.apply_along_axis(np.argmax, COMP_AX, vals[:, indices])
        )
    return comp_labels


def _get_wrapped_metric(
    func: Callable[..., METRIC_OUTPUT_TYPE], n_wrappers: int = 2
) -> Callable[..., METRIC_OUTPUT_TYPE]:
    """Returns the inner metric function `func` which bypasses the decorators `multi_ts_support` and
    `multivariate_support`. It significantly decreases process time compared to calling `func` directly.
    Only use this to compute a pre-defined metric within the scope of another metric.
    """
    pass


def _get_reduction(
    kwargs, params, red_name, axis, sanity_check: bool = True
) -> Callable[..., np.ndarray] | None:
    """Returns the reduction function either from user kwargs or metric default.
    Optionally performs sanity checks for presence of `axis` parameter, and correct output type and
    reduced shape."""
    pass


def _get_error_scale(
    insample: TimeSeries,
    pred_series: TimeSeries,
    m: int,
    metric: str,
):
    """Computes the error scale based on a naive seasonal forecasts on `insample` values with seasonality `m`."""
    pass


def _safe_scaled_divide(
    errors: np.ndarray,
    scale: np.ndarray,
    zero_division: str = "warn",
) -> np.ndarray:
    """Divides ``errors`` by ``scale``, handling zero-scale entries gracefully.

    When ``zero_division`` is ``"warn"`` (default), the behavior depends on
    whether the *numerator* is also zero:

    * **Case 1** – scale ≈ 0, errors ≠ 0 (non-zero / zero): the scaled error
      is undefined, so the result is ``np.nan``.
    * **Case 2** – scale ≈ 0, errors ≈ 0 (zero / zero): the model is on par
      with the naive baseline, so the result is ``1.0``.

    .. note::
       Returning ``1.0`` for the 0/0 case assumes "model matches naive baseline"
       since we cannot distinguish whether the model trivially *is* the seasonal
       naive or made a non-trivial prediction that happens to match. For practical
       purposes ``1.0`` is the right default.

    Parameters
    ----------
    errors
        Numerator array of shape ``(t, c)`` or ``(c,)``.
    scale
        Denominator array of shape ``(c,)``.
    zero_division
        Controls behavior when ``scale`` is (near) zero.

        * ``"warn"`` (default) – applies the defaults described above
          (``np.nan`` for case 1, ``1.0`` for case 2) and emits a ``UserWarning``.
        * ``"raise"`` – raises a ``ValueError`` (the legacy behavior).

    Returns
    -------
    np.ndarray
        The result of ``errors / scale``, with zero-scale entries replaced.
    """
    pass


def _unique_labels(y_true: np.ndarray, y_pred: np.ndarray) -> list[np.ndarray]:
    """Returns unique labels for each component in the true and predicted labels."""
    pass


def _confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray | None = None,
    compute_multilabel: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Computes a confusion matrix using numpy for two np.arrays `y_true` and `y_pred`.

    Parameters
    ----------
    y_true
        The true labels.
    y_pred
        The predicted labels.
    labels
        The labels to consider for the confusion matrix. If `None`, will use unique labels from `y_true` and `y_pred`.
    compute_multilabel
        Whether to compute a multilabel confusion matrix. If `True`, will return a component- and label-specific
        confusion matrix.

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None]
        The confusion matrix and optionally the multilabel confusion matrix.
    """
    pass


def _compute_score(
    y_true,
    y_pred,
    score_func: Callable,
    label_reduction: _LabelReduction,
    labels: np.ndarray | None = None,
) -> np.ndarray:
    """Computes a score on the confusion matrix of two np.arrays `y_true` and `y_pred`.

    Parameters
    ----------
    y_true
        The true labels.
    y_pred
        The predicted labels.
    score_func
        The function to compute the score from the confusion matrix.
    label_reduction
        The label reduction method to apply. Can be one of `None`, `"micro"`, `"macro"`, or `"weighted"`.
    labels
        The labels to consider for the confusion matrix. If `None`, will use unique labels from `y_true` and `y_pred`.

    Returns
    -------
    np.ndarray
        The computed scores based on the confusion matrix.
    """
    pass


def _get_tolerance_levels(
    min_tolerance: float,
    max_tolerance: float,
    step: float,
):
    """Computes normalized tolerance levels."""
    pass
