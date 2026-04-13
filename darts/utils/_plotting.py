"""
Plotting utilities for TimeSeries visualization using matplotlib and plotly.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import matplotlib.axes
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from darts.logging import get_logger, raise_log

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from darts import TimeSeries

logger = get_logger(__name__)


def _prepare_plot_params(
    series: TimeSeries,
    central_quantile: float | str,
    low_quantile: float | None,
    high_quantile: float | None,
    label: str | Sequence[str],
    max_nr_components: int,
    color: Any,
    c: Any,
    alpha: float | None,
) -> dict:
    """Shared input validation and parameter preparation for plot() and plotly()."""
    pass


def _compute_central_series(
    comp_ts: TimeSeries,
    central_quantile: float | str,
) -> TimeSeries:
    """Compute the central TimeSeries for a component."""
    pass


def _compute_quantile_bounds(
    comp_ts: TimeSeries,
    low_quantile: float,
    high_quantile: float,
) -> tuple[TimeSeries, TimeSeries]:
    """Compute the low and high quantile TimeSeries for confidence intervals.

    Returns
    -------
    tuple[TimeSeries, TimeSeries]
        A tuple of (low_ts, high_ts) representing the confidence interval bounds.
    """
    pass


def plot(
    series: TimeSeries,
    new_plot: bool = False,
    central_quantile: float | str = 0.5,
    low_quantile: float | None = 0.05,
    high_quantile: float | None = 0.95,
    default_formatting: bool = True,
    title: str | None = None,
    label: str | Sequence[str] | None = "",
    max_nr_components: int = 10,
    ax: matplotlib.axes.Axes | None = None,
    alpha: float | None = None,
    color: str | tuple | Sequence[str, tuple] | None = None,
    c: str | tuple | Sequence[str, tuple] | None = None,
    *args,
    **kwargs,
) -> matplotlib.axes.Axes:
    """Plot a TimeSeries using Matplotlib.

    Parameters
    ----------
    series
        The TimeSeries to plot.
    new_plot
        Whether to spawn a new axis to plot on. See also parameter `ax`.
    central_quantile
        The quantile (between 0 and 1) to plot as a "central" value, if the series is stochastic (i.e., if
        it has multiple samples). This will be applied on each component separately (i.e., to display quantiles
        of the components' marginal distributions). For instance, setting `central_quantile=0.5` will plot the
        median of each component. `central_quantile` can also be set to 'mean'.
    low_quantile
        The quantile to use for the lower bound of the plotted confidence interval. Similar to `central_quantile`,
        this is applied to each component separately (i.e., displaying marginal distributions). No confidence
        interval is shown if `low_quantile` is None (default 0.05).
    high_quantile
        The quantile to use for the upper bound of the plotted confidence interval. Similar to `central_quantile`,
        this is applied to each component separately (i.e., displaying marginal distributions). No confidence
        interval is shown if `high_quantile` is None (default 0.95).
    default_formatting
        Whether to use the darts default scheme.
    title
        Optionally, a plot title.
    label
        Can either be a string or list of strings. If a string and the series only has a single component, it is
        used as the label for that component. If a string and the series has multiple components, it is used as
        a prefix for each component name. If a list of strings with length equal to the number of components in
        the series, the labels will be mapped to the components in order.
    max_nr_components
        The maximum number of components of a series to plot. -1 means all components will be plotted.
    ax
        Optionally, an axis to plot on. If `None`, and `new_plot=False`, will use the current axis. If
        `new_plot=True`, will create a new axis.
    alpha
        Optionally, set the line alpha for deterministic series, or the confidence interval alpha for
        probabilistic series.
    color
        Can either be a single color or list of colors. Any matplotlib color is accepted (string, hex string,
        RGB/RGBA tuple). If a single color and the series only has a single component, it is used as the color
        for that component. If a single color and the series has multiple components, it is used as the color
        for each component. If a list of colors with length equal to the number of components in the series, the
        colors will be mapped to the components in order.
    c
        An alias for `color`.
    args
        some positional arguments for the `plot()` method
    kwargs
        some keyword arguments for the `plot()` method

    Returns
    -------
    matplotlib.axes.Axes
        Either the passed `ax` axis, a newly created one if `new_plot=True`, or the existing one.
    """
    pass


def plotly(
    series: TimeSeries,
    fig: go.Figure | None = None,
    central_quantile: float | str = 0.5,
    low_quantile: float | None = 0.05,
    high_quantile: float | None = 0.95,
    title: str | None = None,
    label: str | Sequence[str] | None = "",
    max_nr_components: int = 10,
    alpha: float | None = None,
    color: str | Sequence[str] | None = None,
    c: str | Sequence[str] | None = None,
    downsample_threshold: int = 100_000,
    **kwargs,
) -> go.Figure:
    """Plot a TimeSeries using Plotly.

    Parameters
    ----------
    series
        The TimeSeries to plot.
    fig
        Optionally, a Plotly `go.Figure` object to plot on. If provided, the series will be added to this
        figure. If None, a new figure will be created.
    central_quantile
        The quantile (between 0 and 1) to plot as a "central" value, if the series is stochastic (i.e., if
        it has multiple samples). This will be applied on each component separately (i.e., to display quantiles
        of the components' marginal distributions). For instance, setting `central_quantile=0.5` will plot the
        median of each component. `central_quantile` can also be set to 'mean'.
    low_quantile
        The quantile to use for the lower bound of the plotted confidence interval. Similar to `central_quantile`,
        this is applied to each component separately (i.e., displaying marginal distributions). No confidence
        interval is shown if `low_quantile` is None (default 0.05).
    high_quantile
        The quantile to use for the upper bound of the plotted confidence interval. Similar to `central_quantile`,
        this is applied to each component separately (i.e., displaying marginal distributions). No confidence
        interval is shown if `high_quantile` is None (default 0.95).
    title
        Optionally, a plot title.
    label
        Can either be a string or list of strings. If a string and the series only has a single component, it is
        used as the label for that component. If a string and the series has multiple components, it is used as
        a prefix for each component name. If a list of strings with length equal to the number of components in
        the series, the labels will be mapped to the components in order.
    max_nr_components
        The maximum number of components of a series to plot. -1 means all components will be plotted.
    alpha
        Optionally, set the line alpha for deterministic series, or the confidence interval alpha for
        probabilistic series.
    color
        Set the line color(s). Can be a single color string (name or hex), or a sequence of
        strings (one per component). If a sequence, it must match the number of components.
        By default, colors are pulled from the active Plotly template.
    c
        An alias for `color`.
    downsample_threshold
        The maximum number of total data points (time steps * components * traces) to plot.
        If exceeded, the series will be automatically downsampled using a constant step
        size to avoid rendering crashes. Set to -1 to disable downsampling. Defaults to 100,000.
    **kwargs
        Additional keyword arguments to pass to `plotly.graph_objects.Scatter()` for trace customization
        (e.g., `line_dash`, `line_width`, `marker_symbol`, `opacity`, or `hovertemplate`).

    Returns
    -------
    plotly.graph_objects.Figure
        The Plotly figure object containing the plot. Call `.show()` on the returned figure to display it.
    """
    pass
