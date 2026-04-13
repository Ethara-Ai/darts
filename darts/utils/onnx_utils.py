"""
ONNX Utils
----------
"""

import numpy as np

from darts import TimeSeries


def prepare_onnx_inputs(
    model,
    series: TimeSeries,
    past_covariates: TimeSeries | None = None,
    future_covariates: TimeSeries | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Helper function to slice and concatenate the input features.

    In order to remove the dependency on the `model` argument, it can be decomposed into
    the following arguments (and simplified depending on the characteristics of the model used):

    - model_icl
    - model_ocl
    - model_uses_past_covs
    - model_uses_future_covs
    - model_uses_static_covs
    """
    pass
