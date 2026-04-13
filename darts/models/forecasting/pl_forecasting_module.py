"""
Base Lightning Module
---------------------

Contains abstract classes for deterministic and probabilistic PyTorch Lightning Modules
"""

import copy
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import wraps
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics

from darts.logging import get_logger, raise_if, raise_log
from darts.models.components.layer_norm_variants import RINorm
from darts.utils.data.torch_datasets.utils import (
    PLModuleInput,
    TorchBatch,
    TorchInferenceBatch,
    TorchTrainingBatch,
)
from darts.utils.likelihood_models.torch import TorchLikelihood
from darts.utils.torch import MonteCarloDropout

logger = get_logger(__name__)


def io_processor(forward):
    """Applies some input / output processing to PLForecastingModule.forward.

    Note that this wrapper must be added to each of PLForecastingModule's subclasses forward methods.
    Here is an example how to add the decorator:

    .. highlight:: python
    .. code-block:: python

        @io_processor
        def forward(self, *args, **kwargs)
            pass
    ..

    Current applications include:

    - Reversible Instance Normalization: normalizes batch input target features, and inverse transform the forward
      output back to the original scale. Activated with `use_reversible_instance_norm=True` at model creation.
    """
    pass


class PLForecastingModule(pl.LightningModule, ABC):
    @abstractmethod
    def __init__(
        self,
        input_chunk_length: int,
        output_chunk_length: int,
        output_chunk_shift: int = 0,
        train_sample_shape: tuple | None = None,
        loss_fn: nn.modules.loss._Loss = nn.MSELoss(),
        torch_metrics: torchmetrics.Metric
        | torchmetrics.MetricCollection
        | Sequence[torchmetrics.Metric | torchmetrics.MetricCollection]
        | dict[str, torchmetrics.Metric | torchmetrics.MetricCollection]
        | None = None,
        likelihood: TorchLikelihood | None = None,
        optimizer_cls: type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: dict | None = None,
        lr_scheduler_cls: torch.optim.lr_scheduler._LRScheduler | None = None,
        lr_scheduler_kwargs: dict | None = None,
        use_reversible_instance_norm: bool | dict = False,
    ) -> None:
        """
        PyTorch Lightning-based Forecasting Module.

        This class is meant to be inherited to create a new PyTorch Lightning-based forecasting module.
        When subclassing this class, please make sure to add the following methods with the given signatures:

        - :func:`PLForecastingModule.__init__()`
        - :func:`PLForecastingModule.forward()`
        - :func:`PLForecastingModule._process_input_batch()`
        - :func:`PLForecastingModule._produce_train_output()`
        - :func:`PLForecastingModule._get_batch_prediction()`

        In subclass `MyModel`'s :func:`__init__` function call ``super(MyModel, self).__init__(**kwargs)`` where
        ``kwargs`` are the parameters of :class:`PLForecastingModule`.

        Parameters
        ----------
        input_chunk_length
            Number of time steps in the past to take as a model input (per chunk). Applies to the target
            series, and past and/or future covariates (if the model supports it).
        output_chunk_length
            Number of time steps predicted at once (per chunk) by the internal model. Also, the number of future values
            from future covariates to use as a model input (if the model supports future covariates). It is not the same
            as forecast horizon `n` used in `predict()`, which is the desired number of prediction points generated
            using either a one-shot- or autoregressive forecast. Setting `n <= output_chunk_length` prevents
            auto-regression. This is useful when the covariates don't extend far enough into the future, or to prohibit
            the model from using future values of past and / or future covariates for prediction (depending on the
            model's covariate support).
        train_sample_shape
            Shape of the model's input, used to instantiate model without calling ``fit_from_dataset`` and
            perform sanity check on new training/inference datasets used for re-training or prediction.
        loss_fn
            PyTorch loss function used for training.
            This parameter will be ignored for probabilistic models if the ``likelihood`` parameter is specified.
            Default: ``torch.nn.MSELoss()``.
        torch_metrics
            A ``torchmetric.Metric`` or a ``MetricCollection`` used for evaluation. A full list of available metrics
            can be found `here <https://torchmetrics.readthedocs.io/en/latest/>`__. Default: ``None``.
        likelihood
            One of Darts' :meth:`Likelihood <darts.utils.likelihood_models.torch.TorchLikelihood>` models to be used for
            probabilistic forecasts. Default: ``None``.
        optimizer_cls
            The PyTorch optimizer class to be used. Default: ``torch.optim.Adam``.
        optimizer_kwargs
            Optionally, some keyword arguments for the PyTorch optimizer (e.g., ``{'lr': 1e-3}``
            for specifying a learning rate). Otherwise the default values of the selected ``optimizer_cls``
            will be used. Default: ``None``.
        lr_scheduler_cls
            Optionally, the PyTorch learning rate scheduler class to be used. Specifying ``None`` corresponds
            to using a constant learning rate. Default: ``None``.
        lr_scheduler_kwargs
            Optionally, some keyword arguments for the PyTorch learning rate scheduler. Default: ``None``.
        use_reversible_instance_norm
            Whether to use reversible instance normalization `RINorm` against distribution shift as shown in [1]_.
            It is only applied to the features of the target series and not the covariates. If ``True``,
            applies ``RINorm`` with default hyperparameters. If a dictionary, defines the hyperparameters to construct
            the ``RINorm``. Supported parameters are ``{"affine": bool, "eps": float}``. Default: ``False``.

        References
        ----------
        .. [1] T. Kim et al. "Reversible Instance Normalization for Accurate Time-Series Forecasting against
                Distribution Shift", https://openreview.net/forum?id=cGDAkQo1C0p
        """
        super().__init__()

        # save hyper parameters for saving/loading
        self.save_hyperparameters(ignore=["loss_fn", "torch_metrics"])

        raise_if(
            input_chunk_length is None or output_chunk_length is None,
            "Both `input_chunk_length` and `output_chunk_length` must be passed to `PLForecastingModule`",
            logger,
        )

        self.input_chunk_length = input_chunk_length
        # output_chunk_length is a property
        self._output_chunk_length = output_chunk_length
        self.output_chunk_shift = output_chunk_shift

        # define the loss function
        self.criterion = loss_fn
        self.train_criterion = copy.deepcopy(loss_fn)
        self.val_criterion = copy.deepcopy(loss_fn)
        # reduction will be set to `None` when calling `TFM.fit()` with sample weights;
        # reset the actual criterion in method `on_fit_end()`
        self.train_criterion_reduction: str | None = None
        self.val_criterion_reduction: str | None = None

        # by default models are deterministic (i.e. not probabilistic)
        self.likelihood = likelihood

        # saved in checkpoint to be able to instantiate a model without calling fit_from_dataset
        self.train_sample_shape = train_sample_shape
        self.n_targets = (
            train_sample_shape[0][1] if train_sample_shape is not None else 1
        )

        # persist optimiser and LR scheduler parameters
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = dict() if optimizer_kwargs is None else optimizer_kwargs
        self.lr_scheduler_cls = lr_scheduler_cls
        self.lr_scheduler_kwargs = (
            dict() if lr_scheduler_kwargs is None else lr_scheduler_kwargs
        )

        # convert torch_metrics to torchmetrics.MetricCollection
        torch_metrics = self.configure_torch_metrics(torch_metrics)
        self.train_metrics = torch_metrics.clone(prefix="train_")
        self.val_metrics = torch_metrics.clone(prefix="val_")

        # reversible instance norm
        self.use_reversible_instance_norm = use_reversible_instance_norm
        if use_reversible_instance_norm is True:
            self.rin = RINorm(input_dim=self.n_targets)
        elif isinstance(use_reversible_instance_norm, dict):
            self.rin = RINorm(input_dim=self.n_targets, **use_reversible_instance_norm)
        else:
            self.rin = None

        # initialize prediction parameters
        self.pred_n: int | None = None
        self.pred_num_samples: int | None = None
        self.pred_roll_size: int | None = None
        self.pred_batch_size: int | None = None
        self.predict_likelihood_parameters: bool | None = None
        self.pred_mc_dropout: bool | None = None

    @property
    def first_prediction_index(self) -> int:
        """
        Returns the index of the first predicted within the output of self.model.
        """
        pass

    @abstractmethod
    def forward(self, x_in: PLModuleInput, *args, **kwargs) -> Any:
        """Same as :meth:`torch.nn.Module.forward`.

        Parameters
        ----------
        x_in
            ``(x_past, x_future, x_static)`` the past, future, and static features.
        *args
            Whatever you decide to pass into the forward method.
        **kwargs
            Keyword arguments are also possible.

        Returns
        -------
        Any
            The module's output.
        """

    def training_step(
        self, train_batch: TorchTrainingBatch, batch_idx: int
    ) -> torch.Tensor:
        """performs the training step"""
        pass

    def validation_step(
        self, val_batch: TorchTrainingBatch, batch_idx: int
    ) -> torch.Tensor:
        """performs the validation step"""
        pass

    def _train_val_step(
        self,
        batch: TorchTrainingBatch,
        name: str,
        criterion,
        metrics,
    ) -> torch.Tensor:
        """performs a training or validation step"""
        pass

    def on_fit_end(self) -> None:
        # revert the loss function reduction change when sample weights were used
        pass

    def on_train_epoch_end(self):
        pass

    def on_validation_epoch_end(self):
        pass

    def on_predict_start(self) -> None:
        # optionally, activate monte carlo dropout for prediction
        pass

    def on_predict_end(self) -> None:
        # deactivate, monte carlo dropout for any downstream task
        pass

    def predict_step(
        self,
        batch: TorchInferenceBatch,
        batch_idx: int,
        dataloader_idx: int | None = None,
    ) -> tuple[
        torch.Tensor,
        Sequence[dict[str, Any] | None],
        Sequence[Any],
    ]:
        """performs the prediction step

        batch
            output of Darts' :class:`TorchInferenceDataset` - tuple of ``(past target, past cov,
            future past cov, historic future cov, future cov, static cov, target series schema,
            prediction start time step)``
        batch_idx
            the batch index of the current batch
        dataloader_idx
            the dataloader index
        """
        pass

    def set_predict_parameters(
        self,
        n: int,
        num_samples: int,
        roll_size: int,
        batch_size: int,
        predict_likelihood_parameters: bool,
        mc_dropout: bool,
    ) -> None:
        """to be set from TorchForecastingModel before calling trainer.predict() and reset at self.on_predict_end()"""
        self.pred_n = n
        self.pred_num_samples = num_samples
        self.pred_roll_size = roll_size
        self.pred_batch_size = batch_size
        self.predict_likelihood_parameters = predict_likelihood_parameters
        self.pred_mc_dropout = mc_dropout

    def _compute_loss(self, output, target, criterion, sample_weight):
        # output is of shape (batch_size, n_timesteps, n_components, n_params)
        pass

    def _update_metrics(self, output, target, metrics):
        pass

    def _compute_metrics(self, metrics):
        pass

    def configure_optimizers(self):
        """configures optimizers and learning rate schedulers for model optimization."""
        pass

    def _produce_train_output(self, input_batch: TorchBatch):
        """Generates train output.

        Feeds `PLForecastingModule` with (past target + past cov + historic future cov (concatenated), future cov,
        static cov)

        Parameters
        ----------
        input_batch
            ``(past target, past cov, historic future cov, future cov, static cov)``.
        """
        pass

    def _process_input_batch(self, input_batch: TorchBatch) -> PLModuleInput:
        """Processes module input batch.

        Converts output of a dataset into a tuple of tensors (past target + past cov + historic future cov
        (concatenated), future cov, static cov)

        Parameters
        ----------
        input_batch
            ``(past target, past cov, historic future cov, future cov, static cov)``.

        Returns
        -------
        tuple
            ``(x_past, x_future, x_static)`` the past, future, and static features.
        """
        pass

    def _get_batch_prediction(
        self, n: int, input_batch: tuple[torch.Tensor | None, ...], roll_size: int
    ) -> torch.Tensor:
        """Generates batch predictions.

        Feeds `PLForecastingModule` with past, future, and static features to forecast the next ``n`` target values
        per target variable.

        Parameters
        ----------
        n
            prediction length
        input_batch
            (past target, past cov, future past cov, historic future cov, future cov, static cov)
        roll_size
            roll input arrays after every sequence by ``roll_size``. Initially, ``roll_size`` is equivalent to
            ``self.output_chunk_length``
        """
        pass

    @staticmethod
    def _sample_tiling(
        input_data_tuple: tuple[torch.Tensor | None, ...], batch_sample_size
    ) -> tuple[torch.Tensor | None, ...]:
        pass

    def _get_mc_dropout_modules(self) -> set:
        pass

    def set_mc_dropout(self, active: bool):
        # optionally, activate dropout in all MonteCarloDropout modules
        pass

    @property
    def supports_probabilistic_prediction(self) -> bool:
        pass

    def _produce_predict_output(self, x: tuple) -> torch.Tensor:
        pass

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # we must save the dtype for correct parameter precision at loading time
        pass

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # by default our models are initialized as float32. For other dtypes, we need to cast to the correct precision
        # before parameters are loaded by PyTorch-Lightning
        pass

    def to_dtype(self, dtype):
        """Cast module precision (float32 by default) to another precision."""
        pass

    @property
    def epochs_trained(self):
        pass

    @property
    def output_chunk_length(self) -> int | None:
        """
        Number of time steps predicted at once by the model.
        """
        pass

    @staticmethod
    def configure_torch_metrics(
        torch_metrics: torchmetrics.Metric
        | torchmetrics.MetricCollection
        | Sequence[torchmetrics.Metric | torchmetrics.MetricCollection]
        | dict[str, torchmetrics.Metric | torchmetrics.MetricCollection],
    ) -> torchmetrics.MetricCollection:
        """process the torch_metrics parameter."""
        return torchmetrics.MetricCollection(
            torch_metrics if torch_metrics is not None else []
        )
