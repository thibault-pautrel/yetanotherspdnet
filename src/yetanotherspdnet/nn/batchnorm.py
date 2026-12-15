import copy
import math
from abc import ABC, abstractmethod
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils.parametrize import register_parametrization

from yetanotherspdnet.functions.covariance import (
    LedoitWolfCovariance,
    SampleCovariance,
    SampleVariance,
)
from yetanotherspdnet.functions.spd_geometries.affine_invariant_gevd import (
    AffineInvariantGeodesicGEVD,
    AffineInvariantMeanGEVD,
    AffineInvariantParallelTransportGEVD,
)
from yetanotherspdnet.functions.spd_geometries.kullback_leibler import (
    ArithmeticMean,
    EuclideanGeodesic,
    HarmonicCurve,
    HarmonicMean,
    LeftKullbackLeiblerFisherVectorAffineInvariantCoordinates,
    LeftKullbackLeiblerStdScalar,
    RightKullbackLeiblerFisherVectorAffineInvariantCoordinates,
    RightKullbackLeiblerStdScalar,
)
from yetanotherspdnet.functions.spd_geometries.kullback_leibler_symmetrized import (
    GeometricArithmeticHarmonicMean,
    GeometricEuclideanHarmonicCurve,
    SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates,
    SymmetrizedKullbackLeiblerFisherVectorInverseMapCoordinates,
    SymmetrizedKullbackLeiblerStdScalar,
)
from yetanotherspdnet.functions.spd_geometries.log_euclidean import (
    LogEuclideanExpCoordinates,
    LogEuclideanGeodesic,
    LogEuclideanLogCoordinates,
    LogEuclideanMean,
    LogEuclideanParalleTransportSPD,
    LogEuclideanStdScalar,
)
from yetanotherspdnet.functions.spd_linalg import (
    InvSqrtmSPD,
    SymCoordinatesToMatrix,
    SymKronCoordinatesAction,
    eigh_operation,
    eigh_operation_grad,
    sym_kron_coordinates_action,
)

from ..functions.spd_geometries.affine_invariant import (
    AffineInvariantCoordinatesTransport,
    AffineInvariantExpCoordinates,
    AffineInvariantGeodesic,
    AffineInvariantLogCoordinates,
    AffineInvariantMean,
    AffineInvariantParallelTransport,
    AffineInvariantParallelTransportCoordinates,
    AffineInvariantParallelTransportTangentTensor,
    AffineInvariantParallelTransportTransformationCoordinates,
    AffineInvariantStdScalar,
)
from .parametrizations import (
    ElementwiseSoftPlusParametrization,
    SPDAdaptiveParametrization,
    SPDParametrization,
)


# -------------------------------------------------- #
# Identity function to avoid lambdas, so that        #
# the module can be pickled with torch.save(model)   #
# -------------------------------------------------- #
def _identity(x):
    return x


# ---------------------------- #
# Minibatch momentum schedules #
# ---------------------------- #
def _minibatch_momentum_constant(momentum: float, maxstep: int, step: int) -> float:
    """Constant minibatch momentum."""
    return momentum


def _minibatch_momentum_decay(momentum: float, maxstep: int, step: int) -> float:
    """Decreasing minibatch momentum; `momentum` is the minimum reached."""
    return 1 - momentum ** (max(maxstep - step, 0) / maxstep) + momentum


def _minibatch_momentum_growth(momentum: float, maxstep: int, step: int) -> float:
    """Increasing minibatch momentum; `momentum` is the initial value."""
    if step == 0:
        return momentum
    return momentum + (1 - momentum) ** (maxstep / min(step, maxstep))


class BatchNormSPDBase(ABC, nn.Module):
    _NORM_AND_BIAS_MODES = ("whitening", "parallel_transport")
    _NORM_STRATEGIES = ("classical", "minibatch")
    _PARAMETRIZATIONS = ("softplus", "exp")
    _PARAMETRIZATION_MODES = ("static", "dynamic")

    _MINIBATCH_MOMENTUM_FUNS = {
        "constant": _minibatch_momentum_constant,
        "decay": _minibatch_momentum_decay,
        "growth": _minibatch_momentum_growth,
    }

    # Batch mean computation
    _MEAN_FUNS = {
        "affine_invariant": AffineInvariantMean,
        "affine_invariant_gevd": AffineInvariantMeanGEVD,
        "log_euclidean": LogEuclideanMean,
        "arithmetic": ArithmeticMean.apply,
        "harmonic": HarmonicMean.apply,
        "geometric_arithmetic_harmonic": GeometricArithmeticHarmonicMean,
    }

    # Geodesics / curve functions used for:
    #    - Running mean adaptive update
    #    - Regularization in minibatch strategy
    _CURVE_FUNS = {
        "affine_invariant": AffineInvariantGeodesic.apply,
        "affine_invariant_gevd": AffineInvariantGeodesicGEVD.apply,
        "log_euclidean": LogEuclideanGeodesic,
        "arithmetic": EuclideanGeodesic.apply,
        "harmonic": HarmonicCurve.apply,
        "geometric_arithmetic_harmonic": GeometricEuclideanHarmonicCurve,
    }

    # To check that all mean tables actually handle the same means
    _MEAN_LINKED_TABLES: tuple[str, ...] = (
        "_MEAN_FUNS",
        "_CURVE_FUNS",
    )

    # Table consistency check                                                 #
    @classmethod
    def _check_mean_tables(cls) -> None:
        """Ensure every mean-linked table covers every known mean type."""
        reference = set(cls._MEAN_FUNS)
        for name in cls._MEAN_LINKED_TABLES:
            missing = reference - set(getattr(cls, name))
            if missing:
                raise TypeError(
                    f"{cls.__name__}.{name} is missing entries for "
                    f"mean types {sorted(missing)}"
                )

    # also ensure check performed for subclasses at the right time
    # after init because more mean tables will be added in subclasses
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls._check_mean_tables()

    # to check categorical arguments are correct
    @staticmethod
    def _check_choice(name: str, value, choices) -> None:
        if value not in choices:
            raise ValueError(f"{name} must be in {list(choices)}, got {value!r}")

    def __init__(
        self,
        n_features: int,
        mean_type: str = "affine_invariant",
        mean_options: dict | None = None,
        momentum: float = 0.01,
        mean_norm_only: bool = False,
        norm_and_bias_mode: str = "whitening",
        norm_strategy: str = "classical",
        minibatch_mode: str = "constant",
        minibatch_momentum: float = 0.01,
        minibatch_maxstep: int = 100,
        parametrization: str = "softplus",
        parametrization_mode: str = "static",
        n_steps_ref_update: int = 100,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """
        Base class for batch normalization layers for SPDnet

        Parameters
        ----------
        n_features : int
            Number of features

        mean_type : str, optional
            Choice of SPD mean. Default is "affine_invariant".
            Choices are: "affine_invariant", "affine_invariant_gevd", "log_euclidean",
            "arithmetic", "harmonic", "geometric_arithmetic_harmonic"

        mean_options : dict | None, optional
            Options for the SPD mean computation.
            For affine-invariant mean, one can typically set {'n_iterations': 5}.
            Currently, for others, no options available.
            Default is None

        momentum : float, optional
            Momentum for running mean update.
            Default is 0.01

        mean_norm_only : bool, optional
            Whether to apply some bias or only perform normalization on the mean.
            Default is False

        norm_and_bias_mode : str, optional
            How normalization and bias is applied. Default is "whitening"
            Choices are: "whitening", "parallel_transport"

        norm_strategy : str, optional
            Strategy for normalization.
            Default is "classical".
            Choices are: "classical" and "minibatch"

        minibatch_mode : str, optional
            How the minibatch momentum behaves during the training.
            Default is "constant".
            Choices are: "constant", "decay", "growth"

        minibatch_momentum : float, optional
            Momentum for mean regularization in minibatch normalization strategy.
            If minibatch_mode is "decay", this momentum corresponds to the minimum momentum that is reached.
            If minibatch_mode is "growth", this momentum corresponds to the initial momentum.
            Default is 0.01

        minibatch_maxstep : int, optional
            If minibatch_mode is "decay" or "growth", this is the training step at which the minibatch momentum
            attains its final value.
            Default is 100

        parametrization : str, optional
            Parametrization to apply on covariance bias.
            Default is "softplus".
            Choices are: "softplus", "exp"

        parametrization_mode : str, optional
            Parametrization mode.
            Default is "static".
            Choices are: "static" and "dynamic"

        n_steps_ref_update : int, optional
            If parametrization_mode is "dynamic",
            number of steps in between each reference point update.
            Default is 100

        device: torch.device, optional
            Device on which to store the parameters.
            Default is torch.device("cpu")

        dtype : torch.dtype, optional
            Data type of the layer.
            Default is torch.float64
        """
        super().__init__()

        # validate categorical arguments
        self._check_choice("mean_type", mean_type, self._MEAN_FUNS)
        self._check_choice(
            "norm_and_bias_mode", norm_and_bias_mode, self._NORM_AND_BIAS_MODES
        )
        self._check_choice("norm_strategy", norm_strategy, self._NORM_STRATEGIES)
        if norm_strategy == "minibatch":
            self._check_choice(
                "minibatch_mode", minibatch_mode, self._MINIBATCH_MOMENTUM_FUNS
            )
        self._check_choice("parametrization", parametrization, self._PARAMETRIZATIONS)
        self._check_choice(
            "parametrization_mode", parametrization_mode, self._PARAMETRIZATION_MODES
        )

        # register all input variables
        self.n_features = n_features
        self.mean_type = mean_type
        self.mean_options = mean_options
        self.momentum = momentum
        self.mean_norm_only = mean_norm_only
        self.norm_and_bias_mode = norm_and_bias_mode
        self.norm_strategy = norm_strategy
        self.minibatch_mode = minibatch_mode
        self.minibatch_momentum = minibatch_momentum
        self.minibatch_maxstep = minibatch_maxstep
        self.parametrization = parametrization
        self.parametrization_mode = parametrization_mode
        self.n_steps_ref_update = n_steps_ref_update
        self.device = device
        self.dtype = dtype

        # initialize training_step counter
        self.training_step = 0

        # deal with parametrization_mode
        if parametrization_mode == "static":
            self.is_dynamic = False
        elif parametrization_mode == "dynamic":
            self.is_dynamic = True
            self.current_ref_step = 0

        # initialize normalization parameters and running parameters
        self._init_norm_parameters()

        # initialize bias parameters
        self._init_bias_parameters()

        # initialize normalization and bias functions
        self._init_norm_and_bias()

    def _init_norm_parameters(self) -> None:
        """
        Initialize functions to compute batch parameters, normalization parameters,
        and running parameters
        """
        # select mean function
        fun = self._MEAN_FUNS[self.mean_type]
        options = self.mean_options or {}
        self.mean_fun = partial(fun, **options) if options else fun

        # select adaptive mean update function
        self.geodesic_fun = self._CURVE_FUNS[self.mean_type]

        self._init_norm_strategy_mean()

        # set running mean
        self.register_buffer(
            "running_mean",
            torch.eye(self.n_features, dtype=self.dtype, device=self.device),
        )

    def _init_norm_strategy_mean(self) -> None:
        """
        Auxiliary function to select normalization strategy
        """
        if self.norm_strategy == "classical":
            self.get_norm_mean = _identity
        elif self.norm_strategy == "minibatch":
            self.get_norm_mean = self._handle_minibatch_mean
            self.register_buffer(
                "mean_regularizer",
                torch.eye(self.n_features, dtype=self.dtype, device=self.device),
            )
            self._minibatch_momentum_fun = self._MINIBATCH_MOMENTUM_FUNS[
                self.minibatch_mode
            ]

    def _init_bias_parameters(self) -> None:
        """
        Initialize bias parameters and their parametrization
        """
        if self.mean_norm_only:
            # no mean bias, so reference point update does not make sense
            self.is_dynamic = False
            # buffer, to follow the layer to another device
            self.register_buffer(
                "Covbias",
                torch.eye(self.n_features, dtype=self.dtype, device=self.device),
                persistent=False,
            )
        else:
            self.Covbias = torch.nn.Parameter(
                torch.eye(self.n_features, dtype=self.dtype, device=self.device)
            )
            # deal with parametrization
            if self.parametrization_mode == "static":
                self.spd_parametrization = SPDParametrization(
                    self.n_features, mapping=self.parametrization
                )
            elif self.parametrization_mode == "dynamic":
                self.spd_parametrization = SPDAdaptiveParametrization(
                    self.n_features,
                    initial_reference=self.Covbias.clone().detach(),
                    mapping=self.parametrization,
                )
            register_parametrization(self, "Covbias", self.spd_parametrization)

    @abstractmethod
    def _init_norm_and_bias(self) -> None:
        """
        Initialize normalization and bias functions
        """

    def _get_minibatch_momentum(self) -> float:
        """
        Current minibatch momentum, according to minibatch_mode and training_step
        """
        return self._minibatch_momentum_fun(
            self.minibatch_momentum, self.minibatch_maxstep, self.training_step
        )

    def _handle_minibatch_mean(self, mean_batch: torch.Tensor) -> torch.Tensor:
        """
        Auxiliary function to handle mean used for normalization with minibatch strategy

        Parameters
        ----------
        mean_batch : torch.Tensor of shape (n_features, n_features)
            SPD mean of the batch

        Returns
        -------
        mean : torch.Tensor of shape (n_features, n_features)
            SPD mean used for normalization
        """
        mean = self.geodesic_fun(
            self.mean_regularizer, mean_batch, self._get_minibatch_momentum()
        )
        with torch.no_grad():
            self.mean_regularizer = mean.detach()
        return mean

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the BatchNormSPD layer

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Batch of transformed (normalized then biased) SPD matrices
        """
        if self.training:
            parameters, parameters_batch, data_remapped = self._get_norm_parameters(
                data
            )
            with torch.no_grad():
                self._update_running_parameters(parameters, parameters_batch)
            self.training_step = self.training_step + 1
            if self.is_dynamic:
                self.current_ref_step += 1
        else:
            # training over, use overall parameters learnt on all batches
            parameters, data_remapped = self._get_running_parameters(data)
        return self._norm_and_bias(data_remapped, parameters)

    @abstractmethod
    def _get_norm_parameters(self, data: torch.Tensor) -> tuple[Any, Any, torch.Tensor]:
        """
        Get parameters used to normalize data

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        parameters
            Parameters used for normalization

        parameters_batch
            Parameters of the batch of data
            (different from parameters in minibatch mode)

        data_remapped : torch.Tensor
            Data potentially remapped, to avoid unecessary computations
            in _norm_and_bias
        """

    @abstractmethod
    def _update_running_parameters(self, parameters, parameters_batch) -> None:
        """
        Update running parameters

        Parameters
        ----------
        parameters
            Parameters used for normalization

        parameters_batch
            Parameters of the batch of data
        """

    @abstractmethod
    def _get_running_parameters(self, data: torch.Tensor) -> tuple[Any, torch.Tensor]:
        """
        Get running parameters for normalization in inference

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        running_parameters
            Running parameters

        data_remapped : torch.Tensor
            Data potentially remapped, to avoid unecessary computations
            in _norm_and_bias
        """

    @abstractmethod
    def _norm_and_bias(self, data: torch.Tensor, parameters) -> torch.Tensor:
        """
        Apply normalization and add bias

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        parameters
            Parameters used for normalization

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Transformed batch of SPD matrices
        """

    @abstractmethod
    def _post_optimizer_hook(
        self, optimizer: torch.optim.Optimizer, *args, **kwargs
    ) -> None:
        """
        Hook that runs after optimizer.step() to handle dynamic parametrization reference point.
        See torch.optim.Optimizer.register_step_post_hook method for more details

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Torch optimizer used for training
        """

    def register_optimizer_hook(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Register the post-step hook with the optimizer.
        If dynamic parametrization, it needs to be called once after creating
        the optimizer for dynamic parametrization to actually work as expected

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Torch optimizer used for training
        """
        if self.is_dynamic:
            optimizer.register_step_post_hook(self._post_optimizer_hook)

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return (
            f"BatchNormSPDBase(\n"
            f"  n_features={self.n_features},\n"
            f"  mean_type={self.mean_type},\n"
            f"  mean_options={self.mean_options},\n"
            f"  momentum={self.momentum},\n"
            f"  mean_norm_only={self.mean_norm_only},\n"
            f"  norm_and_bias_mode={self.norm_and_bias_mode},\n"
            f"  norm_strategy={self.norm_strategy},\n"
            f"  minibatch_mode={self.minibatch_mode},\n"
            f"  minibatch_momentum={self.minibatch_momentum},\n"
            f"  minibatch_maxstep={self.minibatch_maxstep},\n"
            f"  parametrization={self.parametrization},\n"
            f"  parametrization_mode={self.parametrization_mode},\n"
            f"  n_steps_ref_update={self.n_steps_ref_update},\n"
            f"  device={self.device},\n"
            f"  dtype={self.dtype},\n"
            f")"
        )

    def __str__(self) -> str:
        """
        String representation of the layer

        Returns
        -------
        str
            String representation of the layer
        """
        return self.__repr__()


class BatchNormSPDMean(BatchNormSPDBase):
    # Transport functions used in "parallel_transport" mode.
    # It must cover all mean types
    _TRANSPORT_FUNS = {
        "affine_invariant": AffineInvariantParallelTransport,
        "affine_invariant_gevd": AffineInvariantParallelTransportGEVD,
        "log_euclidean": LogEuclideanParalleTransportSPD,
        "arithmetic": AffineInvariantParallelTransportGEVD,
        "harmonic": AffineInvariantParallelTransportGEVD,
        "geometric_arithmetic_harmonic": AffineInvariantParallelTransportGEVD,
    }
    # It must be added to _MEAN_LINKED_TABLES to check that it's ok
    _MEAN_LINKED_TABLES = BatchNormSPDBase._MEAN_LINKED_TABLES + ("_TRANSPORT_FUNS",)

    def __init__(
        self,
        n_features: int,
        mean_type: str = "affine_invariant",
        mean_options: dict | None = None,
        momentum: float = 0.01,
        mean_norm_only: bool = False,
        norm_and_bias_mode: str = "whitening",
        norm_strategy: str = "classical",
        minibatch_mode: str = "constant",
        minibatch_momentum: float = 0.01,
        minibatch_maxstep: int = 100,
        parametrization: str = "softplus",
        parametrization_mode: str = "static",
        n_steps_ref_update: int = 100,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """
        Batch normalization layer for SPDnet relying on a SPD mean.
        Only the SPD mean is normalized

        Parameters
        ----------
        n_features : int
            Number of features

        mean_type : str, optional
            Choice of SPD mean. Default is "affine_invariant".
            Choices are: "affine_invariant", "affine_invariant_gevd", "log_euclidean",
            "arithmetic", "harmonic", "geometric_arithmetic_harmonic"

        mean_options : dict | None, optional
            Options for the SPD mean computation.
            For affine-invariant mean, one can typically set {'n_iterations': 5}.
            Currently, for others, no options available.
            Default is None

        momentum : float, optional
            Momentum for running mean update.
            Default is 0.01

        mean_norm_only : bool, optional
            Whether to apply some bias or only perform normalization on the mean.
            Default is False

        norm_and_bias_mode : str, optional
            How normalization and bias is applied. Default is "whitening"
            Choices are: "whitening", "parallel_transport", "norm_only"

        norm_strategy : str, optional
            Strategy for normalization.
            Default is "classical".
            Choices are: "classical" and "minibatch"

        minibatch_mode : str, optional
            How the minibatch momentum behaves during the training.
            Default is "constant".
            Choices are: "constant", "decay", "growth"

        minibatch_momentum : float, optional
            Momentum for mean regularization in minibatch normalization strategy.
            If minibatch_mode is "decay", this momentum corresponds to the minimum momentum that is reached.
            If minibatch_mode is "growth", this momentum corresponds to the initial momentum.
            Default is 0.01

        minibatch_maxstep : int, optional
            If minibatch_mode is "decay" or "growth", this is the training step at which the minibatch momentum
            attains its final value.
            Default is 100

        parametrization : str, optional
            Parametrization to apply on covariance bias.
            Default is "softplus".
            Choices are: "softplus", "exp"

        parametrization_mode : str, optional
            Parametrization mode.
            Default is "static".
            Choices are: "static" and "dynamic"

        n_steps_ref_update : int, optional
            If parametrization_mode is "dynamic",
            number of steps in between each reference point update.
            Default is 100

        device: torch.device, optional
            Device on which to store the parameters.
            Default is torch.device("cpu")

        dtype : torch.dtype, optional
            Data type of the layer.
            Default is torch.float64
        """
        super().__init__(
            n_features=n_features,
            mean_type=mean_type,
            mean_options=mean_options,
            momentum=momentum,
            mean_norm_only=mean_norm_only,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=minibatch_momentum,
            minibatch_maxstep=minibatch_maxstep,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            n_steps_ref_update=n_steps_ref_update,
            device=device,
            dtype=dtype,
        )

    def _init_norm_and_bias(self) -> None:
        """
        Initialize normalization and bias functions
        """
        if self.norm_and_bias_mode == "whitening":
            self.transport_fun = AffineInvariantCoordinatesTransport
        elif self.norm_and_bias_mode == "parallel_transport":
            self.transport_fun = self._TRANSPORT_FUNS[self.mean_type]

    def _norm_and_bias(self, data: torch.Tensor, parameters) -> torch.Tensor:
        """
        Apply normalization and add bias

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        parameters : torch.Tensor of shape (n_features, n_features)
            SPD mean used for normalization

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Transformed batch of SPD matrices
        """
        return self.transport_fun(data, parameters, self.Covbias)

    def _get_norm_parameters(
        self, data: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get parameters used to normalize data

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        mean : torch.Tensor of shape (n_features, n_features)
            SPD mean used for normalization

        mean_batch : torch.Tensor of shape (n_features, n_features)
            SPD mean of data
            (different from mean in minibatch mode)

        data : torch.Tensor of shape (..., n_features, n_features)
            Original batch of SPD matrices
        """
        mean_batch = self.mean_fun(data)
        mean = self.get_norm_mean(mean_batch)
        return mean, mean_batch, data

    def _update_running_parameters(
        self, parameters: torch.Tensor, parameters_batch: torch.Tensor
    ) -> None:
        """
        Update running parameters

        Parameters
        ----------
        parameters : torch.Tensor of shape (n_features, n_features)
            SPD mean used for normalization

        parameters_batch : torch.Tensor of shape (n_features, n_features)
            SPD mean of the batch of data
        """
        self.running_mean = self.geodesic_fun(
            self.running_mean.to(parameters_batch.device),
            parameters_batch,
            self.momentum,
        )

    def _get_running_parameters(
        self, data: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get running parameters for normalization in inference

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        running_parameters
            Running mean

        data : torch.Tensor of shape (..., n_features, n_features)
            Original batch of SPD matrices
        """
        return self.running_mean, data

    def _post_optimizer_hook(
        self, optimizer: torch.optim.Optimizer, *args, **kwargs
    ) -> None:
        """
        Hook that runs after optimizer.step() to handle dynamic parametrization reference point.
        See torch.optim.Optimizer.register_step_post_hook method for more details

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Torch optimizer used for training
        """
        if (
            self.training
            and self.is_dynamic
            and self.current_ref_step >= self.n_steps_ref_update
        ):
            with torch.no_grad():
                # update reference point
                self.spd_parametrization.update_reference_point()
                # reset tangent vector to zero
                self.parametrizations.Covbias.original.zero_()
                # reset counter
                self.current_ref_step = 0

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return (
            f"BatchNormSPDMean(\n"
            f"  n_features={self.n_features},\n"
            f"  mean_type={self.mean_type},\n"
            f"  mean_options={self.mean_options},\n"
            f"  momentum={self.momentum},\n"
            f"  mean_norm_only={self.mean_norm_only},\n"
            f"  norm_and_bias_mode={self.norm_and_bias_mode},\n"
            f"  norm_strategy={self.norm_strategy},\n"
            f"  minibatch_mode={self.minibatch_mode},\n"
            f"  minibatch_momentum={self.minibatch_momentum},\n"
            f"  minibatch_maxstep={self.minibatch_maxstep},\n"
            f"  parametrization={self.parametrization},\n"
            f"  parametrization_mode={self.parametrization_mode},\n"
            f"  n_steps_ref_update={self.n_steps_ref_update},\n"
            f"  device={self.device},\n"
            f"  dtype={self.dtype},\n"
            f")"
        )


class BatchNormSPDMeanScalarVariance(BatchNormSPDMean):
    # Transport functions used in "parallel_transport" mode.
    # It must cover all mean types
    _STD_FUNS = {
        "affine_invariant": AffineInvariantStdScalar.apply,
        "affine_invariant_gevd": AffineInvariantStdScalar.apply,  # TODO: GEVD version of StdScalar
        "log_euclidean": LogEuclideanStdScalar.apply,
        "arithmetic": LeftKullbackLeiblerStdScalar.apply,
        "harmonic": RightKullbackLeiblerStdScalar.apply,
        "geometric_arithmetic_harmonic": SymmetrizedKullbackLeiblerStdScalar.apply,
    }
    # It must be added to _MEAN_LINKED_TABLES to check that it's ok
    _MEAN_LINKED_TABLES = BatchNormSPDMean._MEAN_LINKED_TABLES + ("_STD_FUNS",)

    def __init__(
        self,
        n_features: int,
        mean_type: str = "affine_invariant",
        mean_options: dict | None = None,
        momentum: float = 0.01,
        mean_norm_only: bool = False,
        norm_and_bias_mode: str = "whitening",
        norm_strategy: str = "classical",
        minibatch_mode: str = "constant",
        minibatch_momentum: float = 0.01,
        minibatch_maxstep: int = 100,
        parametrization: str = "softplus",
        parametrization_mode: str = "static",
        n_steps_ref_update: int = 100,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """
        Batch normalization layer for SPDnet relying on a SPD mean.
        Both the SPD mean and scalar variance are normalized

        Parameters
        ----------
        n_features : int
            Number of features

        mean_type : str, optional
            Choice of SPD mean. Default is "affine_invariant".
            Choices are: "affine_invariant", "log_euclidean",
            "arithmetic", "harmonic", "geometric_arithmetic_harmonic"

        mean_options : dict | None, optional
            Options for the SPD mean computation.
            For affine-invariant mean, one can typically set {'n_iterations': 5}.
            Currently, for others, no options available.
            Default is None

        momentum : float, optional
            Momentum for running mean update.
            Default is 0.01

        mean_norm_only : bool, optional
            Whether to apply some bias or only perform normalization on the mean.
            Scalar variance is still normalized and biased in that case.
            Default is False

        norm_and_bias_mode : str, optional
            How normalization and bias is applied. Default is "whitening"
            Choices are: "whitening", "parallel_transport", "norm_only"

        norm_strategy : str, optional
            Strategy for normalization.
            Default is "classical".
            Choices are: "classical" and "minibatch"

        minibatch_mode : str, optional
            How the minibatch momentum behaves during the training.
            Default is "constant".
            Choices are: "constant", "decay", "growth"

        minibatch_momentum : float, optional
            Momentum for mean regularization in minibatch normalization strategy.
            If minibatch_mode is "decay", this momentum corresponds to the minimum momentum that is reached.
            If minibatch_mode is "growth", this momentum corresponds to the initial momentum.
            Default is 0.01

        minibatch_maxstep : int, optional
            If minibatch_mode is "decay" or "growth", this is the training step at which the minibatch momentum
            attains its final value.
            Default is 100

        parametrization : str, optional
            Parametrization to apply on covariance bias.
            Default is "softplus".
            Choices are: "softplus", "exp"

        parametrization_mode : str, optional
            Parametrization mode.
            Default is "static".
            Choices are: "static" and "dynamic"

        n_steps_ref_update : int, optional
            If parametrization_mode is "dynamic",
            number of steps in between each reference point update.
            Default is 100

        device: torch.device, optional
            Device on which to store the parameters.
            Default is torch.device("cpu")

        dtype : torch.dtype, optional
            Data type of the layer.
            Default is torch.float64
        """
        super().__init__(
            n_features=n_features,
            mean_type=mean_type,
            mean_options=mean_options,
            momentum=momentum,
            mean_norm_only=mean_norm_only,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy=norm_strategy,
            minibatch_mode=minibatch_mode,
            minibatch_momentum=minibatch_momentum,
            minibatch_maxstep=minibatch_maxstep,
            parametrization=parametrization,
            parametrization_mode=parametrization_mode,
            n_steps_ref_update=n_steps_ref_update,
            device=device,
            dtype=dtype,
        )

    def _init_norm_parameters(self) -> None:
        """
        Initialize functions to compute batch parameters, normalization parameters,
        and running parameters
        """
        # init mean parameters from parent class
        super()._init_norm_parameters()
        # init scalar std parameters and functions
        self.std_fun = self._STD_FUNS[self.mean_type]
        self._init_norm_strategy_std()
        # set running std
        self.register_buffer(
            "running_std_scalar",
            torch.tensor(1.0, dtype=self.dtype, device=self.device),
        )

    def _init_norm_strategy_std(self) -> None:
        """
        Auxiliary function to select norm strategy
        """
        if self.norm_strategy == "classical":
            self.get_norm_std = _identity
        elif self.norm_strategy == "minibatch":
            self.get_norm_std = self._handle_minibatch_std
            self.register_buffer(
                "std_regularizer",
                torch.tensor(1.0, dtype=self.dtype, device=self.device),
            )

    def _init_bias_parameters(self) -> None:
        """
        Initialize bias parameters and their parametrization
        """
        # init cov bias from parent class
        super()._init_bias_parameters()
        # scalar variance bias parameter
        self.stdScalarbias = torch.nn.Parameter(
            torch.ones((), dtype=self.dtype, device=self.device)
        )
        register_parametrization(
            self, "stdScalarbias", ElementwiseSoftPlusParametrization()
        )

    # No need to change  _init_norm_and_bias, only _norm_and_bias
    def _norm_and_bias(self, data: torch.Tensor, parameters) -> torch.Tensor:
        """
        Apply normalization and add bias

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        parameters : torch.Tensor of shape (n_features, n_features)
            SPD mean used for normalization

        Returns
        -------
        data_transformed : torch.Tensor of shape (..., n_features, n_features)
            Transformed batch of SPD matrices
        """
        data_rescaled = self.geodesic_fun(
            parameters[0], data, self.stdScalarbias / parameters[1]
        )
        return self.transport_fun(data_rescaled, parameters[0], self.Covbias)

    def _handle_minibatch_std(self, std_scalar_batch: torch.Tensor) -> torch.Tensor:
        """
        Auxiliary function to handle var used for normalization with minibatch strategy
        """
        std_scalar = self.adaptive_std_fun(
            self.std_regularizer, std_scalar_batch, self.minibatch_momentum
        )
        with torch.no_grad():
            self.std_regularizer = std_scalar.detach()
        return std_scalar

    def adaptive_std_fun(
        self,
        running_std_scalar: torch.Tensor,
        std_scalar_batch: torch.Tensor,
        momentum: float,
    ) -> torch.Tensor:
        """ """
        std_scalar = torch.sqrt(
            (1 - momentum) * running_std_scalar**2 + momentum * std_scalar_batch**2
        )
        return std_scalar

    def _get_norm_parameters(
        self, data: torch.Tensor
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        """
        Get parameters used to normalize data

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        parameters : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and ()
            SPD mean and scalar std used for normalization

        parameters_batch : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and ()
            SPD mean and scalar std of data
            (different from mean in minibatch mode)

        data : torch.Tensor of shape (..., n_features, n_features)
            Original batch of SPD matrices
        """
        mean, mean_batch, data = super()._get_norm_parameters(data)
        std_batch = self.std_fun(data, mean)
        std = self.get_norm_std(std_batch)
        return (mean, std), (mean_batch, std_batch), data

    def _update_running_parameters(
        self,
        parameters: tuple[torch.Tensor, torch.Tensor],
        parameters_batch: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """
        Update running parameters

        Parameters
        ----------
        parameters : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and ()
            SPD mean and scalar std used for normalization

        parameters_batch : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and ()
            SPD mean and scalar std of the batch of data
        """
        super()._update_running_parameters(parameters[0], parameters_batch[0])
        self.running_std_scalar = self.adaptive_std_fun(
            self.running_std_scalar.to(parameters_batch[1].device),
            parameters_batch[1],
            self.momentum,
        )

    def _get_running_parameters(
        self, data: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Get running parameters for normalization in inference

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        running_parameters : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and ()
            Running mean and scalar std

        data : torch.Tensor of shape (..., n_features, n_features)
            Original batch of SPD matrices
        """
        return (self.running_mean, self.running_std_scalar), data

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return (
            f"BatchNormSPDMeanScalarVariance(\n"
            f"  n_features={self.n_features},\n"
            f"  mean_type={self.mean_type},\n"
            f"  mean_options={self.mean_options},\n"
            f"  momentum={self.momentum},\n"
            f"  mean_norm_only={self.mean_norm_only},\n"
            f"  norm_and_bias_mode={self.norm_and_bias_mode},\n"
            f"  norm_strategy={self.norm_strategy},\n"
            f"  minibatch_mode={self.minibatch_mode},\n"
            f"  minibatch_momentum={self.minibatch_momentum},\n"
            f"  minibatch_maxstep={self.minibatch_maxstep},\n"
            f"  parametrization={self.parametrization},\n"
            f"  parametrization_mode={self.parametrization_mode},\n"
            f"  n_steps_ref_update={self.n_steps_ref_update},\n"
            f"  device={self.device},\n"
            f"  dtype={self.dtype},\n"
            f")"
        )


def _ledoit_wolf_variance(data: torch.Tensor) -> torch.Tensor:
    """
    Diagonal of the Ledoit-Wolf covariance of the rows of data
    """
    return torch.diagonal(LedoitWolfCovariance.apply(data))


def _transport_fun_identity(
    tensor: torch.Tensor, current_reference: torch.Tensor, new_reference: torch.Tensor
) -> torch.Tensor:
    """
    Transport tensor function that directly returns tensor.
    """
    return tensor


def _rank_k_inv_sqrt_fun(eigvals: torch.Tensor, weight: float) -> torch.Tensor:
    """
    f(mu) = ((1 - weight + weight mu)^{-1/2} - (1 - weight)^{-1/2}) / mu,
    written without division by mu so that it is also defined at mu = 0
    """
    a, c = 1 - weight + weight * eigvals, 1 - weight
    return -weight / (a * math.sqrt(c) + c * torch.sqrt(a))


def _rank_k_inv_sqrt_deriv(eigvals: torch.Tensor, weight: float) -> torch.Tensor:
    """
    Derivative of _rank_k_inv_sqrt_fun
    """
    a, c = 1 - weight + weight * eigvals, 1 - weight
    h = a * math.sqrt(c) + c * torch.sqrt(a)
    return weight**2 * (math.sqrt(c) + c / (2 * torch.sqrt(a))) / h**2


class _RankKInvSqrtFactor(torch.autograd.Function):
    """
    f(G) for the Gram matrix G = Y^T Y, with f = _rank_k_inv_sqrt_fun, so that
    ((1 - weight) I + weight Y Y^T)^{-1/2} = (1 - weight)^{-1/2} I + Y f(Y^T Y) Y^T.
    G always has the eigenvalue 0 (centered Fisher vectors), possibly repeated:
    the backward uses eigh_operation_grad, which stays bounded in that case
    """

    @staticmethod
    def forward(ctx, gram: torch.Tensor, weight: float) -> torch.Tensor:
        eigvals, eigvecs = torch.linalg.eigh(gram)
        ctx.save_for_backward(eigvals, eigvecs)
        ctx.weight = weight
        return eigh_operation(
            eigvals, eigvecs, partial(_rank_k_inv_sqrt_fun, weight=weight)
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        eigvals, eigvecs = ctx.saved_tensors
        grad_input = eigh_operation_grad(
            grad_output,
            eigvals,
            eigvecs,
            partial(_rank_k_inv_sqrt_fun, weight=ctx.weight),
            partial(_rank_k_inv_sqrt_deriv, weight=ctx.weight),
        )
        return grad_input, None


def _rank_k_whitening_update(
    W: torch.Tensor, data_fisher_vec: torch.Tensor, weight: float
) -> torch.Tensor:
    """
    Update of a whitening matrix W of C (W C W^T = I) into a whitening matrix of
    (1 - weight) C + weight C_batch, with C_batch the sample covariance of data_fisher_vec.
    It is H^{-1/2} W, with H = (1 - weight) I + weight Y Y^T and
    Y = W S^T / sqrt(n_samples - 1), S the centered Fisher vectors.
    Only an eigendecomposition of the (n_samples, n_samples) matrix Y^T Y is needed.
    The result is R C'^{-1/2} with R orthogonal, not the symmetric C'^{-1/2}

    Parameters
    ----------
    W : torch.Tensor of shape (dim, dim)
        Whitening matrix of C

    data_fisher_vec : torch.Tensor of shape (n_samples, dim)
        Fisher vectors of the batch

    weight : float
        Weight of the batch covariance, in [0, 1)

    Returns
    -------
    W_new : torch.Tensor of shape (dim, dim)
        Whitening matrix of (1 - weight) C + weight C_batch
    """
    n_samples = data_fisher_vec.shape[-2]
    S = data_fisher_vec - data_fisher_vec.mean(dim=-2, keepdim=True)
    Y = W @ S.T / math.sqrt(n_samples - 1)
    F = _RankKInvSqrtFactor.apply(Y.T @ Y, weight)
    return W / math.sqrt(1 - weight) + Y @ (F @ (Y.T @ W))


def _skl_scalar_variance(
    data_fisher_vec: torch.Tensor,
    n_features: int,
    target: float = 1.0,
    n_iterations: int = 50,
) -> torch.Tensor:
    """
    Scalar variance v of centered Fisher vectors s_k of the symmetrized Kullback-Leibler divergence:
    the batch of Fisher vectors a * s_k, with a = (v / target)^{-1/2}, has dispersion target, i.e.,
    2 / (n_samples - 1) * sum_k l(G, R_G(a s_k)) = target, with l(G, x) = KL(x || G) + KL(G || x).
    With u_ki the eigenvalues of s_k as a symmetric matrix, it is the equation
    D(a^2) = 2 / (n_samples - 1) * sum_ki (sqrt(1 + a^2 u_ki^2) - 1) = target.
    For the affine-invariant and log-Euclidean metrics, the same definition gives v = tr(C_batch)
    for every target. Here, v depends on it.
    The multiplication by a keeps the batch mean, as the Fisher vectors a * s_k still sum to 0

    Parameters
    ----------
    data_fisher_vec : torch.Tensor of shape (n_samples, dim)
        Fisher vectors of the batch at its mean

    n_features : int
        Number of features

    target : float, optional
        Dispersion of the normalized batch. Default is 1

    n_iterations : int, optional
        Maximum number of Newton iterations. Default is 50

    Returns
    -------
    variance : torch.Tensor of shape ()
        Scalar variance
    """
    eigvals_sq = (
        torch.linalg.eigvalsh(SymCoordinatesToMatrix.apply(data_fisher_vec, n_features))
        ** 2
    )
    scale = 2 / (data_fisher_vec.shape[-2] - 1)

    def excess(t, e):
        # sqrt(1 + x) - 1 = x / (1 + sqrt(1 + x)), accurate for small x
        return scale * (t * e / (1 + torch.sqrt(1 + t * e))).sum() - target

    def slope(t, e):
        return scale * (e / (2 * torch.sqrt(1 + t * e))).sum()

    with torch.no_grad():
        # D is increasing and concave, and D(t) <= t tr(C_batch): started at
        # t = target / tr(C_batch), Newton's method increases towards the root
        t = 2 * target / (scale * eigvals_sq.sum())
        for _ in range(n_iterations):
            step = excess(t, eigvals_sq) / slope(t, eigvals_sq)
            t = t - step
            if step.abs() <= 1e-14 * t:
                break
        derivative = slope(t, eigvals_sq)
    # implicit function theorem: one more Newton step, with the gradient of D only
    return target / (t - excess(t, eigvals_sq) / derivative)


class BatchNormSPDMeanMultivariateVariance(BatchNormSPDBase):
    _FISHER_VEC_FUNS = {
        "affine_invariant": AffineInvariantLogCoordinates,
        "affine_invariant_gevd": AffineInvariantLogCoordinates,  # TODO make native function for gevd
        "log_euclidean": LogEuclideanLogCoordinates,
        "arithmetic": LeftKullbackLeiblerFisherVectorAffineInvariantCoordinates,
        "harmonic": RightKullbackLeiblerFisherVectorAffineInvariantCoordinates,
        "geometric_arithmetic_harmonic": SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates,
    }

    _TRANSPORT_TENSOR_FUNS = {
        "affine_invariant": AffineInvariantParallelTransportTangentTensor,
        "affine_invariant_gevd": AffineInvariantParallelTransportTangentTensor,  # TODO make native function for gevd
        "log_euclidean": _transport_fun_identity,
        "arithmetic": AffineInvariantParallelTransportTangentTensor,
        "harmonic": AffineInvariantParallelTransportTangentTensor,
        "geometric_arithmetic_harmonic": AffineInvariantParallelTransportTangentTensor,
    }

    _TRANSPORT_COORDINATES_FUNS = {
        "affine_invariant": AffineInvariantParallelTransportCoordinates,
        "affine_invariant_gevd": AffineInvariantParallelTransportCoordinates,  # TODO make native function for gevd
        "log_euclidean": _transport_fun_identity,
        "arithmetic": AffineInvariantParallelTransportCoordinates,
        "harmonic": AffineInvariantParallelTransportCoordinates,
        "geometric_arithmetic_harmonic": AffineInvariantParallelTransportCoordinates,
    }

    _EXP_COORDINATES_FUNS = {
        "affine_invariant": AffineInvariantExpCoordinates,
        "affine_invariant_gevd": AffineInvariantExpCoordinates,  # TODO make native function for gevd
        "log_euclidean": LogEuclideanExpCoordinates,
        "arithmetic": AffineInvariantExpCoordinates,
        "harmonic": AffineInvariantExpCoordinates,
        "geometric_arithmetic_harmonic": SymmetrizedKullbackLeiblerFisherVectorInverseMapCoordinates,
    }

    def __init__(
        self,
        n_features: int,
        mean_type: str = "affine_invariant",
        mean_options: dict | None = None,
        momentum: float = 0.01,
        mean_norm_only: bool = False,
        norm_and_bias_mode: str = "whitening",
        # norm_strategy: str = "classical",
        # minibatch_mode: str = "constant",
        # minibatch_momentum: float = 0.01,
        # minibatch_maxstep: int = 100,
        parametrization: str = "softplus",
        # parametrization_mode: str = "static",
        # n_steps_ref_update: int = 100,
        tensor_format: str = "diagonal",
        tensor_full_mode: str = "ledoit_wolf",
        tensor_adaptive_momentum: float = 0.1,
        tensor_shrinkage: float = 0.0,
        tensor_bias_format: str | None = None,
        tensor_bias_init: float | None = None,
        tensor_momentum: float | None = None,
        tensor_realign_every: int | None = None,
        tensor_scalar_mode: str = "unit",
        tensor_diagonal_mode: str = "sample",
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """
        Batch normalization layer for SPDnet relying on a SPD mean.
        Both the SPD mean and tangent variance are normalized

        Parameters
        ----------
        n_features : int
            Number of features

        mean_type : str, optional
            Choice of SPD mean. Default is "affine_invariant".
            Choices are: "affine_invariant", "log_euclidean",
            "arithmetic", "harmonic", "geometric_arithmetic_harmonic"

        mean_options : dict | None, optional
            Options for the SPD mean computation.
            For affine-invariant mean, one can typically set {'n_iterations': 5}.
            Currently, for others, no options available.
            Default is None

        momentum : float, optional
            Momentum for running mean and variance update.
            Default is 0.01

        mean_norm_only : bool, optional
            Whether to apply some bias or only perform normalization on the mean.
            The Fisher tensor is still both normalized and biased in that case.
            Default is False

        norm_and_bias_mode : str, optional
            How normalization and bias is applied. Default is "whitening"
            Choices are: "whitening", "parallel_transport"

        # norm_strategy : str, optional
        #     Strategy for normalization.
        #     Default is "classical".
        #     Choices are: "classical" and "minibatch"
        #     NOT IMPLEMENTED YET HERE
        #
        # minibatch_mode : str, optional
        #     How the minibatch momentum behaves during the training.
        #     Default is "constant".
        #     Choices are: "constant", "decay", "growth"
        #     NOT IMPLEMENTED YET HERE
        #
        # minibatch_momentum : float, optional
        #     Momentum for mean regularization in minibatch normalization strategy.
        #     If minibatch_mode is "decay", this momentum corresponds to the minimum momentum that is reached.
        #     If minibatch_mode is "growth", this momentum corresponds to the initial momentum.
        #     Default is 0.01
        #     NOT IMPLEMENTED YET HERE
        #
        # minibatch_maxstep : int, optional
        #     If minibatch_mode is "decay" or "growth", this is the training step at which the minibatch momentum
        #     attains its final value.
        #     Default is 100
        #     NOT IMPLEMENTED YET HERE

        parametrization : str, optional
            Parametrization to apply on covariance bias.
            Default is "softplus".
            Choices are: "softplus", "exp"

        # parametrization_mode : str, optional
        #     Parametrization mode.
        #     Default is "static".
        #     Choices are: "static" and "dynamic"
        #     NOT IMPLEMENTED YET HERE
        #
        # n_steps_ref_update : int, optional
        #     If parametrization_mode is "dynamic",
        #     number of steps in between each reference point update.
        #     Default is 100
        #     NOT IMPLEMENTED YET HERE

        tensor_format : str, optional
            Default is "diagonal"
            Choices are "diagonal", "full" and "scalar".
            "scalar": the Fisher vectors are divided by sqrt(v / dim), with v the scalar variance:
            the trace of their covariance ("affine_invariant", "log_euclidean"), or the one of
            tensor_scalar_mode ("geometric_arithmetic_harmonic"). The scalar variance used in training is
            (1 - tensor_adaptive_momentum) * v + tensor_adaptive_momentum * v_batch,
            with v the running one (1: the batch alone)

        tensor_full_mode : str, optional
            Default is "ledoit_wolf"
            Choices are "ledoit_wolf", "adaptive", "adaptive_running" and "sqrt".
            With "adaptive_running" and "sqrt", the covariance tensor used in training is
            (1 - tensor_adaptive_momentum) * C + tensor_adaptive_momentum * C_batch,
            with C the running covariance tensor transported to the batch mean.
            "sqrt" stores and updates a whitening matrix of C instead of C,
            without (dim, dim) eigenvalue decomposition (see _rank_k_whitening_update).
            For all full modes, the running parameters are initialized on the first batch
            and, during the first batches, updated with a step larger than momentum
            (see _init_running_full)

        tensor_adaptive_momentum : float, optional
            Weight of the batch covariance tensor in "adaptive", "adaptive_running" and "sqrt",
            and of the batch scalar variance with tensor_format="scalar".
            Default is 0.1

        tensor_shrinkage : float, optional
            Full format only, except "sqrt": weight theta of the scalar normalization. The normalization
            matrix C^(-1/2) of the covariance tensor C becomes (1 - theta) * C^(-1/2) + theta * (tr(C) / dim)^(-1/2) * I,
            from the whitening (theta = 0) to the scalar normalization (theta = 1, without eigenvalue decomposition).
            "sqrt" has no shrinkage: its whitening matrix is Q C^(-1/2), with an orthogonal Q that drifts during
            training, and Q cannot be removed without eigenvalue decomposition.
            Default is 0.0

        tensor_bias_format : str, optional
            Format of the tensor bias T. Default is None: the one of tensor_format, "full" if it is "scalar".
            Choices are "scalar", "diagonal", "kronecker" and "full".
            "kronecker": T is the symmetric Kronecker product of A with itself, vech(Z) -> vech(A Z A),
            with A a SPD matrix of shape (n_features, n_features)

        tensor_bias_init : float, optional
            Initial tensor bias T = tensor_bias_init * I.
            Default is None: 1 with tensor_format="diagonal", 1 / sqrt(dim) otherwise

        tensor_momentum : float, optional
            Momentum for the running covariance tensor (or scalar variance) update.
            Default is None: momentum

        tensor_realign_every : int, optional
            "sqrt" mode: number of batches between two realignments of the whitening matrix, which becomes
            symmetric again, as the one of "adaptive_running". Default is None: never

        tensor_scalar_mode : str, optional
            Scalar variance of tensor_format="scalar" for the mean "geometric_arithmetic_harmonic".
            "unit" and "dim": solution of the dispersion equation of the divergence, such that the Fisher
            vectors divided by sqrt(v), respectively by sqrt(v / dim), have dispersion 1, respectively dim
            (see _skl_scalar_variance). "trace": trace of their covariance, as for the other means.
            Default is "unit"

        tensor_diagonal_mode : str, optional
            Variances of tensor_format="diagonal": "sample", the ones of the batch, or "ledoit_wolf",
            the diagonal of the Ledoit-Wolf estimate of their covariance, i.e., the variances of
            the batch shrunk towards their mean. Default is "sample"

        device: torch.device, optional
            Device on which to store the parameters.
            Default is torch.device("cpu")

        dtype : torch.dtype, optional
            Data type of the layer.
            Default is torch.float64
        """
        self.dim = n_features * (n_features + 1) // 2

        self._check_choice(
            "tensor_format", tensor_format, ("diagonal", "full", "scalar")
        )
        self.tensor_format = tensor_format
        if tensor_format == "scalar" and mean_type in ("arithmetic", "harmonic"):
            raise ValueError(
                f"tensor_format='scalar' is not available with {mean_type}"
            )
        if tensor_bias_format is None:
            tensor_bias_format = "full" if tensor_format == "scalar" else tensor_format
        self._check_choice(
            "tensor_bias_format",
            tensor_bias_format,
            ("scalar", "diagonal", "kronecker", "full"),
        )
        self.tensor_bias_format = tensor_bias_format
        if tensor_bias_init is None:
            tensor_bias_init = 1.0 if tensor_format == "diagonal" else self.dim**-0.5
        assert tensor_bias_init > 0, "tensor_bias_init must be positive"
        self.tensor_bias_init = tensor_bias_init
        self.tensor_momentum = tensor_momentum
        self._check_choice(
            "tensor_scalar_mode", tensor_scalar_mode, ("unit", "dim", "trace")
        )
        self.tensor_scalar_mode = tensor_scalar_mode
        self._check_choice(
            "tensor_diagonal_mode", tensor_diagonal_mode, ("sample", "ledoit_wolf")
        )
        self.tensor_diagonal_mode = tensor_diagonal_mode
        full_modes = ["ledoit_wolf", "adaptive", "adaptive_running", "sqrt"]
        assert tensor_full_mode in full_modes, (
            f"expected tensor_full_mode in {full_modes}, got {tensor_full_mode}"
        )
        self.tensor_full_mode = tensor_full_mode
        self.is_sqrt = tensor_format == "full" and tensor_full_mode == "sqrt"
        assert tensor_realign_every is None or (
            self.is_sqrt and tensor_realign_every > 0
        ), (
            'tensor_realign_every is a positive number of batches, for tensor_full_mode="sqrt"'
        )
        self.tensor_realign_every = tensor_realign_every
        # "sqrt": a batch weight 1 would leave nothing to update (division by 0)
        assert 0 < tensor_adaptive_momentum <= 1 and (
            not self.is_sqrt or tensor_adaptive_momentum < 1
        ), "expected tensor_adaptive_momentum in (0, 1], and < 1 in sqrt mode"
        self.tensor_adaptive_momentum = tensor_adaptive_momentum
        assert tensor_shrinkage == 0.0 or (
            tensor_format == "full" and not self.is_sqrt
        ), (
            "tensor_shrinkage is only available with tensor_format='full', except in sqrt mode"
        )
        assert 0 <= tensor_shrinkage <= 1, "tensor_shrinkage must be in [0, 1]"
        self.tensor_shrinkage = tensor_shrinkage

        super().__init__(
            n_features=n_features,
            mean_type=mean_type,
            mean_options=mean_options,
            momentum=momentum,
            mean_norm_only=mean_norm_only,
            norm_and_bias_mode=norm_and_bias_mode,
            norm_strategy="classical",
            # minibatch_mode=minibatch_mode,
            # minibatch_momentum=minibatch_momentum,
            # minibatch_maxstep=minibatch_maxstep,
            parametrization=parametrization,
            parametrization_mode="static",
            # n_steps_ref_update=n_steps_ref_update,
            device=device,
            dtype=dtype,
        )

    def _init_norm_parameters(self) -> None:
        # init mean stuffs
        super()._init_norm_parameters()
        # init tensor
        # to compute Fisher vectors
        self.fisher_vec_fun = self._FISHER_VEC_FUNS[self.mean_type]
        # to compute variance or covariance of Fisher vectors
        if self.tensor_format == "diagonal":
            self.transport_tensor_fun = _transport_fun_identity
            self.var_fun = (
                SampleVariance.apply
                if self.tensor_diagonal_mode == "sample"
                else _ledoit_wolf_variance
            )
            self.get_norm_var = self.get_norm_var_identity
            # set running tensor
            self.register_buffer(
                "running_covTensor",
                torch.ones((self.dim,), dtype=self.dtype, device=self.device),
            )
        elif self.tensor_format == "scalar":
            self.transport_tensor_fun = _transport_fun_identity
            self.var_fun = self._scalar_variance
            self.get_norm_var = self.get_norm_var_adaptive_running
            # set running scalar variance
            self.register_buffer(
                "running_covTensor",
                torch.tensor(1.0, dtype=self.dtype, device=self.device),
            )
        elif self.tensor_format == "full":
            # select tensor transport function
            if self.norm_and_bias_mode == "whitening":
                self.transport_tensor_fun = _transport_fun_identity
            elif self.norm_and_bias_mode == "parallel_transport":
                self.transport_tensor_fun = self._TRANSPORT_TENSOR_FUNS[self.mean_type]
            # select covariance tensor estimator
            if self.tensor_full_mode == "ledoit_wolf":
                self.var_fun = LedoitWolfCovariance.apply
                self.get_norm_var = self.get_norm_var_identity
            elif self.tensor_full_mode == "adaptive":
                self.var_fun = SampleCovariance.apply
                self.get_norm_var = self.get_norm_var_adaptive
                self.register_buffer(
                    "previous_mean",
                    torch.eye(self.n_features, dtype=self.dtype, device=self.device),
                )
                self.register_buffer(
                    "CovTensor_adaptive",
                    torch.eye(self.dim, dtype=self.dtype, device=self.device),
                )
            elif self.tensor_full_mode == "adaptive_running":
                self.var_fun = SampleCovariance.apply
                self.get_norm_var = self.get_norm_var_adaptive_running
            elif self.tensor_full_mode == "sqrt":
                # the update needs the Fisher vectors, not their covariance
                self.var_fun = _identity
                self.get_norm_var = self.get_norm_var_sqrt
                # running whitening matrix, stored as (running_rotation, running_whiteTensor),
                # see _tensor_norm_white
                self.register_buffer(
                    "running_whiteTensor",
                    torch.eye(self.dim, dtype=self.dtype, device=self.device),
                )
                self.register_buffer(
                    "running_rotation",
                    torch.eye(self.n_features, dtype=self.dtype, device=self.device),
                )
            # set running tensor
            if not self.is_sqrt:
                self.register_buffer(
                    "running_covTensor",
                    torch.eye(self.dim, dtype=self.dtype, device=self.device),
                )
        if self.tensor_format != "diagonal":
            # for the warm-up: number of batches seen and number of batches
            # given to the initial running covariance tensor (set on the first batch)
            self.register_buffer(
                "num_batches_tracked", torch.tensor(0, device=self.device)
            )
            self.register_buffer("prior_batches", torch.tensor(0, device=self.device))

    def _init_running_full(
        self, data_fisher_vec: torch.Tensor, mean: torch.Tensor
    ) -> None:
        """
        Initialize running parameters on the first batch (full and scalar tensor formats).
        The running mean is the batch mean and the running covariance tensor is m0 * I,
        with m0 = tr(C_batch) / dim, counted as n0 = ceil(dim / (n_samples - 1)) batches.
        Afterwards, at batch b, the running mean is updated with step max(momentum, 1 / b),
        the running covariance tensor with step max(momentum, 1 / (b + n0)),
        and the "adaptive" tensor with step max(tensor_adaptive_momentum, 1 / (b + n0))
        """
        n_samples = data_fisher_vec.shape[-2]
        self.prior_batches.fill_(math.ceil(self.dim / max(n_samples - 1, 1)))
        m0 = self._scalar_variance(data_fisher_vec) / self.dim
        eye = torch.eye(self.dim, dtype=self.dtype, device=mean.device)
        self.running_mean = mean.clone()
        if self.is_sqrt:
            self.running_whiteTensor = eye / torch.sqrt(m0)
        elif self.tensor_format == "scalar":
            self.running_covTensor = m0 * self.dim
        else:
            self.running_covTensor = m0 * eye
        if hasattr(self, "CovTensor_adaptive"):
            self.CovTensor_adaptive = m0 * eye
            self.previous_mean = mean.clone()

    def _scalar_variance(self, data_fisher_vec: torch.Tensor) -> torch.Tensor:
        """
        Scalar variance of Fisher vectors (see tensor_format="scalar")
        """
        if (
            self.tensor_format == "scalar"
            and self.mean_type == "geometric_arithmetic_harmonic"
            and self.tensor_scalar_mode != "trace"
        ):
            target = 1.0 if self.tensor_scalar_mode == "unit" else float(self.dim)
            return _skl_scalar_variance(data_fisher_vec, self.n_features, target)
        return SampleVariance.apply(data_fisher_vec).sum()

    def get_norm_var_identity(
        self, CovTensor_batch: torch.Tensor, mean: torch.Tensor
    ) -> torch.Tensor:
        """
        Auxiliary function
        """
        return CovTensor_batch

    def get_norm_var_adaptive(
        self, CovTensor_batch: torch.Tensor, mean: torch.Tensor
    ) -> torch.Tensor:
        """
        Auxiliary function for computing adaptive covariance tensor of Fisher vectors
        """
        n_batches = self.num_batches_tracked.item() + 1 + self.prior_batches.item()
        step = max(self.tensor_adaptive_momentum, 1 / n_batches)
        CovTensor = (1 - step) * self.transport_tensor_fun(
            self.CovTensor_adaptive, self.previous_mean, mean
        ) + step * CovTensor_batch
        with torch.no_grad():
            self.CovTensor_adaptive = CovTensor.detach()
            self.previous_mean = mean.detach()
        return CovTensor

    def get_norm_var_adaptive_running(
        self, CovTensor_batch: torch.Tensor, mean: torch.Tensor
    ) -> torch.Tensor:
        """
        Auxiliary function for computing adaptive covariance tensor of Fisher vectors,
        with the running covariance tensor as memory
        """
        return (1 - self.tensor_adaptive_momentum) * self.transport_tensor_fun(
            self.running_covTensor, self.running_mean, mean
        ) + self.tensor_adaptive_momentum * CovTensor_batch

    def _transport_rotation(
        self, reference_point: torch.Tensor, new_point: torch.Tensor
    ) -> torch.Tensor:
        """
        Orthogonal matrix Q such that the transport of the covariance tensor
        from reference_point to new_point acts on coordinates as vech(Z) -> vech(Q Z Q^T)
        """
        if self.transport_tensor_fun is _transport_fun_identity:
            return torch.eye(self.n_features, dtype=self.dtype, device=new_point.device)
        return AffineInvariantParallelTransportTransformationCoordinates(
            reference_point, new_point
        )

    def get_norm_var_sqrt(
        self, data_fisher_vec: torch.Tensor, mean: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Auxiliary function for computing the whitening matrix of the adaptive covariance
        tensor of Fisher vectors, with the running covariance tensor as memory.
        It is returned as (P, M), see _tensor_norm_white
        """
        P = self._transport_rotation(self.running_mean, mean) @ self.running_rotation
        data_fisher_vec_ref = sym_kron_coordinates_action(data_fisher_vec, P.T)
        M = _rank_k_whitening_update(
            self.running_whiteTensor, data_fisher_vec_ref, self.tensor_adaptive_momentum
        )
        return P, M

    def _init_bias_parameters(self) -> None:
        """
        Initialize bias parameters
        """
        # init cov bias from parent class
        super()._init_bias_parameters()
        # init tensor bias, T = tensor_bias_init * I. With I / sqrt(dim), the
        # normalized Fisher vectors have total variance 1 (as with
        # BatchNormSPDMeanScalarVariance) instead of dim, which makes the outputs
        # too spread for large dim (LogEig fails)
        options = {"dtype": self.dtype, "device": self.device}
        if self.tensor_bias_format == "scalar":
            bias = torch.tensor(self.tensor_bias_init, **options)
            self.tensor_parametrization = ElementwiseSoftPlusParametrization()
        elif self.tensor_bias_format == "diagonal":
            bias = torch.full((self.dim,), self.tensor_bias_init, **options)
            self.tensor_parametrization = ElementwiseSoftPlusParametrization()
        elif self.tensor_bias_format == "kronecker":
            # vech(Z) -> vech(A Z A) with A = sqrt(tensor_bias_init) I
            bias = math.sqrt(self.tensor_bias_init) * torch.eye(
                self.n_features, **options
            )
            self.tensor_parametrization = SPDParametrization(
                self.n_features, mapping="softplus"
            )
        elif self.tensor_bias_format == "full":
            bias = self.tensor_bias_init * torch.eye(self.dim, **options)
            self.tensor_parametrization = SPDParametrization(
                self.dim, mapping="softplus"
            )
        self.Tensorbias = torch.nn.Parameter(bias)
        register_parametrization(self, "Tensorbias", self.tensor_parametrization)

    def _init_norm_and_bias(self) -> None:
        """
        Initialize norm and bias functions
        """
        if self.tensor_format == "diagonal":
            self.tensor_norm_fun = self._tensor_norm_diagonal
        elif self.tensor_format == "scalar":
            self.tensor_norm_fun = self._tensor_norm_scalar
        elif self.tensor_format == "full":
            # "sqrt": the normalization parameter is already a whitening matrix
            self.tensor_norm_fun = (
                self._tensor_norm_white if self.is_sqrt else self._tensor_norm_full
            )
        if self.tensor_format == "diagonal" or self.norm_and_bias_mode == "whitening":
            self.coordinates_transport_fun = _transport_fun_identity
        elif self.norm_and_bias_mode == "parallel_transport":
            self.coordinates_transport_fun = self._TRANSPORT_COORDINATES_FUNS[
                self.mean_type
            ]
        self.tensor_bias_fun = {
            "scalar": self._tensor_bias_diagonal,
            "diagonal": self._tensor_bias_diagonal,
            "kronecker": self._tensor_bias_kronecker,
            "full": self._tensor_bias_full,
        }[self.tensor_bias_format]
        self.coordinates_to_SPD_fun = self._EXP_COORDINATES_FUNS[self.mean_type]

    def _tensor_norm_diagonal(
        self, data: torch.Tensor, CovTensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalize Fisher vectors with diagonal tensor
        """
        return data / torch.sqrt(CovTensor)

    def _tensor_norm_scalar(
        self, data: torch.Tensor, variance: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalize Fisher vectors with their scalar variance
        """
        return data / torch.sqrt(variance / self.dim)

    def _tensor_norm_full(
        self, data: torch.Tensor, CovTensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalize Fisher vectors with full tensor
        """
        if self.tensor_shrinkage == 0.0:
            return data @ InvSqrtmSPD.apply(CovTensor).T
        data_scalar = data / torch.sqrt(torch.trace(CovTensor) / self.dim)
        if self.tensor_shrinkage == 1.0:
            return data_scalar
        return (1 - self.tensor_shrinkage) * data @ InvSqrtmSPD.apply(
            CovTensor
        ).T + self.tensor_shrinkage * data_scalar

    def _tensor_norm_white(
        self,
        data: torch.Tensor,
        WhiteTensor: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """
        Normalize Fisher vectors with the whitening matrix T_P M T_P^T, with WhiteTensor = (P, M)
        and T_P the action vech(Z) -> vech(P Z P^T) of the orthogonal matrix P
        """
        P, M = WhiteTensor
        data_ref = sym_kron_coordinates_action(data, P.T)
        return sym_kron_coordinates_action(data_ref @ M.T, P)

    def _tensor_bias_diagonal(
        self, data: torch.Tensor, Tensorbias: torch.Tensor
    ) -> torch.Tensor:
        """
        Bias Fisher vectors with diagonal tensor (or scalar)
        """
        return Tensorbias * data

    def _tensor_bias_kronecker(
        self, data: torch.Tensor, Tensorbias: torch.Tensor
    ) -> torch.Tensor:
        """
        Bias Fisher vectors with the symmetric Kronecker product of Tensorbias with itself
        """
        return SymKronCoordinatesAction.apply(data, Tensorbias)

    def _tensor_bias_full(
        self, data: torch.Tensor, Tensorbias: torch.Tensor
    ) -> torch.Tensor:
        """
        Bias Fisher vectors with full tensor
        """
        return data @ Tensorbias.T

    def _get_norm_parameters(
        self, data: torch.Tensor
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        """
        Get parameters used to normalize data

        Parameters
        ----------
        data : torch.Tensor of shape (..., n_features, n_features)
            Batch of SPD matrices

        Returns
        -------
        mean : torch.Tensor of shape (n_features, n_features)
            SPD mean used for normalization

        mean_batch : torch.Tensor of shape (n_features, n_features)
            SPD mean of data
            (different from mean in minibatch mode)
        """
        # get mean
        mean_batch = self.mean_fun(data)
        mean = self.get_norm_mean(mean_batch)
        # compute Fisher vectors
        data_fisher_vec = self.fisher_vec_fun(data, mean)
        if self.tensor_format != "diagonal" and self.num_batches_tracked == 0:
            with torch.no_grad():
                self._init_running_full(data_fisher_vec, mean)
        # compute CovTensor
        covtensor_batch = self.var_fun(data_fisher_vec)
        covtensor = self.get_norm_var(covtensor_batch, mean)
        return (mean, covtensor), (mean_batch, covtensor_batch), data_fisher_vec

    def _update_running_parameters(
        self,
        parameters: tuple[torch.Tensor, torch.Tensor],
        parameters_batch: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """
        Update running parameters

        Parameters
        ----------
        parameters : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and (dim,) or (dim, dim)
            SPD mean and covariance tensor used for normalization
            (whitening matrix as (P, M) in "sqrt" mode)

        parameters_batch : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and (dim,) or (dim, dim)
            SPD mean and covariance tensor of the batch of data
            (Fisher vectors of shape (n_samples, dim) in "sqrt" mode)
        """
        # None: the current value of momentum, which can change after the initialization
        step_mean = self.momentum
        tensor_momentum = (
            self.momentum if self.tensor_momentum is None else self.tensor_momentum
        )
        step = tensor_momentum
        if self.tensor_format != "diagonal":
            # warm-up, see _init_running_full
            n_batches = self.num_batches_tracked.item() + 1
            step_mean = max(self.momentum, 1 / n_batches)
            step = max(tensor_momentum, 1 / (n_batches + self.prior_batches.item()))
            self.num_batches_tracked += 1
        # detach: with step 1, the geometric_arithmetic_harmonic curve returns
        # the batch mean itself, with its graph
        new_running_mean = self.geodesic_fun(
            self.running_mean.to(parameters_batch[0].device),
            parameters_batch[0].detach(),
            step_mean,
        )
        if self.is_sqrt:
            # update at the batch mean, in the reference frame of running_whiteTensor,
            # then transport to the new running mean, which only changes running_rotation
            if step >= 1:
                raise ValueError(
                    "the sqrt mode needs a step below 1, as a batch covariance can be singular. "
                    "To re-estimate the statistics, see nn.batchnorm_statistics.reestimate"
                )
            P = parameters[1][0]
            data_fisher_vec_ref = sym_kron_coordinates_action(parameters_batch[1], P.T)
            self.running_whiteTensor = _rank_k_whitening_update(
                self.running_whiteTensor, data_fisher_vec_ref, step
            )
            R = self._transport_rotation(parameters[0], new_running_mean) @ P
            # orthogonal polar factor, against the accumulation of rounding errors
            U, _, Vh = torch.linalg.svd(R)
            self.running_rotation = U @ Vh
            if (
                self.tensor_realign_every is not None
                and self.num_batches_tracked % self.tensor_realign_every == 0
            ):
                # M = R S is replaced by S = (M^T M)^{1/2}, without changing the covariance
                eigvals, eigvecs = torch.linalg.eigh(
                    self.running_whiteTensor.T @ self.running_whiteTensor
                )
                self.running_whiteTensor = (
                    eigvecs * torch.sqrt(eigvals.clamp(min=0))
                ) @ eigvecs.T
        else:
            self.running_covTensor = (1 - step) * self.transport_tensor_fun(
                self.running_covTensor, self.running_mean, new_running_mean
            ) + step * self.transport_tensor_fun(
                parameters_batch[1], parameters[0], new_running_mean
            )
        self.running_mean = new_running_mean

    def _get_running_parameters(
        self, data: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Get running parameters
        """
        running_mean = self.running_mean
        running_covTensor = (
            (self.running_rotation, self.running_whiteTensor)
            if self.is_sqrt
            else self.running_covTensor
        )
        # compute Fisher vectors
        data_fisher_vec = self.fisher_vec_fun(data, running_mean)
        return (running_mean, running_covTensor), data_fisher_vec

    def _norm_and_bias(self, data: torch.Tensor, parameters) -> torch.Tensor:
        """
        Normalize and bias data with parameters
        """
        # data are already Fisher vectors at parameters[0]
        # normalize metric tensor
        data_tensor_norm = self.tensor_norm_fun(data, parameters[1])
        # transport coordinates to tangent space of Covbias
        data_tensor_norm_transp = self.coordinates_transport_fun(
            data_tensor_norm, parameters[0], self.Covbias
        )
        # bias tensor metric
        data_transp_bias = self.tensor_bias_fun(
            data_tensor_norm_transp, self.Tensorbias
        )
        # send back to SPD manifold
        return self.coordinates_to_SPD_fun(data_transp_bias, self.Covbias)

    def _post_optimizer_hook(
        self, optimizer: torch.optim.Optimizer, *args, **kwargs
    ) -> None:
        raise NotImplementedError(
            "Not implemented yet. You should not have been able to reach this though."
        )


class BatchNormSPDDomain(nn.Module):
    _BIAS_MODES = ("shared", "domain")

    def __init__(
        self,
        batchnorm: BatchNormSPDBase,
        n_domains: int,
        bias_mode: str = "shared",
    ) -> None:
        """
        Domain-specific batch normalization for SPDnet.
        Each domain has its own copy of a BatchNormSPD layer, hence its own running statistics.
        Each batch is split by domain, and each part is normalized by the layer of its domain.

        Parameters
        ----------
        batchnorm : BatchNormSPDBase
            Batch normalization layer copied for each domain,
            e.g., BatchNormSPDMeanMultivariateVariance(n_features)

        n_domains : int
            Number of domains. Domains are labelled 0, ..., n_domains - 1

        bias_mode : str, optional
            "shared": all domains use the bias parameters of domain 0.
            "domain": each domain has its own bias parameters.
            Default is "shared"
        """
        super().__init__()
        assert bias_mode in self._BIAS_MODES, (
            f"bias_mode must be in {self._BIAS_MODES}, got {bias_mode}"
        )
        self.n_domains = n_domains
        self.bias_mode = bias_mode

        # the reference point of a dynamic parametrization would be updated
        # separately by each domain
        assert not batchnorm.is_dynamic, (
            "BatchNormSPDDomain only supports the static parametrization mode"
        )
        self.batchnorms = nn.ModuleList(
            [copy.deepcopy(batchnorm) for _ in range(n_domains)]
        )
        # domains seen in training: the others have no running statistics
        self.register_buffer("domains_seen", torch.zeros(n_domains, dtype=torch.bool))
        if self.bias_mode == "shared":
            # bias parameters are parametrized (see _init_bias_parameters):
            # sharing the parametrization shares the parameter
            parametrizations = getattr(self.batchnorms[0], "parametrizations", {})
            for batchnorm_domain in self.batchnorms[1:]:
                for name in parametrizations:
                    batchnorm_domain.parametrizations[name] = parametrizations[name]

    def forward(self, data: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the BatchNormSPDDomain layer.
        In training, each domain present in the batch needs at least 2 samples.
        In inference, each domain must have been seen in training

        Parameters
        ----------
        data : torch.Tensor of shape (n_samples, n_features, n_features)
            Batch of SPD matrices

        domains : torch.Tensor of shape (n_samples,)
            Domain of each SPD matrix (integers in 0, ..., n_domains - 1)

        Returns
        -------
        data_transformed : torch.Tensor of shape (n_samples, n_features, n_features)
            Batch of transformed (normalized then biased) SPD matrices
        """
        assert domains is not None and domains.shape == data.shape[:1], (
            "domains must give the domain of each SPD matrix"
        )
        assert domains.min() >= 0 and domains.max() < self.n_domains, (
            f"domains must be in 0, ..., {self.n_domains - 1}"
        )
        data_transformed = torch.empty_like(data)
        for domain in torch.unique(domains).tolist():
            mask = domains == domain
            assert not self.training or mask.sum() >= 2, (
                f"domain {domain} has a single sample in this training batch"
            )
            assert self.training or self.domains_seen[domain], (
                f"domain {domain} was not seen in training"
            )
            if self.training:
                self.domains_seen[domain] = True
            data_transformed[mask] = self.batchnorms[domain](data[mask])
        return data_transformed

    def __repr__(self) -> str:
        """
        Representation of the layer

        Returns
        -------
        str
            Representation of the layer
        """
        return (
            f"BatchNormSPDDomain(\n"
            f"  n_domains={self.n_domains},\n"
            f"  bias_mode={self.bias_mode},\n"
            f"  batchnorm={self.batchnorms[0]},\n"
            f")"
        )

    def __str__(self) -> str:
        """
        String representation of the layer

        Returns
        -------
        str
            String representation of the layer
        """
        return self.__repr__()
