from functools import partial

import math
from abc import ABC, abstractmethod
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
    SymmetrizedKullbackLeiblerExpCoordinates,
    SymmetrizedKullbackLeiblerFisherVectorAffineInvariantCoordinates,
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
from yetanotherspdnet.functions.spd_linalg import InvSqrtmSPD

from ..functions.spd_geometries.affine_invariant import (
    AffineInvariantCoordinatesTransport,
    AffineInvariantExpCoordinates,
    AffineInvariantGeodesic,
    AffineInvariantLogCoordinates,
    AffineInvariantMean,
    AffineInvariantParallelTransport,
    AffineInvariantParallelTransportCoordinates,
    AffineInvariantParallelTransportTangentTensor,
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
        norm_only: bool = False,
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

        norm_only : bool, optional
            Whether to apply some bias or only perform normalization.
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
        self.norm_only = norm_only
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

        if self.norm_only:
            # no bias parameters, so no init of them
            # no bias, also ensure not entering _post_optimizer_hook
            self.is_dynamic = False
            self._init_neutral_bias()
        else:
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

    @abstractmethod
    def _init_neutral_bias(self) -> None:
        """
        Set bias parameters as neutral parameters.
        They need to be constant, i.e. require_grad must be False
        """

    @abstractmethod
    def _init_bias_parameters(self) -> None:
        """
        Initialize bias parameters and their parametrization
        """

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
            f"  norm_only={self.norm_only},\n"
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
        norm_only: bool = False,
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

        norm_only : bool, optional
            Whether to apply some bias or only perform normalization.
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
            norm_only=norm_only,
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

    def _init_neutral_bias(self) -> None:
        """
        Set bias parameters as neutral parameters
        """
        self.Covbias = torch.eye(
            self.n_features, dtype=self.dtype, device=self.device, requires_grad=False
        )

    def _init_bias_parameters(self) -> None:
        """
        Initialize bias parameters and their parametrization
        """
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
            f"  norm_only={self.norm_only},\n"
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
        norm_only: bool = False,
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

        norm_only : bool, optional
            Whether to apply some bias or only perform normalization.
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
            norm_only=norm_only,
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

    def _init_neutral_bias(self) -> None:
        """
        Set bias parameters as neutral parameters
        """
        # init cov neutral bias from parent class
        super()._init_neutral_bias()
        # scalar variance bias to 1
        self.stdScalarbias = torch.ones(
            (), dtype=self.dtype, device=self.device, requires_grad=False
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
            f"  norm_only={self.norm_only},\n"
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


def _transport_fun_identity(
    tensor: torch.Tensor, current_reference: torch.Tensor, new_reference: torch.Tensor
) -> torch.Tensor:
    """
    Transport tensor function that directly returns tensor.
    """
    return tensor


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

    # Return maps: inverse of the Fisher vector maps above, so that a batch with
    # Fisher vectors z at Covbias is mapped back to SPD matrices with Fisher vectors z.
    _EXP_COORDINATES_FUNS = {
        "affine_invariant": AffineInvariantExpCoordinates,
        "affine_invariant_gevd": AffineInvariantExpCoordinates,  # TODO make native function for gevd
        "log_euclidean": LogEuclideanExpCoordinates,
        # TODO: the left/right KL Fisher vectors are affine in X (resp. X^{-1}), their exact
        # inverses are not defined on all coordinates. The AI exponential is kept for now.
        "arithmetic": AffineInvariantExpCoordinates,
        "harmonic": AffineInvariantExpCoordinates,
        "geometric_arithmetic_harmonic": SymmetrizedKullbackLeiblerExpCoordinates,
    }

    def __init__(
        self,
        n_features: int,
        mean_type: str = "affine_invariant",
        mean_options: dict | None = None,
        momentum: float = 0.01,
        # norm_only: bool = False,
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
        tensor_diagonal_mode: str = "batch",
        tensor_direct_step: float | None = None,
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

        # norm_only : bool, optional
        #     Whether to apply some bias or only perform normalization.
        #     Default is False
        #     NOT IMPLEMENTED HERE YET, TO RESTRUCTURE ANYWAY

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
            Choices are "diagonal" and "full"

        tensor_full_mode : str, optional
            Default is "ledoit_wolf"
            Choices are "ledoit_wolf", "adaptive", "online" and "direct".
            - "ledoit_wolf": shrunk batch covariance, running covariance for inference.
            - "adaptive": moving average attached to the previous batch mean,
              running covariance for inference.
            - "online": same as "adaptive", but the memory is the running covariance,
              so there is a single state (running mean, running covariance).
              In training, the running covariance is transported to the batch mean and
              regularizes the batch covariance (weight tensor_adaptive_momentum on the batch).
              The running covariance is updated as in the other modes (step momentum).
            - "direct": same as "online", but the state is an estimate X of the inverse
              square root C^{-1/2} (no eigendecomposition). X is transported to the batch
              mean, and one step of X <- X - step * sym((X C_batch X - I) X) gives
              the normalization (step tensor_adaptive_momentum / 2, gradients flow through
              C_batch) and the new state (step tensor_direct_step, then transported to the
              new running mean).

        tensor_adaptive_momentum : float, optional
            Default is 0.1
            Weight of the batch statistics in training for the "adaptive", "online"
            and "direct" modes (the memory acts as a regularizer of the batch estimate).

        tensor_diagonal_mode : str, optional
            Used when tensor_format is "diagonal". Default is "batch".
            Choices are "batch" (batch variances) and "online"
            (moving average of the variances with step momentum, single state as in "online").

        tensor_direct_step : float | None, optional
            Step of the running update of the "direct" mode. Default is None, which means
            momentum / 2: then the slowest modes of X have the same memory as the running
            covariance. In the "online" and "direct" modes, the running steps are
            max(momentum, 1 / (b + n0)) (resp. max(tensor_direct_step, 1 / (2 (b + n0)))) at
            batch b, with n0 = ceil(dim / (batch size - 1)), and the running mean step is
            max(momentum, 1 / b): a warm-up that averages the first batches.

        device: torch.device, optional
            Device on which to store the parameters.
            Default is torch.device("cpu")

        dtype : torch.dtype, optional
            Data type of the layer.
            Default is torch.float64
        """
        self.dim = n_features * (n_features + 1) // 2

        assert tensor_format in ["diagonal", "full"], (
            f"expected tensor_format in ['diagonal', 'full'], got {tensor_format}"
        )
        self.tensor_format = tensor_format
        assert tensor_full_mode in ["ledoit_wolf", "adaptive", "online", "direct"], (
            "expected tensor_full_mode in ['ledoit_wolf', 'adaptive', 'online', 'direct'], "
            f"got {tensor_full_mode}"
        )
        self.tensor_full_mode = tensor_full_mode
        self.tensor_adaptive_momentum = tensor_adaptive_momentum
        assert tensor_diagonal_mode in ["batch", "online"], (
            f"expected tensor_diagonal_mode in ['batch', 'online'], got {tensor_diagonal_mode}"
        )
        self.tensor_diagonal_mode = tensor_diagonal_mode
        self.tensor_direct_step = (
            momentum / 2 if tensor_direct_step is None else tensor_direct_step
        )
        # "online" and "direct" modes: warm-up of the running statistics. At batch b, the running
        # mean moves with step max(momentum, 1 / b) and the running covariance with step
        # max(momentum, 1 / (b + n0)): over the first 1 / momentum batches, they are plain
        # averages of the batch means, and of the batch covariances and the initial scale * I,
        # which counts as n0 = ceil(dim / rank of a batch covariance) batches (see _init_state)
        self.running_warmup = (
            tensor_format == "diagonal" and tensor_diagonal_mode == "online"
        ) or (tensor_format == "full" and tensor_full_mode in ["online", "direct"])

        super().__init__(
            n_features=n_features,
            mean_type=mean_type,
            mean_options=mean_options,
            momentum=momentum,
            norm_only=False,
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
            self.var_fun = SampleVariance.apply
            if self.tensor_diagonal_mode == "batch":
                self.get_norm_var = self.get_norm_var_identity
            elif self.tensor_diagonal_mode == "online":
                self.get_norm_var = self.get_norm_var_online
            # set running tensor
            self.register_buffer(
                "running_covTensor",
                torch.ones((self.dim,), dtype=self.dtype, device=self.device),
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
            elif self.tensor_full_mode == "online":
                self.var_fun = SampleCovariance.apply
                self.get_norm_var = self.get_norm_var_online
            elif self.tensor_full_mode == "direct":
                # the update uses the Fisher vectors themselves, not their d x d covariance
                self.var_fun = _identity
                self.get_norm_var = self.get_norm_invsqrt_direct
                # running estimate of the inverse square root of the covariance
                self.register_buffer(
                    "running_invsqrtTensor",
                    torch.eye(self.dim, dtype=self.dtype, device=self.device),
                )
            # set running tensor
            self.register_buffer(
                "running_covTensor",
                torch.eye(self.dim, dtype=self.dtype, device=self.device),
            )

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
        CovTensor = (1 - self.tensor_adaptive_momentum) * self.transport_tensor_fun(
            self.CovTensor_adaptive, self.previous_mean, mean
        ) + self.tensor_adaptive_momentum * CovTensor_batch
        with torch.no_grad():
            self.CovTensor_adaptive = CovTensor.detach()
            self.previous_mean = mean.detach()
        return CovTensor

    def _init_state(self, mean: torch.Tensor, scale: torch.Tensor, rank: int) -> None:
        """
        Initialize the state of the "online" and "direct" modes on the first batch:
        running mean at the batch mean, covariance scale * I (or inverse square root scale^{-1/2} * I),
        where scale is the mean variance of the batch Fisher vectors.
        In the warm-up, the prior scale * I counts as dim / rank batches, rank being the rank
        of a batch covariance, so that the running covariance stays well conditioned when rank < dim.
        """
        self.prior_batches = math.ceil(self.dim / max(rank, 1))
        with torch.no_grad():
            self.running_mean = mean.detach().clone()
            if self.tensor_format == "diagonal":
                self.running_covTensor = scale * torch.ones_like(self.running_covTensor)
            elif self.tensor_full_mode == "online":
                self.running_covTensor = scale * torch.eye(
                    self.dim, dtype=self.dtype, device=mean.device
                )
            else:
                self.running_invsqrtTensor = scale ** (-0.5) * torch.eye(
                    self.dim, dtype=self.dtype, device=mean.device
                )

    def get_norm_var_online(
        self, CovTensor_batch: torch.Tensor, mean: torch.Tensor
    ) -> torch.Tensor:
        """
        Auxiliary function for the "online" covariance tensor of Fisher vectors.
        Same as the adaptive update, but the memory is the running covariance,
        transported from the running mean to the batch mean. Gradients flow through
        the batch covariance, the memory acts as a regularizer.
        """
        if self.training_step == 0:
            scale = (
                CovTensor_batch.mean()
                if self.tensor_format == "diagonal"
                else torch.diagonal(CovTensor_batch).mean()
            )
            rank = (
                self.dim
                if self.tensor_format == "diagonal"
                else int(torch.linalg.matrix_rank(CovTensor_batch.detach(), hermitian=True))
            )
            self._init_state(mean, scale.detach(), rank)
        return (1 - self.tensor_adaptive_momentum) * self.transport_tensor_fun(
            self.running_covTensor, self.running_mean, mean
        ) + self.tensor_adaptive_momentum * CovTensor_batch

    def _direct_step(
        self, X: torch.Tensor, data_fisher_vec: torch.Tensor, step: float
    ) -> torch.Tensor:
        """
        One step on the inverse square root of the batch covariance.

        With C_batch = S^T S / n the batch covariance of the Fisher vectors S (n x dim),
        the step is X - step * sym((X C_batch X - I) X), i.e. a Riemannian gradient
        step on f(X) = tr(X C_batch X) / 2 - log det X, whose minimizer is C_batch^{-1/2}.
        It is a damped Newton-Schulz step and costs O(n dim^2).
        The step is capped at 1 / (1 + ||X C_batch X||) to avoid overshooting.
        """
        n_samples = data_fisher_vec.shape[-2]
        V = X @ data_fisher_vec.transpose(-2, -1) / n_samples**0.5  # V V^T = X C_batch X
        with torch.no_grad():
            step = min(step, 1 / (1 + torch.linalg.matrix_norm(V, ord=2).item() ** 2))
        U = V @ (V.transpose(-2, -1) @ X) - X
        return X - step * 0.5 * (U + U.transpose(-2, -1))

    def get_norm_invsqrt_direct(
        self, data_fisher_vec: torch.Tensor, mean: torch.Tensor
    ) -> torch.Tensor:
        """
        Auxiliary function for the "direct" mode: the running inverse square root,
        transported to the batch mean, regularizes one step towards C_batch^{-1/2}
        (step tensor_adaptive_momentum / 2). Gradients flow through C_batch.
        """
        n_samples = data_fisher_vec.shape[-2]
        if self.training_step == 0:
            self._init_state(
                mean,
                (data_fisher_vec**2).sum().detach() / (n_samples * self.dim),
                min(n_samples - 1, self.dim),
            )
        X = self.transport_tensor_fun(self.running_invsqrtTensor, self.running_mean, mean)
        return self._direct_step(X, data_fisher_vec, self.tensor_adaptive_momentum / 2)

    def _init_neutral_bias(self) -> None:
        """
        Initialize neutral bias elements

        Note to self: Before LogEig, shouldn't we still learn
        a bias for the tensor and just not bias mean ? Appears more logical

        rename norm_only as norm_only_mean
        """
        self.Covbias = torch.eye(
            self.n_features, dtype=self.dtype, device=self.device, requires_grad=False
        )
        self.Tensorbias = torch.ones(
            (self.dim,), dtype=self.dtype, device=self.device, requires_grad=False
        )

    def _init_bias_parameters(self) -> None:
        """
        Initialize bias parameters
        """
        self.Covbias = torch.nn.Parameter(
            torch.eye(self.n_features, dtype=self.dtype, device=self.device)
        )
        self.cov_parametrization = SPDParametrization(
            self.n_features, mapping=self.parametrization
        )
        register_parametrization(self, "Covbias", self.cov_parametrization)
        if self.tensor_format == "diagonal":
            self.Tensorbias = torch.nn.Parameter(
                torch.ones((self.dim,), dtype=self.dtype, device=self.device)
            )
            self.tensor_parametrization = ElementwiseSoftPlusParametrization()
        elif self.tensor_format == "full":
            self.Tensorbias = torch.nn.Parameter(
                torch.eye(self.dim, dtype=self.dtype, device=self.device)
            )
            self.tensor_parametrization = SPDParametrization(
                self.dim, mapping="softplus"
            )
        register_parametrization(self, "Tensorbias", self.tensor_parametrization)

    def _init_norm_and_bias(self) -> None:
        """
        Initialize norm and bias functions
        """
        if self.tensor_format == "diagonal":
            self.tensor_norm_fun = self._tensor_norm_diagonal
            self.tensor_bias_fun = self._tensor_bias_diagonal
            self.coordinates_transport_fun = _transport_fun_identity
        elif self.tensor_format == "full":
            if self.tensor_full_mode == "direct":
                # the normalization parameter is already the inverse square root
                self.tensor_norm_fun = self._tensor_norm_full_direct
            else:
                self.tensor_norm_fun = self._tensor_norm_full
            self.tensor_bias_fun = self._tensor_bias_full
            if self.norm_and_bias_mode == "whitening":
                self.coordinates_transport_fun = _transport_fun_identity
            elif self.norm_and_bias_mode == "parallel_transport":
                self.coordinates_transport_fun = self._TRANSPORT_COORDINATES_FUNS[
                    self.mean_type
                ]
        self.coordinates_to_SPD_fun = self._EXP_COORDINATES_FUNS[self.mean_type]

    def _tensor_norm_diagonal(
        self, data: torch.Tensor, CovTensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalize Fisher vectors with diagonal tensor
        """
        return data / torch.sqrt(CovTensor)

    def _tensor_norm_full(
        self, data: torch.Tensor, CovTensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalize Fisher vectors with full tensor
        """
        CovTensor_inv_sqrtm = InvSqrtmSPD.apply(CovTensor)
        return data @ CovTensor_inv_sqrtm.T

    def _tensor_norm_full_direct(
        self, data: torch.Tensor, InvSqrtTensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalize Fisher vectors with an estimate of the inverse square root of the covariance
        """
        return data @ InvSqrtTensor.T

    def _tensor_bias_diagonal(
        self, data: torch.Tensor, Tensorbias: torch.Tensor
    ) -> torch.Tensor:
        """
        Bias Fisher vectors with diagonal tensor
        """
        return Tensorbias * data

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

        parameters_batch : tuple[torch.Tensor, torch.Tensor] of shapes (n_features, n_features) and (dim,) or (dim, dim)
            SPD mean and covariance tensor of the batch of data
        """
        step_mean, step = self.momentum, self.momentum
        if self.running_warmup:
            step_mean = max(step_mean, 1 / (self.training_step + 1))
            step = max(step, 1 / (self.training_step + 1 + self.prior_batches))
        # detach: the running mean must not carry the graph of the batch mean
        new_running_mean = self.geodesic_fun(
            self.running_mean.to(parameters_batch[0].device),
            parameters_batch[0].detach(),
            step_mean,
        )
        if self.tensor_format == "full" and self.tensor_full_mode == "direct":
            # "direct": one step of size tensor_direct_step at the batch mean,
            # from the running inverse square root, then transport to the new running mean
            X = self.transport_tensor_fun(
                self.running_invsqrtTensor, self.running_mean, parameters_batch[0]
            )
            X = self._direct_step(
                X, parameters_batch[1], max(self.tensor_direct_step, step / 2)
            )
            self.running_invsqrtTensor = self.transport_tensor_fun(
                X, parameters_batch[0], new_running_mean
            )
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
        if self.tensor_format == "full" and self.tensor_full_mode == "direct":
            running_covTensor = self.running_invsqrtTensor
        else:
            running_covTensor = self.running_covTensor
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
