import zlib

import torch
from torch import nn

from yetanotherspdnet.nn.base import BiMap, LogEig, ReEig, Vec, Vech
from yetanotherspdnet.nn.batchnorm import (
    BatchNormSPDBase,
    BatchNormSPDDomain,
    BatchNormSPDMean,
    BatchNormSPDMeanMultivariateVariance,
    BatchNormSPDMeanScalarVariance,
)


class SPDnet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_layers_size: list[int],
        output_dim: int,
        softmax: bool = False,
        reeig_eps: float = 1e-3,
        bimap_parametrized: bool = True,
        bimap_parametrization_mode: str = "static",
        bimap_parametrization_options: dict | None = None,
        bimap_n_steps_ref_update: int = 100,
        batchnorm: bool = False,
        batchnorm_type: str = "mean_only",
        batchnorm_mean_type: str = "geometric_arithmetic_harmonic",
        batchnorm_mean_options: dict | None = None,
        batchnorm_momentum: float = 0.01,
        batchnorm_norm_and_bias_mode: str = "whitening",
        batchnorm_norm_strategy: str = "classical",
        batchnorm_minibatch_mode: str = "constant",
        batchnorm_minibatch_momentum: float = 0.01,
        batchnorm_minibatch_maxstep: int = 100,
        batchnorm_parametrization: str = "softplus",
        batchnorm_parametrization_mode: str = "static",
        batchnorm_n_steps_ref_update: int = 100,
        batchnorm_tensor_format: str = "diagonal",
        batchnorm_tensor_full_mode: str = "ledoit_wolf",
        batchnorm_tensor_adaptive_momentum: float = 0.1,
        batchnorm_tensor_shrinkage: float = 0.0,
        batchnorm_tensor_options: dict | None = None,
        batchnorm_n_domains: int | None = None,
        batchnorm_bias_mode: str = "shared",
        vec_type: str = "vec",
        use_logeig: bool = True,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
        generator: torch.Generator | None = None,
    ) -> None:
        """
        Standard SPDnet model with hidden layers

        Parameters
        ----------
        input_dim : int
            Input dimension of SPDNet

        hidden_layers_size : List[int]
            List of hidden layer sizes

        output_dim : int
            Output dimension of SPDNet

        softmax : bool, optional
            Whether to apply softmax to output. Default is False

        reeig_eps : float, optional
            Regularization value for ReEig. Default is 1e-3

        bimap_parametrized : bool, optional
            Whether to apply parametrization to enforce manifold constraints in BiMap.
            Default is True

        bimap_parametrization_mode : str, optional
            Parametrization mode of BiMap if bimap_parametrized is True.
            Default is "static".
            Choices are: "static" and "dynamic"

        bimap_parametrization_options : dict, optional
            Options for the parametrization function in BiMap.
            Default is None

        bimap_n_steps_ref_update : int, optional
            If bimap_parametrization_mode is "dynamic",
            number of steps in between each reference point update.
            Default is 100

        batchnorm : bool, optional
            Whether to apply BatchNormSPDMean to hidden layers. Default is False

        batchnorm_type : str, optional
            The type of batch normalization layer to use.
            Default is "mean_only".
            Choices are: "mean_only", "mean_var_scalar" and "mean_var_multivariate"

        batchnorm_mean_type : str, optional
            Choice of SPD mean in BatchNormSPDMean. Default is "affine_invariant".
            Choices are: "affine_invariant", "log_euclidean",
            "arithmetic", "harmonic", "geometric_arithmetic_harmonic"

        batchnorm_mean_options : dict | None, optional
            Options for the SPD mean computation.
            For affine-invariant mean, one can typically set {'n_iterations': 5}.
            Currently, for others, no options available.
            Default is None

        batchnorm_momentum : float, optional
            Momentum for running mean update.
            Default is 0.01

        batchnorm_norm_and_bias_mode : str, optional
            How normalization and bias is applied. Default is "whitening"
            Choices are: "whitening", "parallel_transport"

        batchnorm_norm_strategy : str, optional
            Strategy for normalization.
            Default is "classical".
            Choices are: "classical" and "minibatch"

        batchnorm_minibatch_mode : str, optional
            How the minibatch momentum behaves during the training.
            Default is "constant".
            Choices are: "constant", "decay", "growth"

        batchnorm_minibatch_momentum : float, optional
            Momentum for mean regularization in minibatch normalization strategy
            Default is 0.01

        batchnorm_minibatch_maxstep : int, optional
            If minibatch_mode is "decay" or "growth", this is the training step at which the minibatch momentum
            attains its final value.
            Default is 100

        batchnorm_parametrization : str, optional
            Parametrization to apply on covariance bias.
            Default is "softplus".
            Choices are: "softplus", "exp"

        batchnorm_parametrization_mode : str, optional
            Parametrization mode.
            Default is "static".
            Choices are: "static" and "dynamic"

        batchnorm_n_steps_ref_update : int, optional
            If parametrization_mode is "dynamic",
            number of steps in between each reference point update.
            Default is 100

        batchnorm_tensor_format : str, optional
            If batchnorm_type is "mean_var_multivariate", format of the covariance tensor.
            Default is "diagonal".
            Choices are: "diagonal" and "full"

        batchnorm_tensor_full_mode : str, optional
            If batchnorm_tensor_format is "full", estimation of the covariance tensor.
            Default is "ledoit_wolf".
            Choices are: "ledoit_wolf", "adaptive", "adaptive_running" and "sqrt"

        batchnorm_tensor_adaptive_momentum : float, optional
            Batch weight of the "adaptive", "adaptive_running" and "sqrt" modes.
            Default is 0.1

        batchnorm_tensor_shrinkage : float, optional
            Full format only: weight of the scalar normalization in the normalization matrix
            (0 or 1 in "sqrt" mode). Default is 0.0

        batchnorm_tensor_options : dict | None, optional
            Other options of BatchNormSPDMeanMultivariateVariance: tensor_bias_format, tensor_bias_init,
            tensor_momentum, tensor_realign_every, tensor_scalar_mode, tensor_diagonal_mode.
            Default is None

        batchnorm_n_domains : int | None, optional
            If not None, each batchnorm layer is a BatchNormSPDDomain with this number of domains,
            and forward needs the domain of each sample.
            Default is None

        batchnorm_bias_mode : str, optional
            If batchnorm_n_domains is not None, bias parameters shared by all domains or not.
            Default is "shared".
            Choices are: "shared" and "domain"

        vec_type : str, optional
            Whether to use Vec or Vech module.
            Default is "vec".
            Choices are: "vec", "vech"

        use_logeig : bool, optional
            Whether to apply LogEig layer before vectorization.
            Default is True

        device : torch.device, optional
            Device to run model on. Default is torch.device('cpu')

        dtype : torch.dtype, optional
            Data type of the layer. Default is torch.float64

        generator : torch.Generator, optional
            Generator to ensure reproducibility. Default is None
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_layers_size = hidden_layers_size
        self.output_dim = output_dim
        self.softmax = softmax

        self.reeig_eps = reeig_eps

        self.bimap_parametrized = bimap_parametrized
        self.bimap_parametrization_mode = bimap_parametrization_mode
        self.bimap_parametrization_options = bimap_parametrization_options
        self.bimap_n_steps_ref_update = bimap_n_steps_ref_update

        self.batchnorm = batchnorm
        self.batchnorm_type = batchnorm_type
        assert self.batchnorm_type in [
            "mean_only",
            "mean_var_scalar",
            "mean_var_multivariate",
        ], (
            f"expected formula in ['mean_only', 'mean_var_scalar', 'mean_var_multivariate'], got {self.batchnorm_type}"
        )
        self.batchnorm_mean_type = batchnorm_mean_type
        self.batchnorm_mean_options = batchnorm_mean_options
        self.batchnorm_momentum = batchnorm_momentum
        self.batchnorm_norm_and_bias_mode = batchnorm_norm_and_bias_mode
        self.batchnorm_norm_strategy = batchnorm_norm_strategy
        self.batchnorm_minibatch_mode = batchnorm_minibatch_mode
        self.batchnorm_minibatch_momentum = batchnorm_minibatch_momentum
        self.batchnorm_minibatch_maxstep = batchnorm_minibatch_maxstep
        self.batchnorm_parametrization = batchnorm_parametrization
        self.batchnorm_parametrization_mode = batchnorm_parametrization_mode
        self.batchnorm_n_steps_ref_update = batchnorm_n_steps_ref_update
        self.batchnorm_tensor_format = batchnorm_tensor_format
        self.batchnorm_tensor_full_mode = batchnorm_tensor_full_mode
        self.batchnorm_tensor_adaptive_momentum = batchnorm_tensor_adaptive_momentum
        self.batchnorm_tensor_shrinkage = batchnorm_tensor_shrinkage
        self.batchnorm_tensor_options = batchnorm_tensor_options or {}
        self.batchnorm_n_domains = batchnorm_n_domains
        self.batchnorm_bias_mode = batchnorm_bias_mode

        self.vec_type = vec_type
        assert self.vec_type in [
            "vec",
            "vech",
        ], f"vec_type must be 'vec' or 'vech', got {self.vec_type}"

        self.use_logeig = use_logeig
        self.device = device
        self.dtype = dtype
        self.generator = generator

        # Create layers
        spdnet_layers: list[nn.Module] = [
            BiMap(
                n_in=self.input_dim,
                n_out=self.hidden_layers_size[0],
                parametrized=self.bimap_parametrized,
                parametrization_mode=self.bimap_parametrization_mode,
                parametrization_options=self.bimap_parametrization_options,
                n_steps_ref_update=self.bimap_n_steps_ref_update,
                device=self.device,
                dtype=self.dtype,
                generator=self.generator,
            )
        ]

        spdnet_layers.append(
            ReEig(
                eps=self.reeig_eps,
                dim=self.hidden_layers_size[0],
            )
        )

        if batchnorm:
            if self.batchnorm_type == "mean_only":
                spdnet_layers.append(
                    BatchNormSPDMean(
                        n_features=self.hidden_layers_size[0],
                        mean_type=self.batchnorm_mean_type,
                        mean_options=self.batchnorm_mean_options,
                        momentum=self.batchnorm_momentum,
                        norm_and_bias_mode=self.batchnorm_norm_and_bias_mode,
                        norm_strategy=self.batchnorm_norm_strategy,
                        minibatch_mode=self.batchnorm_minibatch_mode,
                        minibatch_momentum=self.batchnorm_minibatch_momentum,
                        minibatch_maxstep=self.batchnorm_minibatch_maxstep,
                        parametrization=self.batchnorm_parametrization,
                        parametrization_mode=self.batchnorm_parametrization_mode,
                        n_steps_ref_update=self.batchnorm_n_steps_ref_update,
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
            elif self.batchnorm_type == "mean_var_scalar":
                spdnet_layers.append(
                    BatchNormSPDMeanScalarVariance(
                        n_features=self.hidden_layers_size[0],
                        mean_type=self.batchnorm_mean_type,
                        mean_options=self.batchnorm_mean_options,
                        momentum=self.batchnorm_momentum,
                        norm_strategy=self.batchnorm_norm_strategy,
                        minibatch_mode=self.batchnorm_minibatch_mode,
                        minibatch_momentum=self.batchnorm_minibatch_momentum,
                        minibatch_maxstep=self.batchnorm_minibatch_maxstep,
                        parametrization=self.batchnorm_parametrization,
                        parametrization_mode=self.batchnorm_parametrization_mode,
                        n_steps_ref_update=self.batchnorm_n_steps_ref_update,
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
            elif self.batchnorm_type == "mean_var_multivariate":
                spdnet_layers.append(
                    BatchNormSPDMeanMultivariateVariance(
                        n_features=self.hidden_layers_size[0],
                        mean_type=self.batchnorm_mean_type,
                        mean_options=self.batchnorm_mean_options,
                        momentum=self.batchnorm_momentum,
                        norm_and_bias_mode=self.batchnorm_norm_and_bias_mode,
                        parametrization=self.batchnorm_parametrization,
                        tensor_format=self.batchnorm_tensor_format,
                        tensor_full_mode=self.batchnorm_tensor_full_mode,
                        tensor_adaptive_momentum=self.batchnorm_tensor_adaptive_momentum,
                        tensor_shrinkage=self.batchnorm_tensor_shrinkage,
                        **self.batchnorm_tensor_options,
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
        for i in range(1, len(hidden_layers_size)):
            spdnet_layers.append(
                BiMap(
                    n_in=self.hidden_layers_size[i - 1],
                    n_out=self.hidden_layers_size[i],
                    parametrized=self.bimap_parametrized,
                    parametrization_mode=self.bimap_parametrization_mode,
                    parametrization_options=self.bimap_parametrization_options,
                    n_steps_ref_update=self.bimap_n_steps_ref_update,
                    device=self.device,
                    dtype=self.dtype,
                    generator=self.generator,
                )
            )
            spdnet_layers.append(
                ReEig(
                    eps=self.reeig_eps,
                    dim=self.hidden_layers_size[i],
                )
            )

            if batchnorm:
                if self.batchnorm_type == "mean_only":
                    spdnet_layers.append(
                        BatchNormSPDMean(
                            n_features=self.hidden_layers_size[i],
                            mean_type=self.batchnorm_mean_type,
                            mean_options=self.batchnorm_mean_options,
                            momentum=self.batchnorm_momentum,
                            norm_and_bias_mode=self.batchnorm_norm_and_bias_mode,
                            norm_strategy=self.batchnorm_norm_strategy,
                            minibatch_mode=self.batchnorm_minibatch_mode,
                            minibatch_momentum=self.batchnorm_minibatch_momentum,
                            minibatch_maxstep=self.batchnorm_minibatch_maxstep,
                            parametrization=self.batchnorm_parametrization,
                            parametrization_mode=self.batchnorm_parametrization_mode,
                            n_steps_ref_update=self.batchnorm_n_steps_ref_update,
                            device=self.device,
                            dtype=self.dtype,
                        )
                    )
                elif self.batchnorm_type == "mean_var_scalar":
                    spdnet_layers.append(
                        BatchNormSPDMeanScalarVariance(
                            n_features=self.hidden_layers_size[i],
                            mean_type=self.batchnorm_mean_type,
                            mean_options=self.batchnorm_mean_options,
                            momentum=self.batchnorm_momentum,
                            norm_strategy=self.batchnorm_norm_strategy,
                            minibatch_mode=self.batchnorm_minibatch_mode,
                            minibatch_momentum=self.batchnorm_minibatch_momentum,
                            minibatch_maxstep=self.batchnorm_minibatch_maxstep,
                            parametrization=self.batchnorm_parametrization,
                            parametrization_mode=self.batchnorm_parametrization_mode,
                            n_steps_ref_update=self.batchnorm_n_steps_ref_update,
                            device=self.device,
                            dtype=self.dtype,
                        )
                    )
                elif self.batchnorm_type == "mean_var_multivariate":
                    spdnet_layers.append(
                        BatchNormSPDMeanMultivariateVariance(
                            n_features=self.hidden_layers_size[i],
                            mean_type=self.batchnorm_mean_type,
                            mean_options=self.batchnorm_mean_options,
                            momentum=self.batchnorm_momentum,
                            norm_and_bias_mode=self.batchnorm_norm_and_bias_mode,
                            parametrization=self.batchnorm_parametrization,
                            tensor_format=self.batchnorm_tensor_format,
                            tensor_full_mode=self.batchnorm_tensor_full_mode,
                            tensor_adaptive_momentum=self.batchnorm_tensor_adaptive_momentum,
                            tensor_shrinkage=self.batchnorm_tensor_shrinkage,
                            **self.batchnorm_tensor_options,
                            device=self.device,
                            dtype=self.dtype,
                        )
                    )

        # Domain-specific batchnorm layers
        if self.batchnorm_n_domains is not None:
            spdnet_layers = [
                BatchNormSPDDomain(
                    layer, self.batchnorm_n_domains, bias_mode=self.batchnorm_bias_mode
                )
                if isinstance(layer, BatchNormSPDBase)
                else layer
                for layer in spdnet_layers
            ]

        # Conditionally add LogEig layer
        if self.use_logeig:
            spdnet_layers.append(LogEig())

        self.spdnet_layers = nn.Sequential(*spdnet_layers)

        # Create final layer(s)
        if self.vec_type == "vec":
            self.vectorization = Vec()
            self.linear = nn.Linear(
                self.hidden_layers_size[-1] ** 2,
                self.output_dim,
                dtype=self.dtype,
                device=self.device,
            )
        elif self.vec_type == "vech":
            self.vectorization = Vech()  # Vech always uses manual gradient
            self.linear = nn.Linear(
                self.hidden_layers_size[-1] * (self.hidden_layers_size[-1] + 1) // 2,
                self.output_dim,
                dtype=self.dtype,
                device=self.device,
            )

        if self.softmax:
            self.softmax_layer = nn.Softmax(dim=-1)

    def forward(
        self, X: torch.Tensor, domains: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward pass of SPDnet

        Parameters
        ----------
        X : torch.Tensor
            Input tensor of shape (..., input_dim, input_dim)

        domains : torch.Tensor | None, optional
            Domain of each sample, of shape (n_samples,).
            Needed if batchnorm_n_domains is not None. Default is None

        Returns
        -------
        torch.Tensor
            Output tensor of shape (..., output_dim)
        """
        # Run through SPDNet layers
        X = self._run_spdnet_layers(X, domains)
        # Run through final layer(s)
        X = self.vectorization(X)
        X = self.linear(X)
        # Apply softmax if required
        if self.softmax:
            X = self.softmax_layer(X)
        return X

    def register_optimizer_hook(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Register optimizer hooks for all layers with dynamic parametrization.
        This method automatically finds all layers that use dynamic parametrization
        and registers the appropriate hooks

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            The optimizer used for training
        """
        for module in self.modules():
            # Check if module has register_optimizer_hook method
            # and module.is_dynamic is True
            if (
                hasattr(module, "register_optimizer_hook")
                and module is not self
                and hasattr(module, "is_dynamic")
                and module.is_dynamic is True
            ):
                module.register_optimizer_hook(optimizer)

    def __repr__(self) -> str:
        """
        String representation of SPDnet
        """
        return (
            f"SPDnet(\n"
            f"  input_dim={self.input_dim},\n"
            f"  hidden_layers_size={self.hidden_layers_size},\n"
            f"  output_dim={self.output_dim},\n"
            f"  softmax={self.softmax},\n"
            f"  reeig_eps={self.reeig_eps},\n"
            f"  bimap_parametrized={self.bimap_parametrized},\n"
            f"  bimap_parametrization_mode={self.bimap_parametrization_mode},\n"
            f"  bimap_parametrization_options={self.bimap_parametrization_options},\n"
            f"  bimap_n_steps_ref_update={self.bimap_n_steps_ref_update},\n"
            f"  batchnorm={self.batchnorm},\n"
            f"  batchnorm_type={self.batchnorm_type},\n"
            f"  batchnorm_mean_type='{self.batchnorm_mean_type}',\n"
            f"  batchnorm_mean_options={self.batchnorm_mean_options},\n"
            f"  batchnorm_momentum={self.batchnorm_momentum},\n"
            f"  batchnorm_norm_and_bias_mode={self.batchnorm_norm_and_bias_mode},\n"
            f"  batchnorm_norm_strategy={self.batchnorm_norm_strategy},\n"
            f"  batchnorm_minibatch_mode={self.batchnorm_minibatch_mode},\n"
            f"  batchnorm_minibatch_momentum={self.batchnorm_minibatch_momentum},\n"
            f"  batchnorm_minibatch_maxstep={self.batchnorm_minibatch_maxstep},\n"
            f"  batchnorm_parametrization={self.batchnorm_parametrization},\n"
            f"  batchnorm_parametrization_mode={self.batchnorm_parametrization_mode},\n"
            f"  batchnorm_n_steps_ref_update={self.batchnorm_n_steps_ref_update},\n"
            # only when used: the hashes of the existing configurations stay valid
            f"{self._multivariate_repr()}"
            f"{self._domains_repr()}"
            f"  vec_type='{self.vec_type}',\n"
            f"  use_logeig={self.use_logeig},\n"
            f"  device={self.device},\n"
            f"  dtype={self.dtype},\n"
            f"  generator={self.generator},\n"
            f")"
        )

    def __str__(self) -> str:
        """
        String representation of SPDnet

        Returns
        -------
        str
            String representation of SPDnet
        """
        return self.__repr__()

    def layers_str(self) -> str:
        """Return a formatted string listing the layers of SPDnet."""
        string = self.__repr__() + "\n\nSPDnet Layers:\n"
        string += "---------------\n"

        # SPDNet feature layers (BiMap / ReEig / BatchNormSPDMean / LogEig)
        for i, layer in enumerate(self.spdnet_layers):
            string += f"  ({i}). {layer}\n"

        # Vectorization layer
        string += f"  ({len(self.spdnet_layers)}). {self.vectorization}\n"

        # Final linear layer
        string += f"  ({len(self.spdnet_layers) + 1}). {self.linear}\n"

        # Optional softmax layer
        if self.softmax:
            string += f"  ({len(self.spdnet_layers) + 2}). Softmax(dim=-1)\n"

        return string

    def _multivariate_repr(self) -> str:
        """Lines of __repr__ for the options of the multivariate batchnorm, if used"""
        if not self.batchnorm or self.batchnorm_type != "mean_var_multivariate":
            return ""
        return (
            f"  batchnorm_tensor_format={self.batchnorm_tensor_format},\n"
            f"  batchnorm_tensor_full_mode={self.batchnorm_tensor_full_mode},\n"
            f"  batchnorm_tensor_adaptive_momentum={self.batchnorm_tensor_adaptive_momentum},\n"
            f"  batchnorm_tensor_shrinkage={self.batchnorm_tensor_shrinkage},\n"
            f"  batchnorm_tensor_options={self.batchnorm_tensor_options},\n"
        )

    def _domains_repr(self) -> str:
        """Lines of __repr__ for the domain-specific batchnorm, if used"""
        if not self.batchnorm or self.batchnorm_n_domains is None:
            return ""
        return (
            f"  batchnorm_n_domains={self.batchnorm_n_domains},\n"
            f"  batchnorm_bias_mode={self.batchnorm_bias_mode},\n"
        )

    def _run_spdnet_layers(
        self, X: torch.Tensor, domains: torch.Tensor | None
    ) -> torch.Tensor:
        """Runs through SPDNet layers, passing domains to the domain-specific
        batchnorm layers

        Parameters
        ----------
        X : torch.Tensor
            Input tensor of shape (..., input_dim, input_dim)

        domains : torch.Tensor | None
            Domain of each sample, of shape (n_samples,)

        Returns
        -------
        torch.Tensor
            Last tensor of SPDnet
        """
        for layer in self.spdnet_layers:
            X = layer(X, domains) if isinstance(layer, BatchNormSPDDomain) else layer(X)
        return X

    def get_last_tensor(
        self, X: torch.Tensor, domains: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Returns the last tensor of SPDNet rather than the output of the
        final layer

        Parameters
        ----------
        X : torch.Tensor
            Input tensor of shape (..., input_dim, input_dim)

        domains : torch.Tensor | None, optional
            Domain of each sample, of shape (n_samples,).
            Needed if batchnorm_n_domains is not None. Default is None

        Returns
        -------
        torch.Tensor
            Last tensor of SPDnet
        """
        X = self._run_spdnet_layers(X, domains)
        return X

    def create_model_name_hash(self) -> str:
        """Creates a very short hash of the model name based on the model parameters
        Returns
        -------
        str
            Short hash of model name (8 characters)
        """
        # CRC32 hash - 8 characters, very short and fast
        crc_hash = zlib.crc32(self.__str__().encode("utf-8")) & 0xFFFFFFFF
        self.model_hash = f"{crc_hash:08x}"  # 8 hex characters
        return self.model_hash

    def get_model_hash(self) -> str:
        """Returns the model hash
        Returns
        -------
        str
            Model hash
        """
        if not hasattr(self, "model_hash"):
            self.create_model_name_hash()
        return self.model_hash
