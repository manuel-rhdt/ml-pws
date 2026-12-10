"""Serialization and reconstruction of ground-truth stimulus and likelihood models.

Each benchmark HDF5 file stores two independent type attributes:

* ``stimulus_type``  — identifies the stimulus model (e.g. ``"sos_ar"``)
* ``output_type``    — identifies the likelihood model (e.g. ``"logistic"``)

Parameters for each model are written into dedicated HDF5 groups
(``stimulus_params/`` and ``likelihood_params/``) by :func:`save_stimulus` and
:func:`save_likelihood`.  :func:`load_ground_truth` reads those groups back and
returns ready-to-use model objects.

Because the two registries are independent, any combination of stimulus and
likelihood type can be freely mixed — no per-pair builder is needed.

Adding a new model type
-----------------------
1.  Write a ``_write_<name>`` function (signature: ``(grp: h5py.Group, model) -> None``)
    and a ``_read_<name>`` function (signature: ``(grp: h5py.Group) -> model``).
2.  Add one entry to ``_STIMULUS_REGISTRY`` or ``_LIKELIHOOD_REGISTRY``::

        _STIMULUS_REGISTRY["<name>"] = {"cls": MyClass, "write": _write_<name>, "read": _read_<name>}

That is the complete extension surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np
import torch


def _attrs(grp: h5py.Group) -> dict[str, Any]:
    """Return ``grp.attrs`` as a ``dict[str, Any]``.

    h5py's AttributeManager stubs type attribute values as
    ``Empty | ndarray[...]``, which is too narrow for plain ``int()``/``float()``
    conversions.  Converting to a plain dict and asserting ``Any`` values lets
    callers use standard Python casts without spurious type errors.
    """
    return dict(grp.attrs)  # type: ignore[return-value]


def _subgroup(parent: h5py.Group, key: str) -> h5py.Group:
    """Return ``parent[key]`` typed as ``h5py.Group``.

    h5py's stubs type ``Group.__getitem__`` as ``Dataset | Datatype | Group``, so
    direct attribute access on the result causes spurious type-checker errors.
    This helper centralises the single ``# type: ignore`` per access pattern.
    """
    return parent[key]  # type: ignore[return-value]



def _load_state_dict(grp: h5py.Group) -> dict:
    """Read all datasets in ``grp`` into a ``{name: Tensor}`` state-dict."""
    return {k: torch.from_numpy(np.asarray(v[()])) for k, v in grp.items()}


@dataclass
class GroundTruthModels:
    """A matched pair of ground-truth models reconstructed from an HDF5 file.

    Attributes:
        stimulus_model: Implements the StimulusModel protocol.
        likelihood:     Implements the LikelihoodModel protocol.
        stimulus_type:  String key identifying the stimulus model type.
        output_type:    String key identifying the likelihood model type.
    """

    stimulus_model: Any
    likelihood: Any
    stimulus_type: str
    output_type: str


# ---------------------------------------------------------------------------
# Stimulus writers / readers
# ---------------------------------------------------------------------------

def _write_harmonic_oscillator(grp: h5py.Group, model) -> None:
    grp.attrs["omega_0"] = model.omega_0
    grp.attrs["tau"]     = model.tau
    grp.attrs["dt"]      = model.dt
    weights_grp = grp.create_group("weights")
    for name, tensor in model.state_dict().items():
        weights_grp.create_dataset(name, data=tensor.numpy())


def _read_harmonic_oscillator(grp: h5py.Group):
    from ml_pws.models.neuron_models import StochasticHarmonicOscillator
    attrs = _attrs(grp)
    model = StochasticHarmonicOscillator(
        omega_0=float(attrs["omega_0"]),
        tau=float(attrs["tau"]),
        dt=float(attrs["dt"]),
    )
    model.load_state_dict(_load_state_dict(_subgroup(grp, "weights")))
    return model


def _write_sos_ar(grp: h5py.Group, model) -> None:
    weights_grp = grp.create_group("weights")
    for name, tensor in model.state_dict().items():
        weights_grp.create_dataset(name, data=tensor.numpy())


def _read_sos_ar(grp: h5py.Group):
    from ml_pws.models.arma_stimulus import ARMAStimulus
    state_dict = _load_state_dict(_subgroup(grp, "weights"))
    n_sections = sum(1 for k in state_dict if k.startswith("cells.") and k.endswith(".coeffs"))
    noise_std = float(state_dict["noise_std"])
    # Datasets written by current generators store the stationary initial-state
    # covariance as a buffer; older files do not have it (initial state = zeros).
    init_cov = state_dict.get("init_cov")
    model = ARMAStimulus(n_sections, noise_std=noise_std, init_cov=init_cov)
    model.load_state_dict(state_dict)
    return model


def _write_hmm(grp: h5py.Group, model) -> None:
    grp.attrs["n_states"] = model.n_states
    weights_grp = grp.create_group("weights")
    for name, tensor in model.state_dict().items():
        weights_grp.create_dataset(name, data=tensor.numpy())


def _read_hmm(grp: h5py.Group):
    from ml_pws.models.hmm_ar_models import HMMStimulusModel
    n_states = int(_attrs(grp)["n_states"])
    state_dict = _load_state_dict(_subgroup(grp, "weights"))
    model = HMMStimulusModel(n_states=n_states)
    model.load_state_dict(state_dict)
    return model


def _write_independent_ar1(grp: h5py.Group, model) -> None:
    grp.attrs["tau"] = model.tau
    grp.create_dataset("variances", data=model.variances.numpy())


def _read_independent_ar1(grp: h5py.Group):
    from ml_pws.models.multi_factor_model import IndependentAR1Stimulus
    return IndependentAR1Stimulus(
        tau=float(_attrs(grp)["tau"]),
        variances=torch.from_numpy(grp["variances"][:]),
    )


# ---------------------------------------------------------------------------
# Likelihood writers / readers
# ---------------------------------------------------------------------------

def _write_logistic(grp: h5py.Group, model) -> None:
    grp.attrs["alpha"] = model.alpha
    grp.attrs["beta"]  = model.beta
    grp.attrs["dt"]    = model.dt


def _read_logistic(grp: h5py.Group):
    from ml_pws.models.logistic_model import LogisticLikelihood
    attrs = _attrs(grp)
    return LogisticLikelihood(
        alpha=float(attrs["alpha"]),
        beta=float(attrs["beta"]),
        dt=float(attrs["dt"]),
    )


def _write_esn(grp: h5py.Group, model) -> None:
    """Write an EchoStateNetwork (not ESNLikelihood) state dict to the group.

    Constructor args (spectral_radius, seed, etc.) are not stored on the
    EchoStateNetwork instance, so only the state dict is saved.  Reservoir
    size is recoverable from the weight tensor shape on read.
    """
    weights_grp = grp.create_group("weights")
    for name, tensor in model.state_dict().items():
        weights_grp.create_dataset(name, data=tensor.detach().numpy())


def _read_esn(grp: h5py.Group):
    """Reconstruct ESNLikelihood from a stored EchoStateNetwork state dict."""
    from ml_pws.models.echo_state_network import EchoStateNetwork
    from ml_pws.mutual_information.protocols import ESNLikelihood
    state_dict = _load_state_dict(_subgroup(grp, "weights"))
    # Infer reservoir size from the recurrent weight matrix shape.
    reservoir_size = state_dict["rnn.weight_hh"].shape[0]
    esn = EchoStateNetwork(reservoir_size=reservoir_size)
    esn.load_state_dict(state_dict)
    return ESNLikelihood(esn)


def _write_ar2(grp: h5py.Group, model) -> None:
    """Write an AR2Channel (not AR2Likelihood) to the group."""
    weights_grp = grp.create_group("weights")
    for name, tensor in model.state_dict().items():
        weights_grp.create_dataset(name, data=tensor.numpy())


def _read_ar2(grp: h5py.Group):
    """Reconstruct AR2Likelihood from stored AR2Channel state dict."""
    from ml_pws.models.hmm_ar_models import AR2Channel, AR2Likelihood
    state_dict = _load_state_dict(_subgroup(grp, "weights"))
    channel = AR2Channel()
    channel.load_state_dict(state_dict)
    return AR2Likelihood(channel)


def _write_nonlinear_latent_factor(grp: h5py.Group, model) -> None:
    """Write NonlinearLatentFactorModel parameters to the group."""
    grp.attrs["tau_z"]  = model.tau_z
    grp.attrs["alpha"]  = model.alpha
    grp.attrs["beta"]   = model.beta
    grp.attrs["ell"]    = model.ell
    grp.attrs["sigma"]  = model.sigma
    grp.attrs["d"]      = model.d


def _read_nonlinear_latent_factor(grp: h5py.Group):
    """Reconstruct NonlinearLatentFactorLikelihood from stored parameters."""
    from ml_pws.models.nonlinear_latent_factor_model import NonlinearLatentFactorModel
    from ml_pws.mutual_information.protocols import NonlinearLatentFactorLikelihood
    attrs = _attrs(grp)
    net = NonlinearLatentFactorModel(
        tau_z=float(attrs["tau_z"]),
        alpha=float(attrs["alpha"]),
        beta=float(attrs["beta"]),
        ell=float(attrs["ell"]),
        sigma=float(attrs["sigma"]),
        d=int(attrs["d"]),
    )
    return NonlinearLatentFactorLikelihood(net)


def _write_nonlinear_multi_factor(grp: h5py.Group, model) -> None:
    """Write NonlinearMultiFactorModel parameters to the group."""
    grp.attrs["tau_z"] = model.tau_z
    grp.attrs["ell"]   = model.ell
    grp.attrs["sigma"] = model.sigma
    grp.create_dataset("alphas", data=model.alphas.numpy())
    grp.create_dataset("loadings", data=model.loadings.numpy())


def _read_nonlinear_multi_factor(grp: h5py.Group):
    """Reconstruct NonlinearMultiFactorLikelihood from stored parameters."""
    from ml_pws.models.multi_factor_model import NonlinearMultiFactorModel
    from ml_pws.mutual_information.protocols import NonlinearMultiFactorLikelihood
    attrs = _attrs(grp)
    net = NonlinearMultiFactorModel(
        tau_z=float(attrs["tau_z"]),
        alphas=torch.from_numpy(grp["alphas"][:]),
        ell=float(attrs["ell"]),
        sigma=float(attrs["sigma"]),
        loadings=torch.from_numpy(grp["loadings"][:]),
    )
    return NonlinearMultiFactorLikelihood(net)


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

_RegistryEntry = dict[str, Any]

_STIMULUS_REGISTRY: dict[str, _RegistryEntry] = {
    "harmonic_oscillator": {
        "cls": None,  # resolved lazily via isinstance to avoid circular imports
        "write": _write_harmonic_oscillator,
        "read": _read_harmonic_oscillator,
    },
    "sos_ar": {
        "cls": None,
        "write": _write_sos_ar,
        "read": _read_sos_ar,
    },
    "hmm": {
        "cls": None,
        "write": _write_hmm,
        "read": _read_hmm,
    },
    "independent_ar1": {
        "cls": None,
        "write": _write_independent_ar1,
        "read": _read_independent_ar1,
    },
}

_LIKELIHOOD_REGISTRY: dict[str, _RegistryEntry] = {
    "logistic": {
        "cls": None,
        "write": _write_logistic,
        "read": _read_logistic,
    },
    "esn": {
        "cls": None,
        "write": _write_esn,
        "read": _read_esn,
    },
    "ar2": {
        "cls": None,
        "write": _write_ar2,
        "read": _read_ar2,
    },
    "nonlinear_latent_factor": {
        "cls": None,
        "write": _write_nonlinear_latent_factor,
        "read": _read_nonlinear_latent_factor,
    },
    "nonlinear_multi_factor": {
        "cls": None,
        "write": _write_nonlinear_multi_factor,
        "read": _read_nonlinear_multi_factor,
    },
}

# Mapping from class to type-key for save dispatch (populated lazily on first save call)
_STIMULUS_CLASS_MAP: dict[type, str] = {}
_LIKELIHOOD_CLASS_MAP: dict[type, str] = {}

_CLASS_MAP_INITIALIZERS = {
    "_stimulus": (
        _STIMULUS_CLASS_MAP,
        _STIMULUS_REGISTRY,
        {
            "harmonic_oscillator": ("ml_pws.models.neuron_models", "StochasticHarmonicOscillator"),
            "sos_ar":              ("ml_pws.models.arma_stimulus",   "ARMAStimulus"),
            "hmm":                 ("ml_pws.models.hmm_ar_models",  "HMMStimulusModel"),
            "independent_ar1":     ("ml_pws.models.multi_factor_model", "IndependentAR1Stimulus"),
        },
    ),
    "_likelihood": (
        _LIKELIHOOD_CLASS_MAP,
        _LIKELIHOOD_REGISTRY,
        {
            "logistic": ("ml_pws.models.logistic_model",      "LogisticLikelihood"),
            "esn":      ("ml_pws.models.echo_state_network",  "EchoStateNetwork"),
            "ar2":      ("ml_pws.models.hmm_ar_models",       "AR2Channel"),
            "nonlinear_latent_factor": ("ml_pws.models.nonlinear_latent_factor_model", "NonlinearLatentFactorModel"),
            "nonlinear_multi_factor": ("ml_pws.models.multi_factor_model", "NonlinearMultiFactorModel"),
        },
    ),
}


def _ensure_class_map(which: str) -> dict[type, str]:
    class_map, registry, class_specs = _CLASS_MAP_INITIALIZERS[which]
    if class_map:
        return class_map
    import importlib
    for type_key, (module_path, class_name) in class_specs.items():
        cls = getattr(importlib.import_module(module_path), class_name)
        registry[type_key]["cls"] = cls
        class_map[cls] = type_key
    return class_map


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def save_stimulus(f: h5py.File, model) -> None:
    """Serialize a stimulus model into ``f``.

    Writes model parameters to the ``stimulus_params/`` group and sets the
    ``stimulus_type`` attribute on the root of ``f``.

    Args:
        f:     An open, writable ``h5py.File`` handle.
        model: An instance of a registered stimulus model class.

    Raises:
        ValueError: If the model class is not registered.
    """
    class_map = _ensure_class_map("_stimulus")
    for cls, type_key in class_map.items():
        if isinstance(model, cls):
            f.attrs["stimulus_type"] = type_key
            grp = f.require_group("stimulus_params")
            _STIMULUS_REGISTRY[type_key]["write"](grp, model)
            return
    raise ValueError(
        f"No registered stimulus writer for {type(model).__name__}. "
        f"Supported types: {sorted(_STIMULUS_REGISTRY)}."
    )


def save_likelihood(f: h5py.File, model) -> None:
    """Serialize a likelihood model into ``f``.

    Writes model parameters to the ``likelihood_params/`` group and sets the
    ``output_type`` attribute on the root of ``f``.

    Args:
        f:     An open, writable ``h5py.File`` handle.
        model: An instance of a registered likelihood model class.

    Raises:
        ValueError: If the model class is not registered.
    """
    class_map = _ensure_class_map("_likelihood")
    for cls, type_key in class_map.items():
        if isinstance(model, cls):
            f.attrs["output_type"] = type_key
            grp = f.require_group("likelihood_params")
            _LIKELIHOOD_REGISTRY[type_key]["write"](grp, model)
            return
    raise ValueError(
        f"No registered likelihood writer for {type(model).__name__}. "
        f"Supported types: {sorted(_LIKELIHOOD_REGISTRY)}."
    )


def load_ground_truth(f: h5py.File) -> GroundTruthModels:
    """Reconstruct ground-truth models from an open HDF5 dataset file.

    Reads ``stimulus_type`` and ``output_type`` attributes, dispatches to the
    registered readers, and returns the model pair ready for :func:`pws_estimate`.

    Args:
        f: An open, readable ``h5py.File`` handle.

    Returns:
        :class:`GroundTruthModels` with all four fields populated.

    Raises:
        ValueError: If either type key is not registered, or if required HDF5
                    groups are missing.
    """
    if "stimulus_type" not in f.attrs or "output_type" not in f.attrs:
        raise ValueError(
            "HDF5 file is missing 'stimulus_type' and/or 'output_type' attributes. "
            "Re-generate the file with an updated generate_*_dataset.py script."
        )
    stimulus_type = str(f.attrs["stimulus_type"])
    output_type   = str(f.attrs["output_type"])

    if stimulus_type not in _STIMULUS_REGISTRY:
        raise ValueError(
            f"Unknown stimulus_type={stimulus_type!r}. "
            f"Supported: {sorted(_STIMULUS_REGISTRY)}. "
            "Add a writer/reader pair to ml_pws/data/ground_truth.py to extend."
        )
    if output_type not in _LIKELIHOOD_REGISTRY:
        raise ValueError(
            f"Unknown output_type={output_type!r}. "
            f"Supported: {sorted(_LIKELIHOOD_REGISTRY)}. "
            "Add a writer/reader pair to ml_pws/data/ground_truth.py to extend."
        )

    if "stimulus_params" not in f:
        raise ValueError("HDF5 file is missing the 'stimulus_params' group.")
    if "likelihood_params" not in f:
        raise ValueError("HDF5 file is missing the 'likelihood_params' group.")

    print(f"Loading ground-truth models: {stimulus_type} → {output_type}")
    stimulus_model = _STIMULUS_REGISTRY[stimulus_type]["read"](_subgroup(f, "stimulus_params"))
    likelihood     = _LIKELIHOOD_REGISTRY[output_type]["read"](_subgroup(f, "likelihood_params"))
    return GroundTruthModels(stimulus_model, likelihood, stimulus_type, output_type)
