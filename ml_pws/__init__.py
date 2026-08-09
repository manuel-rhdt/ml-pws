"""ML-PWS — machine-learning Path Weight Sampling for mutual information in time series.

Method: https://arxiv.org/abs/2508.16509. See the repository README for how each
figure in the paper is rebuilt.

Submodules:
    ml_pws.models              generative models (stimulus, likelihood, neural)
    ml_pws.mutual_information  PWS, particle filter, and baseline MI estimators
    ml_pws.data                dataset generation and ground-truth reconstruction
    ml_pws.run_metadata        per-run provenance sidecars

Names are imported from their defining submodule rather than re-exported here, so
that the module a symbol comes from is visible at the import site.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ml_pws")
except PackageNotFoundError:  # source checkout that was never installed
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
