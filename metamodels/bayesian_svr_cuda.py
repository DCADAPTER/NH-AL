"""CPU fallback alias for BayesianSVRCUDA runs replayed on hosts without CUDA."""
from .bayesian_svr import BayesianSVR as BayesianSVRCUDA

__all__ = ["BayesianSVRCUDA"]
