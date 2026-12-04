"""
statsinference - fit univariate distributions by maximum likelihood, pick the
best one by AIC/BIC, plot fitdistrplus-style diagnostics, and simulate.

>>> import numpy as np
>>> from statsinference import StatsInference
>>> x = np.random.default_rng(1).gamma(2, 1.5, size=300)
>>> si = StatsInference(x).select(criterion="aic")
>>> si.best_dist, si.estimate
>>> si.summary(); si.plot(); si.plot_compare(top=3)
>>> sims = si.simulate(1000, seed=123)
"""

from ._distributions import SUPPORTED
from .inference import StatsInference

__all__ = ["StatsInference", "SUPPORTED"]
__version__ = "0.1.4"
