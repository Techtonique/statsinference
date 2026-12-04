"""Pick the best count distribution, then simulate from it."""

import numpy as np

from statsinference import StatsInference

y = np.random.default_rng(2).negative_binomial(3, 0.4, size=400)
si = StatsInference(y).select(criterion="bic", verbose=2)
print(si.best_dist, si.estimate)
print("simulated:", si.simulate(10, seed=123))
