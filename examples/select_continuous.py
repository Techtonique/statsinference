"""Pick the best continuous distribution for gamma-distributed data."""

import matplotlib.pyplot as plt
import numpy as np

from statsinference import StatsInference

x = np.random.default_rng(1).gamma(2, 1.5, size=300)
si = StatsInference(x).select(criterion="aic", verbose=1)
si.summary()
print("simulated:", si.simulate(5, seed=123))
si.plot_compare(top=3)
plt.savefig("select_continuous.png", dpi=100)
