"""Fit a user-supplied density (with a `log` argument) and a fixed parameter."""

import numpy as np
from scipy import stats

from statsinference import StatsInference


def dgamma(x, shape, rate, log=False):
    f = stats.gamma.logpdf if log else stats.gamma.pdf
    return f(x, shape, scale=1 / rate)


x = np.random.default_rng(3).gamma(2, 1.5, size=300)
StatsInference(x).fit(dgamma, start={"shape": 1, "rate": 1}).summary()

t = np.random.default_rng(4).standard_t(5, size=400) * 2 + 1
StatsInference(t).fit("t", fixed={"df": 5}).summary()
