"""Supported distributions: names, parameters, bounds and starting values."""

from __future__ import annotations

import numpy as np
from scipy import integrate, optimize, stats

_TINY = 1e-10
_INF = np.inf


def _iqr(x):
    q75, q25 = np.percentile(x, [75, 25])
    return q75 - q25


def _start_weibull(x):
    lx = np.log(x)
    shape = 1.2 / np.sqrt(np.var(lx, ddof=1))
    return {"shape": shape, "scale": float(np.exp(np.mean(lx) + 0.572 / shape))}


def _start_beta(x):
    m, v = np.mean(x), np.var(x, ddof=1)
    common = m * (1 - m) / v - 1
    return {"shape1": m * common, "shape2": (1 - m) * common}


def _start_f(x):
    m = np.mean(x)
    df2 = 2 * m / (m - 1) if m > 1.05 else 20.0
    return {"df1": 5.0, "df2": float(df2)}


def _start_nbinom(x):
    m, v = np.mean(x), np.var(x, ddof=1)
    return {"size": m**2 / (v - m) if v > m else 100.0, "mu": m}


_DISTS: dict[str, dict] = {
    "normal": dict(
        params=("mean", "sd"),
        lower=(-_INF, _TINY),
        make=lambda mean, sd: stats.norm(mean, sd),
        start=lambda x: {"mean": np.mean(x), "sd": np.std(x)},
    ),
    "lognormal": dict(
        params=("meanlog", "sdlog"),
        lower=(-_INF, _TINY),
        make=lambda meanlog, sdlog: stats.lognorm(sdlog, scale=np.exp(meanlog)),
        start=lambda x: {
            "meanlog": np.mean(np.log(x)),
            "sdlog": np.std(np.log(x)),
        },
    ),
    "gamma": dict(
        params=("shape", "rate"),
        lower=(_TINY, _TINY),
        make=lambda shape, rate: stats.gamma(shape, scale=1 / rate),
        start=lambda x: {
            "shape": np.mean(x) ** 2 / np.var(x, ddof=1),
            "rate": np.mean(x) / np.var(x, ddof=1),
        },
    ),
    "weibull": dict(
        params=("shape", "scale"),
        lower=(_TINY, _TINY),
        make=lambda shape, scale: stats.weibull_min(shape, scale=scale),
        start=_start_weibull,
    ),
    "exponential": dict(
        params=("rate",),
        lower=(_TINY,),
        make=lambda rate: stats.expon(scale=1 / rate),
        start=lambda x: {"rate": 1 / np.mean(x)},
    ),
    "beta": dict(
        params=("shape1", "shape2"),
        lower=(_TINY, _TINY),
        make=lambda shape1, shape2: stats.beta(shape1, shape2),
        start=_start_beta,
    ),
    "cauchy": dict(
        params=("location", "scale"),
        lower=(-_INF, _TINY),
        make=lambda location, scale: stats.cauchy(location, scale),
        start=lambda x: {"location": np.median(x), "scale": _iqr(x) / 2},
    ),
    "logistic": dict(
        params=("location", "scale"),
        lower=(-_INF, _TINY),
        make=lambda location, scale: stats.logistic(location, scale),
        start=lambda x: {
            "location": np.mean(x),
            "scale": np.std(x) * np.sqrt(3) / np.pi,
        },
    ),
    "chi-squared": dict(
        params=("df",),
        lower=(_TINY,),
        make=lambda df: stats.chi2(df),
        start=lambda x: {"df": np.mean(x)},
    ),
    "f": dict(
        params=("df1", "df2"),
        lower=(_TINY, _TINY),
        make=lambda df1, df2: stats.f(df1, df2),
        start=_start_f,
    ),
    "t": dict(  # location-scale t, as `mydt` in the R version
        params=("m", "s", "df"),
        lower=(-_INF, _TINY, _TINY),
        make=lambda m, s, df: stats.t(df, loc=m, scale=s),
        start=lambda x: {"m": np.median(x), "s": _iqr(x) / 2, "df": 10.0},
    ),
    "poisson": dict(
        params=("lambda",),
        lower=(_TINY,),
        make=lambda **p: stats.poisson(p["lambda"]),
        start=lambda x: {"lambda": np.mean(x)},
        discrete=True,
    ),
    "geometric": dict(  # R convention: number of failures, support 0, 1, ...
        params=("prob",),
        lower=(_TINY,),
        upper=(1 - _TINY,),
        make=lambda prob: stats.geom(prob, loc=-1),
        start=lambda x: {"prob": 1 / (1 + np.mean(x))},
        discrete=True,
    ),
    "negative binomial": dict(  # (size, mu) parametrisation, as MASS
        params=("size", "mu"),
        lower=(_TINY, _TINY),
        make=lambda size, mu: stats.nbinom(size, size / (size + mu)),
        start=_start_nbinom,
        discrete=True,
    ),
}

_ALIASES = {
    "norm": "normal",
    "gaussian": "normal",
    "log-normal": "lognormal",
    "lnorm": "lognormal",
    "exp": "exponential",
    "chisq": "chi-squared",
    "chi2": "chi-squared",
    "chi-square": "chi-squared",
    "student": "t",
    "pois": "poisson",
    "geom": "geometric",
    "nbinom": "negative binomial",
    "negative-binomial": "negative binomial",
    "logis": "logistic",
}

SUPPORTED = tuple(sorted(_DISTS))


# Adapter so a plain density function behaves like a frozen scipy dist.
class _CallableDist:
    """Wraps a user density f(x, **params[, log=]) with numeric cdf/ppf."""

    def __init__(self, f, params, has_log, cdf=None, discrete=False):
        self.f, self.params, self.has_log, self._cdf = f, params, has_log, cdf
        self.discrete = discrete

    def logpdf(self, x):
        x = np.asarray(x, float)
        if self.has_log:
            return np.asarray(self.f(x, **self.params, log=True), float)
        with np.errstate(divide="ignore"):
            return np.log(np.asarray(self.f(x, **self.params), float))

    def pdf(self, x):
        x = np.asarray(x, float)
        if self.has_log:
            return np.asarray(self.f(x, **self.params, log=False), float)
        return np.asarray(self.f(x, **self.params), float)

    def cdf(self, q):
        q = np.atleast_1d(np.asarray(q, float))
        if self._cdf is not None:
            return np.asarray(self._cdf(q, **self.params), float)

        def dens(t):
            return float(self.pdf(np.array([t]))[0])

        out = np.empty_like(q)
        for i, qi in enumerate(q):
            out[i] = integrate.quad(dens, -_INF, qi, limit=200)[0]
        return np.clip(out, 0, 1)

    def ppf(self, p):
        p = np.atleast_1d(np.asarray(p, float))
        out = np.empty_like(p)
        for i, pi in enumerate(p):
            lo, hi = -1.0, 1.0
            while self.cdf(lo)[0] > pi:
                lo *= 2
            while self.cdf(hi)[0] < pi:
                hi *= 2
            out[i] = optimize.brentq(lambda t: self.cdf(t)[0] - pi, lo, hi)
        return out

    def rvs(self, size=None, random_state=None):
        """Inverse-CDF sampling (continuous densities only; can be slow)."""
        if self.discrete:
            raise NotImplementedError(
                "simulation from a custom discrete density is not supported"
            )
        rng = np.random.default_rng(random_state)
        u = rng.uniform(size=size)
        return self.ppf(np.ravel(u)).reshape(np.shape(u))
