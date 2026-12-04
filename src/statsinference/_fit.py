"""Single maximum-likelihood fit (internal engine behind StatsInference)."""

from __future__ import annotations

import inspect
import warnings
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import optimize, stats

from . import _plots
from ._distributions import (
    _ALIASES,
    _DISTS,
    _INF,
    _TINY,
    SUPPORTED,
    _CallableDist,
)


class _SingleFit:
    """One maximum-likelihood fit (internal; use StatsInference).

    Parameters
    ----------
    x : array-like
        Non-empty numeric vector with no NaN or infinite values.
    densfun : str, scipy distribution, or callable
        * a name from ``SUPPORTED`` (case-insensitive; aliases such as
          "lognormal"/"log-normal", "nbinom" are accepted). Parameter names
          follow R, e.g. gamma(shape, rate), weibull(shape, scale);
        * a scipy distribution such as ``scipy.stats.gamma``; parameters are
          its shape names plus ``loc`` and ``scale`` (``loc`` only for
          discrete ones);
        * a density function ``f(x, **params)``, optionally with a ``log``
          keyword (used for numerical stability when present). ``start``
          is then required.
    start : dict, optional
        Starting values, by name. Defaults are computed for named and scipy
        distributions. Not allowed for "normal" (closed-form fit), as in R.
    fixed : dict, optional
        Parameters held fixed (the R version's ``...``). Removed from the
        default ``start``.
    lower, upper : dict, optional
        Bounds on parameters, by name. Named distributions already bound
        positive parameters away from zero.
    method : str, default "L-BFGS-B"
        Any ``scipy.optimize.minimize`` method.
    cdf : callable, optional
        Only for a density function: ``cdf(q, **params)``. Without it the
        CDF is integrated numerically (slower) for the CDF/Q-Q/P-P plots.
    discrete : bool, optional
        Only for a density function: treat the data as counts.

    Attributes
    ----------
    estimate, sd : dict
        Estimates and their standard errors.
    vcov : ndarray
        Variance-covariance matrix (order of ``param_names``).
    loglik, aic, bic, n, converged, message
    """

    def __init__(
        self,
        x,
        densfun,
        start: Mapping | None = None,
        fixed: Mapping | None = None,
        lower: Mapping | None = None,
        upper: Mapping | None = None,
        method: str = "L-BFGS-B",
        cdf: Callable | None = None,
        discrete: bool | None = None,
    ):
        x = np.asarray(x)
        if x.size == 0 or not np.issubdtype(x.dtype, np.number):
            raise ValueError("'x' must be a non-empty numeric vector")
        x = x.astype(float).ravel()
        if not np.all(np.isfinite(x)):
            raise ValueError("'x' contains missing or infinite values")
        self.x, self.n = x, x.size
        self.fixed = dict(fixed or {})
        self.method = method
        self._user_cdf = cdf
        start = None if start is None else dict(start)

        # ---- resolve densfun -------------------------------------------
        if isinstance(densfun, str):
            key = densfun.strip().lower()
            key = _ALIASES.get(key, key)
            if key not in _DISTS:
                raise ValueError(
                    f"unsupported distribution '{densfun}'. "
                    f"Choose from: {', '.join(SUPPORTED)}"
                )
            spec = _DISTS[key]
            self.kind, self.name = "named", key
            self.discrete = spec.get("discrete", False)
            self._make = spec["make"]
            all_names = spec["params"]
            bnd_lo = dict(zip(all_names, spec["lower"]))
            bnd_hi = dict(
                zip(all_names, spec.get("upper", (_INF,) * len(all_names)))
            )
            if key == "normal":
                if start is not None:
                    raise ValueError(
                        "supplying pars for the Normal "
                        "distribution is not supported"
                    )
                self._fit_normal()
                return
            if start is None:
                start = {k: float(v) for k, v in spec["start"](x).items()}
                start = {k: v for k, v in start.items() if k not in self.fixed}

        elif isinstance(densfun, (stats.rv_continuous, stats.rv_discrete)):
            self.kind, self.name = "scipy", densfun.name
            self.discrete = isinstance(densfun, stats.rv_discrete)
            shapes = [
                s.strip()
                for s in (densfun.shapes or "").split(",")
                if s.strip()
            ]
            all_names = tuple(
                shapes + (["loc"] if self.discrete else ["loc", "scale"])
            )
            self._make = lambda **p: densfun(**p)
            bnd_lo = {"scale": _TINY} if not self.discrete else {}
            bnd_hi = {}
            if start is None:
                if self.discrete:
                    raise ValueError(
                        "'start' must be supplied for discrete "
                        "scipy distributions"
                    )
                f_kw = {
                    ("f" + k if k in ("loc", "scale") else "f" + k): v
                    for k, v in self.fixed.items()
                }
                guess = densfun.fit(x, **f_kw)
                start = {
                    k: float(v)
                    for k, v in zip(all_names, guess)
                    if k not in self.fixed
                }

        elif callable(densfun):
            if start is None or not isinstance(start, Mapping):
                raise ValueError(
                    "'start' must be a named dict for a density function"
                )
            self.kind = "callable"
            self.name = getattr(densfun, "__name__", "custom")
            self.discrete = bool(discrete)
            try:
                has_log = "log" in inspect.signature(densfun).parameters
            except (TypeError, ValueError):
                has_log = False
            fixed_ = self.fixed
            is_discrete = self.discrete
            self._make = lambda **p: _CallableDist(
                densfun, {**p}, has_log, cdf, is_discrete
            )
            all_names = tuple(start) + tuple(fixed_)
            bnd_lo, bnd_hi = {}, {}
        else:
            raise TypeError(
                "'densfun' must be a name, a scipy distribution "
                "or a function"
            )

        if not start:
            raise ValueError("'start' must be a non-empty named dict")
        unknown = set(start) - set(all_names)
        if unknown:
            raise ValueError(
                f"unknown parameter(s) in start: {sorted(unknown)}; "
                f"expected {list(all_names)}"
            )
        bnd_lo.update(lower or {})
        bnd_hi.update(upper or {})
        self.param_names = list(start)
        self.start = start
        self._bounds = [
            (
                None if not np.isfinite(bnd_lo.get(k, -_INF)) else bnd_lo[k],
                None if not np.isfinite(bnd_hi.get(k, _INF)) else bnd_hi[k],
            )
            for k in self.param_names
        ]
        self._fit_mle()

    # ---------------------------------------------------------------- core
    def _frozen(self, theta=None):
        """Frozen distribution at parameter vector theta (default: estimate)."""
        if theta is None:
            p = dict(self.estimate)
        else:
            p = dict(zip(self.param_names, theta))
        return self._make(**p, **self.fixed)

    def _logdens(self, dist, x):
        return (
            dist.logpmf(x)
            if (self.discrete and self.kind != "callable")
            else dist.logpdf(x)
        )

    def _nll(self, theta):
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ll = np.sum(self._logdens(self._frozen(theta), self.x))
        except (ValueError, ZeroDivisionError, OverflowError):
            return 1e300
        return -ll if np.isfinite(ll) else 1e300

    def _fit_mle(self):
        theta0 = np.array([self.start[k] for k in self.param_names], float)
        bounds = (
            self._bounds
            if self.method
            in (
                "L-BFGS-B",
                "TNC",
                "SLSQP",
                "Powell",
                "Nelder-Mead",
                "trust-constr",
            )
            else None
        )
        res = optimize.minimize(
            self._nll, theta0, method=self.method, bounds=bounds
        )
        # Gradient methods can stop early ("converged") after stepping into a
        # region where the density is invalid. Always check with a
        # derivative-free Nelder-Mead pass; if it finds a better point,
        # polish that point with the main method again. Keep the best.
        nm_opts = {"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-10}
        tried = [res]
        if self.method != "Nelder-Mead":
            x_nm = res.x if res.fun < 1e299 else theta0
            res_nm = optimize.minimize(
                self._nll,
                x_nm,
                method="Nelder-Mead",
                bounds=bounds,
                options=nm_opts,
            )
            tried.append(res_nm)
            if res_nm.fun < res.fun - 1e-8 * (1 + abs(res.fun)):
                tried.append(
                    optimize.minimize(
                        self._nll, res_nm.x, method=self.method, bounds=bounds
                    )
                )
        res = min(tried, key=lambda r: r.fun)
        # Converged if some run reported success at (numerically) this optimum.
        tol = 1e-6 * (1 + abs(res.fun))
        ok = [r for r in tried if r.success and r.fun <= res.fun + tol]
        self._opt = res
        self.converged = bool(ok) and res.fun < 1e299
        if ok and not res.success:
            res = ok[0] if ok[0].fun <= res.fun + tol else res
        self.message = str(res.message)
        self.estimate = dict(zip(self.param_names, map(float, res.x)))
        self.loglik = -float(res.fun)
        self.vcov = self._vcov(res.x)
        se = (
            np.sqrt(np.diag(self.vcov))
            if self.vcov is not None
            else np.full(len(res.x), np.nan)
        )
        self.sd = dict(zip(self.param_names, map(float, se)))
        if not self.converged:
            warnings.warn(
                f"optimizer did not report convergence: {self.message}"
            )

    def _vcov(self, theta):
        """Inverse of the numerical Hessian of the negative log-likelihood."""
        k = len(theta)
        h = 1e-4 * np.maximum(np.abs(theta), 1e-2)
        H = np.empty((k, k))
        f0 = self._nll(theta)
        for i in range(k):
            for j in range(i, k):
                ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
                if i == j:
                    H[i, i] = (
                        self._nll(theta + ei) - 2 * f0 + self._nll(theta - ei)
                    ) / h[i] ** 2
                else:
                    H[i, j] = H[j, i] = (
                        self._nll(theta + ei + ej)
                        - self._nll(theta + ei - ej)
                        - self._nll(theta - ei + ej)
                        + self._nll(theta - ei - ej)
                    ) / (4 * h[i] * h[j])
        try:
            V = np.linalg.inv(H)
            if np.any(np.diag(V) < 0) or not np.all(np.isfinite(V)):
                raise np.linalg.LinAlgError
            return V
        except np.linalg.LinAlgError:
            warnings.warn("Hessian not invertible: standard errors unavailable")
            return np.full((k, k), np.nan)

    def _fit_normal(self):
        """Closed-form MLE, exactly as the R version."""
        n, x = self.n, self.x
        mx, sd0 = float(np.mean(x)), float(
            np.std(x)
        )  # ddof=0 = sqrt((n-1)/n)*sd
        self.param_names = ["mean", "sd"]
        self.start = None
        self.estimate = {"mean": mx, "sd": sd0}
        self.sd = {"mean": sd0 / np.sqrt(n), "sd": sd0 / np.sqrt(2 * n)}
        self.vcov = np.diag([self.sd["mean"] ** 2, self.sd["sd"] ** 2])
        self.loglik = float(np.sum(stats.norm.logpdf(x, mx, sd0)))
        self.converged, self.message = True, "closed form"
        self._opt = None

    # ------------------------------------------------------------- results
    @property
    def dist(self):
        """The fitted distribution (frozen scipy object or adapter)."""
        return self._frozen()

    @property
    def k(self):
        return len(self.param_names)

    @property
    def aic(self):
        return 2 * self.k - 2 * self.loglik

    @property
    def bic(self):
        return np.log(self.n) * self.k - 2 * self.loglik

    def _cdf(self, q):
        return np.asarray(self.dist.cdf(q), float)

    def _ppf(self, p):
        return np.asarray(self.dist.ppf(p), float)

    def gof(self) -> dict:
        """Goodness-of-fit statistics (continuous fits only), plus AIC/BIC.

        KS p-values assume the parameters were known in advance, so they are
        optimistic when the parameters were estimated from the same data.
        """
        out = {"aic": self.aic, "bic": self.bic}
        if self.discrete:
            return out
        xs = np.sort(self.x)
        n = self.n
        F = np.clip(self._cdf(xs), 1e-300, 1 - 1e-16)
        i = np.arange(1, n + 1)
        ks = max(np.max(i / n - F), np.max(F - (i - 1) / n))
        out["ks"] = float(ks)
        out["ks_pvalue"] = float(stats.kstwo.sf(ks, n))
        out["cvm"] = float(
            1 / (12 * n) + np.sum((F - (2 * i - 1) / (2 * n)) ** 2)
        )
        out["ad"] = float(
            -n - np.mean((2 * i - 1) * (np.log(F) + np.log1p(-F[::-1])))
        )
        return out

    def summary(self, digits: int = 4) -> str:
        lines = [
            f"Fitting of the distribution '{self.name}' by maximum likelihood",
            "Parameters:",
            f"  {'':<10}{'estimate':>14}{'Std. Error':>14}",
        ]
        for k in self.param_names:
            lines.append(
                f"  {k:<10}{self.estimate[k]:>14.{digits}g}"
                f"{self.sd[k]:>14.{digits}g}"
            )
        if self.fixed:
            lines.append(
                "Fixed parameters: "
                + ", ".join(f"{k} = {v:g}" for k, v in self.fixed.items())
            )
        lines += [
            f"Loglikelihood: {self.loglik:.{digits}g}   "
            f"AIC: {self.aic:.{digits}g}   BIC: {self.bic:.{digits}g}",
            f"n = {self.n}   converged: {self.converged}",
        ]
        g = self.gof()
        if "ks" in g:
            lines.append(
                f"KS: {g['ks']:.{digits}g} (p = {g['ks_pvalue']:.3g})   "
                f"CvM: {g['cvm']:.{digits}g}   AD: {g['ad']:.{digits}g}"
            )
        text = "\n".join(lines)
        print(text)
        return text

    def simulate(self, size=None, seed=None):
        """Random draws from the fitted distribution.

        ``seed`` may be an int, a ``numpy.random.Generator`` or None.
        """
        rng = np.random.default_rng(seed)
        return self.dist.rvs(size=size, random_state=rng)

    def to_dict(self) -> dict:
        """Same fields the R function returns, plus the extras."""
        return {
            "estimate": self.estimate,
            "sd": self.sd,
            "vcov": self.vcov,
            "n": self.n,
            "loglik": self.loglik,
            "aic": self.aic,
            "bic": self.bic,
            "convergence": 0 if self.converged else 1,
            "objective": -self.loglik,
        }

    def __repr__(self):
        est = ", ".join(
            f"{k}={v:.4g} ({self.sd[k]:.2g})" for k, v in self.estimate.items()
        )
        return f"<fit {self.name}: {est}; loglik={self.loglik:.4g}>"

    # --------------------------------------------------------------- plots
    def plot(self, **kwargs):
        """2x2 panel: density, CDF, Q-Q, P-P (as plot.fitdist in R)."""
        return _plots._plot_fits([self], **kwargs)

    def denscomp(self, ax=None, **kw):
        return _plots._panel("density", [self], ax, **kw)

    def cdfcomp(self, ax=None, **kw):
        return _plots._panel("cdf", [self], ax, **kw)

    def qqcomp(self, ax=None, **kw):
        return _plots._panel("qq", [self], ax, **kw)

    def ppcomp(self, ax=None, **kw):
        return _plots._panel("pp", [self], ax, **kw)


def _compare_table(
    fits: Sequence[_SingleFit],
    labels: Sequence[str] | None = None,
    sort_by: str = "aic",
):
    """Table of loglik, AIC, BIC and GOF statistics (like gofstat()).

    Returns a pandas DataFrame if pandas is installed, else a list of dicts.
    """
    labels = labels or [f.name for f in fits]
    rows = []
    for lab, f in zip(labels, fits):
        g = f.gof()
        rows.append(
            {
                "distribution": lab,
                "k": f.k,
                "loglik": f.loglik,
                "aic": g["aic"],
                "bic": g["bic"],
                "ks": g.get("ks"),
                "cvm": g.get("cvm"),
                "ad": g.get("ad"),
            }
        )
    rows.sort(key=lambda r: r[sort_by])
    try:
        import pandas as pd

        return pd.DataFrame(rows).set_index("distribution")
    except ImportError:
        return rows
