"""The public StatsInference class."""

from __future__ import annotations

import warnings

import numpy as np

from ._distributions import _ALIASES, _DISTS, SUPPORTED
from ._fit import _SingleFit, _compare_table
from ._plots import _plot_fits

# Which named distributions make sense for which data.
_POSITIVE = {"lognormal", "gamma", "weibull", "exponential", "chi-squared", "f"}
_UNIT = {"beta"}
_REAL = {"normal", "cauchy", "logistic", "t"}
_COUNT = {"poisson", "geometric", "negative binomial"}


def _is_count_data(x):
    return bool(np.all(x >= 0) and np.all(x == np.round(x)))


def _supports(name, x):
    """True if a named distribution's support contains all of the data."""
    if name in _COUNT:
        return _is_count_data(x)
    if name in _POSITIVE:
        return bool(np.all(x > 0))
    if name in _UNIT:
        return bool(np.all((x > 0) & (x < 1)))
    return True


class _Progress:
    """tqdm if installed, else a plain one-line counter (or nothing)."""

    def __init__(self, total, enabled):
        self.bar, self.total, self.i, self.enabled = None, total, 0, enabled
        if enabled:
            try:
                from tqdm.auto import tqdm

                self.bar = tqdm(total=total, desc="Fitting", unit="dist")
            except ImportError:
                pass

    def update(self, label):
        self.i += 1
        if not self.enabled:
            return
        if self.bar is not None:
            self.bar.set_postfix_str(label)
            self.bar.update(1)
        else:
            print(f"\r[{self.i}/{self.total}] {label:<20}", end="", flush=True)

    def close(self):
        if self.bar is not None:
            self.bar.close()
        elif self.enabled:
            print()


class StatsInference:
    """Fit univariate distributions to data by maximum likelihood.

    Parameters
    ----------
    x : array-like
        Non-empty numeric vector with no NaN or infinite values.
    densfun : optional
        If given, fit it straight away
        (same as ``StatsInference(x).fit(densfun)``).
    **fit_kwargs
        Passed on to :meth:`fit`.

    After :meth:`fit` or :meth:`select`, the chosen fit's results are
    available directly on the object: ``estimate``, ``sd``, ``vcov``,
    ``loglik``, ``aic``, ``bic``, ``n``, ``converged``, ``dist`` (the fitted
    scipy distribution), and the methods ``summary()``, ``gof()``,
    ``plot()``, ``denscomp()``, ``cdfcomp()``, ``qqcomp()``, ``ppcomp()``.
    """

    def __init__(self, x, densfun=None, **fit_kwargs):
        x = np.asarray(x)
        if x.size == 0 or not np.issubdtype(x.dtype, np.number):
            raise ValueError("'x' must be a non-empty numeric vector")
        x = x.astype(float).ravel()
        if not np.all(np.isfinite(x)):
            raise ValueError("'x' contains missing or infinite values")
        self.x = x
        self.result = None  # the chosen fit
        self.fits = {}  # label -> fit, for every successful fit
        self.failures = {}  # label -> error message
        self.table = None  # ranking from select()
        self.criterion = None
        if densfun is not None:
            self.fit(densfun, **fit_kwargs)

    # -------------------------------------------------------------- fitting
    def fit(
        self,
        densfun,
        start=None,
        fixed=None,
        lower=None,
        upper=None,
        method="L-BFGS-B",
        cdf=None,
        discrete=None,
        label=None,
    ):
        """Fit one distribution; it becomes the current result.

        ``densfun`` is a supported name (see ``SUPPORTED``), a scipy
        distribution such as ``scipy.stats.gamma``, or a density function
        ``f(x, **params[, log=])`` (then ``start`` is required).

        start, fixed, lower, upper : dict, optional
            Keyed by parameter name. ``fixed`` holds parameters that are not
            estimated (R's ``...``). Not allowed: ``start`` for "normal",
            which is fitted in closed form.
        method : any ``scipy.optimize.minimize`` method.
        cdf, discrete : only for a density function (numeric CDF otherwise).
        label : name under which the fit is stored in ``self.fits``.
        """
        f = _SingleFit(
            self.x,
            densfun,
            start=start,
            fixed=fixed,
            lower=lower,
            upper=upper,
            method=method,
            cdf=cdf,
            discrete=discrete,
        )
        self.fits[label or f.name] = f
        self.result = f
        return self

    def select(
        self,
        distributions=None,
        criterion="aic",
        verbose=1,
        progress=True,
        options=None,
    ):
        """Fit several distributions and keep the best by AIC or BIC.

        Parameters
        ----------
        distributions : list, optional
            Names from ``SUPPORTED`` and/or scipy distribution objects.
            Default: every named distribution whose support fits the data
            (count distributions for non-negative integers, otherwise the
            continuous ones; positive-only and (0, 1) ones only when the
            data allow them).
        criterion : {"aic", "bic"}
        verbose : int
            0 = silent, 1 = print the ranking at the end,
            2 = also print each fit (or failure) as it happens.
        progress : bool
            Show a progress bar (tqdm if installed, else a counter).
        options : dict, optional
            Per-distribution keyword arguments for :meth:`fit`, keyed by
            label, e.g. ``{"t": {"fixed": {"df": 5}}}``.

        Returns
        -------
        self, with ``result`` set to the best fit, ``table`` holding the
        ranking (criterion, delta, Akaike/Schwarz weights) and ``fits``
        holding every successful fit.
        """
        criterion = criterion.lower()
        if criterion not in ("aic", "bic"):
            raise ValueError("criterion must be 'aic' or 'bic'")
        options = options or {}

        if distributions is None:
            # Never mix count and continuous models: their likelihoods
            # (probabilities vs densities) are not comparable by AIC/BIC.
            pool = (
                sorted(_COUNT)
                if _is_count_data(self.x)
                else [d for d in SUPPORTED if d not in _COUNT]
            )
            candidates = [d for d in pool if _supports(d, self.x)]
        else:
            candidates = list(distributions)
        if not candidates:
            raise ValueError("no candidate distributions to fit")

        labels = []
        for d in candidates:
            if isinstance(d, str):
                key = _ALIASES.get(d.strip().lower(), d.strip().lower())
                labels.append(key)
            else:
                labels.append(getattr(d, "name", str(d)))

        bar = _Progress(len(candidates), progress)
        self.failures = {}
        fitted = {}
        try:
            for d, lab in zip(candidates, labels):
                if (
                    isinstance(d, str)
                    and lab in _DISTS
                    and not _supports(lab, self.x)
                ):
                    self.failures[lab] = (
                        "data outside the distribution's support"
                    )
                else:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            f = _SingleFit(self.x, d, **options.get(lab, {}))
                        if not np.isfinite(f.loglik):
                            raise RuntimeError("non-finite log-likelihood")
                        fitted[lab] = f
                        if verbose >= 2:
                            crit = getattr(f, criterion)
                            flag = "" if f.converged else "   (not converged)"
                            self._say(
                                f"  {lab:<20} loglik = {f.loglik:12.4f}   "
                                f"{criterion.upper()} = {crit:12.4f}{flag}",
                                bar,
                            )
                    except Exception as e:  # keep going, record why
                        self.failures[lab] = f"{type(e).__name__}: {e}"
                        if verbose >= 2:
                            self._say(
                                f"  {lab:<20} failed: {self.failures[lab]}", bar
                            )
                bar.update(lab)
        finally:
            bar.close()

        if not fitted:
            raise RuntimeError(f"every fit failed: {self.failures}")

        self.fits.update(fitted)
        self.criterion = criterion
        self.table = self._rank(fitted, criterion)
        best = min(fitted, key=lambda k: getattr(fitted[k], criterion))
        self.result = fitted[best]

        if verbose >= 1:
            print(self._format_table())
            if self.failures:
                print(
                    "Skipped / failed: "
                    + "; ".join(f"{k} ({v})" for k, v in self.failures.items())
                )
            print(f"Best by {criterion.upper()}: {best}")
        return self

    @staticmethod
    def _say(msg, bar):
        if bar.bar is not None:
            bar.bar.write(msg)
        else:
            print("\r" + msg if bar.enabled else msg)

    @staticmethod
    def _rank(fitted, criterion):
        rows = []
        for lab, f in fitted.items():
            g = f.gof()
            rows.append(
                {
                    "distribution": lab,
                    "k": f.k,
                    "loglik": f.loglik,
                    "aic": f.aic,
                    "bic": f.bic,
                    "ks": g.get("ks"),
                    "converged": f.converged,
                }
            )
        rows.sort(key=lambda r: r[criterion])
        best = rows[0][criterion]
        w = np.array([np.exp(-0.5 * (r[criterion] - best)) for r in rows])
        w /= w.sum()
        for r, wi in zip(rows, w):
            r["delta"] = r[criterion] - best
            r["weight"] = float(wi)
        cols = [
            "distribution",
            "k",
            "loglik",
            "aic",
            "bic",
            "delta",
            "weight",
            "ks",
            "converged",
        ]
        rows = [{c: r[c] for c in cols} for r in rows]
        try:
            import pandas as pd

            return pd.DataFrame(rows).set_index("distribution")
        except ImportError:
            return rows

    def _format_table(self):
        rows = (
            self.table.reset_index().to_dict("records")
            if hasattr(self.table, "reset_index")
            else self.table
        )
        head = (
            f"{'distribution':<20}{'k':>3}{'loglik':>12}{'AIC':>12}{'BIC':>12}"
            f"{'delta':>10}{'weight':>9}"
        )
        out = [head, "-" * len(head)]
        for r in rows:
            out.append(
                f"{r['distribution']:<20}{r['k']:>3}{r['loglik']:>12.3f}"
                f"{r['aic']:>12.3f}{r['bic']:>12.3f}{r['delta']:>10.3f}"
                f"{r['weight']:>9.3f}{'' if r['converged'] else '  *'}"
            )
        if any(not r["converged"] for r in rows):
            out.append("* optimizer did not report convergence")
        return "\n".join(out)

    # ------------------------------------------------------------- results
    @property
    def best_dist(self):
        """Name of the chosen distribution (None before fitting)."""
        return None if self.result is None else self.result.name

    def simulate(self, size=None, seed=None, dist=None):
        """Simulate from the fitted distribution.

        Parameters
        ----------
        size : int or tuple of ints, optional
            Output shape; None returns a single draw.
        seed : int, numpy.random.Generator or None
            For reproducible draws.
        dist : str, optional
            Label of another stored fit (see ``self.fits``); default is the
            chosen one (``best_dist``).

        Example
        -------
        >>> si = StatsInference(x).select(verbose=0)
        >>> sims = si.simulate(1000, seed=123)
        """
        if dist is None:
            if self.result is None:
                raise AttributeError("call fit() or select() before simulate()")
            f = self.result
        else:
            key = (
                _ALIASES.get(dist.strip().lower(), dist.strip().lower())
                if dist not in self.fits
                else dist
            )
            if key not in self.fits:
                raise KeyError(
                    f"no fit named '{dist}'; available: {list(self.fits)}"
                )
            f = self.fits[key]
        return f.simulate(size=size, seed=seed)

    def __getattr__(self, name):
        # Delegate estimate, sd, aic, summary(), plot(), ... to the chosen fit.
        result = self.__dict__.get("result")
        if result is None:
            raise AttributeError(
                f"'{name}' is not available yet: call fit() or select() first"
            )
        return getattr(result, name)

    def compare(self, labels=None, sort_by=None):
        """GOF table (loglik, AIC, BIC, KS, CvM, AD) for the given fits."""
        labels = labels or list(self.fits)
        return _compare_table(
            [self.fits[k] for k in labels],
            labels,
            sort_by=sort_by or self.criterion or "aic",
        )

    def plot_compare(self, labels=None, top=None, **kwargs):
        """Overlay several fits on the four diagnostic panels.

        By default the ``top`` best (3 if ``select()`` was run) are shown.
        """
        if labels is None:
            if self.table is not None:
                order = (
                    list(self.table.index)
                    if hasattr(self.table, "index")
                    else [r["distribution"] for r in self.table]
                )
                labels = order[: top or 3]
            else:
                labels = list(self.fits)[:top] if top else list(self.fits)
        return _plot_fits(
            [self.fits[k] for k in labels], labels=labels, **kwargs
        )

    def __repr__(self):
        if self.result is None:
            return f"<StatsInference n={self.x.size}, not fitted>"
        return f"<StatsInference n={self.x.size}, {self.result!r}>"
