"""fitdistrplus-style diagnostic panels: density, CDF, Q-Q, P-P."""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

# Colors for fitted curves, assigned in fixed order (blue, orange, aqua, ...).
_SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
_DATA_FILL = "#c9c9c9"  # neutral gray for the empirical data
_DATA_EDGE = "#8a8a8a"
_REF_LINE = "#6b6b6b"


# --------------------------------------------------------------------------
# Named distributions. Parameter names follow R, so code ports 1:1.


def _plot_fits(
    fits: Sequence,
    labels: Sequence[str] | None = None,
    bins="auto",
    figsize=(10, 8),
):
    """The four fitdistrplus panels with all fits overlaid."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for ax, kind in zip(axes.flat, ("density", "cdf", "qq", "pp")):
        _panel(
            kind, fits, ax, labels=labels, bins=bins, legend=(kind == "density")
        )
    fig.tight_layout()
    return fig


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors="#5c5c5c")
    ax.grid(True, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def _panel(kind, fits, ax=None, labels=None, bins="auto", legend=True):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    if len(fits) > len(_SERIES):
        raise ValueError(
            f"at most {len(_SERIES)} fits can be overlaid; "
            "fold the rest into another figure"
        )
    labels = list(labels or [f.name for f in fits])
    x = fits[0].x
    xs = np.sort(x)
    n = x.size
    discrete = fits[0].discrete
    pp = (np.arange(1, n + 1) - 0.5) / n
    lw = 2

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "density":
            if discrete:
                vals, counts = np.unique(x.astype(int), return_counts=True)
                ax.bar(
                    vals,
                    counts / n,
                    width=0.8,
                    color=_DATA_FILL,
                    edgecolor="white",
                    linewidth=2,
                    label="data",
                )
                grid = np.arange(vals.min(), vals.max() + 1)
                for f, lab, c in zip(fits, labels, _SERIES):
                    d = f.dist
                    y = d.pmf(grid) if hasattr(d, "pmf") else d.pdf(grid)
                    ax.plot(grid, y, "-o", color=c, lw=lw, ms=5, label=lab)
                ylabel = "probability"
            else:
                ax.hist(
                    x,
                    bins=bins,
                    density=True,
                    color=_DATA_FILL,
                    edgecolor="white",
                    linewidth=1,
                    label="data",
                )
                pad = 0.05 * (xs[-1] - xs[0])
                grid = np.linspace(xs[0] - pad, xs[-1] + pad, 400)
                for f, lab, c in zip(fits, labels, _SERIES):
                    ax.plot(grid, f.dist.pdf(grid), color=c, lw=lw, label=lab)
                ylabel = "density"
            _style(ax, "Empirical and theoretical densities", "data", ylabel)

        elif kind == "cdf":
            ax.step(
                xs,
                np.arange(1, n + 1) / n,
                where="post",
                color=_DATA_EDGE,
                lw=1.5,
                label="empirical",
            )
            if discrete:
                grid = np.arange(xs[0], xs[-1] + 1)
                for f, lab, c in zip(fits, labels, _SERIES):
                    ax.step(
                        grid,
                        f._cdf(grid),
                        where="post",
                        color=c,
                        lw=lw,
                        label=lab,
                    )
            else:
                pad = 0.05 * (xs[-1] - xs[0])
                grid = np.linspace(xs[0] - pad, xs[-1] + pad, 400)
                for f, lab, c in zip(fits, labels, _SERIES):
                    ax.plot(grid, f._cdf(grid), color=c, lw=lw, label=lab)
            _style(ax, "Empirical and theoretical CDFs", "data", "CDF")

        elif kind == "qq":
            lo, hi = xs[0], xs[-1]
            for f, lab, c in zip(fits, labels, _SERIES):
                q = f._ppf(pp)
                ax.scatter(
                    q,
                    xs,
                    s=16,
                    color=c,
                    alpha=0.75,
                    edgecolor="white",
                    linewidth=0.5,
                    label=lab,
                )
                fin = q[np.isfinite(q)]
                if fin.size:
                    lo, hi = min(lo, fin.min()), max(hi, fin.max())
            ax.plot([lo, hi], [lo, hi], color=_REF_LINE, lw=1, ls="--")
            _style(
                ax, "Q-Q plot", "theoretical quantiles", "empirical quantiles"
            )

        elif kind == "pp":
            emp = np.arange(1, n + 1) / (n + 1)
            for f, lab, c in zip(fits, labels, _SERIES):
                ax.scatter(
                    f._cdf(xs),
                    emp,
                    s=16,
                    color=c,
                    alpha=0.75,
                    edgecolor="white",
                    linewidth=0.5,
                    label=lab,
                )
            ax.plot([0, 1], [0, 1], color=_REF_LINE, lw=1, ls="--")
            _style(
                ax,
                "P-P plot",
                "theoretical probabilities",
                "empirical probabilities",
            )
        else:
            raise ValueError(kind)

    if legend and (len(fits) > 1 or kind in ("density", "cdf")):
        ax.legend(frameon=False, fontsize=9)
    return ax
