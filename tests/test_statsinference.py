import numpy as np
import pytest
from scipy import stats

from statsinference import SUPPORTED, StatsInference


@pytest.fixture(scope="module")
def gamma_data():
    return np.random.default_rng(1).gamma(2, 1.5, 300)


def test_gamma_matches_scipy(gamma_data):
    si = StatsInference(gamma_data).fit("gamma")
    a, _, scale = stats.gamma.fit(gamma_data, floc=0)
    assert si.estimate["shape"] == pytest.approx(a, rel=1e-4)
    assert si.estimate["rate"] == pytest.approx(1 / scale, rel=1e-4)
    assert np.all(np.isfinite(list(si.sd.values())))


def test_normal_closed_form(gamma_data):
    si = StatsInference(gamma_data, "normal")
    assert si.estimate["sd"] == pytest.approx(np.std(gamma_data))
    with pytest.raises(ValueError):
        StatsInference(gamma_data, "normal", start={"mean": 0})


@pytest.mark.parametrize("name", [d for d in SUPPORTED])
def test_every_named_distribution_fits(name):
    rng = np.random.default_rng(2)
    data = {
        "beta": rng.beta(2, 5, 300),
        "poisson": rng.poisson(3, 300),
        "geometric": rng.geometric(0.3, 300) - 1,
        "negative binomial": rng.negative_binomial(3, 0.4, 300),
        "f": rng.f(5, 20, 300),
        "chi-squared": rng.chisquare(4, 300),
    }.get(name, rng.gamma(3, 1, 300))
    si = StatsInference(data).fit(name)
    assert si.converged and np.isfinite(si.loglik)


def test_select_picks_true_family(gamma_data):
    si = StatsInference(gamma_data).select(verbose=0, progress=False)
    assert si.best_dist == "gamma"
    assert si.table["weight"].sum() == pytest.approx(1)


def test_select_counts_only_uses_count_models():
    c = np.random.default_rng(3).negative_binomial(3, 0.4, 400)
    si = StatsInference(c).select(verbose=0, progress=False)
    assert set(si.fits) == {"poisson", "geometric", "negative binomial"}
    assert si.best_dist == "negative binomial"


def test_select_bic_skips_unsupported_and_options():
    y = np.random.default_rng(4).standard_t(5, 400)
    si = StatsInference(y).select(
        ["normal", "t", "gamma"],
        criterion="bic",
        options={"t": {"fixed": {"df": 5}}},
        verbose=0,
        progress=False,
    )
    assert "gamma" in si.failures
    assert set(si.fits["t"].estimate) == {"m", "s"}


def test_simulate(gamma_data):
    si = StatsInference(gamma_data).select(
        ["gamma", "weibull"], verbose=0, progress=False
    )
    a = si.simulate(5000, seed=123)
    b = si.simulate(5000, seed=123)
    assert a.shape == (5000,) and np.array_equal(a, b)
    assert np.mean(a) == pytest.approx(np.mean(gamma_data), rel=0.08)
    w = si.simulate((10, 3), seed=1, dist="Weibull")
    assert w.shape == (10, 3)
    with pytest.raises(KeyError):
        si.simulate(10, dist="cauchy")


def test_simulate_counts_are_integers():
    c = np.random.default_rng(5).poisson(4, 300)
    s = StatsInference(c, "poisson").simulate(100, seed=1)
    assert np.all(s == np.round(s))


def test_custom_density_and_simulation(gamma_data):
    def dg(x, shape, rate, log=False):
        f = stats.gamma.logpdf if log else stats.gamma.pdf
        return f(x, shape, scale=1 / rate)

    si = StatsInference(gamma_data).fit(dg, start={"shape": 1, "rate": 1})
    ref = StatsInference(gamma_data).fit("gamma")
    assert si.estimate["shape"] == pytest.approx(
        ref.estimate["shape"], rel=1e-3
    )
    s = si.simulate(50, seed=1)
    assert s.shape == (50,) and np.all(s > 0)


def test_scipy_distribution(gamma_data):
    si = StatsInference(gamma_data).fit(stats.gamma, fixed={"loc": 0})
    assert si.estimate["a"] == pytest.approx(2.2558, rel=1e-3)


def test_input_validation():
    for bad in ([], [1.0, np.nan], ["a"]):
        with pytest.raises(ValueError):
            StatsInference(bad)
    with pytest.raises(ValueError):
        StatsInference([1.0, 2.0, 3.0]).fit("nope")
    with pytest.raises(AttributeError):
        StatsInference([1.0, 2.0]).estimate


def test_plots_run(gamma_data):
    si = StatsInference(gamma_data).select(
        ["gamma", "weibull", "lognormal"], verbose=0, progress=False
    )
    assert si.plot() is not None
    assert si.plot_compare(top=2) is not None


def test_custom_density_does_not_stop_early():
    # L-BFGS-B alone stops after 2 iterations here (loglik -753.9).
    def dgamma(x, shape, rate, log=False):
        f = stats.gamma.logpdf if log else stats.gamma.pdf
        return f(x, shape, scale=1 / rate)

    x = np.random.default_rng(3).gamma(2, 1.5, size=300)
    si = StatsInference(x).fit(dgamma, start={"shape": 1, "rate": 1})
    ref = StatsInference(x).fit("gamma")
    assert si.loglik == pytest.approx(ref.loglik, abs=1e-4)
