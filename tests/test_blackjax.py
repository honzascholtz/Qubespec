"""Fitting(sampler='blackjax'): the JAX prior/bijection, generated .jax models and NUTS fits.

Skipped when jax/blackjax are not installed (or cannot be imported, e.g. a jax release that
needs a newer numpy).
"""
import numpy as np
import pytest

try:
    import jax
    import blackjax  # noqa: F401  # pylint: disable=unused-import
except Exception as err:  # pylint: disable=broad-except
    pytest.skip(f'jax/blackjax not importable: {err}', allow_module_level=True)

# pylint: disable=wrong-import-position
import jax.numpy as jnp  # noqa: E402

from QubeSpec.Fitting import Fitting  # noqa: E402
from QubeSpec.Fitting import jax_sampling as js  # noqa: E402
from QubeSpec.Fitting.priors import logprior_general  # noqa: E402
from QubeSpec.Models import Halpha_models as H  # noqa: E402
from QubeSpec.Models import OIII_models as O  # noqa: E402
from test_generated_models import GENERATED  # noqa: E402
# pylint: enable=wrong-import-position

FAST = {'num_warmup': 300, 'num_samples': 300, 'num_chains': 2}

# One row per prior type: [code, a, b, lo, hi]
PR_CODE = np.array([[0, 1.0, 0.5, 0, 0],       # normal
                    [1, -2.0, 3.0, 0, 0],      # uniform
                    [2, 0.5, 0.3, 0, 0],       # lognormal (in log10)
                    [3, -3.0, 1.0, 0, 0],      # loguniform (bounds in log10)
                    [4, 3.0, 0.002, 2.99, 3.01],   # normal_hat
                    [5, 2.5, 0.2, 2.0, 3.0]])  # lognormal_hat (in log10)


def _jax_prior(theta, pr_code=PR_CODE):
    codes, pars = js.split_pr_code(pr_code)
    return float(js.logprior_jax(jnp.asarray(theta), codes, pars))


# --- Prior and bijection ------------------------------------------------------

def test_logprior_matches_numba_inside_bounds():
    rng = np.random.default_rng(0)
    codes, pars = js.split_pr_code(PR_CODE)
    lower, upper = js.transform_bounds(codes, pars)
    for _ in range(50):
        u = rng.normal(0, 2, len(codes))
        theta = np.asarray(js.forward(jnp.asarray(u), codes, lower, upper)[0])
        assert _jax_prior(theta) == pytest.approx(logprior_general(theta, PR_CODE), rel=1e-10)


@pytest.mark.parametrize('index, value', [(1, 3.5), (1, -2.5), (3, 20.), (3, 1e-4), (3, -1.),
                                          (4, 2.98), (4, 3.02), (5, 50.), (5, 2000.)])
def test_logprior_is_minus_inf_outside_bounds(index, value):
    theta = np.array([1.0, 0.0, 3.0, 1.0, 3.0, 300.])
    assert np.isfinite(_jax_prior(theta))
    theta[index] = value
    assert logprior_general(theta, PR_CODE) == -np.inf
    assert _jax_prior(theta) == -np.inf


def test_bijection_round_trip_and_bounds():
    codes, pars = js.split_pr_code(PR_CODE)
    lower, upper = js.transform_bounds(codes, pars)
    u = np.random.default_rng(1).normal(0, 3, (200, len(codes)))
    for row in u:
        theta = np.asarray(js.forward(jnp.asarray(row), codes, lower, upper)[0])
        bounded = np.isfinite(lower)
        assert np.all(theta[bounded] > lower[bounded]) and np.all(theta[bounded] < upper[bounded])
        assert theta[2] > 0   # lognormal
        np.testing.assert_allclose(js.inverse(theta, codes, lower, upper), row, rtol=1e-6,
                                   atol=1e-8)


def test_log_det_jacobian_matches_autodiff():
    codes, pars = js.split_pr_code(PR_CODE)
    lower, upper = js.transform_bounds(codes, pars)
    u = jnp.asarray(np.random.default_rng(2).normal(0, 1, len(codes)))
    jac = jax.jacfwd(lambda v: js.forward(v, codes, lower, upper)[0])(u)
    expected = np.linalg.slogdet(np.asarray(jac))[1]
    assert float(js.forward(u, codes, lower, upper)[1]) == pytest.approx(expected, rel=1e-10)


def test_padding_does_not_change_the_likelihood():
    wave = np.linspace(6300, 6900, 300)*4/1e4
    pars = [3.0, 0.1, 0.0, 1.0, 0.3, 350., 0.15, 0.2]
    flux = H.Halpha(wave, *pars) + np.random.default_rng(3).normal(0, 0.02, wave.size)
    error = np.full(wave.size, 0.02)
    padded = js.pad_data(wave, flux, error)
    assert len(padded[0]) % js.PAD_MULTIPLE == 0 and len(padded[0]) > wave.size

    def loglike(w, f, e, theta):
        return js.log_likelihood(theta, H.Halpha.jax, jnp.asarray(w), jnp.asarray(f),
                                 jnp.asarray(e)**2)

    theta = jnp.asarray(pars)*1.01
    value, grad = jax.value_and_grad(lambda t: loglike(wave, flux, error, t))(theta)
    value_p, grad_p = jax.value_and_grad(lambda t: loglike(*padded, t))(theta)
    assert float(value_p) == pytest.approx(float(value), rel=1e-12)
    np.testing.assert_allclose(np.asarray(grad_p), np.asarray(grad), rtol=1e-12)


# --- Models -------------------------------------------------------------------

@pytest.mark.parametrize('func', GENERATED, ids=lambda f: f.__name__)
def test_jax_model_matches_numpy(func):
    wave = np.linspace(3600, 6800, 2000)*4.0/1e4
    pars = [3.0 if lab in ('z', 'zBLR') else 300. if 'fwhm' in lab else -100. if 'vel' in lab
            else 0.4 for lab in func.labels]
    jitted = jax.jit(lambda theta: func.jax(wave, *theta))
    np.testing.assert_allclose(np.asarray(jitted(jnp.asarray(pars))), func(wave, *pars),
                               rtol=1e-10, atol=1e-12)


def test_numpy_only_model_is_rejected(halpha_spectrum):
    wave, flux, error, _ = halpha_spectrum()

    def numpy_model(x, *pars):
        return np.asarray(H.Halpha(x, *pars))

    fit = Fitting(wave, flux, error, 3.0, sampler='blackjax', blackjax=FAST)
    with pytest.raises(TypeError, match='jax.numpy'):
        fit.fitting_general(numpy_model, list(H.Halpha.labels))


# --- Fitting ------------------------------------------------------------------

@pytest.fixture(scope='module')
def halpha_fits():
    """One blackjax and one leastsq fit of the synthetic Halpha spectrum (shared, they are slow)."""
    from conftest import HALPHA_TRUTH, NOISE  # pylint: disable=import-outside-toplevel
    truth = HALPHA_TRUTH
    wave = np.linspace(6300, 6900, 600)*(1+truth['z'])/1e4
    flux = H.Halpha(wave, *truth.values()) + np.random.default_rng(0).normal(0, NOISE, wave.size)
    error = np.full(wave.size, NOISE)
    fits = {}
    for sampler in ('blackjax', 'leastsq'):
        fits[sampler] = Fitting(wave, flux, error, truth['z'], sampler=sampler, blackjax=FAST)
        fits[sampler].fitting_Halpha('gal')
    return fits, truth


def test_nuts_recovers_truth_and_agrees_with_leastsq(halpha_fits):
    fits, truth = halpha_fits
    nuts, lsq = fits['blackjax'], fits['leastsq']
    for name in ('Hal_peak', 'NII_peak', 'Nar_fwhm', 'SIIr_peak', 'SIIb_peak', 'z', 'cont'):
        median, low, high = nuts.props[name]
        sigma = max(0.5*(low + high), 1e-6)
        assert abs(median - truth[name]) < 4*sigma, name
        assert abs(median - lsq.props[name][0]) < sigma, name
    assert nuts.nuts_info['num_divergent'] == 0
    assert np.all(nuts.nuts_info['rhat'] < 1.05)


def test_outputs_have_emcee_layout(halpha_fits):
    fit = halpha_fits[0]['blackjax']
    n_draws = FAST['num_chains']*FAST['num_samples']
    assert fit.flat_samples.shape == (n_draws, len(fit.labels))
    assert fit.like_chains.shape == (n_draws,)
    assert list(fit.chains) == ['name'] + fit.labels
    assert list(fit.props)[:-1] == ['name'] + fit.labels and len(fit.props['popt']) == 8
    assert fit.yeval.shape == fit.waves.shape and np.isfinite(fit.BIC)
    # like_chains is the log posterior in parameter space, as emcee's get_log_prob.
    i = int(np.argmax(fit.like_chains))
    fit_theta = fit.flat_samples[i]
    assert fit.like_chains[i] == pytest.approx(fit.log_probability_general(fit_theta), rel=1e-8)


def test_save_load_round_trip(halpha_fits, tmp_path):
    fit = halpha_fits[0]['blackjax']
    fit.save(tmp_path/'fit.pkl')
    loaded = Fitting()
    loaded.load(tmp_path/'fit.pkl')
    np.testing.assert_array_equal(loaded.flat_samples, fit.flat_samples)
    assert loaded.nuts_info['num_divergent'] == fit.nuts_info['num_divergent']


def test_fitting_general_with_generated_model(oiii_spectrum):
    wave, flux, error, truth = oiii_spectrum()
    fit = Fitting(wave, flux, error, truth['z'], sampler='blackjax', blackjax=FAST)
    fit.fitting_general(O.OIII_gal, list(O.OIII_gal.labels))
    assert fit.props['OIII_peak'][0] == pytest.approx(truth['OIII_peak'], rel=0.05)


# --- Settings and unsupported cases -------------------------------------------

def test_unknown_setting_raises():
    with pytest.raises(ValueError, match='Unknown blackjax settings'):
        Fitting(np.ones(3), np.ones(3), np.ones(3), 1.0, sampler='blackjax',
                blackjax={'num_steps': 10})


def test_custom_logprior_not_supported(halpha_spectrum):
    wave, flux, error, _ = halpha_spectrum()
    fit = Fitting(wave, flux, error, 3.0, sampler='blackjax', blackjax=FAST)
    with pytest.raises(NotImplementedError, match='custom logprior'):
        fit.fitting_general(H.Halpha, list(H.Halpha.labels), logprior=lambda t, p: 0.)


def test_feii_not_supported():
    z = 2.5
    wave = np.linspace(4500, 5400, 1500)*(1+z)/1e4
    flux = O.OIII_gal(wave, z, 0.1, 0.0, 1.0, 400., 0.3) \
        + np.random.default_rng(6).normal(0, 0.02, wave.size)
    fit = Fitting(wave, flux, np.full(wave.size, 0.02), z, sampler='blackjax', blackjax=FAST)
    with pytest.raises(NotImplementedError, match='FeII'):
        fit.fitting_OIII('BLR_simple', Fe_template='BG92')
