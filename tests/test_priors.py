"""Prior encoding (Fitting.prior_create / bounds_est) and the log-prior functions."""
import numpy as np
import pytest

from QubeSpec.Fitting import Fitting, logprior_general, logprior_general_scipy

# One example of every supported prior type, with an in-bounds and an out-of-bounds value.
PRIOR_CASES = {
    'normal':        ([0, 'normal', 1.0, 0.5],                  1.2,  None),
    'uniform':       ([0, 'uniform', 100, 900],                 300., 50.),
    'lognormal':     ([0, 'lognormal', -1, 0.5],                0.2,  None),
    'loguniform':    ([0, 'loguniform', -3, 1],                 0.5,  100.),
    'normal_hat':    ([0, 'normal_hat', 3.0, 0.003, 2.99, 3.01], 3.001, 3.02),
    'lognormal_hat': ([0, 'lognormal_hat', -1, 0.5, -2, 0],     0.2,  5.),
}
EXPECTED_CODE = {'normal': 0, 'uniform': 1, 'lognormal': 2, 'loguniform': 3,
                 'normal_hat': 4, 'lognormal_hat': 5}


def _fitter(name, spec):
    fit = Fitting(np.ones(3), np.ones(3), np.ones(3), z=3.0, priors={name: list(spec)})
    fit.labels = [name]
    return fit


@pytest.mark.parametrize('kind', PRIOR_CASES)
def test_prior_create_encodes_type_and_parameters(kind):
    spec = PRIOR_CASES[kind][0]
    code = _fitter('p', spec).prior_create()
    assert code.shape == (1, 5)
    assert code[0, 0] == EXPECTED_CODE[kind]
    assert code[0, 1] == spec[2] and code[0, 2] == spec[3]
    if kind.endswith('_hat'):
        assert code[0, 3] == spec[4] and code[0, 4] == spec[5]


def test_prior_create_rejects_unknown_type():
    with pytest.raises(Exception, match='not understood'):
        _fitter('p', [0, 'cauchy', 0, 1]).prior_create()


@pytest.mark.parametrize('kind', PRIOR_CASES)
def test_numba_logprior_matches_scipy_inside_bounds(kind):
    spec, inside, _ = PRIOR_CASES[kind]
    code = _fitter('p', spec).prior_create()
    theta = np.array([inside])
    fast = logprior_general(theta, code)
    ref = logprior_general_scipy(theta, code)
    assert np.isfinite(fast)
    if kind in ('normal_hat', 'lognormal_hat'):
        # The numba version uses an unnormalised truncated normal, so it differs from
        # scipy's truncnorm by a constant. Only the shape matters for MCMC.
        theta2 = np.array([inside*1.0005])
        assert (logprior_general(theta2, code) - fast) == pytest.approx(
            logprior_general_scipy(theta2, code) - ref, abs=1e-8)
    else:
        assert fast == pytest.approx(ref, rel=1e-10)


@pytest.mark.parametrize('kind', [k for k, v in PRIOR_CASES.items() if v[2] is not None])
def test_logprior_is_minus_inf_outside_bounds(kind):
    spec, _, outside = PRIOR_CASES[kind]
    code = _fitter('p', spec).prior_create()
    assert logprior_general(np.array([outside]), code) == -np.inf


def test_logprior_sums_over_parameters():
    fit = Fitting(np.ones(3), np.ones(3), np.ones(3), z=3.0,
                  priors={'a': [0, 'normal', 0, 1], 'b': [0, 'uniform', 0, 2]})
    fit.labels = ['a', 'b']
    code = fit.prior_create()
    total = logprior_general(np.array([0.5, 1.0]), code)
    expected = (-0.5*np.log(2*np.pi) - 0.5*0.25) + np.log(1/2)
    assert total == pytest.approx(expected)


def test_bounds_est():
    fit = Fitting(np.ones(3), np.ones(3), np.ones(3), z=3.0, priors={
        'n': [0, 'normal', 1, 0.5], 'u': [0, 'uniform', 100, 900],
        'lu': [0, 'loguniform', -3, 1], 'h': [0, 'normal_hat', 3, 0.1, 2.9, 3.1]})
    fit.labels = ['n', 'u', 'lu', 'h']
    lower, upper = fit.bounds_est()
    np.testing.assert_allclose(lower, [1 - 2, 100, 1e-3, 2.9])
    np.testing.assert_allclose(upper, [1 + 2, 900, 10, 3.1])
