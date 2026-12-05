"""JAX/BlackJax back end for ``Fitting(sampler='blackjax')``.

The posterior is the same one emcee samples in ``Fitting.log_probability_general``: a Gaussian
likelihood plus ``priors.logprior_general``, both ported to ``jax.numpy`` here. NUTS needs an
unconstrained space, so every bounded parameter is sampled through a bijection onto its prior
bounds (the same bounds as ``Fitting.bounds_est``) and the log-Jacobian is added to the density.
Results are mapped back and returned as plain numpy arrays.

JAX and BlackJax are optional dependencies: this module is only imported when
``sampler='blackjax'`` is used.
"""
import functools
import time

import numpy as np

import jax
import jax.numpy as jnp
import blackjax

# Wavelengths are in microns and redshifts need ~1e-5 precision: float32 is not enough.
jax.config.update('jax_enable_x64', True)

LOG_2PI = float(np.log(2*np.pi))
BOUNDED = (1, 3, 4, 5)   # uniform, loguniform, normal_hat, lognormal_hat
NORMAL, UNIFORM, LOGNORMAL, LOGUNIFORM, NORMAL_HAT, LOGNORMAL_HAT = range(6)
PAD_MULTIPLE = 128   # data are padded to a multiple of this to limit recompilation


def split_pr_code(pr_code):
    """Split a ``Fitting.prior_create`` array into static codes and numeric parameters.

    Returns ``(codes, pars)``: a tuple of ints (one prior type per parameter, used to choose
    each parameter's branch at trace time) and a float array ``[a, b, lo, hi]`` per parameter.
    """
    pr_code = np.asarray(pr_code, dtype=float)
    return tuple(int(c) for c in pr_code[:, 0]), pr_code[:, 1:5].copy()


def _normal_lp(x, mu, sig):
    return -jnp.log(sig) - 0.5*LOG_2PI - 0.5*((x - mu)/sig)**2


def logprior_jax(theta, codes, pars):
    """``priors.logprior_general`` in ``jax.numpy`` (identical density, incl. -inf outside).

    ``codes``/``pars`` come from :func:`split_pr_code`. As in the numba version, the log
    priors (2, 3, 5) are densities in ``log10(theta)`` used without a Jacobian.
    """
    total = 0.
    for i, code in enumerate(codes):
        t = theta[i]
        a, b, lo, hi = pars[i, 0], pars[i, 1], pars[i, 2], pars[i, 3]
        if code == NORMAL:
            lp = _normal_lp(t, a, b)
        elif code == UNIFORM:
            lp = jnp.where((a < t) & (t < b), -jnp.log(b - a), -jnp.inf)
        elif code == LOGNORMAL:
            lp = _normal_lp(jnp.log10(t), a, b)
        elif code == LOGUNIFORM:
            lt = jnp.log10(t)
            lp = jnp.where((a < lt) & (lt < b), -jnp.log(b - a), -jnp.inf)
        elif code == NORMAL_HAT:
            lp = jnp.where((lo < t) & (t < hi), _normal_lp(t, a, b), -jnp.inf)
        elif code == LOGNORMAL_HAT:
            lt = jnp.log10(t)
            lp = jnp.where((lo < lt) & (lt < hi), _normal_lp(lt, a, b), -jnp.inf)
        else:
            raise ValueError(f'Unknown prior code {code}')
        total = total + lp
    return total


# ---------------------------------------------------------------------------
# Bijection between unconstrained u and the parameters theta
# ---------------------------------------------------------------------------

def transform_bounds(codes, pars):
    """Lower/upper bounds in theta for the bounded priors (NaN for the others).

    Same bounds as ``Fitting.bounds_est``: [a, b] for uniform, [10^a, 10^b] for loguniform,
    [lo, hi] for normal_hat and [10^lo, 10^hi] for lognormal_hat.
    """
    lower = np.full(len(codes), np.nan)
    upper = np.full(len(codes), np.nan)
    for i, code in enumerate(codes):
        a, b, lo, hi = pars[i]
        if code == UNIFORM:
            lower[i], upper[i] = a, b
        elif code == LOGUNIFORM:
            lower[i], upper[i] = 10**a, 10**b
        elif code == NORMAL_HAT:
            lower[i], upper[i] = lo, hi
        elif code == LOGNORMAL_HAT:
            lower[i], upper[i] = 10**lo, 10**hi
    return lower, upper


def forward(u, codes, lower, upper):
    """Map unconstrained ``u`` to ``theta``; also returns ``log|det d theta/d u|``.

    Bounded priors use a logistic map onto (lower, upper), lognormal uses exp (theta > 0) and
    normal is the identity.
    """
    theta, logdet = [], 0.
    for i, code in enumerate(codes):
        if code in BOUNDED:
            width = upper[i] - lower[i]
            theta.append(lower[i] + width*jax.nn.sigmoid(u[i]))
            logdet = logdet + jnp.log(width) + jax.nn.log_sigmoid(u[i]) \
                + jax.nn.log_sigmoid(-u[i])
        elif code == LOGNORMAL:
            theta.append(jnp.exp(u[i]))
            logdet = logdet + u[i]
        else:
            theta.append(u[i])
    return jnp.stack(theta), logdet


def inverse(theta, codes, lower, upper):
    """Inverse of :func:`forward` (numpy). ``theta`` must lie strictly inside the bounds."""
    theta = np.asarray(theta, dtype=float)
    u = theta.copy()
    for i, code in enumerate(codes):
        if code in BOUNDED:
            frac = (theta[i] - lower[i])/(upper[i] - lower[i])
            u[i] = np.log(frac) - np.log1p(-frac)
        elif code == LOGNORMAL:
            u[i] = np.log(theta[i])
    return u


def pad_data(wave, flux, error, multiple=PAD_MULTIPLE):
    """Pad the data to a length that is a multiple of ``multiple``.

    The compiled sampler is specialised to the data length, and spaxels with different masks
    have different lengths. Padded points repeat the last wavelength and have infinite error,
    so they add exactly zero to the log-likelihood and its gradient.
    """
    wave, flux, error = (np.asarray(a, dtype=float) for a in (wave, flux, error))
    n_pad = -len(wave) % multiple
    return (np.concatenate([wave, np.full(n_pad, wave[-1])]),
            np.concatenate([flux, np.zeros(n_pad)]),
            np.concatenate([error, np.full(n_pad, np.inf)]))


def log_likelihood(theta, model_jax, wave, flux, sigma2):
    """Gaussian log-likelihood, as in ``Fitting.log_probability_general``."""
    return -0.5*jnp.nansum((flux - model_jax(wave, *theta))**2/sigma2)


# ---------------------------------------------------------------------------
# NUTS
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=32)
def _nuts_runner(model_jax, codes, num_warmup, num_samples):
    """Compiled NUTS run over all chains for one model and prior layout.

    Cached so that fits with the same model, prior types and run lengths (e.g. every spaxel of
    a cube) reuse one compilation; the data and the numeric prior values are traced arguments.
    """
    def run_chain(key, u0, pars, lower, upper, wave, flux, sigma2):
        def log_posterior_theta(theta):
            return logprior_jax(theta, codes, pars) \
                + log_likelihood(theta, model_jax, wave, flux, sigma2)

        def logdensity(u):
            theta, logdet = forward(u, codes, lower, upper)
            return log_posterior_theta(theta) + logdet

        warm_key, sample_key = jax.random.split(key)
        warmup = blackjax.window_adaptation(blackjax.nuts, logdensity)
        (state, params), _ = warmup.run(warm_key, u0, num_steps=num_warmup)
        kernel = blackjax.nuts(logdensity, **params)

        def step(state, step_key):
            state, info = kernel.step(step_key, state)
            theta, logdet = forward(state.position, codes, lower, upper)
            return state, (theta, state.logdensity - logdet, info.is_divergent,
                           info.acceptance_rate, info.num_integration_steps)

        _, out = jax.lax.scan(step, state, jax.random.split(sample_key, num_samples))
        return out, params['step_size']

    def run_all(keys, u_init, pars, lower, upper, wave, flux, sigma2):
        # Chains run one after another: on CPU, vmap gives no speed-up and makes every chain
        # wait for the deepest NUTS tree among them.
        return jax.lax.map(
            lambda ku: run_chain(ku[0], ku[1], pars, lower, upper, wave, flux, sigma2),
            (keys, u_init))

    return jax.jit(run_all)


def check_traceable(model_jax, wave, theta):
    """Raise ``TypeError`` if ``model_jax(wave, *theta)`` cannot be traced by JAX."""
    try:
        jax.eval_shape(lambda t: model_jax(wave, *t), jnp.asarray(theta, dtype=float))
    except Exception as err:  # pylint: disable=broad-except  # any tracing failure
        raise TypeError(
            "sampler='blackjax' needs a model written with jax.numpy (models built with "
            "general_model provide one as .jax). This model could not be traced by JAX - use "
            f"sampler='emcee' instead. Original error: {type(err).__name__}: {err}") from err


def run_nuts(model_jax, pr_code, init_theta, wave, flux, error, num_warmup=1000,
             num_samples=1000, num_chains=4, seed=0, init_jitter=0.1):
    """Sample the posterior with BlackJax NUTS (window adaptation, then ``num_samples`` draws).

    Parameters
    ----------
    model_jax : callable
        ``model_jax(wave, *theta)`` written with ``jax.numpy``.
    pr_code : array
        Prior array from ``Fitting.prior_create``.
    init_theta : array
        Starting point; must have a finite log prior. Each chain starts at it plus
        ``init_jitter`` Gaussian noise in the unconstrained space.
    wave, flux, error : array
        Data to fit.

    Returns
    -------
    samples : array (num_chains, num_samples, ndim)
        Draws in parameter space.
    log_prob : array (num_chains, num_samples)
        Log posterior (log prior + log likelihood) of each draw, as emcee's ``get_log_prob``.
    info : dict
        Divergences, acceptance rate, step sizes, integration steps, ESS, R-hat and run time.
    """
    start = time.time()
    codes, pars = split_pr_code(pr_code)
    lower, upper = transform_bounds(codes, pars)
    u0 = inverse(init_theta, codes, lower, upper)
    if not np.all(np.isfinite(u0)):
        raise ValueError('Initial parameters lie on or outside the prior bounds')

    key = jax.random.PRNGKey(seed)
    jitter_key, chain_key = jax.random.split(key)
    u_init = u0 + init_jitter*jax.random.normal(jitter_key, (num_chains, len(u0)))
    wave, flux, error = pad_data(wave, flux, error)
    runner = _nuts_runner(model_jax, codes, int(num_warmup), int(num_samples))
    (samples, log_prob, divergent, acceptance, n_steps), step_size = runner(
        jax.random.split(chain_key, num_chains), u_init, jnp.asarray(pars), jnp.asarray(lower),
        jnp.asarray(upper), jnp.asarray(wave), jnp.asarray(flux), jnp.asarray(error)**2)

    info = {'num_divergent': int(np.sum(divergent)),
            'divergent_per_chain': np.asarray(np.sum(divergent, axis=1)),
            'acceptance_rate': np.asarray(np.mean(acceptance, axis=1)),
            'step_size': np.asarray(step_size),
            'mean_integration_steps': np.asarray(np.mean(n_steps, axis=1)),
            'ess': np.asarray(blackjax.diagnostics.effective_sample_size(
                samples, chain_axis=0, sample_axis=1))}
    if num_chains > 1:
        info['rhat'] = np.asarray(blackjax.diagnostics.potential_scale_reduction(
            samples, chain_axis=0, sample_axis=1))
    else:
        info['rhat'] = np.full(len(u0), np.nan)
    samples = np.asarray(samples)
    log_prob = np.asarray(log_prob)
    info['runtime'] = time.time() - start
    return samples, log_prob, info
