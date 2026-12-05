"""The Fitting class: input checks, priors handling, and recovering known parameters."""
# Tests call private setup helpers directly, and pytest injects fixtures by name.
# pylint: disable=protected-access,redefined-outer-name
import copy
import json

import numpy as np
import pytest

from QubeSpec.Fitting import Fitting, logprior_general, logprior_general_scipy

N_FAST = 400  # short chains: enough to converge on these clean, high-S/N spectra


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_rejects_mismatched_wave_and_flux():
    with pytest.raises(ValueError, match='same length'):
        Fitting(np.ones(5), np.ones(4), np.ones(4), z=1)


def test_rejects_mismatched_error():
    with pytest.raises(ValueError, match='Error array'):
        Fitting(np.ones(5), np.ones(5), np.ones(4), z=1)


def test_rejects_unknown_sampler():
    with pytest.raises(ValueError, match='Sampler'):
        Fitting(np.ones(5), np.ones(5), np.ones(5), z=1, sampler='dynesty')


@pytest.mark.parametrize('z', [0, -1])
def test_rejects_non_positive_redshift(z):
    with pytest.raises(ValueError, match='Redshift'):
        Fitting(np.ones(5), np.ones(5), np.ones(5), z=z)


def test_user_priors_override_defaults():
    fit = Fitting(np.ones(5), np.ones(5), np.ones(5), z=2,
                  priors={'Nar_fwhm': [200, 'uniform', 50, 500]})
    assert fit.priors['Nar_fwhm'] == [200, 'uniform', 50, 500]
    assert fit.priors['BLR_fwhm'][1] == 'uniform'  # untouched default still present


def test_setup_masks_bad_pixels_and_inflates_bad_errors(halpha_spectrum):
    wave, flux, error, _ = halpha_spectrum()
    flux = np.ma.masked_array(flux, mask=np.zeros(flux.size, bool))
    flux.mask[10:20] = True
    error = error.copy()
    error[30] = 0
    error[31] = np.nan
    fit = Fitting(wave, flux, error, z=3.0)
    fit._setup_(wv=6563)
    assert fit.wave.size == wave.size - 10
    assert np.all(np.isfinite(fit.error))
    assert fit.error.max() == pytest.approx(10000*np.nanmedian(error[np.isfinite(error) & (error > 0)]))


# ---------------------------------------------------------------------------
# Priors must not leak between fits (regression for the shared-default bug)
# ---------------------------------------------------------------------------

def test_setup_does_not_modify_callers_priors(halpha_spectrum):
    wave, flux, error, _ = halpha_spectrum()
    priors = {'z': [0, 'normal_hat', 0, 0.003, 0, 0]}
    before = copy.deepcopy(priors)
    Fitting(wave, flux, error, z=3.0, priors=priors)._setup_(wv=6563)
    assert priors == before


def test_default_priors_do_not_leak_between_instances(halpha_spectrum):
    wave, flux, error, _ = halpha_spectrum(z=2.0)
    Fitting(wave, flux, error, z=2.0)._setup_(wv=6563)
    wave, flux, error, _ = halpha_spectrum(z=3.0)
    second = Fitting(wave, flux, error, z=3.0)
    assert second.priors['z'][0] == 0  # not 2.0 left over from the first object
    second._setup_(wv=6563)
    lo, hi = second.priors['z'][4], second.priors['z'][5]
    assert lo < 3.0 < hi


@pytest.mark.slow
def test_sequential_fits_at_different_redshifts_both_sample(halpha_spectrum):
    for z in (2.0, 3.0):
        wave, flux, error, _ = halpha_spectrum(z=z)
        fit = Fitting(wave, flux, error, z=z, N=N_FAST, progress=False)
        fit.fitting_Halpha(model='gal')
        assert np.isfinite(fit.like_chains).all(), f'walkers stuck at z={z}'
        assert fit.props['z'][0] == pytest.approx(z, abs=2e-4)


# ---------------------------------------------------------------------------
# Built-in models recover the truth
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_fitting_halpha_gal_emcee_recovers_truth(halpha_spectrum):
    wave, flux, error, truth = halpha_spectrum()
    fit = Fitting(wave, flux, error, z=truth['z'], N=N_FAST, progress=False)
    fit.fitting_Halpha(model='gal')
    assert fit.labels == ['z', 'cont', 'cont_grad', 'Hal_peak', 'NII_peak', 'Nar_fwhm',
                          'SIIr_peak', 'SIIb_peak']
    assert fit.props['z'][0] == pytest.approx(truth['z'], abs=1e-4)
    assert fit.props['Hal_peak'][0] == pytest.approx(truth['Hal_peak'], rel=0.05)
    assert fit.props['NII_peak'][0] == pytest.approx(truth['NII_peak'], rel=0.1)
    assert fit.props['Nar_fwhm'][0] == pytest.approx(truth['Nar_fwhm'], rel=0.05)
    assert fit.reduced_chi2 == pytest.approx(1, abs=0.2)
    assert np.isfinite(fit.BIC)


def test_fitting_halpha_gal_leastsq_recovers_truth(halpha_spectrum):
    wave, flux, error, truth = halpha_spectrum()
    fit = Fitting(wave, flux, error, z=truth['z'], sampler='leastsq', progress=False)
    fit.fitting_Halpha(model='gal')
    assert fit.props['z'][0] == pytest.approx(truth['z'], abs=1e-4)
    assert fit.props['Hal_peak'][0] == pytest.approx(truth['Hal_peak'], rel=0.05)
    assert fit.props['Nar_fwhm'][0] == pytest.approx(truth['Nar_fwhm'], rel=0.05)
    assert fit.props['Hal_peak'][1] > 0  # an uncertainty was produced


@pytest.mark.slow
def test_fitting_oiii_gal_recovers_truth(oiii_spectrum):
    wave, flux, error, truth = oiii_spectrum()
    fit = Fitting(wave, flux, error, z=truth['z'], N=N_FAST, progress=False)
    fit.fitting_OIII(model='gal')
    assert fit.props['z'][0] == pytest.approx(truth['z'], abs=1e-4)
    assert fit.props['OIII_peak'][0] == pytest.approx(truth['OIII_peak'], rel=0.05)
    assert fit.props['Hbeta_peak'][0] == pytest.approx(truth['Hbeta_peak'], rel=0.15)
    assert fit.props['Nar_fwhm'][0] == pytest.approx(truth['Nar_fwhm'], rel=0.05)


def test_unknown_halpha_model_raises(halpha_spectrum):
    wave, flux, error, _ = halpha_spectrum()
    with pytest.raises(Exception, match='not understood'):
        Fitting(wave, flux, error, z=3.0).fitting_Halpha(model='nonsense')


def test_bad_initial_guess_is_caught_before_sampling(halpha_spectrum):
    wave, flux, error, _ = halpha_spectrum()
    fit = Fitting(wave, flux, error, z=3.0, progress=False,
                  priors={'Nar_fwhm': [50, 'uniform', 100, 900]})  # init outside bounds
    with pytest.raises(Exception, match='Logprior function returned'):
        fit.fitting_Halpha(model='gal')


def test_curvefit_bounds_error_names_parameter():
    fit = Fitting(np.ones(5), np.ones(5), np.ones(5), z=3.0,
                  priors={'Nar_fwhm': [300, 'uniform', 100, 900]})
    fit.labels = ['cont', 'Nar_fwhm']
    fit.pos_l = np.array([0.1, 50.])
    with pytest.raises(ValueError, match=r"lower bounds in \['Nar_fwhm'\]"):
        fit._fit_curvefit()


# ---------------------------------------------------------------------------
# fitting_general (regression for the inverted logprior check)
# ---------------------------------------------------------------------------

def _single_line(x, z, cont, Hal_peak, Nar_fwhm):
    mu = 6564.52*(1+z)/1e4
    sig = Nar_fwhm/3e5*mu/2.35482
    return cont + Hal_peak*np.exp(-0.5*((x-mu)/sig)**2)


GENERAL_PRIORS = {'z': [3.0, 'normal_hat', 3.0, 0.003, 2.99, 3.01],
                  'cont': [0.1, 'loguniform', -3, 1],
                  'Hal_peak': [1, 'loguniform', -3, 1],
                  'Nar_fwhm': [300, 'uniform', 100, 900]}
GENERAL_LABELS = ['z', 'cont', 'Hal_peak', 'Nar_fwhm']


@pytest.fixture
def single_line_spectrum():
    wave = np.linspace(6400, 6700, 300)*4/1e4
    model = _single_line(wave, 3.0, 0.1, 1.0, 350.)
    rng = np.random.default_rng(3)
    return wave, model + rng.normal(0, 0.02, wave.size), np.full(wave.size, 0.02)


@pytest.mark.slow
@pytest.mark.parametrize('logprior, expected', [(None, logprior_general),
                                                (logprior_general_scipy, logprior_general_scipy)])
def test_fitting_general_uses_requested_logprior(single_line_spectrum, logprior, expected):
    wave, flux, error = single_line_spectrum
    fit = Fitting(wave, flux, error, z=3.0, N=N_FAST, progress=False, priors=GENERAL_PRIORS)
    fit.fitting_general(_single_line, GENERAL_LABELS, logprior=logprior)
    assert fit.log_prior_fce is expected
    assert fit.props['Nar_fwhm'][0] == pytest.approx(350, rel=0.05)
    assert fit.props['z'][0] == pytest.approx(3.0, abs=1e-4)


def test_fitting_general_leastsq(single_line_spectrum):
    wave, flux, error = single_line_spectrum
    fit = Fitting(wave, flux, error, z=3.0, sampler='leastsq', priors=GENERAL_PRIORS)
    fit.fitting_general(_single_line, GENERAL_LABELS)
    assert fit.props['Hal_peak'][0] == pytest.approx(1.0, rel=0.05)
    assert fit.chi2 > 0 and np.isfinite(fit.BIC)


# ---------------------------------------------------------------------------
# Persistence and export
# ---------------------------------------------------------------------------

def test_save_load_roundtrip(tmp_path, single_line_spectrum):
    wave, flux, error = single_line_spectrum
    fit = Fitting(wave, flux, error, z=3.0, sampler='leastsq', priors=GENERAL_PRIORS)
    fit.fitting_general(_single_line, GENERAL_LABELS)
    path = tmp_path / 'fit.pkl'
    fit.save(path)
    loaded = Fitting()
    loaded.load(path)
    assert loaded.labels == fit.labels
    np.testing.assert_allclose(loaded.props['popt'], fit.props['popt'])


def test_export_results_json(tmp_path, halpha_spectrum):
    wave, flux, error, truth = halpha_spectrum()
    fit = Fitting(wave, flux, error, z=truth['z'], sampler='leastsq')
    fit.fitting_Halpha(model='gal')
    path = tmp_path / 'fit.json'
    fit.export_results(str(path), format='json')
    data = json.loads(path.read_text())
    assert set(fit.labels) <= set(data['parameters'])
    assert data['parameters']['Nar_fwhm']['value'] == pytest.approx(truth['Nar_fwhm'], rel=0.05)
