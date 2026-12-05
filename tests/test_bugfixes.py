"""Regression tests for the critical/high bugs fixed on fix/critical-high-bugs."""
# pylint: disable=redefined-outer-name  # pytest fixtures
import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from QubeSpec import Plotting as emplot
from QubeSpec.Dust.Dust_attenuation import Dust_cor
from QubeSpec.Fitting import Fitting
from QubeSpec.Models import Full_optical as FO
from QubeSpec.Models import Halpha_OIII_models as HO
from QubeSpec.QubeSpec import Cube
from QubeSpec.Spaxel_fitting import Spaxel
from QubeSpec.Utils import Support as sp

matplotlib.use('Agg')

Z = 3.0
HO_TRUTH = [Z, 0.05, 0.0, 1.0, 0.3, 300., 0.15, 0.1, 2.0, 0.35]  # Halpha_OIII.labels order


@pytest.fixture
def ho_spectrum():
    wave = np.linspace(4700, 6800, 3000)*(1+Z)/1e4
    flux = HO.Halpha_OIII(wave, *HO_TRUTH) + np.random.default_rng(3).normal(0, 0.02, wave.size)
    return wave, flux, np.full(wave.size, 0.02)


def masked(flux, start=1000, stop=1100):
    flux = np.ma.array(flux, mask=np.zeros(flux.size, bool))
    flux.mask[start:stop] = True
    return flux


# --- Fitting core -------------------------------------------------------------

def test_normal_redshift_prior_with_zero_centre_is_centred_on_z(ho_spectrum):
    """C1: the Spaxel defaults write z as [0, 'normal', 0, 0.003]."""
    fit = Fitting(*ho_spectrum, Z, priors={'z': [0, 'normal', 0, 0.003],
                                           'zBLR': [0, 'normal', 0, 0.003]}, sampler='leastsq')
    fit.fitting_Halpha_OIII('gal')
    assert fit.priors['z'][2] == Z and fit.priors['zBLR'][2] == Z
    assert fit.props['z'][0] == pytest.approx(Z, abs=1e-4)


@pytest.mark.parametrize('model', ['BLR', 'BLR_simple'])
def test_fitting_halpha_oiii_blr_models(ho_spectrum, model):
    """C3: BLR and BLR_simple were documented but raised."""
    fit = Fitting(*ho_spectrum, Z, sampler='leastsq')
    fit.fitting_Halpha_OIII(model)
    expected = HO.Halpha_OIII_BLR if model == 'BLR' else HO.Halpha_OIII_BLR_simple
    assert fit.fitted_model is expected
    assert fit.labels == list(expected.labels)
    assert len(fit.props['popt']) == len(fit.labels)


def test_fitting_general_yeval_is_on_full_grid(ho_spectrum):
    """H5: general fits evaluated yeval on the masked subset only."""
    wave, flux, error = ho_spectrum
    fit = Fitting(wave, masked(flux), error, Z, sampler='leastsq')
    fit.fitting_general(HO.Halpha_OIII, list(HO.Halpha_OIII.labels))
    assert fit.yeval.shape == wave.shape


def test_fitting_optical_runs():
    """C7: Cube.fitting_collapse_optical called a Fitting.fitting_optical that did not exist."""
    wave = np.linspace(3600, 6800, 4000)*(1+Z)/1e4
    truth = {lab: 0.3 for lab in FO.Full_optical.labels}
    truth.update(z=Z, cont=0.05, cont_grad=0.0, Nar_fwhm=300., OII_rat=1.0, Hal_peak=1.0)
    flux = FO.Full_optical(wave, *truth.values()) \
        + np.random.default_rng(4).normal(0, 0.02, wave.size)
    fit = Fitting(wave, flux, np.full(wave.size, 0.02), Z, sampler='leastsq')
    fit.fitting_optical('gal')
    assert fit.labels == list(FO.Full_optical.labels)
    assert fit.props['Hal_peak'][0] == pytest.approx(1.0, rel=0.05)
    with pytest.raises(ValueError):
        fit.fitting_optical('nope')


# --- Plotting -----------------------------------------------------------------

def test_plotted_model_lines_up_with_wavelengths(ho_spectrum):
    """H6: with masked pixels the red model curve was shifted along the x axis."""
    wave, flux, error = ho_spectrum
    fit = Fitting(wave, masked(flux), error, Z, sampler='leastsq')
    fit.fitting_Halpha_OIII('gal')
    f, ax = plt.subplots()
    emplot.plotting_Halpha_OIII(fit, ax)
    model_line = [line for line in ax.get_lines() if line.get_linestyle() == '--'][0]
    x_rest, y = model_line.get_data()
    expected = fit.fitted_model(np.asarray(x_rest)*(1+fit.props['popt'][0])/1e4,
                                *fit.props['popt'])
    np.testing.assert_allclose(y, expected, rtol=1e-6, atol=1e-8)
    plt.close(f)


# --- Spaxel fitting -----------------------------------------------------------

def test_halpha_spaxel_default_priors_fit():
    """C2: the Halpha spaxel defaults used a format prior_create rejects."""
    from QubeSpec.Models import Halpha_models as H  # pylint: disable=import-outside-toplevel
    wave = np.linspace(6300, 6900, 600)*(1+Z)/1e4
    flux = H.Halpha(wave, Z, 0.1, 0, 1.0, 0.3, 350., 0.15, 0.2) \
        + np.random.default_rng(5).normal(0, 0.02, wave.size)
    import inspect  # pylint: disable=import-outside-toplevel
    default = inspect.signature(Spaxel.Halpha.Spaxel_fitting).parameters['priors'].default
    spx = Spaxel.Halpha()
    spx.models, spx.priors, spx.sampler = 'Single', default or {}, 'leastsq'
    i, j, fit = spx.fit_spaxel([4, 7, flux, np.full(wave.size, 0.02), wave, Z])
    assert (i, j) == (4, 7) and isinstance(fit, Fitting)


class _FakeCube:  # pylint: disable=too-few-public-methods
    ID, band, z = 'T', 'R2700', Z

    def __init__(self, path):
        self.savepath = str(path) + '/'


def test_general_topup_refits_failed_spaxel(tmp_path, ho_spectrum):
    """H1/H3: top-up took spectra from the (missing) old fit; failures had 4 entries."""
    wave, flux, error = ho_spectrum
    cube = _FakeCube(tmp_path)
    unwrapped = [[2, 5, masked(flux), error, wave, Z]]
    with open(tmp_path/'T_R2700_Unwrapped_cube.txt', 'wb') as fp:
        pickle.dump(unwrapped, fp)

    spx = Spaxel.general()
    spx.fitted_model, spx.labels, spx.priors = HO.Halpha_OIII, list(HO.Halpha_OIII.labels), {}
    spx.logprior, spx.nwalkers, spx.use, spx.N, spx.sampler = None, 64, np.array([]), 100, 'leastsq'
    spx.fitted_model = lambda *a: (_ for _ in ()).throw(RuntimeError('fail'))
    failed = spx.fit_spaxel(unwrapped[0])
    assert len(failed) == 3 and isinstance(failed[2], dict)
    with open(tmp_path/'T_R2700_spaxel_fit_raw_general.txt', 'wb') as fp:
        pickle.dump([failed], fp)

    spx.Spaxel_topup(cube, [[5, 2]], HO.Halpha_OIII, list(HO.Halpha_OIII.labels), {}, None,
                     sampler='leastsq', add_save='_new')
    with open(tmp_path/'T_R2700_spaxel_fit_raw_general_new.txt', 'rb') as fp:
        results = pickle.load(fp)
    assert len(results) == 1 and results[0][:2] == [2, 5]
    assert isinstance(results[0][2], Fitting)
    plt.close('all')


# --- Cube methods -------------------------------------------------------------

def test_mask_emission_masks_oiii_and_hbeta():
    """C6: local names shadowed the module constants (UnboundLocalError)."""
    cube = Cube.__new__(Cube)
    cube.z = Z
    cube.obs_wave = np.linspace(4800, 5100, 600)*(1+Z)/1e4
    cube.flux = np.ma.array(np.ones((600, 2, 2)), mask=np.zeros((600, 2, 2), bool))
    cube.mask_emission()
    rest = cube.obs_wave/(1+Z)*1e4
    for line in (5008.24, 4960.3, 4862.6):
        assert cube.em_line_mask[np.argmin(abs(rest-line)), 0, 0]
    assert not cube.em_line_mask[np.argmin(abs(rest-4900)), 0, 0]


# --- Dust and fluxes ----------------------------------------------------------

def test_cardelli1989_compiles_and_is_normalised():
    """C9: the numba staticmethod referenced self and never compiled."""
    assert Dust_cor.cardelli1989(1e-6/1.82, 3.1) == pytest.approx(1.0)  # a=1, b=0 at x=1.82
    assert np.isnan(Dust_cor.cardelli1989(1e-6/12., 3.1))
    for x in (0.3, 1.1, 3.3, 5.9, 8.0, 10.0):  # range edges no longer leave a/b unbound
        assert np.isfinite(Dust_cor.cardelli1989(1e-6/x, 3.1))


def test_flux_calc_broken_power_law_blr():
    """C11: scipy.integrate.simps is gone and the BKPLG keys did not match the models."""
    res = {'z': [Z], 'zBLR': [Z], 'BLR_Hal_peak': [1.0], 'BLR_Hbeta_peak': [0.4],
           'BLR_sig': [20.], 'BLR_alp1': [3.], 'BLR_alp2': [-3.], 'popt': [Z]}
    assert sp.flux_calc(res, 'Hal_BLR', norm=1) > 0
    assert sp.flux_calc(res, 'Hbe_BLR', norm=1) > 0
