"""Line models, general_model, and small Utils helpers."""
import subprocess
import sys

import numpy as np
import pytest

from conftest import REPO_ROOT

from QubeSpec.Models import Halpha_models as H_models
from QubeSpec.Models import OIII_models as O_models
from QubeSpec.Models.general_model import general_model
from QubeSpec import Utils as sp


def _peak_near(wave, flux, rest, z, half_width=3):
    sel = np.abs(wave - rest*(1+z)/1e4) < half_width*(1+z)/1e4
    return flux[sel].max()


# ---------------------------------------------------------------------------
# Hand-written line models
# ---------------------------------------------------------------------------

def test_halpha_model_line_positions_and_nii_ratio():
    z = 2.0
    wave = np.linspace(6400, 6800, 20000)*(1+z)/1e4
    flux = H_models.Halpha(wave, z, 0.0, 0.0, 1.0, 0.6, 200., 0.0, 0.0)
    assert wave[np.argmax(flux)] == pytest.approx(6564.52*(1+z)/1e4, abs=1e-4)
    nii_r = _peak_near(wave, flux, 6585.27, z)
    nii_b = _peak_near(wave, flux, 6549.86, z)
    assert nii_r == pytest.approx(0.6, rel=1e-3)
    assert nii_b/nii_r == pytest.approx(1/3, rel=1e-2)  # fixed atomic ratio


def test_oiii_model_doublet_ratio():
    z = 2.5
    wave = np.linspace(4800, 5100, 20000)*(1+z)/1e4
    flux = O_models.OIII_gal(wave, z, 0.0, 0.0, 1.0, 300., 0.0)
    red = _peak_near(wave, flux, 5008.24, z)
    blue = _peak_near(wave, flux, 4960.3, z)
    assert red == pytest.approx(1.0, rel=1e-3)
    assert blue/red == pytest.approx(1/3, rel=1e-2)


# ---------------------------------------------------------------------------
# general_model
# ---------------------------------------------------------------------------

COMPONENTS = {
    'HeII1640': {'wave': 1640.420, 'z': 'z', 'fwhm': 'FWHM'},
    'OIII1660': {'wave': 1660.809, 'z': 'z', 'fwhm': 'FWHM', 'ratio_to': 'OIII1666', 'ratio': 1/3},
    'OIII1666': {'wave': 1666.150, 'z': 'z', 'fwhm': 'FWHM', 'peak_name': 'OIII1663_peak'},
    'continuum': {'type': 'power', 'wave': 1640.420, 'z': 'z'},
}
PRIORS = {'z': [5, 'normal_hat', 5, 0.01, 4.9, 5.1], 'cont': [1, 'uniform', 0, 4],
          'cont_grad': [0, 'normal', 0, 0.6], 'HeII1640_peak': [1, 'loguniform', -3, 1],
          'OIII1663_peak': [1, 'loguniform', -3, 1], 'FWHM': [300, 'uniform', 200, 600]}


def test_general_model_derives_labels():
    mod = general_model(COMPONENTS, PRIORS)
    # Tied line (OIII1660) gets no free amplitude; peak_name override is honoured.
    assert mod.labels == ['cont', 'cont_grad', 'z', 'FWHM', 'HeII1640_peak', 'OIII1663_peak']


def test_general_model_requires_all_priors():
    priors = dict(PRIORS)
    del priors['FWHM']
    with pytest.raises(KeyError, match='FWHM'):
        general_model(COMPONENTS, priors)


def test_general_model_rejects_bad_continuum():
    comps = dict(COMPONENTS, continuum={'type': 'spline'})
    with pytest.raises(ValueError, match='continuum'):
        general_model(comps, PRIORS)


def test_general_model_evaluation():
    mod = general_model(COMPONENTS, PRIORS)
    z, fwhm = 5.0, 300.
    wave = np.linspace(1620, 1690, 20000)*(1+z)/1e4
    flux = mod.model(wave, 0.0, 0.0, z, fwhm, 0.8, 0.9)  # cont=0
    assert _peak_near(wave, flux, 1640.420, z) == pytest.approx(0.8, rel=1e-3)
    assert _peak_near(wave, flux, 1666.150, z) == pytest.approx(0.9, rel=1e-3)
    assert _peak_near(wave, flux, 1660.809, z) == pytest.approx(0.3, rel=1e-2)  # tied 1/3
    np.testing.assert_allclose(mod.lines, flux)


def test_general_model_linear_and_no_continuum():
    wave = np.linspace(1.0, 1.1, 50)
    lin = general_model(dict(COMPONENTS, continuum={'type': 'linear'}), PRIORS)
    flux = lin.model(wave, 0.5, 2.0, 5.0, 300., 0.0, 0.0)
    np.testing.assert_allclose(flux, 2.0*wave + 0.5)
    none = general_model(dict(COMPONENTS, continuum={'type': 'none'}), PRIORS)
    assert none.labels[:2] == ['z', 'FWHM']


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------

def test_gauss_uses_fwhm_in_km_s():
    mu, fwhm = 2.0, 300.
    sigma = fwhm/3e5*mu/2.35482
    assert sp.gauss(mu, 1.0, mu, fwhm) == pytest.approx(1.0)
    assert sp.gauss(mu + sigma*np.sqrt(2*np.log(2)), 1.0, mu, fwhm) == pytest.approx(0.5, rel=1e-4)


def test_flux_calc_general_matches_numerical_integral():
    z, peak, fwhm = 3.0, 1.0, 400.
    res = {'z': [z], 'p': [peak], 'w': [fwhm]}
    mu = 5008.24*(1+z)/1e4
    x = np.linspace(mu - 0.02, mu + 0.02, 200001)
    numeric = np.trapz(sp.gauss(x, peak, mu, fwhm), x)
    assert sp.flux_calc_general(5008.24, res, 'w', 'p') == pytest.approx(numeric, rel=1e-6)


def test_flux_calc_general_adds_lsf_in_quadrature():
    res = {'z': [3.0], 'p': [1.0], 'w': [300.]}
    with_lsf = sp.flux_calc_general(5008.24, res, 'w', 'p', lsf=400.)
    as_500 = sp.flux_calc_general(5008.24, {'z': [3.0], 'p': [1.0], 'w': [500.]}, 'w', 'p')
    assert with_lsf == pytest.approx(as_500)


def test_find_nearest():
    assert sp.find_nearest([1, 2, 3, 4, 5], 3.7) == 3


def test_create_circular_mask():
    mask = sp.create_circular_mask(11, 11, center=[5, 5], radius=2)
    assert mask.shape == (11, 11)
    assert mask[5, 5] and mask[5, 7] and not mask[5, 8]
    assert mask.sum() == 13  # lattice points within radius 2


def test_error_calc_percentiles():
    # Returns the median and the distances down to p16 and up to p84.
    p50, lo, hi = sp.error_calc(np.arange(101))
    assert (p50, lo, hi) == (50, 34, 34)


# ---------------------------------------------------------------------------
# Package import
# ---------------------------------------------------------------------------

def test_package_import_prints_nothing():
    # Fresh interpreter, so the import really runs (it is cached in this one).
    code = f"import sys; sys.path.insert(0, {REPO_ROOT!r}); import QubeSpec"
    out = subprocess.run([sys.executable, '-W', 'ignore', '-c', code],
                         capture_output=True, text=True, check=True)
    assert out.stdout == ''
