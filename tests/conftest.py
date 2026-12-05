"""Shared fixtures for the QubeSpec test suite.

The tests build synthetic spectra from QubeSpec's own model functions, so the true
parameters are known exactly and fits can be checked against them.
"""
import os
import sys

import numpy as np
import pytest

# Test the source tree, not whatever copy of QubeSpec happens to be pip-installed.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# pylint: disable=wrong-import-position
from QubeSpec.Models import Halpha_models as H_models  # noqa: E402
from QubeSpec.Models import OIII_models as O_models  # noqa: E402
# pylint: enable=wrong-import-position

NOISE = 0.02

# Truth values: z, cont, cont_grad, Hal_peak, NII_peak, Nar_fwhm, SIIr_peak, SIIb_peak
HALPHA_TRUTH = {'z': 3.0, 'cont': 0.1, 'cont_grad': 0.0, 'Hal_peak': 1.0, 'NII_peak': 0.3,
                'Nar_fwhm': 350., 'SIIr_peak': 0.15, 'SIIb_peak': 0.2}

# Truth values: z, cont, cont_grad, OIII_peak, Nar_fwhm, Hbeta_peak
OIII_TRUTH = {'z': 2.5, 'cont': 0.1, 'cont_grad': 0.0, 'OIII_peak': 1.0, 'Nar_fwhm': 400.,
              'Hbeta_peak': 0.3}


@pytest.fixture(autouse=True)
def _seed():
    """Make every test reproducible (emcee draws from the global numpy RNG)."""
    np.random.seed(42)


def _noisy(model_flux, rng):
    flux = model_flux + rng.normal(0, NOISE, model_flux.size)
    return flux, np.full(model_flux.size, NOISE)


@pytest.fixture
def halpha_spectrum():
    """Factory: synthetic Halpha+[NII]+[SII] spectrum (observed microns) at a given z."""
    def make(z=HALPHA_TRUTH['z'], **overrides):
        truth = dict(HALPHA_TRUTH, z=z, **overrides)
        wave = np.linspace(6300, 6900, 600)*(1+z)/1e4
        model = H_models.Halpha(wave, truth['z'], truth['cont'], truth['cont_grad'],
                                truth['Hal_peak'], truth['NII_peak'], truth['Nar_fwhm'],
                                truth['SIIr_peak'], truth['SIIb_peak'])
        flux, error = _noisy(model, np.random.default_rng(0))
        return wave, flux, error, truth
    return make


@pytest.fixture
def oiii_spectrum():
    """Factory: synthetic [OIII]+Hbeta spectrum (observed microns) at a given z."""
    def make(z=OIII_TRUTH['z'], **overrides):
        truth = dict(OIII_TRUTH, z=z, **overrides)
        wave = np.linspace(4650, 5150, 600)*(1+z)/1e4
        model = O_models.OIII_gal(wave, truth['z'], truth['cont'], truth['cont_grad'],
                                  truth['OIII_peak'], truth['Nar_fwhm'], truth['Hbeta_peak'])
        flux, error = _noisy(model, np.random.default_rng(1))
        return wave, flux, error, truth
    return make
