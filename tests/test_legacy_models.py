"""Backward compatibility with the hand-written models (tests/data/legacy, see make_legacy_fixtures.py).

* Every model function still exists under its old name and reproduces the old output - exactly
  where the physics is unchanged, and within a small tolerance where the generated models use the
  standardised conventions (line widths at each line's own centre, [OIII]4959 at 4960.3 A).
* Fits saved with Fitting.save() / Cube.save() by the old code still load, and their stored model
  still evaluates to (nearly) the stored yeval.
"""
import importlib
import os
import pickle

import numpy as np
import pytest

from conftest import REPO_ROOT
from QubeSpec.Fitting import Fitting

LEGACY = os.path.join(REPO_ROOT, 'tests', 'data', 'legacy')
REFERENCE = np.load(os.path.join(LEGACY, 'models_reference.npz'))

# Largest allowed |new - old| / max|old| per model. 1e-12 means the physics is unchanged;
# larger values come from the standardised conventions and are the measured differences
# rounded up.
TOLERANCE = {
    'Halpha_models.Halpha': 1e-2,
    'Halpha_models.Halpha_outflow': 1e-2,
    'Halpha_models.Halpha_wBLR': 1e-2,
    'Halpha_models.Halpha_BLR_outflow': 1e-2,
    'OIII_models.OIII_gal': 1e-2,
    'OIII_models.OIII_outflow': 1e-2,
    'OIII_models.OIII_gal_BLR': 1e-2,
    'OIII_models.OIII_outflow_BLR': 1e-2,
    'Halpha_OIII_models.Halpha_OIII': 1e-2,
    'Halpha_OIII_models.Halpha_OIII_outflow': 1e-2,
    'Halpha_OIII_models.Halpha_OIII_BLR': 1e-2,
    'Full_optical.Full_optical': 1e-12,
    'Full_optical.Full_optical_outflow': 1e-12,
}

CASES = sorted({key.rsplit('|', 2)[0] + '|' + key.rsplit('|', 2)[1]
                for key in REFERENCE.files})


def _function(qualified):
    module, name = qualified.split('.')
    return getattr(importlib.import_module(f'QubeSpec.Models.{module}'), name)


def relative_difference(new, old):
    return np.max(np.abs(new - old))/np.max(np.abs(old))


def test_every_reference_model_has_a_tolerance():
    assert {case.split('|')[0] for case in CASES} == set(TOLERANCE)


@pytest.mark.parametrize('case', CASES)
def test_model_matches_hand_written_version(case):
    name = case.split('|')[0]
    wave = REFERENCE[f'{case}|wave']
    pars = REFERENCE[f'{case}|pars']
    new = _function(name)(wave, *pars)
    assert relative_difference(new, REFERENCE[f'{case}|flux']) <= TOLERANCE[name]


# ---------------------------------------------------------------------------
# Pickles saved by the old code
# ---------------------------------------------------------------------------

FIT_FILES = sorted(f for f in os.listdir(LEGACY) if f.startswith('fit_'))


def test_fixtures_present():
    assert len(FIT_FILES) == 12


@pytest.mark.parametrize('filename', FIT_FILES)
def test_old_fitting_pickle_loads_and_evaluates(filename):
    fit = Fitting()
    fit.load(os.path.join(LEGACY, filename))
    assert len(fit.props['popt']) == len(fit.labels)
    assert all(label in fit.props for label in fit.labels)
    model = fit.fitted_model(fit.waves, *fit.props['popt'])
    assert model.shape == fit.yeval.shape
    assert relative_difference(model, fit.yeval) < 1e-2


def test_old_cube_pickle_loads_and_evaluates():
    with open(os.path.join(LEGACY, 'cube_like.pkl'), 'rb') as fh:
        cube = pickle.loads(fh.read())
    model = cube['D1_fit_model'](cube['obs_wave'], *cube['D1_fit_results']['popt'])
    assert relative_difference(model, cube['D1_fit_full'].yeval) < 1e-2
    assert cube['D1_fit_full'].fitted_model.__self__.template == 'BG92'
