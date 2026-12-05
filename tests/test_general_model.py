"""general_model features used to generate the line-set modules."""
import inspect
import pickle

import numpy as np
import pytest

from QubeSpec.Models.general_model import general_model

DOUBLET = {
    'red': {'wave': 5008.24, 'z': 'z', 'fwhm': 'fw', 'peak_name': 'amp'},
    'blue': {'wave': 4960.3, 'z': 'z', 'fwhm': 'fw', 'ratio_to': 'red', 'ratio': 1/3},
    'continuum': {'type': 'none'},
}

# Module-level generated function, as the line-set modules define them, for the pickle test.
doublet_func = general_model(DOUBLET).as_function('doublet_func', __name__)


def _peak_near(wave, flux, centre, half_width=0.0005):
    return flux[np.abs(wave - centre) < half_width].max()


def test_priors_are_optional():
    assert general_model(DOUBLET).labels == ['z', 'fw', 'amp']


def test_param_order_reorders_positional_arguments():
    default = general_model(DOUBLET)
    reordered = general_model(DOUBLET, param_order=['amp', 'z', 'fw'])
    wave = np.linspace(1.7, 1.8, 500)
    np.testing.assert_array_equal(default.evaluate(wave, 2.5, 300., 1.0),
                                  reordered.evaluate(wave, 1.0, 2.5, 300.))
    assert reordered.labels == ['amp', 'z', 'fw']


@pytest.mark.parametrize('bad', [['z', 'fw'], ['z', 'fw', 'amp', 'extra'], ['z', 'z', 'amp']])
def test_param_order_must_be_a_permutation(bad):
    with pytest.raises(ValueError, match='permutation'):
        general_model(DOUBLET, param_order=bad)


def test_wrong_number_of_parameters_raises():
    with pytest.raises(TypeError, match='takes 3 parameters'):
        general_model(DOUBLET).evaluate(np.ones(3), 1, 2)


def test_velocity_offset_shifts_centre():
    comps = {'line': {'wave': 6564.52, 'z': 'z', 'fwhm': 'fw', 'vel': 'v'},
             'continuum': {'type': 'none'}}
    gm = general_model(comps)
    assert gm.labels == ['z', 'fw', 'line_peak', 'v']
    z, v = 3.0, -300.
    wave = np.linspace(2.60, 2.65, 200001)
    flux = gm.evaluate(wave, z, 400., 1.0, v)
    expected = 6564.52*(1+z)/1e4*(1+v/3e5)
    assert wave[np.argmax(flux)] == pytest.approx(expected, abs=1e-6)


def test_free_ratio_parameter():
    comps = {'a': {'wave': 3727.1, 'z': 'z', 'fwhm': 'fw', 'peak_name': 'OII_peak'},
             'b': {'wave': 3729.875, 'z': 'z', 'fwhm': 'fw', 'ratio_to': 'a',
                   'ratio_param': 'OII_rat'},
             'continuum': {'type': 'none'}}
    gm = general_model(comps)
    assert gm.labels == ['z', 'fw', 'OII_peak', 'OII_rat']
    gm.model(np.linspace(1.4, 1.6, 50), 3.0, 100., 0.5, 1.4)
    wave = np.linspace(3725, 3732, 20001)*4/1e4
    gm.model(wave, 3.0, 30., 0.5, 1.4)
    assert gm.profiles['b'].max()/gm.profiles['a'].max() == pytest.approx(1.4, rel=1e-6)


def test_chained_ratio_ties_resolve_in_any_order():
    comps = {'c': {'wave': 5000., 'z': 'z', 'fwhm': 'fw', 'ratio_to': 'b', 'ratio': 0.5},
             'b': {'wave': 4900., 'z': 'z', 'fwhm': 'fw', 'ratio_to': 'a', 'ratio': 0.5},
             'a': {'wave': 4800., 'z': 'z', 'fwhm': 'fw'},
             'continuum': {'type': 'none'}}
    gm = general_model(comps)
    wave = np.linspace(4700, 5100, 40001)*2/1e4
    gm.model(wave, 1.0, 100., 1.0)
    assert gm.profiles['b'].max() == pytest.approx(0.5)
    assert gm.profiles['c'].max() == pytest.approx(0.25)


def test_circular_ties_raise():
    comps = {'a': {'wave': 1, 'z': 'z', 'fwhm': 'f', 'ratio_to': 'b', 'ratio': 1},
             'b': {'wave': 2, 'z': 'z', 'fwhm': 'f', 'ratio_to': 'a', 'ratio': 1}}
    with pytest.raises(ValueError, match='circular'):
        general_model(comps)


def test_tie_needs_exactly_one_ratio_kind():
    comps = {'a': {'wave': 1, 'z': 'z', 'fwhm': 'f'},
             'b': {'wave': 2, 'z': 'z', 'fwhm': 'f', 'ratio_to': 'a'}}
    with pytest.raises(ValueError, match="exactly one"):
        general_model(comps)


def test_shared_peak_name_is_one_parameter():
    comps = {'a': {'wave': 4800., 'z': 'z', 'fwhm': 'f', 'peak_name': 'p'},
             'b': {'wave': 4900., 'z': 'z', 'fwhm': 'f', 'peak_name': 'p'},
             'continuum': {'type': 'none'}}
    assert general_model(comps).labels == ['z', 'f', 'p']


def test_power_law_continuum_matches_astropy():
    from astropy.modeling.powerlaws import PowerLaw1D
    comps = {'line': {'wave': 6564.52, 'z': 'z', 'fwhm': 'fw'}}
    gm = general_model(comps)
    wave = np.linspace(2.5, 2.7, 100)
    flux = gm.evaluate(wave, 0.3, 1.2, 3.0, 300., 0.0)
    np.testing.assert_allclose(flux, PowerLaw1D.evaluate(wave, 0.3, 6564.52*4/1e4, alpha=1.2),
                               rtol=1e-13)


def test_evaluate_has_no_side_effects_but_model_does():
    gm = general_model(DOUBLET)
    gm.evaluate(np.linspace(1.7, 1.8, 50), 2.5, 300., 1.0)
    assert not gm.profiles and gm.lines is None
    gm.model(np.linspace(1.7, 1.8, 50), 2.5, 300., 1.0)
    assert set(gm.profiles) == {'red', 'blue'}


def test_as_function_metadata():
    assert doublet_func.__name__ == 'doublet_func'
    assert doublet_func.__module__ == __name__
    assert doublet_func.labels == ['z', 'fw', 'amp']
    assert list(inspect.signature(doublet_func).parameters) == ['x', 'z', 'fw', 'amp']


def test_as_function_pickles_by_reference():
    data = pickle.dumps(doublet_func)
    # Only module + name are stored (a few dozen bytes), not the generator object.
    assert len(data) < 100 and b'evaluate' not in data
    assert pickle.loads(data) is doublet_func
