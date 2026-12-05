"""Shared emission-line building blocks for the generated models.

Each helper returns a ``components`` dict fragment for :class:`general_model`; the model modules
(Halpha_models, OIII_models, Halpha_OIII_models, Full_optical) merge fragments and call
:func:`build`. Rest wavelengths are vacuum, in Angstrom, and defined only here.
"""
from .general_model import general_model

HALPHA = 6564.52
NII_R, NII_B = 6585.27, 6549.86
SII_R, SII_B = 6732.67, 6718.29
OIII_R, OIII_B = 5008.24, 4960.3
HBETA = 4862.6

DOUBLET_RATIO = 1/3  # [NII] 6548/6583 and [OIII] 4959/5007


def line(wave, peak, fwhm, z='z', vel=None):
    """One Gaussian line with a free amplitude parameter ``peak``."""
    comp = {'wave': wave, 'z': z, 'fwhm': fwhm, 'peak_name': peak}
    if vel is not None:
        comp['vel'] = vel
    return comp


def tied(wave, to, fwhm, ratio=None, ratio_param=None, z='z', vel=None):
    """One Gaussian line whose amplitude is ``ratio`` (or parameter ``ratio_param``) times ``to``'s."""
    comp = {'wave': wave, 'z': z, 'fwhm': fwhm, 'ratio_to': to}
    if ratio_param is not None:
        comp['ratio_param'] = ratio_param
    else:
        comp['ratio'] = ratio
    if vel is not None:
        comp['vel'] = vel
    return comp


def halpha_nii(tag, hal_peak, nii_peak, fwhm, z='z', vel=None):
    """Halpha + [NII] doublet (6548 = 6583/3)."""
    return {f'Halpha{tag}': line(HALPHA, hal_peak, fwhm, z, vel),
            f'NII_r{tag}': line(NII_R, nii_peak, fwhm, z, vel),
            f'NII_b{tag}': tied(NII_B, f'NII_r{tag}', fwhm, DOUBLET_RATIO, z=z, vel=vel)}


def sii(tag, r_peak, b_peak, fwhm, z='z', vel=None):
    """[SII] 6716, 6731 with independent amplitudes."""
    return {f'SII_r{tag}': line(SII_R, r_peak, fwhm, z, vel),
            f'SII_b{tag}': line(SII_B, b_peak, fwhm, z, vel)}


def oiii(tag, peak, fwhm, z='z', vel=None):
    """[OIII] doublet (4959 = 5007/3)."""
    return {f'OIII_r{tag}': line(OIII_R, peak, fwhm, z, vel),
            f'OIII_b{tag}': tied(OIII_B, f'OIII_r{tag}', fwhm, DOUBLET_RATIO, z=z, vel=vel)}


def hbeta(tag, peak, fwhm, z='z', vel=None):
    """Hbeta."""
    return {f'Hbeta{tag}': line(HBETA, peak, fwhm, z, vel)}


def power_law(pivot):
    """Power-law continuum ``cont*(x/pivot)**(-cont_grad)``, pivot at ``pivot*(1+z)``."""
    return {'continuum': {'type': 'power', 'wave': pivot, 'z': 'z'}}


def build(name, module, blocks, param_order):
    """Merge component fragments and return the model as a module-level function.

    ``param_order`` fixes the positional parameter order (and ``func.labels``); it must name
    every free parameter of the merged components.
    """
    components = {}
    for block in blocks:
        clash = set(block) & set(components)
        if clash:
            raise ValueError(f'{name}: duplicate component names {sorted(clash)}')
        components.update(block)
    return general_model(components, param_order=param_order).as_function(name, module)
