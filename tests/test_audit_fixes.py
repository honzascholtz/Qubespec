"""Regression tests for the bugs fixed on fix/audit-bugs (found while auditing for the docs)."""
# pylint: disable=redefined-outer-name  # pytest fixtures
import copy
import os
import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits

from QubeSpec import Maps
from QubeSpec import Plotting as emplot
from QubeSpec import QubeSpec as QS
from QubeSpec.Fitting import Fitting
from QubeSpec.Header_fix import astronometry_cor
from QubeSpec.Models import Halpha_OIII_models as HO
from QubeSpec.Models import Halpha_models as H
from QubeSpec.QubeSpec import Cube
from QubeSpec.Spaxel_fitting import Spaxel
from QubeSpec.Utils import Support as sp

matplotlib.use('Agg')

Z = 3.0
HO_TRUTH = [Z, 0.05, 0.0, 1.0, 0.3, 300., 0.15, 0.1, 2.0, 0.35]  # Halpha_OIII.labels order
H_TRUTH = [Z, 0.1, 0.0, 1.0, 0.3, 350., 0.15, 0.2]               # Halpha.labels order
FWHM_TO_W80 = 2*1.2815516/2.3548200                               # W80/FWHM of a Gaussian


@pytest.fixture(scope='module')
def ho_data():
    wave = np.linspace(4700, 6800, 3000)*(1+Z)/1e4
    flux = HO.Halpha_OIII(wave, *HO_TRUTH) + np.random.default_rng(3).normal(0, 0.02, wave.size)
    return wave, flux, np.full(wave.size, 0.02)


@pytest.fixture(scope='module')
def ho_fit(ho_data):
    np.random.seed(0)
    fit = Fitting(*ho_data, Z, sampler='leastsq')
    fit.fitting_Halpha_OIII('gal')
    return fit


@pytest.fixture(scope='module')
def halpha_fit():
    np.random.seed(0)
    wave = np.linspace(6300, 6900, 600)*(1+Z)/1e4
    flux = H.Halpha(wave, *H_TRUTH) + np.random.default_rng(5).normal(0, 0.02, wave.size)
    fit = Fitting(wave, flux, np.full(wave.size, 0.02), Z, sampler='leastsq')
    fit.fitting_Halpha('gal')
    return fit


class _FakeCube:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    """The attributes the map makers read from a Cube, for an (ny, nx) cube."""
    ID, band, z, flux_norm = 'T', 'R2700', Z, 1.0

    def __init__(self, path, wave, shape=(4, 5)):
        self.savepath = str(path) + '/'
        os.makedirs(self.savepath + 'Diagnostics', exist_ok=True)
        self.obs_wave = wave
        self.dim = [shape[0], shape[1], wave.size]
        self.center_data = np.array([1., shape[1]//2, shape[0]//2])
        self.flux = np.ma.array(np.zeros((wave.size, *shape)))
        self.error_cube = np.ma.array(np.ones((wave.size, *shape)))
        self.header = fits.Header({'CDELT1': -0.1/3600, 'CDELT2': 0.1/3600, 'CRPIX1': 1,
                                   'CRPIX2': 1, 'CRVAL1': 150., 'CRVAL2': 2.,
                                   'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN'})


def _dump(cube, name, results):
    with open(cube.savepath + f'T_R2700_spaxel_fit_raw_{name}.txt', 'wb') as fp:
        pickle.dump(results, fp)


def _layout_ok(layers, samples):
    """Kinematic layers are [median, median-p16, p84-median]."""
    np.testing.assert_allclose(layers, sp.median_errors(samples), rtol=1e-10)
    assert layers[1] >= 0 and layers[2] >= 0


HAL_INFO = {'Hal': {'wv': 6564.52, 'fwhm': 'Nar_fwhm',
                    'kin': {'peaks': ['Hal_peak'], 'fwhms': ['Nar_fwhm'], 'vels': []}},
            'OIII': {'wv': 5008.24, 'fwhm': 'Nar_fwhm'},
            'params': ['Nar_fwhm']}


# --- Map creation -------------------------------------------------------------

def test_map_general_flux_layout_and_info(tmp_path, ho_fit):
    """Fluxes use each line's wavelength; info is not modified; median-based layers."""
    cube = _FakeCube(tmp_path, ho_fit.waves)
    _dump(cube, 'general', [[1, 2, ho_fit]])
    info = copy.deepcopy(HAL_INFO)
    Maps.Map_creation_general(cube, info, SNR_cut=3)
    assert info == HAL_INFO
    Maps.Map_creation_general(cube, info, SNR_cut=3)   # a second call used to fail

    with fits.open(cube.savepath + 'T_general_fits_maps.fits') as hdul:
        assert hdul[0].header['ERRLAYOUT'] == sp.ERRLAYOUT
        for line in ('Hal', 'OIII'):
            expected = sp.flux_calc_mcmc(ho_fit, 'general', 1.0, wv_cent=HAL_INFO[line]['wv'],
                                         peak_name=line+'_peak', fwhm_name='Nar_fwhm')
            np.testing.assert_allclose(hdul[line].data[1:4, 1, 2], expected, rtol=1e-10)
        # The Halpha flux was computed at 5008 A before the fix (x0.76).
        assert hdul['Hal'].data[1, 1, 2] == pytest.approx(
            sp.flux_calc(ho_fit.props, 'Han', norm=1), rel=0.01)
        _layout_ok(hdul['Nar_fwhm'].data[:, 1, 2], ho_fit.chains['Nar_fwhm'])
        w80 = hdul['Hal_W80'].data[:, 1, 2]
        assert w80[1] >= 0 and w80[2] >= 0
        assert w80[0] == pytest.approx(FWHM_TO_W80*ho_fit.props['Nar_fwhm'][0], rel=0.05)
    plt.close('all')


def test_map_halpha_oiii_layout_and_oiii_components(tmp_path, ho_fit):
    cube = _FakeCube(tmp_path, ho_fit.waves)
    _dump(cube, 'Halpha_OIII', [[2, 3, ho_fit]])
    Maps.Map_creation_Halpha_OIII(cube, SNR_cut=3)
    with fits.open(cube.savepath + 'T_Halpha_OIII_fits_maps.fits') as hdul:
        assert hdul[0].header['ERRLAYOUT'] == sp.ERRLAYOUT
        _layout_ok(hdul['narrow_fwhm'].data[:, 2, 3], ho_fit.chains['Nar_fwhm'])
        z0 = cube.z
        _layout_ok(hdul['narrow_vel'].data[:, 2, 3], (ho_fit.chains['z']-z0)/(1+z0)*3e5)
        for name in ('Hal_w80', 'Hal_vel', 'OIII_w80', 'OIII_v10'):
            assert np.all(hdul[name].data[1:, 2, 3] >= 0), name
        flux, low, _ = sp.flux_calc_mcmc(ho_fit, 'OIIIn', 1.0)
        assert hdul['OIII_nar'].data[0, 2, 3] == pytest.approx(flux/low)
    plt.close('all')


def test_map_halpha_extension_names(tmp_path, halpha_fit):
    cube = _FakeCube(tmp_path, halpha_fit.waves)
    _dump(cube, 'Halpha', [[1, 1, halpha_fit]])
    Maps.Map_creation_Halpha(cube, SNR_cut=3)
    with fits.open(cube.savepath + 'T_Halpha_fits_maps.fits') as hdul:
        names = [hdu.name for hdu in hdul]
        assert len(names) == len(set(names)) and 'NII' in names
        assert hdul['NII'].data[1, 1, 1] == pytest.approx(
            sp.flux_calc_mcmc(halpha_fit, 'NIIt', 1.0)[0])
        assert hdul[0].header['ERRLAYOUT'] == sp.ERRLAYOUT
        assert np.all(hdul['Hal_w80'].data[1:, 1, 1] >= 0)
    plt.close('all')


def test_voronoi_kinematic_maps_differ(tmp_path, ho_fit):
    pytest.importorskip('vorbin')
    from QubeSpec.Voronoi import vor_bin  # pylint: disable=import-outside-toplevel
    cube = _FakeCube(tmp_path, ho_fit.waves)
    with open(cube.savepath + 'T_R2700_spaxel_fit_raw_general_voronoi.txt', 'wb') as fp:
        pickle.dump([[0, 0, ho_fit]], fp)
    seg = np.full(cube.dim[:2], -1)
    seg[1:3, 1:3] = 0
    info = copy.deepcopy(HAL_INFO)
    vor_bin.Map_creation_general(cube, info, seg, SNR_cut=3,
                                 brokenaxes_xlims=((1.95, 2.05), (2.6, 2.65)))
    assert info == HAL_INFO
    with fits.open(cube.savepath + 'T_general_fits_voronoi_maps.fits') as hdul:
        assert hdul[0].header['ERRLAYOUT'] == sp.ERRLAYOUT
        layers = {name: hdul['Hal_'+name].data[0, 1, 1] for name in ('W80', 'peakvel', 'v10',
                                                                     'v90')}
    assert len(set(np.round(list(layers.values()), 3))) == 4, layers
    assert layers['v10'] < layers['peakvel'] < layers['v90']
    plt.close('all')


# --- Fitting ------------------------------------------------------------------

def test_fitting_oiii_uses_its_window(ho_data):
    fit = Fitting(*ho_data, Z, sampler='leastsq')
    fit.fitting_OIII('gal')
    rest = fit.wave_fitloc/(1+Z)*1e4
    assert rest.min() > 4700 and rest.max() < 5100
    assert len(fit.flux_fitloc) == len(fit.wave_fitloc) == len(fit.error_fitloc)
    assert fit.props['OIII_peak'][0] == pytest.approx(HO_TRUTH[8], rel=0.05)


def test_fitting_general_summary_and_repr(ho_data):
    assert 'No fit performed' in repr(Fitting(*ho_data, Z))
    assert 'no fit performed' in str(Fitting(*ho_data, Z))
    fit = Fitting(*ho_data, Z, sampler='leastsq')
    fit.fitting_general(HO.Halpha_OIII, list(HO.Halpha_OIII.labels))
    assert fit.reduced_chi2 == pytest.approx(1.0, rel=0.2)
    assert 'Reduced chi-squared' in fit.summary()
    fig = fit.plot_fit()
    plt.close('all')
    assert fig is not None


# --- Support functions --------------------------------------------------------

def test_snr_sii_window_covers_both_lines():
    z, fwhm = 2.0, 300.
    wave = np.linspace(6650, 6800, 3000)*(1+z)/1e4
    res = {'z': [z], 'popt': [z, 0, 0], 'Nar_fwhm': [fwhm], 'SIIr_peak': [1.0],
           'SIIb_peak': [1.0]}
    flux = np.ma.array(np.zeros(wave.size), mask=np.zeros(wave.size, bool))
    snr = sp.SNR_calc(wave, flux, np.ones(wave.size), res, 'SII')
    model = sp.gauss(wave, 1, sp.SII_r*(1+z)/1e4, fwhm) + sp.gauss(wave, 1, sp.SII_b*(1+z)/1e4,
                                                                    fwhm)
    centre = 0.5*(sp.SII_r + sp.SII_b)*(1+z)/1e4
    half = (0.5*(sp.SII_r - sp.SII_b)/(0.5*(sp.SII_r + sp.SII_b)) + fwhm/3e5)*centre
    n_pix = np.sum(abs(wave - centre) < half)
    assert snr*np.sqrt(n_pix)/model.sum() > 0.97    # ~0.5 before: both lines sat at 6731 A


def test_snr_broad_halpha():
    z, zblr, fwhm, peak, err = 2.0, 2.003, 4000., 0.5, 0.1
    wave = np.linspace(6300, 6850, 2000)*(1+z)/1e4
    res = {'z': [z], 'zBLR': [zblr], 'popt': [z, 0, 0], 'BLR_fwhm': [fwhm],
           'BLR_Hal_peak': [peak]}
    flux = np.ma.array(np.zeros(wave.size), mask=np.zeros(wave.size, bool))
    snr = sp.SNR_calc(wave, flux, np.full(wave.size, err), res, 'Hblr')
    centre = sp.Hal*(1+zblr)/1e4
    in_window = abs(wave - centre) < fwhm/3e5*centre
    model = sp.gauss(wave, peak, centre, fwhm)
    assert snr == pytest.approx(model[in_window].sum()/(err*np.sqrt(in_window.sum())), rel=1e-6)
    assert snr > 50


def test_snr_ignores_masked_error_pixels():
    z = 2.0
    wave = np.linspace(6400, 6700, 1000)*(1+z)/1e4
    res = {'z': [z], 'popt': [z, 0, 0], 'Nar_fwhm': [300.], 'Hal_peak': [1.0]}
    error = np.ones(wave.size)
    centre = np.argmin(abs(wave - sp.Hal*(1+z)/1e4))
    mask = np.zeros(wave.size, bool)
    mask[:centre-30] = True          # masked pixels before the line shifted the error array
    error[:centre-30] = 1e6
    flux = np.ma.array(np.zeros(wave.size), mask=mask)
    full = sp.SNR_calc(wave, np.ma.array(np.zeros(wave.size)), np.ones(wave.size), res, 'Hn')
    assert sp.SNR_calc(wave, flux, error, res, 'Hn') == pytest.approx(full)


@pytest.mark.parametrize('func, line_label', [(sp.W80_Halpha_calc, 'Hal'),
                                              (sp.W80_NII_calc, 'NII')])
def test_w80_layout_and_zero_point(halpha_fit, func, line_label):
    np.random.seed(1)
    res = func(halpha_fit, N=100, z=Z)
    for name in ('vel_peak', 'v10', 'v50', 'v90', 'w80'):
        assert res[name].shape == (3,) and res[name][1] >= 0 and res[name][2] >= 0, name
    # The fitted z is the truth, so the line centre is at ~0 km/s (the [NII] zero point was
    # set at 6564 A, i.e. ~+970 km/s; Halpha at 6564 A gave ~+24 km/s).
    assert abs(res['v50'][0]) < 10, line_label
    assert abs(res['vel_peak'][0]) < 10, line_label
    assert res['w80'][0] == pytest.approx(FWHM_TO_W80*halpha_fit.props['Nar_fwhm'][0], rel=0.03)


def test_vel_kin_percentiles_single_draw_includes_narrow_line(halpha_fit):
    res = sp.vel_kin_percentiles(halpha_fit, ['Hal_peak'], ['Nar_fwhm'], [], rest_wave=sp.Hal,
                                 N=1)
    assert res['w80'] == pytest.approx(FWHM_TO_W80*halpha_fit.props['Nar_fwhm'][0], rel=0.02)


def test_w80_oiii_outflow_without_peak_raises():
    class _Fit:  # pylint: disable=too-few-public-methods
        props = {'outflow_fwhm': [500.], 'OIII_peak': [1.0]}
    with pytest.raises(KeyError, match='OIII_out_peak'):
        sp.W80_OIII_calc(_Fit())


def test_median_errors():
    samples = np.random.default_rng(0).normal(10, 2, 100000)
    med, low, high = sp.median_errors(samples)
    assert med == pytest.approx(10, abs=0.05) and low == pytest.approx(2, rel=0.03)
    assert high == pytest.approx(2, rel=0.03)
    np.testing.assert_allclose(sp.percentiles_to_errors([5, 3, 9]), [5, 2, 4])


def test_jadify_template_exists():
    from QubeSpec import jadify_temp  # pylint: disable=import-outside-toplevel
    assert os.path.isfile(os.path.join(jadify_temp.__path__[0],
                                       'Temp_prism_clear_v3.0_extr3_1D.fits'))


# --- Cube methods -------------------------------------------------------------

def test_psf_matching_sigma_uses_fwhm_and_pixel_scale():
    def psf(wave):
        return np.array([0.1*wave, 0.2*wave])
    sigma = Cube.psf_matching_sigma(psf, 1.0, 2.0, pixel_scale=0.1)
    expected = np.sqrt([0.04 - 0.01, 0.16 - 0.04])/2.3548200/0.1
    np.testing.assert_allclose(sigma, expected, rtol=1e-6)

    cube = Cube.__new__(Cube)
    cube.header = fits.Header({'CDELT2': -0.05/3600})
    assert cube.pixel_scale() == pytest.approx(0.05)


def test_psf_matching_kernel_gives_reference_fwhm():
    from astropy.convolution import Gaussian2DKernel, convolve_fft  # pylint: disable=C0415
    pix = 0.05

    def psf(wave):
        return np.array([0.1 + 0.05*wave]*2)
    yy, xx = np.mgrid[:101, :101] - 50.
    sig_in = psf(1.0)[0]/2.35482/pix
    image = np.exp(-(xx**2 + yy**2)/(2*sig_in**2))
    sig_k = Cube.psf_matching_sigma(psf, 1.0, 3.0, pix)
    out = convolve_fft(image, Gaussian2DKernel(sig_k[0], sig_k[1]))
    sig_out = np.sqrt(np.sum(out*xx**2)/np.sum(out))
    assert sig_out*2.35482*pix == pytest.approx(psf(3.0)[0], rel=0.01)


def _unwrap_cube(tmp_path, instrument, cdelt):
    ny, nx, nw = 9, 11, 40
    cube = Cube.__new__(Cube)
    cube.instrument, cube.z, cube.ID, cube.band = instrument, Z, 'T', 'R2700'
    cube.savepath = str(tmp_path) + '/'
    cube.dim = [ny, nx, nw]
    cube.obs_wave = np.linspace(2.0, 2.1, nw)
    cube.flux = np.ma.array(np.ones((nw, ny, nx)), mask=np.zeros((nw, ny, nx), bool))
    cube.error_cube = np.ones((nw, ny, nx))
    cube.sky_clipped = np.zeros((nw, ny, nx), bool)
    cube.sky_clipped_1D = np.zeros(nw, bool)
    cube.Sky_stack_mask = np.zeros((nw, ny, nx), bool)   # mask_JWST: True = bad spaxel
    cube.Median_stack_white = np.ones((ny, nx))
    cube.center_data = np.array([1., 5., 4.])            # x=5, y=4
    cube.header = fits.Header({'CDELT2': cdelt})
    cube.unwrap_cube(rad=0.25, sp_binning='Single', err_range=[0])
    with open(cube.savepath + 'T_R2700_Unwrapped_cube.txt', 'rb') as fp:
        return pickle.load(fp)


@pytest.mark.parametrize('instrument, cdelt', [('MIRI', 0.1/3600), ('NIRSPEC_IFU', -0.1/3600)])
def test_unwrap_cube_selects_aperture(tmp_path, instrument, cdelt):
    unwrapped = _unwrap_cube(tmp_path, instrument, cdelt)
    expected = sp.create_circular_mask(9, 11, center=[5., 4.], radius=2.5)
    assert sorted((i, j) for i, j, *_ in unwrapped) == sorted(zip(*np.where(expected)))
    plt.close('all')


def test_find_center_fallback_on_non_square_cube():
    ny, nx = 10, 20
    cube = Cube.__new__(Cube)
    cube.dim = [ny, nx, 5]
    cube.flux = np.ma.array(np.zeros((5, ny, nx)), mask=np.zeros((5, ny, nx), bool))
    cube.Median_stack_white = np.ma.array(np.zeros((ny, nx)), mask=np.zeros((ny, nx), bool))
    cube.header = fits.Header({'CDELT2': 0.2/3600})
    with pytest.warns(Warning):
        cube.find_center()
    assert cube.center_data[1] == nx//2 and cube.center_data[2] == ny//2


def test_background_subtraction_needs_mask_or_range():
    cube = Cube.__new__(Cube)
    cube.flux = np.ma.array(np.ones((120, 4, 4)))
    with pytest.raises(ValueError, match='source_mask'):
        cube.background_subtraction()


def test_shortcut_without_source_mask(monkeypatch, tmp_path):
    calls = {}

    class _Cube:  # pylint: disable=too-few-public-methods
        def __init__(self, **kwargs):
            pass

        def background_subtraction(self, **kwargs):
            calls['bkg'] = kwargs

        def __getattr__(self, name):
            return lambda *a, **k: None

    monkeypatch.setattr(QS, 'Cube', _Cube)
    setup = {'file': 'x.fits', 'z': Z, 'ID': 'T', 'instrument': 'NIRSPEC_IFU',
             'save_path': str(tmp_path), 'norm': 1e-15, 'mask_threshold': 6,
             'mask_channels': [], 'line_map_wavelength': [2.6, 2.7], 'PSF_match': False,
             'PSF_match_wv': 5.0, 'Object_center': [10, 10], 'Aperture_extraction': 0.2,
             'err_range': [0], 'err_boundary': 4.}
    QS.Shortcut(setup)
    assert len(calls['bkg']['source_mask']) == 0
    assert calls['bkg']['wave_range'] == [2.6, 2.7]


def test_report_after_halpha_oiii_collapse(capsys, ho_data, tmp_path):
    os.makedirs(tmp_path/'Diagnostics')
    cube = Cube.__new__(Cube)
    cube.z = Z
    cube.obs_wave, flux, error = ho_data
    cube.D1_spectrum = np.ma.array(flux, mask=np.zeros(flux.size, bool))
    cube.D1_spectrum_er = error
    cube.savepath, cube.ID = str(tmp_path) + '/', 'T'
    cube.fitting_collapse_Halpha_OIII(plot=0, sampler='leastsq')
    cube.report()
    assert 'SNR of the line' in capsys.readouterr().out
    assert cube.SNR == cube.SNR_hal > 10
    plt.close('all')


# --- Spaxel fitting, plotting, misc --------------------------------------------

@pytest.mark.parametrize('cls', [Spaxel.Halpha_OIII, Spaxel.OIII, Spaxel.Halpha])
def test_spaxel_unknown_model_raises(cls):
    spx = cls()
    spx.models = 'Outflow'
    with pytest.raises(ValueError, match='valid values'):
        spx.fit_spaxel([0, 0, np.ones(10), np.ones(10), np.ones(10), Z])


@pytest.mark.parametrize('func, args', [(emplot.OIII_map_plotting, ('T', 'maps.fits')),
                                        (emplot.Plot_results_Halpha_OIII, ('maps.fits',))])
def test_legacy_plotters_raise(func, args):
    with pytest.raises(NotImplementedError, match='Visualize'):
        func(*args)


def test_header_fix_output_name(tmp_path):
    path = tmp_path/'cube.fits'
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 2)))]).writeto(path)
    astronometry_cor(str(path), [150., 2., 10., 12.])
    assert (tmp_path/'cube_shifted.fits').exists()
    assert fits.getheader(tmp_path/'cube_shifted.fits', 1)['CRPIX2'] == 12.
