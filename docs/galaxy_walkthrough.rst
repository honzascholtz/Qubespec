.. _galaxy_walkthrough:

Walkthrough: one galaxy from cube to maps
=========================================

This page follows a complete analysis of one galaxy, COS-30 (z = 6.85), observed with the NIRSpec
IFU in G395H/F290LP (R ~ 2700). It condenses the notebook used for the real analysis, so it is
the order in which the steps are actually run. Each step is explained in detail on the earlier
pages; here the point is how they fit together.

.. contents:: Steps
   :local:
   :depth: 1

Run steps 1 – 2 once and save the cube; later sessions start from step 3 by loading it. The
spaxel fits (step 6) are best run as a script (``python run_spaxels.py``), since they take a long
time and use ``multiprocessing``.

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    import yaml
    from brokenaxes import brokenaxes

    import QubeSpec as IFU
    import QubeSpec.Fitting as emfit
    import QubeSpec.Plotting as emplot

    PATH = '/Users/jansen/My Drive/Astro/'


1. Describe the cube
--------------------

.. code-block:: python

    QubeSpec_setup = {}
    QubeSpec_setup['z'] = 6.851
    QubeSpec_setup['ID'] = 'COS30_R2700'
    QubeSpec_setup['instrument'] = 'NIRSPEC_IFU_fl'     # cube in F_lambda (GTO pipeline)
    QubeSpec_setup['save_path'] = PATH+'COS30_IFS/Saves/R2700/'
    QubeSpec_setup['file'] = PATH+'COS30_IFS/Data/JWST/COS30-..._s3d.fits'
    QubeSpec_setup['norm'] = 1e-15

    QubeSpec_setup['mask_threshold'] = 6
    QubeSpec_setup['mask_channels'] = []

    QubeSpec_setup['Source_mask'] = PATH+'COS30_IFS/Saves/R2700/R2700_source.fits'
    QubeSpec_setup['line_map_wavelength'] = [3.92, 3.94]    # around [OIII]5007

    QubeSpec_setup['PSF_match'] = False

    QubeSpec_setup['Object_center'] = [61, 50]
    QubeSpec_setup['Aperture_extraction'] = 0.2
    QubeSpec_setup['err_range'] = [3.95, 4.05, 5.0, 5.1]   # line-free, one per detector
    QubeSpec_setup['err_boundary'] = 4.1                   # in the detector gap

    QubeSpec_setup['Spaxel_mask'] = PATH+'COS30_IFS/Saves/R2700/R2700_source.fits'
    QubeSpec_setup['ncpu'] = 8

    with open(QubeSpec_setup['save_path']+'QubeSpec_setup_R2700.yml', 'w') as fp:
        yaml.dump(QubeSpec_setup, fp)

The two error ranges sit on either side of the G395H detector gap, so each detector gets its own
error scaling (see :ref:`Starting-with-QubeSpec`).


2. Prepare the cube
-------------------

.. code-block:: python

    Cube = IFU.Cube(Full_path=QubeSpec_setup['file'], z=QubeSpec_setup['z'],
                    ID=QubeSpec_setup['ID'], flag=QubeSpec_setup['instrument'],
                    savepath=QubeSpec_setup['save_path'], Band='NIRSPEC',
                    norm=QubeSpec_setup['norm'])

    Cube.mask_JWST(0, threshold=QubeSpec_setup['mask_threshold'],
                   spe_ma=QubeSpec_setup['mask_channels'])
    Cube.background_subtraction(source_mask=IFU.sp.QFitsview_mask(QubeSpec_setup['Source_mask']),
                                wave_range=QubeSpec_setup['line_map_wavelength'], plot=1)
    Cube.collapse_white(1)
    Cube.find_center(1, manual=QubeSpec_setup['Object_center'])
    Cube.D1_spectra_collapse(1, rad=QubeSpec_setup['Aperture_extraction'],
                             err_range=QubeSpec_setup['err_range'],
                             boundary=QubeSpec_setup['err_boundary'], plot_err=1)

    Cube.save(PATH+'COS30_IFS/Saves/R2700/R2700_QubeSpec.txt')

(``Cube = IFU.Shortcut(QubeSpec_setup)`` does the same in one line if the setup also contains
``'PSF_match_wv'``.) Every later session starts with:

.. code-block:: python

    with open(PATH+'COS30_IFS/Saves/R2700/QubeSpec_setup_R2700.yml') as fp:
        QubeSpec_setup = yaml.safe_load(fp)
    Cube = IFU.Cube()
    Cube.load(PATH+'COS30_IFS/Saves/R2700/R2700_QubeSpec.txt')


3. A first fit of the integrated spectrum
-----------------------------------------

A quick fit with a built-in model shows the redshift, the line widths and whether there are broad
wings:

.. code-block:: python

    Cube.fitting_collapse_Halpha_OIII(models='Outflow_only', plot=1, sampler='emcee')  # or 'blackjax'
    plt.show()

    print(Cube.D1_fit_full.summary())

The fitted redshift is stored in ``Cube.z`` and used to centre the priors of later fits.


4. The full spectrum with a custom model
----------------------------------------

G395H covers rest-frame 3600 – 6800 Å at this redshift, so all the strong optical lines can be
fitted together. The model (``model_full``; see :ref:`Fitting`, *Writing a model by hand*) has one
narrow component for [OII], [NeIII], HeI, Hdelta, Hgamma, [OIII]4363, HeII, Hbeta, [OIII],
Halpha and [NII], with the NIRSpec LSF at each line added in quadrature to ``Nar_fwhm``. Its
labels are ``z, cont, cont_grad, Hal_peak, NII_peak, OIII_peak, Hbeta_peak, Hgamma_peak,
Hdelta_peak, NeIII_peak, OII_peak, OII_rat, OIIIc_peak, HeI_peak, HeII_peak, Nar_fwhm`` (the
Fitting page shows the Halpha, [NII], [OIII] and Hbeta part; the other lines are added the same
way).

.. code-block:: python

    optical_mod = model_full(Cube.z)

    priors = {'z': [Cube.z, 'normal_hat', Cube.z, 0.001, Cube.z-0.05, Cube.z+0.05]}
    priors['cont'] = [0.1, 'loguniform', -3, 1]
    priors['cont_grad'] = [0.2, 'normal', 0, 0.2]
    priors['Nar_fwhm'] = [300, 'uniform', 120, 350]
    priors['Hal_peak'] = [5., 'loguniform', -3, 1]
    priors['OIII_peak'] = [5., 'loguniform', -3, 1.3]
    priors['Hbeta_peak'] = [2, 'loguniform', -3, 1]
    priors['OII_rat'] = [1, 'uniform', 0.34, 1.5]
    for name in ['NII_peak', 'Hgamma_peak', 'Hdelta_peak', 'NeIII_peak', 'OII_peak',
                 'OIIIc_peak', 'HeI_peak', 'HeII_peak']:
        priors[name] = [0., 'loguniform', -3, 1]

    optical = emfit.Fitting(Cube.obs_wave, Cube.D1_spectrum, Cube.D1_spectrum_er, Cube.z,
                            priors=priors, N=5000, ncpu=1)
    optical.fitting_general(optical_mod.Full_optical, optical_mod.labels,
                            emfit.logprior_general_scipy)
    optical.save(PATH+'COS30_IFS/Saves/R2700/Full_fit_1D.txt')

    optical.corner()

    ax = brokenaxes(xlims=((2.86, 3.0), (3.75, 3.96), (5.12, 5.22)), hspace=.05)
    ax.plot(Cube.obs_wave, Cube.D1_spectrum, drawstyle='steps-mid')
    ax.plot(Cube.obs_wave, optical.yeval, 'r-')

.. figure:: walkthrough_files/cos30_1D_fit.png

   The 0.2" aperture spectrum of COS-30 around [OII], Hbeta + [OIII] and Halpha + [NII], with the
   best-fit model and the residuals.

Fluxes come from the chains; the ``'general'`` mode works for any line of the model:

.. code-block:: python

    norm = Cube.flux_norm
    fluxes = {
        'Halpha': IFU.sp.flux_calc_mcmc(optical, 'general', norm, wv_cent=6563,
                                        peak_name='Hal_peak', fwhm_name='Nar_fwhm'),
        'Hbeta':  IFU.sp.flux_calc_mcmc(optical, 'general', norm, wv_cent=4861,
                                        peak_name='Hbeta_peak', fwhm_name='Nar_fwhm'),
        'OIII':   IFU.sp.flux_calc_mcmc(optical, 'general', norm, wv_cent=5008,
                                        peak_name='OIII_peak', fwhm_name='Nar_fwhm'),
        'OIII4363': IFU.sp.flux_calc_mcmc(optical, 'general', norm, wv_cent=4363,
                                          peak_name='OIIIc_peak', fwhm_name='Nar_fwhm'),
        'OII3727': IFU.sp.flux_calc_mcmc(optical, 'general', norm, wv_cent=3727.1,
                                         peak_name='OII_peak', fwhm_name='Nar_fwhm'),
        'OII3729': IFU.sp.flux_calc_mcmc(optical, 'general', norm, wv_cent=3729.875,
                                         peak_name='OII_peak', fwhm_name='Nar_fwhm',
                                         ratio_name='OII_rat'),
    }
    for line, (f, lo, hi) in fluxes.items():
        print(f'{line:9s} {f:.3e} -{lo:.1e} +{hi:.1e} erg/s/cm2')

    print('EW(Halpha) =', IFU.sp.EW_calc_mcmc(optical, 'general', norm, wv_cent=6563,
                                               peak_name='Hal_peak', fwhm_name='Nar_fwhm',
                                               wv_cont=6563))

Because ``model_full`` adds the LSF inside the model, ``Nar_fwhm`` is the intrinsic width, and the
fluxes above (which use ``Nar_fwhm`` alone) are slightly underestimated for lines where the LSF
matters; pass the LSF of the line with ``lsf=optical_mod.lsf_hal`` etc. to include it.


5. Spectra of regions
---------------------

The same model is fitted to the spectra of several regions (clumps, the [NII]-bright region,
...), drawn in QFitsView or DS9. A loop keeps this short:

.. code-block:: python

    regions = {
        'main':       IFU.sp.QFitsview_mask(PATH+'COS30_IFS/Saves/R2700/R2700_main.fits'),
        'main_left':  IFU.sp.QFitsview_mask(PATH+'COS30_IFS/Saves/R2700/Main_left_clump.fits'),
        'main_right': IFU.sp.QFitsview_mask(PATH+'COS30_IFS/Saves/R2700/Main_right_clump.fits'),
        'high_dens':  IFU.sp.DS9_region_mask(PATH+'COS30_IFS/Saves/High_dens_ds9.reg', Cube.header),
    }

    results = {}
    for name, region in regions.items():
        flux, error, mask = Cube.Regional_Spec(manual_mask=region,
                                               err_range=QubeSpec_setup['err_range'],
                                               boundary=QubeSpec_setup['err_boundary'])
        fit = emfit.Fitting(Cube.obs_wave, np.ma.masked_invalid(flux), error, Cube.z,
                            priors=priors, N=5000, ncpu=1)
        fit.fitting_general(optical_mod.Full_optical, optical_mod.labels,
                            emfit.logprior_general_scipy)
        fit.save(PATH+f'COS30_IFS/Saves/R2700/1D_fit_{name}.txt')

        results[name] = {
            'Halpha': IFU.sp.flux_calc_mcmc(fit, 'Han', Cube.flux_norm),
            'NII':    IFU.sp.flux_calc_mcmc(fit, 'NII', Cube.flux_norm),
            'OIII':   IFU.sp.flux_calc_mcmc(fit, 'OIIIt', Cube.flux_norm),
            'Hbeta':  IFU.sp.flux_calc_mcmc(fit, 'Hbeta', Cube.flux_norm),
        }

The built-in modes (``'Han'``, ``'NII'``, ``'OIIIt'``, ``'Hbeta'``) work here because the custom
model uses the same parameter names as the built-in models (``Hal_peak``, ``Nar_fwhm``, ...).


6. Fit every spaxel
-------------------

Unwrap the cube once, then fit it with the custom model and with the built-in Halpha + [OIII]
outflow model:

.. code-block:: python

    # run_spaxels.py
    mask = IFU.sp.QFitsview_mask(QubeSpec_setup['Spaxel_mask'])
    Cube.unwrap_cube(mask_manual=mask, err_range=QubeSpec_setup['err_range'],
                     boundary=QubeSpec_setup['err_boundary'])

    # spaxel priors: smaller starting amplitudes and lower bounds than for the integrated spectrum
    ds, dh = 300/3e5*(1+Cube.z), 1000/3e5*(1+Cube.z)
    priors_spx = {'z': [Cube.z, 'normal_hat', Cube.z, ds, Cube.z-dh, Cube.z+dh]}
    priors_spx['cont'] = [0.001, 'loguniform', -5, 1]
    priors_spx['cont_grad'] = [0.1, 'normal', 0, 0.2]
    priors_spx['Nar_fwhm'] = [300, 'uniform', 120, 600]
    priors_spx['OII_rat'] = [1, 'uniform', 0.35, 1.4]
    for name in optical_mod.labels:
        if name.endswith('_peak'):
            priors_spx[name] = [0.01, 'loguniform', -5, 1]

    priors_ho = ...   # priors for the built-in Halpha+[OIII] model, as in 'Built-in models'
                      # on the spaxel-fitting page

    if __name__ == '__main__':
        spx = IFU.Spaxel.general()
        spx.Spaxel_fitting(Cube, optical_mod.Full_optical, optical_mod.labels, priors_spx,
                           emfit.logprior_general_scipy, Ncores=QubeSpec_setup['ncpu'])

        spx = IFU.Spaxel.Halpha_OIII()
        spx.Spaxel_fitting(Cube, models='outflow_both', Ncores=QubeSpec_setup['ncpu'],
                           priors=priors_ho)

After making the maps (step 7), look at the maps and at
``COS30_R2700_Spaxel_Halpha_OIII_fit_detection_only.pdf`` (the fit of every spaxel), refit the
spaxels that went wrong, and remake the maps:

.. code-block:: python

    if __name__ == '__main__':
        IFU.Spaxel.general().Spaxel_topup(Cube, to_fit=[[50, 58]],
                                          fitted_model=optical_mod.Full_optical,
                                          labels=optical_mod.labels, priors=priors_spx,
                                          logprior=emfit.logprior_general)
        IFU.Spaxel.Halpha_OIII().Spaxel_toptup(Cube, to_fit=[[60, 41], [57, 41], [50, 48]],
                                               models='outflow_both', priors=priors_ho)


7. Make the maps
----------------

.. code-block:: python

    OIII_kins = {'fwhms': ['Nar_fwhm'], 'vels': [], 'peaks': ['OIII_peak']}
    Hal_kins = {'fwhms': ['Nar_fwhm'], 'vels': [], 'peaks': ['Hal_peak']}

    info = {'Hal': {'wv': 6563, 'fwhm': 'Nar_fwhm', 'kin': Hal_kins}}
    info['NII']    = {'wv': 6583,     'fwhm': 'Nar_fwhm'}
    info['OIII']   = {'wv': 5008,     'fwhm': 'Nar_fwhm', 'kin': OIII_kins}
    info['Hbeta']  = {'wv': 4861,     'fwhm': 'Nar_fwhm'}
    info['Hgamma'] = {'wv': 4341.647, 'fwhm': 'Nar_fwhm'}
    info['Hdelta'] = {'wv': 4102.859, 'fwhm': 'Nar_fwhm'}
    info['NeIII']  = {'wv': 3869.68,  'fwhm': 'Nar_fwhm'}
    info['OII']    = {'wv': 3727.1,   'fwhm': 'Nar_fwhm'}
    info['OIIIc']  = {'wv': 4363,     'fwhm': 'Nar_fwhm'}
    info['HeI']    = {'wv': 3889,     'fwhm': 'Nar_fwhm'}
    info['params'] = ['OII_rat']

    IFU.Maps.Map_creation_general(Cube, info, SNR_cut=4.)
    IFU.Maps.Map_creation_Halpha_OIII(Cube, SNR_cut=4, fwhmrange=[300, 600],
                                      velrange=[-100, 200])

This writes ``COS30_R2700_general_fits_maps.fits`` and
``COS30_R2700_Halpha_OIII_fits_maps.fits``.

.. code-block:: python

    from astropy.io import fits

    with fits.open(Cube.savepath+'COS30_R2700_Halpha_OIII_fits_maps.fits') as hdu:
        oiii, hal, nii = hdu['OIII'].data[1], hdu['Hal'].data[1], hdu['NII'].data[1]

.. figure:: walkthrough_files/cos30_flux_maps.png

   [OIII], Halpha and [NII] flux maps (layer 1 of each line extension; NaN where S/N < 4).

Browse the maps and the fit of every spaxel:

.. code-block:: python

    import QubeSpec.Visualizations as viz
    viz.Visualize(Cube.savepath+'COS30_R2700_Halpha_OIII_fits_maps.fits',
                  ['OIII', 'Hal', 'OIII_vel'], indc=[1, 1, 0]).showme(xlims=(3.8, 3.96))


8. Check single spaxels
-----------------------

When a spaxel looks odd in the maps, open its fits from the raw file, apply the same BIC rule as
the map maker and look at the corner plot and the fit (see :ref:`spaxel_fitting`, *Inspecting and
refitting single spaxels*).


9. Regions from the maps
------------------------

Finally, regions defined on the maps (here, where [NII] is detected) are saved as DS9 files and
used to extract integrated spectra, which go back to step 5:

.. code-block:: python

    from astropy.wcs import WCS
    from regions import PixCoord, CirclePixelRegion

    with fits.open(Cube.savepath+'COS30_R2700_Halpha_OIII_fits_maps.fits') as hdu:
        header = hdu['PRIMARY'].header
    wcs2d = WCS(IFU.sp.header_to_2D(header))

    for name, centre, radius in [('NII', (61, 50), 4), ('NII_small', (57, 57), 2),
                                 ('NII_east', (44, 50), 2)]:
        region = CirclePixelRegion(PixCoord(*centre), radius=radius)
        region.to_sky(wcs2d).write(PATH+f'COS30_IFS/Saves/{name}_ds9.reg', overwrite=True)

.. figure:: walkthrough_files/cos30_regions.png
   :width: 50%

   The [NII] map with the three regions.
