.. _spaxel_fitting:

Spaxel-by-spaxel fitting and maps
=================================

Fitting every spaxel of a cube takes three steps, each writing a file to ``save_path``:

#. **Unwrap the cube** (``Cube.unwrap_cube``): extract the spectrum and error of every spaxel
   to fit, optionally binned → ``<ID>_<band>_Unwrapped_cube<add>.txt``.
#. **Fit every spectrum** (the ``QubeSpec.Spaxel`` classes), in parallel →
   ``<ID>_<band>_spaxel_fit_raw_<kind><add>.txt``.
#. **Make maps** (``QubeSpec.Maps``): choose the model per spaxel, compute fluxes and kinematics
   and save them as FITS → ``<ID>_<kind>_fits_maps<add>.fits``.

Because each step reads the file of the previous one, you can rerun a step (e.g. remake the maps
with a different S/N cut) without redoing the others. ``add`` is a free string appended to the
file names, to keep several versions apart.

.. contents:: On this page
   :local:
   :depth: 2

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    import QubeSpec as IFU
    import QubeSpec.Fitting as emfit

    Cube = IFU.Cube()
    Cube.load(PATH+'COS30_IFS/Saves/R2700/R2700_QubeSpec.txt')


1. Unwrapping the cube
----------------------

.. code-block:: python

    mask_spaxel = IFU.sp.QFitsview_mask(QubeSpec_setup['Spaxel_mask'])

    Cube.unwrap_cube(mask_manual=mask_spaxel,
                     err_range=QubeSpec_setup['err_range'],
                     boundary=QubeSpec_setup['err_boundary'],
                     sp_binning='Nearest', binning_pix=1, add='')

.. image:: Spaxel_fitting_files/Spaxel_fitting_5_0.png

Which spaxels are fitted:

* ``mask_manual`` – a 2D mask, **True/1 = excluded**, False/0 = fitted (the numpy masked-array
  convention). ``QFitsview_mask`` returns 0 on the spaxels selected in QFitsView, so a selection
  of the galaxy can be passed directly. A DS9 region works too:
  ``IFU.sp.DS9_region_mask('galaxy.reg', Cube.header)``.
* Without ``mask_manual``: all spaxels within ``rad`` arcsec (default 0.4) of
  ``Cube.center_data``.

How each spectrum is made:

* ``sp_binning='Nearest'`` (default) – the median of a box of (2 × ``binning_pix`` + 1)² spaxels
  centred on the spaxel (3 × 3 for ``binning_pix=1``). This raises the S/N at the cost of
  resolution; with NIRSpec's 0.05" spaxels, 3 × 3 is close to the PSF.
* ``sp_binning='Single'`` – each spaxel on its own.
* The error is the error extension propagated over the box and rescaled to the noise with
  ``err_range`` and ``boundary``, as for the 1D spectra (:ref:`Starting-with-QubeSpec`). For KMOS
  and SINFONI it is the scatter of the spectrum.

The unwrapped file is a pickled list with one entry per spaxel,
``[i, j, flux, error, obs_wave, z]``, where ``i`` is the row (y) and ``j`` the column (x).

Voronoi binning
~~~~~~~~~~~~~~~

For faint sources, bin to a target S/N instead (needs ``vorbin``):

.. code-block:: python

    import QubeSpec.Voronoi as vor

    Map_seg = vor.Voronoi_binning(Map_SNR, Map_noise, target_SNR=5)   # 2D S/N and noise maps
    vor.unwrap_voronoi(Cube, Map_seg, add='', err_range=QubeSpec_setup['err_range'],
                       boundary=QubeSpec_setup['err_boundary'])

This writes ``<ID>_<band>_Unwrapped_cube_voronoi.txt``; fit it with ``add='_voronoi'`` and make the
maps with ``vor.Map_creation_general(Cube, info, Map_seg, ...)``, which writes
``<ID>_general_fits_voronoi_maps.fits``.


2. Fitting every spaxel
-----------------------

The ``QubeSpec.Spaxel`` module has one class per built-in model family and one for custom models:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Class
     - ``models=``
     - Output file
   * - ``Spaxel.Halpha()``
     - ``'Single'``, ``'BLR'``, ``'BLR_simple'``, ``'outflow_both'``, ``'BLR_both'``
     - ``..._spaxel_fit_raw_Halpha<add>.txt``
   * - ``Spaxel.OIII()``
     - same
     - ``..._spaxel_fit_raw_OIII<add>.txt``
   * - ``Spaxel.Halpha_OIII()``
     - same
     - ``..._spaxel_fit_raw_Halpha_OIII<add>.txt``
   * - ``Spaxel.general()``
     - your model
     - ``..._spaxel_fit_raw_general<add>.txt``

The ``models=`` options:

* ``'Single'`` – narrow lines only.
* ``'BLR_simple'`` – narrow lines + broad line; ``'BLR'`` – narrow + outflow + broad line.
* ``'outflow_both'`` – fits both the narrow-only and the outflow model in every spaxel; the map
  maker then picks one per spaxel with the BIC.
* ``'BLR_both'`` – fits ``BLR_simple`` and ``BLR``, chosen the same way.

Anything else raises a ``ValueError`` (valid values: ``IFU.Spaxel.SPAXEL_MODELS``).

Built-in models
~~~~~~~~~~~~~~~

.. code-block:: python

    dvmax = 1000/3e5*(1+Cube.z)
    dvstd = 200/3e5*(1+Cube.z)
    priors = {'z': [Cube.z, 'normal_hat', Cube.z, dvstd, Cube.z-dvmax, Cube.z+dvmax]}
    priors['cont'] = [0.01, 'uniform', -0.1, 0.03]
    priors['cont_grad'] = [0, 'normal', 0, 0.3]
    priors['Nar_fwhm'] = [300, 'uniform', 100, 400]
    for name in ['Hal_peak', 'NII_peak', 'SIIr_peak', 'SIIb_peak', 'OIII_peak', 'Hbeta_peak',
                 'OIII_out_peak', 'Hbeta_out_peak', 'Hal_out_peak', 'NII_out_peak']:
        priors[name] = [0, 'loguniform', -6, 1]
    priors['outflow_fwhm'] = [800, 'uniform', 450, 1000]
    priors['outflow_vel'] = [-50, 'normal', 0, 300]

    if __name__ == '__main__':
        spx = IFU.Spaxel.Halpha_OIII()
        spx.Spaxel_fitting(Cube, models='outflow_both', add='',
                           Ncores=QubeSpec_setup['ncpu'], priors=priors, sampler='emcee')

Things to keep in mind:

* **Run it under** ``if __name__ == '__main__':`` – the fits run in a ``multiprocessing`` pool of
  ``Ncores`` processes (default: number of CPUs − 2, or − 1 for ``Halpha`` and ``OIII``).
* **Lower the bounds of the amplitudes** (here 10\ :sup:`-6`): single spaxels are much fainter
  than the integrated spectrum, and a ``loguniform`` prior cannot reach below its lower bound.
* **Test the priors first** on the collapsed spectrum or on one spaxel (see
  `Inspecting and refitting single spaxels`_).
* emcee runs 10 000 steps per spaxel for the built-in classes. ``sampler='leastsq'`` is much
  faster for a first look.
* ``Spaxel.Halpha_OIII`` also has ``Spaxel_fitting_batch(..., chunk_size=500)``, which saves
  every chunk separately (so a crash does not lose everything), and ``merge_spaxel_batches``.

Custom models
~~~~~~~~~~~~~

``Spaxel.general`` fits any model, exactly as ``Fitting.fitting_general`` does for one spectrum
(see :ref:`Fitting`). Use the same model and labels as for the integrated spectrum, with priors
adjusted for single spaxels (smaller initial amplitudes and lower bounds):

.. code-block:: python

    spaxel_fce = model_full(Cube.z)        # the LSF-convolved model from the Fitting page

    priors = {'z': [Cube.z, 'normal_hat', Cube.z, 300/3e5*(1+Cube.z),
                    Cube.z-1000/3e5*(1+Cube.z), Cube.z+1000/3e5*(1+Cube.z)]}
    priors['cont'] = [0.001, 'loguniform', -5, 1]
    priors['cont_grad'] = [0.1, 'normal', 0, 0.2]
    priors['Nar_fwhm'] = [300, 'uniform', 120, 600]
    priors['Hal_peak'] = [0.3, 'loguniform', -5, 1]
    # ... one entry for each name in spaxel_fce.labels

    if __name__ == '__main__':
        spx = IFU.Spaxel.general()
        spx.Spaxel_fitting(Cube, spaxel_fce.Full_optical, spaxel_fce.labels, priors,
                           emfit.logprior_general_scipy, add='', Ncores=QubeSpec_setup['ncpu'])

``fitted_model``, ``labels``, ``priors`` and ``logprior`` are positional here. Other options:
``N`` (emcee steps, default 10 000), ``nwalkers``, ``sampler``, ``use`` (indices of the wavelength
pixels to fit), ``add_save`` (extra string for the output file only) and ``debug=True`` (fit in
the main process, without multiprocessing; useful for debugging and for BlackJax, which then
compiles the model only once). A ``general_model`` works the same way: pass ``gm.model`` and
``gm.labels``.

The raw results file
~~~~~~~~~~~~~~~~~~~~

The output is a pickled list with one row per spaxel:

* ``[i, j, Fit]`` for single models, or ``[i, j, Fit_simple, Fit_complex]`` for ``outflow_both``
  and ``BLR_both``; ``i`` is the row (y), ``j`` the column (x).
* ``Fit`` is a ``Fitting`` object with ``props``, ``chains``, ``BIC``, ``yeval`` etc. Its
  ``fitted_model`` is set to 0 to keep the file small and picklable.
* A failed fit is stored as the dictionary ``{'Failed fit': 0}``.

.. code-block:: python

    import pickle
    with open(Cube.savepath+Cube.ID+'_'+Cube.band+'_spaxel_fit_raw_Halpha_OIII.txt', 'rb') as fp:
        results = pickle.load(fp)
    print(len(results), 'spaxels')


3. Making maps
--------------

The map makers go through the raw results, choose the model in each spaxel, compute fluxes, S/N
and kinematics from the chains and save everything in one FITS file. The built-in makers also
plot the maps (``Diagnostics/<kind>_maps.pdf``) and the fit of every spaxel
(``<ID>_Spaxel_<kind>_fit_detection_only<add>.pdf``).

Built-in models
~~~~~~~~~~~~~~~

.. code-block:: python

    IFU.Maps.Map_creation_Halpha_OIII(Cube, SNR_cut=4, dbic=10, add='',
                                      fwhmrange=[300, 600], velrange=[-100, 200])

``Map_creation_Halpha``, ``Map_creation_OIII`` and ``Map_creation_Halpha_OIII`` read the matching
raw file and take:

* ``SNR_cut`` – S/N above which a line counts as detected (default 3). Below it, the flux layer is
  NaN but the S/N and the errors are kept (useful for upper limits); kinematics are only computed
  for detected lines.
* ``dbic`` – for ``outflow_both``/``BLR_both``: the complex model is used where
  BIC(simple) − BIC(complex) > ``dbic`` (default 10; 12 for [OIII]).
* ``add`` – as in the previous steps.
* ``fwhmrange``, ``velrange``, ``flux_max`` – colour ranges of the diagnostic plots only.

Output: ``<ID>_Halpha_OIII_fits_maps<add>.fits`` (``_Halpha_fits_maps``, ``_OIII_fits_maps``).

.. list-table:: Extensions of ``*_Halpha_OIII_fits_maps.fits``
   :header-rows: 1
   :widths: 35 65

   * - Extension
     - Content
   * - ``PRIMARY``
     - Cube header (WCS) and ``ERRLAYOUT``
   * - ``flux``, ``error``, ``yeval``, ``residuals``
     - Data, error, best-fit model and residual cubes ``[wave, y, x]``
   * - ``yeval_nar``, ``yeval_bro``
     - Model cubes of the narrow and of the outflow/broad components
   * - ``Hal``, ``NII``, ``Hbeta``, ``OIII``, ``OIII_nar``, ``OIII_out``
     - Line maps, 4 layers: ``[S/N, flux, flux error −, flux error +]`` (erg/s/cm²)
   * - ``Hal_w80``, ``Hal_v10``, ``Hal_v50``, ``Hal_v90``, ``Hal_vel``, and the same for ``OIII``
     - Non-parametric kinematics (km/s): W80, v10, v50, v90 and peak velocity of the total line
       profile; 3 layers
   * - ``narrow_vel``, ``narrow_fwhm``
     - Velocity of the narrow component relative to ``Cube.z`` and its FWHM (km/s); 3 layers
   * - ``outflow_vel``, ``outflow_fwhm``
     - Velocity offset and FWHM of the outflow component (km/s); 3 layers

The ``Map_creation_Halpha`` file has ``Hal*`` and ``NII``; the ``Map_creation_OIII`` file has the
``OIII*`` extensions.

``Map_creation_Halpha_OIII_SNR`` writes the same extensions to
``<ID>_Halpha_OIII_fits_maps_snr<add>.fits`` but chooses the model by S/N instead of BIC.

Custom models
~~~~~~~~~~~~~

``Map_creation_general`` needs to be told which lines to measure, with an ``info`` dictionary:

.. code-block:: python

    Hal_kins  = {'fwhms': ['Nar_fwhm'], 'vels': [], 'peaks': ['Hal_peak']}
    OIII_kins = {'fwhms': ['Nar_fwhm'], 'vels': [], 'peaks': ['OIII_peak']}

    info = {'Hal':   {'wv': 6563,     'fwhm': 'Nar_fwhm', 'kin': Hal_kins}}
    info['NII']    = {'wv': 6583,     'fwhm': 'Nar_fwhm'}
    info['OIII']   = {'wv': 5008,     'fwhm': 'Nar_fwhm', 'kin': OIII_kins}
    info['Hbeta']  = {'wv': 4861,     'fwhm': 'Nar_fwhm'}
    info['Hgamma'] = {'wv': 4341.647, 'fwhm': 'Nar_fwhm'}   # needs Hgamma_peak in the model
    info['OII']    = {'wv': 3727.1,   'fwhm': 'Nar_fwhm'}   # needs OII_peak
    info['params'] = ['OII_rat']

    fmaps = IFU.Maps.Map_creation_general(Cube, info, SNR_cut=4., add='')

Each key is a line; **its amplitude parameter must be called** ``<key>_peak`` (e.g. ``'Hal'`` →
``Hal_peak``). Each entry has:

* ``'wv'`` – rest wavelength (Å);
* ``'fwhm'`` – name of the FWHM parameter of the line;
* ``'lsf'`` (optional) – LSF FWHM in km/s, added in quadrature when integrating the flux (use it
  if the LSF was added inside the model, so that the fluxes are right);
* ``'kin'`` (optional) – the components making up the line profile (``'peaks'``, ``'fwhms'``,
  ``'vels'``) for W80, v10, v90 and peak velocity, e.g.
  ``{'fwhms': ['Nar_fwhm', 'outflow_fwhm'], 'vels': ['outflow_vel'], 'peaks': ['OIII_peak', 'OIII_out_peak']}``.

``info['params']`` lists parameters to map directly from the chains.

``Map_creation_general`` does no model selection (one fit per spaxel) and makes no plots; it takes
``SNR_cut``, ``add`` and ``use`` (``brokenaxes_xlims`` is accepted but currently unused).

.. list-table:: Extensions of ``*_general_fits_maps.fits``
   :header-rows: 1
   :widths: 30 70

   * - Extension
     - Content
   * - ``flux``, ``error``, ``yeval``, ``residuals``
     - Data, error, model and residual cubes
   * - ``<line>``
     - 6 layers: ``[S/N, flux, error −, error +, flux / error −, standard deviation]``. Flux is NaN
       below ``SNR_cut``; the errors are always filled.
   * - ``<line>_peakvel``, ``<line>_W80``, ``<line>_v10``, ``<line>_v90``
     - Kinematics (lines with ``'kin'``), 3 layers
   * - ``<param>``
     - Each parameter in ``info['params']``, 3 layers
   * - ``chi2``, ``BIC``
     - Fit statistics per spaxel

Layer layout of the kinematic and parameter maps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All 3-layer maps are ``[median, median − p16, p84 − median]`` (both errors positive), and the
primary header has ``ERRLAYOUT = 'med,med-p16,p84-med'``. Files made before this keyword was
introduced used other layouts (see :ref:`how_it_works`); check for it before reading old files:

.. code-block:: python

    from astropy.io import fits

    with fits.open(Cube.savepath+Cube.ID+'_Halpha_OIII_fits_maps.fits') as hdu:
        new_layout = hdu[0].header.get('ERRLAYOUT') == IFU.sp.ERRLAYOUT
        oiii = hdu['OIII'].data          # [S/N, flux, err-, err+]
        w80 = hdu['OIII_w80'].data       # [median, err-, err+]
        header = hdu['PRIMARY'].header

    snr, flux = oiii[0], oiii[1]
    plt.imshow(flux, origin='lower')


Viewing the maps and fits
-------------------------

``QubeSpec.Visualizations.Visualize`` shows three maps side by side, and the spectrum and model of
the spaxel you click in the left-hand map:

.. code-block:: python

    import QubeSpec.Visualizations as viz

    Viz = viz.Visualize(Cube.savepath+Cube.ID+'_Halpha_OIII_fits_maps.fits',
                        ['OIII', 'Hal', 'OIII_vel'], indc=[1, 1, 0])
    Viz.showme(xlims=(3.7, 4.0))

* The second argument is a list of exactly three extension names (any from the tables above, e.g.
  ``['Hal', 'OIII', 'OIII_w80']`` or, for general maps, ``['Hal', 'OIII', 'OIII_W80']``).
* ``indc`` – which layer of each extension to show (1 = flux for line maps, 0 = median for
  kinematic maps). The third map uses a diverging colour map.
* ``showme(xlims=...)`` – the wavelength range of the spectrum panel, in microns (required);
  a slider changes it interactively.

Run it in a window that supports interactive matplotlib (e.g. ``%matplotlib qt`` in Jupyter).

This replaces the old ``emplot.OIII_map_plotting`` / ``Plot_results_Halpha_OIII`` functions,
which now raise an error.


Inspecting and refitting single spaxels
---------------------------------------

Look at one spaxel
~~~~~~~~~~~~~~~~~~

.. code-block:: python

    import pickle
    import QubeSpec.Plotting as emplot
    from brokenaxes import brokenaxes

    with open(Cube.savepath+Cube.ID+'_'+Cube.band+'_spaxel_fit_raw_Halpha_OIII.txt', 'rb') as fp:
        results = pickle.load(fp)

    x, y = 60, 41
    row = next(r for r in results if r[0] == y and r[1] == x)
    i, j, Fits_sig, Fits_out = row

    Fits = Fits_out if (Fits_sig.BIC - Fits_out.BIC) > 10 else Fits_sig   # same rule as the maps
    print(IFU.sp.flux_calc_mcmc(Fits, 'OIIIt', Cube.flux_norm))
    Fits.corner()

    baxes = brokenaxes(xlims=((4800, 5050), (6400, 6800)), hspace=.01)
    emplot.plotting_Halpha_OIII(Fits, baxes)

Try new priors on one spaxel by fitting its unwrapped spectrum directly:

.. code-block:: python

    with open(Cube.savepath+Cube.ID+'_'+Cube.band+'_Unwrapped_cube.txt', 'rb') as fp:
        unwrapped = pickle.load(fp)
    i, j, flux, error, wave, z = next(r for r in unwrapped if r[0] == y and r[1] == x)

    test = emfit.Fitting(wave, flux, error, z, priors=priors, N=5000)
    test.fitting_Halpha_OIII('outflow')

Refit spaxels ("top-up")
~~~~~~~~~~~~~~~~~~~~~~~~

Some fits will fail or converge badly. The top-up methods refit a list of spaxels and replace
their rows in the raw file. They take the same arguments as ``Spaxel_fitting`` plus ``to_fit``, a
list of ``[x, y]`` pixel pairs (column, row – the order you read off an ``imshow`` plot). The
spectra come from the unwrapped file, so failed fits can be refitted too.

.. code-block:: python

    if __name__ == '__main__':
        spx = IFU.Spaxel.Halpha_OIII()
        spx.Spaxel_toptup(Cube, to_fit=[[60, 41], [57, 41]], models='outflow_both',
                          priors=priors)

        spx = IFU.Spaxel.general()
        spx.Spaxel_topup(Cube, to_fit=[[50, 58]], fitted_model=spaxel_fce.Full_optical,
                         labels=spaxel_fce.labels, priors=priors,
                         logprior=emfit.logprior_general)

The method is called ``Spaxel_toptup`` on ``Halpha``, ``OIII`` and ``Halpha_OIII``, and
``Spaxel_topup`` on ``general``. Remake the maps afterwards.


Regions from maps
-----------------

Maps are a good place to define regions for integrated spectra (e.g. where [NII] is detected).
With the ``regions`` package, draw a region in pixel coordinates, convert it to the sky with the
2D WCS of the map, and save it for DS9 (and for ``Regional_Spec``):

.. code-block:: python

    from astropy.io import fits
    from astropy.wcs import WCS
    from regions import PixCoord, CirclePixelRegion

    with fits.open(Cube.savepath+Cube.ID+'_Halpha_OIII_fits_maps.fits') as hdu:
        nii = hdu['NII'].data
        header = hdu['PRIMARY'].header

    wcs2d = WCS(IFU.sp.header_to_2D(header))
    region_pix = CirclePixelRegion(PixCoord(61, 50), radius=4)
    region_pix.to_sky(wcs2d).write(PATH+'COS30_IFS/Saves/NII_ds9.reg', overwrite=True)

    f, ax = plt.subplots()
    ax.imshow(nii[1], origin='lower')
    region_pix.plot(ax=ax, color='firebrick', lw=2)

    # integrated spectrum of the region
    flux, error, mask = Cube.Regional_Spec(
        manual_mask=IFU.sp.DS9_region_mask(PATH+'COS30_IFS/Saves/NII_ds9.reg', Cube.header),
        err_range=QubeSpec_setup['err_range'], boundary=QubeSpec_setup['err_boundary'])
