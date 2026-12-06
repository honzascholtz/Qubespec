.. _Starting-with-QubeSpec:

Preparing a cube
================

This page takes a reduced IFS cube and prepares it for fitting: loading, masking, background
subtraction, PSF matching, finding the centre and extracting 1D spectra with realistic errors.
The examples use the NIRSpec G395H cube of COS-30 (z = 6.85); the same steps apply to MIRI, KMOS
and SINFONI cubes with the differences noted below.

.. contents:: On this page
   :local:
   :depth: 2

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    import yaml

    import QubeSpec as IFU          # Cube, and the sub-modules IFU.sp, IFU.emfit, IFU.Maps, IFU.Spaxel
    import QubeSpec.Fitting as emfit
    import QubeSpec.Plotting as emplot


The setup dictionary
--------------------

It is convenient to keep everything that describes one cube in a single dictionary and save it
next to the products, so that later steps (and later sessions) use the same values. The keys
below are the ones read by :func:`QubeSpec.Shortcut`, which runs the whole preparation in one call.

.. code-block:: python

    PATH = '/Users/jansen/My Drive/Astro/'

    QubeSpec_setup = {
        # The object
        'z': 6.851,                        # redshift
        'ID': 'COS30_R2700',               # name used in every output file
        'instrument': 'NIRSPEC_IFU_fl',    # see the table of instrument flags below
        'save_path': PATH+'COS30_IFS/Saves/R2700/',
        'file': PATH+'COS30_IFS/Data/JWST/COS30_..._s3d.fits',
        'norm': 1e-15,                     # divide the cube by this so spectra are ~1
        # Masking
        'mask_threshold': 6,               # mask pixels whose error is > (6+1) x the median error
        'mask_channels': [],               # indices of channels to mask by hand
        # Background
        'Source_mask': PATH+'COS30_IFS/Saves/R2700/R2700_source.fits',  # QFitsView mask, optional
        'line_map_wavelength': [3.92, 3.94],  # line map used to detect the source if no mask
        # PSF matching
        'PSF_match': True,
        'PSF_match_wv': 5.2,               # reference wavelength (microns)
        # 1D extraction
        'Object_center': [61, 50],         # [x, y] in pixels
        'Aperture_extraction': 0.2,        # aperture radius in arcsec
        'err_range': [3.95, 4.05, 5.0, 5.1],  # line-free ranges used to rescale the errors
        'err_boundary': 4.1,               # where to switch between the two ranges
        # Spaxel fitting (used later)
        'Spaxel_mask': PATH+'COS30_IFS/Saves/R2700/R2700_source.fits',  # can be the source mask
        'ncpu': 8,
    }

    with open(QubeSpec_setup['save_path']+'QubeSpec_setup.yml', 'w') as fp:
        yaml.dump(QubeSpec_setup, fp, default_flow_style=False, allow_unicode=True)

    # in a later session
    with open(PATH+'COS30_IFS/Saves/R2700/QubeSpec_setup.yml') as fp:
        QubeSpec_setup = yaml.safe_load(fp)

The ``save_path`` folder must exist; QubeSpec creates a ``Diagnostics/`` sub-folder in it for the
diagnostic plots. (``IFU.Cube()`` without arguments, as used before ``load``, creates
``./Diagnostics`` in the working directory.)

The quick way: ``Shortcut``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    Cube = IFU.Shortcut(QubeSpec_setup)

``Shortcut`` runs, in order: ``Cube(...)`` → ``mask_JWST`` → ``background_subtraction`` (with the
``Source_mask`` file if given, otherwise detecting the source in ``line_map_wavelength``; skipped
if ``'BackgroundSubtraction': False``) → ``PSF_matching`` → ``collapse_white`` →
``find_center(manual=Object_center)`` → ``D1_spectra_collapse``. The rest of this page explains
each step, which is what you need when you want to change one of them.


Loading the cube
----------------

.. code-block:: python

    Cube = IFU.Cube(Full_path=QubeSpec_setup['file'],
                    z=QubeSpec_setup['z'],
                    ID=QubeSpec_setup['ID'],
                    flag=QubeSpec_setup['instrument'],
                    savepath=QubeSpec_setup['save_path'],
                    Band='NIRSPEC',
                    norm=QubeSpec_setup['norm'])

``Band`` is only used in file names for JWST (``'NIRSPEC'`` is customary); for KMOS and SINFONI it
is the grating (``'YJ'``, ``'H'``, ``'K'``, ``'HK'``; ``'Hsin'``, ``'Ksin'`` for SINFONI).
``norm`` should bring the integrated spectrum to roughly 0.5 – 10 in the normalised units.

.. list-table:: Instrument flags (``flag=``)
   :header-rows: 1
   :widths: 22 78

   * - Flag
     - Data
   * - ``'NIRSPEC_IFU'``
     - JWST pipeline cubes in MJy/sr (F\ :sub:`ν`); converted to F\ :sub:`λ`.
   * - ``'NIRSPEC_IFU_fl'``
     - Cubes already in F\ :sub:`λ` per Angstrom (e.g. the GTO pipeline); converted to per
       micron. Treated as ``'NIRSPEC_IFU'`` afterwards.
   * - ``'MIRI'``
     - JWST/MIRI MRS cubes.
   * - ``'KMOS'``, ``'Sinfoni'``
     - VLT cubes; masking with ``stack_sky`` instead of ``mask_JWST``.
   * - ``'FLAMES_ARGUS'``
     - VLT/FLAMES ARGUS cubes.

After loading, the main attributes are ``Cube.flux`` (masked array ``[wave, y, x]``),
``Cube.error_cube``, ``Cube.obs_wave`` (microns), ``Cube.header``, ``Cube.dim``
(``[ny, nx, nwave]``) and ``Cube.flux_norm``.


Masking bad pixels
------------------

JWST cubes have outliers that show up as spikes in the error extension. ``mask_JWST`` masks every
pixel whose error exceeds (``threshold`` + 1) times the median error of the cube. Channels listed
in ``spe_ma`` are flagged in ``Cube.sky_clipped_1D``, which masks them in every extracted spectrum. A threshold of about 6 works well for NIRSpec.

.. code-block:: python

    Cube.mask_JWST(0, threshold=QubeSpec_setup['mask_threshold'],
                   spe_ma=QubeSpec_setup['mask_channels'])

For KMOS and SINFONI use ``Cube.stack_sky(plot, spe_ma=...)``, which masks sky lines from a
stacked sky spectrum.


Background subtraction
----------------------

NIRSpec cubes often keep residual background in the blank field. ``background_subtraction``
(algorithm by Francesco D'Eugenio) estimates the background in each channel with
``photutils.Background2D`` (box ``box_size``, median filter ``filter_size``, sigma clipping),
masking the source and the uncovered edges, then smooths it along wavelength with a median filter
of ``wave_smooth`` channels and subtracts it.

The source has to be masked, in one of two ways:

1. **A mask from QFitsView**: select the source in QFitsView, save the selection as a FITS file
   and load it with :func:`QubeSpec.sp.QFitsview_mask`, which returns 0 on the selected spaxels.
2. **Automatic detection**: give ``wave_range=[start, end]`` (microns) around a bright line; the
   cube is collapsed over that range and the source is detected with ``sep``
   (``detection_threshold``, default 3).

.. code-block:: python

    source_mask = IFU.sp.QFitsview_mask(QubeSpec_setup['Source_mask'])
    Cube.background_subtraction(source_mask=source_mask,
                                wave_range=QubeSpec_setup['line_map_wavelength'],
                                plot=1)

``Cube.background`` holds the subtracted background, ``Cube.flux_old`` the cube before
subtraction, and ``<ID>_BKG.fits`` (extensions ``flux_bkg_sub``, ``error``, ``background``) is
written to ``save_path`` (``save=True`` by default).

.. image:: QubeSpec_tutorial_files/QubeSpec_tutorial_8_4.png


PSF matching
------------

The NIRSpec PSF grows with wavelength. To compare lines at different wavelengths spaxel by
spaxel (e.g. Halpha/Hbeta maps), ``PSF_matching`` convolves every channel bluer than ``wv_ref``
with a 2D Gaussian so that its PSF matches the PSF at ``wv_ref``:

.. math::

    \mathrm{FWHM}_{\rm kernel}(\lambda) = \sqrt{\mathrm{FWHM}^2(\lambda_{\rm ref}) - \mathrm{FWHM}^2(\lambda)}

The PSF FWHM along the two axes comes from ``psf_fce`` (default
:func:`QubeSpec.sp.NIRSpec_IFU_PSF`, from D'Eugenio et al. 2023), and the spaxel size is read from
the header (``CD2_2`` or ``CDELT2``). The kernel is rotated by ``theta`` (default
``PA_V3 − 138`` degrees). Both the flux and the error cube are convolved, the matched cube is saved
as ``*psf_matched.fits`` next to the input, and the bad-pixel mask is rebuilt.

.. code-block:: python

    Cube.PSF_matching(PSF_match=QubeSpec_setup['PSF_match'],
                      wv_ref=QubeSpec_setup['PSF_match_wv'])

To use your own PSF, pass ``psf_fce=my_psf`` where ``my_psf(wave)`` returns
``np.array([fwhm_x, fwhm_y])`` in arcsec at ``wave`` microns.


Finding the centre and extracting a spectrum
--------------------------------------------

``collapse_white`` makes a median image (``Cube.Median_stack_white``). ``find_center`` fits a 2D
Gaussian to it; for clumpy high-redshift galaxies this often fails, so give the centre yourself
with ``manual=[x, y]``. The result is ``Cube.center_data = [amplitude, x, y, ...]``.

``D1_spectra_collapse`` sums the spaxels within ``rad`` arcsec of the centre into
``Cube.D1_spectrum`` and ``Cube.D1_spectrum_er``, and saves them to
``<ID>_<band><addsave>_1Dspectrum.txt``.

.. code-block:: python

    Cube.collapse_white(1)
    Cube.find_center(1, manual=QubeSpec_setup['Object_center'])
    Cube.D1_spectra_collapse(1, rad=QubeSpec_setup['Aperture_extraction'], addsave='',
                             err_range=QubeSpec_setup['err_range'],
                             boundary=QubeSpec_setup['err_boundary'], plot_err=1)

.. image:: QubeSpec_tutorial_files/QubeSpec_tutorial_11_1.png
.. image:: QubeSpec_tutorial_files/QubeSpec_tutorial_11_4.png

Error rescaling
~~~~~~~~~~~~~~~

The NIRSpec error extension has the right shape (it tracks the noise from channel to channel)
but not the right normalisation. QubeSpec therefore propagates the error extension over the
aperture and rescales it so that, in line-free parts of the spectrum, it matches the measured
scatter (sigma-clipped standard deviation) of the spectrum:

* ``err_range=[a, b]``: one scale factor from the scatter between ``a`` and ``b`` microns.
* ``err_range=[a, b, c, d]`` with ``boundary=x``: one factor from ``a`` – ``b`` applied below
  ``x`` microns, and one from ``c`` – ``d`` applied above. For G395H, put ``boundary`` in the
  detector gap so the two detectors are scaled separately.

The ranges must be free of emission lines. Always give ``err_range``: with the default ``[0]``
the errors are scaled by the scatter of the whole spectrum, lines included. With ``plot_err=1`` the original and rescaled errors are
plotted (``Diagnostics/1D_spectrum_error_scaling.pdf``). For KMOS and SINFONI the error is the
scatter of the spectrum in the same ranges.

.. image:: QubeSpec_tutorial_files/QubeSpec_tutorial_11_2.png


Fixing the astrometry
---------------------

If the cube WCS is offset (e.g. compared with NIRCam imaging), change the reference pixel and its
coordinates:

.. code-block:: python

    Cube.header['CRVAL1'] = 150.1257544     # RA of the reference pixel (deg)
    Cube.header['CRVAL2'] = 2.2665829       # Dec
    Cube.header['CRPIX1'] = 59              # reference pixel (1-based)
    Cube.header['CRPIX2'] = 50

``Cube.astrometry_correction([ra, dec])`` does the same, using the fitted centre as the
reference pixel. To fix the cube file itself, ``QubeSpec.Header_fix.astronometry_cor(path,
[CRVAL1, CRVAL2, CRPIX1, CRPIX2])`` writes a copy named ``<name>_shifted.fits``.


Saving and loading
------------------

Preparing a cube takes a few minutes, so save the ``Cube`` and reload it later:

.. code-block:: python

    Cube.save(PATH+'COS30_IFS/Saves/R2700/R2700_QubeSpec.txt')

    Cube = IFU.Cube()
    Cube.load(PATH+'COS30_IFS/Saves/R2700/R2700_QubeSpec.txt')

``Cube.copy()`` returns an independent copy, e.g. to try different settings.


Spectra of regions
------------------

``Regional_Spec`` extracts the spectrum of any set of spaxels, with errors rescaled as above. It
returns the spectrum, its error and the 3D mask used:

.. code-block:: python

    # a circle of 0.3" around [x, y] = [55, 48]
    flux, error, mask = Cube.Regional_Spec(center=[55, 48], rad=0.3,
                                           err_range=QubeSpec_setup['err_range'],
                                           boundary=QubeSpec_setup['err_boundary'])

    # a region drawn in DS9 (needs the `regions` package) ...
    region = IFU.sp.DS9_region_mask(PATH+'COS30_IFS/Saves/main.reg', Cube.header)
    # ... or selected in QFitsView
    region = IFU.sp.QFitsview_mask(PATH+'COS30_IFS/Saves/R2700/R2700_main.fits')

    flux, error, mask = Cube.Regional_Spec(manual_mask=region,
                                           err_range=QubeSpec_setup['err_range'],
                                           boundary=QubeSpec_setup['err_boundary'])

Masks follow the usual convention: True (or 1) = excluded. Both ``DS9_region_mask`` and
``QFitsview_mask`` return masks that are False/0 inside the region.

The spectrum can be fitted directly, see :ref:`Fitting`:

.. code-block:: python

    fit = emfit.Fitting(Cube.obs_wave, np.ma.masked_invalid(flux), error, Cube.z)
    fit.fitting_Halpha_OIII('gal')


What you have now
-----------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Attribute
     - Content
   * - ``Cube.flux``, ``Cube.error_cube``
     - Background-subtracted (and PSF-matched) cube and its errors, normalised by ``norm``
   * - ``Cube.obs_wave``
     - Observed wavelength (microns)
   * - ``Cube.D1_spectrum``, ``Cube.D1_spectrum_er``
     - Aperture spectrum and rescaled error
   * - ``Cube.Median_stack_white``
     - Median (continuum) image
   * - ``Cube.center_data``
     - ``[amplitude, x, y, ...]`` of the centre
   * - ``Cube.sky_clipped``, ``Cube.sky_clipped_1D``
     - Bad-pixel mask (3D) and masked channels (1D)
   * - ``Cube.header``, ``Cube.savepath``, ``Cube.flux_norm``
     - Header, output folder, normalisation

Next: fit the collapsed spectrum (:ref:`Fitting`), or go straight to spaxel-by-spaxel fitting
(:ref:`spaxel_fitting`).

.. image:: QubeSpec_tutorial_files/QubeSpec_tutorial_15_0.png
