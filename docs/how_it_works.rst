.. _how_it_works:

How QubeSpec works
==================

This page explains how the package is put together: what each part does, the units and
conventions used everywhere, how a fit is set up and run, and what is written to disk at each
step. The tutorials show *how* to run things; this page explains *what happens* when you do.

.. contents:: On this page
   :local:
   :depth: 2


The pieces
----------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - What it does
   * - ``QubeSpec.Cube`` (``QubeSpec/QubeSpec.py``)
     - Holds one data cube. Loads it, masks bad pixels, subtracts the background, PSF-matches,
       finds the centre, extracts 1D spectra (aperture or region), fits the collapsed spectrum
       (``fitting_collapse_*``) and prepares the spaxels for fitting (``unwrap_cube``).
   * - ``QubeSpec.Fitting`` (``Fitting/fits_r.py``)
     - The ``Fitting`` class: fits one spectrum with a model and priors using emcee, BlackJax NUTS
       or least squares, and stores chains, best-fit values, chi2 and BIC.
   * - ``QubeSpec.Models``
     - The line models. ``components.py`` holds the rest wavelengths and line building blocks;
       ``general_model`` turns a dictionary of lines into a model function. The built-in models
       (``Halpha_models``, ``OIII_models``, ``Halpha_OIII_models``, ``Full_optical``) are made
       this way.
   * - ``QubeSpec.Spaxel`` (``Spaxel_fitting/Spaxel.py``)
     - Fits every spaxel of an unwrapped cube in parallel (``Halpha``, ``OIII``, ``Halpha_OIII``
       and ``general`` classes) and refits ("tops up") selected spaxels.
   * - ``QubeSpec.Maps`` (``Maps/Map_creation.py``)
     - Turns the spaxel fits into FITS maps of S/N, fluxes, velocities, FWHM and W80, choosing
       between models with the BIC where applicable.
   * - ``QubeSpec.sp`` (``Utils/Support.py``)
     - Helpers: fluxes and equivalent widths from the chains (``flux_calc_mcmc``,
       ``EW_calc_mcmc``), S/N (``SNR_calc``), non-parametric kinematics (``W80_*_calc``), masks
       from QFitsView/DS9 files, error rescaling, the NIRSpec PSF.
   * - ``QubeSpec.Plotting``
     - Plots of 1D fits (``plotting_Halpha``, ``plotting_OIII``, ``plotting_Halpha_OIII``, ...).
   * - ``QubeSpec.Visualizations``
     - Interactive viewer (``Visualize``) for map files: click a spaxel to see its fit. Import it
       explicitly: ``import QubeSpec.Visualizations as viz``.
   * - ``QubeSpec.Voronoi``
     - Voronoi binning, unwrapping of bins and maps from binned fits (needs ``vorbin``).
   * - ``QubeSpec.Background``, ``QubeSpec.Dust``, ``QubeSpec.Header_fix``
     - Background subtraction, dust-attenuation laws, WCS correction of a cube file.

A typical run goes through them in this order::

    Cube(...) → mask_JWST → background_subtraction → PSF_matching → collapse_white
              → find_center → D1_spectra_collapse → fitting_collapse_* (1D fit)
              → unwrap_cube → Spaxel.<class>().Spaxel_fitting → Maps.Map_creation_*
              → Visualizations.Visualize


Units and conventions
---------------------

These hold throughout the code:

* **Wavelengths** are observed-frame, in **microns**. Rest wavelengths you pass to helper
  functions (``wv_cent``, the ``'wv'`` entries of a map ``info`` dict, ``general_model``
  ``'wave'``) are in **Angstrom**.
* **Fluxes.** On loading, JWST cubes are converted to F\ :sub:`λ` per micron (from F\ :sub:`ν`
  for ``NIRSPEC_IFU``, from per Angstrom for ``NIRSPEC_IFU_fl``) and divided by ``norm``
  (e.g. ``1e-15``), so the spectra are of order unity, which the fits handle best
  (``Cube.flux_norm`` keeps the value). Fluxes from ``flux_calc_mcmc`` and in the maps are
  integrated over microns and multiplied back by the ``norm`` you pass (``Cube.flux_norm``), so
  for JWST cubes they are in erg/s/cm\ :sup:`2`.
* **Line widths** are **FWHM in km/s**, and **velocities** (``outflow_vel``, W80, v10, ...) are in
  km/s.
* **Redshift** is the first parameter of every built-in model and is fitted (``general_model`` puts
  ``cont``, ``cont_grad`` first unless you pass ``param_order``). Line centres are
  ``rest_wave*(1+z)/1e4`` microns; a velocity offset ``vel`` moves a line by ``vel/c``.
* **Amplitudes** (``*_peak``) are the peak flux densities of the Gaussians in the normalised
  units. Doublets with fixed ratios ([OIII]4959 = 5007/3, [NII]6548 = 6583/3) have one amplitude.
* **Masks:** True (or 1) means *excluded*, as in numpy masked arrays. Masked pixels in a spectrum
  are left out of the fit.
* **Cube indexing** is ``[wavelength, y, x]``. ``Cube.center_data`` is ``[amplitude, x, y, ...]``.
  In the unwrapped cube, raw spaxel fits and map arrays, a spaxel is ``[i, j] = [y, x]``
  (row, column); the top-up functions take ``[x, y]`` pairs.
* **Results** of a fit are ``[median, lower error, upper error]`` with both errors positive
  (``median − p16`` and ``p84 − median``).


The fitting engine
------------------

Every fit, whether of a collapsed spectrum or of one spaxel, is done by a
:class:`QubeSpec.Fitting.Fitting` object:

.. code-block:: python

    fit = IFU.emfit.Fitting(wave, flux, error, z, priors=priors, sampler='emcee', N=5000)
    fit.fitting_Halpha('outflow')        # or fitting_OIII, fitting_Halpha_OIII,
                                         # fitting_optical, fitting_general(model, labels)

**Data.** ``flux`` may be a masked array; masked and non-finite pixels are dropped. Zero or
non-finite errors are replaced by 10 000 times the median error, so those pixels carry no weight.
Each built-in method fits only a window around its lines:

.. list-table::
   :header-rows: 1

   * - Method
     - Rest-frame window (Angstrom)
   * - ``fitting_Halpha``
     - 6363 – 6763 (6163 – 6963 with ``expand_prism=True``)
   * - ``fitting_OIII``
     - 4700 – 5100 (4600 – 5600 with ``expand_prism=True``)
   * - ``fitting_Halpha_OIII``
     - 4700 – 5100 and 6394 – 6764
   * - ``fitting_optical``, ``fitting_general``
     - the whole (unmasked) spectrum

**Model.** The model is a function ``model(wave, z, p1, p2, ...)``. Its parameter names, in
order, are ``model.labels`` for built-in models, or the ``labels`` list you pass to
``fitting_general``. Each label must have a prior.

**Priors.** ``priors`` is a dictionary ``{name: [initial, type, a, b, (lo, hi)]}``. ``Fitting``
starts from a default dictionary covering all built-in parameters and replaces the entries you
give. The first element is the starting value (0 lets the code choose one from the data). The
prior types are:

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - Type
     - Entry
     - Meaning
   * - ``'normal'``
     - ``[x0, 'normal', mu, sigma]``
     - Gaussian with mean ``mu`` and width ``sigma``.
   * - ``'uniform'``
     - ``[x0, 'uniform', low, high]``
     - Flat between ``low`` and ``high``.
   * - ``'loguniform'``
     - ``[x0, 'loguniform', log_low, log_high]``
     - Flat in log10 between the two **exponents**, e.g. ``-3, 1`` = 0.001 – 10.
   * - ``'lognormal'``
     - ``[x0, 'lognormal', log_mu, log_sigma]``
     - Gaussian in log10 of the parameter.
   * - ``'normal_hat'``
     - ``[x0, 'normal_hat', mu, sigma, low, high]``
     - Gaussian truncated to ``low`` – ``high``.
   * - ``'lognormal_hat'``
     - ``[x0, 'lognormal_hat', log_mu, log_sigma, log_low, log_high]``
     - Gaussian in log10, truncated (bounds as exponents).

For the redshift (and ``zBLR``), zeros mean "centre on the source redshift": a prior written as
``[0, 'normal', 0, 0.003]`` becomes a Gaussian centred on ``z``, and the default
``[0, 'normal_hat', 0, 0, 0, 0]`` becomes a Gaussian of 200 km/s width truncated at ±1000 km/s
around ``z``.

The posterior is the Gaussian likelihood

.. math::

    \ln \mathcal{L} = -\frac{1}{2}\sum_i \frac{(f_i - m(\lambda_i;\theta))^2}{\sigma_i^2}

plus the sum of the log priors. The log prior is compiled with numba
(``QubeSpec.Fitting.priors.logprior_general``).

**Samplers** (``sampler=``):

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Sampler
     - When to use it
   * - ``'emcee'``
     - Default. Affine-invariant ensemble sampler, ``N`` steps (default 5000) with 32 (Halpha) or 64 walkers;
       the first half is discarded and the rest thinned by 15. Robust, slow for many parameters.
   * - ``'blackjax'``
     - No-U-Turn sampler with window adaptation (needs ``jax``/``blackjax``). Uses gradients, so
       it mixes much better for models with many parameters, and reports divergences, R-hat and
       effective sample sizes in ``fit.nuts_info``. Settings via ``blackjax={...}``.
   * - ``'leastsq'``
     - ``scipy.optimize.curve_fit`` within the prior bounds. Seconds per fit; the "chains" are
       1000 independent draws per parameter from N(popt, sqrt(diag(cov))) – correlations are ignored,
       and ``flat_samples``/``like_chains`` are not set. Good for quick looks and
       testing priors, not for final uncertainties.

**Outputs.** After a fit:

* ``fit.props`` – for every parameter ``[median, lower error, upper error]``, plus ``'popt'``
  (the medians, ready to pass to the model). The parameter names are ``fit.labels``.
* ``fit.chains`` – the posterior samples of each parameter; ``fit.flat_samples`` as an array.
* ``fit.chi2``, ``fit.BIC`` (= chi2 + k ln n, over the fitted window), ``fit.reduced_chi2``.
* ``fit.yeval`` – the best-fit model on the full wavelength grid ``fit.waves``.
* ``fit.fitted_model``, ``fit.labels``, ``fit.priors``.
* ``fit.wave_fitloc``, ``fit.flux_fitloc``, ``fit.error_fitloc`` – the data actually fitted.

Derived quantities (line fluxes, equivalent widths, W80, ratios) are computed from the chains, so
their uncertainties include all parameter correlations. ``flux_calc_mcmc`` uses the second half of
the chain.


Models
------

All built-in models are generated by :class:`QubeSpec.Models.general_model.general_model` from
the line blocks in ``QubeSpec/Models/components.py`` (rest wavelengths in vacuum, Angstrom).
A model is described as a dictionary of lines; each line has a rest wavelength, a redshift
parameter, a FWHM parameter and optionally a velocity offset, a fixed or free amplitude ratio to
another line, or a shared amplitude. Lines that name the same parameter share it, which is how
kinematics are tied (e.g. all narrow lines share ``Nar_fwhm``). The continuum is a power law
(``cont``, ``cont_grad``) pivoting at the first line, a straight line, or nothing.

Each generated model function has:

* ``model.labels`` – its parameter names in order;
* ``model.jax`` – the same model written with ``jax.numpy`` (used by ``sampler='blackjax'``);
* ``model.generator`` – the ``general_model`` behind it (gives the individual line profiles).

You can build your own models the same way (see :ref:`Fitting`) or pass any Python function to
``fitting_general``.


Choosing between models (BIC)
-----------------------------

Where QubeSpec decides between a simpler and a more complex model it uses the Bayesian
Information Criterion, BIC = chi2 + k ln n:

* ``Cube.fitting_collapse_*`` with a model choice (e.g. ``models='Outflow'``) fits both models
  and keeps the complex one if BIC\ :sub:`complex` − BIC\ :sub:`simple` < −2. The difference is
  stored in ``Cube.dBIC``.
* ``Map_creation_Halpha``, ``Map_creation_OIII`` and ``Map_creation_Halpha_OIII`` pick, for
  every spaxel fitted with two models (``outflow_both``, ``BLR_both``), the complex model if
  BIC\ :sub:`simple` − BIC\ :sub:`complex` > ``dbic`` (default 10 or 12).
* ``Map_creation_general`` does no model selection: it maps the one model you fitted.


The spaxel pipeline and its files
---------------------------------

Spaxel fitting is split into steps that communicate through files in ``Cube.savepath``, so each
step can be re-run on its own. ``<ID>`` and ``<band>`` are the ``ID`` and ``Band`` given to
``Cube``, and ``<add>`` is the optional ``add`` string of each function.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Step
     - Function
     - File written
   * - Unwrap
     - ``Cube.unwrap_cube``
     - ``<ID>_<band>_Unwrapped_cube<add>.txt`` – list of ``[i, j, flux, error, wave, z]``
   * - Fit
     - ``Spaxel.Halpha_OIII().Spaxel_fitting`` (etc.)
     - ``<ID>_<band>_spaxel_fit_raw_<kind><add>.txt`` with ``<kind>`` = ``Halpha``, ``OIII``,
       ``Halpha_OIII`` or ``general`` – list of ``[i, j, Fitting]`` or
       ``[i, j, Fitting_simple, Fitting_complex]``
   * - Refit
     - ``Spaxel_toptup`` / ``Spaxel_topup``
     - replaces rows of the raw file (``Spaxel_topup`` with ``add_save`` writes
       ``..._spaxel_fit_raw_general<add><add_save>.txt`` instead)
   * - Maps
     - ``Maps.Map_creation_*``
     - ``<ID>_Halpha_OIII_fits_maps<add>.fits`` (and ``_Halpha_``, ``_OIII_``, ``_general_``
       variants); the built-in makers also write ``Diagnostics/<kind>_maps.pdf`` and
       ``<ID>_Spaxel_<kind>_fit_detection_only<add>.pdf`` (the fit of every spaxel)

All the ``.txt`` files are Python pickles. Failed spaxel fits are stored as a dictionary
(``{'Failed fit': 0}``) in place of the ``Fitting`` object and are skipped by the map makers.


Compatibility
-------------

* **Map error layout.** Kinematic and parameter map layers are
  ``[median, median − p16, p84 − median]``, and new map files have the header keyword
  ``ERRLAYOUT = 'med,med-p16,p84-med'``. Map files made before December 2026 do not have the
  keyword and use older layouts: ``narrow_*``/``outflow_*`` were ``[p16, |p50 − p16|, |p84 − p16|]``,
  the W80/velocity maps had a negative lower error, and the ``Map_creation_general`` parameter
  maps were ``[p16, p50, p84]``. See :ref:`spaxel_fitting` for the layer tables.
* **Saved fits.** ``Fitting.save``/``load`` and ``Cube.save``/``load`` pickle the objects; fits
  saved with older versions still load, and the built-in models keep their names and parameters.
