.. _troubleshooting:

Troubleshooting
===============

.. contents::
   :local:
   :depth: 1


The fit stops with "logprior is -inf" or similar at the start
-------------------------------------------------------------

Before sampling, ``Fitting`` checks the log-prior of the starting point. It is −inf when an
initial value lies outside its prior:

* An initial value outside a ``uniform`` range, e.g. ``[1000, 'uniform', 100, 900]``.
* A ``loguniform`` prior whose initial value is outside 10\ :sup:`low` – 10\ :sup:`high`;
  remember the bounds are log10 exponents, so ``[0.5, 'loguniform', -3, 1]`` is fine but
  ``[50, 'loguniform', -3, 1]`` is not.
* A ``z`` prior that does not contain the redshift given to ``Fitting``.
* A parameter in ``labels`` without an entry in ``priors`` (you get a ``KeyError`` instead).

Use 0 as the initial value to let QubeSpec choose one, and print ``fit.priors`` to see what is used.


Parameters pile up at a prior bound
-----------------------------------

Look at the corner plot (``fit.corner()``). A posterior that runs into a bound means:

* the bound is too tight – e.g. ``Nar_fwhm`` stuck at the upper bound means the lines are broader
  (perhaps an outflow or the LSF); or
* the component is not needed – an amplitude stuck at the lower ``loguniform`` bound means the
  line is not detected. That is fine: the flux is then an upper limit. For spaxels, lower the
  bound (e.g. 10\ :sup:`-6`) so that the posterior is not truncated.

Outflow and broad-line components can swap with the narrow one when their priors overlap; keep
``outflow_fwhm`` and ``BLR_fwhm`` ranges above the narrow range.


Spaxel fits fail or look wrong
------------------------------

* Failed fits are stored as ``{'Failed fit': 0}`` and the error is printed in the log. Test the
  priors on one spaxel first (:ref:`spaxel_fitting`, *Inspecting and refitting single spaxels*).
* Refit individual spaxels with ``Spaxel_toptup`` / ``Spaxel_topup`` and ``to_fit=[[x, y], ...]``
  (column, row), then remake the maps.
* The spaxel ``models=`` must be one of ``'Single'``, ``'BLR'``, ``'BLR_simple'``,
  ``'outflow_both'``, ``'BLR_both'``.


Multiprocessing errors or the fits never start
----------------------------------------------

The spaxel fits use ``multiprocessing``. In a script, put them under
``if __name__ == '__main__':``. If the machine runs out of memory, reduce ``Ncores``: each process
holds its own copy of the data and of the fits. ``debug=True`` in ``Spaxel.general.Spaxel_fitting``
runs everything in one process, which also shows the full error messages.


BlackJax: divergences or high R-hat
-----------------------------------

``Fitting`` warns when NUTS reports divergent transitions or an R-hat above 1.01
(``fit.nuts_info``). Usually the posterior has a hard edge or a strong degeneracy:

* check for parameters at a prior bound (see above) and widen or reparametrise;
* increase ``num_warmup`` (e.g. 2000);
* check that the model is smooth (no ``if`` statements on parameters).

A few divergences in a fit with many parameters are often harmless; compare with an emcee run if
in doubt.


Installing jax and blackjax
---------------------------

``pip install -r requirements_jax.txt`` installs CPU versions. On Apple silicon use a native
(arm64) Python. If ``import jax`` fails after installation, check that ``jax`` and ``jaxlib``
have the same version. QubeSpec only imports them when ``sampler='blackjax'`` is used, so the rest
of the package works without them.


Map files from older versions
-----------------------------

Map files written by QubeSpec versions before the ``ERRLAYOUT`` header keyword have other layer
layouts for the kinematic and parameter maps (see :ref:`how_it_works`):

.. code-block:: python

    from astropy.io import fits
    import QubeSpec as IFU

    with fits.open('..._fits_maps.fits') as hdu:
        if hdu[0].header.get('ERRLAYOUT') != IFU.sp.ERRLAYOUT:
            print('old layout: remake the maps from the raw fits')

Remaking the maps (``Map_creation_*``) from the existing raw fit files gives the new layout
without refitting. Line flux maps (``[S/N, flux, err−, err+]``) have not changed.


Masks: which way round?
-----------------------

QubeSpec uses the numpy masked-array convention throughout: **True/1 = masked (excluded)**.
``QFitsview_mask`` and ``DS9_region_mask`` return 0/False inside the selected region, so their
output can be passed directly as ``mask_manual``, ``manual_mask`` or ``source_mask``. To fit
everything *outside* a region, invert it with ``~mask.astype(bool)``.

For KMOS and SINFONI, use ``Cube.stack_sky`` instead of ``Cube.mask_JWST``; it masks sky lines
rather than bad pixels.


The errors look too small or too large
--------------------------------------

The rescaling with ``err_range`` assumes the ranges are free of emission lines and of the
detector gap. Check the plot made with ``plot_err=1`` (``Diagnostics/1D_spectrum_error_scaling.pdf``)
and move the ranges if a line falls inside one. For G395H use two ranges and put ``boundary`` in
the gap.


A loaded fit cannot find its model
----------------------------------

``Fitting.save`` pickles the object, and the model function is stored by reference. Loading a fit
made with a model defined in a notebook needs that model (class or function of the same name)
defined before ``load``. Defining models in a module (or with ``general_model.as_function``)
avoids this.
