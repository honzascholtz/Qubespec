.. _api:

API reference
=============

The main classes and functions, with their docstrings. ``import QubeSpec as IFU`` exposes
``IFU.Cube``, ``IFU.Shortcut`` and the sub-modules ``IFU.sp`` (``QubeSpec.Utils``),
``IFU.Spaxel``, ``IFU.Maps``, ``IFU.emfit`` and ``IFU.emplot``.

.. contents::
   :local:
   :depth: 1


Cube
----

.. autofunction:: QubeSpec.Shortcut

.. autoclass:: QubeSpec.Cube
   :members: mask_JWST, stack_sky, background_subtraction, PSF_matching, collapse_white,
             find_center, D1_spectra_collapse, Regional_Spec, astrometry_correction,
             unwrap_cube, fitting_collapse_Halpha, fitting_collapse_OIII,
             fitting_collapse_Halpha_OIII, fitting_collapse_optical, fitting_collapse_general,
             pixel_scale, psf_matching_sigma, save, load, copy


Fitting
-------

.. autoclass:: QubeSpec.Fitting.Fitting
   :members: fitting_Halpha, fitting_OIII, fitting_Halpha_OIII, fitting_optical,
             fitting_general, corner, plot_fit, summary, export_results, save, load

.. autofunction:: QubeSpec.Fitting.logprior_general

.. autofunction:: QubeSpec.Fitting.logprior_general_scipy


Models
------

.. autoclass:: QubeSpec.Models.general_model.general_model
   :members: model, evaluate, as_function


Spaxel fitting
--------------

.. autoclass:: QubeSpec.Spaxel_fitting.Spaxel.Halpha_OIII
   :members: Spaxel_fitting, Spaxel_toptup, Spaxel_fitting_batch, merge_spaxel_batches

.. autoclass:: QubeSpec.Spaxel_fitting.Spaxel.Halpha
   :members: Spaxel_fitting, Spaxel_toptup

.. autoclass:: QubeSpec.Spaxel_fitting.Spaxel.OIII
   :members: Spaxel_fitting, Spaxel_toptup

.. autoclass:: QubeSpec.Spaxel_fitting.Spaxel.general
   :members: Spaxel_fitting, Spaxel_topup


Maps
----

.. autofunction:: QubeSpec.Maps.Map_creation_Halpha_OIII

.. autofunction:: QubeSpec.Maps.Map_creation_Halpha

.. autofunction:: QubeSpec.Maps.Map_creation_OIII

.. autofunction:: QubeSpec.Maps.Map_creation_general


Voronoi binning
---------------

.. autofunction:: QubeSpec.Voronoi.Voronoi_binning

.. autofunction:: QubeSpec.Voronoi.unwrap_voronoi


Utilities (``IFU.sp``)
----------------------

.. autofunction:: QubeSpec.Utils.Support.flux_calc_mcmc

.. autofunction:: QubeSpec.Utils.Support.flux_calc

.. autofunction:: QubeSpec.Utils.Support.EW_calc_mcmc

.. autofunction:: QubeSpec.Utils.Support.SNR_calc

.. autofunction:: QubeSpec.Utils.Support.SNR_calc_obj

.. autofunction:: QubeSpec.Utils.Support.W80_OIII_calc

.. autofunction:: QubeSpec.Utils.Support.W80_Halpha_calc

.. autofunction:: QubeSpec.Utils.Support.W80_NII_calc

.. autofunction:: QubeSpec.Utils.Support.vel_kin_percentiles

.. autofunction:: QubeSpec.Utils.Support.median_errors

.. autofunction:: QubeSpec.Utils.Support.percentiles_to_errors

.. autodata:: QubeSpec.Utils.Support.ERRLAYOUT
   :annotation:

.. autofunction:: QubeSpec.Utils.Support.QFitsview_mask

.. autofunction:: QubeSpec.Utils.Support.DS9_region_mask

.. autofunction:: QubeSpec.Utils.Support.header_to_2D

.. autofunction:: QubeSpec.Utils.Support.NIRSpec_IFU_PSF

.. autofunction:: QubeSpec.Utils.Support.error_scaling


Visualisation
-------------

.. autoclass:: QubeSpec.Visualizations.viz.Visualize
   :members: showme
