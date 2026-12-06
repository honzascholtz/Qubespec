QubeSpec
========

QubeSpec is a Python package for fitting emission lines in astronomical spectra and, above all,
for analysing integral-field spectroscopy (IFS) cubes from JWST/NIRSpec, JWST/MIRI, VLT/KMOS,
VLT/SINFONI and VLT/FLAMES-ARGUS. It ships with ready-made models for Halpha, [NII], [SII],
[OIII] and Hbeta in star-forming galaxies, galaxies with outflows, type-1 AGN and quasars, and it
can fit any model you write yourself.

Authors: Jan Scholtz, Francesco D'Eugenio and Ignas Juodžbalis.


What QubeSpec does
------------------

QubeSpec takes you from a reduced data cube to science-ready emission-line maps:

.. code-block:: text

    data cube ──► Cube ──────────► Fitting ─────────► Spaxel ──────────► Maps ─────────► Visualize
                  load, mask,      fit a 1D           fit every          fluxes,         inspect maps
                  background,      spectrum           spaxel in          velocities,     and the fit
                  PSF-match,       (emcee, NUTS,      parallel           W80 ... as      of each spaxel
                  extract 1D       least squares)                        FITS maps

* **Prepare a cube** (:ref:`Starting-with-QubeSpec`): mask bad pixels, subtract the background,
  PSF-match all channels, find the centre and extract 1D spectra from apertures or regions, with
  errors rescaled to the measured noise.
* **Fit 1D spectra** (:ref:`Fitting`): built-in Halpha, [OIII]+Hbeta, Halpha+[OIII] and full
  optical models with narrow, outflow and broad-line (BLR) variants, or any model of your own.
  Three samplers: ``emcee`` (default), BlackJax NUTS and ``scipy`` least squares.
* **Fit every spaxel** (:ref:`spaxel_fitting`) with the same models in parallel, and turn the
  fits into flux, velocity, FWHM and W80 maps saved as FITS files.
* **Inspect the results** interactively with ``QubeSpec.Visualizations``.

Every fitted quantity comes from the posterior samples (chains), so fluxes, ratios and kinematics
all carry proper uncertainties.


Installation
------------

QubeSpec is `developed on GitHub <https://github.com/honzascholtz/Qubespec>`_. Clone the
repository, then install it into a fresh environment:

.. code-block:: bash

    git clone https://github.com/honzascholtz/Qubespec.git
    conda create -n qubespec python=3.10
    conda activate qubespec
    pip install ./Qubespec

and check that it imports:

.. code-block:: python

    import QubeSpec as IFU

Optional extras:

* **BlackJax NUTS sampler** (``sampler='blackjax'``): ``pip install -r requirements_jax.txt``
  (installs ``jax`` and ``blackjax``).
* **Voronoi binning**: ``pip install vorbin``.
* **DS9 regions** (``DS9_region_mask``, regions from maps): ``pip install regions``.
* **YAML setup files** (used in the tutorials): ``pip install pyyaml``.


Where to start
--------------

* New to QubeSpec? Read :ref:`how_it_works` first: it explains the pieces, the units and
  conventions, and what each step writes to disk.
* Then follow the tutorials in order: :ref:`Starting-with-QubeSpec`, :ref:`Fitting` and
  :ref:`spaxel_fitting`.
* :ref:`galaxy_walkthrough` puts it all together for one galaxy (COS-30 at z = 6.85, NIRSpec
  G395H), from the raw cube to maps and region files.
* Something not working? See :ref:`troubleshooting`.
* Looking for a specific function? See the :ref:`api`.

Example notebooks are in the
`Tutorial folder <https://github.com/honzascholtz/Qubespec/tree/main/Tutorial>`_ (including the ``Torun_school`` series) of the
repository.


.. toctree::
    :maxdepth: 2
    :caption: User guide
    :hidden:

    how_it_works
    QubeSpec_tutorial
    Fitting
    Spaxel_fitting
    galaxy_walkthrough
    troubleshooting

.. toctree::
    :maxdepth: 2
    :caption: Reference
    :hidden:

    api
