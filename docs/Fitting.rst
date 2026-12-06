.. _Fitting:

Fitting 1D spectra
==================

This page covers fitting a single spectrum: the collapsed spectrum of a cube, a regional
spectrum, or any 1D spectrum (e.g. NIRSpec MSA). Everything here uses the
:class:`QubeSpec.Fitting.Fitting` class; spaxel-by-spaxel fitting (:ref:`spaxel_fitting`) runs the
same class on every spaxel. How the fitting engine works (likelihood, fit windows, samplers) is
described in :ref:`how_it_works`.

.. contents:: On this page
   :local:
   :depth: 2

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt

    import QubeSpec as IFU
    import QubeSpec.Fitting as emfit
    import QubeSpec.Plotting as emplot


Quick start: fitting the collapsed spectrum of a cube
-----------------------------------------------------

Once a cube is prepared (:ref:`Starting-with-QubeSpec`), the ``Cube.fitting_collapse_*`` methods
fit ``Cube.D1_spectrum`` with the built-in models, choose between models with the BIC, plot the
result and store it on the cube:

.. code-block:: python

    Cube = IFU.Cube()
    Cube.load(PATH+'COS30_IFS/Saves/R2700/R2700_QubeSpec.txt')

    Cube.fitting_collapse_Halpha_OIII(models='Outflow_only', plot=1, sampler='emcee')  # or 'blackjax'
    plt.show()

    print(Cube.D1_fit_results)      # props of the chosen fit
    fit = Cube.D1_fit_full          # the Fitting object itself

All four methods take ``models=``, ``sampler=`` (``'emcee'``, ``'leastsq'``, ``'blackjax'``),
``N=`` (emcee steps), ``priors=`` (a priors dictionary, see below) and ``plot=``.

.. list-table:: ``models=`` options of the ``fitting_collapse_*`` methods
   :header-rows: 1
   :widths: 25 20 55

   * - Method
     - ``models=``
     - What is fitted
   * - ``fitting_collapse_Halpha``
     - ``'Single_only'``
     - Narrow Halpha + [NII] + [SII]
   * -
     - ``'Outflow_only'``
     - Narrow + outflow component
   * -
     - ``'BLR_only'``
     - Narrow + broad Halpha (``Halpha_wBLR``)
   * -
     - ``'Outflow'``
     - Fits ``Single_only`` and ``Outflow_only``, keeps the outflow fit if ΔBIC < −2
   * -
     - ``'BLR'`` (default)
     - Fits ``Single_only`` and narrow + outflow + BLR, keeps the BLR fit if ΔBIC < −2
   * - ``fitting_collapse_OIII``
     - ``'Single_only'``
     - Narrow [OIII]4959,5007 + Hbeta
   * -
     - ``'Outflow_only'``
     - Narrow + outflow in [OIII] and Hbeta (``Fe_template=`` adds FeII)
   * -
     - ``'Outflow'`` (default)
     - Both of the above, keeps the outflow fit if ΔBIC < −2
   * -
     - ``'BLR_simple'``
     - Narrow + broad Hbeta
   * -
     - ``'QSO'``, ``'QSO_simple'``
     - Broad Hbeta with / without outflow vs. simpler model, chosen with the BIC
   * - ``fitting_collapse_Halpha_OIII``
     - ``'Single_only'`` (default)
     - Narrow Halpha, [NII], [SII], [OIII], Hbeta with shared kinematics
   * -
     - ``'Outflow_only'``
     - Narrow + outflow in all lines
   * -
     - ``'BLR'``, ``'BLR_only'``
     - Narrow + outflow + broad Halpha and Hbeta
   * -
     - ``'BLR_simple'``
     - Narrow + broad Halpha and Hbeta
   * - ``fitting_collapse_optical``
     - ``'Single_only'``, ``'Outflow_only'``, ``'Outflow'``
     - Full rest-frame optical model ([OII]3727 to Halpha + [NII]; no [SII]), with the same
       meaning as above

The ``QSO_BKPL`` options are left over from older versions and are not supported by the current
``Fitting`` models.

After the fit the cube has:

* ``Cube.D1_fit_full`` – the ``Fitting`` object of the chosen model; ``Cube.D1_fit_results``,
  ``Cube.D1_fit_chain``, ``Cube.D1_fit_model`` – its ``props``, ``chains`` and model function.
* ``Cube.dBIC`` – BIC(complex) − BIC(simple) for the ``'Outflow'``/``'BLR'`` options (3 when only
  one model was fitted).
* ``Cube.SNR``, ``Cube.SNR_hal``, ``Cube.SNR_OIII``, ``Cube.SNR_hb``, ``Cube.SNR_nii``,
  ``Cube.SNR_sii`` – S/N of the lines, depending on the method.
* The fit plot in ``save_path/Diagnostics/1D_spectrum_<kind>_fit.pdf``; a corner plot is drawn but
  not saved.

The fitted redshift **replaces** ``Cube.z``, which is then used to centre the priors of later fits,
for the spaxel fits and as the zero point of the velocity maps.

.. image:: Fitting_files/Fitting_14_1.png
.. image:: Fitting_files/Fitting_14_2.png

``fitting_collapse_general(fitted_model, labels, priors, logprior)`` does the same for your own
model (see `Custom models`_).


The ``Fitting`` class
---------------------

For any other spectrum, create a ``Fitting`` object and call one of its fitting methods:

.. code-block:: python

    fit = emfit.Fitting(wave, flux, error, z, N=5000, ncpu=1, sampler='emcee', priors=priors)
    fit.fitting_Halpha_OIII(model='outflow')

* ``wave`` – observed wavelength in microns.
* ``flux``, ``error`` – spectrum and 1σ error in normalised units (divided by ``norm``). Use a
  masked array for ``flux`` to exclude pixels (``np.ma.masked_invalid(flux)``).
* ``z`` – starting redshift. The redshift prior is centred on it automatically (see below).
* ``N`` – emcee steps (the first half is discarded as burn-in, then thinned by 15);
  ``ncpu`` is accepted for compatibility but currently unused (emcee runs in one process).
* ``sampler`` – ``'emcee'`` (default), ``'leastsq'`` or ``'blackjax'``; ``blackjax`` – NUTS
  settings (see `Samplers`_).
* ``priors`` – a dictionary of priors that updates the defaults.

.. list-table:: Built-in fitting methods
   :header-rows: 1
   :widths: 30 25 45

   * - Method
     - ``model=``
     - Fit window (rest frame)
   * - ``fitting_Halpha(model)``
     - ``'gal'``, ``'outflow'``, ``'BLR_simple'``, ``'BLR'``
     - 6363 – 6763 Å (wider with ``expand_prism=True``)
   * - ``fitting_OIII(model, Fe_template=0)``
     - ``'gal'``, ``'outflow'``, ``'BLR_simple'``, ``'BLR_outflow'``
     - 4700 – 5100 Å (4600 – 5600 Å with ``expand_prism``)
   * - ``fitting_Halpha_OIII(model)``
     - ``'gal'``, ``'outflow'``, ``'BLR_simple'``, ``'BLR'``
     - 4700 – 5100 Å and 6394 – 6764 Å
   * - ``fitting_optical(model)``
     - ``'gal'``, ``'outflow'``
     - whole spectrum
   * - ``fitting_general(fitted_model, labels, logprior=None)``
     - your model
     - whole spectrum

Model parameters
~~~~~~~~~~~~~~~~

Every model has a ``.labels`` attribute listing its parameters in order; the redshift ``z`` is
first in all built-in models. These are also the names used in ``priors``, ``props`` and ``chains``.

.. list-table:: Parameters of the built-in models
   :header-rows: 1
   :widths: 30 70

   * - Model (``fitted_model``)
     - ``labels``
   * - Halpha ``'gal'`` (``Halpha``)
     - z, cont, cont_grad, Hal_peak, NII_peak, Nar_fwhm, SIIr_peak, SIIb_peak
   * - Halpha ``'outflow'``
     - … + Hal_out_peak, NII_out_peak, outflow_fwhm, outflow_vel
   * - Halpha ``'BLR_simple'`` (``Halpha_wBLR``)
     - z, cont, cont_grad, Hal_peak, BLR_Hal_peak, NII_peak, Nar_fwhm, BLR_fwhm, zBLR, SIIr_peak,
       SIIb_peak
   * - Halpha ``'BLR'`` (``Halpha_BLR_outflow``)
     - ``BLR_simple`` + Hal_out_peak, NII_out_peak, outflow_fwhm, outflow_vel
   * - [OIII] ``'gal'`` (``OIII_gal``)
     - z, cont, cont_grad, OIII_peak, Nar_fwhm, Hbeta_peak
   * - [OIII] ``'outflow'``
     - z, cont, cont_grad, OIII_peak, OIII_out_peak, Nar_fwhm, outflow_fwhm, outflow_vel,
       Hbeta_peak, Hbeta_out_peak
   * - [OIII] ``'BLR_simple'``
     - ``'gal'`` + zBLR, BLR_Hbeta_peak, BLR_fwhm
   * - [OIII] ``'BLR_outflow'``
     - ``'outflow'`` + zBLR, BLR_Hbeta_peak, BLR_fwhm
   * - Halpha+[OIII] ``'gal'``
     - z, cont, cont_grad, Hal_peak, NII_peak, Nar_fwhm, SIIr_peak, SIIb_peak, OIII_peak,
       Hbeta_peak
   * - Halpha+[OIII] ``'outflow'``
     - z, cont, cont_grad, Hal_peak, NII_peak, OIII_peak, Hbeta_peak, SIIr_peak, SIIb_peak,
       Nar_fwhm, outflow_fwhm, outflow_vel, Hal_out_peak, NII_out_peak, OIII_out_peak,
       Hbeta_out_peak
   * - Halpha+[OIII] ``'BLR_simple'``
     - z, cont, cont_grad, Hal_peak, NII_peak, OIII_peak, Hbeta_peak, SIIr_peak, SIIb_peak,
       Nar_fwhm, BLR_fwhm, zBLR, BLR_Hal_peak, BLR_Hbeta_peak
   * - Halpha+[OIII] ``'BLR'``
     - ``'outflow'`` + BLR_fwhm, zBLR, BLR_Hal_peak, BLR_Hbeta_peak

To print them yourself:

.. code-block:: python

    from QubeSpec.Models import Halpha_OIII_models as HO
    print(HO.Halpha_OIII_outflow.labels)

Parameter meaning: ``*_peak`` are peak flux densities (normalised units); ``Nar_fwhm``,
``outflow_fwhm``, ``BLR_fwhm`` are FWHMs in km/s; ``outflow_vel`` is the velocity offset of the
outflow from the narrow component in km/s; ``zBLR`` is the redshift of the broad line;
``cont`` and ``cont_grad`` are the normalisation and slope of a power-law continuum. Doublet ratios
are fixed ([OIII] and [NII] 1:3); the [SII] lines are free.


Priors
------

Priors are a dictionary with one entry per parameter:

.. code-block:: python

    priors = {}
    priors['name'] = [initial_value, 'type', par1, par2, ...]

An initial value of 0 lets QubeSpec choose one (e.g. from the peak of the spectrum for ``*_peak``
parameters). Only the parameters you want to change need to be given; the others keep the
defaults below.

.. list-table:: Prior types
   :header-rows: 1
   :widths: 20 30 50

   * - Type
     - Parameters
     - Meaning
   * - ``'uniform'``
     - low, high
     - Flat between low and high
   * - ``'loguniform'``
     - log10(low), log10(high)
     - Flat in log10 of the parameter: ``[0, 'loguniform', -3, 1]`` is 10\ :sup:`-3` – 10
   * - ``'normal'``
     - mean, sigma
     - Gaussian
   * - ``'lognormal'``
     - mean, sigma (in log10)
     - Gaussian in log10 of the parameter
   * - ``'normal_hat'``
     - mean, sigma, low, high
     - Gaussian truncated to [low, high]
   * - ``'lognormal_hat'``
     - mean, sigma, low, high (in log10)
     - Truncated Gaussian in log10

Default priors (``Fitting.__init__``):

.. code-block:: python

    'cont':          [0, 'loguniform', -4, 1]
    'cont_grad':     [0, 'normal', 0, 0.3]
    '*_peak':        [0, 'loguniform', -3, 1]     # all line amplitudes
    'Nar_fwhm':      [300, 'uniform', 100, 900]
    'outflow_fwhm':  [600, 'uniform', 300, 1500]
    'outflow_vel':   [-50, 'normal', 0, 300]
    'BLR_fwhm':      [4000, 'uniform', 2000, 9000]
    'zBLR':          [0, 'normal', 0, 0.003]
    'Fe_fwhm':       [3000, 'uniform', 2000, 6000]

**The redshift prior.** If the mean of the ``z`` prior is 0 (the default), it is centred on the
``z`` given to ``Fitting``: for ``'normal_hat'`` the default is a Gaussian of width 200 km/s,
truncated at ±1000 km/s; for ``'normal'`` the given width is kept. The same applies to ``zBLR``.
To set it yourself:

.. code-block:: python

    z = 6.851
    dvstd, dvmax = 200/3e5*(1+z), 1000/3e5*(1+z)
    priors = {'z': [z, 'normal_hat', z, dvstd, z-dvmax, z+dvmax]}

Priors that are much wider than needed (e.g. allowing a narrow FWHM of 1000 km/s) are the most
common cause of bad fits; see :ref:`troubleshooting`.


Samplers
--------

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - ``sampler=``
     - How it works
     - When to use
   * - ``'emcee'`` (default)
     - Affine-invariant ensemble sampler; ``N`` steps, 32 (Halpha) or 64 walkers, first half
       discarded, thinned by 15.
     - The safe default; works with every model, FeII templates and custom ``logprior``.
   * - ``'leastsq'``
     - ``scipy.optimize.curve_fit`` within the prior bounds; "chains" are 1000 independent
       draws per parameter from the diagonal of the covariance (correlations ignored).
     - Fast first look, or spaxel maps where speed matters more than exact errors.
   * - ``'blackjax'``
     - No-U-Turn Sampler (NUTS) using gradients of the JAX version of the model.
     - Many parameters, degenerate posteriors; gives convergence diagnostics.

Sampling with BlackJax (NUTS)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    fit = emfit.Fitting(wave, flux, error, z, sampler='blackjax',
                        blackjax={'num_warmup': 1000, 'num_samples': 1000, 'num_chains': 4})
    fit.fitting_Halpha_OIII('outflow')
    print(fit.nuts_info['num_divergent'], fit.nuts_info['rhat'])

The posterior is the same as with emcee (same likelihood and priors), and the results land in the
same attributes (``chains``, ``props``, ``like_chains``, ``flat_samples``), so plotting, flux
calculations, maps, ``save``/``load`` and spaxel fitting work unchanged. ``fit.nuts_info`` holds
the diagnostics: number of divergences, effective sample size (``'ess'``) and R-hat (``'rhat'``)
per parameter, acceptance rate, step size and run time. ``Fitting`` warns if there are
divergences or any R-hat is above 1.01.

Settings (``blackjax=`` dict; defaults in ``Fitting.BLACKJAX_DEFAULTS``):

* ``num_warmup`` – adaptation steps per chain (step size and mass matrix), default 1000
* ``num_samples`` – draws kept per chain, default 1000 (no thinning)
* ``num_chains`` – independent chains, default 4 (needed for R-hat); they run one after another
* ``seed`` – random seed, default 0
* ``init_jitter`` – spread of the starting points around the initial guess, default 0.1

``Cube.fitting_collapse_*`` and the ``Spaxel`` classes only pass ``sampler=``; to change the
settings for those, change the class defaults before fitting, e.g.
``emfit.Fitting.BLACKJAX_DEFAULTS['num_samples'] = 2000``. For spaxel fits, set it at module level
(outside the ``if __name__ == '__main__':`` block) so that the worker processes see it, or use
``Spaxel.general`` with ``debug=True``.

Notes and limitations:

* Needs ``jax`` and ``blackjax`` (``pip install -r requirements_jax.txt``). They are only
  imported when ``sampler='blackjax'`` is used.
* The model must be written with ``jax.numpy``. All built-in models carry a JAX version as
  ``model.jax``, as does any model built with ``general_model.as_function``. A plain function
  passed to ``fitting_general`` works if it uses ``jax.numpy``; otherwise you get a ``TypeError``.
* Not supported yet (use emcee): FeII templates, custom ``logprior`` functions, QSO models.
* Bounded priors are sampled through a logistic transform onto the prior bounds, so the sampler
  never leaves them.
* The first fit of a model compiles it (~10 s); later fits with the same model, prior types and
  number of pixels reuse the compiled code. For spaxel fitting this favours a single process
  (``debug=True`` in ``Spaxel.general.Spaxel_fitting``; the built-in classes always use a pool),
  as every worker process compiles again.
* JAX is switched to 64-bit floats when the sampler is first used.


Custom models
-------------

``fitting_general`` fits any function ``model(wave, z, par1, par2, ...)`` that returns the flux at
``wave`` (microns). You give the function, the list of parameter names in the same order, and a
prior for every name.

There are two ways to write the model: with :class:`~QubeSpec.Models.general_model.general_model`,
which builds it from a description of the lines, or by hand.

Building a model with ``general_model``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``general_model`` takes a ``components`` dictionary with one entry per emission line, plus an
optional ``'continuum'`` entry, and works out the free parameters itself.

Each line entry is a dictionary with:

* ``'wave'`` – rest-frame wavelength in Angstrom.
* ``'z'`` – name of the redshift parameter. Lines that share the same name share one redshift
  (e.g. give a broad component its own ``'zBLR'``).
* ``'fwhm'`` – name of the FWHM parameter (km/s); lines with the same name share one width.
* ``'vel'`` (optional) – name of a velocity-offset parameter in km/s (e.g. ``'outflow_vel'``). The
  line centre becomes ``wave*(1+z)/1e4*(1+vel/c)``.
* ``'ratio_to'`` (optional) – another component this line's amplitude is tied to (fixed-ratio
  doublets such as [OIII]4959,5007). Ties can be chained.
* ``'ratio'`` – the fixed amplitude ratio to that component, **or** ``'ratio_param'`` – the name
  of a free parameter for the ratio (e.g. ``'OII_rat'``). Give exactly one with ``'ratio_to'``.
* ``'peak_name'`` (optional) – the name of the amplitude parameter (default
  ``'<component>_peak'``). Components can share a ``'peak_name'`` to share one amplitude. Ignored
  with ``'ratio_to'``.

The ``'continuum'`` entry sets the continuum:

* ``'type'`` – ``'power'`` (default), ``'linear'`` (``cont_grad*x + cont``) or ``'none'``.
* ``'wave'``, ``'z'`` (optional) – rest wavelength and z-group of the pivot; default: the first line.

``general_model(components, priors=None, param_order=None)``: with ``priors`` it checks that every
parameter has a prior and stores them as ``gm.priors``; ``param_order`` sets the order of the
parameters (default: continuum, redshifts, FWHMs, amplitudes, velocities, free ratios).

Example: HeII1640 + [OIII]1660,1666 with a narrow and a broad HeII component:

.. code-block:: python

    from QubeSpec.Models.general_model import general_model

    components = {
        'HeII1640':       {'wave': 1640.420, 'z': 'z', 'fwhm': 'FWHM'},
        'OIII1660':       {'wave': 1660.809, 'z': 'z', 'fwhm': 'FWHM', 'ratio_to': 'OIII1666', 'ratio': 1/3},
        'OIII1666':       {'wave': 1666.150, 'z': 'z', 'fwhm': 'FWHM', 'peak_name': 'OIII1663_peak'},
        'HeII1640_broad': {'wave': 1640.420, 'z': 'zBLR', 'fwhm': 'FWHM_broad',
                           'peak_name': 'HeII1640_peak_broad'},
        'continuum':      {'type': 'power', 'wave': 1640.420, 'z': 'z'},
    }

    z = 6.4
    dvmax, dvstd = 1000/3e5*(1+z), 200/3e5*(1+z)
    priors = {}
    priors['z']    = [z, 'normal_hat', z, dvstd, z-dvmax, z+dvmax]
    priors['zBLR'] = [z, 'normal_hat', z, dvstd, z-dvmax, z+dvmax]
    priors['cont']      = [0.1, 'loguniform', -3, 1]
    priors['cont_grad'] = [-2, 'normal', -2, 0.6]
    priors['FWHM']       = [300,  'uniform', 200, 600]
    priors['FWHM_broad'] = [2000, 'uniform', 600, 10000]
    priors['HeII1640_peak']       = [1.,  'loguniform', -3, 1]
    priors['HeII1640_peak_broad'] = [0.3, 'loguniform', -3, 1]
    priors['OIII1663_peak']       = [1.,  'loguniform', -3, 1]

    gm = general_model(components, priors)
    print(gm.labels)

    fit = emfit.Fitting(wave, flux, error, z, priors=gm.priors, N=5000)
    fit.fitting_general(gm.model, gm.labels)

To split the best fit into the individual lines, call ``gm.model`` with the best-fit parameters;
it fills ``gm.profiles`` (component name → flux), ``gm.lines`` and ``gm.cont``:

.. code-block:: python

    gm.model(fit.waves, *fit.props['popt'])
    plt.plot(fit.waves, fit.yeval, 'r-', label='total')
    for name, prof in gm.profiles.items():
        plt.plot(fit.waves, prof, '--', label=name)
    plt.legend()

``gm.profiles`` always reflects the last call to ``gm.model``, so call it again after fitting.
``gm.evaluate(wave, *pars)`` gives the total model without touching them. ``gm.model`` has no JAX
version: for ``sampler='blackjax'`` use a function made with ``gm.as_function`` (below).

Note that ``general_model`` puts ``cont`` and ``cont_grad`` before ``z`` by default. Some helpers
assume ``z`` is the first parameter (``Cube.fitting_collapse_general``, and the ``W80_*_calc``
functions when called without ``z=``), so pass ``param_order=['z', ...]`` if you use them.

**Reusable models.** ``gm.as_function(name, module)`` turns the model into a plain function with
``.labels``, ``.jax`` (for BlackJax) and ``.generator`` attributes. Define it at module level so
saved fits store it by reference rather than pickling it:

.. code-block:: python

    # my_models.py
    from QubeSpec.Models.general_model import general_model

    narrow = {
        'HeII1640': {'wave': 1640.420, 'z': 'z', 'fwhm': 'FWHM'},
        'OIII1660': {'wave': 1660.809, 'z': 'z', 'fwhm': 'FWHM', 'ratio_to': 'OIII1666', 'ratio': 1/3},
        'OIII1666': {'wave': 1666.150, 'z': 'z', 'fwhm': 'FWHM', 'peak_name': 'OIII1663_peak'},
    }
    HeII_OIII = general_model(narrow, param_order=['z', 'cont', 'cont_grad', 'FWHM',
                                                   'HeII1640_peak', 'OIII1663_peak']
                              ).as_function('HeII_OIII', __name__)

The built-in models are defined this way, from the line blocks and rest wavelengths in
``QubeSpec/Models/components.py``.

Writing a model by hand: including the line spread function
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Writing the function yourself gives full control, for example to add the instrumental line spread
function (LSF), so that ``Nar_fwhm`` is the intrinsic width. This is the model used for COS-30
(abridged to Halpha, [NII], [OIII] and Hbeta; the full version also has [OII], [NeIII], HeI,
Hdelta, Hgamma, [OIII]4363 and HeII, written the same way). The LSF at each line comes from the
NIRSpec G395H dispersion curve and is added in quadrature:

.. code-block:: python

    import numpy as np
    from astropy.table import Table
    from astropy.modeling.powerlaws import PowerLaw1D
    from scipy.interpolate import CubicSpline

    class model_full:
        def __init__(self, z):
            disp = Table.read('jwst_nirspec_g395h_disp.fits')    # from JDox
            spl = CubicSpline(disp['WAVELENGTH'], 3e5/disp['R'])  # FWHM of the LSF in km/s
            self.lsf_hal = spl(0.6563*(1+z))
            self.lsf_o3 = spl(0.5008*(1+z))
            self.lsf_hb = spl(0.4861*(1+z))
            self.labels = ['z', 'cont', 'cont_grad', 'Hal_peak', 'NII_peak', 'OIII_peak',
                           'Hbeta_peak', 'Nar_fwhm']

        def gauss(self, x, k, mu, fwhm):
            sig = fwhm/3e5*mu/2.35482
            return k*np.exp(-(x-mu)**2/(2*sig**2))

        def Full_optical(self, x, z, cont, cont_grad, Hal_peak, NII_peak, OIII_peak,
                         Hbeta_peak, Nar_fwhm):
            w = lambda lsf: np.sqrt(Nar_fwhm**2 + lsf**2)
            hal = self.gauss(x, Hal_peak, 6564.52*(1+z)/1e4, w(self.lsf_hal)) \
                + self.gauss(x, NII_peak, 6585.27*(1+z)/1e4, w(self.lsf_hal)) \
                + self.gauss(x, NII_peak/3, 6549.86*(1+z)/1e4, w(self.lsf_hal))
            o3 = self.gauss(x, OIII_peak, 5008.24*(1+z)/1e4, w(self.lsf_o3)) \
               + self.gauss(x, OIII_peak/3, 4960.3*(1+z)/1e4, w(self.lsf_o3)) \
               + self.gauss(x, Hbeta_peak, 4862.6*(1+z)/1e4, w(self.lsf_hb))
            cont = PowerLaw1D.evaluate(x, cont, 6564.52*(1+z)/1e4, alpha=cont_grad)
            return cont + hal + o3

    optical_mod = model_full(Cube.z)

    priors = {'z': [Cube.z, 'normal_hat', Cube.z, 0.001, Cube.z-0.05, Cube.z+0.05]}
    priors['cont'] = [0.1, 'loguniform', -3, 1]
    priors['cont_grad'] = [0.2, 'normal', 0, 0.2]
    priors['Nar_fwhm'] = [300, 'uniform', 120, 350]
    for name in ['Hal_peak', 'NII_peak', 'OIII_peak', 'Hbeta_peak']:
        priors[name] = [0., 'loguniform', -3, 1.3]

    optical = emfit.Fitting(Cube.obs_wave, Cube.D1_spectrum, Cube.D1_spectrum_er, Cube.z,
                            priors=priors, N=5000, ncpu=1)
    optical.fitting_general(optical_mod.Full_optical, optical_mod.labels,
                            emfit.logprior_general_scipy)

``logprior`` defaults to ``emfit.logprior_general``; ``emfit.logprior_general_scipy`` evaluates
the same priors with ``scipy.stats`` and gives the same result. You can pass your own function
``logprior(theta, pr_code)`` (emcee only), where ``pr_code`` is the array built by
``Fitting.prior_create`` from the priors (one row ``[type code, a, b, low, high]`` per parameter).


Results
-------

After a fit, the ``Fitting`` object has:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Attribute
     - Content
   * - ``props``
     - Dictionary: for each parameter ``[median, median − p16, p84 − median]``; ``props['popt']``
       is the array of medians in the order of ``labels`` (pass it to the model);
       ``props['name']`` is a model label (currently always ``'custom'``).
   * - ``chains``
     - Dictionary of posterior samples for each parameter (burn-in removed).
   * - ``flat_samples``, ``like_chains``
     - Samples as an array ``[n_samples, n_par]`` and their log-probability (emcee and
       BlackJax; not set for ``leastsq``).
   * - ``fitted_model``, ``labels``
     - The model function and its parameter names.
   * - ``yeval``
     - Best-fit model on the full wavelength grid.
   * - ``chi2``, ``reduced_chi2``, ``BIC``
     - Fit statistics in the fit window; BIC = χ² + k ln n.
   * - ``waves``, ``fluxs``, ``errors``; ``wave``, ``flux``, ``error``; ``*_fitloc``
     - Input data on the full grid; the unmasked pixels; the part inside the fit window.
   * - ``nuts_info``
     - BlackJax diagnostics (``sampler='blackjax'`` only).

Line fluxes
~~~~~~~~~~~

:func:`QubeSpec.Utils.Support.flux_calc_mcmc` (also available as ``IFU.sp.flux_calc_mcmc``)
integrates a line for every sample in the second half of the chains and returns
``[median, median − p16, p84 − median]`` in physical units (multiply by ``norm``):

.. code-block:: python

    IFU.sp.flux_calc_mcmc(fit, 'OIIIt', Cube.flux_norm)          # built-in line
    IFU.sp.flux_calc_mcmc(fit, 'general', Cube.flux_norm,         # any line
                          wv_cent=4686, peak_name='HeII_peak', fwhm_name='Nar_fwhm')
    IFU.sp.flux_calc_mcmc(fit, 'general', Cube.flux_norm,         # second line of [OII]
                          wv_cent=3729.875, peak_name='OII_peak', fwhm_name='Nar_fwhm',
                          ratio_name='OII_rat')

.. list-table:: ``mode`` options of ``flux_calc_mcmc`` / ``flux_calc``
   :header-rows: 1
   :widths: 25 75

   * - ``mode``
     - Line
   * - ``'general'``
     - Gaussian with ``peak_name``, ``fwhm_name`` at rest wavelength ``wv_cent`` (Å), times the
       parameter ``ratio_name`` if given; ``lsf`` (km/s) is added in quadrature to the FWHM.
   * - ``'OIIIt'``, ``'OIIIn'``, ``'OIIIw'``
     - [OIII]5007: total (narrow + outflow), narrow, outflow
   * - ``'Hat'``, ``'Han'``, ``'Haw'``
     - Halpha: total, narrow, outflow
   * - ``'Hal_BLR'``
     - Broad Halpha
   * - ``'NIIt'``, ``'NII'``, ``'NIIo'``
     - [NII]6584: total, narrow, outflow
   * - ``'Hbeta'``, ``'Hbe_BLR'``
     - Hbeta: narrow, broad. (``'Hbetan'`` and ``'Hbetaw'`` use old parameter names and do not work
       with the current models; for the Hbeta outflow use ``'general'`` with
       ``wv_cent=4862.6, peak_name='Hbeta_out_peak', fwhm_name='outflow_fwhm'``.)
   * - ``'SIIr'``, ``'SIIb'``
     - [SII]6731, [SII]6716

``std=1`` also returns the standard deviation; ``chains=1`` returns the flux of every sample (for
line ratios with full error propagation). ``IFU.sp.flux_calc(fit.props, mode, norm)`` gives the
flux of the best fit only.

Equivalent widths, S/N and kinematics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``IFU.sp.EW_calc_mcmc(fit, mode, norm, wv_cont=...)`` – rest-frame equivalent width (Å), with
  the same ``mode`` options as ``flux_calc_mcmc``; the continuum is the power law evaluated at
  the line. ``wv_cont`` must be the pivot of the model's power law: 6564.52 for Halpha-based
  models (including Halpha+[OIII] and Full_optical), 5008.24 for the [OIII] models.
* ``IFU.sp.SNR_calc(wave, flux, error, fit.props, mode)`` or ``IFU.sp.SNR_calc_obj(fit, mode)`` –
  S/N: the model line summed within ±1 FWHM, over the quadrature sum of the errors. ``mode`` is
  ``'OIII'``, ``'Hn'`` (narrow Halpha), ``'Hblr'``, ``'NII'``, ``'Hb'``, ``'SII'`` or
  ``'general'`` (with ``wv_cent``, ``peak_name``, ``fwhm_name``).
* ``IFU.sp.W80_OIII_calc(fit, N=100)``, ``W80_Halpha_calc``, ``W80_NII_calc`` – non-parametric
  kinematics of the line profile (narrow + outflow): a dictionary with ``'w80'``, ``'v10'``,
  ``'v50'``, ``'v90'`` and ``'vel_peak'`` in km/s, each ``[median, median − p16, p84 − median]``
  over ``N`` draws from the chains.

Plotting and exporting
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    fit.corner()                    # corner plot of the chains
    fig, axes = fit.plot_fit()      # data, model and residuals
    print(fit.summary())            # table of the parameters and fit statistics
    fit.export_results('fit.json')  # also format='csv' or 'fits'

    # line-by-line plots for the built-in models
    f, (ax, axres) = plt.subplots(2, 1, sharex=True)
    emplot.plotting_Halpha_OIII(fit, ax, errors=True, residual='error', axres=axres)

For spectra with gaps (e.g. G395H with Halpha, [OIII] and [OII]), ``brokenaxes`` makes a compact
plot:

.. code-block:: python

    from brokenaxes import brokenaxes
    ax = brokenaxes(xlims=((2.82, 3.45), (3.75, 4.05), (5.0, 5.3)), hspace=.01)
    ax.plot(Cube.obs_wave, Cube.D1_spectrum, drawstyle='steps-mid')
    ax.plot(Cube.obs_wave, optical.yeval, 'r--')

Saving and loading
~~~~~~~~~~~~~~~~~~

.. code-block:: python

    optical.save(PATH+'COS30_IFS/Saves/R2700/full_fit_1D.txt')

    optical = emfit.Fitting()
    optical.load(PATH+'COS30_IFS/Saves/R2700/full_fit_1D.txt')

The model function is stored by reference (module and name), so a custom model must be importable
(or defined in the notebook) when the fit is loaded.
