"""Build Gaussian emission-line + continuum models from a ``components`` dict.

The line-set modules in this package (Halpha_models, OIII_models, ...) define their models with
:class:`general_model`, so each line, tie and continuum is written down once.
"""
import inspect

import numpy as np

C_KMS = 3e5
FWHM_TO_SIGMA = 2.35482


class general_model:  # pylint: disable=invalid-name
    """
    Generic Gaussian-lines + continuum model, built from a ``components`` dict instead of being
    hand-written per line set.

    ``general_model`` inspects ``components`` and works out the free parameters it needs
    (``self.labels``), so you only have to supply a matching ``priors`` entry for each of them -
    see the "Fitting a custom model with ``general_model``" section of the docs for the full
    ``components``/``continuum`` dictionary format and a worked example.

    Conventions: a line's observed centre is ``wave*(1+z)/1e4*(1+vel/c)`` (microns) and its
    width is a FWHM in km/s, converted to sigma at that centre.

    Parameters
    ----------
    components : dict
        Maps a component name to a dict describing that emission line:

        - ``'wave'``: rest-frame wavelength in Angstrom;
        - ``'z'``: name of the (shared) redshift parameter;
        - ``'fwhm'``: name of the (shared) FWHM parameter, in km/s;
        - ``'vel'`` (optional): name of a velocity-offset parameter in km/s, e.g. an outflow;
        - ``'peak_name'`` (optional): amplitude parameter name, default ``f'{name}_peak'``;
          components may share one;
        - ``'ratio_to'`` (optional): tie this line's amplitude to another component's, using
          either a fixed ``'ratio'`` (e.g. 1/3 for a doublet) or a free parameter named by
          ``'ratio_param'``. Ties may be chained.

        An optional ``'continuum'`` entry configures the continuum instead of describing a line
        (keys ``'type'`` - ``'power'``/``'linear'``/``'none'``, plus optional ``'wave'``/``'z'``
        pivot overrides for the power law).
    priors : dict, optional
        Full priors dict (``{'param': [init, dist, *dist_args]}``). Used as given - this class
        does not invent priors, it only checks that every parameter in ``self.labels`` has an
        entry. Pass ``None`` to skip the check (e.g. when defining a model in a library module).
    param_order : list of str, optional
        Order of the positional parameters taken by :meth:`model`/:meth:`evaluate` (and of
        ``self.labels``). Must be a permutation of the derived labels. By default the order is
        continuum, redshifts, FWHMs, amplitudes, velocities, free ratios.
    """
    def __init__(self, components, priors=None, param_order=None):
        components = dict(components)
        cont_cfg = components.pop('continuum', {})
        self.continuum = cont_cfg.get('type', 'power')
        if self.continuum not in ('power', 'linear', 'none'):
            raise ValueError("continuum 'type' must be one of 'power', 'linear', 'none'")
        if not components:
            raise ValueError('components must describe at least one emission line')
        self.components = components

        first = next(iter(components.values()))
        self.cont_wave = cont_cfg.get('wave', first['wave'])
        self.cont_z = cont_cfg.get('z', first['z'])

        for name, comp in components.items():
            if 'ratio_to' in comp:
                if comp['ratio_to'] not in components:
                    raise KeyError(f"{name}: ratio_to '{comp['ratio_to']}' is not a component")
                if ('ratio' in comp) == ('ratio_param' in comp):
                    raise ValueError(f"{name}: give exactly one of 'ratio' or 'ratio_param'")

        def unique(values):
            return list(dict.fromkeys(values))

        comps = list(components.values())
        free = [(n, c) for n, c in components.items() if 'ratio_to' not in c]
        derived = ([] if self.continuum == 'none' else ['cont', 'cont_grad'])
        derived += unique(c['z'] for c in comps)
        derived += unique(c['fwhm'] for c in comps)
        derived += unique(c.get('peak_name', f'{n}_peak') for n, c in free)
        derived += unique(c['vel'] for c in comps if 'vel' in c)
        derived += unique(c['ratio_param'] for c in comps if 'ratio_param' in c)
        derived = unique(derived)

        if param_order is None:
            self.labels = derived
        else:
            param_order = list(param_order)
            if sorted(param_order) != sorted(derived) or len(set(param_order)) != len(param_order):
                raise ValueError(f'param_order must be a permutation of {derived}, '
                                 f'got {param_order}')
            self.labels = param_order

        if priors is not None:
            missing = [lab for lab in self.labels if lab not in priors]
            if missing:
                raise KeyError(f'priors is missing entries for: {missing}')
        self.priors = priors
        # Pieces of the last model() call (see model()).
        self.cont, self.profiles, self.lines = None, {}, None
        self._compile()

    # ------------------------------------------------------------------
    def _compile(self):
        """Precompute parameter positions so evaluation does no dict lookups by name."""
        pos = {lab: i for i, lab in enumerate(self.labels)}
        order = self._tie_order()
        plan = []
        for name in order:
            c = self.components[name]
            if 'ratio_to' in c:
                amp = ('tied', c['ratio_to'],
                       pos[c['ratio_param']] if 'ratio_param' in c else None, c.get('ratio', 1.0))
            else:
                amp = ('free', pos[c.get('peak_name', f'{name}_peak')])
            plan.append((name, c['wave'], pos[c['z']], pos[c['fwhm']],
                         pos[c['vel']] if 'vel' in c else None, amp))
        self._plan = plan
        self._pos_cont = (pos.get('cont'), pos.get('cont_grad'), pos.get(self.cont_z))
        self._n_pars = len(self.labels)

    def _tie_order(self):
        """Component names ordered so every ratio_to target comes before the lines tied to it."""
        done, order = set(), []
        pending = list(self.components)
        while pending:
            progressed = False
            for name in list(pending):
                target = self.components[name].get('ratio_to')
                if target is None or target in done:
                    order.append(name)
                    done.add(name)
                    pending.remove(name)
                    progressed = True
            if not progressed:
                raise ValueError(f'circular ratio_to ties between {pending}')
        return order

    @staticmethod
    def gauss(x, k, mu, FWHM, xp=np):  # pylint: disable=invalid-name
        """Gaussian with peak ``k`` at ``mu``; ``FWHM`` in km/s (sigma taken at ``mu``).

        ``xp`` is the array module (``numpy`` or ``jax.numpy``).
        """
        sig = FWHM/C_KMS*mu/FWHM_TO_SIGMA
        return k*xp.exp(-((x-mu)**2)/(2*sig*sig))

    def _components(self, x, pars, xp=np):
        if len(pars) != self._n_pars:
            raise TypeError(f'model takes {self._n_pars} parameters {self.labels}, '
                            f'got {len(pars)}')
        amps, profiles = {}, {}
        for name, wave, iz, ifwhm, ivel, amp in self._plan:
            if amp[0] == 'free':
                amps[name] = pars[amp[1]]
            else:
                factor = pars[amp[2]] if amp[2] is not None else amp[3]
                amps[name] = factor*amps[amp[1]]
            mu = wave*(1 + pars[iz])/1e4
            if ivel is not None:
                mu = mu*(1 + pars[ivel]/C_KMS)
            profiles[name] = self.gauss(x, amps[name], mu, pars[ifwhm], xp)

        icont, igrad, iz = self._pos_cont
        if self.continuum == 'power':
            pivot = self.cont_wave*(1 + pars[iz])/1e4
            # Same as astropy PowerLaw1D.evaluate(x, cont, pivot, alpha=cont_grad).
            cont = pars[icont]*(x/pivot)**(-pars[igrad])
        elif self.continuum == 'linear':
            cont = pars[igrad]*x + pars[icont]
        else:
            cont = 0.
        return cont, profiles

    def evaluate(self, x, *pars):
        """Model flux at ``x`` (microns) for parameters in ``self.labels`` order. No side effects."""
        cont, profiles = self._components(x, pars)
        return cont + sum(profiles.values())

    def evaluate_jax(self, x, *pars):
        """Same as :meth:`evaluate`, written with ``jax.numpy`` so it can be jit-compiled and
        differentiated (used by ``Fitting`` with ``sampler='blackjax'``)."""
        import jax.numpy as jnp  # pylint: disable=import-outside-toplevel  # optional dependency
        cont, profiles = self._components(x, pars, xp=jnp)
        return cont + sum(profiles.values())

    def model(self, x, *pars):
        """Like :meth:`evaluate`, but also stores the last call's pieces on the instance:
        ``self.cont``, ``self.profiles`` (dict of line profiles) and ``self.lines`` (their sum).
        """
        self.cont, self.profiles = self._components(x, pars)
        self.lines = sum(self.profiles.values())
        return self.cont + self.lines

    def as_function(self, name, module, doc=None):
        """Return the model as a plain function ``name(x, *labels)`` belonging to ``module``.

        Assign the result to the same ``name`` at module level (``Halpha = gm.as_function(
        'Halpha', __name__)``) so pickle/dill store it by reference, just like a hand-written
        function: saved fits keep only ``module.name``, not this object. The function carries
        ``.labels``, ``.jax`` (the :meth:`evaluate_jax` version) and a real signature for
        introspection.
        """
        evaluate = self.evaluate

        def func(x, *pars):
            return evaluate(x, *pars)

        func.__name__ = name
        func.__qualname__ = name
        func.__module__ = module
        func.labels = list(self.labels)
        func.generator = self
        func.jax = self.evaluate_jax
        func.__doc__ = doc or f'Generated model; parameters (x, {", ".join(self.labels)}).'
        params = [inspect.Parameter('x', inspect.Parameter.POSITIONAL_ONLY)]
        params += [inspect.Parameter(lab, inspect.Parameter.POSITIONAL_ONLY)
                   for lab in self.labels]
        func.__signature__ = inspect.Signature(params)
        return func
