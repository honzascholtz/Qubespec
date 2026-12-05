#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 16 17:35:45 2017

@author: jscholtz
"""

#importing modules
import copy
import numpy as np
import matplotlib.pyplot as plt

import pickle
from scipy.optimize import curve_fit
import os
import emcee
import corner
from astropy.modeling.powerlaws import PowerLaw1D
nan= float('nan')

from typing import Dict, List, Tuple, Optional, Union


pi= np.pi
e= np.e

c= 3.*10**8
h= 6.62*10**-34
k= 1.38*10**-23


def gauss(x, k, mu,FWHM):
    sig = FWHM/3e5/2.35*mu
    expo= -((x-mu)**2)/(2*sig*sig)
    
    y= k* e**expo
    
    return y

import warnings
warnings.filterwarnings("ignore")

from ..Models import OIII_models as O_models
from ..Models import Halpha_OIII_models as HO_models
from ..Models import QSO_models as QSO_models
from ..Models import Halpha_models as H_models
from ..Models import Full_optical as FO_models
from ..Models.general_model import general_model
from .. import Utils as sp

from .priors import * 

class Fitting:
    """ Simple class containing everything that we need to fit a spectrum and also all of its results. 


    Parameters
    ----------
 
    wave : array
      observed wavelength in microns

    flux : array
        flux of the spectrum

    error : array
        error on the spectrum
    z : float
        redshift of the source

    N: int - optional 
        number of points in the chain - default 5000

    ncpu: int - optional
        number of cpus used to fit - I find that the overheads can be bigger what using multipleprocessing then the speed up. Experiment or keep to 1

    progress : bool - optional
        progress bar for the emcee bit

    priors: dict - optional
        dictionary with all of the priors to update

    sampler : str - optional
        'emcee' (default), 'leastsq' (scipy curve_fit) or 'blackjax' (NUTS; needs jax and
        blackjax installed)

    blackjax : dict - optional
        settings for sampler='blackjax', updating ``Fitting.BLACKJAX_DEFAULTS``: 'num_warmup',
        'num_samples' and 'num_chains' (NUTS steps per chain), 'seed' and 'init_jitter'.
        Change ``Fitting.BLACKJAX_DEFAULTS`` itself to set them for fits started by Cube or
        Spaxel methods.

    """

    BLACKJAX_DEFAULTS = {'method': 'nuts', 'num_warmup': 1000, 'num_samples': 1000,
                         'num_chains': 4, 'seed': 0, 'init_jitter': 0.1}
    SAMPLERS = ('emcee', 'leastsq', 'blackjax')
    # Defaults for objects loaded from older pickles that predate these attributes.
    reduced_chi2 = None

    def __init__(self, wave=np.array([]), flux=np.array([]), error=np.array([]), z=1, N=5000,ncpu=1, progress=True,sampler='emcee', priors= {'z':[0, 'normal_hat', 0,0.003,0,0]}, blackjax=None):
        # Deep-copy the user's priors: _setup_ fills in the redshift entries in place, and
        # without a copy that write leaks into the caller's dict (and into mutable default
        # arguments), so the next fit silently reuses this object's redshift window.
        priors_update = copy.deepcopy(priors)
        priors= {'z':[0, 'normal_hat', 0,0.003,0.01,0.01],\
                'cont':[0,'loguniform',-4,1],\
                'cont_grad':[0,'normal',0,0.3], \
                'Hal_peak':[0,'loguniform',-3,1],\
                'BLR_Hal_peak':[0,'loguniform',-3,1],\
                'NII_peak':[0,'loguniform',-3,1],\
                'Nar_fwhm':[300,'uniform',100,900],\
                'BLR_fwhm':[4000,'uniform', 2000,9000],\
                'zBLR':[0, 'normal', 0,0.003],\
                'Hal_out_peak':[0,'loguniform',-3,1],\
                'NII_out_peak':[0,'loguniform',-3,1],\
                'outflow_fwhm':[600,'uniform', 300,1500],\
                'outflow_vel':[-50,'normal', 0,300],\
                'OIII_peak':[0,'loguniform',-3,1],\
                'OIII_out_peak':[0,'loguniform',-3,1],\
                'Hbeta_peak':[0,'loguniform',-3,1],\
                'Hbeta_out_peak':[0,'loguniform',-3,1],\
                'Fe_peak':[0,'loguniform',-3,1],\
                'Fe_fwhm':[3000,'uniform',2000,6000],\
                'SIIr_peak':[0,'loguniform', -3,1],\
                'SIIb_peak':[0,'loguniform', -3,1],\
                'BLR_Hbeta_peak':[0,'loguniform', -3,1]}
        
        for name in list(priors_update.keys()):
            priors[name] = priors_update[name]

        # Validate inputs
        if len(wave) > 0 and len(flux) > 0 and len(wave) != len(flux):
            raise ValueError("Wave and flux arrays must have the same length")
        
        if len(error) > 0 and len(flux) > 0 and len(error) != len(flux):
            raise ValueError("Error array must have same length as flux")
        
        if sampler not in self.SAMPLERS:
            raise ValueError(f"Sampler must be one of {self.SAMPLERS}")
        unknown = set(blackjax or {}) - set(self.BLACKJAX_DEFAULTS)
        if unknown:
            raise ValueError(f'Unknown blackjax settings {sorted(unknown)}; '
                             f'valid keys: {list(self.BLACKJAX_DEFAULTS)}')
        
        if z <= 0:
            raise ValueError("Redshift must be positive")

        self.N = N # Number of points in the chains
        self.priors = priors # storing priors
        self.progress = progress # progress bar?
        self.z = z  # redshift
        self.waves = wave.copy() # wavelength 
        self.wave = wave.copy() # wavelength 
        self.flux = np.ma.masked_invalid(flux.copy()) # flux density
        self.fluxs = self.flux.copy()  # Mask invalid values (merges with any existing mask)
        self.errors = error.copy() # errors
        self.error = error.copy() # errors
        self.ncpu= ncpu # number of cpus to use in the fit 
        self.sampler = sampler
        self.blackjax_settings = {**self.BLACKJAX_DEFAULTS, **(blackjax or {})}
        self.props = None  # set by the fit
        self.chi2 = self.BIC = self.reduced_chi2 = None

        

    def _fill_redshift_prior(self, name):
        """Centre an unset redshift prior (``priors[name][2] == 0``) on ``self.z``.

        A 'normal' prior written as ``[0, 'normal', 0, sigma]`` means "centred on the
        redshift"; left as is it would be centred on z=0.
        """
        prior = self.priors[name]
        if prior[0] == 0:
            prior[0] = self.z
        if prior[1] == 'normal_hat' and prior[2] == 0:
            prior[2] = self.z
            prior[3] = 200/3e5*(1+self.z)
            prior[4] = self.z-1000/3e5*(1+self.z)
            prior[5] = self.z+1000/3e5*(1+self.z)
        elif prior[1] == 'normal' and prior[2] == 0:
            prior[2] = self.z

    def _setup_(self, wv= None, expand = False):

        self._fill_redshift_prior('z')
        if 'zBLR' in self.priors.keys():
            self._fill_redshift_prior('zBLR')
       
        self.fluxs[np.isnan(self.fluxs)] = 0
        self.flux = self.fluxs.data[np.invert(self.fluxs.mask)]
        self.error = self.errors[np.invert(self.fluxs.mask)]
        self.wave = self.waves[np.invert(self.fluxs.mask)]


        # Handle masked arrays properly
        if isinstance(self.fluxs, np.ma.MaskedArray):
            # Replace NaN with 0
            self.fluxs.data[np.isnan(self.fluxs.data)] = 0
            # Extract unmasked data
            mask = np.invert(self.fluxs.mask)
            self.flux = self.fluxs.data[mask]
            self.wave = self.waves[mask]
        else:
            # Handle regular arrays
            self.flux = self.fluxs.copy()
            self.wave = self.waves.copy()
            

        self.error[~np.isfinite(self.error)] = 10000*np.nanmedian(self.error)
        self.error[self.error==0] = 10000*np.nanmedian(self.error)

        if wv is not None:
            if expand:
                dwv = 400
            else:
                dwv = 200

            self.fit_loc = np.where((self.wave>(wv-dwv)*(1+self.z)/1e4)&(self.wave<(wv+dwv)*(1+self.z)/1e4))[0]
            sel=  np.where(((self.wave<(wv+20)*(1+self.z)/1e4))& (self.wave>(wv-20)*(1+self.z)/1e4))[0]

            self.flux_fitloc = self.flux[self.fit_loc]
            self.wave_fitloc = self.wave[self.fit_loc]
            self.error_fitloc = self.error[self.fit_loc]

            self.flux_zoom = self.flux[sel]
            self.wave_zoom = self.wave[sel]


        else: 
            self.flux_fitloc = self.flux.copy()
            self.wave_fitloc = self.wave.copy()
            self.error_fitloc = self.error.copy() 
            
    def _fit_emcee(self, model_name='custom'):
        nwalkers, ndim = self.pos.shape
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, self.log_probability_general, args=())
    
        sampler.run_mcmc(self.pos, self.N, progress=self.progress)
        self.flat_samples = sampler.get_chain(discard=int(0.5*self.N), thin=15, flat=True)      
        
        self.chains = {'name': model_name}
        for i in range(len(self.labels)):
            self.chains[self.labels[i]] = self.flat_samples[:,i]

        self.props = self.prop_calc()
        self.like_chains = sampler.get_log_prob(discard=int(0.5*self.N),thin=15, flat=True)

    def _fit_curvefit(self, model_name='custom'):

        lower, upper = self.bounds_est()
        use = self.pos_l < lower
        if use.any():
            raise ValueError(f'Initial guess is outside of the lower bounds in {list(np.array(self.labels)[use])}')
        use = self.pos_l > upper
        if use.any():
            raise ValueError(f'Initial guess is outside of the higher bounds in {list(np.array(self.labels)[use])}')
        
        from scipy.optimize import curve_fit
        # pylint: disable-next=unbalanced-tuple-unpacking
        popt, pcov = curve_fit(self.fitted_model, self.wave_fitloc, self.flux_fitloc, \
                               p0= self.pos_l, sigma=self.error_fitloc,\
                             bounds = self.bounds_est(), maxfev=10000)
        errs = np.sqrt(np.diag(pcov))

        self.props = {'name': model_name}
        self.chains = {'name': model_name}
        self.props['popt'] = popt
        for i, name in enumerate(self.labels):
            self.props[name] = [popt[i], errs[i], errs[i]]
            self.chains[name] = np.random.normal(popt[i], errs[i], size=1000)
    
    def _fit_blackjax(self, model_name='custom'):
        """Sample the posterior with BlackJax NUTS; same outputs as :meth:`_fit_emcee`.

        Uses ``self.fitted_model.jax`` (provided by every general_model-generated model) or, for
        fitting_general, the model itself if it is written with jax.numpy. Diagnostics are
        stored in ``self.nuts_info``.
        """
        settings = {**self.BLACKJAX_DEFAULTS, **getattr(self, 'blackjax_settings', {})}
        if settings['method'] != 'nuts':
            raise ValueError(f"blackjax method {settings['method']!r} not supported; use 'nuts'")
        if getattr(self, 'template', None) not in (None, 0):
            raise NotImplementedError("sampler='blackjax' does not support FeII templates yet; "
                                      "use sampler='emcee'")
        if self.log_prior_fce is not logprior_general:
            raise NotImplementedError("sampler='blackjax' only supports the built-in priors, not "
                                      "a custom logprior function; use sampler='emcee'")
        try:
            from . import jax_sampling  # pylint: disable=import-outside-toplevel
        except (ImportError, AttributeError) as err:  # AttributeError: jax/numpy mismatch
            raise ImportError("sampler='blackjax' needs working jax and blackjax installs "
                              f"(see requirements_jax.txt): {err}") from err

        model_jax = getattr(self.fitted_model, 'jax', self.fitted_model)
        jax_sampling.check_traceable(model_jax, self.wave_fitloc, self.pos_l)
        samples, log_prob, self.nuts_info = jax_sampling.run_nuts(
            model_jax, self.pr_code, self.pos_l, self.wave_fitloc, self.flux_fitloc,
            self.error_fitloc, num_warmup=settings['num_warmup'],
            num_samples=settings['num_samples'], num_chains=settings['num_chains'],
            seed=settings['seed'], init_jitter=settings['init_jitter'])

        self.flat_samples = samples.reshape(-1, samples.shape[-1])
        self.chains = {'name': model_name}
        for i, label in enumerate(self.labels):
            self.chains[label] = self.flat_samples[:, i]
        self.props = self.prop_calc()
        self.like_chains = log_prob.reshape(-1)

        info = self.nuts_info
        if info['num_divergent'] > 0:
            warnings.warn(f"NUTS: {info['num_divergent']} divergent transitions; the posterior "
                          "may be biased. Check the priors or increase num_warmup.")
        bad = [lab for lab, r in zip(self.labels, info['rhat']) if r > 1.01]
        if bad:
            warnings.warn(f'NUTS: R-hat > 1.01 for {bad}; the chains have not converged. '
                          'Increase num_warmup/num_samples.')

    def _run_sampler(self):
        """Run the sampler chosen with ``Fitting(sampler=...)``."""
        if self.sampler == 'emcee':
            self._fit_emcee()
        elif self.sampler == 'leastsq':
            self._fit_curvefit()
        elif self.sampler == 'blackjax':
            self._fit_blackjax()
        else:
            raise ValueError(f'Sampler value not understood. Should be one of {self.SAMPLERS}')

    def _post_process(self):
        self.chi2 = np.nansum(((self.flux_fitloc-self.fitted_model(self.wave_fitloc, *self.props['popt']))**2)/self.error_fitloc**2)
        self.BIC = self.chi2+ len(self.props['popt'])*np.log(len(self.flux_fitloc))
        
        self.yeval = self.fitted_model(self.waves, *self.props['popt'])
        self.yeval_fitloc = self.fitted_model(self.wave_fitloc, *self.props['popt'])

        # Calculate reduced chi-squared
        n_data = len(self.flux_fitloc)
        n_params = len(self.props['popt'])
        self.reduced_chi2 = self.chi2 / (n_data - n_params)
        
    def _logprior_test(self):
        if not np.isfinite(self.log_prior_fce(self.pos_l, self.pr_code)):
            print(logprior_general_test(self.pos_l, self.pr_code,self.labels))
                
            raise Exception('Logprior function returned nan or -inf on initial conditions. You should double check that your priors\
                            boundries are sensible')
    def _generate_init_walkers(self):
        for i, name in enumerate(self.labels):
            self.pos_l[i] = self.pos_l[i] if self.priors[name][0]==0 else self.priors[name][0]                
            self.pos = np.random.normal(self.pos_l, abs(self.pos_l*0.1), (self.nwalkers, len(self.pos_l)))
            #self.pos[:,0] = np.random.normal(self.z,0.001, self.nwalkers)

        # Special handling for redshift parameters (tighter)
        z_indices = [i for i, name in enumerate(self.labels) if name in ['z', 'zBLR']]
        for i in z_indices:
            self.pos[:, i] = np.random.normal(self.z, 0.001, self.nwalkers)
        

    def fitting_Halpha(self, model='gal', expand_prism=False):
        """ Method to fit Halpha+[NII +[SII]]
        
        Parameters
        ----------

        model - str
            current valid models names and their variable names/also prior names:

            gal -  'z', 'cont','cont_grad', 'Hal_peak', 'NII_peak', 'Nar_fwhm', 'SIIr_peak', 'SIIb_peak'

            outflow - 'z', 'cont','cont_grad', 'Hal_peak', 'NII_peak', 'Nar_fwhm', 'SIIr_peak', 'SIIb_peak', 'Hal_out_peak', 'NII_out_peak', 'outflow_fwhm', 'outflow_vel'
            
            BLR_simple - 'z', 'cont','cont_grad', 'Hal_peak','BLR_Hal_peak', 'NII_peak', 'Nar_fwhm', 'BLR_fwhm', 'zBLR', 'SIIr_peak', 'SIIb_peak'

            BLR - 'z', 'cont','cont_grad', 'Hal_peak','BLR_Hal_peak', 'NII_peak', 'Nar_fwhm', 'BLR_fwhm', 'zBLR', 'SIIr_peak', 'SIIb_peak'

            QSO_BKPL - 'z', 'cont','cont_grad', 'Hal_peak', 'NII_peak', 'Nar_fwhm',
                    'Hal_out_peak', 'NII_out_peak', \
                    'outflow_fwhm', 'outflow_vel', \
                    'BLR_Hal_peak', 'zBLR', 'BLR_alp1', 'BLR_alp2', 'BLR_sig'
        
        
        """
        self.model= model
        self.template = None
        self._setup_(wv=6563, expand=expand_prism)
        peak = abs(np.ma.max(self.flux_zoom))
        self.nwalkers=32

        
        cont = np.median(self.flux[self.fit_loc])
        if cont<0:
            cont=0.01

        if self.model=='BLR_simple':
            self.labels = list(H_models.Halpha_wBLR.labels)
            
            self.fitted_model = H_models.Halpha_wBLR
            self.pos_l = np.array([self.z,cont,0.001, peak/2, peak/4, peak/4, 
                                   self.priors['Nar_fwhm'][0], self.priors['BLR_fwhm'][0],
                                   self.priors['zBLR'][0],peak/6, peak/6])
            self.res = {'name': 'Halpha_wth_BLR'}
        
        elif self.model=='BLR':
            self.labels = list(H_models.Halpha_BLR_outflow.labels)
            
            self.fitted_model = H_models.Halpha_BLR_outflow
            self.pos_l = np.array([self.z,cont,0.001,
                                    peak/2, peak/4, peak/4, 
                                   self.priors['Nar_fwhm'][0], 
                                   self.priors['BLR_fwhm'][0],
                                   self.priors['zBLR'][0],
                                   peak/6, peak/6,
                                   peak/6, peak/6, 
                                   self.priors['outflow_fwhm'][0],
                                   self.priors['outflow_vel'][0]])
           
            self.res = {'name': 'Halpha_wth_BLR'}
        
        elif self.model=='gal':
            self.fitted_model = H_models.Halpha
            self.labels = list(H_models.Halpha.labels)
            
            self.pos_l = np.array([self.z,cont,0.01,
                                    peak/1.3, peak/10,
                                    self.priors['Nar_fwhm'][0],
                                    peak/6, peak/6 ])
            self.res = {'name': 'Halpha_wth_BLR'}
                 
        elif self.model=='outflow':
            self.fitted_model = H_models.Halpha_outflow
            self.labels = list(H_models.Halpha_outflow.labels)
            self.pos_l = np.array([self.z,cont,
                                   0.01, peak/1.3, peak/10,
                                   self.priors['Nar_fwhm'][0],
                                   peak/6, peak/6, peak/6, peak/6, 
                                   self.priors['outflow_fwhm'][0],
                                    self.priors['outflow_vel'][0]])
            self.res = {'name': 'Halpha_wth_out'}   
        else:
            raise Exception('self.model variable not understood. Available model keywords: BLR, BLR_simple, outflow, gal')
        
        self.log_prior_fce = logprior_general
        self.pr_code = self.prior_create()
        self._generate_init_walkers()
        self._logprior_test()
        self._run_sampler()

        self._post_process()
        
    # =============================================================================
    # Primary function to fit [OIII] with and without outflows. 
    # =============================================================================
    
    def fitting_OIII(self, model, Fe_template=0, plot=0, expand_prism=0):
        """ Method to fit [OIII] + Hbeta
        
        Parameters
        ----------

        model - str
            current valid models names and their variable names/also prior names:

            gal - 'z', 'cont','cont_grad', 'OIII_peak', 'Nar_fwhm', 'Hbeta_peak' - Hbeta and [OIII] kinematics are linked together

            outflow - 'z', 'cont','cont_grad', 'OIII_peak', 'OIII_out_peak', 'Nar_fwhm', 'outflow_fwhm', 'outflow_vel', 'Hbeta_peak', 'Hbeta_out_peak' - Hbeta and [OIII] kinematics are linked together
        
        template - str
            name of the FeII template you want to fit - Tsuzuki, BG92, Veron

        """
        
        self.model = model
        self.template = Fe_template
        self._setup_()
        self.fit_loc = np.where((self.wave>4700*(1+self.z)/1e4)&(self.wave<5100*(1+self.z)/1e4))[0]
        if expand_prism:
            self.fit_loc = np.where((self.wave>4600*(1+self.z)/1e4)&(self.wave<5600*(1+self.z)/1e4))[0]
        # Fit (and compute chi2/BIC) only within the [OIII]+Hbeta window.
        self.flux_fitloc = self.flux[self.fit_loc]
        self.wave_fitloc = self.wave[self.fit_loc]
        self.error_fitloc = self.error[self.fit_loc]

        sel=  np.where((self.wave<5025*(1+self.z)/1e4)& (self.wave>4980*(1+self.z)/1e4))[0]
        self.flux_zoom = self.flux[sel]
        self.wave_zoom = self.wave[sel]
        
        try:
            peak = abs((np.max(self.flux_zoom)))
        except:
            peak = abs((np.max(self.flux[self.fit_loc])))

        selb =  np.where((self.wave<4880*(1+self.z)/1e4)& (self.wave>4820*(1+self.z)/1e4))[0]
        self.flux_zoomb = self.flux[selb]
        self.wave_zoomb = self.wave[selb]
        try:
            peak_beta = abs((np.max(self.flux_zoomb)))
        except:
            peak_beta = abs(peak/3)

        self.nwalkers=64

        if  (self.model=='outflow_simple') | (self.model=='outflow'):
            self.labels = list(O_models.OIII_outflow.labels)
            self.fitted_model = O_models.OIII_outflow
            
            cont_init = abs(np.median(self.flux[self.fit_loc]))
            self.pos_l = np.array([self.z,cont_init,0.001,
                                    peak/2, peak/6, 
                                    self.priors['Nar_fwhm'][0],
                                    self.priors['outflow_fwhm'][0],
                                    self.priors['outflow_vel'][0],
                                    peak_beta, peak_beta/3])
            self.res = {'name': 'OIII_outflow_simple'}
        
        elif (self.model== 'gal_simple') | (self.model== 'gal'):
            self.labels = list(O_models.OIII_gal.labels)
            self.fitted_model = O_models.OIII_gal
            cont_init = abs(np.median(self.flux[self.fit_loc]))
            self.pos_l = np.array([self.z,cont_init,0.001, peak/2, self.priors['Nar_fwhm'][0], peak_beta])        
            self.res = {'name': 'OIII_simple'}
            
        elif (self.model=='BLR_simple'):
            
            self.labels = list(O_models.OIII_gal_BLR.labels)
            
            if Fe_template != 0:
                self.labels = list(O_models.OIII_fe_models.labels_gal_BLR_Fe)
                self.fitted_model = O_models.OIII_fe_models(self.template).OIII_gal_BLR_Fe

                self.res = {'name': 'OIII_BLR_simple_fe'}
                self.pos_l = np.array([self.z,np.median(self.flux[self.fit_loc]),0.001,
                                        peak/2, self.priors['Nar_fwhm'][0],
                                          peak_beta, self.z, peak_beta/2,
                                            self.priors['BLR_fwhm'][0],
                                            np.median(self.flux[self.fit_loc]), 
                                            self.priors['Fe_fwhm'][0]])

            else:
                self.pos_l = np.array([self.z,np.median(self.flux[self.fit_loc]),0.001, peak/2, self.priors['Nar_fwhm'][0], peak_beta, self.z, peak_beta/2, self.priors['BLR_fwhm'][0]])
                self.fitted_model = O_models.OIII_gal_BLR
                self.res = {'name': 'OIII_BLR_simple'}
                
            self.res = {'name': 'OIII_BLR_simple'}
        
        elif (self.model== 'BLR_outflow'):

            self.labels = list(O_models.OIII_outflow_BLR.labels)
            
            if Fe_template != 0:
                self.labels = list(O_models.OIII_fe_models.labels_outflow_BLR_Fe)
                self.fitted_model = O_models.OIII_fe_models(self.template).OIII_outflow_BLR_Fe

                self.pos_l = np.array([self.z,np.median(self.flux[self.fit_loc]),0.001, peak/2, peak/6, self.priors['Nar_fwhm'][0], self.priors['outflow_fwhm'][0],self.priors['outflow_vel'][0], peak_beta, peak_beta/3,\
                                  self.z, peak_beta/2, self.priors['BLR_fwhm'][0],\
                                  np.median(self.flux[self.fit_loc]), self.priors['Fe_fwhm'][0]])
                self.res = {'name': 'BLR_outflow_Fe'}
                 
            else:
                self.fitted_model = O_models.OIII_outflow_BLR
                self.pos_l = np.array([self.z,np.median(self.flux[self.fit_loc]),0.001, peak/2, peak/6, self.priors['Nar_fwhm'][0], self.priors['outflow_fwhm'][0],self.priors['outflow_vel'][0], peak_beta, peak_beta/3,\
                                 self.z, peak_beta/2, self.priors['BLR_fwhm'][0]])
                self.res = {'name': 'BLR_outflow'}
                
            self.log_prior_fce = logprior_general
            self.pr_code = self.prior_create()                      
 
        else:
            raise Exception('self.model variable not understood. Available self.model keywords: outflow_simple, BLR_simple, BLR_outflow,  gal_simple')
        self.log_prior_fce = logprior_general
        self.pr_code = self.prior_create()
        self._generate_init_walkers()
        self._logprior_test()

        self._run_sampler()
        
        self._post_process()
        
    def fitting_Halpha_OIII(self, model, template=0):
        """ Method to fit Halpha + [OIII] + Hbeta+ [NII] + [SII]
        
        Parameters
        ----------

        model - str
            current valid models names and their variable names/also prior names:

            gal - 'z', 'cont','cont_grad', 'Hal_peak', 'NII_peak', 'Nar_fwhm', 'SIIr_peak', 'SIIb_peak', 'OIII_peak', 'Hbeta_peak'

            outflow - 'z', 'cont','cont_grad', 'Hal_peak', 'NII_peak','OIII_peak', 'Hbeta_peak','SIIr_peak', 'SIIb_peak','Nar_fwhm', 'outflow_fwhm', 'outflow_vel', 'Hal_out_peak','NII_out_peak', 'OIII_out_peak', 'Hbeta_out_peak' 
            
            BLR - 'z', 'cont','cont_grad', 'Hal_peak', 'NII_peak','OIII_peak', 'Hbeta_peak','SIIr_peak', 'SIIb_peak',\
                    'Nar_fwhm', 'outflow_fwhm', 'outflow_vel', 'Hal_out_peak','NII_out_peak', 'OIII_out_peak', 'Hbeta_out_peak' ,\
                    'BLR_fwhm', 'zBLR', 'BLR_Hal_peak', 'BLR_Hbeta_peak'

            BLR_simple - 'z', 'cont','cont_grad', 'Hal_peak', 'NII_peak','OIII_peak', 'Hbeta_peak','SIIr_peak', 'SIIb_peak',\
                    'Nar_fwhm', 'BLR_fwhm', 'zBLR', 'BLR_Hal_peak', 'BLR_Hbeta_peak'
        
        """
        self.template = template
        self.model = model
        self._setup_()
        self.fit_loc = np.where((self.wave>4700*(1+self.z)/1e4)&(self.wave<5100*(1+self.z)/1e4))[0]
        self.fit_loc = np.append(self.fit_loc, np.where((self.wave>(6564.52-170)*(1+self.z)/1e4)&(self.wave<(6564.52+200)*(1+self.z)/1e4))[0])
        self.nwalkers=64
    
    # =============================================================================
    #     Finding the initial conditions
    # =============================================================================
        sel=  np.where((self.wave<5025*(1+self.z)/1e4)& (self.wave>4980*(1+self.z)/1e4))[0]
        self.flux_zoom = self.flux[sel]
        self.wave_zoom = self.wave[sel]
        try:
            peak_OIII = (np.max(self.flux_zoom))
        except:
            peak_OIII = np.max(self.flux[self.fit_loc])
        
        sel=  np.where(((self.wave<(6564.52+20)*(1+self.z)/1e4))& (self.wave>(6564.52-20)*(1+self.z)/1e4))[0]
        self.flux_zoom = self.flux[sel]
        self.wave_zoom = self.wave[sel]
        
        peak_loc = np.ma.argmax(self.flux_zoom)
        
        znew = self.wave_zoom[peak_loc]/0.656452-1
        peak_hal = np.ma.max(self.flux_zoom)
        if peak_hal<0:
            peak_hal=3e-3
        
    # =============================================================================
    #   Setting up fitting  
    # =============================================================================
        if self.model=='gal':
            #self.priors['z'] = [z, z-zcont, z+zcont]
            nwalkers=64
            self.fitted_model = HO_models.Halpha_OIII
            self.labels = list(HO_models.Halpha_OIII.labels)
            
            cont_init = np.median(self.flux[self.fit_loc])
            if cont_init<0:
                cont_init = abs(cont_init)
            self.pos_l = np.array([self.z, cont_init, -0.1, peak_hal*0.7, peak_hal*0.3, self.priors['Nar_fwhm'][0], peak_hal*0.15, peak_hal*0.2, peak_OIII*0.8,\
                              peak_hal*0.2])  
        
            self.res = {'name': 'Halpha_OIII'}
              
        elif self.model=='outflow':
            nwalkers=64
            self.fitted_model = HO_models.Halpha_OIII_outflow
            
            self.labels = list(HO_models.Halpha_OIII_outflow.labels)
            
            cont_init = np.median(self.flux[self.fit_loc])
            if cont_init<0:
                cont_init = abs(cont_init)

            self.pos_l = np.array([self.z,cont_init, -0.1, peak_hal*0.7, peak_hal*0.3, \
                              peak_OIII*0.8, peak_hal*0.2, peak_hal*0.2, peak_hal*0.2, \
                              self.priors['Nar_fwhm'][0], self.priors['outflow_fwhm'][0], self.priors['outflow_vel'][0],
                              peak_hal*0.3, peak_hal*0.3, peak_OIII*0.2, peak_hal*0.05])
            
            
            self.res = {'name': 'Halpha_OIII_outflow'}

        elif self.model in ('BLR', 'BLR_simple'):
            cont_init = abs(np.median(self.flux[self.fit_loc]))
            narrow = [self.z, cont_init, -0.1, peak_hal*0.7, peak_hal*0.3, peak_OIII*0.8,
                      peak_hal*0.2, peak_hal*0.2, peak_hal*0.2, self.priors['Nar_fwhm'][0]]
            outflow = [self.priors['outflow_fwhm'][0], self.priors['outflow_vel'][0],
                       peak_hal*0.3, peak_hal*0.3, peak_OIII*0.2, peak_hal*0.05]
            blr = [self.priors['BLR_fwhm'][0], self.priors['zBLR'][0], peak_hal*0.3, peak_hal*0.1]
            if self.model == 'BLR':
                self.fitted_model = HO_models.Halpha_OIII_BLR
                self.pos_l = np.array(narrow + outflow + blr)
                self.res = {'name': 'Halpha_OIII_BLR'}
            else:
                self.fitted_model = HO_models.Halpha_OIII_BLR_simple
                self.pos_l = np.array(narrow + blr)
                self.res = {'name': 'Halpha_OIII_BLR_simple'}
            self.labels = list(self.fitted_model.labels)

        else:
            raise Exception('self.model variable not understood. Available self.model keywords: '
                            'gal, outflow, BLR, BLR_simple')
        
        self.flux_fitloc = self.flux[self.fit_loc]
        self.wave_fitloc = self.wave[self.fit_loc]
        self.error_fitloc = self.error[self.fit_loc]
        self.pr_code = self.prior_create()
        self.log_prior_fce = logprior_general
        self._generate_init_walkers()
        self._logprior_test()

        self._run_sampler()

        self._post_process()
        
    OPTICAL_PRIORS = {'Hgamma_peak': [0, 'loguniform', -3, 1],
                      'Hdelta_peak': [0, 'loguniform', -3, 1],
                      'NeIII_peak': [0, 'loguniform', -3, 1],
                      'OII_peak': [0, 'loguniform', -3, 1],
                      'OII_rat': [1, 'uniform', 0.2, 1.6],
                      'OIIIaur_peak': [0, 'loguniform', -3, 1],
                      'HeI_peak': [0, 'loguniform', -3, 1],
                      'HeII_peak': [0, 'loguniform', -3, 1]}

    def fitting_optical(self, model='gal', nwalkers=64):
        """ Fit the full rest-frame optical spectrum (Full_optical models).

        Parameters
        ----------
        model : str
            'gal' (Full_optical) or 'outflow' (Full_optical_outflow). Parameter names are in
            ``Full_optical.labels`` / ``Full_optical_outflow.labels``; lines without a user
            prior get the defaults in ``Fitting.OPTICAL_PRIORS``.
        """
        models = {'gal': FO_models.Full_optical, 'outflow': FO_models.Full_optical_outflow}
        if model not in models:
            raise ValueError(f'model {model!r} not understood. Available: {list(models)}')
        for name, prior in self.OPTICAL_PRIORS.items():
            self.priors.setdefault(name, list(prior))
        self.model = model
        fitted_model = models[model]
        self.fitting_general(fitted_model, list(fitted_model.labels), nwalkers=nwalkers)

    def fitting_general(self, fitted_model, labels, logprior=None, nwalkers=64, skip_check=False, zscale=0.001, odd=False):
        """ Fitting any general function that you pass. You need to put in fitted_model, labels and
        you can pass logprior function or number of walkers.  

        Parameters
        ----------

        fitted_model : callable
            Function to fit

        labels : list
            list of the name of the paramters in the same order as in the fitted_function

        priors: dict - optional
            dictionary with all of the priors to update
        
        logprior: callable function
            logprior evaluation function - use emfit.logprior_general or emfit.logprior_general_scipy
        
        nwalkers : int - optional
            default 64 walkers for the MCMC
                 
        """
        self.template= None
        self.labels= labels
        if logprior is not None:
            self.log_prior_fce = logprior
        else:
            self.log_prior_fce = logprior_general
        self.fitted_model = fitted_model
        self.nwalkers= nwalkers
        
        self._setup_()

        if odd:
            if len(self.flux_fitloc) % 2 == 0:
                self.flux_fitloc = self.flux_fitloc[:-1]
                self.wave_fitloc = self.wave_fitloc[:-1]
                self.error_fitloc = self.error_fitloc[:-1]

        self.pr_code = self.prior_create()
       
        self.pos_l = np.zeros(len(self.labels))
            
        for i, name in enumerate(self.labels):
            self.pos_l[i] = self.priors[name][0] 
            if ('_peak' in name) & (self.priors[name][0] ==0):
                self.pos_l[i] = np.nanmean(self.error_fitloc)*np.random.uniform(5,10)
            if ('cont' == name) & (self.priors[name][0] ==0):
                self.pos_l[i] = np.nanmedian(self.flux_fitloc)*5
            
        self._generate_init_walkers()
        self._logprior_test()

        self._run_sampler()

        # Evaluate on the full wavelength grid (self.waves), like the line-specific fits, so
        # yeval lines up with self.fluxs and with the cube even when pixels are masked.
        try:
            self.yeval = self.fitted_model(self.waves, *self.props['popt'])
        except:
            self.yeval = np.zeros_like(self.waves)

        try:
            self.yeval_fitloc = self.fitted_model(self.wave_fitloc, *self.props['popt'])
        except:
            self.yeval_fitloc = np.zeros_like(self.wave_fitloc)
        
        self.chi2 = np.nansum(((self.flux_fitloc-self.yeval_fitloc)/self.error_fitloc)**2)
        self.BIC = self.chi2+ len(self.props['popt'])*np.log(len(self.flux_fitloc))
        self.reduced_chi2 = self.chi2 / (len(self.flux_fitloc) - len(self.props['popt']))

    def bic_calc(self, obs_wave):
        """ Calculate BIC for a given observed wavelength array
        """
        yeval_obs = self.fitted_model(obs_wave, *self.props['popt'])
        
        use = (self.wave_fitloc>=np.min(obs_wave)) & (self.wave_fitloc<=np.max(obs_wave))

        flux_setup = self.flux_fitloc[use]
        error_setup = self.error_fitloc[use]

        chi2 = np.nansum(((flux_setup-yeval_obs)/error_setup)**2)
        BIC = chi2+ len(self.props['popt'])*np.log(len(flux_setup))
        return BIC


    def save(self, file_path):
        import pickle
        """save class as self.name.txt"""
        with open(file_path, "wb") as file:
            file.write(pickle.dumps(self.__dict__))
        
    def load(self, file_path):
        """try load self.name.txt"""
        import pickle
        with open(file_path, "rb") as file:
            dataPickle = file.read()
            self.__dict__ = pickle.loads(dataPickle)
    
    def log_probability_general(self, theta):
        """ Basic log probability function used in the emcee. Theta are the variables supplied by the emcee 
        """
        lp = self.log_prior_fce(theta,self.pr_code) 
        try:
            if not np.isfinite(lp):
                return -np.inf
        except:
            lp[np.isnan(lp)] = -np.inf

        #evalm = self.fitted_model(self.wave_fitloc,*theta)
        try:
            evalm = self.fitted_model(self.wave_fitloc,*theta)
        except:
            evalm = self.fitted_model(self.wave_fitloc,theta)


        sigma2 = self.error_fitloc**2
        
        log_likelihood = -0.5 * np.nansum((self.flux_fitloc - evalm) ** 2 / sigma2) #+ np.log(2*np.pi*sigma2))

        
        return lp + log_likelihood
    
    
    def prior_create(self):
        """ Function that takes the prior dictionary and create a priote code that the prior function as using.         
        """
        pr_code = np.zeros((len(self.labels),5))
        for key in enumerate(self.labels):
            if self.priors[key[1]][1]== 'normal':
                pr_code[key[0]][0] = 0
            
            elif self.priors[key[1]][1]== 'lognormal':
                pr_code[key[0]][0] = 2
            
            elif self.priors[key[1]][1]== 'uniform':
                pr_code[key[0]][0] = 1
            
            elif self.priors[key[1]][1]== 'loguniform':
                pr_code[key[0]][0] = 3
            
            elif self.priors[key[1]][1]== 'normal_hat':
                pr_code[key[0]][0] = 4
                pr_code[key[0]][3] = self.priors[key[1]][4]
                pr_code[key[0]][4] = self.priors[key[1]][5]

            elif self.priors[key[1]][1]== 'lognormal_hat':
                pr_code[key[0]][0] = 5
                pr_code[key[0]][3] = self.priors[key[1]][4]
                pr_code[key[0]][4] = self.priors[key[1]][5]
                
            else:
                raise Exception('Sorry mode in prior type not understood: ', key )
            
            pr_code[key[0]][1] = self.priors[key[1]][2]
            pr_code[key[0]][2] = self.priors[key[1]][3]

        return pr_code
    
    def prop_calc(self): 
        """ Take the dictionary with the results chains and calculates the values 
        and 1 sigma confidence interval
        
        """
        labels = list(self.chains.keys())[1:]
        res_plt = []
        res_dict = {'name': self.chains['name']}
        for lbl in labels:
            
            array = self.chains[lbl]
            
            p50,p16,p84 = np.percentile(array, (50,16,84))
            p16 = p50-p16
            p84 = p84-p50
            
            res_plt.append(p50)
            res_dict[lbl] = np.array([p50,p16,p84])
            
        res_dict['popt'] = res_plt
        return res_dict
    
    def corner(self,):
        import corner

        fig = corner.corner(
            sp.unwrap_chain(self.chains), 
            labels = self.labels,
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_kwargs={"fontsize": 12})
        return fig
    
    def bounds_est(self):
        up = np.array([])
        do = np.array([])
  
        for key in enumerate(self.labels):
            if self.priors[key[1]][1]== 'normal':
                up = np.append(up, self.priors[key[1]][2]+4*self.priors[key[1]][3])
                do = np.append(do, self.priors[key[1]][2]-4*self.priors[key[1]][3])
            
            elif self.priors[key[1]][1]== 'lognormal':
                up = np.append(up, 10**(self.priors[key[1]][2]+4*self.priors[key[1]][3]))
                do = np.append(do, 10**(self.priors[key[1]][2]-4*self.priors[key[1]][3]))
            
            elif self.priors[key[1]][1]== 'uniform':
                up = np.append(up, self.priors[key[1]][3])
                do = np.append(do, self.priors[key[1]][2])
            
            elif self.priors[key[1]][1]== 'loguniform':
                up = np.append(up, 10**self.priors[key[1]][3])
                do = np.append(do, 10**self.priors[key[1]][2])
            
            elif self.priors[key[1]][1]== 'normal_hat':
                up = np.append(up, self.priors[key[1]][5])
                do = np.append(do, self.priors[key[1]][4])

            elif self.priors[key[1]][1]== 'lognormal_hat':
                up = np.append(up, 10**self.priors[key[1]][5])
                do = np.append(do, 10**self.priors[key[1]][4])
            
    
            else:
                raise Exception('Sorry mode in prior type not understood: ', key )
        self.bounds = (do, up)
        #print(do)
        #print(up)
        return self.bounds
    
    def plot_fit(
        self,
        figsize: Tuple[float, float] = (12, 6),
        residuals: bool = True,
        **kwargs
    ):
        """
        Plot the fit results.
        
        Parameters
        ----------
        figsize : tuple, optional
            Figure size (width, height)
        residuals : bool, optional
            Show residual panel
        **kwargs
            Additional arguments passed to plt.plot()
            
        Returns
        -------
        fig : matplotlib figure
        axes : matplotlib axes
        """
        if self.props is None or self.yeval is None:
            raise RuntimeError("No fit results available to plot")
        
        # Create figure
        if residuals:
            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=figsize, 
                gridspec_kw={'height_ratios': [3, 1]},
                sharex=True
            )
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=figsize)
            ax2 = None
        
        # Plot data
        ax1.plot(
            self.waves, self.fluxs, 'k-', alpha=0.5,
            label='Data', **kwargs
        )
        
        # Plot fit
        ax1.plot(
            self.waves, self.yeval, 'r-', lw=2,
            label='Best fit', **kwargs
        )
        
        ax1.set_ylabel('Flux')
        ax1.legend(loc='best')
        ax1.grid(alpha=0.3)
        
        # Add model info
        title = f"Model: {self.props.get('name', 'Unknown')}"
        if self.chi2 is not None:
            title += f" | χ²={self.chi2:.1f}"
        if self.reduced_chi2 is not None:
            title += f" | χ²_red={self.reduced_chi2:.2f}"
        if self.BIC is not None:
            title += f" | BIC={self.BIC:.1f}"
        ax1.set_title(title)
        
        # Plot residuals
        if residuals and ax2 is not None:
            residual_vals = (self.fluxs - self.yeval) / self.errors
            ax2.plot(self.waves, residual_vals, 'k-', alpha=0.5)
            ax2.axhline(0, color='r', ls='--', lw=1)
            ax2.axhline(3, color='gray', ls=':', lw=1, alpha=0.5)
            ax2.axhline(-3, color='gray', ls=':', lw=1, alpha=0.5)
            ax2.set_ylabel('Residuals (σ)')
            ax2.set_xlabel('Wavelength (μm)')
            ax2.grid(alpha=0.3)
        elif not residuals:
            ax1.set_xlabel('Wavelength (μm)')
        
        plt.tight_layout()
        return fig, (ax1, ax2) if residuals else (ax1,)
    
    def export_results(self, filename: str, format: str = 'json') -> None:
        """
        Export fit results to file.
        
        Parameters
        ----------
        filename : str
            Output filename
        format : str, optional
            Output format: 'json', 'csv', or 'fits'
        """
        if self.props is None:
            raise RuntimeError("No fit results to export")
        
        if format == 'json':
            import json
            export_dict = {
                'model_name': self.props.get('name', 'Unknown'),
                'redshift': self.z,
                'chi2': float(self.chi2) if self.chi2 is not None else None,
                'reduced_chi2': float(self.reduced_chi2) if self.reduced_chi2 is not None else None,
                'BIC': float(self.BIC) if self.BIC is not None else None,
                'parameters': {}
            }
            
            for label in self.labels:
                if label in self.props:
                    val, err_low, err_high = self.props[label]
                    export_dict['parameters'][label] = {
                        'value': float(val),
                        'err_low': float(err_low),
                        'err_high': float(err_high)
                    }
            
            with open(filename, 'w') as f:
                json.dump(export_dict, f, indent=2)
        
        elif format == 'csv':
            import csv
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Parameter', 'Value', 'Error_Low', 'Error_High'])
                
                for label in self.labels:
                    if label in self.props:
                        val, err_low, err_high = self.props[label]
                        writer.writerow([label, val, err_low, err_high])
                
                # Add statistics
                writer.writerow([])
                writer.writerow(['Statistic', 'Value', '', ''])
                writer.writerow(['chi2', self.chi2, '', ''])
                writer.writerow(['reduced_chi2', self.reduced_chi2, '', ''])
                writer.writerow(['BIC', self.BIC, '', ''])
        
        elif format == 'fits':
            try:
                from astropy.io import fits
                from astropy.table import Table
                
                # Create table with parameters
                param_table = Table()
                param_table['parameter'] = self.labels
                values = [self.props[l][0] for l in self.labels]
                err_low = [self.props[l][1] for l in self.labels]
                err_high = [self.props[l][2] for l in self.labels]
                
                param_table['value'] = values
                param_table['err_low'] = err_low
                param_table['err_high'] = err_high
                
                # Create HDU list
                primary = fits.PrimaryHDU()
                primary.header['MODEL'] = self.props.get('name', 'Unknown')
                primary.header['REDSHIFT'] = self.z
                primary.header['CHI2'] = self.chi2
                primary.header['REDCHI2'] = self.reduced_chi2
                primary.header['BIC'] = self.BIC
                
                table_hdu = fits.BinTableHDU(param_table)
                
                # Add spectrum data
                spec_data = np.column_stack([
                    self.waves, self.fluxs, self.errors, self.yeval
                ])
                spec_hdu = fits.ImageHDU(spec_data)
                spec_hdu.header['EXTNAME'] = 'SPECTRUM'
                
                hdul = fits.HDUList([primary, table_hdu, spec_hdu])
                hdul.writeto(filename, overwrite=True)
                
            except ImportError:
                raise ImportError(
                    "astropy required for FITS export. "
                    "Install with: pip install astropy"
                )
        
        else:
            raise ValueError(
                f"Unknown format '{format}'. "
                "Available: 'json', 'csv', 'fits'"
            )
    
    def __repr__(self) -> str:
        """String representation of Fitting object."""
        if getattr(self, 'props', None) is None:
            status = "No fit performed"
        else:
            status = f"Fit complete: {self.props.get('name', 'Unknown')}"
        
        return (
            f"Fitting(z={self.z:.4f}, "
            f"n_data={len(self.waves)}, "
            f"status='{status}')"
        )
    
    def __str__(self) -> str:
        """Human-readable string representation."""
        if getattr(self, 'props', None) is None:
            return "Fitting object (no fit performed yet)"
        return self.summary()

    def summary(self) -> str:
        """Generate summary of fit results."""
        if getattr(self, 'props', None) is None:
            return "No fit results available"
        
        lines = [
            "=" * 60,
            f"Model: {self.props.get('name', 'Unknown')}",
            f"Chi-squared: {self.chi2:.2f}",
            f"Reduced chi-squared: {getattr(self, 'reduced_chi2', None) or float('nan'):.2f}",
            f"BIC: {self.BIC:.2f}",
            "=" * 60,
            "Parameters:",
            "-" * 60
        ]
        
        for label in self.labels:
            if label in self.props:
                val, err_low, err_high = self.props[label]
                lines.append(f"{label:20s}: {val:10.4e} +{err_high:.4e} -{err_low:.4e}")
        
        lines.append("=" * 60)
        return "\n".join(lines)