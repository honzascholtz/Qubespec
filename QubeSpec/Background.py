
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import medfilt
import tqdm
from astropy.io import fits

def background_sub_spec_depricated(self, center, rad=0.6, manual_mask=[],smooth=25, plot=0, save=False, scale=1):
    '''
    Deprecated background subtraction from an annulus spectrum; use ``background_subtraction``.
    '''

    # Creating a mask for all spaxels.
    shapes = self.dim
    mask_catch = self.flux.mask.copy()
    mask_catch[:,:,:] = True
    header  = self.header
    #arc = np.round(1./(header['CD2_2']*3600))
    arc = np.abs(np.round(1./(header['CDELT2']*3600)))

    if len(manual_mask)==0:
        # This choose spaxel within certain radius. Then sets it to False since we dont mask those pixels
        for ix in range(shapes[0]):
            for iy in range(shapes[1]):
                dist = np.sqrt((ix- center[1])**2+ (iy- center[0])**2)
                if dist< arc*rad:
                    mask_catch[:,ix,iy] = False
    else:
        mask_3d = np.dstack([manual_mask]*self.flux.shape[0])
        # Rearranging the mask so the order of the axis is the same as the cube - moving wavelength axis first 
        mask_catch = np.moveaxis(mask_3d, -1, 0)
        # Creating the mask array across the whole cube - spectra of masked spaxels will be ignored in other actions 

    mask_spax = mask_catch.copy()
    # Loading mask of the sky lines an bad features in the spectrum
    mask_sky_1D = self.sky_clipped_1D.copy()
    total_mask = np.logical_or( mask_spax, self.sky_clipped)

    background = np.ma.array(data=self.flux.data, mask= total_mask)
    backgroerr =  np.ma.array(data=self.error_cube, mask= total_mask)
    weights = 1/backgroerr**2; weights /= np.ma.sum(weights, axis=(1,2))[:, None, None]                       
    
    master_background_sum = np.ma.sum(background*weights, axis=(1,2))
    Sky = master_background_sum
    '''
    Sky = np.ma.median(flux, axis=(1,2))
    Sky = np.ma.array(data = Sky.data, mask=mask_sky_1D)
    '''

    Sky_smooth = medfilt(Sky, smooth)*scale
    self.flux_old = self.flux.copy()

    self.flux -= Sky_smooth[:,np.newaxis,np.newaxis]
    
    self.background = Sky_smooth

    if save:
        primary_hdu = fits.PrimaryHDU(np.zeros((3,3,3)), header=self.header)
        hdus = [primary_hdu]
        hdus.append(fits.ImageHDU(self.flux.data, name='flux_bkg_sub',header=self.header))
        hdus.append(fits.ImageHDU(self.error_cube, name='error', header=self.header))
        hdus.append(fits.ImageHDU(self.background.data, name='background',header=self.header))
        

        hdulist = fits.HDUList(hdus)
        hdulist.writeto(self.savepath+'/'+self.ID+'_BKG_1D.fits', overwrite=True)
    

    if plot==1:
        plt.figure()
        plt.title('Median Background spectrum')
        plt.plot(self.obs_wave, np.ma.array(data= Sky_smooth , mask=self.sky_clipped_1D), drawstyle='steps-mid')
        plt.ylabel('Flux')
        plt.xlabel('Observed wavelength')
        plt.savefig(self.savepath+'Diagnostics/Background_spectrum.pdf')


def background_subtraction(self, box_size=(21,21), filter_size=(5,5), sigma_clip=5,\
                source_mask=[], wave_smooth=25, wave_range=None, plot=0, detection_threshold=3,save=True, **kwargs):
    '''
    Subtract the residual background of a NIRSpec cube (algorithm by F. D'Eugenio).

    In each channel the background is estimated with ``photutils.Background2D`` with the source
    and the uncovered edges masked, then median-smoothed along wavelength and subtracted. Sets
    ``self.background`` and ``self.flux_old`` (the cube before subtraction).

    Parameters
    ----------
    box_size : tuple, optional
        Box size (pixels) of ``Background2D``.
    filter_size : tuple, optional
        Median filter size (boxes) of ``Background2D``.
    sigma_clip : float, optional
        Sigma-clipping threshold.
    source_mask : 2D array, optional
        Source mask, 0 on the source (e.g. from ``QFitsview_mask``). If empty, the source is
        detected with ``sep`` in an image collapsed over ``wave_range``.
    wave_smooth : int, optional
        Width (channels) of the median filter along wavelength.
    wave_range : list, optional
        ``[start, end]`` (microns) around a bright line, used to detect the source.
    plot : int, optional
        1 to plot diagnostics.
    detection_threshold : float, optional
        Detection threshold (sigma) for ``sep``.
    save : bool, optional
        Save the background spectrum to ``<ID>_BKG.fits``.
    '''
    from photutils.background import Background2D, MedianBackground
    from astropy.stats import SigmaClip

    n_wave, n_x, n_y = self.flux.shape
    self.background = np.full((n_wave, n_x, n_y), np.nan)
    self.coverage_mask = ~np.isfinite(self.flux.data)
    self.coverage_mask = self.coverage_mask[100,:,:]
    if source_mask is not None and len(source_mask) !=0:
        print('Using supplied source mask')
        # QFitsview_mask convention: 0 on the source -> True (excluded from the background).
        # A new array, so the caller's mask is left untouched.
        source_mask = np.asarray(source_mask) == 0
    else:
        from .detection import Detection as dtn
        if wave_range is not None and len(wave_range) != 0:
            print('Using sextractor to find the source. ')
            obj, seg = dtn.source_detection(self.flux, self.error_cube, self.obs_wave, wave_range=wave_range,noise_type='nominal', detection_threshold=detection_threshold)
            plt.savefig(self.savepath+'Diagnostics/Source_detection.pdf')
            source_mask = self.coverage_mask.copy()
            source_mask[seg !=0] = True
            source_mask[seg ==0] = False       
        else:
            raise ValueError('background_subtraction needs either source_mask (a QFitsview_mask '
                             'array, 0 on the source) or wave_range ([start, end] in microns) '
                             'to detect the source.')
            

    for _wave_,_image_ in tqdm.tqdm(enumerate(self.flux)):
        mask = ~np.isfinite(_image_)
        mask = mask if source_mask is None else mask | source_mask

        #plt.figure()
        #plt.imshow(mask, origin='lower')
        #plt.show()
        try:
            background2d = Background2D(
                    _image_, box_size, filter_size=filter_size, mask=mask,
                    coverage_mask=self.coverage_mask, sigma_clip=SigmaClip(sigma=sigma_clip),
                    bkg_estimator=MedianBackground(), **kwargs)
            
            self.background[_wave_,:,:] = background2d.background
        except Exception as _exc_:
            print(_wave_, _exc_)
            background2d = np.full(_image_.shape, np.nan)

            self.background[_wave_,:,:] = background2d

    # For wavelength slices where all spaxels were invalid, interpolate linearly
    # between nearby wavelengths.
    wave_mask = np.all(np.isnan(self.background), axis=(1,2))
    wave_indx = np.linspace(0., 1, n_wave) # Dummy variable.

    if np.any(wave_mask):
        for i in range(n_x):
            for j in range(n_y):
                if self.coverage_mask[i, j]:
                    continue
                self.background[wave_mask, i, j] = np.interp(
                        wave_indx[wave_mask], wave_indx[~wave_mask],
                        self.background[~wave_mask, i, j])   
    
    from scipy import signal
    if wave_smooth:
        self.background = signal.medfilt(self.background, (wave_smooth, 1, 1))
    
    self.flux_old = self.flux.copy()
    self.flux = self.flux-self.background

    primary_hdu = fits.PrimaryHDU(np.zeros((3,3,3)), header=self.header)
    hdus = [primary_hdu]
    hdus.append(fits.ImageHDU(self.flux.data, name='flux_bkg_sub',header=self.header))
    hdus.append(fits.ImageHDU(self.error_cube, name='error', header=self.header))
    hdus.append(fits.ImageHDU(self.background.data, name='background',header=self.header))
    
    if save:
        hdulist = fits.HDUList(hdus)
        hdulist.writeto(self.savepath+'/'+self.ID+'_BKG.fits', overwrite=True)

    if plot==1:
        f, ax = plt.subplots(1)
        ax.plot(self.obs_wave, np.median(self.background[:, int(n_x/2)-5:int(n_x/2)+5, int(n_y/2)-5:int(n_y/2)+5], axis=(1,2)), drawstyle='steps-mid')
        ax.set_xlabel('obs_wave')
        ax.set_ylabel('Flux density')
        plt.savefig(self.savepath+'Diagnostics/Background_spectrum.pdf')
    

def background_sub_spec_gnz11(Cube, center, rad=0.6, manual_mask=[],smooth=25, plot=0):
    '''
    Background subtraction used when the NIRSPEC cube has still flux in the blank field.

    Parameters
    ----------
    center : TYPE
        DESCRIPTION.
    rad : TYPE, optional
        DESCRIPTION. The default is 0.6.
    plot : TYPE, optional
        DESCRIPTION. The default is 0.

    Returns
    -------
    None.

    '''
    # Creating a mask for all spaxels.
    shapes = Cube.dim
    mask_catch = Cube.flux.mask.copy()
    mask_catch[:,:,:] = True
    header  = Cube.header
    #arc = np.round(1./(header['CD2_2']*3600))
    arc = np.round(1./(header['CDELT2']*3600))

    if len(manual_mask)==0:
        # This choose spaxel within certain radius. Then sets it to False since we dont mask those pixels
        for ix in range(shapes[0]):
            for iy in range(shapes[1]):
                dist = np.sqrt((ix- center[1])**2+ (iy- center[0])**2)
                if dist< arc*rad:
                    mask_catch[:,ix,iy] = False
    else:
        for ix in range(shapes[0]):
            for iy in range(shapes[1]):
                
                if not manual_mask[ix,iy]:
                    mask_catch[:,ix,iy] = False

    mask_spax = mask_catch.copy()
    # Loading mask of the sky lines an bad features in the spectrum
    mask_sky_1D = Cube.sky_clipped_1D.copy()
    total_mask = np.logical_or( mask_spax, Cube.sky_clipped)

    background = np.ma.array(data=Cube.flux.data, mask= total_mask)
    backgroerr =  np.ma.array(data=Cube.error_cube, mask= total_mask)
    weights = 1/backgroerr**2; weights /= np.ma.sum(weights, axis=(1,2))[:, None, None]                       
    
    master_background_sum = np.ma.sum(background*weights, axis=(1,2))
    Sky = master_background_sum
    '''
    Sky = np.ma.median(flux, axis=(1,2))
    Sky = np.ma.array(data = Sky.data, mask=mask_sky_1D)
    '''
    from scipy.signal import medfilt
    Sky_smooth = medfilt(Sky, smooth)

    Cube.collapsed_bkg = Sky_smooth
    
    use = np.where( (Cube.obs_wave<1.38) & (Cube.obs_wave>1.30) )[0]
    white_image = np.ma.median(Cube.flux[use, :,:], axis=(0))
    white_bkg = np.ma.median(Sky_smooth[use])
    norm = white_image/white_bkg

    plt.figure()
    plt.imshow(norm,vmin=0.5,vmax=1.5, origin='lower')
    plt.colorbar()
    plt.savefig(Cube.savepath+'Diagnostics/1D_spectrum_Selected_pixel.pdf')
    Cube.flux_orig = Cube.flux.copy()
    for ix in range(shapes[0]):
        for iy in range(shapes[1]):
            Cube.flux[:,ix,iy] = Cube.flux[:,ix,iy] - Sky_smooth*norm[ix,iy]

    return Cube.collapsed_bkg, Cube.flux

    