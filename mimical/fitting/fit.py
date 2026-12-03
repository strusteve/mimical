import numpy as np
import matplotlib.pyplot as plt
import corner
from nautilus import Sampler
import time
import os
import pandas as pd
import torch
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.linalg import cholesky, solve_triangular
from copy import deepcopy
from astropy.table import Table
from astropy.io import fits
from scipy.special import logsumexp

from ..priors.prior_handler import priorHandler
from ..plotting import plotting
from ..utils import filter_set
from ..utils import get_segmaps
from ..utils import dilute_segmaps
from ..utils import make_oversampling_table
from ..utils import Terminal
from ..models.submodels import Sersic
from ..models.imagemodel import ImageModel
from ..models import Kernels

torch.set_default_dtype(torch.float64)
dir_path = os.getcwd()
install_dir = os.path.dirname(os.path.realpath(__file__))
sextractor_dir = (install_dir + "/utils/sextractor_config").replace("/fitting",
                                                                    "")
tabledir = (install_dir + "/utils/oversampling_table").replace("/fitting", "")


class fit(object):
    """ Fit a singly- or multiply-imaged object with a 2D model.

    Parameters
    ----------

    id : str
        An ID for the fitting run. Only really used for output files.

    images : list
        List of 2D images with slices for each filter. Must be the same shape
        and pixel scale.

    filt_list : list
        A list of path strings to the filter transmission curve files,
        relative to the current working directory.

    psfs : list
        A list of PSF images with slices for each filter, normalised to one.

    mimical_prior : dict
        The user specified prior which set out the priors for the model
        parameters and passes information about whether to let these vary for
        each filter or whether they follow an order-specified polynomial
        relationship.

    submodel : mimical.submodel
        The mimical submodel used in sampling. Currently only 'Sersic' is
        supported.

    se_clean : bool
        Whether or not to let SourceExtractor clean the input images of
        contaminants. Must allow 'sex' command via terminal.

    se_maxdist: str or float
        The distance after which the closest detected source is considered a
        contaminant. Necessary for images in which the target is undetected.

    dilute : bool
        Whether or not to apply a circular miminum filter over the
        contamination map to dilute it.

    dilute_radius : int
        If dilute is 'True', apply minimim filter with radius 'dilute_radius'
        over the contamination map.
    """

    def __init__(self, id, images, filt_list, psfs, mimical_prior,
                 se_clean=False, se_maxdist=10,
                 dilute=True, dilute_radius=3, runtag='', rank=''):

        os.makedirs(dir_path + "/mimical_output/cats",
                    exist_ok=True)

        os.makedirs(dir_path + f"/mimical_output/models{runtag}",
                    exist_ok=True)

        os.makedirs(dir_path + f"/mimical_output/posteriors{runtag}",
                    exist_ok=True)

        # Set positional arguments
        self.id = id
        self.images = np.array((images))
        self.filt_list = filt_list
        if psfs is not None:
            self.psfs = np.array(([psfi/np.sum(psfi) for psfi in psfs]))
        else:
            self.psfs = psfs

        # Get the keys of all Mimical properties per filter
        self.mimical_prior = deepcopy(mimical_prior)
        self.mimical_keys = []
        self.submodels = []
        for key in mimical_prior.keys():
            if isinstance(mimical_prior[key], dict):
                for subkey in mimical_prior[key].keys():
                    if subkey == 'model':
                        self.submodels.append(mimical_prior[key][subkey])
                        del self.mimical_prior[key][subkey]
                    else:
                        self.mimical_keys.append(f"{key}:{subkey}")
            else:
                self.mimical_keys.append(key)

        # Set keyword arguments
        self.se_clean = se_clean
        self.runtag = runtag

        # Find the names and effective wavelengths of image filters
        self.filter_names = [x.split('/')[-1] for x in self.filt_list]
        filt_set = filter_set([dir_path+'/'+x for x in self.filt_list])
        self.wavs = (filt_set.eff_wavs / 1e4)

        # Set and run SourceExtractor if desired
        if se_clean:
            # 0=bg, 1=target, 2=contamination
            segmaps = get_segmaps(self.id,
                                  self.wavs,
                                  self.images,
                                  self.filter_names,
                                  se_maxdist,
                                  self.runtag)

            # 0 = sources, 1 = background
            self.bgmaps = [np.ones_like(sm)-(sm > 0) for sm in segmaps]
            if dilute:
                self.bgmaps = dilute_segmaps(self.bgmaps, dilute_radius)
            self.bgmaps = np.array((self.bgmaps))

            # 0=contamination, 1=target+background
            self.contmaps = [np.abs(sm - 2) for sm in segmaps]
            if dilute:
                contmaps_dil = dilute_segmaps(self.contmaps, dilute_radius)
                for i in range(len(self.contmaps)):
                    self.contmaps[i][contmaps_dil[i] == 0] = 0
                    self.contmaps[i][segmaps[i] == 1] = 1
                    self.contmaps[i][self.contmaps[i] != 0] = 1

            self.bgmaps = np.array((self.bgmaps))
            self.contmaps = np.array((self.contmaps))

        else:
            self.bgmaps = np.ones_like(self.images)
            self.contmaps = np.ones_like(self.images)

        # If inferring background, set
        if isinstance(self.mimical_prior['rms'], str):
            if self.mimical_prior['rms'] == "infer":
                infer_rms = []
                for i in range(len(self.filter_names)):
                    try:
                        rmsmap = fits.open(f"{dir_path}/mimical_output/"
                                           f"sextractor/rmsmaps{runtag}/{id}_"
                                           f"{self.filter_names[i]}.fits"
                                           )[0].data.astype(float)
                    except FileNotFoundError:
                        raise Exception("Must select se_clean=True to run"
                                        " RMS type 'Infer'.")
                    infer_rms.append(np.median(rmsmap))

                self.mimical_prior['rms'] = infer_rms

        # Initiate the prior handler object, used to parse and translate priors
        self.phandler = priorHandler(self.mimical_prior,
                                     self.mimical_keys,
                                     self.filter_names,
                                     self.wavs,
                                     self.images,
                                     self.runtag,
                                     self.id)
        self.sampler_prior_keys = self.phandler.keys

        # Code-timing interface
        self.calls = 0
        self.calltime = 0

        self.rank = rank

        self.last_cache_clear = -10

    @torch.inference_mode()
    def get_residuals(self, param_vec):
        """ Calculate the residuals between the data and model. """

        # Translate unit cube prior sample into Mimical prior sample
        reverted = self.phandler.revert(param_vec)

        # If using relationships, check bounds
        priors = (subprior for prior in self.mimical_prior.values()
                  for subprior in
                  (prior.values() if isinstance(prior, dict) else [prior]))

        for i, prior in enumerate(priors):
            if ((isinstance(prior, tuple)
                 and len(prior) > 1
                 and isinstance(prior[1], str)
                 and isinstance(prior[0], tuple))):
                lower, upper = prior[0]
                if np.any((reverted[:, i] < lower) | (reverted[:, i] > upper)):
                    print('Our-of-bound prior detected.')
                    return 'void', 'void', 'void'

        # Pull out model and mimical parameters
        n = np.sum(self.phandler.nsources)
        modelpars = reverted[:, :n]
        psfarr = reverted[:, n]
        bgarr = reverted[:, n + 1]
        rmsarr = reverted[:, n + 2]
        cpfarr = reverted[:, n + 3]
        widths = reverted[:, n + 4]

        # Override sampled parameters with spatial maps
        def prepare_array(value, original):

            if isinstance(value, (np.ndarray, list)):
                arr = np.asarray(value)
            else:
                arr = np.asarray(original)

            if arr.ndim == 1:
                arr = arr[:, None, None]

            return np.broadcast_to(arr, self.images.shape)

        bgarr, rmsarr, cpfarr = (
            prepare_array(self.mimical_prior[key], original)
            for key, original in zip(
                ('bg', 'rms', 'counts_per_flux'),
                (bgarr, rmsarr, cpfarr)))

        # Update the model for sampled parameters
        newpars = torch.tensor(modelpars)
        newpsfpas = torch.tensor(psfarr)
        self.image_models.update_parameters(newpars, newpsfpas)

        # Update oversampling if 'auto' is chosen
        if isinstance(self.oversample, str):
            if self.oversample == 'auto':
                autosamp, autorad = self.automatic_oversampling()
                self.image_models.update_oversampling(oversample=autosamp,
                                                      oversample_radii=autorad)

        # Discretize model to grid
        source_model = self.image_models.render()
        source_model = source_model.cpu()
        source_model = source_model.to(dtype=torch.get_default_dtype()).numpy()

        # Add the sky background
        model = source_model + bgarr

        if not np.all(np.isfinite(model)):
            return 'void', 'void', 'void'

        if np.any(~np.isfinite(cpfarr)) or np.any(cpfarr <= 0):
            return 'void', 'void', 'void'

        if np.any(~np.isfinite(rmsarr)) or np.any(rmsarr < 0):
            return 'void', 'void', 'void'

        sigma = np.sqrt(
            rmsarr**2 + np.maximum(source_model, 0.0) / cpfarr)

        # Calculate the filter specific likelihood and add to total
        residuals = (self.images - model)
        residuals[self.contmaps == 0.] = 0.

        return residuals, sigma, widths

    def lnlike(self, param_vec):
        """ Returns the log-likelihood for a given parameter vector. """

        t0 = time.time()

        residuals, sigma, widths = self.get_residuals(param_vec)
        if isinstance(residuals, str):
            return -np.inf

        total_like = 0.0

        for i in range(len(self.wavs)):

            # Get per-filter values
            r = residuals[i]
            sig = sigma[i]
            w = widths[i]

            if not np.all(np.isfinite(r)):
                return -np.inf
            if not np.isfinite(w) or w <= 0:
                return -np.inf

            # Combined correlated noise standard deviation
            if np.any(sig <= 0) or not np.all(np.isfinite(sig)):
                return -np.inf

            # One-dimensional triangular correlation matrices
            ny, nx = r.shape

            if ny == nx:
                x = np.arange(nx)
                Rx = self.corrkernel(x, w)
                Ry = Rx

                # Cholesky factorisation
                Lx = cholesky(Rx, lower=True, check_finite=False)
                Ly = Lx

            else:
                x = np.arange(nx)
                y = np.arange(ny)
                Rx = self.corrkernel(x, w)
                Ry = self.corrkernel(y, w)

                # Cholesky factorisation
                Lx = cholesky(Rx, lower=True, check_finite=False)
                Ly = cholesky(Ry, lower=True, check_finite=False)

            # Standardise residuals
            U = r / sig

            # Whiten along both axes
            V = solve_triangular(Ly, U, lower=True, check_finite=False)
            V = solve_triangular(Lx, V.T, lower=True, check_finite=False).T

            # Term 1: quadratic form
            quadratic = np.sum(V**2)

            # Identify unmasked pixels
            mask = self.contmaps[i] != 0

            # Term 2: log determinant
            if ny == nx:
                logdet = (2.0 * np.sum(np.log(sig[mask]))
                          + 4.0 * nx * np.sum(np.log(np.diag(Lx))))
            else:
                logdet = (2.0 * np.sum(np.log(sig[mask]))
                          + 2.0 * nx * np.sum(np.log(np.diag(Ly)))
                          + 2.0 * ny * np.sum(np.log(np.diag(Lx))))

            # Term 3: Gaussian normalisation
            N = np.count_nonzero(mask)
            norm = N * np.log(2.0 * np.pi)

            total_like += -0.5 * (quadratic + logdet + norm)

        self.calls += 1

        if self.image_models.device.type == "mps":

            allocated = torch.mps.driver_allocated_memory()
            recommended = torch.mps.recommended_max_memory()

            fraction = allocated / recommended

            if (fraction > 0.50 or
                    (fraction > 0.25 and
                     self.calls - self.last_cache_clear >= 10)):

                torch.mps.synchronize()
                torch.mps.empty_cache()

                self.last_cache_clear = self.calls

        return total_like

    def run(self, n_live=1000, pool=None, oversample=None,
            oversample_bl=None, oversample_radii=None,
            model_device=torch.device('cpu'),
            verbose=True, verbose_sampler=True,
            timeout=np.inf, rotmethod='interpolation',
            corrkernel=Kernels.triang, auto_nref=10000,
            auto_tol=0.001, dt=torch.float32):
        """ Run the sampler and save results.

        Parameters
        ----------

        n_live : int
            Number of live points in nested sampling algorithm.

        pool : none or int
            Number of cores to parallelise likelihood calculations to.

        oversample : int or list
            Oversample factor for the entire image or annuli defined by
            oversample radii.

        oversample_bl : int
            Width of box about image center to oversample within.

        oversample_radii : int or list
            Radii in which to oversample.

        gpu_acceleration : boolean
            Whether or not to accelerate the model generation onto the first
            available GPU, compatable with apple silicon.

        verbose : bool
            Display Mimical fitting configuration and results.

        verbose_sampler : bool
            Whether or not to have verbose output from the Nautilus sampler.
        """

        terminal = Terminal(enabled=verbose)

        terminal.section(f"Mimical | Setup for {self.id}",
                         {"Number of images": len(self.wavs),
                          "Image dimensions": (f"{self.images.shape[1]} x "
                                               f"{self.images.shape[2]} px"),
                          "Submodel parameters": self.phandler.nsources,
                          "Total parameters": self.phandler.nparam,
                          "Sampling dimensionality": self.phandler.ndim,
                          "Model device": model_device,
                          "Oversampling": oversample,
                          "Sampler pool": pool})

        # Set oversampling and find accelerator platform if available.
        self.oversample = oversample
        self.oversample_bl = oversample_bl
        self.oversample_radii = oversample_radii
        self.corrkernel = corrkernel

        # Define dummy models in each filter which are updated during sampling
        if self.psfs is not None:
            psf_accel = torch.tensor(self.psfs)
        else:
            psf_accel = self.psfs

        self.image_models = ImageModel(torch.arange(self.images.shape[2]),
                                       torch.arange(self.images.shape[1]),
                                       self.submodels,
                                       psf=psf_accel,
                                       oversample=self.oversample,
                                       oversample_bl=self.oversample_bl,
                                       oversample_radii=self.oversample_radii,
                                       rotmethod=rotmethod,
                                       device=model_device,
                                       dt=dt)

        # Load automatic oversampling table if auto
        if isinstance(self.oversample, str):
            if self.oversample == 'auto':

                if not os.path.isfile(tabledir +
                                      f'/automatic_oversampling_'
                                      f'{auto_nref}_{auto_tol}.fits'):
                    make_oversampling_table(ImageModel, Sersic,
                                            nref=auto_nref, tol=auto_tol)

                r_tab1 = Table.read(tabledir +
                                    f'/automatic_oversampling_'
                                    f'{auto_nref}_{auto_tol}.fits',
                                    hdu="RADII_1")
                r_tab1_data = np.column_stack([r_tab1[col]
                                               for col in r_tab1.colnames
                                               if col != "Reff\\n"])
                r_tab2 = Table.read(tabledir +
                                    f'/automatic_oversampling_'
                                    f'{auto_nref}_{auto_tol}.fits',
                                    hdu="RADII_2")
                r_tab2_data = np.column_stack([r_tab2[col]
                                               for col in r_tab2.colnames
                                               if col != "Reff\\n"])
                r_tab3 = Table.read(tabledir +
                                    f'/automatic_oversampling_'
                                    f'{auto_nref}_{auto_tol}.fits',
                                    hdu="RADII_3")
                r_tab3_data = np.column_stack([r_tab3[col]
                                               for col in r_tab3.colnames
                                               if col != "Reff\\n"])

                n_tab1 = Table.read(tabledir +
                                    f'/automatic_oversampling_'
                                    f'{auto_nref}_{auto_tol}.fits',
                                    hdu="FACTOR_1")
                n_tab1_data = np.column_stack([n_tab1[col]
                                               for col in n_tab1.colnames
                                               if col != "Reff\\n"])
                n_tab2 = Table.read(tabledir +
                                    f'/automatic_oversampling_'
                                    f'{auto_nref}_{auto_tol}.fits',
                                    hdu="FACTOR_2")
                n_tab2_data = np.column_stack([n_tab2[col]
                                               for col in n_tab2.colnames
                                               if col != "Reff\\n"])
                n_tab3 = Table.read(tabledir +
                                    f'/automatic_oversampling_'
                                    f'{auto_nref}_{auto_tol}.fits',
                                    hdu="FACTOR_3")
                n_tab3_data = np.column_stack([n_tab3[col]
                                               for col in n_tab3.colnames
                                               if col != "Reff\\n"])

                r_arr = r_tab1['Reff\\n'].data
                n_arr = [float(r) for r in r_tab1.colnames[1:]]

                self.radii_interpolator_1 = RGI((r_arr, n_arr),
                                                r_tab1_data,
                                                method='linear')
                self.radii_interpolator_2 = RGI((r_arr, n_arr),
                                                r_tab2_data,
                                                method='linear')
                self.radii_interpolator_3 = RGI((r_arr, n_arr),
                                                r_tab3_data,
                                                method='linear')
                self.factor_interpolator_1 = RGI((r_arr, n_arr),
                                                 n_tab1_data,
                                                 method='linear')
                self.factor_interpolator_2 = RGI((r_arr, n_arr),
                                                 n_tab2_data,
                                                 method='linear')
                self.factor_interpolator_3 = RGI((r_arr, n_arr),
                                                 n_tab3_data,
                                                 method='linear')

        # Define posterior output path
        posterior_path = (dir_path + f'/mimical_output/'
                          f'posteriors{self.runtag}/{self.id}.fits')
        self.sampling_time = None
        self.posterior_loaded = os.path.isfile(posterior_path)

        # Check if a posterior already exists
        if self.posterior_loaded:

            posterior = Table.read(posterior_path)

            self.raw_points = np.column_stack([
                posterior[key] for key in self.sampler_prior_keys])

            self.raw_log_l = np.asarray(posterior['logL'])
            self.raw_log_w = np.asarray(posterior['logW'])
            self.success = bool(posterior.meta['SUCCESS'])

        else:

            # Set the sampler prior
            sampler = Sampler(self.phandler.sampler_prior,
                              self.lnlike,
                              n_live=n_live,
                              pool=pool,
                              n_dim=self.phandler.ndim)

            t0 = time.time()

            self.success = sampler.run(verbose=verbose_sampler,
                                       timeout=timeout * 60)

            self.sampling_time = (time.time() - t0) / 60

            # Retrieve the complete weighted posterior
            (self.raw_points,
             self.raw_log_w,
             self.raw_log_l) = sampler.posterior()

            # Save the complete weighted posterior
            posterior = Table(self.raw_points,
                              names=list(self.sampler_prior_keys))

            posterior['logL'] = self.raw_log_l
            posterior['logW'] = self.raw_log_w
            posterior.meta['SUCCESS'] = bool(self.success)

            posterior.write(posterior_path, overwrite=True)

        # Normalise posterior weights
        self.weights = np.exp(
            self.raw_log_w - logsumexp(self.raw_log_w))

        # Calculate weight-based effective sample size
        self.n_eff = 1.0 / np.sum(self.weights**2)

        # Identify maximum-likelihood sample before resampling
        self.maxL_sample = self.raw_points[np.argmax(self.raw_log_l)]

        # Generate equally weighted posterior for downstream methods
        n_post = 10000

        indices = np.random.choice(self.raw_points.shape[0],
                                   size=n_post,
                                   replace=True,
                                   p=self.weights)

        self.samples = self.raw_points[indices]
        self.log_l = self.raw_log_l[indices]

        terminal.section(f"Mimical | Results for {self.id}",
                         {"Status": ("Complete"
                                     if self.success
                                     else "Incomplete"),
                          "Sampling time": (f"{self.sampling_time:.2f} min"
                                            if self.sampling_time is not None
                                            else "N/A"),
                          "Effective samples": f"{self.n_eff:,.1f}",
                          "Posterior": ("Loaded"
                                        if self.posterior_loaded
                                        else "Saved"),
                          "Posterior file": os.path.basename(posterior_path)})

    def calc_chisq(self, param_vec):
        """ Calculates the Chisq value for the given parameter vector. """

        residuals, sigma, widths = self.get_residuals(param_vec)
        if isinstance(residuals, str):
            return np.nan, np.nan

        total_chisq = 0.0

        for i in range(len(self.wavs)):

            # Get per-filter values
            r = residuals[i]
            sig = sigma[i]
            w = widths[i]
            if not np.isfinite(w) or w <= 0:
                return np.nan, np.nan

            if np.any(sig <= 0) or not np.all(np.isfinite(sig)):
                return np.nan, np.nan

            if not np.all(np.isfinite(r)):
                return np.nan, np.nan

            # One-dimensional triangular correlation matrices
            ny, nx = r.shape

            if ny == nx:
                x = np.arange(nx)
                Rx = self.corrkernel(x, w)
                Ry = Rx

                # Cholesky factorisation
                Lx = cholesky(Rx, lower=True, check_finite=False)
                Ly = Lx

            else:
                x = np.arange(nx)
                y = np.arange(ny)
                Rx = self.corrkernel(x, w)
                Ry = self.corrkernel(y, w)

                # Cholesky factorisation
                Lx = cholesky(Rx, lower=True, check_finite=False)
                Ly = cholesky(Ry, lower=True, check_finite=False)

            # Standardise residuals
            U = r / sig

            # Whiten along both axes
            V = solve_triangular(Ly, U, lower=True, check_finite=False)
            V = solve_triangular(Lx, V.T, lower=True, check_finite=False).T

            # Term 1: quadratic form
            quadratic = np.sum(V**2)

            total_chisq += quadratic

        return total_chisq, np.count_nonzero(self.contmaps)

    def automatic_oversampling(self):
        """Determine oversampling requirements for each filter."""

        if not isinstance(self.submodels[0], Sersic):
            raise ValueError(
                "Automatic oversampling requires a primary Sérsic profile."
            )

        r_eff = self.submodels[0].r_eff.cpu()
        n = self.submodels[0].n.cpu()

        coords = np.array((r_eff, n)).T

        radii_1 = self.radii_interpolator_1(coords)
        radii_2 = self.radii_interpolator_2(coords)
        radii_3 = self.radii_interpolator_3(coords)

        factor_1 = self.factor_interpolator_1(coords)
        factor_2 = self.factor_interpolator_2(coords)
        factor_3 = self.factor_interpolator_3(coords)

        # Retain individual configurations for each filter
        radii = np.vstack([radii_1, radii_2, radii_3]).T
        factors = np.ceil(np.vstack([factor_1,
                                     factor_2,
                                     factor_3]).T).astype(int)

        return factors.tolist(), radii.tolist()

    def save_output(self, save_catalogue=True,
                    save_model=True, save_plots=True):

        if save_catalogue:
            self.save_catalogue()

        if save_model:
            self.save_model()

        if save_plots:
            self.save_plots()

    def save_catalogue(self):

        chisq, numd = self.calc_chisq(self.maxL_sample)

        # Save sampler values
        quan = np.percentile(self.samples, q=(16, 50, 84), axis=0)
        dic = {"id": self.id}
        for i in range(len(self.sampler_prior_keys)):
            key = list(self.sampler_prior_keys)[i]
            dic[key + "_16"] = [quan[0, i]]
            dic[key + "_50"] = [quan[1, i]]
            dic[key + "_84"] = [quan[2, i]]
        dic['chisq'] = chisq
        dic['numd'] = numd
        dic['red_chisq'] = chisq / (numd-self.phandler.ndim)
        dic['success'] = self.success
        df1 = pd.DataFrame(dic)

        # Save per filter values
        samp_filt = np.apply_along_axis(lambda p:
                                        self.phandler.revert(p).flatten(), 1,
                                        self.samples)
        samp_filt = samp_filt.reshape(self.samples.shape[0], len(self.wavs),
                                      np.sum(self.phandler.nsources)+5)
        quan = np.percentile(samp_filt, q=(16, 50, 84), axis=0)
        dic = {"id": self.id}
        for j in range(len(self.wavs)):
            for i in range(len(self.mimical_keys)):
                key = list(self.mimical_keys)[i]
                dic[key + "_" + self.filter_names[j] + "_16"] = [quan[0, j, i]]
                dic[key + "_" + self.filter_names[j] + "_50"] = [quan[1, j, i]]
                dic[key + "_" + self.filter_names[j] + "_84"] = [quan[2, j, i]]
        dic['chisq'] = chisq
        dic['numd'] = numd
        dic['red_chisq'] = chisq / (numd-self.phandler.ndim)
        dic['success'] = self.success
        df2 = pd.DataFrame(dic)

        # Define catalogue output directory
        cat_dir = os.path.join(dir_path, 'mimical_output', 'cats')
        os.makedirs(cat_dir, exist_ok=True)

        # If not part of a catalogue fit, save individual results
        if self.runtag == '':

            df1.to_csv(os.path.join(cat_dir, f'{self.id}.csv'),
                       index=False)

            if len(self.wavs) > 1:
                df2.to_csv(os.path.join(cat_dir, f'{self.id}_perfilter.csv'),
                           index=False)

        # If part of a catalogue fit, update or append results
        else:

            def update_catalogue(df, path):
                """Create or update a catalogue using unique object IDs."""

                df = df.copy()
                df['id'] = df['id'].astype(str)

                if os.path.isfile(path):
                    existing = pd.read_csv(path, dtype={'id': str})

                    # Remove existing entries for the current object
                    existing = existing[~existing['id'].isin(df['id'])]

                    # Append updated measurements
                    df = pd.concat([existing, df], ignore_index=True)

                df.to_csv(path, index=False)

            # Define catalogue filenames
            basename = f'{self.runtag}{self.rank}'.lstrip('/')

            update_catalogue(df1, os.path.join(cat_dir, f'{basename}.csv'))

            if len(self.wavs) > 1:
                update_catalogue(df2,
                                 os.path.join(cat_dir,
                                              f'{basename}_perfilter.csv'))

    def save_model(self):

        # Save best model image for each filter
        param_vec = self.phandler.revert(self.maxL_sample)
        pars = param_vec[:, :np.sum(self.phandler.nsources)]
        psfarr = param_vec[:, np.sum(self.phandler.nsources)]
        self.image_models.update_parameters(torch.tensor(pars),
                                            torch.tensor(psfarr))

        # Update oversampling if 'auto' is chosen
        if isinstance(self.oversample, str):
            if self.oversample == 'auto':
                autosamp, autorad = self.automatic_oversampling()
                self.image_models.update_oversampling(oversample=autosamp,
                                                      oversample_radii=autorad)

        best_models = self.image_models.render().cpu().numpy()
        for i in range(len(self.wavs)):
            hdu = fits.PrimaryHDU(best_models[i])
            hdu.writeto(dir_path+f'/mimical_output/models{self.runtag}/'
                        f'{self.id}_{self.filter_names[i]}_best_model.fits',
                        overwrite=True)

    def save_plots(self):

        plot_dir = os.path.join(dir_path, f"mimical_output/plots{self.runtag}")

        for subdir in ("summary_plots",
                       "corner_plots",
                       "error_plots",
                       "trend_plots"):
            os.makedirs(os.path.join(plot_dir, subdir), exist_ok=True)

        # Plot and save the corner plot
        mask = self.phandler.smask
        if self.success:
            range = np.repeat(0.999, np.sum(mask))
            corner.corner(self.samples.T[mask].T,
                          bins=20,
                          labels=np.array(self.sampler_prior_keys)[mask],
                          color='black',
                          plot_datapoints=False,
                          range=range,
                          quiet=True)
            plt.savefig(dir_path+f'/mimical_output/plots{self.runtag}/'
                        f'corner_plots/{self.id}_corner.pdf',
                        bbox_inches='tight',
                        transparent=True)

        # Plot and save the maxL fit
        if isinstance(self.oversample, str):
            if self.oversample == 'auto':
                reverted = self.phandler.revert(self.maxL_sample)
                modelpars = reverted[:, :np.sum(self.phandler.nsources)]
                psfarr = reverted[:, np.sum(self.phandler.nsources)]
                newpars = torch.tensor(modelpars)
                newpsfpas = torch.tensor(psfarr)
                self.image_models.update_parameters(newpars, newpsfpas)
                res = self.automatic_oversampling()
                oversample, oversample_radii = res
        else:
            oversample = self.oversample
            oversample_radii = self.oversample_radii

        plotting.plot_best(self.images, self.wavs, self.image_models,
                           self.maxL_sample,
                           self.phandler, self.filter_names,
                           self.contmaps, oversample,
                           self.oversample_bl, oversample_radii)
        plt.savefig(dir_path+f'/mimical_output/plots{self.runtag}/'
                    f'summary_plots/{self.id}_fit_summary.pdf',
                    bbox_inches='tight', dpi=1000,
                    transparent=True)

        # Plot the trends with wavelength if multiband fit
        if len(self.wavs) > 1:
            plotting.plot_trends(self.wavs, self.samples, self.mimical_prior,
                                 self.phandler, self.mimical_keys)
            plt.savefig(dir_path+f'/mimical_output/plots{self.runtag}/'
                        f'trend_plots/{self.id}_trends.pdf',
                        bbox_inches='tight',
                        transparent=True)

        # Plot the errors used in fitting
        plotting.plot_errors(self.images, self.wavs, self.mimical_prior,
                             self.image_models,
                             self.maxL_sample,
                             self.phandler, self.filter_names,
                             self.contmaps)
        plt.savefig(dir_path+f'/mimical_output/plots{self.runtag}/'
                    f'error_plots/{self.id}_errors.pdf',
                    bbox_inches='tight', dpi=300,
                    transparent=True)

        plt.close('all')
