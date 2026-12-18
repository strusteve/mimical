import math
import numpy as np
import matplotlib.pyplot as plt
import corner
import time
import os
import warnings
import pandas as pd
import torch
from copy import deepcopy
from astropy.table import Table
from astropy.io import fits
from scipy.special import logsumexp

from ..priors.prior_handler import PriorHandler
from ..priors.distributions import Prior
from ..plotting import plotting
from ..utils import effective_wavelengths
from ..utils import get_segmaps
from ..utils import dilute_segmaps
from ..utils import Terminal
from ..models.imagemodel import ImageModel
from ..models.submodels import Point
from ..models import Kernels
from .likelihood import Likelihood
from .sampler import nested, nuts

torch.set_default_dtype(torch.float64)
dir_path = os.getcwd()


def add_to_catalogue(row, path):
    """ Add a one-row table to the catalogue at path, replacing any
    earlier row of the same object. """

    if os.path.isfile(path):
        catalogue = pd.read_csv(path, dtype={'id': str})
        catalogue = catalogue[catalogue['id'] != row['id'].iloc[0]]
        row = pd.concat([catalogue, row], ignore_index=True)
    row.to_csv(path, index=False)


def _prior_range(value):
    """ Lowest and highest values a mimical prior entry allows: the bounds
    of a Prior (its 0.1 and 99.9 percentiles if unbounded), the widest
    bounds of a per-filter list of Priors, the bounds of a relationship
    tuple, or the range of fixed values. """

    if isinstance(value, (list, tuple)) and \
            any(isinstance(v, Prior) for v in value):
        ranges = [_prior_range(v) for v in value]
        return min(r[0] for r in ranges), max(r[1] for r in ranges)
    if isinstance(value, Prior):
        lo, hi = value([0.0, 1.0]).tolist()
        if not math.isfinite(lo):
            lo = float(value(1e-3))
        if not math.isfinite(hi):
            hi = float(value(1 - 1e-3))
        return lo, hi
    if isinstance(value, tuple):
        return tuple(value[0])
    values = np.asarray(value, dtype=float)
    return float(values.min()), float(values.max())


def _ordered_prior(mimical_prior):
    """ The prior in the order the rest of mimical assumes: the sources
    first, each with 'model' and then its submodel's parameters in the
    order of param_names, followed by psf_pa, bg, rms, counts_per_flux and
    correlation_width. Raises an error for missing or unknown keys. """

    others = ['psf_pa', 'bg', 'rms', 'counts_per_flux', 'correlation_width']
    sources = [k for k in mimical_prior
               if 'source' in k and isinstance(mimical_prior[k], dict)]
    unknown = [k for k in mimical_prior if k not in sources + others]
    missing = [k for k in others if k not in mimical_prior]
    if unknown or missing or not sources:
        raise ValueError(f"mimical_prior needs at least one source dict "
                         f"(a key containing 'source') and "
                         f"the keys {others}; missing {missing}, unknown "
                         f"{unknown}.")

    ordered = {}
    for key in sources:
        source = mimical_prior[key]
        if 'model' not in source:
            raise ValueError(f"{key} needs a 'model' entry.")
        names = source['model'].param_names
        if set(source) != set(names) | {'model'}:
            raise ValueError(f"{key} must have 'model' and exactly the "
                             f"parameters {names}.")
        ordered[key] = {'model': source['model'],
                        **{name: source[name] for name in names}}
    for key in others:
        ordered[key] = mimical_prior[key]
    return ordered


def _per_filter(value):
    """ A list with one entry per filter: a list or tuple as given, the
    first axis of a 3D array, or a single 2D array or string for one
    filter. """
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str) or np.ndim(value) == 2:
        return [value]
    return list(value)


def _in_order(value, order):
    """ A prior or option value with its per-filter entries in the given
    order of the filters: a list or tuple with one entry per filter (not a
    wavelength relationship), or an array with one value or map per filter.
    Anything else applies to every filter and is returned as given. """

    n = len(order)
    relationship = isinstance(value, tuple) and len(value) > 1 and \
        value[1] in ('polynomial', 'power-law')
    if isinstance(value, (list, tuple)) and len(value) == n \
            and not relationship:
        return type(value)(value[i] for i in order)
    if isinstance(value, np.ndarray) and value.ndim in (1, 3) \
            and len(value) == n:
        return value[order]
    return value


class Fit(Likelihood):
    """ Fit a singly- or multiply-imaged object with a 2D model.

    Parameters
    ----------

    id : str
        An ID for the fitting run. Only really used for output files.

    images : 2D array, or list of 2D arrays
        The image of one filter, or of each filter, all of the same shape
        and pixel scale.

    filt_list : str, or list of str
        Path to the filter transmission curve file of each image, relative
        to the current working directory.

    psfs : 2D array, or list of 2D arrays
        The PSF of each image (odd height and width, centred on the central
        pixel), of any size, at the pixel scale given by psf_oversample.

    Every per-filter input (here, in the PSF options and in the prior) is
    given in the same order, any order: they are all sorted by the
    filters' effective wavelengths (see _in_order).

    psf_pixel_box : bool
        Whether the PSFs contain the average over an image pixel, as
        empirical PSFs do at any sampling. If True (default), the model is
        not integrated over the pixels a second time (see ImageModel). Set
        False for PSFs without it (e.g. simulated PSFs), or with
        oversample=None.

    psf_cutoff : float, list of floats or None
        Diffraction limit D / lambda of each PSF in cycles per image pixel
        (one value for all filters, or one per filter). If given, PSF power
        above it is removed (see models.psf.remove_noise_floor): the noise
        floor of empirical PSFs makes sub-pixel shifts ambiguous, which
        biases bright compact sources. For JWST with 0.03" pixels,
        0.945 / (pivot wavelength in microns). None (default) uses the
        PSFs as given.

    psf_oversample : float or list of floats
        PSF pixels per image pixel (one value for all filters, or one per
        filter): 1 (default) for PSFs at the image's pixel scale, e.g. 4
        for a PSF sampled 4 times more finely. Filters whose PSF is
        undersampled at the image's pixel scale (e.g. JWST's
        short-wavelength filters at 0.03") need a finer PSF, sampled at or
        above Nyquist, so that the aliasing of the image is modelled (see
        ImageModel.psf_convolve).

    mimical_prior : dict
        The user specified prior which set out the priors for the model
        parameters and passes information about whether to let these vary for
        each filter or whether they follow an order-specified polynomial
        relationship.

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

    runtag : str
        Suffix for the output folders of this run.

    rank : str
        Label of the process fitting this object (used when fitting a
        catalogue in parallel).
    """

    def __init__(self, id, images, filt_list, psfs, mimical_prior,
                 psf_pixel_box=True, psf_cutoff=None, se_clean=False,
                 se_maxdist=10, dilute=True, dilute_radius=3, runtag='',
                 rank='', psf_oversample=1):

        for folder in ("cats", f"models{runtag}", f"posteriors{runtag}"):
            os.makedirs(f"{dir_path}/mimical_output/{folder}", exist_ok=True)

        # Set positional arguments: one entry per filter
        self.id = id
        images = _per_filter(images)
        filt_list = _per_filter(filt_list)
        psfs = None if psfs is None else _per_filter(psfs)
        if len(filt_list) != len(images) or (
                psfs is not None and len(psfs) != len(images)):
            raise ValueError("Give one filter curve and one PSF per image.")

        # Put every per-filter input in order of increasing wavelength
        wavs = effective_wavelengths([f"{dir_path}/{x}" for x in filt_list])
        order = np.argsort(wavs, kind='stable')
        self.wavs = wavs[order] / 1e4
        self.images = np.array([images[i] for i in order])
        self.filt_list = [filt_list[i] for i in order]
        self.psfs = None if psfs is None else [psfs[i] for i in order]
        self.psf_oversample = _in_order(psf_oversample, order)
        self.psf_cutoff = _in_order(psf_cutoff, order)
        self.psf_pixel_box = psf_pixel_box
        mimical_prior = {
            key: ({k: _in_order(v, order) for k, v in value.items()}
                  if isinstance(value, dict) else _in_order(value, order))
            for key, value in mimical_prior.items()}

        # The submodels, and the prior without them; mimical_keys names the
        # model parameter columns ('source_1:mag', ..., 'psf_pa', ...)
        mimical_prior = _ordered_prior(mimical_prior)
        self.mimical_prior = deepcopy(mimical_prior)
        self.mimical_keys = []
        self.submodels = []
        for key, prior in self.mimical_prior.items():
            if isinstance(prior, dict):
                self.submodels.append(mimical_prior[key]['model'])
                del prior['model']
                self.mimical_keys += [f"{key}:{sub}" for sub in prior]
            else:
                self.mimical_keys.append(key)

        # Set keyword arguments
        self.se_clean = se_clean
        self.runtag = runtag

        # The names of the image filters
        self.filter_names = [x.split('/')[-1] for x in self.filt_list]

        # Set and run SourceExtractor if desired
        if se_clean:
            # 0=bg, 1=target, 2=contamination
            segmaps = get_segmaps(self.id,
                                  self.wavs,
                                  self.images,
                                  self.filter_names,
                                  se_maxdist,
                                  self.runtag)

            # 0=contamination, 1=target+background
            self.contmaps = [np.abs(sm - 2) for sm in segmaps]
            if dilute:
                contmaps_dil = dilute_segmaps(self.contmaps, dilute_radius)
                for i in range(len(self.contmaps)):
                    self.contmaps[i][contmaps_dil[i] == 0] = 0
                    self.contmaps[i][segmaps[i] == 1] = 1
                    self.contmaps[i][self.contmaps[i] != 0] = 1

            self.contmaps = np.array(self.contmaps)

        else:
            self.contmaps = np.ones_like(self.images)

        # rms='infer': the median of SourceExtractor's RMS map in each filter
        rms = self.mimical_prior['rms']
        if isinstance(rms, str) and rms == "infer":
            infer_rms = []
            for filter_name in self.filter_names:
                try:
                    rmsmap = fits.open(f"{dir_path}/mimical_output/"
                                       f"sextractor/rmsmaps{runtag}/{id}_"
                                       f"{filter_name}.fits"
                                       )[0].data.astype(float)
                except FileNotFoundError:
                    raise Exception("Must select se_clean=True to run"
                                    " RMS type 'Infer'.")
                infer_rms.append(np.median(rmsmap))

            self.mimical_prior['rms'] = infer_rms

        # Initiate the prior handler object, used to parse and translate priors
        self.phandler = PriorHandler(self.mimical_prior,
                                     self.mimical_keys,
                                     self.filter_names,
                                     self.wavs)
        self.sampler_prior_keys = self.phandler.keys

        self.rank = rank

        # Likelihood calls, for clearing the MPS memory cache (see
        # Likelihood.nested_log_likelihood)
        self.calls = 0
        self.last_cache_clear = -10

        self._setup_likelihood()

    def setup_model(self, oversample='auto', oversample_bl=None,
                    oversample_radii=None, model_device=torch.device('cpu'),
                    rotmethod='bicubic', corrkernel=Kernels.matern52,
                    dt=torch.float64, core_cap=24., core_fade_width=20.):
        """ Build the image model and likelihood settings used by
        nested_log_likelihood and nuts_log_posterior. Called by
        run_nested() and run_nuts(). For a differentiable model use
        rotmethod='bicubic' or 'fourier', and oversample='auto' if there
        are point sources. """

        self.corrkernel = corrkernel

        # The image model of every filter, updated during sampling
        ellip_max = (self.check_auto_range(core_cap, core_fade_width)
                     if oversample == 'auto' else 0.8)

        self.image_models = ImageModel(torch.arange(self.images.shape[2]),
                                       torch.arange(self.images.shape[1]),
                                       self.submodels,
                                       psf=self.psfs,
                                       psf_oversample=self.psf_oversample,
                                       psf_pixel_box=self.psf_pixel_box,
                                       psf_cutoff=self.psf_cutoff,
                                       oversample=oversample,
                                       oversample_bl=oversample_bl,
                                       oversample_radii=oversample_radii,
                                       rotmethod=rotmethod,
                                       device=model_device,
                                       dt=dt,
                                       ellip_max=ellip_max,
                                       core_cap=core_cap,
                                       core_fade_width=core_fade_width)

    def check_auto_range(self, core_cap=24., core_fade_width=20.):
        """ The largest ellipticity the priors allow, which sizes the FFT
        grid for the 'auto' method (see models.auto_render), with a warning
        if the priors go beyond the range in which the default core was
        tested.

        Accuracy with the default core_cap and core_fade_width: the
        PSF-convolved image differs from the exact one by a fraction
        eps <= 1e-6 (root-sum-square over the image) for Sersic profiles
        with r_eff 0.1-30 pixels, n 0.1-10 and ellip <= 0.8, centred
        anywhere, for any PSF sampled at or above Nyquist. For any noise,
        this biases each parameter by at most eps x S/N standard
        deviations, where S/N is the source's total S/N (computed with the
        smallest pixel noise if it varies). Larger sources need a larger
        core_cap and core_fade_width. """

        ellip_max = 0.0
        for name, source in self.mimical_prior.items():
            if not isinstance(source, dict) or 'ellip' not in source:
                continue
            ellip_high = _prior_range(source['ellip'])[1]
            ellip_max = max(ellip_max, ellip_high)
            if ellip_high >= 0.99:
                raise ValueError(f"{name}: the 'auto' method needs an "
                                 "ellip prior below 0.99.")

            if (core_cap, core_fade_width) != (24., 20.) or \
                    'n' not in source or 'r_eff' not in source:
                continue
            n_low, n_high = _prior_range(source['n'])
            r_eff_high = _prior_range(source['r_eff'])[1]
            if n_low < 0.1 or n_high > 10 or r_eff_high > 30 or \
                    ellip_high > 0.8:
                warnings.warn(
                    f"{name}: the priors allow profiles (n {n_low:.2g}-"
                    f"{n_high:.2g}, r_eff up to {r_eff_high:.2g}, ellip "
                    f"up to {ellip_high:.2g}) outside the range n 0.1-10, "
                    "r_eff <= 30 pixels, ellip <= 0.8 for which the "
                    "default core was tested. Consider narrower priors, "
                    "or a larger core_cap and core_fade_width.")

        return max(ellip_max, 1e-3)

    def run(self, sampler, **kwargs):
        """ Fit with sampler='nested' (nested sampling, see run_nested)
        or 'nuts' (No-U-Turn sampling, see run_nuts); kwargs are passed
        on to that method. """

        if sampler not in ('nested', 'nuts'):
            raise ValueError("sampler must be 'nested' or 'nuts'.")
        getattr(self, f"run_{sampler}")(**kwargs)

    def run_nested(self, n_live=1000, pool=None, oversample='auto',
                   oversample_bl=None, oversample_radii=None,
                   model_device=torch.device('cpu'),
                   verbose=True, verbose_sampler=True,
                   timeout=np.inf, rotmethod='bicubic',
                   corrkernel=Kernels.matern52, dt=torch.float64,
                   core_cap=24., core_fade_width=20.):
        """ Sample the posterior with nested sampling and save
        results. See run_nuts for the gradient-based alternative.

        Parameters
        ----------

        n_live : int
            Number of live points for nested sampling.

        pool : none or int
            Number of cores to parallelise likelihood calculations to.

        oversample : 'auto', int, list or None
            Pixel integration (see models.ImageModel): 'auto' (default)
            renders each source exactly near its centre and with
            Gauss-Legendre points elsewhere (see check_auto_range for its
            accuracy); an integer oversamples the entire image (or a
            centred box of side oversample_bl), a list of integer factors
            the annuli of oversample_radii, and None samples pixel centres.

        oversample_bl : int
            Width of box about image center to oversample within.

        oversample_radii : list
            Outer radii (pixels, increasing) of the annuli about each
            source's mean centre across filters, oversampled by the
            factors in oversample (a list of the same length); the same in
            every filter.

        model_device, dt : torch.device, torch.dtype
            Device and precision the model images are rendered in (see
            run_nuts). Default float64; torch.float32 is faster.

        verbose : bool
            Display Mimical fitting configuration and results.

        verbose_sampler : bool
            Whether or not to have verbose output from the nested sampler.

        timeout : float
            Maximum sampling time in minutes (default no limit).

        rotmethod : str
            PSF rotation method (see models.ImageModel).

        corrkernel : function
            Kernel of the noise correlations (see models.Kernels).

        core_cap, core_fade_width : float
            Size of the core for the 'auto' method (see
            models.auto_render.AutoRenderer); the defaults are accurate for
            r_eff up to 30 pixels, and larger sources need larger values.
        """

        terminal = Terminal(enabled=verbose)

        terminal.section(f"Mimical | Setup for {self.id}",
                         {"Number of images": len(self.wavs),
                          "Image dimensions": (f"{self.images.shape[1]} x "
                                               f"{self.images.shape[2]} px"),
                          "Submodel parameters":
                              self.phandler.n_params_per_source,
                          "Total parameters": self.phandler.nparam,
                          "Sampling dimensionality": self.phandler.ndim,
                          "Model device": model_device,
                          "Oversampling": oversample,
                          "Sampler pool": pool})

        self.setup_model(oversample=oversample, oversample_bl=oversample_bl,
                         oversample_radii=oversample_radii,
                         model_device=model_device, rotmethod=rotmethod,
                         corrkernel=corrkernel, dt=dt, core_cap=core_cap,
                         core_fade_width=core_fade_width)

        # Load an existing posterior if there is one
        posterior_path = self._posterior_path()
        self.sampling_time = None
        self.posterior_loaded = os.path.isfile(posterior_path)

        if self.posterior_loaded:
            self._load_posterior(posterior_path)

        else:

            t0 = time.time()
            (self.success, self.raw_points, self.raw_log_w,
             self.raw_log_l) = nested(
                self.phandler.sampler_prior, self.nested_log_likelihood,
                self.phandler.ndim, n_live=n_live, pool=pool,
                periodic=self.phandler.periodic, timeout=timeout,
                verbose=verbose_sampler)
            self.sampling_time = (time.time() - t0) / 60

            # Save the complete weighted posterior
            self._save_posterior(posterior_path, {'SAMPLER': 'NESTED'})

        self._finalise_posterior(posterior_path, terminal)

    def run_nuts(self, num_samples=1000, warmup_steps=500,
                 oversample='auto', oversample_bl=None,
                 oversample_radii=None, rotmethod='bicubic',
                 model_device=torch.device('cpu'),
                 corrkernel=Kernels.matern52, core_cap=24.,
                 core_fade_width=20.,
                 dt=torch.float64,
                 n_init=16, init_steps=200, dense_mass=True,
                 init_mass=True, target_accept_prob=0.8, max_tree_depth=10,
                 seed=None, verbose=True, verbose_sampler=True):
        """ Sample the posterior with the No-U-Turn sampling, using
        gradients of nuts_log_posterior. Results are saved and
        post-processed in the same format as run_nested(), so
        save_output() works unchanged.

        Parameters
        ----------

        num_samples, warmup_steps : int
            Posterior samples to keep, and warm-up (adaptation) steps.

        oversample, oversample_bl, oversample_radii :
            Pixel integration, as for run_nested. Point sources need
            oversample='auto': the other methods put all their light in
            the nearest pixel, which has no gradient in x_0 and y_0.

        rotmethod : str
            PSF rotation; must be smooth in psf_pa, so 'bicubic' (default)
            or 'fourier' (or a fixed psf_pa). 'fourier' is exact for
            Nyquist-sampled PSFs (errors ~1e-3 of the peak, against ~3e-2
            for bicubic), but with psf_pa fitted it is slower: ~2x the cost
            of a gradient for a 101 px PSF, ~9x for a 4x oversampled one.
            With psf_pa fixed the PSF is rotated once.

        core_cap, core_fade_width : float
            Size of the core for the 'auto' method (see run_nested).

        model_device, dt : torch.device, torch.dtype
            Device and precision the model images are rendered in; the
            likelihood is always evaluated in float64 on the CPU. Default
            float64. torch.float32 is ~1.7x faster on the CPU and is
            required on MPS (Apple Silicon GPUs); it changes the model
            images by ~1e-6 of their root-sum-square and the log
            likelihood near the best fit by a few thousandths (at most a
            few hundredths), with no measurable change to the
            posterior (see the GPU documentation).

        n_init, init_steps : int
            Number of random starts, and L-BFGS iterations from each, used
            to find the starting point (see sampler.find_start).

        dense_mass : bool
            Adapt a dense mass matrix (default True). It captures the
            correlations between parameters (e.g. mag, r_eff and n), giving
            longer steps and more effective samples; False adapts only the
            diagonal, which is cheaper per step for many parameters.

        init_mass : bool
            Start warm-up from a mass matrix estimated from the curvature
            of nuts_log_posterior at the starting point (see
            sampler.curvature_mass_matrix), rather than the identity.
            Warm-up still adapts it.

        target_accept_prob, max_tree_depth : NUTS settings.
        """

        if oversample != 'auto' and any(isinstance(s, Point)
                                        for s in self.submodels):
            raise ValueError("NUTS needs oversample='auto' for point "
                             "sources: the other methods have no gradient "
                             "in their position.")

        terminal = Terminal(enabled=verbose)
        terminal.section(f"Mimical | NUTS setup for {self.id}",
                         {"Number of images": len(self.wavs),
                          "Image dimensions": (f"{self.images.shape[1]} x "
                                               f"{self.images.shape[2]} px"),
                          "Total parameters": self.phandler.nparam,
                          "Sampling dimensionality": self.phandler.ndim,
                          "Model device": model_device,
                          "Model precision": str(dt).replace("torch.", ""),
                          "Oversampling": oversample,
                          "Warm-up / samples": f"{warmup_steps} / "
                                               f"{num_samples}"})

        self.setup_model(oversample=oversample, oversample_bl=oversample_bl,
                         oversample_radii=oversample_radii,
                         model_device=model_device, rotmethod=rotmethod,
                         corrkernel=corrkernel, dt=dt,
                         core_cap=core_cap, core_fade_width=core_fade_width)

        # Load an existing posterior if there is one
        posterior_path = self._posterior_path()
        self.sampling_time = None
        self.posterior_loaded = os.path.isfile(posterior_path)
        n_eff, extra = None, {}

        if self.posterior_loaded:
            meta = self._load_posterior(posterior_path)
            # NaN (e.g. a stuck chain) cannot be stored in a FITS header
            n_eff = meta.get('NEFF', np.nan)

        else:

            t0 = time.time()
            result = nuts(self.nuts_log_posterior, self.phandler.ndim,
                          num_samples=num_samples, warmup_steps=warmup_steps,
                          n_init=n_init, init_steps=init_steps,
                          dense_mass=dense_mass, init_mass=init_mass,
                          target_accept_prob=target_accept_prob,
                          max_tree_depth=max_tree_depth, seed=seed,
                          verbose=verbose_sampler)
            self.sampling_time = (time.time() - t0) / 60

            z = result['z']
            n_eff = result['n_eff']
            divergences = result['divergences']
            accept = result['accept']

            # Convert to sampler parameters and record log-likelihoods
            u = torch.stack([self.phandler.unit_cube(zi)[0] for zi in z])
            self.raw_points = np.array([self.phandler.sampler_prior(ui)
                                        for ui in u.numpy()])
            with torch.no_grad():
                self.raw_log_l = np.array([
                    float(self.log_likelihood(torch.as_tensor(t)))
                    for t in self.raw_points])
            self.raw_log_w = np.full(len(z), -np.log(len(z)))

            # Success: few divergences and a usable effective sample size
            self.success = bool(divergences <= 0.01 * num_samples
                                and n_eff >= 50)

            self._save_posterior(posterior_path,
                                 {'SAMPLER': 'NUTS', 'NEFF': n_eff,
                                  'NDIVERG': divergences, 'ACCEPT': accept})

            extra = {"Divergences": f"{divergences}",
                     "Start mass matrix": ("curvature"
                                           if result['curvature_mass']
                                           else "identity"),
                     "Acceptance rate": f"{accept:.2f}",
                     "Start log-prob": f"{result['start_lp']:.1f}"}

        self._finalise_posterior(posterior_path, terminal, n_eff=n_eff,
                                 extra=extra)

    def _posterior_path(self):
        """ Path of the saved posterior for this object and run tag. """

        return (dir_path + f'/mimical_output/'
                f'posteriors{self.runtag}/{self.id}.fits')

    def _load_posterior(self, posterior_path):
        """ Load a saved posterior into raw_points, raw_log_l, raw_log_w
        and success. Returns the file's metadata. """

        posterior = Table.read(posterior_path)
        self.raw_points = np.column_stack([
            posterior[key] for key in self.sampler_prior_keys])
        self.raw_log_l = np.asarray(posterior['logL'])
        self.raw_log_w = np.asarray(posterior['logW'])
        self.success = bool(posterior.meta['SUCCESS'])
        return posterior.meta

    def _save_posterior(self, posterior_path, meta):
        """ Save raw_points, raw_log_l, raw_log_w and success, plus any
        sampler-specific metadata. """

        posterior = Table(self.raw_points,
                          names=list(self.sampler_prior_keys))
        posterior['logL'] = self.raw_log_l
        posterior['logW'] = self.raw_log_w
        posterior.meta['SUCCESS'] = bool(self.success)
        posterior.meta.update(meta)
        posterior.write(posterior_path, overwrite=True)

    def _finalise_posterior(self, posterior_path, terminal, n_eff=None,
                            extra=None):
        """ Weights, effective sample size, maximum-likelihood sample and
        an equally weighted posterior from the raw samples, then report. """

        # Normalise posterior weights
        self.weights = np.exp(
            self.raw_log_w - logsumexp(self.raw_log_w))

        # Effective sample size: weight-based for nested sampling,
        # autocorrelation-based (from the sampler) for MCMC
        if n_eff is None:
            n_eff = 1.0 / np.sum(self.weights**2)
        self.n_eff = n_eff

        # Identify maximum-likelihood sample before resampling
        self.max_like_sample = self.raw_points[np.argmax(self.raw_log_l)]

        # Generate equally weighted posterior for downstream methods
        n_post = 10000

        indices = np.random.choice(self.raw_points.shape[0],
                                   size=n_post,
                                   replace=True,
                                   p=self.weights)

        self.samples = self.phandler.centre_angles(self.raw_points[indices])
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
                          "Posterior file": os.path.basename(posterior_path),
                          **(extra or {})})

    def save_output(self, save_catalogue=True,
                    save_model=True, save_plots=True):
        """ Save the catalogue, best-fit model images and plots. """

        if save_catalogue:
            self.save_catalogue()

        if save_model:
            self.save_model()

        if save_plots:
            self.save_plots()

    def catalogue_row(self):
        """ One-row table of the 16th, 50th and 84th percentilesx of the
        sampler parameters, with the chi-square of the maximum-likelihood
        sample. """

        chisq, numd = self.chi_squared(self.max_like_sample)
        quan = np.percentile(self.samples, q=(16, 50, 84), axis=0)
        row = {"id": str(self.id)}
        for i, key in enumerate(self.sampler_prior_keys):
            row[key + "_16"] = quan[0, i]
            row[key + "_50"] = quan[1, i]
            row[key + "_84"] = quan[2, i]
        row.update({'chisq': chisq, 'numd': numd,
                    'red_chisq': chisq / (numd - self.phandler.ndim),
                    'success': self.success})
        return pd.DataFrame([row])

    def save_catalogue(self):
        """ Save catalogue_row to <id>.csv, or for a run tag into the
        run's catalogue. """

        cat_dir = os.path.join(dir_path, 'mimical_output', 'cats')
        if self.runtag == '':
            self.catalogue_row().to_csv(
                os.path.join(cat_dir, f'{self.id}.csv'), index=False)
        else:
            name = f'{self.runtag}{self.rank}'.lstrip('/')
            add_to_catalogue(self.catalogue_row(),
                             os.path.join(cat_dir, f'{name}.csv'))

    def save_model(self):
        """ Save the maximum-likelihood model image (without background)
        of each filter. """

        reverted = self.phandler.revert(self.max_like_sample)
        n = int(np.sum(self.phandler.n_params_per_source))
        self.image_models.update_parameters(torch.tensor(reverted[:, :n]),
                                            torch.tensor(reverted[:, n]))

        best_models = self.image_models.render().cpu().numpy()
        model_dir = f"{dir_path}/mimical_output/models{self.runtag}"
        for model, filter_name in zip(best_models, self.filter_names):
            fits.PrimaryHDU(model).writeto(
                f"{model_dir}/{self.id}_{filter_name}_best_model.fits",
                overwrite=True)

    def save_plots(self):
        """ Save the corner plot (if sampling succeeded), the
        maximum-likelihood fit, the trends with wavelength (for several
        filters) and the noise of the fit. """

        plot_dir = f"{dir_path}/mimical_output/plots{self.runtag}"
        for subdir in ("summary_plots", "corner_plots", "error_plots",
                       "trend_plots"):
            os.makedirs(f"{plot_dir}/{subdir}", exist_ok=True)

        # Plot and save the corner plot
        mask = self.phandler.smask
        if self.success:
            ranges = np.repeat(0.999, np.sum(mask))
            corner.corner(self.samples.T[mask].T,
                          bins=20,
                          labels=np.array(self.sampler_prior_keys)[mask],
                          color='black',
                          plot_datapoints=False,
                          range=ranges,
                          quiet=True)
            plt.savefig(f"{plot_dir}/corner_plots/{self.id}_corner.pdf",
                        bbox_inches='tight', transparent=True)

        # Plot and save the maxL fit
        plotting.plot_best(self.images, self.wavs, self.image_models,
                           self.max_like_sample,
                           self.phandler, self.filter_names,
                           self.contmaps)
        plt.savefig(f"{plot_dir}/summary_plots/{self.id}_fit_summary.pdf",
                    bbox_inches='tight', dpi=1000, transparent=True)

        # Plot the trends with wavelength if multiband fit
        if len(self.wavs) > 1:
            plotting.plot_trends(self.wavs, self.samples, self.phandler,
                                 self.mimical_keys)
            plt.savefig(f"{plot_dir}/trend_plots/{self.id}_trends.pdf",
                        bbox_inches='tight', transparent=True)

        # Plot the errors used in fitting
        plotting.plot_errors(self.images, self.wavs, self.mimical_prior,
                             self.image_models,
                             self.max_like_sample,
                             self.phandler, self.filter_names,
                             self.contmaps)
        plt.savefig(f"{plot_dir}/error_plots/{self.id}_errors.pdf",
                    bbox_inches='tight', dpi=300, transparent=True)

        plt.close('all')
