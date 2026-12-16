**Mimical** (**M**\odelling the **I**\ntensity of **M**\ultiply-**I**\maged **C**\elesti\ **A**\l **L**\ight)


Mimical is an intensity-modelling code optimised for multiply imaged objects, enabling simultaneous Bayesian inference of model parameters using the nested sampling algorithm. It currently supports Sérsic and point-source submodels, with a flexible framework that allows users to readily incorporate additional two-dimensional submodels. To mitigate the increasing number of free parameters introduced by observations in multiple filters, Mimical allows users to impose polynomial or power-law wavelength dependencies on model parameters, automatically sampling the corresponding coefficients within the permitted parameter space. Furthermore, Mimical supports CPU parallelisation via MPI and GPU acceleration through PyTorch, providing substantial computational flexibility and enabling users to optimise performance according to their available hardware.

**Installation**

Mimical can be installed with pip:

.. code::

    pip install mimical

**Required input**

#. ``images`` - A list of images with slices for each filter.
#. ``filt_list`` - A list of path strings to the filter transmission curve files.
#. ``psfs`` - A list of square PSF images with slices for each filter, similar pixel-scale to ``images``.
#. ``mimical_prior`` - The Mimical prior (*see below*)

**Mimical prior**

Below is an example ``mimical_prior`` for a run using the default Sersic submodel. Each source is a dictionary whose key contains ``'source'``, with a ``'model'`` entry (the submodel) and one entry for each of the submodel's parameters. Users can include any number of these to fit multiple-component models. The element named ``psf_pa`` traces the rotation of the PSF, and the remaining four must be named ``bg``, ``rms``, ``counts_per_flux`` and ``correlation_width``. The order of the keys, and of the parameters within each source, does not matter; Mimical reports any missing or unknown keys. Fitted parameters must use Mimical's prior classes: ``mimical.Uniform(low, high)``, ``mimical.LogUniform(low, high)``, ``mimical.Normal(mu, sigma)``, ``mimical.TruncatedNormal(mu, sigma, low, high)`` and ``mimical.LogNormal(mu, sigma)``. These work with both the nested sampler and gradient-based samplers. Parameters can be assigned a constant prior between filters by setting a single prior, or varied independently between filters by setting a tuple of priors. Parameters can also be assumed to have a polynomial/power-law relationship with wavelength by setting ''``(parameter bounds, 'polynomial'/'power-law', polynomial order / power bounds)``'', e.g ''``((0,10), 'polynomial', 3)``''.

.. code::
     
     from mimical import Uniform, Normal

     source_1 = {}
     source_1['model'] = mimical.Sersic()
     source_1['mag'] = Uniform(20, 25)
     source_1['r_eff'] = ((0.1, 20), 'polynomial', 1)
     source_1['n'] = ((0.1, 10), 'power-law', (-3,3))
     source_1['x_0'] = Normal(50, 3)
     source_1['y_0'] = Normal(50, 3)
     source_1['ellip'] = Uniform(0, 0.9)
     source_1['theta'] = Uniform(0, np.pi)

     mimical_prior = {}
     mimical_prior['source_1'] = source_1
     mimical_prior['psf_pa'] = Uniform(-180, 180)
     mimical_prior['bg'] = 0.
     mimical_prior['rms'] = 'infer'
     mimical_prior['counts_per_flux'] = cpf_list
     mimical_prior['correlation_width'] = 1.

The ``bg`` parameter traces the background level in the image, set to zero if you trust the background subtraction. The ``rms`` parameter traces the sky background RMS noise in the image. The ``counts_per_flux`` parameter allows Mimical to associate poisson uncertainty with the generated model, this can effectively be ignored by setting it to a large number e.g. 1e50. The ``correlation_width`` parameter specifies the kernel-dependent width defining the spatially correlated noise term used in the likelihood covariance. For independent (uncorrelated) noise, pass ``corrkernel=mimical.Kernels.independent`` to ``fit.run`` and fix ``correlation_width`` to any value, as it is then ignored.


**Optional input and parameters**

``fit(id, images, filt_list, psfs, mimical_prior, ...)``

* ``se_clean = False`` : Whether or not to let SourceExtractor clean the input images of contaminants. Must allow 'sex' command via terminal.
* ``se_maxdist = 10`` : The distance after which the closest detected source is considered a contaminant. Necessary for images in which the target is undetected.
* ``dilute = True`` : Whether or not to apply a circular miminum filter over the contamination map to dilute it.
* ``dilute_radius = 3`` : If dilute is ``True``, apply minimim filter with radius ``dilute_radius`` over the contamination map.

Fit with ``fit.run(sampler, ...)``, where ``sampler`` is ``'nautilus'`` (nested sampling) or ``'nuts'`` (No-U-Turn Sampler, using likelihood gradients). The remaining keyword arguments are passed to ``fit.run_nautilus`` or ``fit.run_nuts``, listed below. Both save the posterior in the same format, so ``fit.save_output()`` works after either. Catalogue fits take the same ``sampler`` argument: ``fitCatalogue.run(sampler, ...)``.

``fit.run_nautilus(...)``

* ``n_live = 1000`` : The nested sampling live points.
* ``pool = None`` : Number of cores to parallelise likelihood calls.
* ``oversample = 'auto'`` : Automatic rendering, as for ``run_nuts``; or an oversampling factor (for the whole image, or a central box of side ``oversample_bl``), a list of factors for the annuli of ``oversample_radii``, or ``None`` (pixel centres).
* ``oversample_bl = None`` : Central box width in which to oversample if desired.
* ``oversample_radii = None`` : Outer radii (pixels, increasing) of annuli about each source's centre, oversampled by the factors in ``oversample`` (a list of integers of the same length), e.g. ``oversample=[20, 5]``, ``oversample_radii=[3, 10]``; pixel centres beyond the last radius. The same in every filter.
* ``gpu_acceleration = False`` : Whether or not to generate models on the GPU.
* ``verbose_sampler = True`` : Whether or not to show verbose Nautilus output.
* ``timeout = np.inf`` : Timeout for nested sampling, in minutes.
* ``rotmethod = 'bicubic'`` : PSF rotation method: ``'bilinear'``, ``'bicubic'``, ``'fourier'`` or ``'intersection'``. ``'fourier'`` (three Fourier shears) is exact for Nyquist-sampled PSFs but slower.
* ``corrkernel = Kernels.matern52`` : Correlation kernel (``Kernels.independent``, ``Kernels.triang``, ``Kernels.sqexp`` and ``Kernels.matern32`` are also available; widths are not comparable between kernels)
* ``core_cap = 24``, ``core_fade_width = 20`` : Core size for ``oversample='auto'``, as for ``run_nuts``.

``fit.run_nuts(...)``

* ``num_samples = 1000`` : Posterior samples to keep.
* ``warmup_steps = 500`` : Warm-up (adaptation) steps.
* ``oversample = 'auto'`` : Each submodel is rendered in Fourier space, choosing the exact method it allows: one with a ``transform`` method (e.g. ``Point``, a true point source) is transformed exactly; one with a ``radial`` method (e.g. ``Sersic``) has the light near its centre (the core, inside a smoothly tapered ellipse) transformed exactly, and the smooth light outside it integrated with 3x3 Gauss-Legendre points per pixel (2x2 in the padding outside the image); others use the Gauss-Legendre points only. Sources can sit at any sub-pixel position. The model must be smooth in its parameters, so only ``'auto'`` or ``None`` are allowed, and a PSF is needed. With the default core, the PSF-convolved image differs from the exact one by a fraction eps <= 1e-6 (root-sum-square over the image) for Sersic profiles with n 0.1-10, ellip <= 0.8 and r_eff 0.1-30 pixels, for any PSF sampled at or above Nyquist. For any noise this biases each parameter by at most eps x S/N standard deviations, where S/N is the source's total S/N. A warning is given if the priors go beyond this range.
* ``core_cap = 24``, ``core_fade_width = 20`` : The core extends to ``max(4 / (1 - ellip), min(8 r_eff, core_cap))`` pixels along the major axis, then fades to zero over ``core_fade_width / (1 - ellip)`` pixels. Larger sources (r_eff > 30 pixels) need larger values. The FFT grid is enlarged to hold the largest core the ``ellip`` prior allows.
* ``rotmethod = 'bicubic'`` : PSF rotation method; ``'bicubic'`` and ``'fourier'`` have smooth gradients in the PSF angle. ``'fourier'`` is exact for Nyquist-sampled PSFs (peak errors ~1e-3 against ~3e-2 for bicubic, F356W at 0.03") but costs ~20 ms per band per gradient for a 101 px PSF.
* ``dense_mass = False`` : Adapt a dense mass matrix rather than a diagonal one.
* ``init_mass = True`` : Start warm-up from a mass matrix estimated from the posterior curvature at the starting point.
* ``verbose_sampler = True`` : Whether or not to show the NUTS progress bar.


**Fixing parameters**

You can fix any of the parameters in the Mimical prior by setting the parameter prior to either a float/int (constant across images) or a list (specific to each image). For instance, to keep ``x_0`` constant across all images, one would pass a float/int. Or, to supply the ``r_eff`` for each image separately, one would pass a list of floats. The parameters ``bg``, ``rms`` and ``counts_per_flux`` can also be supplied as an ndarray or list of ndarrays in the same shape as ``images``.


**Parallelisation**

Mimical can be parallelised to different cores in one of two ways:

* The likelihood calculations can be parallelised to different cores by using the ``pool`` keyword argument with ``fit.run('nautilus', ...)``. This is ideal for single object fits.
* When using ``fit_catalogue``, the cript can be run using mpi4py to parallelise fits to individual cores. E.g., ``mpirun/mpiexec -n [ncores] python [filename].py``. This is ideal for large catalogue fits.

Running Mimical with both of these options enabled is **untested** but probably infeasible.

**GPU acceleration**

The most computationally expensive step in Mimical is the model generation, which takes place in each likelihood call when a new set of model parameters is sampled. This step has been vectorised and written with PyTorch tensors, such that if a compatible GPU is available (such as an Nvidia card or apple silicon M-series chip) the model generation can be accelerated.