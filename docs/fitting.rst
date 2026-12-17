Fitting options
===============

Setting up a fit
----------------

``mimical.Fit(id, images, filt_list, psfs, mimical_prior, ...)`` accepts:

* ``psf_pixel_box = True``: whether the PSFs include the pixel average (as
  empirical PSFs do). Set ``False`` for point-sampled PSFs.
* ``psf_cutoff = None``: diffraction limit D/λ per PSF in cycles per pixel;
  PSF power above it is removed. For JWST at 0.03", ``0.945 / λ_pivot[μm]``.
* ``se_clean = False``: let SourceExtractor clean contaminants (needs
  ``sex``).
* ``se_maxdist = 10``: distance beyond which the closest detected source is
  treated as a contaminant.
* ``dilute = True``, ``dilute_radius = 3``: dilate the contamination map with
  a circular minimum filter.

Running
-------

``fit.run(sampler, **kwargs)`` with ``sampler`` ``'nested'`` (nested
sampling) or ``'nuts'`` (No-U-Turn sampling) passes the keyword arguments on
to :meth:`mimical.Fit.run_nested` or :meth:`mimical.Fit.run_nuts`.

Nested sampling (``run_nested``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``n_live = 1000``: live points.
* ``pool = None``: number of cores for likelihood calls.
* ``oversample = 'auto'``: automatic rendering (below); or an oversampling
  factor (whole image, or a central box of side ``oversample_bl``), a list of
  factors for the annuli in ``oversample_radii``, or ``None`` (pixel
  centres).
* ``oversample_radii = None``: increasing outer radii (pixels) of annuli
  about each source's mean centre across filters, e.g. ``oversample=[20, 5]``,
  ``oversample_radii=[3, 10]``.
* ``model_device = torch.device('cpu')``, ``dt = torch.float64``: device and
  precision the model images are rendered in (see :doc:`parallelisation`).
* ``timeout = np.inf``: time limit in minutes.
* ``rotmethod = 'bicubic'``: PSF rotation, one of ``'bilinear'``,
  ``'bicubic'``, ``'fourier'`` (exact for Nyquist-sampled PSFs, slower) or
  ``'intersection'``.
* ``corrkernel = Kernels.matern52``: correlation kernel; also
  ``independent``, ``triang``, ``sqexp`` and ``matern32``. Widths are not
  comparable between kernels.
* ``core_cap = 24``, ``core_fade_width = 20``: core size for
  ``oversample='auto'``.

No-U-Turn sampling (``run_nuts``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``num_samples = 1000``, ``warmup_steps = 500``.
* ``oversample``, ``oversample_bl``, ``oversample_radii``: as for
  ``run_nested``. Point sources need ``oversample='auto'``: the other methods
  put all their light in the nearest pixel, so they have no gradient in
  position.
* ``rotmethod = 'bicubic'``: ``'bicubic'`` and ``'fourier'`` have smooth
  gradients in the PSF angle.
* ``model_device``, ``dt``: as for ``run_nested``.
* ``dense_mass = True``: adapt a dense mass matrix, which follows the
  correlations between parameters (``False`` adapts only the diagonal).
* ``init_mass = True``: initialise the mass matrix from the posterior
  curvature at the starting point.

Automatic rendering
-------------------

With ``oversample='auto'`` each submodel is rendered in Fourier space by the
most exact method it allows:

* Submodels with a ``transform`` method (e.g. ``Point``) are transformed
  exactly.
* Submodels with a ``radial`` method (e.g. ``Sersic``) have a central core,
  inside a smoothly tapered ellipse, transformed exactly, and the light
  outside integrated with 3x3 Gauss-Legendre points per pixel.
* Others use Gauss-Legendre points only.

The core extends to ``max(4 / (1 - ellip), min(8 r_eff, core_cap))`` pixels
along the major axis, then fades over ``core_fade_width / (1 - ellip)``
pixels. With the defaults, the PSF-convolved image is accurate to a fraction
ε ≤ 1e-6 (root-sum-square) for Sérsic profiles with n 0.1-10, ellip ≤ 0.8 and
r_eff 0.1-30 pixels, for any PSF sampled at or above Nyquist. This biases each
parameter by at most ε × S/N standard deviations. Mimical warns if the priors
extend beyond this range; larger sources need larger ``core_cap`` and
``core_fade_width``.

Output
------

* ``fit.save_output()``: posterior catalogue and best-fitting model.
* ``fit.save_plots()``: diagnostic plots.

Files are written to ``mimical_output/`` (``cats``, ``models``,
``posteriors`` and plots).
