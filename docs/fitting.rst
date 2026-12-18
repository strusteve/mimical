Fitting options
===============

Setting up a fit
----------------

``mimical.Fit(id, images, filt_list, psfs, mimical_prior, ...)`` accepts:

* ``psf_pixel_box = True``: whether the PSFs include the average over an
  image pixel (as empirical PSFs do, at any sampling). Set ``False`` for
  simulated PSFs.
* ``psf_cutoff = None``: diffraction limit D/λ per PSF in cycles per image
  pixel; PSF power above it is removed. For JWST at 0.03",
  ``0.945 / λ_pivot[μm]``.
* ``psf_oversample = 1``: PSF pixels per image pixel, one value or one per
  filter (see below).
* ``se_clean = False``: let SourceExtractor clean contaminants (needs
  ``sex``).
* ``se_maxdist = 10``: distance beyond which the closest detected source is
  treated as a contaminant.
* ``dilute = True``, ``dilute_radius = 3``: dilate the contamination map with
  a circular minimum filter.

Undersampled filters
--------------------

A PSF holding frequencies above the image's Nyquist limit (``psf_cutoff``
above 0.5, e.g. JWST's short-wavelength filters at 0.03") is undersampled
at the image's pixel scale: the image receives those frequencies as aliases,
which a PSF at that scale cannot describe. Give such filters a finer PSF,
sampled at or above Nyquist (e.g. 4 times finer, ``psf_oversample=4``),
and their ``psf_cutoff``. Mimical then renders the model at every frequency
the PSF passes and folds the aliases onto the image's frequencies, as
sampling does. Filters may mix native and oversampled PSFs (all filters
are then rendered at every alias the most undersampled one needs). This
needs ``oversample='auto'``. With a 4x oversampled F090W-like PSF, the
image is accurate to ε ≤ 5e-9, against 0.1-0.45 for compact sources with a
PSF at the image's pixel scale.

.. code-block:: python

    fit = mimical.Fit(id, [f090w, f444w], filt_list, [psf_f090w_x4, psf_f444w],
                      mimical_prior, psf_oversample=[4, 1],
                      psf_cutoff=[0.945 / 0.902, 0.945 / 4.402])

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
  ``'bicubic'``, ``'fourier'`` (exact for Nyquist-sampled PSFs; with
  ``psf_pa`` fitted, about 2x the cost per call for a native PSF and 9x for
  a 4x oversampled one) or ``'intersection'``. With ``psf_pa`` fixed the
  PSF is rotated once.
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
* ``n_init = 16``, ``init_steps = 200``: random starts, and L-BFGS
  iterations from each, used to find the starting point.
* ``target_accept_prob = 0.8``, ``max_tree_depth = 10``: NUTS settings.
* ``seed = None``: random seed.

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
r_eff 0.1-30 pixels, for any PSF sampled at or above Nyquist (at the image's
pixel scale, or finer with ``psf_oversample``). This biases each
parameter by at most ε × S/N standard deviations. Mimical warns if the priors
extend beyond this range; larger sources need larger ``core_cap`` and
``core_fade_width``.

Output
------

* ``fit.save_output()``: posterior catalogue and best-fitting model.
* ``fit.save_plots()``: diagnostic plots.

Files are written to ``mimical_output/`` (``cats``, ``models``,
``posteriors`` and plots).
