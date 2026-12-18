The Mimical prior
=================

The prior is a dictionary. Each source is a dictionary whose key contains
``'source'``, with a ``'model'`` entry (the submodel) and one entry per
submodel parameter. Any number of sources may be included to fit
multiple-component models. The remaining keys are:

``psf_pa``
    The rotation of the PSF, in degrees.
``bg``
    The background level. Set to zero if you trust the background
    subtraction.
``rms``
    The sky background RMS noise. ``'infer'`` estimates it from the image
    (the median of SourceExtractor's RMS map; needs ``sex``).
``counts_per_flux``
    Associates Poisson uncertainty with the model. Set it to a large number,
    e.g. ``1e50``, to ignore Poisson noise.
``correlation_width``
    The kernel-dependent width of the spatially correlated noise term in the
    likelihood covariance. For uncorrelated noise pass
    ``corrkernel=mimical.Kernels.independent`` to ``fit.run`` and fix this to
    any value.

The order of keys does not matter; Mimical reports missing or unknown keys.

Prior distributions
-------------------

Fitted parameters use Mimical's prior classes, which work with both
samplers:

* ``mimical.Uniform(low, high)``
* ``mimical.LogUniform(low, high)``
* ``mimical.UniformDisk(high)``: for ``ellip``, uniform over the disk of
  shapes ``ellip (cos 2 theta, sin 2 theta)`` with ``ellip <= high``, so
  every elongation and orientation is equally likely (density
  ``2 ellip / high^2``)
* ``mimical.Normal(mu, sigma)``
* ``mimical.TruncatedNormal(mu, sigma, low, high)``
* ``mimical.LogNormal(mu, sigma)``

Ellipticity and position angle
------------------------------

``theta = 0`` and ``theta = pi`` are the same orientation. So when a
source's ``theta`` prior covers 0 to pi (e.g. ``Uniform(0, np.pi)``), both
samplers let ``theta`` wrap around rather than stop at an edge, for any
submodel with parameters named ``ellip`` and ``theta``. This needs
``ellip`` and ``theta`` set the same way (both shared, or both per filter);
otherwise, e.g. with wavelength relationships, ``theta`` is bounded as
usual. ``UniformDisk`` requires the wrap-around.

Variation between filters
-------------------------

* **Constant across filters**: a single prior.
* **Independent per filter**: a tuple of priors, one per filter, in the
  order of the images.
* **Wavelength dependence**: ``(parameter bounds, 'polynomial', order)`` or
  ``(parameter bounds, 'power-law', power bounds)``. Mimical samples the
  coefficients within the permitted parameter space.

.. code-block:: python

    import numpy as np
    import mimical
    from mimical import Uniform, Normal

    source_1 = {}
    source_1['model'] = mimical.Sersic()
    source_1['mag'] = Uniform(20, 25)
    source_1['r_eff'] = ((0.1, 20), 'polynomial', 1)
    source_1['n'] = ((0.1, 10), 'power-law', (-3, 3))
    source_1['x_0'] = Normal(50, 3)
    source_1['y_0'] = Normal(50, 3)
    source_1['ellip'] = mimical.UniformDisk(0.8)
    source_1['theta'] = Uniform(0, np.pi)

    mimical_prior = {}
    mimical_prior['source_1'] = source_1
    mimical_prior['psf_pa'] = Uniform(-180, 180)
    mimical_prior['bg'] = 0.
    mimical_prior['rms'] = 'infer'
    mimical_prior['counts_per_flux'] = cpf_list
    mimical_prior['correlation_width'] = 1.

Fixing parameters
-----------------

Fix any parameter with a float/int (the same in every image), or a list or
1D array (one value per image). ``bg``, ``rms`` and ``counts_per_flux`` may
also be maps: one 2D array (the same in every image), or a list or 3D array
of maps (one per image). Per-image values follow the order of the images.
