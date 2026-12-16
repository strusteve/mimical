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
    The sky background RMS noise. ``'infer'`` estimates it from the image.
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
* ``mimical.Normal(mu, sigma)``
* ``mimical.TruncatedNormal(mu, sigma, low, high)``
* ``mimical.LogNormal(mu, sigma)``

Variation between filters
-------------------------

* **Constant across filters**: a single prior.
* **Independent per filter**: a tuple of priors, one per filter.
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
    source_1['ellip'] = Uniform(0, 0.9)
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

Fix any parameter with a float/int (constant across images) or a list (one
value per image). ``bg``, ``rms`` and ``counts_per_flux`` may also be arrays,
or lists of arrays, with the same shape as ``images``.
