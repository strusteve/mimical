Quickstart
==========

A fit needs four inputs:

#. ``images`` - an image, or a list of images (one per filter) of the same
   shape and pixel scale.
#. ``filt_list`` - the path to each image's filter transmission curve file.
#. ``psfs`` - each image's PSF, of any size, at the pixel scale of
   ``images`` (or finer, see ``psf_oversample`` in :doc:`fitting`).
#. ``mimical_prior`` - the Mimical prior (see :doc:`prior`).

For one filter, each can be a single array or path; for several, a list
of them. Give every per-filter input (images, filter curves, PSFs, PSF
options and per-filter priors) in the same order, any order: Mimical sorts
them all by the filters' effective wavelengths.

A single-filter Sérsic fit:

.. code-block:: python

    import mimical
    import numpy as np
    from mimical import Uniform, Normal

    image = np.load('file_to_image.npy')
    psf = np.load('file_to_psf.npy')
    filt = 'file_to_filter_curve.dat'

    source_1 = {}
    source_1['model'] = mimical.Sersic()
    source_1['mag'] = Uniform(20, 30)
    source_1['r_eff'] = Uniform(0.1, 20)
    source_1['n'] = Uniform(0.1, 10)
    source_1['x_0'] = Uniform(78, 88)
    source_1['y_0'] = Uniform(78, 88)
    source_1['ellip'] = Uniform(0, 0.8)
    source_1['theta'] = Uniform(0, np.pi)

    mimical_prior = {}
    mimical_prior['source_1'] = source_1
    mimical_prior['psf_pa'] = Uniform(-180, 180)
    mimical_prior['bg'] = Normal(0, 1)
    mimical_prior['rms'] = Uniform(0, 1)
    mimical_prior['counts_per_flux'] = 1e6
    mimical_prior['correlation_width'] = 1.  # ignored by Kernels.independent

    fit = mimical.Fit('0', image, filt, psf, mimical_prior)
    fit.run('nested', corrkernel=mimical.Kernels.independent)
    fit.save_plots()

``fit.run`` takes the sampler, ``'nested'`` (nested sampling) or ``'nuts'``
(No-U-Turn sampling); see
:doc:`fitting` for the options. Both samplers save the posterior in the same
format, so ``fit.save_output()`` and ``fit.save_plots()`` work after either.
