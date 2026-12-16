**Mimical** (**M**\odelling the **I**\ntensity of **M**\ultiply-**I**\maged **C**\elesti\ **A**\l **L**\ight)

.. image:: https://readthedocs.org/projects/mimical/badge/?version=latest
   :target: https://mimical.readthedocs.io
   :alt: Documentation Status

Mimical is an intensity-modelling code optimised for multiply imaged objects. It fits two-dimensional light models to images in many filters at once, using nested sampling (`Nautilus <https://nautilus-sampler.readthedocs.io>`_) or No-U-Turn sampling (`Pyro <https://pyro.ai>`_).

* Sérsic and point-source submodels, and a simple interface for adding your own.
* Polynomial or power-law wavelength dependence of any parameter.
* Spatially correlated noise in the likelihood.
* CPU parallelisation via MPI and GPU acceleration through PyTorch.

**Documentation:** https://mimical.readthedocs.io

**Installation**

.. code::

    pip install mimical

**Example**

.. code::

    import numpy as np
    import mimical
    from mimical import Uniform, Normal

    source_1 = {'model': mimical.Sersic(),
                'mag': Uniform(20, 30), 'r_eff': Uniform(0.1, 20),
                'n': Uniform(0.1, 10), 'x_0': Uniform(78, 88),
                'y_0': Uniform(78, 88), 'ellip': Uniform(0, 0.8),
                'theta': Uniform(0, np.pi)}

    mimical_prior = {'source_1': source_1,
                     'psf_pa': Uniform(-180, 180),
                     'bg': Normal(0, 1),
                     'rms': Uniform(0, 1),
                     'counts_per_flux': 1e6,
                     'correlation_width': 1.}

    fit = mimical.fit('0', images, filt_list, psfs, mimical_prior)
    fit.run('nested', corrkernel=mimical.Kernels.independent)
    fit.save_plots()

See the `documentation <https://mimical.readthedocs.io>`_ for the prior format, fitting options, catalogue fits and custom submodels.
