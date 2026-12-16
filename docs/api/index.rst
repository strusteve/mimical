API reference
=============

Fitting
-------

.. autoclass:: mimical.fit
   :members: run, run_nautilus, run_nuts, save_output, save_catalogue, save_model, save_plots

.. autoclass:: mimical.fitCatalogue
   :members: run

Submodels
---------

.. autoclass:: mimical.Sersic
   :members: evaluate, radial

.. autoclass:: mimical.Point
   :members: evaluate, transform

.. autoclass:: mimical.ImageModel

.. autoclass:: mimical.Kernels
   :members:

.. autofunction:: mimical.remove_noise_floor

Priors
------

.. automodule:: mimical.priors.distributions
   :members:
