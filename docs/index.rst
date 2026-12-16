Mimical
=======

**Mimical** (**M**\odelling the **I**\ntensity of **M**\ultiply-**I**\maged
**C**\elesti\ **A**\l **L**\ight) is an intensity-modelling code optimised for
multiply imaged objects. It infers the parameters of two-dimensional light
models in many images and filters at once, by nested sampling
(with `Nautilus <https://nautilus-sampler.readthedocs.io>`_) or No-U-Turn
sampling (with `Pyro <https://pyro.ai>`_).

* Sérsic and point-source submodels, and a simple interface for your own.
* Polynomial or power-law wavelength dependence of any parameter, to limit
  the number of free parameters across many filters.
* Spatially correlated noise in the likelihood.
* CPU parallelisation via MPI and GPU acceleration through PyTorch.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   quickstart
   prior
   fitting
   catalogue
   submodels
   parallelisation

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
