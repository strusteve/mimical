Parallelisation and GPUs
========================

Mimical can be parallelised in two ways:

* **Likelihood calls**: pass ``pool=<ncores>`` to ``fit.run('nested', ...)``.
  Best for single-object fits.
* **Catalogue fits**: run a :class:`mimical.FitCatalogue` script under MPI,
  e.g. ``mpiexec -n <ncores> python script.py``. Best for large catalogues.

Combining both is untested.

GPU acceleration
----------------

Model generation, the most expensive step of each likelihood call, is
vectorised with PyTorch across filters and pixels. Two arguments of
``fit.run`` (for both samplers) control it:

* ``model_device``: where the models are rendered. The default is the CPU,
  ``torch.device('cpu')``. Use ``torch.device('cuda')`` for an NVIDIA GPU or
  ``torch.device('mps')`` for an Apple Silicon GPU.
* ``dt``: the precision the models are rendered in, ``torch.float64``
  (default) or ``torch.float32``.

While the likelihood is always evaluated in float64 on the CPU, the models
can be rendered in float32 (required on MPS, which has no float64): it is
faster and, near the best fit, changes the log likelihood by a few
thousandths (at most a few hundredths), with no measurable change to the
posterior.

For example, a multi-band NUTS fit on an Apple Silicon GPU::

    fit.run('nuts', model_device=torch.device('mps'), dt=torch.float32)
