Parallelisation and GPUs
========================

Mimical can be parallelised in two ways:

* **Likelihood calls**: pass ``pool=<ncores>`` to ``fit.run('nested', ...)``.
  Best for single-object fits.
* **Catalogue fits**: run a :class:`mimical.fitCatalogue` script under MPI,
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

The likelihood itself is always evaluated in float64 on the CPU, whatever
the device and precision of the models.

**Precision.** float64 keeps the model images within the renderer's
accuracy of about one part in a million (see :doc:`fitting`). float32 adds
rounding errors of about the same size: it changes the log likelihood by
about 1e-3, far below what moves a posterior, and in tests on injected
galaxies the float32 and float64 posteriors agree to within sampling
noise. Only sources with a total signal-to-noise ratio of order 1e5 or more
would notice the difference. float32 is opt-in; it is about 1.7x faster on
the CPU, and is required on MPS, which has no float64 (Mimical raises an
error if ``model_device`` is MPS and ``dt`` is float64).

**When a GPU helps.** A GPU has a fixed overhead per call, so it pays off
when there is more work per call: for 101 x 101 pixel images, one NUTS step
on MPS (float32) is about as fast as on one CPU core for a single filter,
and about 5x faster for 11 filters.

For example, a multi-band NUTS fit on an Apple Silicon GPU::

    fit.run('nuts', model_device=torch.device('mps'), dt=torch.float32)
