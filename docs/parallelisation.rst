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
vectorised with PyTorch. With a CUDA-compatible NVIDIA GPU, pass
``model_device=torch.device('cuda')`` to ``fit.run`` to render the models on
it. The likelihood itself is always evaluated in float64 on the CPU.
