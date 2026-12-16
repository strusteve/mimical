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

Models are rendered in float64 by default (``dt=torch.float64``). Pass
``dt=torch.float32`` for faster renders; this is required on Apple Silicon
GPUs (``model_device=torch.device('mps')``), which have no float64.
Rounding in float32 changes the model images by about one part in a
million, which is negligible in the likelihood.
