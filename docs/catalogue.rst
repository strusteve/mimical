Fitting a catalogue
===================

:class:`mimical.fitCatalogue` fits many objects. Instead of data it takes
functions that load the data for a given ID:

.. code-block:: python

    import mimical

    def load_images(id): ...
    def load_filt_list(id): ...
    def load_psfs(id): ...
    def load_mimical_prior(id): ...

    cat = mimical.fitCatalogue('run1', id_list, load_images, load_filt_list,
                               load_psfs, load_mimical_prior)
    cat.run('nautilus', n_live=500)

Extra keyword arguments to ``fitCatalogue`` are passed to
:class:`mimical.fit`; those to ``run`` are passed to ``fit.run``.

Run under MPI to fit objects on separate cores:

.. code-block:: bash

    mpiexec -n 16 python fit_my_catalogue.py
