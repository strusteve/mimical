import numpy as np
try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
except ImportError:
    comm = None
    rank = 0
    size = 1

from .fit import fit
from ..utils import Terminal


class fitCatalogue(object):
    """ Fit a catalogue of singly- or multiply-imaged objects with a 2D model
        via Bayesian inference.

    Parameters
    ----------

    runtag : str
        A name for the mimical catalogue run.

    id_list : list
        An ID list for the fitting run. Only really used for output files.

    load_images : function
        Function taking in 'id' and returning a list of images with slices for
        each filter.

    load_filt_list : function
        Function taking in 'id' and returning a  list of path strings to the
        filter transmission curve files, relative to the current working
        directory.

    load_psfs : function
        Function taking in 'id' and returning a list of PSF images with slices
        for each filter.

    load_mimical_prior : function
        The user specified prior which set out the priors for the model
        parameters and passes information about whether to let these vary for
        each filter or whether they follow a power-law or an order-specified
        polynomial relationship.
    """

    def __init__(self, runtag, id_list, load_images, load_filt_list, load_psfs,
                 load_mimical_prior, **kwargs):

        self.runtag = runtag
        self.id_list = np.asarray(id_list)

        if self.id_list.ndim != 1:
            raise ValueError("id_list must be one-dimensional.")

        if len(np.unique(self.id_list)) != len(self.id_list):
            raise ValueError("id_list must contain unique object IDs.")

        self.load_images = load_images
        self.load_filt_list = load_filt_list
        self.load_psfs = load_psfs
        self.load_mimical_prior = load_mimical_prior
        self.kwargs = kwargs

    def _make_fit(self, id):
        """ The fit object of one catalogue object. """

        return fit(id,
                   self.load_images(id),
                   self.load_filt_list(id),
                   self.load_psfs(id),
                   self.load_mimical_prior(id),
                   runtag="/" + self.runtag,
                   **self.kwargs)

    def _assign_next(self, worker, terminal):
        """ Send the next unfitted object to a worker, or None if there
        are none left. """

        if not np.any(self.done == 0):
            comm.send(None, dest=worker)
            return

        idx = np.flatnonzero(self.done == 0)[0]
        self.done[idx] = 1
        comm.send(self.id_list[idx], dest=worker)
        terminal.info(f"Rank {worker:02d} | Object {self.id_list[idx]} | "
                      "Assigned")

    def run(self, sampler, verbose=True, verbose_sampler=True,
            **run_kwargs):
        """Run catalogue fitting and process its output.

        Parameters
        ----------

        sampler : str
            'nautilus' or 'nuts', passed to fit.run with run_kwargs
            (see fit.run_nautilus and fit.run_nuts for the options).

        verbose : bool
            Display catalogue fitting information and progress.

        verbose_sampler : bool
            Display sampler progress during serial execution.
            Ignored during parallel catalogue fitting.
        """

        if sampler not in ('nautilus', 'nuts'):
            raise ValueError("sampler must be 'nautilus' or 'nuts'.")

        terminal = Terminal(enabled=verbose and rank == 0)

        n_objects = len(self.id_list)
        n_workers = max(1, size - 1)

        self.done = np.zeros(n_objects, dtype=int)

        silent_kwargs = {**run_kwargs,
                         "verbose": False,
                         "verbose_sampler": False}

        terminal.section(f"Mimical | Catalogue {self.runtag}",
                         {"Number of objects": n_objects,
                          "Execution mode": "Serial" if size == 1 else "MPI",
                          "MPI processes": size,
                          "Fitting workers": n_workers,
                          "Model device": run_kwargs.get("model_device",
                                                         "cpu"),
                          "Oversampling": run_kwargs.get("oversample", "auto"),
                          "Sampler": sampler,
                          "Sampler pool": run_kwargs.get("pool", None),
                          "Timeout (min)": run_kwargs.get("timeout", np.inf)})

        if n_objects == 0:
            terminal.warning("No objects to fit.")
            return

        # Serial execution
        if size == 1:

            for i, id in enumerate(self.id_list):

                single = self._make_fit(id)
                single.run(sampler, verbose=verbose,
                           verbose_sampler=verbose_sampler,
                           **run_kwargs)

                single.save_output()

                self.done[i] = 2

            terminal.success(f"All {n_objects} objects processed.")

        # Parallel execution: master
        elif rank == 0:

            # Distribute initial objects to workers
            for worker in range(1, size):
                self._assign_next(worker, terminal)

            # Receive results and distribute remaining objects
            while True:

                (done_id, done_rank,
                 sampling_time) = comm.recv(source=MPI.ANY_SOURCE)

                # Mark object as returned
                self.done[self.id_list == done_id] = 2

                # Assign the next object to the available worker
                self._assign_next(done_rank, terminal)

                # Load completed posterior and update catalogue
                single = self._make_fit(done_id)
                single.run(sampler, **silent_kwargs)

                single.save_output(save_catalogue=True,
                                   save_model=False,
                                   save_plots=False)

                # Report result
                n_done = np.count_nonzero(self.done == 2)

                time_str = (f"{sampling_time:.2f} min"
                            if sampling_time is not None
                            else "Loaded posterior")

                status = 'Complete' if single.success else 'Incomplete'
                message = (f"Rank {done_rank:02d} | Object {done_id} | "
                           f"{status} | {time_str} | {n_done}/{n_objects}")

                if single.success:
                    terminal.success(message)
                else:
                    terminal.warning(message)

                # End when all objects have been processed
                if np.all(self.done == 2):

                    terminal.success(f"All {n_objects} objects processed.")

                    return

        # Parallel execution: workers
        else:

            while True:

                id = comm.recv(source=0)

                if id is None:
                    return

                single = self._make_fit(id)
                single.run(sampler, **silent_kwargs)

                single.save_output(save_catalogue=False,
                                   save_model=True,
                                   save_plots=True)

                comm.send([id, rank, single.sampling_time], dest=0)
