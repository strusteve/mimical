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

    def run(self, verbose=True, verbose_sampler=True, **run_kwargs):
        """Run catalogue fitting and process its output.

        Parameters
        ----------

        verbose : bool
            Display catalogue fitting information and progress.

        verbose_sampler : bool
            Display sampler progress during serial execution.
            Ignored during parallel catalogue fitting.
        """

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
                          "Oversampling": run_kwargs.get("oversample", None),
                          "Live points": run_kwargs.get("n_live", 1000),
                          "Sampler pool": run_kwargs.get("pool", None),
                          "Timeout (min)": run_kwargs.get("timeout", np.inf)})

        if n_objects == 0:
            terminal.warning("No objects to fit.")
            return

        # Serial execution
        if size == 1:

            for i, id in enumerate(self.id_list):

                single = fit(id,
                             self.load_images(id),
                             self.load_filt_list(id),
                             self.load_psfs(id),
                             self.load_mimical_prior(id),
                             runtag="/" + self.runtag,
                             **self.kwargs)

                single.run(verbose=verbose,
                           verbose_sampler=verbose_sampler,
                           **run_kwargs)

                single.save_output()

                self.done[i] = 2

            terminal.success(f"All {n_objects} objects processed.")

        # Parallel execution: master
        elif rank == 0:

            # Distribute initial objects to workers
            for i in range(1, size):

                if np.any(self.done == 0):

                    idx = np.flatnonzero(self.done == 0)[0]
                    new_id = self.id_list[idx]

                    self.done[idx] = 1

                    comm.send(new_id, dest=i)

                    terminal.info(f"Rank {i:02d} | Object {new_id} | Assigned")

                else:

                    comm.send(None, dest=i)

            # Receive results and distribute remaining objects
            while True:

                (done_id, done_rank,
                 sampling_time) = comm.recv(source=MPI.ANY_SOURCE)

                # Mark object as returned
                self.done[self.id_list == done_id] = 2

                # Assign the next object to the available worker
                if np.any(self.done == 0):

                    idx = np.flatnonzero(self.done == 0)[0]
                    new_id = self.id_list[idx]

                    self.done[idx] = 1

                    comm.send(new_id, dest=done_rank)

                    terminal.info(f"Rank {done_rank:02d} | "
                                  f"Object {new_id} | Assigned")

                else:

                    comm.send(None, dest=done_rank)

                # Load completed posterior and update catalogue
                single = fit(done_id,
                             self.load_images(done_id),
                             self.load_filt_list(done_id),
                             self.load_psfs(done_id),
                             self.load_mimical_prior(done_id),
                             runtag="/" + self.runtag,
                             **self.kwargs)

                single.run(**silent_kwargs)

                single.save_output(save_catalogue=True,
                                   save_model=False,
                                   save_plots=False)

                # Report result
                n_done = np.count_nonzero(self.done == 2)

                time_str = (f"{sampling_time:.2f} min"
                            if sampling_time is not None
                            else "Loaded posterior")

                message = (f"Rank {done_rank:02d} | "
                           f"Object {done_id} | "
                           f"{'Complete'
                              if single.success
                              else 'Incomplete'} | "
                           f"{time_str} | "
                           f"{n_done}/{n_objects}")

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

                single = fit(id,
                             self.load_images(id),
                             self.load_filt_list(id),
                             self.load_psfs(id),
                             self.load_mimical_prior(id),
                             runtag="/" + self.runtag,
                             **self.kwargs)

                single.run(**silent_kwargs)

                single.save_output(save_catalogue=False,
                                   save_model=True,
                                   save_plots=True)

                comm.send([id, rank, single.sampling_time], dest=0)
