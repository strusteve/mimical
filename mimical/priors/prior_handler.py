import numpy as np
import torch
import matplotlib.pyplot as plt
from .prior_relationships import (polynomial, polynomial_values,
                                  powerlaw, powerlaw_values)
from .distributions import UniformDisk, check_prior


def _spans_period(prior):
    """ Whether a prior covers exactly one period of theta (pi). """
    low, high = prior([0.0, 1.0]).tolist()
    return np.isclose(high - low, np.pi)


class PriorStep(object):
    """ One model column of a compiled Mimical prior.

    theta_kind : 'prior' (fitted priors in data), 'fixed' (constants in
        data), 'polynomial' or 'power-law' (fitted relationship; data is the
        relationship tuple).
    col_kind : 'broadcast' (one theta entry for all filters), 'identity'
        (one per filter), 'polynomial' or 'power-law' (coefficients
        evaluated at each filter wavelength).
    """

    def __init__(self, theta_kind, data, col_kind, nf, wavs):
        self.theta_kind, self.data = theta_kind, data
        self.col_kind, self.nf, self.wavs = col_kind, nf, wavs

        if col_kind == 'broadcast':
            self.n_theta = 1
        elif col_kind == 'identity':
            self.n_theta = nf
        elif col_kind == 'polynomial':
            order = data[2] if theta_kind == 'polynomial' else len(data) - 1
            self.n_theta = order + 1
        else:
            self.n_theta = 3

        if theta_kind == 'prior':
            self.n_u = len(data)
        elif theta_kind == 'fixed':
            self.n_u = 0
        else:
            self.n_u = self.n_theta

    def to_theta(self, u):
        """ Unit-cube values for this column -> its theta entries. """
        if self.theta_kind == 'prior':
            return torch.stack([p(u[i]) for i, p in enumerate(self.data)])
        if self.theta_kind == 'fixed':
            return torch.tensor(self.data, dtype=u.dtype)
        if self.theta_kind == 'polynomial':
            return polynomial(u, self.data[0], self.data[2], self.wavs)
        return powerlaw(u, self.data[0], self.data[2], self.wavs)

    def to_col(self, t):
        """ Theta entries for this column -> value in each filter. """
        if self.col_kind == 'broadcast':
            return t[0].expand(self.nf)
        if self.col_kind == 'identity':
            return t
        if self.col_kind == 'polynomial':
            return polynomial_values(t, self.wavs)
        return powerlaw_values(t, self.wavs)


class PriorHandler(object):
    """ Translates Mimical priors into sampler priors, and sampler
    samples into model parameters in each filter.

    Parameters
    ----------

    mimical_prior : dict
        The user specified prior (without the submodels), in the order of
        fit._ordered_prior. Each entry is a prior or fixed value for all
        filters, one per filter, or a relationship with wavelength.

    mimical_keys : list of str
        Names of the model parameter columns, e.g. ['source_1:mag', ...,
        'psf_pa', 'bg', ...].

    filter_names : list of str
        A list of filter names e.g., ['F356W', 'F444W', ...]

    wavs : 1darray
        A 1D array of effective wavelengths corresponding to each filter.
    """

    def __init__(self, mimical_prior, mimical_keys, filter_names, wavs):
        self.mimical_prior = mimical_prior
        self.validate_priors()
        self.mimical_keys = mimical_keys
        self.filter_names = filter_names
        self.wavs = wavs
        self._steps, self.n_params_per_source = self._compile()
        self.nparam, self.ndim, self.keys, self.smask = \
            self.calculate_dimensionality()
        self.angle_pairs = self._angle_pairs()
        self.periodic = [i_theta for _, i_theta in self.angle_pairs]

        if np.any(np.diff(self.wavs) <= 0):
            order = ", ".join(f"{name} ({wav:.2f} um)" for name, wav
                              in zip(self.filter_names, self.wavs))
            raise ValueError("Filters must be in order of increasing "
                             f"effective wavelength; got {order}.")

    def validate_priors(self):
        """ Check that every fitted parameter uses a Mimical prior. """

        for key, prior in self.mimical_prior.items():
            items = (prior.items() if isinstance(prior, dict)
                     else [(None, prior)])
            for subkey, value in items:
                label = key if subkey is None else f"{key}:{subkey}"
                if isinstance(value, (tuple, list)) and not (
                        len(value) > 1 and isinstance(value[1], str)):
                    for i, v in enumerate(value):
                        check_prior(v, f"{label}[{i}]")
                else:
                    check_prior(value, label)

    def _compile(self):
        """ Parse the Mimical prior once into a list of PriorSteps, one per
        model column, and count the parameters of each source. Each step
        knows how many unit-cube values it uses, how many sampler-parameter
        (theta) entries it produces and their names, and how to map between
        them and to a column of per-filter values. Steps are plain objects,
        so they pickle for multiprocessing pools. """

        nf = len(self.wavs)
        wavs = np.asarray(self.wavs, dtype=float)
        steps, n_params_per_source = [], []  # parameters of each source

        def const(v):
            return float(np.mean(v)) if isinstance(v, np.ndarray) \
                else float(v)

        for key, prior in self.mimical_prior.items():

            if "source" in key:
                elements = [(f"{key}:{sub}", p) for sub, p in prior.items()]
                n_params_per_source.append(len(elements))
            elif any(k in key for k in ('psf_pa', 'bg', 'rms',
                                        'counts_per_flux',
                                        'correlation_width')):
                elements = [(key, prior)]
            else:
                raise Exception("Invalid prior syntax")

            for label, p in elements:

                # A 1D array holds one value per filter, as a list does
                if isinstance(p, np.ndarray) and p.ndim == 1:
                    p = list(p)

                # Same prior or fixed value for every filter
                if callable(p):
                    step = PriorStep('prior', [p], 'broadcast', nf, wavs)
                elif isinstance(p, (int, float, np.ndarray)):
                    step = PriorStep('fixed', [const(p)], 'broadcast',
                                     nf, wavs)

                # Separate prior or fixed value per filter
                elif isinstance(p, (tuple, list)) and \
                        not isinstance(p[1], str):
                    if callable(p[0]):
                        step = PriorStep('prior', list(p[:nf]), 'identity',
                                         nf, wavs)
                    elif isinstance(p, list):
                        step = PriorStep('fixed', [const(v) for v in p],
                                         'identity', nf, wavs)
                    else:
                        raise Exception('Prior syntax error.')

                # Wavelength relationships
                elif isinstance(p, tuple) and isinstance(p[1], str):
                    if p[1] not in ('polynomial', 'power-law'):
                        raise Exception("Relationship not supported, "
                                        "please choose either "
                                        "'polynomial' or 'power-law'.")
                    if isinstance(p[0], tuple):
                        step = PriorStep(p[1], p, p[1], nf, wavs)
                    elif isinstance(p[0], list):
                        step = PriorStep('fixed', [float(v) for v in p[0]],
                                         p[1], nf, wavs)
                    else:
                        raise Exception('Prior syntax error.')
                else:
                    raise Exception("Invalid prior syntax")

                step.keys = self._step_keys(label, step)
                steps.append(step)

        return steps, n_params_per_source

    def _step_keys(self, label, step):
        """ Names of a step's theta entries. """

        if step.col_kind == 'broadcast':
            return [label]
        if step.col_kind == 'identity':
            return [f"{label}_{f}" for f in self.filter_names]
        suffix = 'P' if step.col_kind == 'polynomial' else 'PL'
        return [f"{label}_{suffix}{i}" for i in range(step.n_theta)]

    def sampler_prior(self, x):
        """ Defines the prior used for sampling. Transforms the unit cube x
        (length ndim) into the sampler parameters theta (length nparam,
        including fixed values and relationship coefficients), in torch so
        gradients pass through. A numpy input (as from the nested sampler)
        returns numpy. """

        if not isinstance(x, torch.Tensor):
            return self.sampler_prior(torch.as_tensor(x, dtype=torch.float64)
                                      ).numpy()

        pieces, i = [], 0
        for step in self._steps:
            pieces.append(step.to_theta(x[i:i + step.n_u]))
            i += step.n_u
        return torch.cat(pieces)

    def revert(self, theta):
        """ Translate a sampler sample theta into the model parameters for
        each filter, shape (n_filters, n_columns), in torch. A numpy input
        returns numpy. """

        if not isinstance(theta, torch.Tensor):
            return self.revert(torch.as_tensor(theta, dtype=torch.float64)
                               ).numpy()

        cols, i = [], 0
        for step in self._steps:
            cols.append(step.to_col(theta[i:i + step.n_theta]))
            i += step.n_theta
        return torch.stack(cols, dim=1)

    def _angle_pairs(self):
        """ Unit-cube indices (i_ellip, i_theta) of the ellip and theta of
        each source (or of each filter, if both are per filter) whose theta
        prior covers one period, pi. These theta wrap around (see
        unit_cube). """

        # Unit-cube index and prior of each fitted parameter, by name
        fitted, i = {}, 0
        for step in self._steps:
            if step.theta_kind == 'prior':
                for k, (key, prior) in enumerate(zip(step.keys, step.data)):
                    fitted[key] = (i + k, prior)
            i += step.n_u

        pairs = []
        for key, (i_ellip, ellip) in fitted.items():
            if ':ellip' not in key:
                continue
            i_theta, theta = fitted.get(key.replace(':ellip', ':theta'),
                                        (None, None))
            if theta is not None and _spans_period(theta):
                pairs.append((i_ellip, i_theta))
            elif isinstance(ellip, UniformDisk):
                raise ValueError(f"{key}: UniformDisk needs a theta prior "
                                 "from 0 to pi, set like ellip (shared or "
                                 "per filter).")
        return pairs

    def unit_cube(self, z):
        """ NUTS coordinates z -> unit cube u, and the log Jacobian of the
        map. Each coordinate goes through a sigmoid, except each (ellip,
        theta) pair, which is a point in the plane: its distance from the
        origin sets ellip and its direction sets theta, so theta wraps
        around and round sources sit smoothly at the origin. (A standard
        normal point gives a uniform u: the Box-Muller transform.) """

        u = torch.sigmoid(z).clone()
        log_jac = (torch.nn.functional.logsigmoid(z)
                   + torch.nn.functional.logsigmoid(-z))
        for i, j in self.angle_pairs:
            r2 = z[i] ** 2 + z[j] ** 2
            u[i] = -torch.expm1(-r2 / 2)                         # distance
            u[j] = 0.5 + torch.atan2(z[j], z[i]) / (2 * np.pi)   # direction
            log_jac[i] = -r2 / 2 - np.log(2 * np.pi)
            log_jac[j] = 0
        return u, log_jac.sum()

    def centre_angles(self, samples):
        """ Shift each periodic theta in samples (n_samples, nparam) by
        multiples of pi to within pi/2 of its circular mean (in 0 to pi),
        so that a posterior crossing theta = 0 = pi has meaningful
        percentiles. The model is unchanged: theta and theta + pi are the
        same orientation. """

        samples = samples.copy()
        for i in np.flatnonzero(self.smask)[self.periodic]:
            mean = np.angle(np.mean(np.exp(2j * samples[:, i]))) / 2 % np.pi
            samples[:, i] = mean + (samples[:, i] - mean + np.pi / 2) \
                % np.pi - np.pi / 2
        return samples

    def calculate_dimensionality(self):
        """ Number of sampler parameters (theta, including fixed values),
        sampling dimensionality, theta names, and a mask of which theta
        entries are fitted. """

        keys = [k for step in self._steps for k in step.keys]
        smask = [step.theta_kind != 'fixed'
                 for step in self._steps for _ in step.keys]
        nparam = sum(step.n_theta for step in self._steps)
        ndim = sum(step.n_u for step in self._steps)
        return nparam, ndim, keys, smask

    def check_priors(self, n, kind='sampler'):
        """ Draw n samples from the prior: the sampler parameters
        (kind='sampler') or the model parameters in each filter
        (kind='mimical'), with their names. """

        unit_cube = np.random.rand(n, self.ndim)

        if kind == 'sampler':
            samples_sampler = np.apply_along_axis(self.sampler_prior, 1,
                                                  unit_cube)
            return samples_sampler, self.keys

        elif kind == 'mimical':
            samp_filt = np.apply_along_axis(lambda uv: self.revert(
                self.sampler_prior(uv)).flatten(), 1, unit_cube)

            keys = [f"{key}_{filter_name}"
                    for filter_name in self.filter_names
                    for key in self.mimical_keys]

            return samp_filt, keys

        else:
            raise ValueError("kind must be either 'sampler' or 'mimical'.")

    def plot_prior(self, n, key):
        """ Plot prior samples. """

        samp_filt, keys = self.check_priors(n=n, kind='mimical')
        column = self.mimical_keys.index(key)

        fig, ax = plt.subplots()

        for sample in samp_filt:
            values = sample.reshape(len(self.wavs), len(self.mimical_keys))
            ax.plot(self.wavs, values[:, column], color='black', alpha=0.5)
        ax.set_ylabel(key)
        ax.set_xlabel('$\\lambda$')

        return fig, ax
