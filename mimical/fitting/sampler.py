""" The samplers used by mimical.Fit: the Nautilus nested sampler and the
No-U-Turn Sampler (NUTS, from Pyro). Both work on plain functions of the
sampled parameters, so they do not need the Fit object. """

import time

import numpy as np
import torch
from nautilus import Sampler


def nested(prior, log_like, ndim, n_live=1000, pool=None, periodic=None,
           timeout=np.inf, verbose=True):
    """ Nested sampling with Nautilus.

    prior maps a point in the unit cube to sampler parameters, and log_like
    gives their log-likelihood. periodic lists the unit-cube dimensions
    that wrap around (e.g. position angles). timeout is in minutes. Returns
    whether the run finished, and the weighted posterior: points,
    log-weights and log-likelihoods. """

    sampler = Sampler(prior, log_like, n_live=n_live, pool=pool,
                      n_dim=ndim, periodic=periodic)
    success = sampler.run(verbose=verbose, timeout=timeout * 60)
    points, log_w, log_l = sampler.posterior()

    return success, points, log_w, log_l


def nuts(log_post, ndim, num_samples=1000, warmup_steps=500, n_init=16,
         init_steps=200, dense_mass=True, init_mass=True,
         target_accept_prob=0.8, max_tree_depth=10, seed=None,
         verbose=True):
    """ Sample with the No-U-Turn Sampler (Pyro).

    log_post gives the differentiable log posterior of an unconstrained
    parameter vector z of length ndim. Sampling starts from the best of
    n_init optimised random starts (see find_start). If init_mass,
    warm-up starts from a mass matrix estimated from the curvature at that
    point (see curvature_mass_matrix) rather than the identity.

    Returns a dict with the samples 'z', the smallest effective sample size
    'n_eff', the number of 'divergences', the mean acceptance probability
    'accept', the starting log posterior 'start_lp' and whether a curvature
    mass matrix was used ('curvature_mass'). """

    from pyro.infer import MCMC, NUTS

    if seed is not None:
        torch.manual_seed(seed)

    z0, start_lp = find_start(log_post, ndim, n_init=n_init,
                              init_steps=init_steps, seed=seed,
                              verbose=verbose)

    def potential(params):
        lp = log_post(params['z'])
        # Pyro treats an infinite potential as a divergence
        return torch.where(torch.isfinite(lp), -lp,
                           torch.tensor(np.inf, dtype=lp.dtype))

    inv_mass = None
    if init_mass:
        t0 = time.time()
        inv_mass = curvature_mass_matrix(log_post, z0, dense=dense_mass)
        if verbose:
            outcome = ("done" if inv_mass is not None
                       else "not finite, using the identity")
            print(f"Curvature mass matrix: {outcome} "
                  f"({time.time() - t0:.0f} s)", flush=True)

    class _NUTS(NUTS):
        # Pyro has no option for a starting mass matrix: replace its
        # identity, then find a step size suited to the new one
        def _initialize_adapter(self):
            super()._initialize_adapter()
            if inv_mass is not None:
                adapter = self._adapter.mass_matrix_adapter
                adapter.inverse_mass_matrix = {('z',): inv_mass}
                if self._adapter.adapt_step_size:
                    self._adapter.reset_step_size_adaptation(
                        self._initial_params)

    kernel = _NUTS(potential_fn=potential,
                   full_mass=dense_mass,
                   target_accept_prob=target_accept_prob,
                   max_tree_depth=max_tree_depth)

    # Mean acceptance probability over the sampling phase (Pyro's
    # 'acceptance rate' diagnostic is always ~1 for NUTS)
    accept_probs = []

    def hook(kern, params, stage, i):
        if stage == 'Sample':
            accept_probs.append(kern._mean_accept_prob)

    mcmc = MCMC(kernel, num_samples=num_samples,
                warmup_steps=warmup_steps,
                initial_params={'z': z0},
                hook_fn=hook,
                disable_progbar=not verbose)
    mcmc.run()

    diag = mcmc.diagnostics()

    return {'z': mcmc.get_samples()['z'].detach(),
            'n_eff': float(torch.min(diag['z']['n_eff'])),
            'divergences': sum(len(v) for v in
                               diag['divergences'].values()),
            'accept': accept_probs[-1] if accept_probs else np.nan,
            'start_lp': start_lp,
            'curvature_mass': inv_mass is not None}


def find_start(log_post, ndim, n_init=16, init_steps=200, seed=None,
               verbose=False):
    """ Starting point for NUTS: maximise log_post with L-BFGS from n_init
    random points and keep the best. Several starts are needed because a
    single optimisation can settle in a poor local optimum (e.g. a noise
    model that absorbs the galaxy). The random points are drawn in the
    unit cube and mapped to z = logit(u). Returns z and its log
    posterior. If verbose, prints the result of each start. """

    rng = np.random.default_rng(seed)
    best_z, best_lp = None, -np.inf

    for i in range(n_init):
        t0 = time.time()
        z = torch.logit(torch.as_tensor(rng.uniform(0.05, 0.95, ndim)))
        with torch.no_grad():
            if not torch.isfinite(log_post(z)):
                if verbose:
                    print(f"Start {i+1}/{n_init}: non-finite log-prob, "
                          "skipped", flush=True)
                continue

        z, lp = _maximise(log_post, z, init_steps)
        if lp > best_lp:
            best_z, best_lp = z, lp
        if verbose:
            print(f"Start {i+1}/{n_init}: log-prob {lp:.1f} "
                  f"(best {best_lp:.1f}, {time.time() - t0:.0f} s)",
                  flush=True)

    if best_z is None:
        raise RuntimeError("No finite log-likelihood found among the "
                           f"{n_init} initial prior draws.")
    return best_z, best_lp


def _maximise(log_post, z0, steps):
    """ Maximise log_post from z0 with L-BFGS. Returns the end point and
    its log posterior, or z0 if the optimiser made things worse. """

    z = z0.clone().requires_grad_(True)
    optimiser = torch.optim.LBFGS([z], max_iter=steps,
                                  line_search_fn='strong_wolfe')

    def closure():
        optimiser.zero_grad()
        loss = -log_post(z)
        if not torch.isfinite(loss):
            return torch.tensor(1e300, dtype=loss.dtype)
        loss.backward()
        return loss

    optimiser.step(closure)
    z = z.detach()
    with torch.no_grad():
        lp = float(log_post(z))
        lp0 = float(log_post(z0))
    return (z, lp) if np.isfinite(lp) and lp >= lp0 else (z0, lp0)


def curvature_mass_matrix(log_post, z, h=1e-4, dense=False, min_eig=1e-3):
    """ Inverse mass matrix for NUTS from the curvature of log_post at z
    (normally the optimised start). The Hessian is taken by central
    differences of the gradient, made positive definite by using the
    absolute values of its eigenvalues (floored at min_eig), and inverted
    to a covariance. Returns the full covariance if dense, otherwise its
    diagonal (the marginal variances), or None if the Hessian is not
    finite. """

    def grad(zz):
        zz = zz.clone().requires_grad_(True)
        g, = torch.autograd.grad(log_post(zz), zz)
        return g

    nd = len(z)
    hess = torch.empty((nd, nd), dtype=z.dtype)
    for j in range(nd):
        dz = torch.zeros_like(z)
        dz[j] = h
        hess[:, j] = -(grad(z + dz) - grad(z - dz)) / (2 * h)
    hess = 0.5 * (hess + hess.T)

    if not torch.all(torch.isfinite(hess)):
        return None
    evals, evecs = torch.linalg.eigh(hess)
    evals = torch.clamp(evals.abs(), min=min_eig)
    cov = (evecs / evals) @ evecs.T
    cov = 0.5 * (cov + cov.T)
    return cov if dense else torch.diagonal(cov).clone()
