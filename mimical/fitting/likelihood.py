import numpy as np
import torch


class Likelihood:
    """ Likelihood methods for mimical.Fit (Fit inherits from this class).

    One torch implementation, log_likelihood(theta), is shared by:

        nested_log_likelihood(theta)   : float, no gradients (nested sampling)
        nuts_log_posterior(z)          : differentiable posterior (NUTS)
        chi_squared(theta)             : chi-square for the output catalogue

    theta is a vector of sampler parameters (as returned by
    phandler.sampler_prior), z is the unconstrained vector used by NUTS.
    """

    def _setup_likelihood(self):
        """ Store the data, mask and any fixed noise maps as torch tensors. """

        dt = torch.float64
        self._images_t = torch.as_tensor(self.images, dtype=dt)
        self._mask_t = torch.as_tensor(self.contmaps != 0)
        self._n_unmasked = self._mask_t.reshape(len(self.wavs), -1).sum(1)
        self._cholesky_cache = {}

        # Fixed values or maps (an array, or a list without priors)
        # overriding the sampled bg/rms/counts-per-flux
        self._fixed_maps = {}
        for key in ('bg', 'rms', 'counts_per_flux'):
            value = self.mimical_prior[key]
            if isinstance(value, np.ndarray) or (
                    isinstance(value, list)
                    and not any(callable(v) for v in value)):
                arr = np.asarray(value, dtype=float)
                if arr.ndim == 1:
                    arr = arr[:, None, None]
                self._fixed_maps[key] = torch.as_tensor(
                    np.broadcast_to(arr, self.images.shape).copy(), dtype=dt)

        # A fixed psf_pa is passed to the image model without a gradient,
        # so that the model can reuse its rotated PSF
        self._psf_pa_fitted = any(
            fitted for key, fitted in zip(self.phandler.keys,
                                          self.phandler.smask)
            if key.startswith('psf_pa'))

        # The correlation Cholesky factors are cached only for a fixed
        # width (a fitted width changes on every call)
        self._width_fitted = any(
            fitted for key, fitted in zip(self.phandler.keys,
                                          self.phandler.smask)
            if key.startswith('correlation_width'))

        # Relationship priors with bounds (column index, lower, upper)
        self._relationship_bounds = []
        priors = (sub for prior in self.mimical_prior.values()
                  for sub in (prior.values() if isinstance(prior, dict)
                              else [prior]))
        for i, prior in enumerate(priors):
            if (isinstance(prior, tuple) and len(prior) > 1
                    and isinstance(prior[1], str)
                    and isinstance(prior[0], tuple)):
                self._relationship_bounds.append((i, *prior[0]))

    def _correlation_cholesky(self, n, w):
        """ Cholesky factor of the n x n correlation matrix of width w,
        cached when the width is fixed. """

        xi = torch.arange(n, dtype=torch.float64)
        if self._width_fitted:
            return torch.linalg.cholesky(self.corrkernel(xi, w))
        key = (n, float(w.detach()))
        if key not in self._cholesky_cache:
            self._cholesky_cache[key] = torch.linalg.cholesky(
                self.corrkernel(xi, torch.tensor(key[1], dtype=xi.dtype)))
        return self._cholesky_cache[key]

    def _residuals(self, theta):
        """ Residuals, per-pixel noise and correlation widths for sampler
        parameters theta. Returns None for invalid points. """

        reverted = self.phandler.revert(theta)

        for i, lower, upper in self._relationship_bounds:
            col = reverted[:, i]
            if torch.any((col < lower) | (col > upper)):
                return None

        n = int(np.sum(self.phandler.n_params_per_source))
        bg = self._fixed_maps.get('bg', reverted[:, n + 1][:, None, None])
        rms = self._fixed_maps.get('rms', reverted[:, n + 2][:, None, None])
        cpf = self._fixed_maps.get('counts_per_flux',
                                   reverted[:, n + 3][:, None, None])
        widths = reverted[:, n + 4]

        psf_pa = reverted[:, n]
        if not self._psf_pa_fitted:
            psf_pa = psf_pa.detach()
        self.image_models.update_parameters(reverted[:, :n], psf_pa)

        source = self.image_models.render().cpu().to(torch.float64)
        model = source + bg

        cpf = torch.broadcast_to(cpf, model.shape)
        rms = torch.broadcast_to(rms, model.shape)
        if (not torch.all(torch.isfinite(model))
                or torch.any(~torch.isfinite(cpf)) or torch.any(cpf <= 0)
                or torch.any(~torch.isfinite(rms)) or torch.any(rms < 0)):
            return None

        sigma = torch.sqrt(rms**2 + torch.clamp(source, min=0.0) / cpf)
        residuals = torch.where(self._mask_t, self._images_t - model,
                                torch.zeros_like(model))

        return residuals, sigma, widths

    def _chisq_and_logdet(self, r, sig, w):
        """ Chi-square and log determinant of the correlation matrix for
        one filter, or None if invalid. """

        if not torch.isfinite(w) or w <= 0:
            return None
        if torch.any(sig <= 0) or not torch.all(torch.isfinite(sig)):
            return None
        if not torch.all(torch.isfinite(r)):
            return None

        ny, nx = r.shape
        lx = self._correlation_cholesky(nx, w)
        ly = lx if ny == nx else self._correlation_cholesky(ny, w)

        # Standardise, then whiten along both axes
        v = torch.linalg.solve_triangular(ly, r / sig, upper=False)
        v = torch.linalg.solve_triangular(lx, v.T, upper=False).T
        chisq = torch.sum(v**2)

        logdet = (2.0 * nx * torch.sum(torch.log(torch.diagonal(ly)))
                  + 2.0 * ny * torch.sum(torch.log(torch.diagonal(lx))))
        return chisq, logdet

    def log_likelihood(self, theta):
        """ Log-likelihood (torch scalar) for sampler parameters theta.
        Differentiable when theta requires gradients and the model
        rendering is smooth (oversample='auto' or None). """

        ninf = torch.tensor(-np.inf, dtype=torch.float64)
        out = self._residuals(theta)
        if out is None:
            return ninf
        residuals, sigma, widths = out

        total = torch.zeros((), dtype=torch.float64)
        for i in range(len(self.wavs)):
            terms = self._chisq_and_logdet(residuals[i], sigma[i], widths[i])
            if terms is None:
                return ninf
            chisq, logdet_corr = terms
            mask = self._mask_t[i]
            logdet = 2.0 * torch.sum(torch.log(sigma[i][mask])) + logdet_corr
            norm = self._n_unmasked[i] * np.log(2.0 * np.pi)
            total = total - 0.5 * (chisq + logdet + norm)

        return total

    def nested_log_likelihood(self, theta):
        """ Log-likelihood as a float, without gradients (for nested
        sampling). """

        with torch.no_grad():
            total_like = float(self.log_likelihood(
                torch.as_tensor(theta, dtype=torch.float64)))

        self.calls += 1

        if self.image_models.device.type == "mps":

            allocated = torch.mps.driver_allocated_memory()
            recommended = torch.mps.recommended_max_memory()

            fraction = allocated / recommended

            if (fraction > 0.50 or
                    (fraction > 0.25 and
                     self.calls - self.last_cache_clear >= 10)):

                torch.mps.synchronize()
                torch.mps.empty_cache()

                self.last_cache_clear = self.calls

        return total_like

    def nuts_log_posterior(self, z):
        """ Log posterior (torch scalar, differentiable) in the unconstrained
        space z used by NUTS, where the unit cube is u = sigmoid(z). The
        prior is uniform in u, so the posterior is the log-likelihood plus
        the log Jacobian of the sigmoid, sum log(u (1 - u)). """

        u = torch.sigmoid(z)
        log_jac = torch.sum(torch.nn.functional.logsigmoid(z)
                            + torch.nn.functional.logsigmoid(-z))
        return self.log_likelihood(self.phandler.sampler_prior(u)) + log_jac

    def chi_squared(self, theta):
        """ Total chi-square and number of unmasked pixels for sampler
        parameters theta, or (nan, nan) for invalid points. """

        with torch.no_grad():
            out = self._residuals(torch.as_tensor(theta, dtype=torch.float64))
            if out is None:
                return np.nan, np.nan
            residuals, sigma, widths = out

            total_chisq = 0.0
            for i in range(len(self.wavs)):
                terms = self._chisq_and_logdet(residuals[i], sigma[i],
                                               widths[i])
                if terms is None:
                    return np.nan, np.nan
                total_chisq += float(terms[0])

        return total_chisq, np.count_nonzero(self.contmaps)
