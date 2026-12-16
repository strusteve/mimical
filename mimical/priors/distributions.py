import math
import numpy as np
import torch
from scipy.special import ndtri as _ndtri_np


class Prior(object):
    """ Base class for Mimical priors.

    A prior maps a unit-cube value u in (0, 1) to a parameter value through
    its quantile function (inverse CDF). Calling it works on floats, numpy
    arrays (as used by the nested sampler) and torch tensors (differentiably,
    as used by gradient-based samplers). """

    def __call__(self, u):
        if isinstance(u, torch.Tensor):
            return self._quantile(u, torch, torch.special.ndtri)
        return self._quantile(np.asarray(u, dtype=float), np, _ndtri_np)

    def _quantile(self, u, xp, ndtri):
        raise NotImplementedError

    def sample(self, size=None, rng=None):
        """ Draw random samples from the prior. """
        rng = np.random.default_rng(rng)
        return self(rng.uniform(size=size))

    def __repr__(self):
        args = ", ".join(f"{k}={v:g}" for k, v in vars(self).items()
                         if not k.startswith('_'))
        return f"{type(self).__name__}({args})"


class Uniform(Prior):
    """ Uniform between low and high. """

    def __init__(self, low, high):
        if not high > low:
            raise ValueError("Uniform prior needs high > low.")
        self.low, self.high = float(low), float(high)

    def _quantile(self, u, xp, ndtri):
        return self.low + (self.high - self.low) * u


class LogUniform(Prior):
    """ Uniform in log between low and high (both > 0). """

    def __init__(self, low, high):
        if not (high > low > 0):
            raise ValueError("LogUniform prior needs high > low > 0.")
        self.low, self.high = float(low), float(high)
        self._la, self._lb = math.log(low), math.log(high)

    def _quantile(self, u, xp, ndtri):
        return xp.exp(self._la + (self._lb - self._la) * u)


class Normal(Prior):
    """ Gaussian with mean mu and standard deviation sigma. """

    def __init__(self, mu, sigma):
        if not sigma > 0:
            raise ValueError("Normal prior needs sigma > 0.")
        self.mu, self.sigma = float(mu), float(sigma)

    def _quantile(self, u, xp, ndtri):
        return self.mu + self.sigma * ndtri(u)


class TruncatedNormal(Prior):
    """ Gaussian with mean mu and standard deviation sigma, truncated to
    [low, high]. """

    def __init__(self, mu, sigma, low=-np.inf, high=np.inf):
        if not sigma > 0:
            raise ValueError("TruncatedNormal prior needs sigma > 0.")
        if not high > low:
            raise ValueError("TruncatedNormal prior needs high > low.")
        self.mu, self.sigma = float(mu), float(sigma)
        self.low, self.high = float(low), float(high)
        cdf = (lambda z: 0.5 * math.erfc(-z / math.sqrt(2)))
        self._ca = cdf((self.low - self.mu) / self.sigma)
        self._cb = cdf((self.high - self.mu) / self.sigma)

    def _quantile(self, u, xp, ndtri):
        return self.mu + self.sigma * ndtri(self._ca
                                            + (self._cb - self._ca) * u)


class LogNormal(Prior):
    """ Log-normal: ln(x) is Gaussian with mean mu and standard deviation
    sigma. """

    def __init__(self, mu, sigma):
        if not sigma > 0:
            raise ValueError("LogNormal prior needs sigma > 0.")
        self.mu, self.sigma = float(mu), float(sigma)

    def _quantile(self, u, xp, ndtri):
        return xp.exp(self.mu + self.sigma * ndtri(u))


def check_prior(value, label):
    """ Raise an informative error for callables that are not Mimical
    priors (e.g. scipy.stats '.isf' methods from older scripts). """

    if callable(value) and not isinstance(value, Prior):
        raise TypeError(
            f"Prior '{label}' must be a Mimical prior (mimical.Uniform, "
            "LogUniform, Normal, TruncatedNormal or LogNormal), not "
            f"{value!r}. For example, replace "
            "scipy.stats.uniform(lo, hi - lo).isf with "
            "mimical.Uniform(lo, hi).")
