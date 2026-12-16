import numpy as np
import torch


def polynomial(unit_cube, param_prior_dist, poly_order, wavs):
    """ Sample polynomial values at equally spaced wavelength nodes and
    return the coefficients (lowest order first). With poly_order + 1 nodes
    the fit is exact interpolation, done here with the inverse Vandermonde
    matrix. """

    wavs = np.asarray(wavs, dtype=float)
    nodes = np.linspace(wavs[0], wavs[-1], poly_order + 1)
    vinv = np.linalg.inv(np.vander(nodes, poly_order + 1, increasing=True))

    values = (unit_cube[:poly_order+1] *
              (param_prior_dist[1] - param_prior_dist[0]) +
              param_prior_dist[0])

    return torch.as_tensor(vinv, dtype=values.dtype) @ values


def polynomial_values(coeffs, wavs):
    """ Evaluate a polynomial (lowest order first) at each wavelength. """

    vander = np.vander(np.asarray(wavs, dtype=float), len(coeffs),
                       increasing=True)
    return torch.as_tensor(vander, dtype=coeffs.dtype) @ coeffs


def powerlaw(unit_cube, param_prior_dist, powerbounds, wavs):
    """ Sample power-law endpoint values and exponent and return the
    coefficients [a_0, a_1, a_2] of a_0 + a_1 * wav**a_2. """

    w0, w1 = float(wavs[0]), float(wavs[-1])

    def uniform(u, bounds):
        return u * (bounds[1] - bounds[0]) + bounds[0]

    # Exponent, and the values at the first and last wavelength
    a_2 = uniform(unit_cube[2], powerbounds)
    y_min = uniform(unit_cube[0], param_prior_dist)
    y_max = uniform(unit_cube[1], param_prior_dist)

    # Calculate coefficients.
    a_1 = (y_max - y_min) / (w1**a_2 - w0**a_2)
    a_0 = y_min - a_1 * w0**a_2

    return torch.stack([a_0, a_1, a_2])


def powerlaw_values(coeffs, wavs):
    """ Evaluate a_0 + a_1 * wav**a_2 at each wavelength. """

    wavs = torch.as_tensor(np.asarray(wavs, dtype=float), dtype=coeffs.dtype)
    return coeffs[0] + coeffs[1] * wavs**coeffs[2]
