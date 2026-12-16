import torch

from .special import sersic_bn


def elliptical_radius(model, x, y):
    """ Elliptical radius (major-axis pixels) of the points (x, y) about a
    submodel's centre; x and y have the filters along their first axis. """
    shape = (-1,) + (1,) * (x.dim() - 1)
    dx, dy = x - model.x_0.reshape(shape), y - model.y_0.reshape(shape)
    c, s = model.cos_theta.reshape(shape), model.sin_theta.reshape(shape)
    q = 1 - model.ellip.reshape(shape)
    r2 = (dx * c + dy * s) ** 2 + ((dy * c - dx * s) / q) ** 2
    # Clamped above 0, so that the gradient of sqrt stays finite at the
    # centre
    return torch.sqrt(torch.clamp(r2, min=1e-300))


class Sersic(object):
    """ Sersic submodel. Parameters (one row per filter): mag, r_eff
    (half-light radius along the major axis, pixels), n, x_0, y_0, ellip
    (1 - axis ratio) and theta (radians). """

    def __init__(self, parameters=torch.zeros((2, 7)), zp=23.9):

        self.param_names = ['mag', 'r_eff', 'n', 'x_0',
                            'y_0', 'ellip', 'theta']
        self.zp = zp
        self.update_parameters(parameters)

    def update_parameters(self, parameters):

        self.params = parameters
        self.mag = parameters[:, 0]
        self.r_eff = parameters[:, 1]
        self.n = parameters[:, 2]
        self.x_0 = parameters[:, 3]
        self.y_0 = parameters[:, 4]
        self.ellip = parameters[:, 5]
        self.theta = parameters[:, 6]

        # Exact b_n, so that r_eff is the half-light radius for any n
        self.bn = sersic_bn(self.n)

        self.cos_theta = torch.cos(self.theta)
        self.sin_theta = torch.sin(self.theta)

        # Surface brightness at r_eff from the total flux (Peng et al.
        # 2002, Equation 7)
        flux = torch.pow(10, (self.zp-self.mag)/2.5)
        total_per_amplitude = (2 * torch.pi * self.r_eff.square()
                               * torch.exp(self.bn
                                           + torch.special.gammaln(2*self.n))
                               * self.n * self.bn**(-2*self.n)
                               * (1. - self.ellip))
        self.amplitude = flux / total_per_amplitude

    def evaluate(self, x, y):
        """ Surface brightness at the points (x, y), which have the
        filters along their first axis. """
        return self.radial(elliptical_radius(self, x, y))

    def radial(self, r):
        """ Surface brightness at elliptical radius r (pixels along the
        major axis; r > 0). r has the filters along its first axis. """

        shape = (-1,) + (1,) * (r.dim() - 1)
        amplitude, n, bn, r_eff = (p.reshape(shape) for p in
                                   (self.amplitude, self.n, self.bn,
                                    self.r_eff))
        # (r / r_eff)^(1/n), as exp(log) is faster than pow
        return amplitude * torch.exp(-bn * (torch.exp(torch.log(r / r_eff)
                                                      / n) - 1))


class Point(object):
    """ Point-source submodel, with parameters mag, x_0 and y_0 (one row
    per filter). With oversample='auto' it is rendered
    exactly in Fourier space (see transform), at any sub-pixel position;
    the other oversampling methods put all its light in the pixel nearest
    to it (see evaluate). """

    def __init__(self, parameters=torch.zeros((2, 3)), zp=23.9):

        self.param_names = ['mag', 'x_0', 'y_0']
        self.zp = zp
        self.update_parameters(parameters)

    def update_parameters(self, parameters):

        self.params = parameters
        self.mag = parameters[:, 0]
        self.x_0 = parameters[:, 1]
        self.y_0 = parameters[:, 2]

        self.flux = torch.pow(10, (self.zp-self.mag)/2.5)

    def transform(self, fy, fx):
        """ Fourier transform about the source position, at frequencies
        (fy, fx): the flux, at every frequency. """
        return self.flux[:, None, None] * torch.ones_like(fy * fx)

    def evaluate(self, x, y):
        """ The flux in the pixel nearest the source and 0 elsewhere, for
        the pixel-grid oversampling methods. """

        dx = (x - torch.round(self.x_0)[:, None, None]).square()
        dy = (y - torch.round(self.y_0)[:, None, None]).square()
        return ((dx < 0.25) & (dy < 0.25)) * self.flux[:, None, None]
