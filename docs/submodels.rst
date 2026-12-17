Custom submodels
================

A submodel is a class with:

* ``param_names``: list of parameter names, in order. These are the keys
  expected in the source's prior dictionary. Name the ellipticity and
  position angle (radians, period pi) ``ellip`` and ``theta`` so that
  ``theta`` is sampled periodically (see :doc:`prior`).
* ``update_parameters(parameters)``: takes a ``torch`` tensor of shape
  ``(n_filters, n_params)``.
* ``evaluate(x, y)``: surface brightness at pixel coordinates ``x``, ``y``
  (tensors with filters along the first axis).

Optionally, for exact rendering with ``oversample='auto'`` (see
:doc:`fitting`):

* ``transform(fy, fx)``: the Fourier transform of the profile about the
  source position, at frequencies ``fy``, ``fx`` in cycles per pixel. The
  profile is then rendered exactly. Mimical handles the pixel integration
  and the shift to ``(x_0, y_0)``.
* ``radial(r)``: surface brightness at elliptical radius ``r`` (major-axis
  pixels), for profiles that depend only on elliptical radius. The core of
  the profile is then transformed exactly. It needs the attributes ``x_0``,
  ``y_0``, ``ellip``, ``cos_theta``, ``sin_theta`` and ``r_eff`` (the
  half-light radius, which sets the size of the core).

If a submodel has both, ``transform`` is used. Submodels with neither are
integrated with Gauss-Legendre points in each pixel.

Example: an elliptical Gaussian with all three methods:

.. code-block:: python

    import math
    import torch
    from mimical.models.submodels import elliptical_radius


    class Gaussian(object):
        """ Elliptical Gaussian submodel. Parameters (one row per filter): mag,
        sigma (along the major axis, pixels), x_0, y_0, ellip (1 - axis ratio)
        and theta (radians). """

        def __init__(self, parameters=torch.zeros((2, 6)), zp=23.9):
            self.param_names = ['mag', 'sigma', 'x_0', 'y_0', 'ellip', 'theta']
            self.zp = zp
            self.update_parameters(parameters)

        def update_parameters(self, parameters):
            self.params = parameters
            (self.mag, self.sigma, self.x_0, self.y_0,
             self.ellip, self.theta) = parameters.T
            self.cos_theta = torch.cos(self.theta)
            self.sin_theta = torch.sin(self.theta)
            self.flux = torch.pow(10, (self.zp - self.mag) / 2.5)
            # Half-light radius, used by oversample='auto' to size the core
            self.r_eff = self.sigma * math.sqrt(2 * math.log(2))

        def radial(self, r):
            """ Surface brightness at elliptical radius r (major-axis pixels);
            r has the filters along its first axis. """
            s = (-1,) + (1,) * (r.dim() - 1)
            sigma = self.sigma.reshape(s)
            peak = (self.flux.reshape(s)
                    / (2 * torch.pi * sigma**2 * (1 - self.ellip.reshape(s))))
            return peak * torch.exp(-r**2 / (2 * sigma**2))

        def evaluate(self, x, y):
            """ Surface brightness at the points (x, y), which have the
            filters along their first axis. """
            return self.radial(elliptical_radius(self, x, y))

        def transform(self, fy, fx):
            """ Fourier transform about the source position at frequencies
            (fy, fx), in cycles per pixel. """
            c = self.cos_theta[:, None, None]
            s = self.sin_theta[:, None, None]
            q = 1 - self.ellip[:, None, None]
            k2 = (fx * c + fy * s)**2 + (q * (fy * c - fx * s))**2
            sigma = self.sigma[:, None, None]
            return (self.flux[:, None, None]
                    * torch.exp(-2 * torch.pi**2 * sigma**2 * k2))

Use it like a built-in submodel:

.. code-block:: python

    source = {'model': Gaussian(),
              'mag': Uniform(20, 30), 'sigma': Uniform(0.5, 10),
              'x_0': Uniform(45, 55), 'y_0': Uniform(45, 55),
              'ellip': Uniform(0, 0.8), 'theta': Uniform(0, np.pi)}
