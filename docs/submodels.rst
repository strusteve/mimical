Custom submodels
================

A submodel is a class with:

* ``param_names``: list of parameter names, in order. These are the keys
  expected in the source's prior dictionary.
* ``update_parameters(parameters)``: takes a ``torch`` tensor of shape
  ``(n_filters, n_params)``.
* ``evaluate(x, y)``: surface brightness at pixel coordinates ``x``, ``y``
  (tensors with filters along the first axis).

Optionally, for exact rendering with ``oversample='auto'``:

* ``radial(r)``: surface brightness at elliptical radius ``r``, for
  elliptical profiles (requires attributes ``x_0``, ``y_0``, ``ellip``,
  ``cos_theta``, ``sin_theta``).
* ``transform(fy, fx)``: Fourier transform about the source position.

A minimal example, a circular Gaussian:

.. code-block:: python

    import torch

    class Gaussian(object):

        def __init__(self, parameters=torch.zeros((2, 4)), zp=23.9):
            self.param_names = ['mag', 'sigma', 'x_0', 'y_0']
            self.zp = zp
            self.update_parameters(parameters)

        def update_parameters(self, parameters):
            self.mag, self.sigma, self.x_0, self.y_0 = parameters.T
            self.flux = torch.pow(10, (self.zp - self.mag) / 2.5)

        def evaluate(self, x, y):
            s = (-1,) + (1,) * (x.dim() - 1)
            sig2 = self.sigma.reshape(s) ** 2
            r2 = ((x - self.x_0.reshape(s)) ** 2
                  + (y - self.y_0.reshape(s)) ** 2)
            return (self.flux.reshape(s) / (2 * torch.pi * sig2)
                    * torch.exp(-r2 / (2 * sig2)))

Use it like a built-in submodel: ``source['model'] = Gaussian()``.
