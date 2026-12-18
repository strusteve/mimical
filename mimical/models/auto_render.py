""" Automatic rendering of submodels in Fourier space, for convolution with
the PSF. Each submodel is rendered with the exact method it allows:

* With a transform method (e.g. Point): its exact Fourier transform.
* With a radial method (e.g. Sersic, whose surface brightness depends only
  on elliptical radius): an exact core and a smooth rest, below.
* With neither: Gauss-Legendre points per pixel, accurate only for models
  that are smooth on the pixel scale.

A radial submodel is split into two parts with a weight w(r): 1 inside a
radius r_inner, falling smoothly to 0 at r_outer.

* The core, I w, holds everything that is sharp on the pixel scale (a cusp,
  the steep edge of a small low-n profile). It is transformed exactly.
* The rest, I (1 - w), is smooth, so a few Gauss-Legendre points per pixel
  integrate it accurately, and the pixel grid holds it without aliasing.

The core's exact transform: I w is a round profile stretched along the minor
axis, so with s = r / r_outer and q = r_outer x (frequency in the round
frame),

    FT = 2 pi r_outer^2 (1 - ellip)
         x int_0^1 I(r_outer s) w(r_outer s) J0(2 pi q s) s ds,

and J0(2 pi q_i s_j) on fixed grids of q and s is a constant matrix: the
transform of any profile is one matrix-vector product.

Accuracy with the defaults: the PSF-convolved image differs from the exact
one by a fraction <= 1e-6 (root-sum-square over the image) for Sersic
profiles with r_eff 0.1-30 pixels, n 0.1-10 and ellip <= 0.8, centred
anywhere, for any PSF sampled at or above Nyquist (tested with the worst
such PSF). This biases each parameter by at most 1e-6 x S/N standard
deviations, S/N being the source's total S/N. The same holds for
undersampled filters given a finer PSF (see ImageModel's psf_oversample):
with a 4x oversampled PSF reaching 1.05 cycles per image pixel (JWST
F090W at 0.03"), the image differs from an exact reference that sums the
aliases directly by <= 5e-9. Larger sources need a larger
core (cap and fade_width): their edge sits in brighter light, and the sharp rim
of low-n profiles (at about r_eff) falls outside the core.
"""
import numpy as np
import torch
from scipy.special import j0

from .submodels import elliptical_radius


def largest_core(ellip_max, core_min=4., cap=24., fade_width=20.):
    """ The largest r_outer (major-axis pixels) of AutoRenderer.radii for
    ellip <= ellip_max, for any r_eff. """
    return max(core_min / (1 - ellip_max), cap) + fade_width / (1 - ellip_max)


class AutoRenderer:
    """ Fourier transforms of submodels on the FFT grid of an ImageModel
    (see the module docstring).

    Parameters
    ----------

    image_model : ImageModel
        Gives the pixel grid, padding and FFT shape. The FFT grid must hold
        the largest core anywhere in the image (see ImageModel).

    r_max : float
        The largest r_outer the fit can need (see largest_core).

    core_min, core_reff, cap, fade_width : float
        The core: r_inner = max(core_min / (1 - ellip),
        min(core_reff r_eff, cap)), r_outer = r_inner + fade_width /
        (1 - ellip), in major-axis pixels (core_min and fade_width are
        minor-axis pixels).

    gl_image, gl_pad : int
        Gauss-Legendre points per pixel axis for the rest, in the image and
        in the padding.

    dq : float
        Step of the q grid of the core's transform.
    """

    def __init__(self, image_model, r_max, core_min=4., core_reff=8.,
                 cap=24., fade_width=20., gl_image=3, gl_pad=2, dq=0.02):

        im = image_model
        self.image_model = im
        self.core_min, self.core_reff = core_min, core_reff
        self.cap, self.fade_width, self.dq = cap, fade_width, dq
        device, dt = im.device, im.dt

        # s nodes: 12-point Gauss-Legendre panels, logarithmic near the
        # centre (for cusps), then uniform
        x, w = np.polynomial.legendre.leggauss(12)
        edges = np.concatenate([[0.0], np.geomspace(1e-14, 0.05, 133),
                                np.arange(0.055, 1.0, 0.005), [1.0]])
        a, c = edges[:-1, None], edges[1:, None]
        s = (0.5 * (a + c) + 0.5 * (c - a) * x).ravel()
        ws = (0.5 * (c - a) * w).ravel()

        # q from -3 dq (J0 is even), so that interpolation near q = 0 has
        # points on both sides, up to the highest frequency of the grid
        self.f_max = 2 ** 0.5 * (im.n_alias + 0.5)
        q = np.arange(-3 * dq, self.f_max * r_max + 8 * dq, dq)
        self.s = torch.tensor(s, dtype=dt, device=device)
        self.sw = torch.tensor(s * ws, dtype=dt, device=device)
        self.j0_matrix = torch.tensor(
            j0(2 * np.pi * q[:, None] * s[None, :]), dtype=dt, device=device)

        # Frequencies of the FFT grid, every alias order (see
        # ImageModel.psf_convolve). The exact transforms include the pixel
        # box, unless the PSF already contains it
        self.fy, self.fx = im.fy, im.fx
        self.box = 1 if im.psf_pixel_box else im.pixel_box()

        # Gauss-Legendre points: per image pixel and per padding pixel
        p, height, width = im.pad, im.height, im.width
        inside = torch.zeros_like(im.base_xgrid, dtype=torch.bool)
        inside[p:p + height, p:p + width] = True
        self.inside = inside.reshape(-1)
        self.gl = [self._gl_points(k, dt, device) for k in (gl_image, gl_pad)]

    @staticmethod
    def _gl_points(k, dt, device):
        """ Offsets and weights of k x k Gauss-Legendre points on a unit
        pixel. """
        nodes, weights = np.polynomial.legendre.leggauss(k)
        dx, dy = np.meshgrid(nodes / 2, nodes / 2)
        w = np.outer(weights, weights) / 4
        return [torch.tensor(v.ravel(), dtype=dt, device=device)
                for v in (dx, dy, w)]

    def radii(self, model):
        """ r_inner and r_outer of the core in each filter (see
        AutoRenderer). """
        m = self.core_min / (1 - model.ellip)
        r_inner = torch.maximum(m, torch.clamp(self.core_reff * model.r_eff,
                                               max=self.cap))
        return r_inner, r_inner + self.fade_width / (1 - model.ellip)

    @staticmethod
    def taper(r, r_inner, r_outer):
        """ 1 inside r_inner, 0 outside r_outer: a step at the midpoint
        smoothed by a Gaussian of sigma (r_outer - r_inner) / 12 (the jumps
        left at r_inner and r_outer are 2e-9). """
        t = torch.clamp((r - r_inner) / (r_outer - r_inner), 0, 1)
        return 0.5 * torch.erfc((t - 0.5) * 12 / 2 ** 0.5)

    def rest(self, model, r_inner=None, r_outer=None):
        """ Pixel integrals of the model times (1 - w) over the padded
        grid, with Gauss-Legendre points (w = 0, and the model's evaluate
        method, if r_inner is None). """

        im = self.image_model
        nf = model.params.shape[0]
        xs, ys = im.base_xgrid.reshape(-1), im.base_ygrid.reshape(-1)

        parts = []
        for sel, (dx, dy, w) in zip((self.inside, ~self.inside), self.gl):
            x = (xs[sel].reshape(-1, 1) + dx).unsqueeze(0).expand(nf, -1, -1)
            y = (ys[sel].reshape(-1, 1) + dy).unsqueeze(0).expand(nf, -1, -1)
            if r_inner is None:
                values = model.evaluate(x, y)
            else:
                # I (1 - w), with the radius computed once. Inside
                # r_inner, 1 - w = 0, so r is raised to r_inner there
                # (keeping the radial profile and its gradient finite at
                # the centre)
                r = elliptical_radius(model, x, y)
                r = torch.maximum(r, r_inner[:, None, None])
                # The (slow) taper only inside r_outer
                near = r < r_outer[:, None, None]
                r_in = r_inner[:, None, None].expand_as(r)[near]
                r_out = r_outer[:, None, None].expand_as(r)[near]
                outer = torch.ones_like(r).masked_scatter(
                    near, 1 - self.taper(r[near], r_in, r_out))
                values = model.radial(r) * outer
            parts.append(torch.sum(values * w, dim=2))

        # Put both into the padded grid (out of place for autograd)
        out = torch.zeros(nf, xs.numel(), dtype=parts[0].dtype,
                          device=parts[0].device)
        out = out.index_copy(1, torch.nonzero(self.inside)[:, 0], parts[0])
        out = out.index_copy(1, torch.nonzero(~self.inside)[:, 0], parts[1])
        return out.reshape(nf, *im.base_xgrid.shape)

    def core(self, model, r_inner, r_outer):
        """ Exact Fourier transform of the core, I w, at the frequencies
        fy, fx (times the pixel box, see __init__), relative to pixel
        [0, 0] of the padded grid. """

        ellip = model.ellip[:, None, None]

        # The radial integral on the q grid, for each filter
        r = r_outer[:, None] * self.s
        profile = model.radial(r) * self.taper(r, r_inner[:, None],
                                               r_outer[:, None])
        nq = int(self.f_max * float(r_outer.detach().max()) / self.dq) + 10
        if nq > len(self.j0_matrix):
            raise ValueError("The core is larger than the FFT grid allows: "
                             "an ellipticity above the ellip_max of the "
                             "ImageModel?")
        g = (profile * self.sw) @ self.j0_matrix[:nq].T

        # q at each frequency of the FFT grid (clamped above 0, so that the
        # gradient of sqrt stays finite at the zero frequency)
        c = model.cos_theta[:, None, None]
        s = model.sin_theta[:, None, None]
        q2 = ((self.fx * c + self.fy * s) ** 2
              + ((1 - ellip) * (self.fy * c - self.fx * s)) ** 2)
        q = torch.sqrt(torch.clamp(q2, min=1e-300))

        # g at those q, by cubic Lagrange interpolation
        u = r_outer[:, None, None] * q / self.dq + 3
        i = torch.floor(u).long()
        t = u - i

        def at(k):
            idx = (i + k).reshape(len(g), -1)
            return torch.gather(g, 1, idx).reshape(i.shape)

        gq = (-t * (t - 1) * (t - 2) / 6 * at(-1)
              + (t + 1) * (t - 1) * (t - 2) / 2 * at(0)
              - (t + 1) * t * (t - 2) / 2 * at(1)
              + (t + 1) * t * (t - 1) / 6 * at(2))

        r_outer = r_outer[:, None, None]
        return (2 * torch.pi * r_outer ** 2 * (1 - ellip) * gq * self.box
                * self.shift(model))

    def shift(self, model):
        """ Fourier transform of a point at the source position, relative
        to pixel [0, 0] of the padded grid. """
        im = self.image_model
        y0 = (model.y_0 - im.y[0])[:, None, None]
        x0 = (model.x_0 - im.x[0])[:, None, None]
        return torch.exp(-2j * torch.pi * (self.fy * y0 + self.fx * x0))

    def smooth_spectrum(self, image):
        """ Fourier transform of the pixel integrals of a smooth image on
        the padded grid, at the frequencies fy, fx. It has no power above
        the pixel grid's Nyquist limit, so its higher alias orders are 0;
        the pixel box is divided out if the PSF contains it. """

        im = self.image_model
        spectrum = torch.fft.rfft2(image, s=im.fft_shape)
        if im.psf_pixel_box:
            ny, nx = im.fft_shape
            spectrum = spectrum / (
                torch.sinc(torch.fft.fftfreq(ny, dtype=im.dt,
                                             device=im.device))[:, None]
                * torch.sinc(torch.fft.rfftfreq(nx, dtype=im.dt,
                                                device=im.device)))
        k, (ny, nx) = im.n_alias, spectrum.shape[-2:]
        return torch.nn.functional.pad(spectrum, (k * nx, k * nx,
                                                  k * ny, k * ny))

    def spectrum(self, model):
        """ Fourier transform of the model's pixel integrals over the
        padded grid, at the frequencies fy, fx, by the method the submodel
        allows (see the module docstring). """

        if hasattr(model, 'transform'):
            return (model.transform(self.fy, self.fx) * self.box
                    * self.shift(model))
        if not hasattr(model, 'radial'):
            return self.smooth_spectrum(self.rest(model))

        r_inner, r_outer = self.radii(model)
        rest = self.rest(model, r_inner, r_outer)
        return (self.smooth_spectrum(rest)
                + self.core(model, r_inner, r_outer))
