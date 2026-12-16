from .rotationmodels import Rotator
from .auto_render import AutoRenderer, largest_core
from .psf import taper_edges
from functools import partial
import numpy as np
import torch
from scipy.fft import next_fast_len
torch.set_default_dtype(torch.float64)


class ImageModel(object):
    """ Renders submodels on a pixel grid, convolved with the PSF.

    Parameters
    ----------

    x : 1dtensor
        The x-axis coordinates of the image
        (e.g. torch.arange(image.shape[1])).

    y : 1dtensor
        The y-axis coordinates of the image
        (e.g. torch.arange(image.shape[0])).

    submodels : list
        List of submodels used in the fit (e.g. for two component Sersic this
        is [Sersic(), Sersic()]).

    psf : 3dtensor or None
        The PSF of each filter, shape (filters, H, W), with H and W odd.
        None renders the submodels without convolution.

    oversample : 'auto', int, list of ints or None
        How the submodels are integrated over the pixels. 'auto' (default)
        renders each in Fourier space by the exact method it allows (see
        models.auto_render): its transform, or an exact core near its centre
        and Gauss-Legendre points elsewhere. It is accurate and smooth in
        every parameter, and needs a PSF. An integer
        oversamples by that factor (the whole image, or a centred window of
        length oversample_bl), a list of integer factors oversamples the
        annuli of oversample_radii about each submodel's mean centre across
        filters (the same annuli in every filter), and None samples pixel
        centres.

    oversample_bl : int
        Length of centred square in which to oversample.

    oversample_radii : list of floats
        Outer radii (pixels, increasing) of the annuli oversampled by the
        factors in oversample, one per factor; pixel centres are used
        beyond the last.

    rotmethod : str
        How the PSF is rotated by psf_pa (see models.Rotator): 'bicubic'
        (default) or 'bilinear' interpolation, 'fourier' (exact for
        Nyquist-sampled PSFs) or 'intersection' (pixel overlaps).

    device, dt : torch.device, torch.dtype
        Device and precision of the rendering. Default float64; MPS
        (Apple Silicon GPUs) needs torch.float32.

    pad : int or None
        Pixels added on every side of the image before convolution, so
        that light from just outside the image is scattered into it by the
        PSF, as in the real image. None pads by the PSF half-width; 0
        renders the image alone (light from outside is lost). The returned
        image has the original size.

    ellip_max : float
        The largest ellipticity the 'auto' method will be given. The FFT
        grid is enlarged to hold the largest core (see
        models.auto_render.largest_core) anywhere in the image.

    core_cap, core_fade_width : float
        Core size for the 'auto' method (see models.auto_render.AutoRenderer
        cap and fade_width). The defaults are accurate for r_eff up to 30
        pixels; larger sources need larger values.

    psf_pixel_box : bool
        Whether the PSF contains the pixel average, as empirical and
        detector-sampled PSFs do. If True (default), the one-pixel box is
        divided out of its Fourier transform on the FFT grid, because the
        model is already integrated over each pixel. Set False for PSFs
        that are point samples, or with oversample=None.

    psf_taper : int or None
        Width (pixels) over which the PSF stamp is tapered smoothly to zero
        at its edges (see models.psf.taper_edges), so that sub-pixel shifts
        of compact sources do not depend on the FFT grid size. None or 0
        for no taper.
    """

    def __init__(self, x, y, submodels, psf, oversample='auto',
                 oversample_bl=None, oversample_radii=None,
                 rotmethod='bicubic', device=torch.device('cpu'),
                 dt=torch.float64, pad=None, ellip_max=0.8, core_cap=24.,
                 core_fade_width=20., psf_pixel_box=True, psf_taper=10):

        if torch.device(device).type == 'mps' and dt == torch.float64:
            raise ValueError("MPS (Apple Silicon GPUs) has no float64: "
                             "pass dt=torch.float32 to render on MPS.")
        self.device = device
        self.dt = dt
        self.psf_pixel_box = psf_pixel_box

        # Pad the grid by whole pixels on every side (see render)
        if psf is None:
            pad = 0
        elif pad is None:
            pad = psf.shape[-1] // 2
        self.pad = pad
        self.height, self.width = len(y), len(x)
        steps = torch.arange(1, pad + 1)
        x = torch.cat([x[0] - steps.flip(0), x, x[-1] + steps])
        y = torch.cat([y[0] - steps.flip(0), y, y[-1] + steps])

        self.x = x.to(self.dt).to(self.device)
        self.y = y.to(self.dt).to(self.device)
        self.n_params_per_source = [i.params.shape[1] for i in submodels]
        self.submodels = submodels

        # Pixel coordinates of the padded grid
        self.base_xgrid, self.base_ygrid = torch.meshgrid(self.x,
                                                          self.y,
                                                          indexing='xy')

        if psf is not None:
            self.psf = psf.to(self.dt).to(self.device)
            if psf_taper:
                self.psf = taper_edges(self.psf, psf_taper)

            height, width = self.base_xgrid.shape
            ph, pw = self.psf.shape[-2:]
            if ph % 2 == 0 or pw % 2 == 0:
                raise ValueError("PSF dimensions must be odd to ensure "
                                 "unambiguous pixel centring.")

            # Circular convolution. Light wraps around the FFT grid, but
            # only into the padding (removed after convolving) as long as
            # the grid is at least the image plus pad + PSF half-width
            self.fft_shape = (
                next_fast_len(height + max(0, ph // 2 - pad), real=True),
                next_fast_len(width + max(0, pw // 2 - pad), real=True))
            self.psf_fft = self.psf_transform(self.psf)

        else:
            self.psf = psf
            self.fft_shape = self.base_xgrid.shape

        # Fourier transform of the PSF last rotated without a gradient, and
        # its angles (see render)
        self._rotated_key, self._rotated_fft = None, None

        self.ellip_max = ellip_max
        self.core_cap, self.core_fade_width = core_cap, core_fade_width
        self.auto_renderer = None
        self.update_oversampling(oversample, oversample_bl,
                                 oversample_radii)

        rotator = Rotator(device=self.device, dt=self.dt)
        if rotmethod in ('bilinear', 'bicubic'):
            self.rotator = partial(rotator.interpolation, mode=rotmethod)
        elif rotmethod == 'fourier':
            self.rotator = rotator.fourier
        elif rotmethod == 'intersection':
            rotator.load_square_predictor()
            self.rotator = rotator.intersection
        else:
            raise ValueError("rotmethod must be 'bilinear', 'bicubic', "
                             "'fourier' or 'intersection'.")

    def update_parameters(self, submodel_params, psf_pa):
        """ Update the submodel parameters and psf position angles. """

        submodel_params = submodel_params.to(self.dt).to(self.device)
        start = 0
        for submodel, n in zip(self.submodels, self.n_params_per_source):
            submodel.update_parameters(submodel_params[:, start:start + n])
            start += n
        self.psf_pa = psf_pa.to(self.dt).to(self.device)

    def update_oversampling(self, oversample=None, oversample_bl=None,
                            oversample_radii=None):
        """ Update the oversampling parameters. """

        self.oversample = oversample
        self.oversample_bl = oversample_bl
        self.oversample_radii = oversample_radii
        if isinstance(oversample, list):
            radii = oversample_radii
            if (not isinstance(radii, list) or len(radii) != len(oversample)
                    or any(r1 >= r2 for r1, r2 in zip(radii, radii[1:]))
                    or not all(isinstance(f, int) and f >= 1
                               for f in oversample)):
                raise ValueError("Annuli oversampling needs oversample, a "
                                 "list of integer factors, and "
                                 "oversample_radii, a list of increasing "
                                 "radii of the same length.")
        if oversample == 'auto' and self.auto_renderer is None:
            self._setup_auto()

    def _setup_auto(self):
        """ Enlarge the FFT grid so that the largest core centred anywhere
        in the image wraps round only into the padding, and set up the
        AutoRenderer. """

        # The exact transforms hold no detail beyond what a band-limited PSF
        # passes, so without one they are not pixel integrals
        if self.psf is None:
            raise ValueError("oversample='auto' needs a PSF; without one, "
                             "use an integer oversample or None.")
        r_max = largest_core(self.ellip_max, cap=self.core_cap,
                             fade_width=self.core_fade_width)
        self.fft_shape = tuple(
            max(n, next_fast_len(int(np.ceil(size + self.pad + r_max)),
                                 real=True))
            for n, size in zip(self.fft_shape, (self.height, self.width)))
        self.psf_fft = self.psf_transform(self.psf)
        self._rotated_key = None
        self.auto_renderer = AutoRenderer(self, r_max, cap=self.core_cap,
                                          fade_width=self.core_fade_width)

    def render(self):
        """ Render the ImageModel onto its pixel grid. """

        # Fourier transform of every submodel's pixel integrals (see
        # models.auto_render), or the submodels evaluated over the pixel grid
        if self.oversample == 'auto':
            spectrum = sum(self.auto_renderer.spectrum(submodel)
                           for submodel in self.submodels)
        else:
            model_image = sum(self.evaluate_over_grid(submodel)
                              for submodel in self.submodels)
            if self.psf is None:
                return model_image
            spectrum = torch.fft.rfft2(model_image, s=self.fft_shape)

        # Rotate the PSF if desired, then convolve. Without a gradient
        # (psf_pa fixed) the rotated PSF is kept and reused while psf_pa is
        # unchanged
        if (self.psf_pa == 0).all():
            psf_fft = self.psf_fft
        elif self.psf_pa.requires_grad:
            psf_fft = self.rotated_psf_fft()
        else:
            key = tuple(self.psf_pa.tolist())
            if key != self._rotated_key:
                self._rotated_key = key
                self._rotated_fft = self.rotated_psf_fft()
            psf_fft = self._rotated_fft

        return self.psf_convolve(spectrum, psf_fft)

    def rotated_psf_fft(self):
        """ Fourier transform of the PSF rotated by psf_pa. """

        psf_rot = self.rotator(self.psf, self.psf_pa)
        psf_rot = psf_rot / torch.sum(psf_rot, (1, 2))[:, None, None]
        return self.psf_transform(psf_rot)

    def psf_transform(self, psf):
        """ Fourier transform of the PSF on the FFT grid. If psf_pixel_box,
        the one-pixel box the PSF contains is divided out, since the model
        is already integrated over each pixel. """
        psf_fft = torch.fft.rfft2(psf, s=self.fft_shape)
        if self.psf_pixel_box:
            fy = torch.fft.fftfreq(self.fft_shape[0], dtype=self.dt,
                                   device=self.device)[:, None]
            fx = torch.fft.rfftfreq(self.fft_shape[1], dtype=self.dt,
                                    device=self.device)[None, :]
            psf_fft = psf_fft / (torch.sinc(fy) * torch.sinc(fx))
        return psf_fft

    def evaluate_over_grid(self, model):
        """ Pixel values of a submodel over the padded grid, by the
        oversampling method chosen (any but 'auto'). """

        oversample = self.oversample
        bl, radii = self.oversample_bl, self.oversample_radii

        # Pixel centres
        if oversample is None:
            return self.homogeneous_oversampling(model, 1)

        # The whole grid
        elif (isinstance(oversample, (int, float))
              and bl is None and radii is None):
            return self.homogeneous_oversampling(model, oversample)

        # A centred window
        elif (isinstance(oversample, (int, float))
              and isinstance(bl, (int, float)) and radii is None):
            return self.window_oversampling(model, oversample, bl)

        # Annuli about the submodel's centre
        elif (isinstance(oversample, list) and isinstance(radii, list)
              and bl is None):
            return self.annuli_oversampling(model, oversample, radii)

        else:
            raise ValueError("Invalid oversampling: oversample must be "
                             "None, an integer (optionally with "
                             "oversample_bl), or a list of integers with "
                             "oversample_radii.")

    def subpixel_mean(self, model, xpix, ypix, factor):
        """ Mean of the model over factor x factor evenly spaced points in
        each of the pixels centred at (xpix, ypix) (1D tensors). Returns
        shape (n_filters, n_pixels); factor 1 samples pixel centres. """

        shift = (torch.arange(factor, device=self.device, dtype=self.dt)
                 - ((factor - 1) / 2)) * (1 / factor)
        shift_x, shift_y = torch.meshgrid(shift, shift, indexing="xy")

        n_filters = model.params.shape[0]
        xgrid = (xpix[:, None, None] + shift_x).reshape(len(xpix), -1)
        ygrid = (ypix[:, None, None] + shift_y).reshape(len(ypix), -1)
        xgrid = xgrid.unsqueeze(0).expand(n_filters, -1, -1)
        ygrid = ygrid.unsqueeze(0).expand(n_filters, -1, -1)

        return model.evaluate(xgrid, ygrid).mean(dim=2)

    def homogeneous_oversampling(self, model, oversample):
        """ Oversample the entire image by the factor provided. """

        evaluation = self.subpixel_mean(model, self.base_xgrid.flatten(),
                                        self.base_ygrid.flatten(), oversample)
        return evaluation.reshape(model.params.shape[0],
                                  len(self.y),
                                  len(self.x))

    def window_oversampling(self, model, oversample, oversample_bl):
        """ Oversample a centred square window of side oversample_bl, and
        sample pixel centres outside it. """

        model_image = torch.zeros((model.params.shape[0],
                                   *self.base_xgrid.shape),
                                  device=self.device,
                                  dtype=self.dt)

        # Inside box
        y0 = max(0, (len(self.y) - oversample_bl) // 2)
        x0 = max(0, (len(self.x) - oversample_bl) // 2)
        curr_mask = torch.zeros_like(self.base_xgrid, dtype=torch.bool)
        curr_mask[y0:y0 + oversample_bl, x0:x0 + oversample_bl] = True

        model_image[:, curr_mask] = self.subpixel_mean(
            model, self.base_xgrid[curr_mask], self.base_ygrid[curr_mask],
            oversample)

        # Outside box (empty if the box covers the whole grid)
        if not curr_mask.all():
            model_image[:, ~curr_mask] = self.subpixel_mean(
                model, self.base_xgrid[~curr_mask],
                self.base_ygrid[~curr_mask], 1)

        return model_image

    def annuli_oversampling(self, model, oversample, oversample_radii):
        """ Oversample annuli about the submodel's centre: pixels within
        oversample_radii[0] by oversample[0], those between
        oversample_radii[0] and oversample_radii[1] by oversample[1], and so
        on, and pixel centres beyond the last radius. The same annuli are
        used in every filter, about the submodel's mean centre across
        filters. """

        # Distance of each pixel from the mean centre across filters (no
        # gradient: it only chooses each pixel's factor)
        with torch.no_grad():
            r = torch.sqrt((self.base_xgrid - model.x_0.mean()).square()
                           + (self.base_ygrid - model.y_0.mean()).square())

        radii = torch.as_tensor(oversample_radii, dtype=self.dt,
                                device=self.device)
        annulus = torch.searchsorted(radii, r.flatten()).reshape(r.shape)

        model_image = torch.zeros((model.params.shape[0], *r.shape),
                                  device=self.device, dtype=self.dt)
        for i, factor in enumerate(list(oversample) + [1]):
            mask = annulus == i
            if not mask.any():
                continue
            model_image[:, mask] = self.subpixel_mean(
                model, self.base_xgrid[mask], self.base_ygrid[mask], factor)

        return model_image

    def psf_convolve(self, spectrum, psf_fft):
        """ Convolve the model image, given by its Fourier transform
        (rfft2 with s=self.fft_shape), with a PSF given by its Fourier
        transform. Returns the image without its padding. """

        ph, pw = self.psf.shape[-2:]
        y0 = ph // 2 + self.pad
        x0 = pw // 2 + self.pad

        conv_im = torch.fft.irfft2(spectrum * psf_fft, s=self.fft_shape)

        return conv_im[..., y0:y0 + self.height, x0:x0 + self.width]
