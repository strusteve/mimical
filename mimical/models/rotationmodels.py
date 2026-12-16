from ..utils import MLP
from ..utils import SquareIntersectionPredictor
from ..utils import train_nn
import torch
import os
import torch.nn.functional as nnf

torch.set_default_dtype(torch.float64)
install_dir = os.path.dirname(os.path.realpath(__file__))
netdir = (install_dir + "/utils/neural_networks").replace("/models", "")


class Rotator(object):
    """ Rotation of a stack of images (filters, H, W) about their centres
    by an angle per image (degrees, anticlockwise), by interpolation,
    Fourier shears or pixel overlaps. """

    def __init__(self, device=torch.device("cpu"), dt=torch.float64):

        self.device = device
        self.dt = dt
        self.square_predictor = None

        offset_y, offset_x = torch.meshgrid(torch.tensor([-1, 0, 1],
                                                         device=device,
                                                         dtype=self.dt),
                                            torch.tensor([-1, 0, 1],
                                                         device=device,
                                                         dtype=self.dt),
                                            indexing="ij")

        self.offsets = torch.stack((offset_x, offset_y), dim=0)

    def load_square_predictor(self):
        """ Load the network that predicts pixel-square overlaps, used by
        intersection. If its weights are missing, it is first trained (in
        float32, as train_nn's data are) and saved. """

        path = netdir + "/square_intersection_nn.pth"
        if not os.path.isfile(path):
            train_nn(MLP().float())
        model = MLP().to(self.dt).to(self.device)
        model.load_state_dict(torch.load(path, map_location=self.device))
        self.square_predictor = SquareIntersectionPredictor(model)

    def interpolation(self, images, angles, mode="bicubic"):
        """
        Fully vectorised image-cube rotation function based on the
        classic interpolation method. mode is 'bilinear' or 'bicubic';
        bicubic is more accurate and its gradient with respect to the angle
        is continuous, as gradient-based samplers need, but it may leave
        small negative values next to sharp, undersampled PSF cores.
        """

        images4 = images.unsqueeze(1)

        theta = torch.zeros((images.shape[0], 2, 3),
                            device=images.device,
                            dtype=self.dt)

        # Build affine-rotation matrix
        theta[:, 0, 0] = torch.cos(torch.deg2rad(angles))
        theta[:, 0, 1] = -torch.sin(torch.deg2rad(angles))
        theta[:, 1, 0] = torch.sin(torch.deg2rad(angles))
        theta[:, 1, 1] = torch.cos(torch.deg2rad(angles))

        # Compute pytorch flowfield grid
        grid = nnf.affine_grid(theta,
                               images4.shape,
                               align_corners=False)

        # Sample pytorch flowfield grid
        rotated = nnf.grid_sample(images4,
                                  grid,
                                  mode=mode,
                                  padding_mode="zeros",
                                  align_corners=False)

        return rotated[:, 0]

    def fourier(self, images, angles, upsample=2):
        """
        Rotation by three Fourier shears (Unser et al. 1995), with the
        same convention as interpolation(). Exact for band-limited images,
        smooth in the angle and cheap. Images must be square with an odd
        size; undersampled images ring around sharp cores.

        Whole quarter turns are made exactly by permuting pixels, leaving
        at most 45 degrees. That is split into shears along x, y and x,
        each a sub-pixel shift of every row (or column) in proportion to
        its distance from the centre, applied as a phase ramp in Fourier
        space. The images are zero-padded so that the shears do not wrap
        around. Each shear widens the spectrum, so an image with power
        near the Nyquist frequency is first upsampled by Fourier
        interpolation (by 'upsample') to keep the shears from aliasing,
        and sampled back on the original pixels afterwards.
        """

        n = images.shape[-1]
        if images.shape[-2] != n or n % 2 == 0:
            raise ValueError("Fourier rotation needs square images with an "
                             "odd size.")

        quarters = torch.round(angles / 90)
        theta = torch.deg2rad(angles - 90 * quarters)
        images = torch.stack([torch.rot90(image, int(q), dims=(0, 1))
                              for image, q in zip(images, quarters)])

        pad = (n + 1) // 2
        images = nnf.pad(images, (pad, pad, pad, pad))
        images = self._fourier_upsample(images, upsample)

        # Coordinates from the rotation centre, in upsampled pixels
        size = images.shape[-1]
        centre = upsample * (n - 1 + 2 * pad) / 2
        u = torch.arange(size, device=images.device, dtype=self.dt) - centre
        freq = torch.fft.fftfreq(size, device=images.device, dtype=self.dt)

        def shear(images, factor, dim):
            """ Shear along x (dim=-1), new(x, y) = old(x + factor y, y),
            or along y (dim=-2), new(x, y) = old(x, y + factor x). """
            if dim == -1:
                shift = factor[:, None, None] * u[None, :, None]
                f = freq[None, None, :]
            else:
                shift = factor[:, None, None] * u[None, None, :]
                f = freq[None, :, None]
            ramp = torch.exp(2j * torch.pi * f * shift)
            return torch.fft.ifft(torch.fft.fft(images, dim=dim) * ramp,
                                  dim=dim).real

        alpha, beta = -torch.tan(theta / 2), torch.sin(theta)
        images = shear(images, alpha, -1)
        images = shear(images, beta, -2)
        images = shear(images, alpha, -1)

        # Back to the original pixels, without the padding
        keep = slice(upsample * pad, upsample * (pad + n), upsample)
        return images[:, keep, keep]

    @staticmethod
    def _fourier_upsample(images, factor):
        """ Band-limited interpolation of odd-sized square images onto a
        grid 'factor' times finer, whose every factor-th sample is an
        original pixel. """

        if factor == 1:
            return images
        s = images.shape[-1]
        h = (s - 1) // 2
        spec = torch.fft.fft2(images)
        big = spec.new_zeros(images.shape[:-2] + (factor * s, factor * s))
        for rows in (slice(0, h + 1), slice(-h, None)):
            for cols in (slice(0, h + 1), slice(-h, None)):
                big[..., rows, cols] = spec[..., rows, cols]
        return torch.fft.ifft2(big).real * factor**2

    def intersection(self, images, angles):
        """
        Fully vectorised image-cube rotation: each rotated pixel is the sum
        of the nine input pixels around it, weighted by their overlap area
        with it. There is no simple formula for the overlap of two rotated
        squares, so a neural network gives it (see load_square_predictor).

        Not suitable for NUTS with a free psf_pa: the result carries no
        gradient with respect to the angle, and overlap weighting is kinked
        in the angle (most strongly at multiples of 90 degrees). It also
        blurs the image by a pixel box. Use 'fourier' instead; with psf_pa
        fixed, or with nested sampling, any method works.
        """

        # Pixel coordinates of the output images, and the index of each image
        base_x, base_y = torch.meshgrid(
            torch.arange(images.shape[2], device=self.device, dtype=self.dt),
            torch.arange(images.shape[1], device=self.device, dtype=self.dt),
            indexing='xy')
        image_index = torch.arange(len(angles), device=self.device,
                                   dtype=self.dt)

        # Rotate output coords to origin input coords
        base_x = base_x-((images[0].shape[1]-1)/2)
        base_y = base_y-((images[0].shape[0]-1)/2)
        coords = torch.stack([base_x.flatten(), base_y.flatten()])
        coords = coords.unsqueeze(0).expand(len(angles), -1, -1)
        theta = torch.deg2rad(angles)
        # Rotation matrix [[cos, -sin], [sin, cos]] for each angle
        c, sn = torch.cos(theta), torch.sin(theta)
        rot_m = torch.stack([torch.stack([c, -sn], -1),
                            torch.stack([sn, c], -1)], -2)
        coords = (rot_m @ coords)
        coords[:, 0] += (images[0].shape[1]-1)/2
        coords[:, 1] += (images[0].shape[0]-1)/2
        coords = coords.reshape(coords.shape[0],
                                coords.shape[1],
                                images.shape[1],
                                images.shape[2])

        # Snap rotated output coords to nearest input pixel
        origin_coords_rounded = torch.round(coords).to(torch.int)

        # Expand about nearest input pixel
        expanded_origin = (origin_coords_rounded[..., None, None] +
                           self.offsets[None, :, None, None, :, :])

        # Reorder expanded neighbour pixel grid for indexing
        dim0 = image_index[:, None, None, None, None].\
            expand_as(expanded_origin[:, 0]).flatten()
        dim1 = expanded_origin[:, 1].flatten()
        dim2 = expanded_origin[:, 0].flatten()
        expanded_origin_dimcoords = torch.stack((dim0,
                                                 dim1,
                                                 dim2)).to(torch.int)

        # Find the flux values of each origin pixel in expanded grid
        pad = round((0.5**0.5 - 0.5) * (images.shape[-1] - 1)) + 1
        padded_images = torch.nn.functional.pad(images, (0, pad, 0, pad))
        fluxes = padded_images[*expanded_origin_dimcoords]

        # Set any outside original image boundaries to be zero
        mask = ((expanded_origin_dimcoords[1] < 0) |
                (expanded_origin_dimcoords[1] > images[0].shape[0]-1) |
                (expanded_origin_dimcoords[2] < 0) |
                (expanded_origin_dimcoords[2] > images[0].shape[1]-1))
        fluxes[mask] = 0

        # Weight of each neighbour: its overlap with the rotated pixel
        separation_xy = expanded_origin.float() - coords[..., None, None]
        dxs = separation_xy[:, 0]
        dys = separation_xy[:, 1]
        ths = theta[:, None, None, None, None].expand_as(dxs)
        weights = self.square_predictor.predict(
            dxs.reshape(-1), dys.reshape(-1), ths.reshape(-1)
        ).reshape(dxs.shape)

        # Sum over neighbour fluxes to find the total flux
        fluxes = fluxes.reshape(*weights.shape)
        fluxes = fluxes * weights
        fluxes = torch.sum(fluxes, dim=(-2, -1))

        return fluxes
