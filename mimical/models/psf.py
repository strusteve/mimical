import numpy as np
import torch


def taper_edges(psf, width=10):
    """ Taper a PSF stamp smoothly to zero over its outer `width` pixels
    (a raised cosine on each side), then normalise it to sum to one.

    Placing a compact source at a sub-pixel position needs the PSF between
    its pixels, which the FFT interpolates. A stamp that stops abruptly
    (an edge not at zero) gives faint, slowly fading ripples, which depend
    on the FFT grid size (~1e-6 of a compact source's image for an edge at
    ~2e-4 of the peak). Tapered smoothly to zero, the ripples vanish. psf
    is a torch tensor (..., H, W).
    """

    def window(n):
        d = torch.minimum(torch.arange(n), torch.arange(n).flip(0))
        t = torch.clamp(d / width, max=1).to(psf.dtype).to(psf.device)
        return 0.5 * (1 - torch.cos(torch.pi * t))

    out = psf * window(psf.shape[-2])[:, None] * window(psf.shape[-1])[None, :]
    return out / out.sum(dim=(-2, -1), keepdim=True)


def remove_noise_floor(psf, cutoff):
    """ Remove a PSF's power above the telescope's diffraction limit.

    An optical PSF has no power at spatial frequencies above D / lambda
    (D the telescope diameter); the pixel average only multiplies its
    Fourier transform by a sinc, so it adds none either. Empirical PSFs
    still have a small floor up there (noise and resampling artefacts),
    which has no defined value between pixels: it makes sub-pixel shifts
    and rotations of the PSF ambiguous, which matters for bright compact
    sources. This keeps the frequencies below the cutoff, tapers smoothly
    to zero at 1.2 times the cutoff, and removes the rest.

    cutoff is in cycles per pixel: D x (pixel scale in radians) / lambda.
    For JWST (D = 6.5 m) with 0.03" pixels, 0.945 / lambda in microns,
    e.g. 0.265 for F356W at its pivot wavelength. The taper to 1.2 times
    the cutoff keeps the light from the blue edge of a wide filter.
    Needs the PSF to be Nyquist sampled (cutoff below 0.5).
    """

    fy = np.fft.fftfreq(psf.shape[0])[:, None]
    fx = np.fft.fftfreq(psf.shape[1])[None, :]
    t = np.clip((np.hypot(fx, fy) - cutoff) / (0.2 * cutoff), 0, 1)
    weight = 0.5 * (1 + np.cos(np.pi * t))
    shifted = np.fft.ifftshift(psf)
    out = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(shifted) * weight)))
    return out / out.sum()


def prepare_psfs(psfs, oversample, cutoff=None, taper=10):
    """ The PSF of each filter, ready for ImageModel: its noise floor
    removed above cutoff (if given, see remove_noise_floor), tapered at its
    edges (see taper_edges), normalised, and padded with zeros about its
    centre to a square common to all filters. Returns a float64 tensor
    (filters, H, W), the highest frequency each PSF holds, and the largest
    PSF half-width (image pixels).

    oversample is the number of PSF pixels per image pixel (one value, or
    one per filter); cutoff (cycles per image pixel) and taper (image
    pixels) are given in image units for every PSF. A PSF holds
    frequencies up to half its sampling rate (oversample / 2 cycles per
    image pixel), or up to 1.2 x cutoff once its noise floor is removed.
    """

    n = len(psfs)
    oversample = np.broadcast_to(oversample, (n,)).astype(float)
    cutoff = np.broadcast_to(np.nan if cutoff is None else cutoff, (n,))

    stamps, band, half_width = [], [], 0
    for psf, m, c in zip(psfs, oversample, cutoff):
        psf = np.asarray(psf, dtype=float)
        if psf.shape[0] % 2 == 0 or psf.shape[1] % 2 == 0:
            raise ValueError("PSF dimensions must be odd to ensure "
                             "unambiguous pixel centring.")
        if np.isfinite(c):
            psf = remove_noise_floor(psf, c / m)
        psf = torch.tensor(psf / psf.sum())
        stamps.append(taper_edges(psf, round(taper * m)) if taper else psf)
        band.append(m / 2 if not np.isfinite(c) else min(m / 2, 1.2 * c))
        half_width = max(half_width, int(np.ceil(max(psf.shape) // 2 / m)))

    # Pad every stamp about its centre to a common square (as Fourier
    # rotation needs), as large as the largest stamp
    h = w = max(max(s.shape) for s in stamps)
    stamps = [torch.nn.functional.pad(
        s, ((w - s.shape[1]) // 2,) * 2 + ((h - s.shape[0]) // 2,) * 2)
        for s in stamps]
    return torch.stack(stamps), torch.tensor(band), half_width
