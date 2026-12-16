import numpy as np


def effective_wavelengths(filt_list):
    """ Effective wavelength of each filter curve (adapted from Bagpipes,
    A. C. Carnall). filt_list holds paths to files with a column of
    wavelengths (Angstroms) and a column of relative transmission.

    The effective wavelength is sqrt(int T lambda dlambda / int T / lambda
    dlambda), with dlambda splitting the distance between neighbouring
    wavelengths equally. """

    eff_wavs = np.zeros(len(filt_list))
    for i, path in enumerate(filt_list):
        wav, trans = np.loadtxt(path, usecols=(0, 1)).T

        # Bin edges halfway between the wavelengths, and the bin widths
        lhs = np.concatenate([[wav[0] - (wav[1] - wav[0]) / 2],
                              (wav[1:] + wav[:-1]) / 2])
        dlambda = np.append(lhs[1:] - lhs[:-1], wav[-1] - wav[-2])

        weights = dlambda * trans
        eff_wavs[i] = np.sqrt(np.sum(weights * wav) / np.sum(weights / wav))

    return eff_wavs
