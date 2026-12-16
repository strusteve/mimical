import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.ticker import (AutoMinorLocator, AutoLocator)
import matplotlib.patheffects as pe
import numpy as np
import torch

plt.rcParams["font.family"] = "STIXGeneral"
plt.rcParams["mathtext.fontset"] = "stix"

fs = 7
cmap = 'binary'


def _label(ax, text, x, y, ha, va, stroke):
    """ Write text on a panel, at axes position (x, y), with a white
    outline of width stroke. """
    ax.text(x, y, text, fontsize=fs, transform=ax.transAxes, ha=ha, va=va,
            color='black',
            path_effects=[pe.withStroke(linewidth=stroke, foreground="white")])


def _fixed_map(value, default):
    """ A per-pixel map fixed in the prior (an array, or a list of arrays
    per filter), or else the default. """
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, list) and isinstance(value[0], np.ndarray):
        return np.array(value)
    return default


def plot_best(images, wavs, image_models, best_sample, prior_handler,
              filter_names, contmaps):
    """ Plots the maximum likelihood model and resid."""

    # Initiate plot
    fig = plt.figure()
    gs = fig.add_gridspec(nrows=4, ncols=len(images))

    # Model parameters of the best sample in each filter
    reverted = prior_handler.revert(best_sample)
    n = int(np.sum(prior_handler.n_params_per_source))
    pars, psfarr, bgarr = reverted[:, :n], reverted[:, n], reverted[:, n + 1]

    # Generate best model
    image_models.update_parameters(torch.tensor(pars),
                                   torch.tensor(psfarr))

    model = image_models.render().cpu().numpy()

    if len(bgarr.shape) == 1:
        bgarr = np.broadcast_to(bgarr[:, None, None], model.shape)

    model += bgarr
    resid = (images-model)

    # Colour ranges: data, model and residual share the data's, the masked
    # residual has its own
    vmin = min([np.percentile(x.flatten(), q=0.1) for x in images])
    vmax = max([np.percentile(x.flatten(), q=99.9) for x in images])
    vmins = [vmin, vmin, vmin,
             min([np.percentile(x.flatten(), q=1) for x in resid*contmaps])]
    vmaxs = [vmax, vmax, vmax,
             max([np.percentile(x.flatten(), q=99) for x in resid*contmaps])]
    labels = ['Data', 'Model', 'Residual', 'Residual']

    # Loop over filters and plot
    for i in range(len(wavs)):

        plotims = [images[i], model[i], resid[i], (resid*contmaps)[i]]

        for j in range(4):

            ax = fig.add_subplot(gs[j, i])
            ax.pcolormesh(plotims[j], vmax=vmaxs[j], vmin=vmins[j],
                          cmap=cmap, rasterized=True)
            ax.set_yticks([])
            ax.set_xticks([])

            if j == 0:
                _label(ax, filter_names[i].upper(), 0.95, 0.95, 'right',
                       'top', 0.5)
            if i == 0:
                _label(ax, labels[j], 0.05, 0.05, 'left', 'bottom', 0.4)
            if i == 0 and j == 3:
                _label(ax, 'Zoom', 0.05, 0.2, 'left', 'bottom', 0.4)

    plt.subplots_adjust(hspace=0.03, wspace=0.03)
    fig.set_size_inches(len(images), 4, forward=True)


def plot_errors(images, wavs, mimical_prior, image_models, best_sample,
                prior_handler, filter_names, contmaps):
    """ Provides a summary of the individual errors present in best model. """

    # Initiate plot
    fig = plt.figure()
    gs = fig.add_gridspec(nrows=4, ncols=len(images)+1,
                          width_ratios=np.append(np.ones(len(images)), 0.25))

    # Model parameters of the best sample in each filter
    reverted = prior_handler.revert(best_sample)
    n = int(np.sum(prior_handler.n_params_per_source))
    pars, psfarr = reverted[:, :n], reverted[:, n]
    rmsarr, cpfarr = reverted[:, n + 2], reverted[:, n + 3]

    # Per-pixel rms and counts_per_flux maps fixed in the prior replace the
    # sampled values
    rmsarr = _fixed_map(mimical_prior['rms'], rmsarr)
    cpfarr = _fixed_map(mimical_prior['counts_per_flux'], cpfarr)

    image_models.update_parameters(torch.tensor(pars),
                                   torch.tensor(psfarr))

    source = image_models.render().cpu().numpy()

    # One value per filter -> a map per filter
    if rmsarr.ndim == 1:
        rmsarr = np.broadcast_to(rmsarr[:, None, None], source.shape)
    if cpfarr.ndim == 1:
        cpfarr = np.broadcast_to(cpfarr[:, None, None], source.shape)

    # The noise of the likelihood: rms and the source's Poisson noise
    rmserr = rmsarr
    poissonerr = np.sqrt(np.clip(source, 0, None) / cpfarr)
    sigmaerr = np.sqrt(rmserr**2 + poissonerr**2)
    ratio = (poissonerr/(poissonerr+rmserr))*100

    # Colour ranges: the three noise maps share one, the percentage its own
    vmax = np.max([x.max() for x in sigmaerr])
    vmins = [0]*4
    vmaxs = [vmax, vmax, vmax, 100]
    labels = ['RMS', 'Poisson', 'Total Sigma', '%Poisson']

    # Initiate colorbars
    ax = fig.add_subplot(gs[0, 0])
    ax.set_axis_off()
    im1 = ax.pcolormesh(np.zeros_like(images[0]), vmax=vmaxs[0],
                        vmin=vmins[0], cmap=cmap,
                        rasterized=True)
    cbarax1 = fig.add_subplot(gs[:3, -1])
    cbarax1.set_yticks([])
    cbarax1.set_xticks([])
    cbar1 = plt.colorbar(im1, cax=cbarax1, fraction=1)
    tick_locator = ticker.MaxNLocator(nbins=5)
    cbar1.locator = tick_locator
    cbar1.update_ticks()
    im2 = ax.pcolormesh(np.zeros_like(images[0]), vmax=vmaxs[-1],
                        vmin=vmins[-1], cmap=cmap,
                        rasterized=True)
    cbarax2 = fig.add_subplot(gs[3, -1])
    cbarax2.set_yticks([])
    cbarax2.set_xticks([])
    cbar2 = plt.colorbar(im2, cax=cbarax2, fraction=1)
    tick_locator = ticker.MaxNLocator(nbins=3)
    cbar2.locator = tick_locator
    cbar2.update_ticks()

    # Loop over filters and plot
    for i in range(len(wavs)):

        plotims = [rmserr[i], poissonerr[i], sigmaerr[i], ratio[i]]

        for j in range(4):

            ax = fig.add_subplot(gs[j, i])
            ax.pcolormesh(plotims[j]*contmaps[i], vmax=vmaxs[j],
                          vmin=vmins[j], cmap=cmap, rasterized=True)
            ax.set_yticks([])
            ax.set_xticks([])

            if j == 0:
                _label(ax, filter_names[i].upper(), 0.95, 0.95, 'right',
                       'top', 0.5)
            if i == 0:
                _label(ax, labels[j], 0.05, 0.05, 'left', 'bottom', 0.5)

    plt.subplots_adjust(hspace=0.03, wspace=0.03)
    fig.set_size_inches(len(images), 4, forward=True)


def plot_trends(wavs, samples, prior_handler, mimical_keys):
    """ Plot each model parameter against filter wavelength: the median
    and the 1, 2 and 3 sigma ranges of the posterior. """

    # Model parameters of every sample, shape (samples, filters, columns)
    samples_mimical = np.array([prior_handler.revert(s) for s in samples])

    # Get model parameter posterior stats
    stats = np.percentile(samples_mimical, axis=0,
                          q=(0.15, 2.5, 16, 50, 84, 97.5, 99.85))

    # One panel per model parameter, in the order of mimical_keys
    nrows = -(-len(mimical_keys) // 3)
    fig, ax = plt.subplots(nrows, 3, squeeze=False)
    axes = ax.flatten()
    for axc, key in enumerate(mimical_keys):
        a = axes[axc]
        a.fill_between(wavs, stats[0].T[axc], stats[6].T[axc],
                       color='black', alpha=0.05, lw=0)
        a.fill_between(wavs, stats[1].T[axc], stats[5].T[axc],
                       color='black', alpha=0.1, lw=0)
        a.fill_between(wavs, stats[2].T[axc], stats[4].T[axc],
                       color='black', alpha=0.25, lw=0)
        a.plot(wavs, stats[3].T[axc], color='black')
        a.set_ylabel(key)
        a.set_xlabel('$\\lambda$')

        a.xaxis.set_major_locator(AutoLocator())
        a.xaxis.set_minor_locator(AutoMinorLocator())
        a.yaxis.set_major_locator(AutoLocator())
        a.yaxis.set_minor_locator(AutoMinorLocator())
        a.tick_params(which='both', direction='in', top=True, right=True)

    # Hide the unused panels of the last row
    for a in axes[len(mimical_keys):]:
        a.set_axis_off()

    fig.set_size_inches(7.03058, nrows / 3 * 7.03058)
    fig.tight_layout()
