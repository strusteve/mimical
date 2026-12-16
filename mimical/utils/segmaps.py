import os
import subprocess
from astropy.io import fits
import numpy as np
from astropy.io import ascii
from scipy.ndimage import minimum_filter

dir_path = os.getcwd()
install_dir = os.path.dirname(os.path.realpath(__file__))
sextractor_dir = (install_dir +
                  "/config/sextractor_config").replace("/utils", "")


def get_segmaps(id, wavs, images, filter_names, se_maxdist, runtag=''):
    """ Method for cleaning contaminated images with sextractor, overwrites
    images and segmentation maps. """

    segmaps_new = []

    for folder in ("input_images", "cats", "segmaps", "rmsmaps"):
        os.makedirs(f"{dir_path}/mimical_output/sextractor/{folder}{runtag}",
                    exist_ok=True)

    # Save images passed to Mimical for passing to Sextractor
    for i in range(len(wavs)):
        hdul = fits.HDUList()
        hdul.append(fits.ImageHDU(data=images[i]))
        hdul.writeto(f"{dir_path}/mimical_output/sextractor/input_images"
                     f"{runtag}/{id}_{filter_names[i]}.fits", overwrite=True)

    # Run Sextractor
    for i in range(len(wavs)):
        subprocess.run(["sex",
                        f"{dir_path}/mimical_output/sextractor/"
                        f"input_images{runtag}/{id}_{filter_names[i]}.fits",
                        "-c",
                        f"{sextractor_dir}/custom.config",
                        "-FILTER_NAME",
                        f"{sextractor_dir}/gauss_2.5_5x5.conv",
                        "-PARAMETERS_NAME",
                        f"{sextractor_dir}/default.param",
                        "-CATALOG_NAME",
                        f"{dir_path}/mimical_output/sextractor/"
                        f"cats{runtag}/{id}_{filter_names[i]}.cat",
                        "-CHECKIMAGE_TYPE",
                        "SEGMENTATION,MINIBACK_RMS",
                        "-CHECKIMAGE_NAME",
                        f"{dir_path}/mimical_output/sextractor/"
                        f"segmaps{runtag}/{id}_{filter_names[i]}.fits,"
                        f"{dir_path}/mimical_output/sextractor/"
                        f"rmsmaps{runtag}/{id}_{filter_names[i]}.fits"])

    # Loop over filters, load Sextractor catalogues and segmentation maps,
    # determine any areas of contamination.
    for i in range(len(wavs)):
        image = images[i]
        centre_x, centre_y = (image.shape[1]-1)/2, (image.shape[0]-1)/2
        cat = ascii.read(f"{dir_path}/mimical_output/sextractor/cats{runtag}/"
                         f"{id}_{filter_names[i]}.cat").to_pandas()
        cat['sep'] = np.sqrt(np.array((cat['X_IMAGE']-centre_x)**2 +
                                      (cat['Y_IMAGE']-centre_y)**2))
        cat.index = cat['NUMBER'].values

        segmap = fits.open(f"{dir_path}/mimical_output/sextractor/"
                           f"segmaps{runtag}/{id}_{filter_names[i]}.fits"
                           )[0].data.astype(float)

        segmap_new = np.zeros_like(segmap)

        # Set object of interest
        if (len(cat) == 0):
            segmaps_new.append(segmap_new)

        else:
            if len(cat) == 1:
                obj_of_interest = cat.iloc[0]
            else:
                interindex = np.argmin(np.array(cat['sep'].values))
                obj_of_interest = cat.loc[cat['NUMBER'].values[interindex]]

            # If closest object is not near centre, cut it / others
            if obj_of_interest['sep'] > se_maxdist:
                segmap_new[segmap != 0] = 2

            # If closest object is near centre, cut all else
            else:
                segmap_new[segmap == obj_of_interest['NUMBER']] = 1
                segmap_new[(segmap != 0) &
                           (segmap != obj_of_interest['NUMBER'])] = 2

            segmaps_new.append(segmap_new)

    return segmaps_new


def dilute_segmaps(segmaps, dilute_radius):
    """ Minimum filter of each map over a disc of radius dilute_radius
    (pixels), which grows the regions of zeros. """

    d = np.arange(2*dilute_radius + 1) - dilute_radius
    disc = d[None, :]**2 + d[:, None]**2 <= dilute_radius**2
    return [minimum_filter(segmap, footprint=disc) for segmap in segmaps]
