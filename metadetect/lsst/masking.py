import numpy as np

EXPAND_RAD = 16
AP_RAD = 1.5


def apply_apodized_edge_masks_mbexp(
    mbexp, noise_mbexp=None, mfrac_mbexp=None, ormasks=None,
):
    """
    Apply apodized edge masks.  The .image, .variance and .bmask for each
    exposure is modified in place

    Parameters
    ----------
    mbexp: lsst.afw.image.MultibandExposure
        The data to mask.  The image and mask are modified, with the mask
        value set to BRIGHT or BRIGHT_EXPANDED for the expanded mask.
    noise_mbexp: lsst.afw.image.MultibandExposure
        Optional noise data to mask.  The image and mask are modified.
    mfrac_mbexp: lsst.afw.image.MultibandExposure
        Optional mfrac data to mask.  The image and mask are modified, with
        mfrac set to 1 everywhere that apodization is applied
    ormasks: list of arrays, optional
        A list of masks to logically or with the bright mask
    """

    import lsst.afw.image as afw_image
    from ..masking import _build_square_apodization_mask

    afw_image.Mask.addMaskPlane('APODIZED_EDGE')
    edge = afw_image.Mask.getPlaneBitMask('APODIZED_EDGE')

    bands = mbexp.bands
    band0 = bands[0]
    ap_mask = np.ones_like(mbexp[band0].image.array)
    _build_square_apodization_mask(AP_RAD, ap_mask)

    msk = np.where(ap_mask < 1)
    if msk[0].size > 0:
        for band in bands:
            exps = [mbexp[band]]
            if noise_mbexp is not None:
                exps.append(noise_mbexp[band])

            for exp in exps:
                # Only attenuate pixels that have not already been apodized by
                # this edge mask, so that re-applying the mask is idempotent.
                # The variance, mask and mfrac updates below are idempotent on
                # their own, but the image multiplication is not.
                todo = (exp.mask.array[msk] & edge) == 0
                w = (msk[0][todo], msk[1][todo])
                exp.image.array[w] *= ap_mask[w]
                exp.variance.array[msk] = np.inf
                exp.mask.array[msk] |= edge

            if ormasks is not None:
                for ormask in ormasks:
                    ormask[msk] |= edge

            if mfrac_mbexp is not None:
                mfrac_mbexp[band].image.array[msk] = 1.0


def apply_apodized_bright_masks_mbexp(
    mbexp, bright_info, noise_mbexp=None, mfrac_mbexp=None, ormasks=None,
):
    """
    Apply bright object masks with apodization and expansion.  The .image,
    .variance and .bmask for each exposure is modified in place

    Parameters
    ----------
    mbexp: lsst.afw.image.MultibandExposure
        The data to mask.  The image and mask are modified, with the mask
        value set to BRIGHT or BRIGHT_EXPANDED for the expanded mask.
    bright_info: structured array
        Array with fields ra, dec, radius_pixels
    noise_mbexp: lsst.afw.image.MultibandExposure
        Optional noise data to mask.  The image and mask are modified.
    mfrac_mbexp: lsst.afw.image.MultibandExposure
        Optional mfrac data to mask.  The image and mask are modified, with
        mfrac set to 1 everywhere that apodization is applied
    ormasks: list of arrays, optional
        A list of masks to logically or with the bright mask
    """
    import lsst.afw.image as afw_image
    from ..masking import (
        make_foreground_apodization_mask, make_foreground_bmask,
    )
    bands = mbexp.bands

    afw_image.Mask.addMaskPlane('BRIGHT')
    afw_image.Mask.addMaskPlane('BRIGHT_EXPANDED')
    bright = afw_image.Mask.getPlaneBitMask('BRIGHT')
    bright_expanded = afw_image.Mask.getPlaneBitMask('BRIGHT_EXPANDED')

    wcs = mbexp[bands[0]].getWcs()
    xy0 = mbexp[bands[0]].getXY0()

    # these will be in a possibly larger coordinate system
    xm, ym = wcs.skyToPixelArray(
        ra=bright_info['ra'], dec=bright_info['dec'], degrees=True,
    )

    # put in local coordinate system
    xm -= xy0.x
    ym -= xy0.y
    rm = bright_info['radius_pixels']

    dims = mbexp[bands[0]].image.array.shape

    ap_mask = make_foreground_apodization_mask(
        xm=xm,
        ym=ym,
        rm=rm,
        dims=dims,
        symmetrize=False,
        ap_rad=AP_RAD,
    )

    msk = np.where(ap_mask < 1)
    if msk[0].size > 0:
        for band in bands:

            exps = [mbexp[band]]
            if noise_mbexp is not None:
                exps.append(noise_mbexp[band])

            for exp in exps:
                # Only attenuate pixels that have not already been apodized by
                # this bright mask, so that re-applying the mask is idempotent.
                # The variance, mask and mfrac updates below are idempotent on
                # their own, but the image multiplication is not.
                todo = (exp.mask.array[msk] & bright) == 0
                w = (msk[0][todo], msk[1][todo])
                exp.image.array[w] *= ap_mask[w]
                exp.variance.array[msk] = np.inf
                exp.mask.array[msk] |= bright

            if ormasks is not None:
                for ormask in ormasks:
                    ormask[msk] |= bright

            if mfrac_mbexp is not None:
                mfrac_mbexp[band].image.array[msk] = 1.0

    expanded_bmask = make_foreground_bmask(
        xm=xm,
        ym=ym,
        rm=rm + EXPAND_RAD,
        dims=dims,
        symmetrize=False,
        mask_bit_val=bright_expanded,
    )
    if np.any(expanded_bmask):
        for band in bands:
            exps = [mbexp[band]]
            if noise_mbexp is not None:
                exps.append(noise_mbexp[band])

            for exp in exps:
                exp.mask.array[:, :] |= expanded_bmask

            if ormasks is not None:
                for ormask in ormasks:
                    ormask |= expanded_bmask


def convert_refcat_to_bright_info(ref_cat, mag_radius_relation):
    """Convert a reference catalog to a bright object info dictionary.

    Parameters
    ----------
    ref_cat : `lsst.afw.table.SimpleCatalog`
        Reference catalog to convert.
    mag_radius_relation : callable
        An instantiated magnitude-to-mask-radius relation (see
        `metadetect.lsst.mag_radius`). Called as
        ``mag_radius_relation(mag)`` with a 1-D array of magnitudes and
        returns a 1-D array of mask radii in pixels of the same shape.

    Returns
    -------
    bright_info : `dict` [ `str`, `numpy.ndarray` ] or `None`
        Dictionary containing the right ascension and declination of the
        bright objects in the reference catalog, or `None` if no bright
        objects are found.
    """
    # We take in the whole ref_cat not just a particular flux to have the
    # flexibility to adjust the mapping based on other columns if needed.
    mag = -2.5 * np.log10(ref_cat["phot_g_mean_flux"]) + 31.4
    if not (cuts := (mag <= 17)).any():
        return None

    # The radius_pixel calculation needs to happen in tandem with the
    # pixelMargin config field (see drp_tasks MetadetectionShearConfig).
    mag = mag[cuts]

    radius_pixels = mag_radius_relation(mag)

    bright_info = {"radius_pixels": radius_pixels}

    # Metadetect expects RA, DEC to be in degrees, while the LSST Science
    # Pipelines typically work in radians.
    # TODO: it is more efficient to convert it to pixel coordinates here
    # to avoid multiple WCS calls and pass those entries that are close
    # enough to a given cell. This change needs to happen in the
    # metadetect package as well.
    bright_info["ra"] = ref_cat[cuts]["coord_ra"] * 180.0 / np.pi
    bright_info["dec"] = ref_cat[cuts]["coord_dec"] * 180.0 / np.pi

    return bright_info


def get_mask_frac(mfrac_mbexp, trim_pixels=0):
    """Get the average mask frac for each band and return the max of those.

    Parameters
    ----------
    mfrac_mbexp : iterable of `lsst.afw.image.ExposureF`
        The per-band mfrac exposures.
    trim_pixels : `int`, optional
        Number of pixels to trim from each edge before averaging.

    Returns
    -------
    mask_frac : `float`
        The maximum over bands of the mean masked fraction.
    """
    mask_fracs = []
    for mfrac_exp in mfrac_mbexp:
        mfrac = mfrac_exp.image.array
        dim = mfrac.shape[0]
        mfrac = mfrac[
            trim_pixels:dim - trim_pixels - 1,
            trim_pixels:dim - trim_pixels - 1,
        ]
        mask_fracs.append(mfrac.mean())

    return max(mask_fracs)
