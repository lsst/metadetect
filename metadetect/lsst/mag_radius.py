"""Registry of magnitude-to-mask-radius relations for bright-object masking.

Bright-object masking needs a radius (in pixels) for every masked star,
derived from the star's magnitude, along with other optional keyword arguments.
The mapping from magnitude to radius differ between surveys and data releases,
so the various options are registered in a `~lsst.pex.config.Registry` instance
so they can be referred to unambiguously by name.

Each relation is a callable ``relation(mag) -> radius_pixels`` where ``mag`` is
a 1-D array of magnitudes and the return value is a 1-D array of radii in
pixels of the same shape.  Relation-specific parameters (e.g. ``pixel_scale``)
live on the relation's ``Config`` and are read from ``self.config``.

Every relation also declares a class attribute ``max_radius_pixels`` -- the
largest radius it can emit -- which is read *without* instantiating the
relation to derive and validate the reference-catalog ``pixelMargin`` in
``drp_tasks``.
"""

import numpy as np
from abc import abstractmethod
from lsst.pex.config import Config, Field, makeRegistry

__all__ = [
    "BaseMagnitudeToMaskRadius",
    "mag_radius_registry",
    "register_relation",
    "HscMagnitudeToMaskRadius",
    "DESY6MagnitudeToMaskRadius",
    "RubinDP2MagnitudeToMaskRadius",
]


class BaseMagnitudeToMaskRadius(Config):
    """Base class for magnitude-to-mask-radius relations.

    A relation maps a 1-D array of magnitudes to a 1-D array of mask radii in
    pixels.  Subclasses must set the class attribute ``max_radius_pixels`` and
    implement `__call__`.

    Parameters
    ----------
    config : `BaseMagnitudeToMaskRadiusConfig`
        Configuration for this relation (holds any tunable parameters).

    Notes
    -----
    Register all relations with ``mag_radius_registry`` using::

        @pexConfig.registerConfigurable("name", mag_radius_registry)
        class MyRelation(BaseMagnitudeToMaskRadius):
            ConfigClass = MyRelationConfig
            _DefaultName = "my_relation"
            max_radius_pixels = ...
            def __call__(self, mag):
                ...
    """

    name: str
    """Default name for this relation, used for registration."""

    max_radius_pixels: float
    """Largest radius (pixels) this relation can emit. Subclasses must set a
    concrete value; it is read as a class attribute (without instantiating) to
    derive and validate the reference-catalog ``pixelMargin``."""

    def validate(self):
        super().validate()

        if not self.name:
            raise ValueError("Class attribute ``name`` must be set and be unique.")

        if not (self.max_radius_pixels > 0):
            raise ValueError(
                f"max_radius_pixels = {self.max_radius_pixels} must be positive",
            )

        if not np.all(self.__call__(np.array([0, -np.inf])) <= self.max_radius_pixels):
            raise ValueError(
                "The relation must not exceed max_radius_pixels for any magnitude",
            )

    @abstractmethod
    def __call__(self, mag, **kwargs):
        """Map magnitudes to mask radii.

        Parameters
        ----------
        mag : `numpy.ndarray`
            1-D array of magnitudes.

        Returns
        -------
        radius_pixels : `numpy.ndarray`
            1-D array of mask radii in pixels, same shape as ``mag``.

        Notes
        -----
        Subclasses may accept additional keyword arguments.
        """
        raise NotImplementedError("BaseMagnitudeToMaskRadius is abstract")


mag_radius_registry = makeRegistry(
    doc="A registry of magnitude-to-mask-radius relations (subclasses of "
        "BaseMagnitudeToMaskRadius).",
    configBaseType=BaseMagnitudeToMaskRadius,
)


def register_relation(cls):
    """Register a magnitude-to-mask-radius relation with the registry.

    This is intended to be used as a decorator.
    """

    mag_radius_registry.register(name=cls.name, target=cls, ConfigClass=cls)
    return cls


@register_relation
class HscMagnitudeToMaskRadius(BaseMagnitudeToMaskRadius):
    """HSC step-function magnitude-to-radius relation.

    Adopted from the xlens ``mask.py`` reference linked below.
    """

    # Adopted from https://github.com/mr-superonion/xlens/blob/834da95687cd8e8b2afefc208f7a896c19823fbc/xlens/utils/mask.py#L99-L102  # noqa: E501
    name = "hsc"
    max_radius_pixels = 450.0

    def __call__(self, mag):
        radius_pixels = np.zeros_like(mag)
        radius_pixels[mag <= 20] = 100.0
        radius_pixels[mag <= 14] = 200.0
        radius_pixels[mag <= 11] = 450.0
        return radius_pixels


@register_relation
class DESY6MagnitudeToMaskRadius(BaseMagnitudeToMaskRadius):
    """DESY6 analytic magnitude-to-radius relation.

    Ported from the former ``magnitude_to_radius_desy6`` helper.  The radius is
    an analytic function of magnitude (in arcsec), floored at
    ``config.min_radius_arcsec`` and converted to pixels via
    ``config.pixel_scale``.

    The analytic curve is unbounded toward bright magnitudes, so the output is
    additionally clamped to ``max_radius_pixels`` to keep it consistent with the
    reference-catalog ``pixelMargin`` (see the ``drp_tasks`` A9 coupling).
    """

    name = "desy6"
    brightest_mag = -1.46  # Corresponds to Sirius.
    max_radius_pixels = np.ceil(
        10 ** (0.004432 * brightest_mag**2 - 0.2257 * brightest_mag + 2.996)
    )

    pixel_scale = Field[float](
        doc="Pixel scale (arcsec/pixel) used to convert the analytic radius "
            "from arcseconds to pixels.",
        default=0.2,
    )
    min_radius_arcsec = Field[float](
        doc="Floor on the radius (arcsec); radii smaller than this are clipped "
            "up to it.",
        default=5.0,
    )

    def _clamped_powerlaw(self, mag: float):
        """log10(radius_arcsec) as a function of magnitude, clamped to the
        floor.
        """
        if mag < self.brightest_mag:
            mag = self.brightest_mag
        return max(
            0.004432 * mag**2 - 0.2257 * mag + 2.996,
            np.log10(self.min_radius_arcsec),
        )

    def __call__(self, mag):
        mag = np.asarray(mag)
        radius_arcsec = 10 ** np.vectorize(self._clamped_powerlaw)(mag)
        radius_pixels = radius_arcsec / self.pixel_scale
        # The analytic curve is unbounded toward bright magnitudes, so clamp to
        # max_radius_pixels to stay consistent with the reference-catalog
        # pixelMargin (see the drp_tasks A9 coupling).
        radius_pixels = np.minimum(radius_pixels, self.max_radius_pixels)
        return radius_pixels


@register_relation
class RubinDP2MagnitudeToMaskRadius(BaseMagnitudeToMaskRadius):
    """Rubin DP2 analytic magnitude-to-radius relation.

    This is calibrated to eliminate spurious lensing signal around stars,
    and is applicable to the 'object' background subtracted DP2 coadds.
    """

    name = "dp2"
    max_radius_pixels = 900

    @classmethod
    def _broken_powerlaw(cls, mag: float):
        if mag < 9:
            return np.log10(900)
        elif mag < 11:
            return -0.382 * mag + 6.36
        elif mag < 20.5:
            return -0.067 * mag + 2.917
        else:
            return -np.inf

    def __call__(self, mag):
        mag = np.asarray(mag)
        log_radius = np.vectorize(self._broken_powerlaw)(mag)
        radius_pixels = 10**log_radius
        return radius_pixels
