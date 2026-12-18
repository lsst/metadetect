"""Tests for the magnitude-to-mask-radius registry.

Every relation registered in ``mag_radius_registry`` must be instantiable with
its default configuration, pass its own ``validate``, and never emit a radius
larger than the ``max_radius_pixels`` it advertises -- that value is what
``drp_tasks`` uses to size the reference-catalog ``pixelMargin``, so a relation
that exceeds it would silently break that coupling.

The relations are discovered from the registry itself (we iterate over its
entries rather than a hard-coded list of names) so that any relation added in
the future is covered automatically.
"""
import numpy as np
import pytest

from metadetect.lsst.mag_radius import mag_radius_registry

# Discover the registered relations automatically; the dict maps each
# registration name to its configurable.
MAG_TO_RADIUS_RELATIONS = dict(mag_radius_registry)


def test_registry_is_not_empty():
    # Guard against the parametrized test below passing vacuously if the
    # registry is ever empty.
    assert len(MAG_TO_RADIUS_RELATIONS) > 0
    assert "dp2" in MAG_TO_RADIUS_RELATIONS


@pytest.mark.parametrize(
    "configurable",
    MAG_TO_RADIUS_RELATIONS.values(),
    ids=MAG_TO_RADIUS_RELATIONS.keys(),
)
def test_mag_radius_relations_smoke(configurable):
    """Smoke test for all registered magnitude-to-mask-radius relations.

    This checks that all relations
    - can be instantiated
    - pass their own ``validate``
    - never emit a radius larger than their advertised ``max_radius_pixels``.
    - can be called with a scalar magnitude and return a scalar radius.
    - are non-increasing with increasing magnitude.
    """
    # Instantiate the relation with its default configuration, mirroring how
    # ``MetadetectConfig.mag_radius_relation.active`` produces it.
    relation = configurable.ConfigClass()

    # Each relation must validate with its default configuration.
    relation.validate()

    # Evaluate at very bright magnitudes, where analytic relations are most
    # likely to blow past their advertised maximum radius, and confirm the
    # output never exceeds max_radius_pixels.
    mag = np.array([-np.inf, -100.0, -1.5, 0.01])
    radius_pixels = relation(mag)
    assert np.all(radius_pixels <= relation.max_radius_pixels), (
        f"radii {radius_pixels} exceed max_radius_pixels="
        f"{relation.max_radius_pixels}"
    )

    # Test that the relation works for scalars as well.
    radius_pixels_float = relation(-10.0)
    assert radius_pixels_float <= relation.max_radius_pixels, (
        f"radius {radius_pixels_float} exceeds max_radius_pixels="
        f"{relation.max_radius_pixels}"
    )

    # Test that the relation works for scalars as well.
    radius_pixels_int = relation(-10)
    assert radius_pixels_int <= relation.max_radius_pixels, (
        f"radius {radius_pixels_int} exceeds max_radius_pixels="
        f"{relation.max_radius_pixels}"
    )

    # Test that the relation is non-increasing for a range of magnitudes.
    mag_range = np.linspace(-10, 30, 100)
    radius_pixels_range = relation(mag_range)
    assert np.all(np.diff(radius_pixels_range) <= 0), (
        "Relation is not monotonically decreasing."
    )


def test_desy6_floor():
    """Test the flooring behavior of the DESY6 relation."""
    configurable = MAG_TO_RADIUS_RELATIONS["desy6"]
    relation = configurable.ConfigClass()
    relation.validate()

    # Test that upper and lower clamps.
    assert np.allclose(
        relation(15.0), relation.min_radius_arcsec / relation.pixel_scale
    )


def test_dp2_continuity():
    """Test that the DP2 broken powerlaw relation is continuous at the knee."""
    configurable = MAG_TO_RADIUS_RELATIONS["dp2"]
    relation = configurable.ConfigClass()
    relation.validate()

    # Test that the relation is continuous at the breakpoints.
    bp = 15.0
    radius_before = relation(bp - 1e-6)
    radius_after = relation(bp + 1e-6)
    assert np.isclose(radius_before, radius_after), (
        f"DP2 relation is not continuous at magnitude {bp}: "
        f"{radius_before} vs {radius_after}"
    )
