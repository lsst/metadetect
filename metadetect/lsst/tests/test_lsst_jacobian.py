import lsst.afw.geom as afw_geom
import lsst.afw.image as afw_image
import lsst.geom as geom
import numpy as np
import pytest
from metadetect.lsst.util import get_jacobian

PIXEL_SCALE = 0.2


def make_cd_matrix(xscale=PIXEL_SCALE, yscale=PIXEL_SCALE, angle=0.0, flip=True):
    """
    Make a CD matrix in degrees, for pixels that may not be square
    """
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    rotation = np.array([[c, -s], [s, c]])
    scale = np.diag([-xscale if flip else xscale, yscale])
    return rotation @ scale / 3600


@pytest.mark.parametrize(
    'cd_matrix,cen',
    [
        (make_cd_matrix(), (50, 60)),
        (make_cd_matrix(flip=False), (50, 60)),
        (make_cd_matrix(angle=35), (50, 60)),
        (make_cd_matrix(xscale=0.202, yscale=0.198), (50, 60)),
        (make_cd_matrix(xscale=0.202, yscale=0.198, angle=35), (50, 60)),
        # the corner of a tract
        (make_cd_matrix(), (13000, 13000)),
        (make_cd_matrix(), (-13000, 13000)),
    ],
)
def test_jacobian_axes(cd_matrix, cen):
    """
    Test that u points west and v points north, also for pixels that are not
    square on the sky
    """
    cen = geom.Point2D(*cen)
    wcs = afw_geom.makeSkyWcs(
        crpix=geom.Point2D(0, 0),
        crval=geom.SpherePoint(200, -45, geom.degrees),
        cdMatrix=cd_matrix,
    )
    bbox = geom.Box2I(geom.Point2I(cen) - geom.Extent2I(20, 30), geom.Extent2I(50, 50))
    exp = afw_image.ExposureF(bbox)
    exp.setWcs(wcs)

    jacobian = get_jacobian(exp=exp, cen=cen)

    assert jacobian.row0 == cen.getY() - bbox.getMinY()
    assert jacobian.col0 == cen.getX() - bbox.getMinX()

    sky_cen = wcs.pixelToSky(cen)
    for dx, dy in ((1, 0), (0, 1), (-2, 3)):
        sky = wcs.pixelToSky(cen + geom.Extent2D(dx, dy))
        east, north = (
            offset.asArcseconds() for offset in sky_cen.getTangentPlaneOffset(sky)
        )
        v, u = jacobian.get_vu(jacobian.row0 + dy, jacobian.col0 + dx)
        assert np.allclose([u, v], [-east, north], rtol=0, atol=1e-5)
