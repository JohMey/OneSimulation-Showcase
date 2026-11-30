"""Geometry of the OneSimulation example "Focal spot of a stepped Fresnel lens".

Builds with the CAD objects of OneSimulation, as thin plates and in micrometres, the near-field box of
the lens (54 um wide and 3.5625 um high, faces named inlet, top and sides; file
stepped_fresnel_lens_focus.step) and the glass lens itself (stepped_fresnel_lens_focus_lens.step): the
staircase approximation of a spherical surface of 75 um radius over an aperture of 50 um, folded back
every wavelength of optical path (1 um of relief for a refractive index of 1.5 at 0.5 um wavelength)
and quantized into 16 height levels per fold, which gives five Fresnel zones per aperture half.
"""

import numpy as np
from onesim.cad.d2 import Profile
from onesim.cad.d3 import Box, Prism

wavelength, focal, aperture, index, levels, depth = 0.5, 150.0, 50.0, 1.5, 16, 0.1
radius = focal / 2
base = np.sqrt(radius**2 - (aperture / 2) ** 2)
sag = radius - base
fold = wavelength / (index - 1.0)
rise = fold / levels
zones = int(sag / fold) + 1
margin, height = 2.0, 3.5


def staircase():
    """The treads of one aperture half, from the axis outwards, as (x, y) corner points."""
    corners = []
    for zone in range(1, zones + 1):
        treads = levels if zone > 1 else int(levels * (sag / fold - zones + 1)) + 1
        reached = base + (zones - zone + 1) * fold
        ends = np.sqrt(
            radius**2
            - (reached - (levels - treads + np.arange(1, treads + 1)) * rise) ** 2
        )
        start = 0.0 if zone == 1 else corners[-1][0]
        for end, level in zip(
            ends, (treads - np.arange(1, treads + 1)) * rise, strict=True
        ):
            corners.extend(((start, level), (end, level)))
            start = end
    return corners


treads = staircase()
outline = (
    (-aperture / 2, -rise),
    (aperture / 2, -rise),
    *reversed(treads),
    *[(-x, y) for x, y in treads[1:]],
)
Prism(profile=Profile.polygon(tuple(outline)), height=depth).save(
    "stepped_fresnel_lens_focus_lens.step"
)

box = Box(
    length=aperture + 2 * margin,
    width=height + rise,
    height=depth,
    origin=(-aperture / 2 - margin, -rise, 0.0),
)
faces = box.boundaries
box.grouped(inlet=faces.y_min, top=faces.y_max, sides=faces.x_min | faces.x_max).save(
    "stepped_fresnel_lens_focus.step"
)
