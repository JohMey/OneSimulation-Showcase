"""Geometry of the OneSimulation example "Tapered slab waveguide".

Builds, as thin plates with the CAD objects of OneSimulation and in micrometres, the silica cladding of a
section 24 um long and 5 um high (tapered_slab_waveguide.step; x_min and x_max are the ports, y_min and
y_max the outer faces behind the absorbing layers) and four silicon nitride cores that widen from 0.4 to
1.2 um over a taper of length 0, 4, 10 and 20 um in the middle of the section
(tapered_slab_waveguide_core_<length>.step).
"""

from onesim.cad.d2 import Path, Profile, Segment
from onesim.cad.d3 import Box, Prism

length, height, depth, thin, thick = 24.0, 5.0, 0.1, 0.4, 1.2
Box(
    length=length, width=height, height=depth, origin=(-length / 2, -height / 2, 0)
).save("tapered_slab_waveguide.step")
for taper in (0, 4, 10, 20):
    a, b, w1, w2 = -taper / 2, taper / 2, thin / 2, thick / 2
    points = [
        (-length / 2, -w1),
        (a, -w1),
        (b, -w2),
        (length / 2, -w2),
        (length / 2, w2),
        (b, w2),
        (a, w1),
        (-length / 2, w1),
    ]
    outline = Path(points[0], (*(Segment(p) for p in points[1:]), Segment(points[0])))
    Prism(profile=Profile(outline), height=depth).save(
        f"tapered_slab_waveguide_core_{taper}.step"
    )
