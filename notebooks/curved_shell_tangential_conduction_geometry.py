"""Geometry of the OneSimulation example "Tangential heat conduction in a curved shell".

Builds with the CAD objects of OneSimulation the two carriers of the shell. The first is a quarter
cylinder of radius 2/pi m and height 0.6 m, whose seam is rotated out of the cut planes so that the
curved wall keeps its four edges. It is the union of a sector of 18 degrees and a sector of 72
degrees, so that the curved wall carries a CAD edge exactly through the benchmark point at 0.2 m of
arc and every surface mesh puts a node there; the group shell holds the two pieces of that wall and
hot_face the plane of the hot edge. The second carrier is a flat slab whose face plate is the same
shell unrolled, 1 m by 0.6 m, for the check that the two are isometric. Files
curved_shell_tangential_conduction_quarter.step and curved_shell_tangential_conduction_plate.step.
"""

import numpy as np
from onesim.cad.d3 import Box, Cylinder

radius, height, carrier = 2 / np.pi, 0.6, 0.01
angle = np.deg2rad(18.0)
cylinder = Cylinder(radius=radius, length=height).rotated((0.0, 0.0, 1.0), -np.pi / 4)
part = cylinder.sector(angle, start=(1.0, 0.0, 0.0)).named("near") | cylinder.sector(
    np.pi / 2 - angle, start=(np.cos(angle), np.sin(angle), 0.0)
).named("far")
part.grouped(
    shell=part.select(faces=lambda face: face.id.endswith("outer_wall")),
    hot_face=part.select(faces=lambda face: face.id.endswith("sector_start")),
).save("curved_shell_tangential_conduction_quarter.step")
slab = Box(length=radius * np.pi / 2, width=carrier, height=height)
slab.grouped(plate=slab.boundaries.y_min).save(
    "curved_shell_tangential_conduction_plate.step"
)

print(
    f"quarter cylinder of radius {radius:.4f} m, arc {0.5 * np.pi * radius:.4f} m, height {height:.3f} m"
)
print(
    f"benchmark point at {np.degrees(angle):.1f} deg of arc, that is {radius * angle:.4f} m from the hot edge"
)
