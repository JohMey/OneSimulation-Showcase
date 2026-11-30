"""Geometry of the OneSimulation example "Hexagonal grating of metal bosses".

Builds with the CAD objects of OneSimulation, drawn in micrometres, the air above a hexagonal array of
metal hemispheres of radius 0.25 um on a flat conductor. The hexagonal Voronoi cell of side 0.5 um is
replaced by the equivalent rhombic primitive cell spanned by the lattice vectors a1 = (0, -sqrt(3)/2) um
and a2 = (0.75, sqrt(3)/4) um, which holds exactly one hemisphere and one pair of opposite faces per
lattice direction. Three files: hexagonal_grating_diffraction.step, the cell 0.7 um high, whose faces are
named u1min/u1max and u2min/u2max (the two periodic pairs), metal (the conductor and the hemisphere),
boss (the hemisphere alone) and top (the port plane); hexagonal_grating_diffraction_tall.step, the same
cell 3 um high; and hexagonal_grating_diffraction_flat.step, the cell without the hemisphere.
"""

import numpy as np
from onesim.cad.d2 import Profile
from onesim.cad.d3 import Prism, Sphere

lattice = np.array([[0.0, -np.sqrt(3) / 2], [0.75, np.sqrt(3) / 4]])
corner = -lattice.sum(axis=0) / 2
rhombus = Profile.polygon(
    (
        tuple(corner),
        tuple(corner + lattice[0]),
        tuple(-corner),
        tuple(corner + lattice[1]),
    ),
    names=("u2min", "u1max", "u2max", "u1min"),
)
sides = ("u1min", "u1max", "u2min", "u2max")

for name, height in (("", 0.7), ("_tall", 3.0)):
    cell = Prism(profile=rhombus, height=height).named("cell") - Sphere(
        radius=0.25
    ).named("boss")
    faces = cell.boundaries
    cell.grouped(
        boss=faces["boss.surface"],
        metal=faces["cell.bottom"] | faces["boss.surface"],
        top=faces["cell.top"],
        **{side: faces[f"cell.{side}"] for side in sides},
    ).save(f"hexagonal_grating_diffraction{name}.step")
    print(
        f"hexagonal_grating_diffraction{name}.step: cell {height} um high with one hemisphere of 0.25 um"
    )

flat = Prism(profile=rhombus, height=0.7)
plane = flat.boundaries
flat.grouped(
    metal=plane["bottom"], top=plane["top"], **{side: plane[side] for side in sides}
).save("hexagonal_grating_diffraction_flat.step")
print("hexagonal_grating_diffraction_flat.step: cell 0.7 um high with a flat floor")
