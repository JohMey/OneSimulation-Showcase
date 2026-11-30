"""Geometry of the OneSimulation example "Pseudoperiodic heating of a water pipe".

Builds with the CAD objects of OneSimulation the water in a circular pipe of 0.1 m radius, twice:
one 1 m long section (pseudoperiodic_pipe_heating_section.step) and the whole 6 m pipe
(pseudoperiodic_pipe_heating_full.step). Both are cut to the side x > 0, so that the section with
the plane y = 0 is the meridian half-plane with x the radius and y the axial position. The faces
are named inlet (z = 0), outlet (z = length), wall (the pipe wall) and axis (x = 0).
"""

from onesim.cad.d3 import Box, Cylinder

radius, section, count = 0.1, 1.0, 6
for name, length in (("section", section), ("full", count * section)):
    water = Cylinder(radius=radius, length=length) & Box(
        length=radius, width=2 * radius, height=length, origin=(0.0, -radius, 0.0)
    )
    water.grouped(
        inlet=water.select(
            faces=lambda face: face.kind == "plane" and abs(face.center[2]) < 1e-9
        ),
        outlet=water.select(
            faces=lambda face, length=length: face.kind == "plane"
            and abs(face.center[2] - length) < 1e-9
        ),
        axis=water.select(
            faces=lambda face: face.kind == "plane" and abs(face.center[0]) < 1e-9
        ),
        wall=water.select(faces=lambda face: face.kind == "cylinder"),
    ).save(f"pseudoperiodic_pipe_heating_{name}.step")
