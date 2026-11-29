"""Geometry of the OneSimulation example "Magnus effect on a rotating cylinder".

Builds with the CAD objects of OneSimulation, as a thin slab, the fluid around a cylinder of diameter 1 (dimensionless
lengths): the region reaches 10 diameters upstream, 30 downstream and 15 to each side. The faces are named inlet,
outlet, sides and cylinder; the example computes on the cross-section at half thickness.
File magnus_effect_rotating_cylinder.step.
"""

from onesim.cad.d3 import Box, Cylinder

depth = 0.5
fluid = Box(length=40.0, width=30.0, height=depth, origin=(-10.0, -15.0, 0.0)).named(
    "box"
) - Cylinder(radius=0.5, length=3 * depth).moved((0, 0, -depth)).named("cylinder")
faces = fluid.boundaries
fluid.grouped(
    inlet=faces["box.x_min"],
    outlet=faces["box.x_max"],
    sides=faces["box.y_min"] | faces["box.y_max"],
    cylinder=fluid.select(faces=lambda face: face.id.startswith("cylinder.")),
).save("magnus_effect_rotating_cylinder.step")
