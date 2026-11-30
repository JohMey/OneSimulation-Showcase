"""Geometry of the OneSimulation example "Induction heating of a moving steel billet".

Builds with the CAD objects of OneSimulation a round steel billet (radius 10 mm, 120 mm long) that
passes through a ring coil (inner radius 14 mm, outer radius 17 mm, 25 mm long) inside an air region
of 48 mm radius and 170 mm height; each part is cut to the side x > 0, so that its section with the
plane y = 0 is the meridian half-plane. Files: induction_heating_moving_billet.step (the air region,
the electromagnetic domain, faces outer and axis), induction_heating_moving_billet_billet.step (faces
inlet, outlet, surface and axis) and induction_heating_moving_billet_coil.step.
"""

from onesim.cad.d3 import AnnularCylinder, Box, Cylinder

radius, length, offset = 0.010, 0.120, 0.025
coil_inner, coil_outer, coil_length, coil_start = 0.014, 0.017, 0.025, 0.056
edge, height = 0.048, length + 2 * offset
side = Box(length=edge, width=2 * edge, height=height, origin=(0.0, -edge, 0.0)).named(
    "half"
)

air = Cylinder(radius=edge, length=height).named("air") & side
faces = air.boundaries
air.grouped(
    outer=faces["air.outer_wall"] | faces["air.bottom"] | faces["air.top"],
    axis=faces["half.x_min"],
).save("induction_heating_moving_billet.step")

billet = (
    Cylinder(radius=radius, length=length).moved((0.0, 0.0, offset)).named("billet")
    & side
)
faces = billet.boundaries
billet.grouped(
    inlet=faces["billet.bottom"],
    outlet=faces["billet.top"],
    surface=faces["billet.outer_wall"],
    axis=faces["half.x_min"],
).save("induction_heating_moving_billet_billet.step")

coil = (
    AnnularCylinder(
        inner_radius=coil_inner, outer_radius=coil_outer, length=coil_length
    )
    .moved((0.0, 0.0, offset + 0.031))
    .named("coil")
    & side
)
coil.save("induction_heating_moving_billet_coil.step")
