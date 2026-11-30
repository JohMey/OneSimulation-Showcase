"""Geometry of the OneSimulation example "Self-demagnetization of a cylindrical AlNiCo magnet".

Builds with the CAD objects of OneSimulation the air around a cylindrical magnet of 2.5 mm radius and
three lengths (5, 10 and 20 mm, files alnico_cylinder_self_demagnetization_magnet_<length>.step), the
air balls of 40 and 60 mm radius that surround it (alnico_cylinder_self_demagnetization.step and
alnico_cylinder_self_demagnetization_wide.step, outer face named outer) and the closed soft-iron yoke
that shorts the 10 mm magnet: a second leg of the same cross-section 10 mm away and two half-torus
arcs that join the two leg ends (alnico_cylinder_self_demagnetization_yoke.step).
"""

from onesim.cad.d3 import Box, Cylinder, Sphere, Torus

mm = 1e-3
radius, span = 2.5 * mm, 10.0 * mm

for name, outer in (("", 40.0 * mm), ("_wide", 60.0 * mm)):
    air = Sphere(radius=outer)
    air.grouped(outer=air.boundaries.all).save(
        f"alnico_cylinder_self_demagnetization{name}.step"
    )

for length in (5, 10, 20):
    Cylinder(
        origin=(0.0, 0.0, -length * mm / 2), radius=radius, length=length * mm
    ).save(f"alnico_cylinder_self_demagnetization_magnet_{length}.step")

leg = Cylinder(origin=(span, 0.0, -span / 2), radius=radius, length=span)
top = Torus(
    origin=(span / 2, 0.0, span / 2),
    axis=(0.0, 1.0, 0.0),
    major_radius=span / 2,
    minor_radius=radius,
)
bottom = top.moved((0.0, 0.0, -span))
above = Box(
    origin=(-5 * mm, -5 * mm, span / 2), length=20 * mm, width=10 * mm, height=10 * mm
)
below = Box(
    origin=(-5 * mm, -5 * mm, -15 * mm), length=20 * mm, width=10 * mm, height=10 * mm
)
((top & above) | leg | (bottom & below)).save(
    "alnico_cylinder_self_demagnetization_yoke.step"
)
