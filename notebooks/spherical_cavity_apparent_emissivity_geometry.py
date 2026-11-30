"""Geometry of the OneSimulation example "Apparent emissivity of a spherical cavity".

Builds with the CAD objects of OneSimulation six tungsten shells of inner radius 1 m and wall thickness 50 mm, each
pierced along its axis by a cone that opens a circular aperture of radius a = 2(L/a)/(1+(L/a)^2) m in the cavity wall.
The six aperture aspect ratios L/a = 1.5, 2, 4, 8, 16, 32 give cavity-to-aperture area ratios from 3.25 to 1025. The
faces are named cavity (the spherical inner wall), exterior (the spherical outer wall) and lip (the conical bore).
Files spherical_cavity_apparent_emissivity_<L/a>.step with the decimal point written as p.
"""

from math import sqrt

from onesim.cad.d3 import Cone, Sphere

radius, thickness = 1.0, 0.05
for ratio in (1.5, 2.0, 4.0, 8.0, 16.0, 32.0):
    aperture = 2.0 * ratio * radius / (1.0 + ratio**2)
    shell = Sphere(radius=radius + thickness).named("outer") - Sphere(
        radius=radius
    ).named("inner")
    part = shell - Cone(
        bottom_radius=1e-6,
        top_radius=(radius + thickness) * aperture / sqrt(radius**2 - aperture**2),
        height=radius + thickness,
    ).named("opening")
    faces = part.boundaries
    part.grouped(
        cavity=faces["inner.surface"],
        exterior=faces["outer.surface"],
        lip=faces["opening.side"],
    ).save(f"spherical_cavity_apparent_emissivity_{str(ratio).replace('.', 'p')}.step")
