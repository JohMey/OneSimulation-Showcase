"""Geometry of the OneSimulation example "Sound scattered by an elastic cylinder in water".

Builds with the CAD objects of OneSimulation an aluminium cylinder of 10 mm diameter and 20 mm length,
centred at the origin with its axis along z, and the water around it out to a sphere of 30 mm radius.
Files: elastic_cylinder_acoustic_scattering.step (the whole sphere, the body that is meshed with the
cylinder embedded), elastic_cylinder_acoustic_scattering_water.step (the water alone, faces outer and
interface) and elastic_cylinder_acoustic_scattering_cylinder.step (face interface, the whole surface).
"""

from onesim.cad.d3 import Cylinder, Sphere

radius, length, outer = 0.005, 0.020, 0.030
Sphere(radius=outer).save("elastic_cylinder_acoustic_scattering.step")
cylinder = (
    Cylinder(radius=radius, length=length)
    .moved((0.0, 0.0, -length / 2))
    .named("cylinder")
)
water = Sphere(radius=outer).named("water") - cylinder
water.grouped(
    outer=water.boundaries["water.surface"],
    interface=water.select(faces=lambda face: face.id.startswith("cylinder.")),
).save("elastic_cylinder_acoustic_scattering_water.step")
faces = cylinder.boundaries
cylinder.grouped(interface=faces["outer_wall"] | faces["top"] | faces["bottom"]).save(
    "elastic_cylinder_acoustic_scattering_cylinder.step"
)
