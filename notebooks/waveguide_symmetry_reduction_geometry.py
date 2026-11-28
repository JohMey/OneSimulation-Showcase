"""Geometry of the OneSimulation example "Exploiting symmetry in a waveguide model".

Builds with the CAD objects of OneSimulation the air of a WR-90 rectangular waveguide (22.86 mm x
10.16 mm, 60 mm long, axis along x, broad side along y, narrow side along z) around a metal ball of
4.2 mm radius at its centre, three times: the whole guide (waveguide_symmetry_full.step), the half
behind the plane y = a/2 (waveguide_symmetry_half.step) and the quarter that is also cut at
z = b/2 (waveguide_symmetry_quarter.step). Every file names the faces port_in, port_out, metal (the walls) and ball; the cut planes are named mirror_y and mirror_z.
"""

from onesim.cad.d3 import Box, Sphere

a, b, length, radius = 0.02286, 0.01016, 0.06, 0.0042
centre = (length / 2, a / 2, b / 2)

for name, width, height in (
    ("full", a, b),
    ("half", a / 2, b),
    ("quarter", a / 2, b / 2),
):
    air = Box(length=length, width=width, height=height).named("guide") - Sphere(
        radius=radius
    ).moved(centre).named("ball")
    faces = air.boundaries
    wall = faces["guide.y_min"] | faces["guide.z_min"]
    ball = air.select(faces=lambda face: face.id.startswith("ball."))
    groups = {"port_in": faces["guide.x_min"], "port_out": faces["guide.x_max"]}
    if name == "full":
        wall = wall | faces["guide.y_max"] | faces["guide.z_max"]
    if name == "half":
        groups["mirror_y"] = faces["guide.y_max"]
        wall = wall | faces["guide.z_max"]
    if name == "quarter":
        groups["mirror_y"] = faces["guide.y_max"]
        groups["mirror_z"] = faces["guide.z_max"]
    air.grouped(metal=wall, ball=ball, **groups).save(
        f"waveguide_symmetry_reduction_{name}.step"
    )
