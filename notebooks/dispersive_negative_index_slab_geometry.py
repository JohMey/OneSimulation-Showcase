"""Geometry of the OneSimulation example "Dispersive slab with a negative refractive index band".

Builds with the CAD objects of OneSimulation, drawn in micrometres, the air and the slab of one unit cell:
a box of 0.2 um x 0.2 um and 1.35 um height (dispersive_negative_index_slab.step; faces left, right, front
and back are the periodic sides, bottom and top the port planes) with a slab of 0.15 um thickness between
0.6 and 0.75 um (dispersive_negative_index_slab_slab.step).
"""

from onesim.cad.d3 import Box

cell, air, thickness = 0.2, 0.6, 0.15
box = Box(length=cell, width=cell, height=2 * air + thickness)
faces = box.boundaries
box.grouped(
    left=faces.x_min,
    right=faces.x_max,
    front=faces.y_min,
    back=faces.y_max,
    bottom=faces.z_min,
    top=faces.z_max,
).save("dispersive_negative_index_slab.step")
Box(length=cell, width=cell, height=thickness, origin=(0, 0, air)).save(
    "dispersive_negative_index_slab_slab.step"
)
