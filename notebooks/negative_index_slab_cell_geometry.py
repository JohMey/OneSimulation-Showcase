"""Geometry of the OneSimulation example "Slab with a negative refractive index".

Builds with the CAD objects of OneSimulation the air and the slab of one unit cell: a box of 5 mm x 5 mm and
42 mm height (negative_index_slab_cell.step; faces left, right, front and back are the periodic sides, bottom
and top the port planes) with a slab of 12 mm thickness in its middle (negative_index_slab_cell_slab.step),
15 mm of air on each side.
"""

from onesim.cad.d3 import Box

cell, slab, air, thickness = 0.005, 0.012, 0.015, 0.012
box = Box(length=cell, width=cell, height=slab + 2 * air)
faces = box.boundaries
box.grouped(
    left=faces.x_min,
    right=faces.x_max,
    front=faces.y_min,
    back=faces.y_max,
    bottom=faces.z_min,
    top=faces.z_max,
).save("negative_index_slab_cell.step")
Box(length=cell, width=cell, height=slab, origin=(0, 0, air)).save(
    "negative_index_slab_cell_slab.step"
)
