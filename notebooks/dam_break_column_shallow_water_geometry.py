"""Geometry of the OneSimulation example "Dam break on a square column (shallow water)".

Builds with the CAD objects of OneSimulation the tank of the dam-break experiment as a thin slab:
1.60 m long, 0.61 m wide, with a square column of 0.12 m side standing 0.50 m downstream of the
gate and 0.24 m from one side wall. The column is a through-cut, so the plan of the water body is
the tank rectangle with the column removed. The faces are named walls (the four tank walls) and
column (the four column faces); the example computes on the cross-section at half thickness.
File dam_break_column_shallow_water.step.
"""

from onesim.cad.d3 import Box

depth = 0.4
tank = Box(length=1.60, width=0.61, height=depth).named("tank")
column = Box(
    length=0.12, width=0.12, height=3 * depth, origin=(0.90, 0.24, -depth)
).named("column")
water = tank - column
faces = water.boundaries
water.grouped(
    walls=faces["tank.x_min"]
    | faces["tank.x_max"]
    | faces["tank.y_min"]
    | faces["tank.y_max"],
    column=water.select(faces=lambda face: face.id.startswith("column.")),
).save("dam_break_column_shallow_water.step")
