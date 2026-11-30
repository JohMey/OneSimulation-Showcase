"""Geometry of the OneSimulation example "Cross-flow heat exchanger: one unit cell".

Builds with the CAD objects of OneSimulation a stainless-steel block of 2.4 x 2.4 x 1.6 mm with two square
water channels of 0.6 mm side crossing at right angles: the hot channel runs along x in the upper layer
(y from 0.9 to 1.5 mm, z from 0.85 to 1.45 mm), the cold channel along y in the lower layer (x from 0.9 to
1.5 mm, z from 0.15 to 0.75 mm), 0.1 mm of steel between them. The block with both channels is written to
crossflow_heat_exchanger_unit_cell.step with the groups hot_inlet, hot_outlet, cold_inlet, cold_outlet and outer
(the six outer faces of the steel; the faces of the bodies keep their names hot.x_min, cold.y_min, ...). The two channels alone, which carry
the flow mesh, are written to crossflow_heat_exchanger_unit_cell_channels.step, and each channel on its own,
which marks a water region of the heat mesh, to ..._hot.step and ..._cold.step.
"""

from onesim.cad.d3 import Box

mm = 1e-3
block = Box(length=2.4 * mm, width=2.4 * mm, height=1.6 * mm)
hot = Box(
    length=2.4 * mm, width=0.6 * mm, height=0.6 * mm, origin=(0.0, 0.9 * mm, 0.85 * mm)
).named("hot")
cold = Box(
    length=0.6 * mm, width=2.4 * mm, height=0.6 * mm, origin=(0.9 * mm, 0.0, 0.15 * mm)
).named("cold")
unit = (block - hot - cold).named("steel") | hot | cold
faces = unit.boundaries
outer = (
    faces["steel.x_min"]
    | faces["steel.x_max"]
    | faces["steel.y_min"]
    | faces["steel.y_max"]
    | faces["steel.z_min"]
    | faces["steel.z_max"]
)
unit.grouped(
    hot_inlet=faces["hot.x_min"],
    hot_outlet=faces["hot.x_max"],
    cold_inlet=faces["cold.y_min"],
    cold_outlet=faces["cold.y_max"],
    outer=outer,
).save("crossflow_heat_exchanger_unit_cell.step")
(hot | cold).save("crossflow_heat_exchanger_unit_cell_channels.step")
hot.save("crossflow_heat_exchanger_unit_cell_hot.step")
cold.save("crossflow_heat_exchanger_unit_cell_cold.step")
