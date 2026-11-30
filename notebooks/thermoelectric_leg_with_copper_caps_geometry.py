"""Geometry of the OneSimulation example "A thermoelectric leg with copper caps".

Builds with the CAD objects of OneSimulation the leg of a thermoelectric cooler: a square column of
1 mm x 1 mm cross-section and 6 mm height, with its faces named base (the hot, grounded end), terminal
(the cold end that carries the current) and mantle (the four insulated sides). The two 0.1 mm thick
copper caps at the ends are written as bodies of their own, so that the mesh of the leg follows their
interfaces and each cap becomes a named cell region of that mesh.
Files thermoelectric_leg_with_copper_caps.step, ..._cap_base.step and ..._cap_terminal.step.
"""

from onesim.cad.d3 import Box

side, height, cap = 1.0e-3, 6.0e-3, 0.1e-3
leg = Box(length=side, width=side, height=height).named("leg")
faces = leg.boundaries
leg.grouped(base=faces.z_min, terminal=faces.z_max, mantle=faces.side).save(
    "thermoelectric_leg_with_copper_caps.step"
)
Box(length=side, width=side, height=cap).named("cap_base").save(
    "thermoelectric_leg_with_copper_caps_cap_base.step"
)
Box(length=side, width=side, height=cap, origin=(0.0, 0.0, height - cap)).named(
    "cap_terminal"
).save("thermoelectric_leg_with_copper_caps_cap_terminal.step")
