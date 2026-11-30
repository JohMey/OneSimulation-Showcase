"""Geometry of the OneSimulation example "Tunable MEMS plate capacitor".

Builds with the CAD objects of OneSimulation the two square electrodes of a micromachined variable
capacitor: a fixed ground plate of 50 um x 50 um x 1 um below z = 0 and a movable plate of the same
size 1 um above it. Files mems_tunable_plate_capacitor_ground.step and
mems_tunable_plate_capacitor_plate.step; the example moves the upper plate to the other gaps.
"""

from onesim.cad.d3 import Box

side, thickness, gap = 50e-6, 1e-6, 1e-6
Box(
    length=side, width=side, height=thickness, origin=(-side / 2, -side / 2, -thickness)
).save("mems_tunable_plate_capacitor_ground.step")
Box(length=side, width=side, height=thickness, origin=(-side / 2, -side / 2, gap)).save(
    "mems_tunable_plate_capacitor_plate.step"
)
