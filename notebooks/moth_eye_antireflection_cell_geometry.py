"""Geometry of the OneSimulation example "Moth-eye antireflection structure on silicon".

Builds with the CAD objects of OneSimulation, drawn in micrometres, the unit cell of a square array of
pyramids on a silicon wafer: a box of 0.8 um x 0.8 um and 4.5 um height, whose lower 1 um is the silicon, with
the faces left, right, front and back (periodic sides), bottom (port in the silicon) and top (port in the
air) named (moth_eye_antireflection_cell.step), and the pyramid of 2 um height on the silicon surface for
display (moth_eye_antireflection_cell_pyramid.step).
"""

from onesim.cad.d2 import Profile
from onesim.cad.d3 import Box, Loft

period, wafer, height, air = 0.8, 1.0, 2.0, 1.5
cell = Box(length=period, width=period, height=wafer + height + air)
faces = cell.boundaries
cell.grouped(
    left=faces.x_min,
    right=faces.x_max,
    front=faces.y_min,
    back=faces.y_max,
    bottom=faces.z_min,
    top=faces.z_max,
).save("moth_eye_antireflection_cell.step")
Loft(
    sections=[(Profile.rectangle(period, period, origin=(0, 0)), wafer)],
    apex=(period / 2, period / 2, wafer + height),
).save("moth_eye_antireflection_cell_pyramid.step")
