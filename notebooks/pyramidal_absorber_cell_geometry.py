"""Geometry of the OneSimulation example "Pyramidal microwave absorber".

Builds with the CAD objects of OneSimulation the air of one unit cell of an absorber array, a box of
50 mm x 50 mm and 300 mm height (pyramidal_absorber_cell.step; faces left, right, front and back are the
periodic sides, top is the port plane, bottom the metal backing), and the square pyramid of 200 mm height
whose base fills the bottom face (pyramidal_absorber_cell_pyramid.step), which shows where the absorber is.
"""

from onesim.cad.d2 import Profile
from onesim.cad.d3 import Box, Loft

period, height, air = 0.05, 0.2, 0.1
cell = Box(length=period, width=period, height=height + air)
faces = cell.boundaries
cell.grouped(
    left=faces.x_min,
    right=faces.x_max,
    front=faces.y_min,
    back=faces.y_max,
    bottom=faces.z_min,
    top=faces.z_max,
).save("pyramidal_absorber_cell.step")
Loft(
    sections=[(Profile.rectangle(period, period, origin=(0, 0)), 0.0)],
    apex=(period / 2, period / 2, height),
).save("pyramidal_absorber_cell_pyramid.step")
