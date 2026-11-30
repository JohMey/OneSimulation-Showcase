"""Geometry of the OneSimulation example "Acoustic modes of a rigid rectangular box".

Builds with the CAD objects of OneSimulation the air volume of a closed rectangular box of
1.0 m x 0.7 m x 0.5 m and writes rigid_box_acoustic_modes.step. The two faces normal to x are
named end_walls, the two normal to y side_walls and the two normal to z floor_ceiling; all six
are sound-hard in the example.
"""

from onesim.cad.d3 import Box

air = Box(length=1.0, width=0.7, height=0.5)
faces = air.boundaries
air = air.grouped(
    end_walls=faces.x_min | faces.x_max,
    side_walls=faces.y_min | faces.y_max,
    floor_ceiling=faces.z_min | faces.z_max,
)
air.save("rigid_box_acoustic_modes.step")
