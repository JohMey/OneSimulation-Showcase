"""Geometry of the OneSimulation example "Three-omega measurement with a disc heater".

Builds half of a cylindrical sample (radius 1.5 mm, height 1.5 mm) as a solid of revolution with the CAD
objects of OneSimulation and writes three_omega_disc_heater.step. The top face is split into the
heater disc (radius 50 micrometres) and the free surface around it; the other faces are the outer
wall and the bottom, which are held at the reference temperature.
"""

import numpy as np
from onesim.cad.d2 import Path, Profile, Segment
from onesim.cad.d3 import Revolution

radius, height, heater = 1.5e-3, 1.5e-3, 50e-6
outline = Path(
    (0.0, 0.0),
    (
        Segment((radius, 0.0), name="bottom"),
        Segment((radius, height), name="outer"),
        Segment((heater, height), name="surface"),
        Segment((0.0, height), name="heater"),
        Segment((0.0, 0.0), name="axis"),
    ),
)
sample = Revolution(profile=Profile(outline), angle=np.pi).rotated(
    (0, 0, 1), -np.pi / 2
)
sample.save("three_omega_disc_heater.step")
