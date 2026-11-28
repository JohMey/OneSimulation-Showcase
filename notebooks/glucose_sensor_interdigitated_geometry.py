"""Geometry of the OneSimulation example "Amperometric glucose sensor on an interdigitated electrode".

Builds with the CAD objects of OneSimulation, drawn in micrometres as a thin plate, the electrolyte above one
half period of an interdigitated electrode array: 20 um wide (from the middle of one finger to the middle of the
next), 100 um high. The bottom is split into the half finger of the generator (5 um), the gap and the half
finger of the collector (5 um); the other faces are the two symmetry planes (left, right) and the top, where the
cell meets the bulk solution. File glucose_sensor_interdigitated.step.
"""

from onesim.cad.d2 import Path, Profile, Segment
from onesim.cad.d3 import Prism

pitch, finger, height, depth = 20.0, 10.0, 100.0, 1.0
outline = Path(
    (0.0, 0.0),
    (
        Segment((finger / 2, 0.0), name="generator"),
        Segment((pitch - finger / 2, 0.0), name="gap"),
        Segment((pitch, 0.0), name="collector"),
        Segment((pitch, height), name="right"),
        Segment((0.0, height), name="top"),
        Segment((0.0, 0.0), name="left"),
    ),
)
Prism(profile=Profile(outline), height=depth).save("glucose_sensor_interdigitated.step")
