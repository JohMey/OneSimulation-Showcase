"""Geometry of the OneSimulation example "Shape optimization of a two-layer capacitor".

Builds the dielectric block between the two plates with the CAD objects of OneSimulation: a square
of one metre side and a plate distance of 0.2 m. The faces keep their names x_min, x_max, y_min,
y_max, z_min and z_max; z_min is the grounded plate, z_max the driven plate and the four side faces
are insulated. The dielectric interface inside the block is not a CAD face: the example moves it
through the grading of the structured mesh.
File layered_capacitor_interface_optimization.step.
"""

from onesim.cad.d3 import Box

Box(length=1.0, width=1.0, height=0.2).save(
    "layered_capacitor_interface_optimization.step"
)
