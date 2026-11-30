"""Geometry of the OneSimulation example "Shape optimization of a loaded cantilever".

Builds the undeformed design space of the beam with the CAD objects of OneSimulation: a slab 1 m
long, 0.2 m deep and 1 m thick, so that the plane-stress section carries one metre of width. The
faces keep their names x_min (the clamped root), x_max (the free end), y_min (the free lower edge
that the design moves) and y_max (the loaded upper edge); the example computes on the cross-section
at half thickness.
File cantilever_thickness_shape_optimization.step.
"""

from onesim.cad.d3 import Box

Box(length=1.0, width=0.2, height=1.0).save(
    "cantilever_thickness_shape_optimization.step"
)
