"""Geometry of the OneSimulation example "Rectangular-to-elliptical waveguide adapter".

Builds with the CAD objects of OneSimulation the air inside an adapter between a WR-90 rectangular
waveguide (22.86 mm x 10.16 mm) and an elliptical waveguide with semi-axes 11.8 mm and 5.1 mm: a loft
through a 9 mm straight rectangular piece, a 48 mm transition and a 10 mm straight elliptical piece, 67 mm
in all along z. The faces are named port_rectangular (z = 0), port_elliptical (z = 67 mm) and wall.
File rectangular_to_elliptical_waveguide_adapter.step.
"""

from onesim.cad.d2 import Profile
from onesim.cad.d3 import Loft

width, height = 22.86e-3, 10.16e-3
rectangular = Profile.rectangle(width, height, origin=(-width / 2, -height / 2))
elliptical = Profile.ellipse(11.8e-3, 5.1e-3)
adapter = Loft(
    sections=(
        (rectangular, 0.0),
        (rectangular, 0.009),
        (elliptical, 0.057),
        (elliptical, 0.067),
    )
)
faces = adapter.boundaries
adapter.grouped(
    port_rectangular=faces.bottom, port_elliptical=faces.top, wall=faces.side
).save("rectangular_to_elliptical_waveguide_adapter.step")
