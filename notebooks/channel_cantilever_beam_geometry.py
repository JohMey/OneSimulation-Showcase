"""Geometry of the OneSimulation example "Cantilever beam with a channel section".

Builds with the CAD objects of OneSimulation a steel beam with a lipless channel section 140 x 60 x 4 mm,
2 m long along z, and writes channel_cantilever_beam.step. The web lies at x = 0 to 4 mm, the flanges point
towards +x; the example cuts the section at mid-length and uses the centre line of the beam.
"""

from onesim.cad.d3 import Box, UnionFromObjects

t, width, height, length = 0.004, 0.060, 0.140, 2.0
channel = UnionFromObjects(
    objects=[
        Box(length=t, width=height, height=length, origin=(0.0, -height / 2, 0.0)),
        Box(length=width - t, width=t, height=length, origin=(t, height / 2 - t, 0.0)),
        Box(length=width - t, width=t, height=length, origin=(t, -height / 2, 0.0)),
    ]
)
channel.save("channel_cantilever_beam.step")
