"""Geometry of the OneSimulation example "Dehalogenation in a tortuous microreactor".

Builds with the CAD objects of OneSimulation, drawn in micrometres as a thin plate, a serpentine microchannel of
100 um width: six straight legs of 1 mm, joined alternately at the top and at the bottom by turns, with entrance and
exit legs of 0.5 mm below. The faces are named inlet, outlet and wall (the catalytic walls); the plate faces are left
unnamed. File tortuous_microreactor_dehalogenation.step.
"""

from onesim.cad.d3 import Box, UnionFromObjects

width, leg, gap, legs, depth, lead = 100.0, 1000.0, 100.0, 6, 10.0, 500.0
pitch = width + gap
pieces = [
    Box(length=width, width=leg + lead, height=depth, origin=(0.0, -lead, 0.0)).named(
        "entry"
    )
]
pieces += [
    Box(length=width, width=leg, height=depth, origin=(k * pitch, 0.0, 0.0)).named(
        f"leg{k}"
    )
    for k in range(1, legs - 1)
]
pieces += [
    Box(
        length=width,
        width=leg + lead,
        height=depth,
        origin=((legs - 1) * pitch, -lead, 0.0),
    ).named("exit")
]
pieces += [
    Box(
        length=pitch + width,
        width=width,
        height=depth,
        origin=(k * pitch, leg if k % 2 == 0 else -width, 0.0),
    ).named(f"turn{k}")
    for k in range(legs - 1)
]
channel = UnionFromObjects(objects=pieces)
pick = lambda test: channel.select(faces=lambda face: test(face.center, face.normal))
inlet = pick(lambda c, n: abs(c[1] + lead) < 1e-6 and c[0] < width)
outlet = pick(lambda c, n: abs(c[1] + lead) < 1e-6 and c[0] > width)
wall = pick(lambda c, n: abs(n[2]) < 0.5 and abs(c[1] + lead) > 1e-6)
channel.grouped(inlet=inlet, outlet=outlet, wall=wall).save(
    "tortuous_microreactor_dehalogenation.step"
)
