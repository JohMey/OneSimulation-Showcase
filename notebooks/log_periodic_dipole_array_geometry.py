"""Geometry of the OneSimulation example "Printed log-periodic dipole array".

Builds with the CAD objects of OneSimulation the air around a printed log-periodic dipole array for 250
to 750 MHz. The array is a planar (printed) one: two metal plates without thickness, 28 mm apart, each a
feeder strip 40 mm wide carrying the dipole arms that belong to it. Every arm is a strip 20 mm wide (the
equivalent radius of a strip is a quarter of its width, so 5 mm here); the arms of one element swap
plates from element to element, which is the 180 degree transposition of the feeder. The arm of the first
element is a quarter of the longest wavelength long, so that element is a half-wave dipole at 250 MHz,
and the first spacing is an eighth of the longest wavelength; lengths and spacings shrink by 1.27 from
element to element.

Five STEP files: log_periodic_dipole_array.step, the ball of air of radius 666 mm whose single outer face
is named wall; log_periodic_dipole_array_upper.step and ..._lower.step, the two printed plates, which the
notebook embeds in the volume mesh as perfectly conducting sheets; and the two sheets that bridge the gap
between the plates, ..._feed.step at the short end, where the generator drives the antenna, and
..._termination.step at the long end, which carries the terminating resistor.
"""

import numpy as np
from onesim.cad.d2 import Rectangle
from onesim.cad.d3 import Sphere

light, lowest, ratio = 299792458.0, 250e6, 1.27
longest = light / lowest
arm, spacing = longest / 4, longest / 8
arm_width, feeder_width, feeder_gap = 0.020, 0.040, 0.028
start = -spacing * (1 + 1 / ratio)
positions = [start + spacing * sum(ratio**-i for i in range(n)) for n in range(7)]
x_lower, x_upper = (
    positions[0] - arm_width / 2 - 0.005,
    positions[-1] + arm_width / 2 + 0.020,
)
outer = longest / 1.8

for hand, name in ((1, "upper"), (-1, "lower")):
    height = hand * feeder_gap / 2
    plate = Rectangle(
        length=x_upper - x_lower,
        width=feeder_width,
        origin=(x_lower, -feeder_width / 2, height),
    )
    for index, position in enumerate(positions):
        reach = arm * ratio**-index
        side = hand * (-1) ** index
        plate = plate | Rectangle(
            length=arm_width,
            width=reach,
            origin=(position - arm_width / 2, 0.0 if side > 0 else -reach, height),
        )
    plate.sheet().save(f"log_periodic_dipole_array_{name}.step")

ball = Sphere(radius=outer)
ball.grouped(wall=ball.select(faces=lambda face: True)).save(
    "log_periodic_dipole_array.step"
)

for name, x in (("feed", x_upper), ("termination", x_lower)):
    Rectangle(
        length=feeder_gap, width=feeder_width, origin=(0.0, -feeder_width / 2, 0.0)
    ).rotated((0.0, 1.0, 0.0), -np.pi / 2).moved(
        (x, 0.0, -feeder_gap / 2)
    ).sheet().save(
        f"log_periodic_dipole_array_{name}.step"
    )

print(
    f"ball of radius {outer * 1e3:.1f} mm; printed feeder from {x_lower * 1e3:.1f} to {x_upper * 1e3:.1f} mm, "
    f"{feeder_width * 1e3:.0f} mm wide strips {feeder_gap * 1e3:.0f} mm apart"
)
print(
    "element   position [mm]   dipole length [mm]   arm width [mm]   half-wave resonance [MHz]"
)
for index, position in enumerate(positions):
    print(
        f"{index:7d} {position * 1e3:15.1f} {2e3 * arm * ratio**-index:20.1f} {arm_width * 1e3:16.1f} {1e-6 * lowest * ratio**index:27.1f}"
    )
