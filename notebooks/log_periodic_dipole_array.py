"""OneSimulation example: a printed log-periodic dipole array from 250 to 750 MHz (3D).
Requires the installed, activated OneSimulation runtime.

Seven dipole elements, etched as flat strips on two metal planes 28 mm apart, each element and each
spacing 1.27 times smaller than the one before it, make an antenna whose behaviour repeats whenever the
frequency is multiplied by 1.27. The air around it is read from a STEP file and solved in 3D with
second-order Nedelec elements, the metal is embedded in the mesh as perfectly conducting sheets without
thickness, a lumped port drives the gap at the short end and a 100 ohm resistor closes the gap at the
long end. Input impedance, standing-wave ratio, the log-periodic scaling of the impedance, directivity
and the radiation pattern are compared with the design theory of log-periodic arrays and with the power
balance of the far field.
"""

# # Printed log-periodic dipole array
#
# A dipole works over a narrow band: it has to be about half a wavelength long. A log-periodic dipole
# array dodges that by putting a whole row of dipoles on one feeder and scaling them geometrically. Every
# element is $\tau=1/1.27=0.787$ times the previous one, and so is its distance from the next, so the
# structure maps onto itself when all lengths are scaled by 1.27 — and therefore when the frequency is
# multiplied by 1.27. At any frequency in the band only the two or three elements near half a wavelength
# carry appreciable current (the *active region*); the shorter ones in front look capacitive and the longer
# ones behind are cut off, so the antenna radiates towards its short end and keeps the same pattern and the
# same impedance across the band.
#
# This is the printed form of the array: the elements are **flat strips, not round rods**. Two metal
# planes 28 mm apart each carry a feeder strip 40 mm wide and the dipole arms that belong to it, all
# 20 mm wide and without thickness. A strip of width $w$ radiates like a round conductor of radius $w/4$,
# so a 20 mm arm stands for a 5 mm rod. The arms of one element sit on different planes and swap planes
# from element to element, which is the 180° transposition of the feeder that makes the array fire
# forwards. The longest dipole is 599.6 mm, half a wavelength at 250 MHz; the shortest is 142.9 mm. With
# the spacing factor $\sigma=d_0/(2L_0)=0.125$ the structure sits near the optimum of the design curves
# and its apex angle is $\alpha=2\arctan\frac{1-\tau}{4\sigma}=46^\circ$. Two strips 40 mm wide and 28 mm
# apart form a balanced line of roughly 100 Ω by the thin-strip estimate
# $Z_0=(\eta_0/\pi)\,\mathrm{arccosh}(2s/w)$, which is the order the design curves ask for.
#
# OneSimulation solves the time-harmonic Maxwell equation
#
# $$\nabla\times\big(\mu_r^{-1}\nabla\times\mathbf E\big)-k_0^2\,\varepsilon_r\,\mathbf E=0$$
#
# in a ball of air of radius 666 mm with second-order Nédélec elements. The two printed planes are
# embedded in the volume mesh as interior faces and carry the perfect-conductor condition; because they
# have no thickness and no curvature, nothing in the model forces small cells except the gaps at the two
# ends. A `LumpedPort` across the 28 mm gap at the short end stands for the 50 Ω feeder: a sheet of
# uniform current whose voltage and current give the input impedance directly. A `LumpedElement` of 100 Ω
# closes the gap at the long end, as a real array does to swallow whatever reaches the back of the feeder.
# The wall of the ball carries the wave admittance of free space, $Y_0=\sqrt{\varepsilon_0/\mu_0}$: a
# first-order absorbing boundary, transparent to a wave that meets it head on.
#
# | boundary | condition |
# |---|---|
# | `feed` (sheet across the gap at $x=+299$ mm) | lumped port, 50 Ω, 1 W available |
# | `termination` (sheet across the gap at $x=-283$ mm) | lumped element, 100 Ω resistor |
# | `upper`, `lower` (the two printed planes, embedded) | perfect electric conductor |
# | `wall` (the outer face of the ball) | impedance boundary $Y_0=\sqrt{\varepsilon_0/\mu_0}$ |
#
# The air comes from `log_periodic_dipole_array.step`, the two printed planes from `..._upper.step` and
# `..._lower.step` and the two bridging sheets from `..._feed.step` and `..._termination.step`, all
# written by `log_periodic_dipole_array_geometry.py` with the CAD objects of OneSimulation.
#
# **Reference** (R. Carrel, *The design of log-periodic dipole antennas*, IRE Int. Conv. Rec. 9, 61, 1961;
# D. E. Isbell, *Log periodic dipole arrays*, IRE Trans. Antennas Propag. 8, 260, 1960; C. A. Balanis,
# *Antenna Theory*, 4th ed., Wiley 2016, §11.6). (i) *Log-periodic scaling*: the response must repeat in
# $\ln f$ with the period $\ln 1.27$, so $Z_\mathrm{in}(1.27f)=Z_\mathrm{in}(f)$ as long as the active
# region stays well inside the array. This is exact only for the infinite structure with every dimension
# scaled; the array here is finite, its strip width and its feeder do not scale, so the pairs in the
# middle of the band follow it closely and those at the ends show the truncation. (ii) *Half-wave
# resonances*: element $n$ is half a wavelength long at $f_n=250\ \mathrm{MHz}\cdot1.27^n$, that is at
# 250, 318, 403, 512 and 650 MHz for the first five, so there is always an active element inside the band.
# (iii) *Design curves*: for $\tau=0.787$ near the optimum spacing Carrel's curves give a directivity of
# about 7.5 dBi and a standing-wave ratio below 2, with the main beam towards the short, fed end. The
# 7.5 dBi belong to an array long enough that the active region has neighbours on both sides; a
# seven-element array reaches that only in the middle of its band and loses about 1.5 dB at either end.
# (iv) *Power balance*: the metal is lossless, so the power radiated through the far field,
# $P_\mathrm{rad}=\frac{1}{2\eta_0}\oint|\mathbf F|^2\,\mathrm d\Omega$, plus the power the 100 Ω resistor
# absorbs, is the power the antenna accepts, $P_\mathrm{acc}=(1-|S_{11}|^2)\cdot1$ W.

import numpy as np
from onesim.cad.d3 import Sphere
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import IsotropicElectromagneticMaterial
from onesim.meshing import LocalRefinement, TetrahedralMesher, interface
from onesim.meshing.quality import quality
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Nedelec
from onesim.numerics.linear import ComplexSparseDirect
from onesim.physics.electromagnetics import (
    FrequencyDomainMaxwell,
    ImpedanceBoundary,
    LumpedElement,
    LumpedPort,
    PerfectElectricConductor,
    far_field,
    input_impedance,
    scattering_parameters,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

light, eta0 = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY), np.sqrt(
    VACUUM_PERMEABILITY / VACUUM_PERMITTIVITY
)
ratio, terminator = 1.27, 100.0
feed_x, termination_x = 0.2991, -0.2829

# ## Geometry and mesh
#
# `load` reads the ball of air, the two printed planes and the two sheets that bridge the gaps.
# `embedded` puts all four into the volume mesh as named interior faces, which `interface` turns into the
# conductor, the port and the resistor. Nothing in the geometry is round and nothing is thin, so the only
# length the mesh has to follow is the 20 mm width of the strips; away from them the size grows by at most
# 0.6 mm per millimetre up to the largest size, a quarter of the shortest wavelength (400 mm at 750 MHz).
# Tetrahedra come out about 1.7 times longer in the edge than the size they are asked for, so the wave is
# carried by rather more than two quadratic cells per wavelength, which is what second-order Nédélec
# elements need. Two refinement balls of 30 mm radius put 13 mm cells across the 28 mm gaps at the two
# ends, where the port and the resistor live. The mesh study turns one knob: a factor that multiplies
# every one of these sizes at once. The second mesh takes 0.75, so each of its cells — in the open air, at
# the strips and across the two gaps — is a quarter smaller than in the first. The right panel cuts the
# mesh open at the plane of the array and colours every tetrahedron by its longest edge: a few tens of
# millimetres at the metal, a few hundred out at the absorbing wall.

air = load("log_periodic_dipole_array.step")
metal = {
    name: load(f"log_periodic_dipole_array_{name}.step")
    for name in ("upper", "lower", "feed", "termination")
}
meshes = {
    name: TetrahedralMesher(
        target_size=fineness * light / 750e6 / 4,
        grading=0.6,
        embedded=metal,
        refinements=(
            LocalRefinement(
                region=Sphere(radius=0.03, origin=(feed_x, 0.0, 0.0)),
                target_size=fineness * 0.013,
            ),
            LocalRefinement(
                region=Sphere(radius=0.03, origin=(termination_x, 0.0, 0.0)),
                target_size=fineness * 0.013,
            ),
        ),
    ).generate(air)
    for name, fineness in (("coarse", 1.00), ("fine", 0.75))
}

fig = plots.figure(1, 2, size=(18, 7.5))
plots.geometry(
    [
        metal["upper"].named("upper plane"),
        metal["lower"].named("lower plane"),
        metal["feed"].named("feed"),
        metal["termination"].named("termination"),
    ],
    camera=plots.Camera(elevation=58, azimuth=-62),
    length_unit="mm",
    title="The two printed planes and the two gap sheets (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes["coarse"],
    cell_values=1e3 * quality(meshes["coarse"])["longest_edge"],
    plane=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    label="longest cell edge [mm]",
    camera=plots.Camera(elevation=26, azimuth=-62),
    length_unit="mm",
    title=f"{meshes['coarse'].cell_count} tetrahedra, cut at the plane of the array",
    ax=fig[1],
)
plots.show()

# ## Model
#
# One solve per frequency, fed with 1 W through the 50 Ω port. The sweep is logarithmic: eight
# frequencies $250\ \mathrm{MHz}\cdot1.27^{\,e}$ whose exponents are half and whole steps of the log
# period, from 250 to 733 MHz, which samples the 250 to 750 MHz band of the array in half steps of its own
# log period. Six of the exponents differ by exactly one, so the sweep carries six tests
# of the log-periodic scaling without a single extra solve. The resonance of the middle element, 403 MHz,
# is solved once more on the finer mesh.

numerics = Numerics(
    spatial=FiniteElement(element=Nedelec(order=2)), linear_solver=ComplexSparseDirect()
)
model = lambda frequency: FrequencyDomainMaxwell(
    domain=air.volume,
    frequency=frequency,
    phasor_convention="exp(-i*omega*t)",
    amplitude_convention="peak",
    material=IsotropicElectromagneticMaterial(),
)
solve = lambda name, frequency: (
    lambda m: (
        Simulation(
            problem=Problem(
                name="Printed log-periodic array",
                geometry=air,
                physics=(m,),
                boundary_conditions=(
                    PerfectElectricConductor(
                        physics=m,
                        boundary=interface(meshes[name], "upper")
                        | interface(meshes[name], "lower"),
                    ),
                    LumpedPort(
                        physics=m,
                        boundary=interface(meshes[name], "feed"),
                        direction=(0.0, 0.0, 1.0),
                        impedance=50.0,
                        incident_power=1.0,
                    ),
                    LumpedElement(
                        physics=m,
                        boundary=interface(meshes[name], "termination"),
                        direction=(0.0, 0.0, 1.0),
                        resistance=terminator,
                    ),
                    ImpedanceBoundary(
                        physics=m, boundary=air.boundaries.wall, admittance=1 / eta0
                    ),
                ),
            ),
            mesh=meshes[name],
            numerics=numerics,
        ).solve_stationary(),
        m,
    )
)(model(frequency))

exponents = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 4.5])
frequencies = 250e6 * ratio**exponents
pairs = tuple(
    (low, high)
    for low in range(len(exponents))
    for high in range(len(exponents))
    if abs(exponents[high] - exponents[low] - 1.0) < 1e-9
)
runs = {f: solve("coarse", f) for f in frequencies}
control = solve("fine", frequencies[4])

# ## Results
#
# The input impedance in the engineering convention $R+\mathrm jX$ (the model uses $e^{-\mathrm i\omega t}$,
# hence the conjugate), the reflection against the 100 Ω feeder that matches the printed line and the standing-wave ratio
# $(1+|\Gamma|)/(1-|\Gamma|)$, together with the element whose half-wave resonance is closest to the
# frequency.

impedance = {f: np.conj(input_impedance(*run)) for f, run in runs.items()}
reflection = {
    f: abs((impedance[f] - terminator) / (impedance[f] + terminator)) for f in impedance
}
standing = {f: (1 + reflection[f]) / (1 - reflection[f]) for f in impedance}
resonances = 250e6 * ratio ** np.arange(7)
print(
    "f [MHz]   Z_in [ohm]            |S11| [dB]   VSWR   active element   its resonance [MHz]"
)
for f in frequencies:
    near = int(np.argmin(np.abs(np.log(resonances / f))))
    print(
        f"{f / 1e6:7.1f}   {impedance[f].real:7.2f} {impedance[f].imag:+8.2f}j {20 * np.log10(reflection[f]):12.1f} {standing[f]:6.3f} {near:17d} {resonances[near] / 1e6:21.1f}"
    )
print(
    f"over the band: median resistance {np.median([impedance[f].real for f in frequencies]):.1f} ohm, "
    f"VSWR between {min(standing[f] for f in frequencies):.3f} and {max(standing[f] for f in frequencies):.3f}, "
    f"below 2 at {sum(standing[f] < 2.0 for f in frequencies)} of {len(frequencies)} frequencies (design curves: below 2)"
)
print(
    f"\nmesh study, one factor multiplies every size: at {frequencies[4] / 1e6:.1f} MHz "
    f"{meshes['coarse'].cell_count} tetrahedra (factor 1) give "
    f"{impedance[frequencies[4]].real:.2f}{impedance[frequencies[4]].imag:+.2f}j ohm, {meshes['fine'].cell_count} (factor 0.75) give "
    f"{np.conj(input_impedance(*control)).real:.2f}{np.conj(input_impedance(*control)).imag:+.2f}j ohm, "
    f"difference {abs(np.conj(input_impedance(*control)) - impedance[frequencies[4]]) / abs(impedance[frequencies[4]]):.1%}"
)

# ## The log-periodic scaling
#
# Six pairs of the sweep are a factor 1.27 apart, the period of the structure, so the impedance must
# repeat over them. The pairs in the middle of the band, where the active region has elements on both
# sides of it, are the fair test; the pair that reaches the top of the band runs into the shortest
# element, where the array stops being log-periodic.

print("f [MHz]   Z(f) [ohm]          1.27 f [MHz]   Z(1.27 f) [ohm]       difference")
for low, high in pairs:
    print(
        f"{frequencies[low] / 1e6:7.1f}   {impedance[frequencies[low]].real:7.2f} {impedance[frequencies[low]].imag:+7.2f}j "
        f"{frequencies[high] / 1e6:14.1f}   {impedance[frequencies[high]].real:7.2f} {impedance[frequencies[high]].imag:+7.2f}j "
        f"{abs(impedance[frequencies[high]] - impedance[frequencies[low]]) / abs(impedance[frequencies[low]]):14.1%}"
    )
print(
    f"median over the {len(pairs)} pairs "
    f"{np.median([abs(impedance[frequencies[high]] - impedance[frequencies[low]]) / abs(impedance[frequencies[low]]) for low, high in pairs]):.1%}"
)

# ## Radiation pattern, directivity and power balance
#
# `far_field` turns the field on a sphere of 500 mm, outside every part of the antenna and inside the
# absorbing wall, into the far-field amplitude $\mathbf F$ with $\mathbf E\sim e^{\mathrm ikR}/R\,\mathbf F$.
# Over the whole sphere it gives the radiated power and the directivity
# $D=4\pi|F|^2_{\max}/\oint|F|^2\mathrm d\Omega$; the cut at $\theta=90^\circ$ is the plane of the
# elements, with $\varphi=0$ pointing at the fed end.

polar = np.linspace(0.0, np.pi, 37)
azimuth = np.linspace(-np.pi, np.pi, 73)
mesh_polar, mesh_azimuth = np.meshgrid(polar, azimuth, indexing="ij")
chosen = (frequencies[0], frequencies[5], frequencies[7])
patterns = {
    f: np.sum(
        np.abs(
            far_field(
                *runs[f],
                mesh_polar.ravel(),
                phi=mesh_azimuth.ravel(),
                radius=0.50,
                center=(0.0, 0.0, 0.0),
            )
        )
        ** 2,
        axis=1,
    ).reshape(mesh_polar.shape)
    for f in chosen
}
solid = {
    f: np.trapezoid(
        np.trapezoid(patterns[f] * np.sin(polar)[:, None], polar, axis=0), azimuth
    )
    for f in chosen
}
print(
    "f [MHz]   directivity [dBi]   design curves   beam azimuth [deg]   front / back   P_rad [W]   P_acc [W]   P_acc - P_rad = the resistor [W]"
)
for f in chosen:
    accepted = 1.0 - abs(scattering_parameters(*runs[f])[(0, 0)]) ** 2
    cut = patterns[f][len(polar) // 2]
    print(
        f"{f / 1e6:7.1f} {10 * np.log10(4 * np.pi * patterns[f].max() / solid[f]):19.2f} {7.5:15.1f} "
        f"{np.degrees(azimuth[np.argmax(cut)]):20.1f} {cut[len(azimuth) // 2] / cut[0]:14.2f} {solid[f] / (2 * eta0):11.4f} {accepted:11.4f} "
        f"{accepted - solid[f] / (2 * eta0):28.4f}"
    )

# ## Figure
#
# Left: the standing-wave ratio over the band with the limit of 2 of the design curves. Middle: input
# resistance and reactance; they wobble around the feeder impedance instead of sweeping through a
# resonance, which is what makes the antenna broadband, and the two marks show the same frequency on the
# finer mesh. Right: the pattern in the plane of the elements at three frequencies, normalized to its
# maximum; the beam looks towards the fed end at $0^\circ$ and sharpens as more elements become active.

fine = np.conj(input_impedance(*control))
fig = plots.figure(1, 3, size=(21, 6))
plots.line(
    frequencies / 1e6,
    {"VSWR on a 100 ohm line": [standing[f] for f in frequencies]},
    markers=True,
    hlines={"limit 2 of the design curves": 2.0},
    xlabel="frequency [MHz]",
    ylabel="VSWR",
    scale="logx",
    title="Standing-wave ratio over the band",
    legend="upper left",
    ax=fig[0],
)
plots.line(
    frequencies / 1e6,
    {
        "resistance": [impedance[f].real for f in frequencies],
        "reactance": [impedance[f].imag for f in frequencies],
    },
    points={
        "finer mesh": (
            [frequencies[4] / 1e6, frequencies[4] / 1e6],
            [fine.real, fine.imag],
        )
    },
    markers=True,
    hlines={"100 ohm feeder": terminator, "0": 0.0},
    xlabel="frequency [MHz]",
    ylabel="input impedance [ohm]",
    scale="logx",
    title="Input impedance",
    legend="lower left",
    ax=fig[1],
)
plots.line(
    np.degrees(azimuth),
    {
        f"{f / 1e6:.0f} MHz": patterns[f][len(polar) // 2]
        / patterns[f][len(polar) // 2].max()
        for f in chosen
    },
    xlabel="azimuth from the fed end [deg]",
    ylabel="|F|^2 / max",
    title="Pattern in the plane of the elements",
    legend="upper right",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Raise the number of elements or the scale factor in `log_periodic_dipole_array_geometry.py`: a $\tau$
# closer to 1 packs the elements more densely, raises the directivity and widens the band, at the cost of
# more metal and a larger model. Narrowing the two feeder strips or moving them apart raises the feeder
# impedance and shifts the whole impedance level; the terminating resistor should follow it. A finer sweep
# is one number in `frequencies`.
