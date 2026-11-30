"""OneSimulation example: adapter between a rectangular and an elliptical waveguide (3D).
Requires the installed, activated OneSimulation runtime.

A WR-90 rectangular waveguide is joined to an elliptical waveguide by a smooth 48 mm transition, read
from a STEP file built by a loft through both cross-sections. The time-harmonic Maxwell equations are
solved with second-order Nédélec elements; each end carries a numerical waveguide port that computes the
vector modes of its own cross-section, rectangular or elliptical. The port propagation constants are
compared with the closed form of the rectangular TE10 mode and with the Mathieu-function cutoff of the
elliptical eTE11 mode, the power balance of the lossless adapter is checked, and a mesh study shows the
convergence.
"""

# # Rectangular-to-elliptical waveguide adapter
#
# Elliptical waveguides are drawn as one seamless tube and are used for long low-loss runs between an antenna
# and its transmitter; the equipment at both ends has rectangular flanges. An adapter joins the two: a straight piece
# of WR-90 rectangular guide ($a=22.86$ mm, $b=10.16$ mm), a transition whose cross-section changes smoothly from
# the rectangle to the ellipse (semi-axes $11.8$ mm and $5.1$ mm) over 48 mm, and a straight piece of elliptical
# guide. If the transition is gentle, the TE$_{10}$ wave of the rectangle turns into the eTE$_{11}$ wave of the
# ellipse without reflection. The electric field obeys
#
# $$\nabla\times\big(\mu_r^{-1}\nabla\times\mathbf E\big)-k_0^2\varepsilon_r\mathbf E=0,\qquad k_0=\omega/c .$$
#
# | faces | condition |
# |---|---|
# | `port_rectangular` ($z=0$) | numerical waveguide port, two modes of the rectangle, TE$_{10}$ fed with 1 W |
# | `port_elliptical` ($z=67$ mm) | numerical waveguide port, two modes of the ellipse, passive |
# | `wall` | perfect electric conductor |
#
# Each port computes the vector modes of its own face: the first mode propagates, the second is evanescent
# over the whole band and only absorbs the near field of the transition. The air inside the adapter comes from the
# CAD file `rectangular_to_elliptical_waveguide_adapter.step`, written by
# `rectangular_to_elliptical_waveguide_adapter_geometry.py` with the CAD objects of OneSimulation (a `Loft` through
# four sections: rectangle, rectangle, ellipse, ellipse).
#
# **Reference.** (i) The TE$_{mn}$ modes of the rectangular guide have the propagation constant
# $\beta=\sqrt{k_0^2-(m\pi/a)^2-(n\pi/b)^2}$ (D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley 2012, §3.3):
# TE$_{10}$ propagates above 6.56 GHz, TE$_{20}$ above 13.11 GHz. (ii) The modes of the elliptical guide separate in
# elliptic coordinates $x=f\cosh\xi\cos\eta$, $y=f\sinh\xi\sin\eta$ with the focal half-distance $f=\sqrt{a^2-b^2}$
# and the wall at $\xi_0=\operatorname{arcosh}(a/f)$; the even TE modes need $\mathrm{Ce}_m'(\xi_0,q)=0$ for the
# modified Mathieu function $\mathrm{Ce}_m$, and the cutoff wavenumber is $k_c=2\sqrt q/f$ (L. J. Chu, *J. Appl. Phys.*
# 9, 583, 1938; J. G. Kretzschmar, *IEEE Trans. Microwave Theory Tech.* 18, 547, 1970). For this ellipse the eTE$_{11}$
# mode is cut off at 7.59 GHz and the next mode, eTE$_{21}$, at 13.90 GHz, so both guides are single-moded over the
# X band. (iii) The lossless adapter conserves power, $|S_{11}|^2+|S_{21}|^2=1$.

import time

import numpy as np
from onesim.cad.d2 import Plane
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import IsotropicElectromagneticMaterial
from onesim.meshing import TetrahedralMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Nedelec
from onesim.numerics.linear import ComplexSparseDirect, PortModeEigenSolver
from onesim.physics.electromagnetics import (
    FrequencyDomainMaxwell,
    PerfectElectricConductor,
    SectionWaveguidePort,
    port_modes,
    scattering_parameters,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.sparse.linalg import eigs
from scipy.special import mathieu_modcem1

theme.set()

light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)
width, height, semi_major, semi_minor = 0.02286, 0.01016, 0.0118, 0.0051

# ## Geometry and mesh
#
# `load` reads the adapter with its named faces. Quadratic tetrahedra follow the curved elliptical wall
# three meshes of at most 4, 3 and 2.5 mm are built for the mesh study; the mode solver of the port works on the straight-edged
# triangulation of the port face, so the elliptical rim is a polygon whose error the mesh study shows.

adapter = load("rectangular_to_elliptical_waveguide_adapter.step")
faces = adapter.boundaries
sizes = (0.004, 0.003, 0.0025)
meshes = {size: TetrahedralMesher(target_size=size).generate(adapter) for size in sizes}

view = plots.Camera(elevation=28, azimuth=-62)
fig = plots.figure(1, 2, size=(16, 6))
plots.geometry(
    adapter,
    selection={
        "rectangular port": faces.port_rectangular,
        "elliptical port": faces.port_elliptical,
        "wall": faces.wall,
    },
    labels=False,
    camera=view,
    title="Air inside the adapter (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[0.003],
    groups=("all",),
    legend=False,
    camera=view,
    title=f"3 mm mesh: {meshes[0.003].cell_count} tetrahedra",
    ax=fig[1],
)
plots.show()

# ## Model
#
# Second-order Nédélec elements and a complex sparse direct solver. The ports compute two modes of their face
# with an explicit eigen solver; the rectangular port feeds 1 W into its first mode. The first study fixes the
# frequency at 10 GHz and refines the mesh, the second sweeps the X band on the 3 mm mesh.

modes = PortModeEigenSolver(dense_limit=500, tolerance=1e-10, dense=eig, krylov=eigs)
model = lambda frequency: FrequencyDomainMaxwell(
    domain=adapter.volume,
    frequency=frequency,
    material=IsotropicElectromagneticMaterial(),
    phasor_convention="exp(-i*omega*t)",
    amplitude_convention="peak",
)
solve = lambda size, m: Simulation(
    problem=Problem(
        name="Waveguide adapter",
        geometry=adapter,
        physics=(m,),
        boundary_conditions=(
            SectionWaveguidePort(
                mode_solver=modes,
                physics=m,
                boundary=faces.port_rectangular,
                modes=2,
                incident_power=1.0,
            ),
            SectionWaveguidePort(
                mode_solver=modes, physics=m, boundary=faces.port_elliptical, modes=2
            ),
            PerfectElectricConductor(physics=m, boundary=faces.wall),
        ),
    ),
    mesh=meshes[size],
    numerics=Numerics(
        spatial=FiniteElement(element=Nedelec(order=2)),
        linear_solver=ComplexSparseDirect(),
    ),
).solve_stationary()

timing, study = {}, {}
for size in sizes:
    start = time.perf_counter()
    study[size] = solve(size, m := model(10e9)), m
    timing[size] = time.perf_counter() - start

sweep_frequencies = np.arange(8.5e9, 12.01e9, 0.5e9)
sweep = {
    f: scattering_parameters(solve(0.003, m := model(f)), m) for f in sweep_frequencies
}

# ## Results
#
# The propagation constants of the two modes of each port at 10 GHz against the closed forms: for the
# rectangle the TE$_{10}$ and TE$_{20}$ formulas, for the ellipse the Mathieu-function cutoffs of eTE$_{11}$ and
# eTE$_{21}$ (the second mode of each port is evanescent, $\beta$ imaginary). Then the S-parameters at 10 GHz for every
# mesh with the power balance, and the reflection over the band.

focal = np.sqrt(semi_major**2 - semi_minor**2)
xi0 = np.arccosh(semi_major / focal)
cutoff = (
    lambda order: 2
    * np.sqrt(brentq(lambda q: mathieu_modcem1(order, q, xi0)[1], 0.05, 5.0))
    / focal
)
k0 = 2 * np.pi * 10e9 / light
exact = {
    "rectangular": [np.sqrt(k0**2 - (m * np.pi / width) ** 2 + 0j) for m in (1, 2)],
    "elliptical": [np.sqrt(k0**2 - cutoff(m) ** 2 + 0j) for m in (1, 2)],
}
print(
    f"elliptical port: cutoff of eTE11 {light * cutoff(1) / (2 * np.pi) / 1e9:.3f} GHz, of eTE21 {light * cutoff(2) / (2 * np.pi) / 1e9:.3f} GHz; "
    f"rectangular port: TE10 {light / (2 * width) / 1e9:.3f} GHz, TE20 {light / width / 1e9:.3f} GHz"
)
print("propagation constants at 10 GHz on the 2.5 mm mesh, 1/m:")
print(
    "port          mode   computed                 exact                    deviation"
)
for (name, reference), port in zip(exact.items(), port_modes(*study[0.0025])):
    for index, (computed, target) in enumerate(
        zip(port["propagation_constant"], reference)
    ):
        computed, target = complex(computed), complex(target)
        print(
            f"{name:12s} {index + 1:5d}   {computed.real:+9.3f}{abs(computed.imag):+9.3f}j   {target.real:+9.3f}{abs(target.imag):+9.3f}j   {abs(abs(computed) / abs(target) - 1):10.1e}"
        )
print("mesh study at 10 GHz:")
print(
    "cell size [mm]   tetrahedra   S11                  S21                  |S11|^2    |S11|^2+|S21|^2-1   time [s]"
)
for size in sizes:
    s = scattering_parameters(*study[size])
    print(
        f"{1e3 * size:12.1f}   {meshes[size].cell_count:9d}   {s[(0, 0)].real:+.5f}{s[(0, 0)].imag:+.5f}j   {s[(1, 0)].real:+.5f}{s[(1, 0)].imag:+.5f}j   "
        f"{abs(s[(0, 0)]) ** 2:.1e}   {abs(s[(0, 0)]) ** 2 + abs(s[(1, 0)]) ** 2 - 1:+17.1e}   {timing[size]:7.1f}"
    )
print("sweep on the 3 mm mesh:")
print("frequency [GHz]   |S11|^2     |S21|^2     return loss [dB]   |S11|^2+|S21|^2-1")
for f in sweep_frequencies:
    s = sweep[f]
    print(
        f"{f / 1e9:14.1f}   {abs(s[(0, 0)]) ** 2:.2e}   {abs(s[(1, 0)]) ** 2:.6f}   {-20 * np.log10(abs(s[(0, 0)])):16.1f}   {abs(s[(0, 0)]) ** 2 + abs(s[(1, 0)]) ** 2 - 1:+17.1e}"
    )

# ## Figure
#
# Left: reflection and transmission over the X band. Middle: the deviation of the propagation constant of
# the propagating port mode from its closed form over the cell size, for both ports. Right: the time for mesh,
# port modes and solution.

deviation = {
    name: [
        abs(
            abs(complex(port_modes(*study[size])[index]["propagation_constant"][0]))
            / abs(exact[name][0])
            - 1
        )
        for size in sizes
    ]
    for index, name in enumerate(exact)
}
fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    sweep_frequencies / 1e9,
    {
        "|S11| [dB]": [20 * np.log10(abs(sweep[f][(0, 0)])) for f in sweep_frequencies],
        "|S21| [dB]": [20 * np.log10(abs(sweep[f][(1, 0)])) for f in sweep_frequencies],
    },
    markers=True,
    xlabel="frequency [GHz]",
    ylabel="scattering parameter [dB]",
    title="Adapter over the X band",
    legend="center right",
    ax=fig[0],
)
plots.line(
    1e3 * np.array(sizes),
    {f"{name} port": values for name, values in deviation.items()},
    markers=True,
    scale="loglog",
    xlabel="cell size [mm]",
    ylabel="relative deviation of beta",
    title="Port modes against the closed forms at 10 GHz",
    ax=fig[1],
)
plots.line(
    1e3 * np.array(sizes),
    {"adapter": [timing[size] for size in sizes]},
    markers=True,
    scale="loglog",
    xlabel="cell size [mm]",
    ylabel="time for mesh, ports and solution [s]",
    title="Cost of the model",
    legend="upper right",
    ax=fig[2],
)
plots.show()

# The electric field at 10 GHz in the two mid-planes of the adapter: in the plane $y=0$ (across the broad side)
# the TE$_{10}$ half-sine of the rectangle narrows into the eTE$_{11}$ pattern of the ellipse; in the plane $x=0$ the
# field stays nearly uniform across the height as the height shrinks.

field = study[0.0025][0].field(study[0.0025][1].electric_field)
fig = plots.figure(1, 2, size=(11, 9))
for index, (label, normal) in enumerate((("y = 0", (0, 1, 0)), ("x = 0", (1, 0, 0)))):
    plots.section(
        field,
        plane=Plane(origin=(0.0, 0.0, 0.0), normal=normal),
        component=lambda E, position: np.linalg.norm(E, axis=1),
        limits=(0, 3600),
        contours=10,
        length_unit="mm",
        label="|E| [V/m]",
        title=f"|E| in the plane {label}, 10 GHz",
        ax=fig[index],
    )
plots.show()

# ## Going further
#
# Shorten the transition in `rectangular_to_elliptical_waveguide_adapter_geometry.py` (move the third section towards
# the second) and the reflection grows; an abrupt junction excites the evanescent second modes of both ports strongly,
# which is why the ports keep two modes. Replace the ellipse by a circle to build a rectangular-to-circular
# transition, whose TE$_{11}$ cutoff is the Bessel root $k_ca=1.8412$.
