"""OneSimulation example: three-omega measurement with a disc heater, solved in the frequency domain.
Requires the installed, activated OneSimulation runtime.

A small disc heater on the flat end of a fused-silica cylinder is driven with an oscillating heat flux.
The temperature oscillation of the heater follows from the heat equation in the frequency domain, one
complex linear system per frequency, on the meridian plane of the axisymmetric sample. Amplitude and
phase over frequency are compared with the Hankel-transform solution of the half-space.
"""

# # Three-omega measurement with a disc heater
#
# In the three-omega method a thin metal heater on the sample surface is driven by an alternating
# current of angular frequency $\omega$. The heating power oscillates at $2\omega$, so does the heater
# temperature, and the heater resistance follows with it; the resulting voltage component at $3\omega$
# carries the amplitude and the phase of the temperature oscillation. The thermal conductivity of the
# sample follows from how fast this oscillation falls with frequency.
#
# Here the heater is a disc of radius $a=50\ \mu$m on the flat end of a fused-silica cylinder (radius
# and height 1.5 mm; $k=1.4$ W/(m K), $\rho=2200$ kg/m³, $c_p=730$ J/(kg K)). Everything is symmetric
# about the axis, so the complex temperature amplitude $\hat T(r,z)$ depends on the radius and the
# depth only and obeys, at the heating frequency $\omega_h=2\omega$,
#
# $$\mathrm{i}\,\omega_h\,\rho c_p\,\hat T=\frac1r\frac{\partial}{\partial r}\Big(k\,r\,\frac{\partial\hat T}{\partial r}\Big)+\frac{\partial}{\partial z}\Big(k\,\frac{\partial\hat T}{\partial z}\Big).$$
#
# | face | condition |
# |---|---|
# | `heater`: disc, $r<a$ | heat flux amplitude $\hat q=10^5$ W/m² into the sample |
# | `surface`: rest of the flat end | insulated |
# | `outer`, `bottom` | amplitude 0 (reference temperature) |
#
# The cylinder comes from the CAD file `three_omega_disc_heater.step`, half a solid of revolution;
# the script `three_omega_disc_heater_geometry.py` builds it with the CAD objects of OneSimulation and
# names the faces. The model is its meridian plane: $x$ is the radius and $y$ the depth direction.
#
# **Reference.** For a half-space the Hankel transform in $r$ gives the amplitude in closed form
# (H. S. Carslaw and J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed., 1959, ch. 10 and 14; the
# strip heater of the original method is treated in D. G. Cahill, *Rev. Sci. Instrum.* **61**, 802, 1990).
# Averaged over the heater disc,
#
# $$\langle\hat T\rangle=\frac{2\,\hat q\,a}{k}\int_0^\infty\frac{J_1(x)^2}{x\sqrt{x^2+\mathrm{i}\,\omega_h a^2/\alpha}}\,\mathrm{d}x,\qquad \alpha=\frac{k}{\rho c_p},$$
#
# which tends to the steady value $8\hat q a/(3\pi k)$ for $\omega_h\to0$. The thermal penetration depth is
# $\delta=\sqrt{\alpha/(\pi f_h)}$ with $f_h=\omega_h/2\pi$.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import IsotropicSolid
from onesim.meshing import TriangularMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange, RevolvedH1SpaceFactory
from onesim.numerics.linear import ComplexSparseDirect
from onesim.physics.heat_transfer import FixedTemperature, HeatConduction, HeatFlux
from onesim.results.comparisons import convergence
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme
from scipy.special import j1

theme.set()

# ## Geometry and mesh
#
# `load` returns the half cylinder with its named faces; `section` with the plane $y=0$ returns the
# meridian plane, whose sides keep the names of the faces they were cut from. Three triangular meshes
# halve the cell size from one to the next. The mesh is graded towards the heater, whose edge is where
# the heat flux jumps.

sample = load("three_omega_disc_heater.step")
faces = sample.boundaries
plane = sample.section((0, 1, 0))
sides = plane.boundaries
radius = 50e-6
scales = [1.0, 0.5, 0.25]
meshes = [
    TriangularMesher(
        target_size=1.5e-4 * scale,
        grading=0.25,
        local_sizes={"heater": radius / 6 * scale},
    ).generate(plane)
    for scale in scales
]

fig = plots.figure(1, 2, size=(14, 6))
plots.geometry(
    sample,
    selection={
        "heater": faces.heater,
        "free surface": faces.surface,
        "reference temperature": faces.outer | faces.bottom,
    },
    labels=False,
    camera=plots.Camera(elevation=25, azimuth=-150),
    title="Half cylinder with its named faces",
    ax=fig[0],
)
plots.mesh(
    meshes[1],
    groups=("all",),
    legend=False,
    title=f"Meridian plane, middle mesh: {meshes[1].cell_count} triangles",
    ax=fig[1],
)
plots.show()

# ## Model and frequency sweep
#
# `HeatConduction` with a `frequency` solves for complex amplitudes. `RevolvedH1SpaceFactory` turns the
# quadratic Lagrange space of the meridian plane into an axisymmetric one (weight $2\pi r$), and
# `solve_frequency` returns one result per frequency of the list. The electric frequencies run from
# 3 Hz to 3 kHz; the temperature oscillates at twice that. A positive `HeatFlux` leaves the body, so
# the heating enters with a negative sign.

glass = IsotropicSolid(
    density=2200.0,
    specific_heat_capacity=730.0,
    thermal_conductivity=1.4,
    youngs_modulus=7e10,
    poisson_ratio=0.17,
    thermal_expansion_coefficient=5e-7,
)
flux = 1e5
electric = np.array([3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3])
heating = 2 * electric
model = HeatConduction(
    domain=plane.domain(), material=glass, frequency=float(heating[0])
)
problem = Problem(
    name="Three-omega disc heater",
    geometry=plane,
    physics=(model,),
    boundary_conditions=(
        FixedTemperature(boundary=sides.bottom | sides.outer, physics=model, value=0.0),
        HeatFlux(boundary=sides.heater, physics=model, value=-flux),
    ),
)
numerics = Numerics(
    spatial=FiniteElement(element=Lagrange(order=2), provider=RevolvedH1SpaceFactory()),
    linear_solver=ComplexSparseDirect(),
)
sweeps = [
    Simulation(problem=problem, mesh=mesh, numerics=numerics).solve_frequency(
        tuple(heating)
    )
    for mesh in meshes
]
average = [
    np.array(
        [
            result.field(model.temperature).integrate(boundary=sides.heater).value
            / (np.pi * radius**2)
            for _, result in sweep
        ]
    )
    for sweep in sweeps
]

# ## Comparison with the half-space solution
#
# The Hankel integral is evaluated for every frequency on a fine grid. Amplitude and phase of the
# heater-average temperature are listed for the finest mesh, and the largest deviation of the complex
# amplitude for each mesh.

alpha = glass.thermal_conductivity / (glass.density * glass.specific_heat_capacity)
x = np.linspace(1e-9, 3000.0, 3_000_001)
reference = np.array(
    [
        2
        * flux
        * radius
        / glass.thermal_conductivity
        * np.trapezoid(
            j1(x) ** 2 / (x * np.sqrt(x**2 + 1j * 2 * np.pi * f * radius**2 / alpha)), x
        )
        for f in heating
    ]
)
static = 8 * flux * radius / (3 * np.pi * glass.thermal_conductivity)
depth = np.sqrt(alpha / (np.pi * heating))
errors = [float(np.max(abs(values / reference - 1))) for values in average]
study = convergence(errors, scales)
print(f"steady value 8 q a / (3 pi k) = {static:.4f} K")
print(
    " f electric [Hz]   depth [um]   |T| computed [K]   |T| half-space [K]   phase computed [deg]   phase half-space [deg]   deviation"
)
for f, d, value, exact in zip(electric, depth, average[-1], reference):
    print(
        f"{f:14.0f} {1e6 * d:12.1f} {abs(value):18.5f} {abs(exact):20.5f} {np.degrees(np.angle(value)):22.3f} {np.degrees(np.angle(exact)):24.3f} {abs(value / exact - 1):11.2e}"
    )
print("cell size factor   triangles   largest deviation of the complex amplitude")
for scale, mesh, error in zip(scales, meshes, errors):
    print(f"{scale:16.2f} {mesh.cell_count:11d} {error:30.2e}")
print(f"observed order {study.order:.2f}")

# ## Figure
#
# Amplitude and phase of the heater temperature over the electric frequency, with the half-space
# solution, and the mesh study. Below, the amplitude in the sample near the heater at three
# frequencies: the heat reaches one penetration depth into the sample, so the pattern shrinks as the
# frequency rises.

fig = plots.figure(1, 3, size=(19, 5.5))
plots.line(
    x=electric,
    y={"computed": abs(average[-1])},
    reference={"half-space (Hankel integral)": abs(reference)},
    markers=True,
    scale="loglog",
    xlabel="electric frequency f [Hz]",
    ylabel="|T| of the heater [K]",
    title="Amplitude of the heater temperature",
    hlines={"steady value": static},
    legend="lower left",
    ax=fig[0],
)
plots.line(
    x=electric,
    y={"computed": np.degrees(np.angle(average[-1]))},
    reference={"half-space (Hankel integral)": np.degrees(np.angle(reference))},
    markers=True,
    scale="logx",
    xlabel="electric frequency f [Hz]",
    ylabel="phase of the heater temperature [deg]",
    title="Phase lag behind the heating",
    legend="lower left",
    ax=fig[1],
)
plots.line(
    y={"quadratic triangles": (scales, errors)},
    markers=True,
    scale="loglog",
    xlabel="cell size factor",
    ylabel="largest deviation",
    title="Mesh study",
    ax=fig[2],
)
plots.show()

field = [sweeps[-1][index][1].field(model.temperature) for index in (1, 3, 5)]
fig = plots.figure(1, 3, size=(19, 5.5))
for panel, (index, field_i) in enumerate(zip((1, 3, 5), field)):
    plots.surface(
        field_i,
        component=lambda T, position: abs(T),
        limits=(0, 3.0),
        contours=12,
        subdivisions=3,
        xlimits=(0, 2e-4),
        ylimits=(1.5e-3 - 2e-4, 1.5e-3),
        length_unit="um",
        xlabel="radius r [um]",
        ylabel="height y [um]",
        label="|T| [K]",
        title=f"f = {electric[index]:.0f} Hz, depth {1e6 * depth[index]:.0f} um",
        ax=fig[panel],
    )
plots.show()

# ## Going further
#
# Change the heater radius or the material in the model, or move the frequencies: the penetration depth
# $\delta$ decides which part of the sample the measurement sees. The same model with a layered cylinder
# (one STEP file per layer) shows how a thin film on a substrate bends the amplitude curve.
