"""OneSimulation example: the Peltier-cooled leg of a thermoelectric cooler with copper caps (3D).
Requires the installed, activated OneSimulation runtime.

A square leg of a thermoelectric cooler, 6 mm long with two 0.1 mm copper caps, is grounded and held at
0 degrees Celsius at one end while 0.7 A is fed into the other. The leg is read from a STEP file, the
caps are named cell regions of its mesh, and the stationary Seebeck, Peltier, Thomson and resistive
terms are solved together with quadratic Lagrange tetrahedra. The temperature of the free end and the
terminal voltage are compared with the closed-form solution of the same leg in one dimension, and the
current through every cross-section is checked against the fed current.
"""

# # A thermoelectric leg with copper caps
#
# The leg is the working part of a Peltier cooler: a bar of a doped semiconductor between two metal
# contacts. When a current is driven through it, each contact carries a reversible Peltier heat
# $\Pi J=TSJ$ across it, so one contact cools and the other heats, while the bar itself warms by its own
# resistive loss. The balance of the two decides how cold the free end gets.
#
# With the potential $V$, the temperature $T$, the conductivity $\sigma$, the thermal conductivity $k$
# and the Seebeck coefficient $S$ the stationary equations are
#
# $$\mathbf J=\sigma(-\nabla V-S\nabla T),\qquad \mathbf q=-k\nabla T+TS\mathbf J,\qquad
#   \nabla\cdot\mathbf J=0,\qquad \nabla\cdot\mathbf q=\mathbf E\cdot\mathbf J .$$
#
# | region | $\sigma$ [S/m] | $k$ [W/(m K)] | $S$ [V/K] |
# |---|---|---|---|
# | leg, 5.8 mm of a doped semiconductor | $1.1\times10^5$ | 1.6 | $2\times10^{-4}$ |
# | two copper caps, 0.1 mm each | $5.998\times10^7$ | 400 | $6.5\times10^{-6}$ |
#
# | boundary | condition |
# |---|---|
# | `base` (the grounded end) | $V=0$ and $T=273.15$ K |
# | `terminal` (the free end) | outward normal current $-I/A$ with $I=0.7$ A, total heat flux zero |
# | `mantle` (the four sides) | outward normal current zero, total heat flux zero |
#
# The cross-section is $A=1$ mm$^2$. The leg comes from the CAD file
# `thermoelectric_leg_with_copper_caps.step` and the two caps from
# `..._cap_base.step` and `..._cap_terminal.step`, all written by
# `thermoelectric_leg_with_copper_caps_geometry.py`; the caps are embedded in the mesh of the leg, so
# that its cells follow their interfaces and each cap is a cell region that carries the copper data.
#
# **Reference.** The leg is slender and insulated all round, so the fields vary along $z$ only, and the
# one-dimensional problem has a closed-form solution. The current density is uniform,
# $J=-I/A$. With a constant Seebeck coefficient the Thomson term vanishes and the core obeys
# $kT''=-J^2/\sigma$, so over the core of length $L=5.8$ mm, measured from the top of the lower cap,
#
# $$T(\zeta)=T_0+\alpha\zeta-\frac{J^2}{2k\sigma}\zeta^2,\qquad
#   \alpha=\frac{\frac{J^2}{\sigma}L+SJT_0-SJ\frac{J^2}{2k\sigma}L^2}{k-SJL},$$
#
# where $\alpha$ follows from the free end carrying no total heat flux, $-kT'(L)+T(L)SJ=0$. The copper
# caps are 250 times better conductors and 58 times thinner than the core, so they add only
# hundredths of a kelvin. The terminal voltage is the resistive drop of the three segments in series plus
# the Seebeck voltage of the temperature difference,
#
# $$V_\mathrm{terminal}=I\left(\frac{L}{\sigma A}+\frac{2d}{\sigma_\mathrm{Cu}A}\right)
#   +S\bigl(T_0-T(L)\bigr).$$
#
# The textbook treatment of both expressions is H. J. Goldsmid, *Introduction to Thermoelectricity*,
# Springer 2010, chapter 1; the reciprocity of the transport coefficients used by the model goes back to
# H. B. Callen, *Phys. Rev.* 73 (1948) 1349. In addition, charge conservation demands that the current
# through every cross-section of the leg be exactly the fed 0.7 A.

import numpy as np
from onesim.cad.d2 import Plane
from onesim.cad.exchange import load
from onesim.meshing import LocalRefinement, TetrahedralMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.physics.electromagnetics.electric_fields import PrescribedNormalCurrent
from onesim.physics.electrostatics import FixedPotential
from onesim.physics.heat_transfer import (
    FixedTemperature,
    IsotropicThermoelectricMaterial,
    ThermoelectricConduction,
    ThermoelectricHeatFlux,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

side, height, cap = 1.0e-3, 6.0e-3, 0.1e-3
area, core_length, current, base_temperature = (
    side * side,
    height - 2 * cap,
    0.7,
    273.15,
)

# ## Geometry and mesh
#
# `load` reads the leg and the two caps. The caps enter the mesh of the leg as embedded regions and are
# refined to a third of the cell size, so that the thin contacts carry several cells across. Two cell
# sizes, 0.3 and 0.2 mm, form the mesh study.

leg = load("thermoelectric_leg_with_copper_caps.step")
caps = tuple(
    load(f"thermoelectric_leg_with_copper_caps_cap_{name}.step").named(f"cap_{name}")
    for name in ("base", "terminal")
)
faces = leg.boundaries
sizes = (0.3e-3, 0.2e-3)
meshes = {
    size: TetrahedralMesher(
        target_size=size,
        grading=0.3,
        embedded_regions=caps,
        refinements=tuple(
            LocalRefinement(region=part, target_size=size / 3) for part in caps
        ),
    ).generate(leg)
    for size in sizes
}

view = plots.Camera(elevation=22, azimuth=-62)
fig = plots.figure(1, 2, size=(14, 6))
plots.geometry(
    leg,
    selection={"base": faces.base, "terminal": faces.terminal},
    labels=False,
    camera=view,
    length_unit="mm",
    title="The leg with its two end faces (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[sizes[-1]],
    groups=("all",),
    legend=False,
    camera=view,
    length_unit="mm",
    title=f"{meshes[sizes[-1]].cell_count} tetrahedra, caps refined",
    ax=fig[1],
)
plots.show()

# ## Model
#
# One `ThermoelectricConduction` model carries the potential and the temperature of the whole leg. Its
# material is the semiconductor; `region_materials` gives the cells of the two embedded caps the copper
# data instead. The two fields are solved together by Newton's method with the analytic Jacobian of the
# coupled weak form and a sparse direct linear solver.

semiconductor = IsotropicThermoelectricMaterial(
    electrical_conductivity=1.1e5, thermal_conductivity=1.6, seebeck=2.0e-4
)
copper = IsotropicThermoelectricMaterial(
    electrical_conductivity=5.998e7, thermal_conductivity=400.0, seebeck=6.5e-6
)
model = ThermoelectricConduction(
    domain=leg.domain(),
    material=semiconductor,
    initial_temperature=base_temperature,
    region_materials={f"cap_{name}": copper for name in ("base", "terminal")},
)
problem = Problem(
    name="Thermoelectric leg",
    geometry=leg,
    physics=(model,),
    boundary_conditions=(
        FixedPotential(physics=model, boundary=faces.base, value=0.0),
        FixedTemperature(physics=model, boundary=faces.base, value=base_temperature),
        PrescribedNormalCurrent(
            physics=model, boundary=faces.terminal, value=-current / area
        ),
        PrescribedNormalCurrent(physics=model, boundary=faces.mantle, value=0.0),
        ThermoelectricHeatFlux(
            physics=model, boundary=faces.terminal | faces.mantle, value=0.0
        ),
    ),
)
numerics = Numerics(
    spatial=FiniteElement(element=Lagrange(order=2), quadrature_order=4),
    nonlinear_solver=Newton(
        linear_solver=SparseDirect(),
        jacobian="analytic",
        absolute_tolerance=1e-9,
        relative_tolerance=1e-10,
        maximum_iterations=40,
    ),
)
solve = lambda mesh: Simulation(
    problem=problem, mesh=mesh, numerics=numerics
).solve_stationary()
results = {size: solve(mesh) for size, mesh in meshes.items()}

# ## Results
#
# The fields are read on the centre line of the leg. Printed are the temperature of the free end and the
# terminal voltage for both meshes against the closed-form values, the current through three
# cross-sections of the core from the constitutive law $J_z=-\sigma(\partial_zV+S\partial_zT)$, and the
# change between the two meshes. The current is negative because it flows towards the grounded base.

elevations = np.linspace(0.0, height, 241)
line = np.column_stack(
    (
        np.full_like(elevations, 0.5 * side),
        np.full_like(elevations, 0.5 * side),
        elevations,
    )
)
probes = cap + core_length * np.array([0.2, 0.5, 0.8])
samples = np.column_stack(
    (np.full_like(probes, 0.5 * side), np.full_like(probes, 0.5 * side), probes)
)
curvature = (current / area) ** 2 / (
    semiconductor.electrical_conductivity * semiconductor.thermal_conductivity
)
slope = (
    curvature * semiconductor.thermal_conductivity * core_length
    - semiconductor.seebeck * current / area * base_temperature
    + semiconductor.seebeck * current / area * 0.5 * curvature * core_length**2
) / (
    semiconductor.thermal_conductivity
    + semiconductor.seebeck * current / area * core_length
)
reference_temperature = (
    base_temperature + slope * core_length - 0.5 * curvature * core_length**2
)
resistance = core_length / (semiconductor.electrical_conductivity * area) + 2 * cap / (
    copper.electrical_conductivity * area
)
reference_voltage = current * resistance + semiconductor.seebeck * (
    base_temperature - reference_temperature
)
core = (elevations >= cap) & (elevations <= height - cap)
reference_profile = (
    base_temperature
    + slope * (elevations[core] - cap)
    - 0.5 * curvature * (elevations[core] - cap) ** 2
)
reference_potential = (
    current * cap / (copper.electrical_conductivity * area)
    + current
    * (elevations[core] - cap)
    / (semiconductor.electrical_conductivity * area)
    - semiconductor.seebeck * (reference_profile - base_temperature)
)
profiles = {
    size: (
        np.asarray(result.field(model.temperature).evaluate(line)).reshape(-1),
        np.asarray(result.field(model.potential).evaluate(line)).reshape(-1),
    )
    for size, result in results.items()
}
currents = {
    size: -semiconductor.electrical_conductivity
    * area
    * (
        np.asarray(results[size].field(model.potential).gradient(samples)).reshape(
            -1, 3
        )[:, 2]
        + semiconductor.seebeck
        * np.asarray(results[size].field(model.temperature).gradient(samples)).reshape(
            -1, 3
        )[:, 2]
    )
    for size in sizes
}
print(
    "cell size [mm]   tetrahedra   T(terminal) [K]   closed form   voltage [mV]   closed form   current through the core [A]"
)
for size in sizes:
    temperature, potential = profiles[size]
    print(
        f"{1e3 * size:12.2f} {meshes[size].cell_count:12d} {temperature[-1]:17.6f} {reference_temperature:13.6f} "
        f"{1e3 * potential[-1]:14.6f} {1e3 * reference_voltage:13.6f}   "
        + " ".join(f"{value:9.6f}" for value in currents[size])
    )
temperature, potential = profiles[sizes[-1]]
coarse_temperature, coarse_potential = profiles[sizes[0]]
print(
    f"the free end cools from {base_temperature:.2f} K to {temperature[-1]:.4f} K, that is by {base_temperature - temperature[-1]:.4f} K; "
    f"the closed form gives {base_temperature - reference_temperature:.4f} K (difference {temperature[-1] - reference_temperature:+.4f} K, "
    "the temperature drop across the two copper caps that the one-dimensional core neglects)"
)
print(
    f"terminal voltage {1e3 * potential[-1]:.6f} mV against the closed form {1e3 * reference_voltage:.6f} mV "
    f"({potential[-1] / reference_voltage - 1:+.2e} relative); of it {1e3 * current * resistance:.4f} mV are resistive and "
    f"{1e3 * semiconductor.seebeck * (base_temperature - temperature[-1]):.4f} mV are the Seebeck voltage of the temperature difference"
)
print(
    "current through the three cross-sections: "
    + ", ".join(f"{value:.6f} A" for value in currents[sizes[-1]])
    + f", fed {current:.6f} A (largest deviation {np.abs(np.abs(currents[sizes[-1]]) - current).max():.1e} A)"
)
print(
    f"mesh study from {1e3 * sizes[0]:.2f} mm to {1e3 * sizes[-1]:.2f} mm: the temperature on the centre line changes by at most "
    f"{np.abs(temperature - coarse_temperature).max():.4f} K and the potential by at most {1e3 * np.abs(potential - coarse_potential).max():.6f} mV"
)

# ## Figure
#
# The temperature along the centre line with the closed-form parabola of the core, the potential along
# the same line, and the temperature on a cut through the middle of the leg, which shows how little the
# fields vary across the cross-section.

fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    1e3 * elevations,
    {f"{1e3 * size:.1f} mm mesh": profiles[size][0] for size in sizes},
    reference={"closed form of the core": (1e3 * elevations[core], reference_profile)},
    xlabel="height [mm]",
    ylabel="temperature [K]",
    title="Peltier cooling of the free end",
    legend="lower left",
    ax=fig[0],
)
plots.line(
    1e3 * elevations,
    {f"{1e3 * size:.1f} mm mesh": 1e3 * profiles[size][1] for size in sizes},
    reference={
        "closed form of the core": (1e3 * elevations[core], 1e3 * reference_potential)
    },
    xlabel="height [mm]",
    ylabel="potential [mV]",
    title="Potential along the leg",
    legend="upper left",
    ax=fig[1],
)
plots.section(
    results[sizes[-1]].field(model.temperature),
    plane=Plane(origin=(0.5 * side, 0.0, 0.0), normal=(1, 0, 0)),
    contours=16,
    label="temperature [K]",
    length_unit="mm",
    aspect="auto",
    title="Temperature on the cut x = 0.5 mm",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Replace the single leg by a pair of a p-type and an n-type leg between the same caps and the model
# becomes a thermoelectric couple: the current then cools both cold ends at once. Raising the current
# beyond the optimum heats the free end again, because the resistive loss grows with $I^2$ while the
# Peltier heat grows only with $I$; a sweep over the current in `PrescribedNormalCurrent` shows that
# optimum, and a convective or radiative condition on `terminal` turns the leg into a cooler with a load.
