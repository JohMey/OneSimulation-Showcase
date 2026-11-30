"""OneSimulation example: a heated water pipe solved section by section with a pseudoperiodic handover (2D-axisymmetric).
Requires the installed, activated OneSimulation runtime.

A 6 m pipe of 0.1 m radius carries slow laminar water and is heated with 100 W/m² through its wall. The
geometry repeats every metre, the temperature does not: one 1 m section is read from a STEP file and solved
six times, each time with the radial outlet profile of the section before it as its inlet condition. The
chain is compared with the whole pipe solved in one piece and with the first-law energy balance of the
bulk temperature.
"""

# # Pseudoperiodic heating of a water pipe
#
# A long pipe is often the same metre repeated many times. The flow is then periodic, but the temperature
# is not: every metre of wall adds heat, so the field is *pseudoperiodic* - the geometry repeats while the
# solution grows along it. Such a pipe can be solved one section at a time: each section takes the radial
# temperature profile that left the section before it as its own inlet condition, so a mesh of one metre
# serves for the whole pipe.
#
# Water ($\rho=999$ kg/m³, $c_p=4180$ J/(kg K), $k=0.59$ W/(m K), $\mu=1.2\cdot10^{-3}$ Pa s) enters a pipe
# of radius $R=0.1$ m at 283.15 K. The axial velocity is prescribed and falls off quadratically towards the
# wall, $u_z=u_\mathrm{max}(1-r/R)^2$ with $u_\mathrm{max}=0.01$ m/s, so the steady temperature obeys the
# axisymmetric convection-diffusion balance
#
# $$\rho c_p\,u_z\frac{\partial T}{\partial z}
#   =\frac{1}{r}\frac{\partial}{\partial r}\Big(k\,r\,\frac{\partial T}{\partial r}\Big)
#   +\frac{\partial}{\partial z}\Big(k\,\frac{\partial T}{\partial z}\Big).$$
#
# | boundary | condition |
# |---|---|
# | `inlet` ($z=0$) | 283.15 K in the first section, the outlet profile of the previous section afterwards |
# | `wall` ($r=R$) | heat flux 100 W/m² into the water |
# | `outlet` ($z=1$ m) | no conduction flux (the water carries its heat out) |
# | `axis` ($r=0$) | symmetry |
#
# The water of one section and of the whole pipe comes from the CAD files
# `pseudoperiodic_pipe_heating_section.step` and `pseudoperiodic_pipe_heating_full.step`, written by
# `pseudoperiodic_pipe_heating_geometry.py` with the CAD objects of OneSimulation. The model is their
# meridian plane, solved as a 2D-axisymmetric model: $x$ is the radius, $y$ the axial position.
#
# **Reference.** (i) *First law.* Whatever the velocity profile, the mixed-mean (bulk) temperature
# $\bar T=\int u_zT\,r\,\mathrm dr/\int u_z\,r\,\mathrm dr$ must rise linearly with the heated length,
# $\bar T(z)=T_\mathrm{in}+q\,2\pi R\,z/(\dot mc_p)$ with $\dot m=\rho\,2\pi\int_0^Ru_z\,r\,\mathrm dr$
# (T. L. Bergman et al., *Fundamentals of Heat and Mass Transfer*, 8th ed., Wiley, §8.3, uniform surface
# flux). (ii) *The whole pipe*: the same 6 m solved in one piece on the same cell size is the reference for
# the handover. (iii) The Péclet number of the pipe, $\mathrm{Pe}=\bar u\,2R/\alpha\approx2.4\cdot10^3$ with
# $\alpha=k/(\rho c_p)$, puts the whole pipe inside the thermal entrance region (its length is some
# $0.05\,\mathrm{Pe}\cdot2R\approx24$ m, W. M. Kays, M. E. Crawford, B. Weigand, *Convective Heat and Mass
# Transfer*, 4th ed., McGraw-Hill, ch. 9), which is why the wall temperature keeps climbing to the end.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import TabulatedLaw, ThermalFluid
from onesim.meshing import TriangularMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import (
    FiniteElement,
    GalerkinAdvection,
    Lagrange,
    RevolvedH1SpaceFactory,
)
from onesim.numerics.linear import SparseDirect
from onesim.physics.heat_transfer import (
    ConvectiveHeatTransfer,
    FixedTemperature,
    HeatFlux,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

# ## Geometry and mesh
#
# `load` returns the water as half a solid of revolution with its named faces; `section` with the plane
# $y=0$ returns the meridian plane. Two cell sizes, 16 and 10 mm, with a three times finer band along the
# heated wall, mesh both the single section and the whole pipe.

radius, section, count = 0.1, 1.0, 6
parts = {
    name: load(f"pseudoperiodic_pipe_heating_{name}.step")
    for name in ("section", "full")
}
meridians = {name: part.section((0, 1, 0)) for name, part in parts.items()}
sizes = (0.016, 0.010)
fine = sizes[-1]
meshes = {
    (name, size): TriangularMesher(
        target_size=size, grading=0.2, local_sizes={"wall": size / 3}
    ).generate(meridian)
    for name, meridian in meridians.items()
    for size in sizes
}

fig = plots.figure(1, 2, size=(12, 7.5))
plots.geometry(
    parts["section"],
    selection={
        "inlet": parts["section"].boundaries.inlet,
        "outlet": parts["section"].boundaries.outlet,
        "heated wall": parts["section"].boundaries.wall,
    },
    labels=False,
    camera=plots.Camera(elevation=28, azimuth=-62),
    title="Water of one 1 m section (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[("section", fine)],
    groups=("all",),
    legend=False,
    title=f"Meridian plane of one section: {meshes[('section', fine)].cell_count} triangles",
    ax=fig[1],
)
plots.show()

# ## Model
#
# `ConvectiveHeatTransfer` carries the prescribed velocity field, `RevolvedH1SpaceFactory` turns the
# quadratic Lagrange space of the meridian plane into an axisymmetric one (integration weight $2\pi r$),
# and `GalerkinAdvection` adds the convective term. A positive `HeatFlux` leaves the water, so the heating
# enters with a negative sign. The inlet value `entry` is either a number or a radial profile.

water = ThermalFluid(
    density=999.0,
    dynamic_viscosity=1.2e-3,
    thermal_conductivity=0.59,
    specific_heat_capacity=4180.0,
)
inlet_temperature, peak_speed, wall_flux = 283.15, 0.01, 100.0
velocity = lambda x, y: np.column_stack((0 * x, peak_speed * (1 - x / radius) ** 2))
models = {
    name: ConvectiveHeatTransfer(
        domain=meridian.domain(), material=water, velocity=velocity, heating=0.0
    )
    for name, meridian in meridians.items()
}
numerics = Numerics(
    spatial=FiniteElement(
        element=Lagrange(order=2),
        provider=RevolvedH1SpaceFactory(),
        convection=GalerkinAdvection(),
        quadrature_order=5,
    ),
    linear_solver=SparseDirect(),
)
solve = (
    lambda name, size, entry: Simulation(
        problem=Problem(
            name="Heated water pipe",
            geometry=meridians[name],
            physics=(models[name],),
            boundary_conditions=(
                FixedTemperature(
                    physics=models[name],
                    boundary=meridians[name].boundaries.inlet,
                    value=entry,
                ),
                HeatFlux(
                    physics=models[name],
                    boundary=meridians[name].boundaries.wall,
                    value=-wall_flux,
                ),
                HeatFlux(
                    physics=models[name],
                    boundary=meridians[name].boundaries.outlet
                    | meridians[name].boundaries.axis,
                    value=0.0,
                ),
            ),
        ),
        mesh=meshes[(name, size)],
        numerics=numerics,
    )
    .solve_stationary()
    .field(models[name].temperature)
)

# ## The chain of six sections
#
# The outlet profile of a section is sampled on 101 radii and handed to the next section as a
# `TabulatedLaw` of the radius, which the inlet condition of the next solve reads. For each cell size the
# chain of six solves is followed by one solve of the whole 6 m pipe.

radii = np.linspace(0.0, radius, 101)
outlet_points = np.column_stack((radii, np.full_like(radii, section)))
chain, whole = {}, {}
for size in sizes:
    fields = [solve("section", size, inlet_temperature)]
    for _ in range(count - 1):
        law = TabulatedLaw(
            tuple(radii),
            tuple(np.ravel(fields[-1].evaluate(outlet_points))),
            "K",
            "radius",
        )
        fields.append(solve("section", size, lambda x, y: law.evaluate(radius=x)))
    chain[size] = fields
    whole[size] = solve("full", size, inlet_temperature)

# ## Results
#
# Section by section: the wall temperature at the end of the section against the whole pipe, and the bulk
# temperature against the energy balance. Then both cell sizes with the largest difference along the whole
# wall.

local = np.linspace(0.0, section, 51)
distance = np.concatenate([index * section + local for index in range(count)])
wall_line = lambda positions: np.column_stack(
    (np.full_like(positions, radius), positions)
)
weight = peak_speed * (1 - radii / radius) ** 2 * radii
mass_flow = water.density * 2 * np.pi * np.trapezoid(weight, radii)
rise = (
    wall_flux
    * 2
    * np.pi
    * radius
    * section
    / (mass_flow * water.specific_heat_capacity)
)
bulk = lambda field, position: np.trapezoid(
    weight
    * np.ravel(field.evaluate(np.column_stack((radii, np.full_like(radii, position))))),
    radii,
) / np.trapezoid(weight, radii)
chain_wall = {
    size: np.concatenate(
        [np.ravel(field.evaluate(wall_line(local))) for field in fields]
    )
    for size, fields in chain.items()
}
whole_wall = {
    size: np.ravel(field.evaluate(wall_line(distance))) for size, field in whole.items()
}
print(
    f"mass flow {mass_flow:.5f} kg/s, mean velocity {mass_flow / (water.density * np.pi * radius**2):.6f} m/s, "
    f"Peclet number {mass_flow / (water.density * np.pi * radius**2) * 2 * radius * water.density * water.specific_heat_capacity / water.thermal_conductivity:.0f}, "
    f"bulk temperature rise per section {rise:.4f} K"
)
print(
    "section   wall T at its outlet [K]   whole pipe [K]   difference [K]   bulk T [K]   energy balance [K]   difference [K]"
)
for index in range(count):
    wall_value = float(np.ravel(chain[fine][index].evaluate([[radius, section]]))[0])
    whole_value = float(
        np.ravel(whole[fine].evaluate([[radius, (index + 1) * section]]))[0]
    )
    mean_value, balance = (
        bulk(chain[fine][index], section),
        inlet_temperature + (index + 1) * rise,
    )
    print(
        f"{index + 1:7d} {wall_value:25.4f} {whole_value:16.4f} {wall_value - whole_value:+16.4f} {mean_value:12.4f} {balance:20.4f} {mean_value - balance:+16.4f}"
    )
print(
    "cell size [mm]   triangles per section   triangles, whole pipe   wall T at 6 m, chain [K]   whole pipe [K]   largest difference along the wall [K]   bulk T at 6 m [K]   energy balance [K]"
)
for size in sizes:
    print(
        f"{1e3 * size:14.0f} {meshes[('section', size)].cell_count:22d} {meshes[('full', size)].cell_count:22d} {chain_wall[size][-1]:25.4f} {whole_wall[size][-1]:16.4f} "
        f"{np.max(np.abs(chain_wall[size] - whole_wall[size])):38.4f} {bulk(chain[size][-1], section):18.4f} {inlet_temperature + count * rise:18.4f}"
    )

# ## Figure
#
# The wall temperature along the whole pipe from the chain and from the single solve, the bulk temperature
# against the energy balance, the six radial profiles that are handed over, and the temperature of the
# whole pipe in its meridian plane (the radius is stretched).

stations = local[::10]
positions = np.concatenate([index * section + stations for index in range(count)])
fig = plots.figure(1, 4, size=(24, 5.5))
plots.line(
    x=distance,
    y={"six sections with handover": chain_wall[fine]},
    reference={"whole pipe in one solve": whole_wall[fine]},
    vlines=[index * section for index in range(1, count)],
    xlabel="axial position [m]",
    ylabel="wall temperature [K]",
    title="Temperature of the heated wall",
    legend="lower right",
    ax=fig[0],
)
plots.line(
    x=positions,
    y={
        "six sections with handover": [
            bulk(chain[fine][index], position)
            for index in range(count)
            for position in stations
        ]
    },
    reference={
        "first-law energy balance": inlet_temperature + positions * rise / section
    },
    xlabel="axial position [m]",
    ylabel="bulk temperature [K]",
    title="Mixed-mean temperature",
    legend="upper left",
    ax=fig[1],
)
plots.line(
    x=radii,
    y={
        f"outlet of section {index + 1}": np.ravel(
            chain[fine][index].evaluate(outlet_points)
        )
        for index in range(count)
    },
    xlabel="radius [m]",
    ylabel="temperature [K]",
    title="The profiles that are handed over",
    legend="upper left",
    ax=fig[2],
)
plots.surface(
    whole[fine],
    limits=(283, 295),
    contours=17,
    subdivisions=2,
    aspect="auto",
    xlabel="radius r [m]",
    ylabel="axial position z [m]",
    label="T [K]",
    title="Whole pipe, meridian plane",
    ax=fig[3],
)
plots.show()

# ## Going further
#
# Change `count` in `pseudoperiodic_pipe_heating_geometry.py` and in the notebook and the same section mesh
# serves a pipe of any length - the cost grows with the number of sections, not with the mesh. Replacing the
# prescribed profile by a solved laminar flow (`IncompressibleNavierStokes` with `AxisymmetricFlow` on the
# same meridian) makes the handover carry a velocity profile as well, and a temperature-dependent viscosity
# then couples the two directions of the pipe.
