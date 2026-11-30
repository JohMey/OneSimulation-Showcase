"""OneSimulation example: one unit cell of a cross-flow heat exchanger (3D conjugate heat transfer).
Requires the installed, activated OneSimulation runtime.

Hot and cold water flow through two square channels that cross at right angles in a stainless-steel block,
separated by 0.1 mm of steel. The block and the channels are read from STEP files; the laminar flow in both
channels is solved with Taylor-Hood elements and the heat transport through water and steel with quadratic
elements, driven one way by the flows. The heat given off by the hot stream is checked against the heat taken
up by the cold one, the pressure drop of the channels against the fully developed square-duct value, and a
mesh study shows the convergence of the outlet temperatures.
"""

# # One unit cell of a cross-flow heat exchanger
#
# Compact plate heat exchangers are stacks of thin plates with channels; in the cross-flow arrangement the hot
# and the cold channels run at right angles in neighbouring layers. One crossing is the repeating unit of such a
# stack: a stainless-steel block of 2.4 x 2.4 x 1.6 mm holds a hot channel along $x$ in its upper layer and a cold
# channel along $y$ in its lower layer, both 0.6 mm square, with 0.1 mm of steel between them. Water enters the
# hot channel at 330 K and the cold channel at 300 K with a mean velocity of 0.05 m/s ($Re\approx46$).
#
# The flows obey the steady Navier-Stokes equations; the heat is conducted through the steel and carried by
# the water (conjugate heat transfer with constant properties, so the flow drives the heat one way):
#
# $$\rho(\mathbf u\cdot\nabla)\mathbf u=-\nabla p+\mu\nabla^2\mathbf u,\quad\nabla\cdot\mathbf u=0;\qquad
#   \rho c_p\,\mathbf u\cdot\nabla T=\nabla\cdot(k\nabla T).$$
#
# Water: $\rho=990$ kg/m³, $\mu=0.65$ mPa s, $c_p=4180$ J/(kg K), $k=0.62$ W/(m K); steel: $k=15$ W/(m K).
#
# | face | flow | heat |
# |---|---|---|
# | `hot_inlet` ($x=0$) / `cold_inlet` ($y=0$) | fully developed profile, 0.05 m/s | $T=330$ K / $300$ K |
# | `hot_outlet` ($x=2.4$ mm) / `cold_outlet` ($y=2.4$ mm) | zero traction | no conduction |
# | channel walls | no slip | continuous (conjugate) |
# | `outer` (outer faces of the steel) | — | insulated (the cell repeats) |
#
# The block with both channels comes from the CAD file `crossflow_heat_exchanger_unit_cell.step`, the channels
# that carry the flow mesh from `..._channels.step` and each channel alone, marking a water region of the heat
# mesh, from `..._hot.step` and `..._cold.step`; the script `crossflow_heat_exchanger_unit_cell_geometry.py`
# builds them with the CAD objects of OneSimulation.
#
# **Reference.** (i) *Energy balance:* with insulated outer faces the heat given off by the hot water equals
# the heat taken up by the cold water, each from the bulk (enthalpy-flux weighted) outlet temperature. Both
# streams have the same heat capacity rate $C=\rho c_p\bar u a^2$, so the hot water cools by as much as the cold
# water warms, and the effectiveness is $\varepsilon=\dot Q/\big(C\,(T_{h,in}-T_{c,in})\big)$ (Incropera et al.,
# *Fundamentals of Heat and Mass Transfer*, Sec. 11.4). (ii) *Pressure drop:* in a straight square duct the
# fully developed flow has $f\,Re=56.91$ (R. K. Shah and A. L. London, *Laminar Flow Forced Convection in
# Ducts*, 1978), that is $\Delta p=28.46\,\mu\bar uL/a^2$ over the length $L$ of each channel. (iii) A mesh study
# on three meshes shows how far the outlet temperatures have converged.

from dataclasses import replace

import numpy as np
from onesim.cad.d2 import Plane
from onesim.cad.exchange import load
from onesim.materials import IsotropicSolid, NewtonianFluid
from onesim.meshing import LocalRefinement, TetrahedralMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, GalerkinAdvection, Lagrange, TaylorHood
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.physics.heat_transfer import (
    ConvectiveHeatTransfer,
    FixedTemperature,
    HeatFlux,
)
from onesim.physics.hydrodynamics import (
    FixedVelocity,
    FlowTraction,
    IncompressibleNavierStokes,
    NoSlipWall,
    fully_developed_inflow,
)
from onesim.results.derived import derived_field
from onesim.results.integration import integrate_plane, mean_value
from onesim.results.sampling import field_function
from onesim.simulation import Problem, Simulation, regionwise
from onesim.simulation.initial_conditions import InitialValue
from onesim.visualization import plots, theme

theme.set()

# ## Geometry and mesh
#
# `load` returns the block with its named port faces and its outer faces (`outer`), and the channels with the
# faces of the bodies `hot` and `cold`. The channels get tetrahedral flow meshes; the heat mesh covers the whole block with the two channels
# embedded, so that their walls consist of cell faces. The channels carry the thermal boundary layers, so they are refined to 0.1 and 0.08 mm while the steel around them stays
# 1.8 times coarser; two levels for the mesh
# study (6 and 8 cells across a channel).

mm = 1e-3
cell, channels, hot, cold = (
    load(f"crossflow_heat_exchanger_unit_cell{suffix}.step")
    for suffix in ("", "_channels", "_hot", "_cold")
)
faces, walls = cell.boundaries, channels.boundaries
side, duct = 2.4 * mm, 0.6 * mm
sizes = (0.1, 0.08)
flow_meshes = {
    size: TetrahedralMesher(target_size=size * mm, split_boundary_cells=True).generate(
        channels
    )
    for size in sizes
}
heat_meshes = {
    size: TetrahedralMesher(
        target_size=1.8 * size * mm,
        grading=0.3,
        embedded_regions=(hot, cold),
        refinements=tuple(
            LocalRefinement(region=channel, target_size=size * mm)
            for channel in (hot, cold)
        ),
    ).generate(cell)
    for size in sizes
}

view = plots.Camera(elevation=28, azimuth=-55)
fig = plots.figure(1, 3, size=(20, 6))
plots.geometry(
    cell,
    selection={
        "hot inlet": faces.hot_inlet,
        "hot outlet": faces.hot_outlet,
        "cold inlet": faces.cold_inlet,
        "cold outlet": faces.cold_outlet,
    },
    labels=False,
    camera=view,
    length_unit="mm",
    title="Steel block with its four ports (STEP)",
    ax=fig[0],
)
plots.geometry(
    [hot.named("hot channel"), cold.named("cold channel")],
    camera=view,
    length_unit="mm",
    title="The two crossing channels",
    ax=fig[1],
)
plots.mesh(
    heat_meshes[sizes[-1]],
    groups=("all",),
    legend=False,
    camera=view,
    length_unit="mm",
    title=f"Heat mesh at {sizes[-1]} mm: {heat_meshes[sizes[-1]].cell_count} tetrahedra",
    ax=fig[2],
)
plots.show()

# ## Flow
#
# Both channels are one flow problem: each inlet gets the fully developed profile of its square section
# (`fully_developed_inflow` solves the Poisson problem on the inlet face), each outlet is traction free.

water = NewtonianFluid(density=990.0, dynamic_viscosity=0.65e-3)
speed, hot_in, cold_in = 0.05, 330.0, 300.0
hot_walls = (
    walls["hot.y_min"] | walls["hot.y_max"] | walls["hot.z_min"] | walls["hot.z_max"]
)
cold_walls = (
    walls["cold.x_min"]
    | walls["cold.x_max"]
    | walls["cold.z_min"]
    | walls["cold.z_max"]
)
flow = IncompressibleNavierStokes(domain=channels.volume, material=water)
flow_numerics = Numerics(
    spatial=FiniteElement(element=TaylorHood()),
    initial_guess={flow.velocity: (0.0, 0.0, 0.0)},
    nonlinear_solver=Newton(
        linear_solver=SparseDirect(),
        absolute_tolerance=1e-12,
        relative_tolerance=1e-10,
        maximum_iterations=20,
    ),
)
flows = {}
for size, mesh in flow_meshes.items():
    flows[size] = Simulation(
        problem=Problem(
            name="Two crossing channels",
            geometry=channels,
            physics=(flow,),
            boundary_conditions=(
                FixedVelocity(
                    boundary=walls["hot.x_min"],
                    physics=flow,
                    value=fully_developed_inflow(
                        mesh, walls["hot.x_min"], mean_velocity=speed, no_slip=hot_walls
                    ),
                ),
                FixedVelocity(
                    boundary=walls["cold.y_min"],
                    physics=flow,
                    value=fully_developed_inflow(
                        mesh,
                        walls["cold.y_min"],
                        mean_velocity=speed,
                        no_slip=cold_walls,
                    ),
                ),
                FlowTraction(
                    boundary=walls["hot.x_max"] | walls["cold.y_max"],
                    physics=flow,
                    value=(0.0, 0.0, 0.0),
                ),
                NoSlipWall(boundary=hot_walls | cold_walls, physics=flow),
            ),
            initial_conditions=(InitialValue(flow.velocity, (0.0, 0.0, 0.0)),),
        ),
        mesh=mesh,
        numerics=flow_numerics,
    ).solve_stationary()

# ## Conjugate heat transfer
#
# Water and steel properties are assigned region by region (`regionwise`); the velocity of the flow solution
# enters through `field_function`, and outside the channels it is the velocity of the nearest point of the
# flow mesh, which lies on a no-slip wall: zero. Quadratic elements with Galerkin advection and a direct solver.

properties = {
    "density": (990.0, 7900.0, "kg/m^3"),
    "specific_heat_capacity": (4180.0, 500.0, "J/(kg*K)"),
    "thermal_conductivity": (0.62, 15.0, "W/(m*K)"),
}
material = replace(
    IsotropicSolid(
        density=1.0,
        specific_heat_capacity=1.0,
        thermal_conductivity=1.0,
        youngs_modulus=1.0,
        poisson_ratio=0.3,
        thermal_expansion_coefficient=0.0,
    ),
    **{
        name: regionwise(
            ((hot, in_water), (cold, in_water)), default=in_steel, unit=unit
        )
        for name, (in_water, in_steel, unit) in properties.items()
    },
)
heat_numerics = Numerics(
    spatial=FiniteElement(element=Lagrange(order=2), convection=GalerkinAdvection()),
    linear_solver=SparseDirect(),
)
velocities, temperatures = {}, {}
for size in sizes:
    velocities[size] = flows[size].field(flow.velocity)
    heat = ConvectiveHeatTransfer(
        domain=cell.volume, material=material, velocity=field_function(velocities[size])
    )
    temperatures[size] = (
        Simulation(
            problem=Problem(
                name="Cross-flow unit cell",
                geometry=cell,
                physics=(heat,),
                boundary_conditions=(
                    FixedTemperature(
                        boundary=faces.hot_inlet, physics=heat, value=hot_in
                    ),
                    FixedTemperature(
                        boundary=faces.cold_inlet, physics=heat, value=cold_in
                    ),
                    HeatFlux(
                        boundary=faces.outer | faces.hot_outlet | faces.cold_outlet,
                        physics=heat,
                        value=0.0,
                    ),
                ),
            ),
            mesh=heat_meshes[size],
            numerics=heat_numerics,
        )
        .solve_stationary()
        .field(heat.temperature)
    )

# ## Results
#
# The bulk outlet temperature of each stream is the enthalpy flux $\int u_nT\,\mathrm dA$ over the outlet divided
# by the flow rate (`derived_field` forms $u_nT$, `integrate_plane` integrates both over a cut just inside the
# outlet). From it follow the heat given off and taken up, their balance and the effectiveness; the pressure
# drop of each channel is the difference of the mean pressures on cuts at its two ends.

rho, heat_capacity = properties["density"][0], properties["specific_heat_capacity"][0]
capacity_rate = rho * heat_capacity * speed * duct**2
drop_exact = 56.91 / 2 * water.dynamic_viscosity * speed * side / duct**2
cuts = {
    "hot": (
        Plane(origin=(1e-9, 0.0, 0.0), normal=(1, 0, 0)),
        Plane(origin=(side - 1e-9, 0.0, 0.0), normal=(1, 0, 0)),
        0,
    ),
    "cold": (
        Plane(origin=(0.0, 1e-9, 0.0), normal=(0, 1, 0)),
        Plane(origin=(0.0, side - 1e-9, 0.0), normal=(0, 1, 0)),
        1,
    ),
}
outlet, exchanged, drops = {}, {}, {}
for size in sizes:
    velocity, temperature, pressure = (
        velocities[size],
        temperatures[size],
        flows[size].field(flow.pressure),
    )
    for name, (entry, leave, axis) in cuts.items():
        flow_rate = integrate_plane(velocity, leave, normal_component=True).value
        carried = derived_field(
            velocity,
            lambda u, points: u[:, axis] * np.ravel(temperature.evaluate(points)),
            name="enthalpy_flux",
            unit="K*m/s",
        )
        outlet[size, name] = integrate_plane(carried, leave).value / flow_rate
        exchanged[size, name] = (
            rho
            * heat_capacity
            * flow_rate
            * (outlet[size, name] - (hot_in if name == "hot" else cold_in))
        )
        drops[size, name] = mean_value(pressure, plane=entry) - mean_value(
            pressure, plane=leave
        )
print(
    f"Reynolds number {rho * speed * duct / water.dynamic_viscosity:.1f}, heat capacity rate of each stream {1e3 * capacity_rate:.3f} mW/K, "
    f"largest possible exchange C (T_h,in - T_c,in) = {1e3 * capacity_rate * (hot_in - cold_in):.1f} mW"
)
print(
    "cell size [mm]   flow / heat tetrahedra   hot outlet [K]   cold outlet [K]   given off [mW]   taken up [mW]   imbalance   dp hot [Pa]   dp cold [Pa]"
)
for size in sizes:
    given, taken = -exchanged[size, "hot"], exchanged[size, "cold"]
    print(
        f"{size:14.2f}   {flow_meshes[size].cell_count:6d} / {heat_meshes[size].cell_count:6d}         {outlet[size, 'hot']:11.4f}   {outlet[size, 'cold']:15.4f}   "
        f"{1e3 * given:14.4f}   {1e3 * taken:13.4f}   {(given - taken) / taken:+9.1e}   {drops[size, 'hot']:11.4f}   {drops[size, 'cold']:12.4f}"
    )
finest = sizes[-1]
print(
    f"effectiveness {-exchanged[finest, 'hot'] / (capacity_rate * (hot_in - cold_in)):.4f}; the hot water cools by {hot_in - outlet[finest, 'hot']:.4f} K, "
    f"the cold water warms by {outlet[finest, 'cold'] - cold_in:.4f} K (equal heat capacity rates)"
)
print(
    f"pressure drop of a fully developed square duct, f Re = 56.91: {drop_exact:.4f} Pa; simulation {drops[finest, 'hot']:.4f} Pa (hot), {drops[finest, 'cold']:.4f} Pa (cold)"
)
print(
    f"change of the outlet temperatures between the two finest meshes: hot {outlet[finest, 'hot'] - outlet[sizes[-2], 'hot']:+.4f} K, "
    f"cold {outlet[finest, 'cold'] - outlet[sizes[-2], 'cold']:+.4f} K"
)

# ## Figure
#
# The temperature in the steel layer between the channels ($z=0.8$ mm) and in the cut $x=1.2$ mm through the
# crossing, which shows the hot channel in cross-section above the cold channel along its length; the
# temperature along the centre lines of both channels; and the exchanged heat over the mesh size.

temperature = temperatures[finest]
along = np.linspace(0.0, side, 121)
centre = {
    "hot channel (along x)": np.column_stack(
        (along, np.full_like(along, 1.2 * mm), np.full_like(along, 1.15 * mm))
    ),
    "cold channel (along y)": np.column_stack(
        (np.full_like(along, 1.2 * mm), along, np.full_like(along, 0.45 * mm))
    ),
}
fig = plots.figure(2, 2, size=(16, 12))
plots.section(
    temperature,
    plane=Plane(origin=(0.0, 0.0, 0.8 * mm), normal=(0, 0, 1)),
    component=lambda T, points: np.ravel(T) - 273.15,
    contours=12,
    subdivisions=2,
    length_unit="mm",
    label="T [°C]",
    xlabel="x [mm]",
    ylabel="y [mm]",
    title="Steel layer between the channels, z = 0.8 mm",
    ax=fig[0],
)
plots.section(
    temperature,
    plane=Plane(origin=(1.2 * mm, 0.0, 0.0), normal=(1, 0, 0)),
    component=lambda T, points: np.ravel(T) - 273.15,
    contours=12,
    subdivisions=2,
    length_unit="mm",
    label="T [°C]",
    xlabel="y [mm]",
    ylabel="z [mm]",
    title="Cut x = 1.2 mm through the crossing",
    ax=fig[1],
)
plots.line(
    along / mm,
    {
        name: np.ravel(temperature.evaluate(points)) - 273.15
        for name, points in centre.items()
    },
    xlabel="distance from the inlet [mm]",
    ylabel="T on the centre line [°C]",
    title="Along the channel centre lines",
    legend="center right",
    ax=fig[2],
)
plots.line(
    np.array(sizes),
    {
        "given off by the hot water": [-1e3 * exchanged[size, "hot"] for size in sizes],
        "taken up by the cold water": [1e3 * exchanged[size, "cold"] for size in sizes],
    },
    markers=True,
    xlabel="cell size [mm]",
    ylabel="exchanged heat [mW]",
    title="Mesh study",
    legend="lower right",
    ax=fig[3],
)
plots.show()

# ## Going further
#
# Stack several layers in `crossflow_heat_exchanger_unit_cell_geometry.py`, or make the steel between the
# channels thinner: the exchanged heat grows with the contact area and with the conduction through the steel.
# Turning the cold channel round (counterflow in the same layer pair) and comparing the effectiveness shows why
# cross-flow is used where the piping is simple, not where the effectiveness must be highest.
