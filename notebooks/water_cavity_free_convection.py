"""OneSimulation example: buoyancy-driven flow of water in a differentially heated square cavity (2D).
Requires the installed, activated OneSimulation runtime.

A square cavity filled with water (Prandtl number 6.97) is heated on one side wall and cooled on the other.
The cavity is read from a STEP file and cut to its cross-section; the Navier-Stokes equations with the
Boussinesq buoyancy force and the heat transport are solved together for three Rayleigh numbers up to 10^6.
The heat transfer is compared with the correlation of Berkovsky and Polevikov, and the effect of the Prandtl
number with the benchmark solution of de Vahl Davis for air.
"""

# # Buoyancy-driven flow of water in a heated cavity
#
# Water between two vertical plates at different temperatures circulates: warm water rises along the hot
# plate, cool water sinks along the cold one. With the Boussinesq approximation (density variation only in
# the gravity term) the steady flow obeys
#
# $$\rho(\mathbf u\cdot\nabla)\mathbf u=-\nabla p+\mu\nabla^2\mathbf u-\rho\beta(T-T_0)\mathbf g,
#   \qquad \nabla\cdot\mathbf u=0,\qquad \rho c_p\,\mathbf u\cdot\nabla T=k\nabla^2T .$$
#
# In units of the side $L$, the temperature difference and the thermal diffusivity the parameters are the Prandtl
# number $Pr=\nu/\alpha=6.97$ (water at 20 °C: $\mu=1.002\cdot10^{-3}$ Pa s, $c_p=4182$ J/(kg K), $k=0.598$ W/(m K)) and the Rayleigh number
# $Ra=g\beta(T_h-T_c)L^3/(\nu\alpha)$, with $\beta=2.07\cdot10^{-4}$ 1/K the expansion coefficient at the mean temperature (the density of
# water has a maximum at 4 °C, which this model neglects). The example solves $Ra=10^4$, $10^5$ and $10^6$; for a cavity of 0.1 m and
# a temperature difference of 10 K, $Ra\approx10^8$, so these cases are smaller cavities or smaller temperature differences: the flow
# stays laminar and steady, below the transition that sets in near $Ra\approx10^9$.
#
# The cavity comes from the CAD file `water_cavity_free_convection.step`, written by
# `water_cavity_free_convection_geometry.py` with the CAD objects of OneSimulation; the model lives on its cross-section.
#
# | face | flow | heat |
# |---|---|---|
# | `hot` | no slip | $T=1$ |
# | `cold` | no slip | $T=0$ |
# | `insulated` (top and bottom) | no slip | no flux |
#
# **Reference.** (i) The correlation of V. Berkovsky and V. Polevikov, *Numerical study of problems on high-intensive free convection*,
# in *Heat Transfer and Turbulent Buoyant Convection*, Hemisphere, 1977, as given in A. Bejan, *Convection Heat Transfer*, 4th ed., §5.1:
# $Nu=0.18\big(\tfrac{Pr}{0.2+Pr}Ra\big)^{0.29}$ for a square cavity, accurate to about 10 % in $10^3<Ra\,Pr/(0.2+Pr)<10^{10}$. (ii) The benchmark of
# G. de Vahl Davis, *Int. J. Numer. Methods Fluids* 3, 249-264 (1983), for $Pr=0.71$: the mean Nusselt number rises with $Pr$ at large $Ra$ and
# is close to the air value at small $Ra$. (iii) Heat balance: the heat entering at the hot wall equals the heat leaving at the cold wall.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import ThermalFluid
from onesim.meshing import TriangularMesher
from onesim.numerics import Numerics
from onesim.numerics.coupled_systems import (
    CouplingContinuation,
    MonolithicStationaryCoupling,
    StationaryPartitionedCoupling,
)
from onesim.numerics.fem import FiniteElement, GalerkinAdvection, Lagrange, TaylorHood
from onesim.numerics.field_transfer import FieldInterpolation
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import FixedPoint, Newton
from onesim.physics.heat_transfer import (
    BoussinesqBuoyancy,
    ConvectiveHeatTransfer,
    FixedTemperature,
    HeatFlux,
)
from onesim.physics.hydrodynamics import IncompressibleNavierStokes, NoSlipWall
from onesim.simulation import Problem, Simulation
from onesim.simulation.field_connections import FieldCoupling
from onesim.simulation.field_constraints import MeanValue
from onesim.simulation.initial_conditions import InitialValue
from onesim.visualization import plots, theme

theme.set()

# ## Geometry and mesh
#
# `section` cuts the slab at half thickness; the cross-section keeps the face names. Two meshes
# whose triangles shrink towards the walls, where the thermal and viscous boundary layers sit:
# from 1/8 to 1/33 of the side and from 1/12 to 1/50, and a third one for the thin layers of the two
# high Rayleigh numbers, from 1/20 to 1/125 of the side.

part = load("water_cavity_free_convection.step")
cavity = part.section((0, 0, 1), origin=(0, 0, part.size[2] / 2))
faces = cavity.boundaries
meshes = {
    name: TriangularMesher(
        target_size=core,
        size_field=lambda p, core=core, wall=wall: np.minimum(
            core,
            wall
            + 0.5
            * np.minimum(
                np.minimum(p[:, 0], 1 - p[:, 0]), np.minimum(p[:, 1], 1 - p[:, 1])
            ),
        ),
    ).generate(cavity)
    for name, core, wall in (("coarser", 0.12, 0.03), ("finer", 0.08, 0.02))
}
meshes["layers"] = TriangularMesher(
    target_size=0.05,
    size_field=lambda p: np.minimum(
        0.05,
        0.008
        + 0.3
        * np.minimum(
            np.minimum(p[:, 0], 1 - p[:, 0]), np.minimum(p[:, 1], 1 - p[:, 1])
        ),
    ),
).generate(cavity)
mesh = meshes["finer"]

fig = plots.figure(1, 2, size=(13, 6))
plots.geometry(
    part,
    selection={
        "hot wall": part.boundaries.hot,
        "cold wall": part.boundaries.cold,
        "insulated": part.boundaries.insulated,
    },
    labels=False,
    camera=plots.Camera(elevation=30, azimuth=-110),
    title="Cavity with its heated and cooled walls",
    ax=fig[0],
)
plots.mesh(
    meshes["layers"],
    groups=("all",),
    legend=False,
    title=f"Boundary-layer mesh: {meshes['layers'].cell_count} triangles",
    ax=fig[1],
)
plots.show()

# ## Model
#
# One flow model (Taylor-Hood elements) and one heat model (quadratic elements) on the same mesh.
# Two `FieldCoupling`s close the loop: `BoussinesqBuoyancy` turns the temperature into the body
# force of the flow, and the solved velocity carries the heat. Up to $Ra=10^4$
# `StationaryPartitionedCoupling` alternates the two stationary solvers with under-relaxation until
# both fields stop changing. At high Rayleigh numbers the buoyancy feeds back too strongly for that:
# at $Ra=10^6$ the flow solver alone no longer converges with the temperature of the previous sweep.
# There `MonolithicStationaryCoupling` solves flow and heat together with one Newton method whose
# Jacobian holds both coupling blocks, and `CouplingContinuation` reaches the target through
# smaller Rayleigh numbers ($10^4\to10^5\to10^6$, as factors of the buoyancy).
# In the dimensionless units $\rho=c_p=k=\beta=1$, $\mu=Pr$ and $g=Ra\,Pr$. $Ra=10^3$ and $10^4$ are
# solved on the finer mesh, $Ra=10^4$ also on the coarser one, $Ra=10^5$ and $10^6$ on the
# boundary-layer mesh.

prandtl = 6.97
fluid = ThermalFluid(
    density=1.0,
    dynamic_viscosity=prandtl,
    thermal_conductivity=1.0,
    specific_heat_capacity=1.0,
    thermal_expansion_coefficient=1.0,
)
flow = IncompressibleNavierStokes(domain=cavity.domain(), material=fluid)
heat = ConvectiveHeatTransfer(domain=cavity.domain(), material=fluid, velocity=None)
numerics = {
    flow: Numerics(
        spatial=FiniteElement(element=TaylorHood()),
        initial_guess={flow.velocity: (0.0, 0.0)},
        nonlinear_solver=Newton(
            linear_solver=SparseDirect(),
            absolute_tolerance=1e-10,
            relative_tolerance=1e-9,
        ),
    ),
    heat: Numerics(
        spatial=FiniteElement(
            element=Lagrange(order=2), convection=GalerkinAdvection()
        ),
        linear_solver=SparseDirect(),
    ),
}
results, coarse = {}, {}
continuation = {1e5: (0.1, 0.3, 0.6, 1.0), 1e6: (0.01, 0.03, 0.1, 0.3, 0.6, 1.0)}
for rayleigh, name in (
    (1e4, "coarser"),
    (1e4, "finer"),
    (1e5, "layers"),
    (1e6, "layers"),
):
    problem = Problem(
        name=f"Heated cavity, Ra = {rayleigh:.0e}",
        geometry=cavity,
        physics=(flow, heat),
        boundary_conditions=(
            NoSlipWall(physics=flow, boundary=faces.all),
            FixedTemperature(physics=heat, boundary=faces.hot, value=1.0),
            FixedTemperature(physics=heat, boundary=faces.cold, value=0.0),
            HeatFlux(physics=heat, boundary=faces.insulated, value=0.0),
        ),
        constraints=(MeanValue(flow.pressure, 0.0),),
        initial_conditions=(InitialValue(heat.temperature, lambda x: 1 - x),),
        couplings=(
            FieldCoupling(
                source=heat.temperature,
                target=flow.field("body_force"),
                transfer=BoussinesqBuoyancy(
                    gravity=(0, -rayleigh * prandtl), reference_temperature=0.5
                ),
            ),
            FieldCoupling(
                source=flow.velocity,
                target=heat.advecting_velocity,
                transfer=FieldInterpolation(),
            ),
        ),
    )
    (coarse if name == "coarser" else results)[rayleigh] = Simulation(
        problem=problem,
        mesh={flow: meshes[name], heat: meshes[name]},
        numerics=numerics,
        coupling_solver=(
            MonolithicStationaryCoupling(
                stationary_systems=(flow, heat),
                continuation=CouplingContinuation(factors=continuation[rayleigh]),
                nonlinear_solver=Newton(
                    linear_solver=SparseDirect(),
                    relative_tolerance=1e-8,
                    absolute_tolerance=1e-10,
                ),
            )
            if rayleigh in continuation
            else StationaryPartitionedCoupling(
                stationary_systems=(flow, heat),
                iteration=FixedPoint(
                    relative_tolerance=1e-6,
                    absolute_tolerance=1e-9,
                    maximum_iterations=150,
                    relaxation=0.7,
                ),
            )
        ),
    ).solve_stationary()

# ## Results
#
# The mean Nusselt number is the heat flowing in through the hot wall; the heat out through the cold wall must equal it.
# The velocity maxima are read on the centre lines.

line = np.linspace(0.0, 1.0, 2001)
air = {1e4: 2.243, 1e5: 4.519, 1e6: 8.800}
nusselt = {
    rayleigh: -result.field(heat.temperature).boundary_flux(faces.hot)
    for rayleigh, result in results.items()
}
print(
    f"{'Ra':>8s} {'Nu (water)':>11s} {'heat out':>9s} {'Berkovsky-Polevikov':>20s} {'deviation':>10s} {'Nu air (de Vahl Davis)':>23s} {'max u':>8s} {'max v':>9s}"
)
for rayleigh, result in results.items():
    velocity = result.field(flow.velocity)
    u = velocity.evaluate(np.column_stack((np.full_like(line, 0.5), line)))[:, 0].max()
    v = velocity.evaluate(np.column_stack((line, np.full_like(line, 0.5))))[:, 1].max()
    correlation = 0.18 * (prandtl / (0.2 + prandtl) * rayleigh) ** 0.29
    print(
        f"{rayleigh:8.0e} {nusselt[rayleigh]:11.4f} {result.field(heat.temperature).boundary_flux(faces.cold):9.4f} {correlation:20.4f} {100 * (nusselt[rayleigh] / correlation - 1):+9.1f}% {air[rayleigh]:23.3f} {u:8.2f} {v:9.2f}"
    )
coarse_nusselt = -coarse[1e4].field(heat.temperature).boundary_flux(faces.hot)
print(
    f"mesh study, Ra = 1e4: Nusselt number {coarse_nusselt:.4f} on the coarser mesh ({meshes['coarser'].cell_count} triangles), {nusselt[1e4]:.4f} on the finer mesh ({mesh.cell_count} triangles)"
)

# ## Figure
#
# Temperature with isotherms and streamlines for the three Rayleigh numbers: with growing $Ra$ the isotherms turn from vertical to horizontal in a
# stratified core and the circulation moves into thin layers along the side walls. Right: the Nusselt number against $Ra$ with the correlation and the air values.

grid = np.linspace(0.0, 1.0, 61)
points = np.array([[a, b] for a in grid for b in grid])
fig = plots.figure(2, 3, size=(17, 11))
for column, (rayleigh, result) in enumerate(results.items()):
    plots.surface(
        result.field(heat.temperature),
        limits=(0.0, 1.0),
        contours=10,
        subdivisions=2,
        label="T",
        xlabel="x / L",
        ylabel="y / L",
        title=f"Temperature, Ra = {rayleigh:.0e}",
        ax=fig[column],
    )
    flow_samples = (
        result.field(flow.velocity).evaluate(points).reshape(len(grid), len(grid), 2)
    )
    plots.streamlines(
        grid,
        grid,
        flow_samples[..., 0],
        flow_samples[..., 1],
        density=1.3,
        label="speed [alpha / L]",
        xlabel="x / L",
        ylabel="y / L",
        title=f"Streamlines, Ra = {rayleigh:.0e}",
        ax=fig[3 + column],
    )
plots.show()

ra = np.logspace(4, 6, 21)
fig = plots.figure(1, 1, size=(8, 6))
plots.line(
    ra,
    {"correlation, Pr = 6.97": 0.18 * (prandtl / (0.2 + prandtl) * ra) ** 0.29},
    points={
        "OneSimulation, water": (list(nusselt), list(nusselt.values())),
        "de Vahl Davis, air": (list(air), list(air.values())),
    },
    scale="loglog",
    xlabel="Rayleigh number",
    ylabel="mean Nusselt number",
    title="Heat transfer through the cavity",
    legend="upper left",
    ax=fig[0],
)
plots.show()

# ## Going further
#
# Raise $Ra$ in steps with the continuation until the steady branch ends near the transition, replace the constant expansion coefficient by the density
# law of water, or tilt the gravity vector in `BoussinesqBuoyancy`.
