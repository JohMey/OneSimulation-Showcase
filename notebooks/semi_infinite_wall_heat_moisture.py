"""OneSimulation example: coupled heat and moisture transport in a semi-infinite wall (1D).
Requires the installed, activated OneSimulation runtime.

A 20 m deep wall of a hygroscopic material starts at 20 C and 50 % relative humidity; then its
surface is held at 30 C and 95 %. Heat conduction, capillary liquid transport and vapour diffusion
with its latent heat run into each other, and all transport coefficients depend on the local
moisture. OneSimulation solves the conservative finite-volume balance of water and enthalpy on a
graded line with second-order BDF steps and compares the temperature and moisture profiles after 7,
30 and 365 days with the acceptance bands of the European benchmark of EN 15026.
"""

# # Heat and moisture transport in a semi-infinite wall
#
# A porous building material stores water in its pores in equilibrium with the relative humidity
# $\varphi$ of the pore air, described by the moisture storage function $w(\varphi)$. Water moves as
# capillary liquid and as vapour; the vapour carries its latent heat, so the heat and the moisture
# balance are coupled in both directions. With the moisture content $w$ (kg/m³) and the sensible
# enthalpy density $H$ (J/m³) as the conserved states,
#
# $$\frac{\partial w}{\partial t}+\nabla\cdot(\mathbf g_l+\mathbf g_v)=0,\qquad
#   \frac{\partial H}{\partial t}+\nabla\cdot\mathbf q=0,$$
#
# $$\mathbf g_l=-D_w\frac{\mathrm dw}{\mathrm d\varphi}\nabla\varphi,\qquad
#   \mathbf g_v=-\delta_p\nabla(\varphi\,p_\mathrm{sat}(T)),\qquad
#   \mathbf q=-\lambda\nabla T+L_v\mathbf g_v+c_w(T-T_0)(\mathbf g_l+\mathbf g_v),$$
#
# and $H=(C_\mathrm{dry}+c_ww)(T-T_0)$ with $T_0=273.15$ K, $c_w=4180$ J/(kg·K) and
# $L_v=2.5$ MJ/kg. `HygrothermalTransport` states this pair of balances; the temperature and the
# relative humidity follow from the two states through the material.
#
# **Material** (the benchmark material of the standard, with the suction
# $\psi=-\rho_wR_vT_\mathrm{ref}\ln\varphi$, $\rho_wR_vT_\mathrm{ref}=1.354\cdot10^{8}$ Pa):
#
# | quantity | value |
# |---|---|
# | moisture storage function | $w=146\,\big(1+(8\cdot10^{-8}\psi)^{1.6}\big)^{-0.375}$ kg/m³ |
# | dry heat capacity | $2145.88\cdot850$ J/(m³·K) |
# | thermal conductivity | $\lambda=1.5+0.0158\,w$ W/(m·K) |
# | liquid conduction coefficient | $K_w=\exp\!\big(\sum_{k=0}^{5}a_k(w-73)^k\big)$ s with $a=(-39.2619,\,0.0704,\,-1.742\cdot10^{-4},\,-2.7953\cdot10^{-6},\,-1.1566\cdot10^{-7},\,2.5969\cdot10^{-9})$, so that $D_w=K_w\rho_wR_vT_\mathrm{ref}/(\varphi\,\mathrm dw/\mathrm d\varphi)$ |
# | vapour permeability | $\delta_p=\dfrac{M_w}{RT_\mathrm{ref}}\dfrac{2.61\cdot10^{-5}}{200}\dfrac{1-w/146}{0.503(1-w/146)^2+0.497}$ s |
#
# | boundary | condition |
# |---|---|
# | surface $x=0$ | temperature 20 C → 30 C, relative humidity 50 % → 95 % |
# | far side $x=20$ m | no heat and no water flux (the natural condition) |
# | initial state | 20 C, 50 % relative humidity ($w=42.9$ kg/m³) |
#
# The surface step is smoothed over 1000 s with the twice differentiable transition
# $s^3(10-15s+6s^2)$, which is far shorter than the first reported time of 7 days. The wall is 20 m
# deep so that nothing reaches the far side within a year: it is the semi-infinite half space.
#
# **Reference.** EN 15026:2007, *Hygrothermal performance of building components and building
# elements - Assessment of moisture transfer by numerical simulation*, Annex A. The standard
# prescribes this case as its benchmark and publishes acceptance bands instead of single values:
# temperature at 0.5 to 5 m and moisture content at 0.01 to 0.1 m after 7, 30 and 365 days. The
# material functions above are the ones the standard fixes for the test; see also H. M. Künzel
# (1995), *Simultaneous Heat and Moisture Transport in Building Components*, Fraunhofer IRB, for the
# transport model behind them. The second, finer grid gives an independent grid-convergence check.

import numpy as np
from onesim.cad.d1 import Line
from onesim.meshing import Geometric, NonuniformLineMesher
from onesim.numerics import Numerics
from onesim.numerics.discretization import CellAverageProjection
from onesim.numerics.fvm import FiniteVolume
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.numerics.time import BDF, AdaptiveTimeStep
from onesim.physics.heat_transfer import FixedTemperature
from onesim.physics.hydrodynamics import (
    FixedRelativeHumidity,
    HygrothermalMaterial,
    HygrothermalTransport,
    SorptionIsotherm,
)
from onesim.simulation import ExecutionOptions, Problem, Simulation, TimeFunction
from onesim.simulation.initial_conditions import InitialValue
from onesim.visualization import plots, theme

theme.set()

# ## Material and model
#
# The moisture storage function, its derivative $\mathrm dw/\mathrm d\varphi$ and its inverse
# $\varphi(w)$ are given in closed form, so `SorptionIsotherm` needs no numerical inversion. The
# three transport coefficients are plain functions of the relative humidity; `HygrothermalMaterial`
# takes them as they are.

saturated, suction, day = 146.0, 8e-8 * 1000.0 * 462.0 * 293.15, 86400.0
scaled = lambda phi: -suction * np.log(phi)
content = lambda phi: saturated * (1.0 + scaled(phi) ** 1.6) ** -0.375
capacity = (
    lambda phi: saturated
    * 0.6
    * suction
    * scaled(phi) ** 0.6
    / (phi * (1.0 + scaled(phi) ** 1.6) ** 1.375)
)
humidity = lambda w: np.exp(
    -(((saturated / w) ** (8 / 3) - 1.0) ** (1 / 1.6)) / suction
)
conductivity = lambda phi: 1.5 + 15.8e-3 * content(phi)
diffusivity = (
    lambda phi: np.exp(
        np.polynomial.polynomial.polyval(
            content(phi) - 73.0,
            (-39.2619, 0.0704, -1.7420e-4, -2.7953e-6, -1.1566e-7, 2.5969e-9),
        )
    )
    * suction
    / (8e-8 * phi * capacity(phi))
)
vapour = (
    lambda phi: 0.01801528
    / (8.314462618 * 293.15)
    * 26.1e-6
    / 200.0
    * (1.0 - content(phi) / saturated)
    / (0.503 * (1.0 - content(phi) / saturated) ** 2 + 0.497)
)

material = HygrothermalMaterial(
    sorption_isotherm=SorptionIsotherm(
        function=content, derivative=capacity, inverse=humidity
    ),
    dry_heat_capacity=2145.88 * 850.0,
    thermal_conductivity=conductivity,
    moisture_diffusivity=diffusivity,
    vapour_permeability=vapour,
)
wall = Line(start=(0.0, 0.0, 0.0), end=(20.0, 0.0, 0.0))
model = HygrothermalTransport(
    domain=wall.line, material=material, water_heat_capacity=4180.0, latent_heat=2.5e6
)
ramp = TimeFunction(
    lambda t: (np.clip(t / 1000.0, 0.0, 1.0) ** 3)
    * (
        10.0
        - 15.0 * np.clip(t / 1000.0, 0.0, 1.0)
        + 6.0 * np.clip(t / 1000.0, 0.0, 1.0) ** 2
    ),
    "surface step smoothed over 1000 s",
)
start_content = float(content(0.5))
problem = Problem(
    name="Semi-infinite wall",
    geometry=wall,
    physics=(model,),
    initial_conditions=(
        InitialValue(model.moisture_content, start_content),
        InitialValue(
            model.enthalpy_density, float(material.enthalpy(293.15, start_content))
        ),
    ),
    boundary_conditions=(
        FixedTemperature(
            physics=model, boundary=wall.boundaries.start, value=293.15 + 10.0 * ramp
        ),
        FixedRelativeHumidity(
            physics=model, boundary=wall.boundaries.start, value=0.5 + 0.45 * ramp
        ),
    ),
)

# ## Mesh and time stepping
#
# Two geometrically graded lines resolve the surface, where the wetting front stays within a few
# centimetres for a year: 120 cells growing by 6.5 % and 180 cells growing by 3.9 %. Finite volumes
# with cell averages of the initial state, second-order BDF steps with an error-controlled step from
# 1 s to two days, and Newton's method with a coloured finite-difference Jacobian on the two
# strongly nonlinear states, scaled by their typical magnitudes. Each reported time is the end of
# its own run, so the profiles are the accepted states at exactly 7, 30 and 365 days.

direct = SparseDirect()
numerics = Numerics(
    spatial=FiniteVolume(initialization=CellAverageProjection()),
    time_integrator=BDF(order=2),
    linear_solver=direct,
    nonlinear_solver=Newton(
        linear_solver=direct,
        jacobian="colored_finite_difference",
        absolute_tolerance=1e-7,
        relative_tolerance=5e-9,
        maximum_iterations=30,
    ),
    field_scales={model.moisture_content: 100.0, model.enthalpy_density: 1e8},
)
faces = {
    120: np.asarray(Geometric(120, growth=1.065).nodes(0.0, 20.0)),
    180: np.asarray(Geometric(180, growth=1.039).nodes(0.0, 20.0)),
}
meshes = {
    cells: NonuniformLineMesher(arclength_faces=tuple(nodes)).generate(wall)
    for cells, nodes in faces.items()
}
runs = {
    (cells, days): Simulation(
        problem=problem, mesh=meshes[cells], numerics=numerics
    ).run(
        start_time=0.0,
        end_time=days * day,
        execution_options=ExecutionOptions(max_steps=None),
        time_step=AdaptiveTimeStep(
            initial=1.0,
            minimum=1e-3,
            maximum=2.0 * day,
            relative_tolerance=1e-5,
            absolute_tolerance=1e-8,
        ),
    )
    for cells in faces
    for days in (7, 30, 365)
}
print(
    f"initial moisture content w(50 %) = {start_content:.3f} kg/m³, surface equilibrium w(95 %) = {float(content(0.95)):.3f} kg/m³"
)
print(
    f"{'cells':>6s} {'first cell [mm]':>16s} {'accepted steps after 7 d':>25s} {'30 d':>8s} {'365 d':>8s}"
)
for cells, nodes in faces.items():
    print(
        f"{cells:6d} {1e3 * nodes[1]:16.3f} "
        + " ".join(f"{len(runs[(cells, days)].times):>8d}" for days in (7, 30, 365))
    )

# ## Comparison with the acceptance bands of the standard
#
# The published bands and the computed values at the same positions, taken from the finer grid, with
# the margin to the nearer limit; a negative margin would leave the band. The last column is the
# difference between the two grids at the same positions.

positions = {
    "temperature": np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]),
    "moisture": {
        7: np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08]),
        30: np.array([0.01, 0.02, 0.03, 0.04]),
        365: np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]),
    },
}
bands = {
    "temperature": {
        7: np.array(
            [
                [26.4, 26.9],
                [23.6, 24.1],
                [21.7, 22.2],
                [20.6, 21.1],
                [20.0, 20.5],
                [19.8, 20.4],
                [19.8, 20.3],
                [19.8, 20.3],
            ]
        ),
        30: np.array(
            [
                [28.1, 28.6],
                [26.5, 27.0],
                [25.0, 25.5],
                [23.7, 24.3],
                [22.7, 23.2],
                [21.8, 22.3],
                [20.7, 21.2],
                [20.1, 20.6],
            ]
        ),
        365: np.array(
            [
                [29.2, 29.8],
                [28.8, 29.3],
                [28.3, 28.8],
                [27.8, 28.4],
                [27.4, 27.9],
                [26.9, 27.4],
                [26.0, 26.6],
                [25.2, 25.7],
            ]
        ),
    },
    "moisture": {
        7: np.array(
            [
                [50.2, 54.5],
                [41.3, 45.6],
                [40.8, 43.6],
                [40.8, 45.1],
                [40.9, 45.2],
                [40.8, 45.1],
                [40.8, 45.1],
            ]
        ),
        30: np.array([[81.0, 85.3], [51.1, 55.3], [45.1, 47.9], [41.5, 45.7]]),
        365: np.array(
            [
                [117.54, 121.8],
                [104.4, 108.7],
                [88.7, 93.0],
                [75.6, 77.9],
                [62.8, 67.1],
                [55.7, 60.0],
                [47.9, 52.2],
                [44.1, 48.4],
            ]
        ),
    },
}
centres = {
    cells: np.asarray(
        runs[(cells, 7)].field(model.moisture_content).space.dof_coordinates
    )[:, 0]
    for cells in faces
}
profiles = {
    (cells, quantity, days): np.asarray(result.field(reference).values).ravel() + offset
    for (cells, days), result in runs.items()
    for quantity, reference, offset in (
        ("temperature", model.temperature, -273.15),
        ("moisture", model.moisture_content, 0.0),
        ("humidity", model.relative_humidity, 0.0),
    )
}
print(
    f"{'quantity [C, kg/m³]':>20s} {'days':>5s} {'x [m]':>7s} {'lower':>9s} {'upper':>9s} {'computed':>10s} {'margin':>9s} {'grid difference':>16s}"
)
for quantity in ("temperature", "moisture"):
    for days in (7, 30, 365):
        at = (
            positions[quantity]
            if quantity == "temperature"
            else positions[quantity][days]
        )
        fine = np.interp(at, centres[180], profiles[(180, quantity, days)])
        coarse = np.interp(at, centres[120], profiles[(120, quantity, days)])
        for k, x in enumerate(at):
            lower, upper = bands[quantity][days][k]
            print(
                f"{quantity:>20s} {days:5d} {x:7.2f} {lower:9.2f} {upper:9.2f} {fine[k]:10.3f} "
                f"{min(fine[k] - lower, upper - fine[k]):+9.3f} {fine[k] - coarse[k]:+16.4f}"
            )
for quantity in ("temperature", "moisture"):
    margins = [
        min(
            np.min(
                np.interp(at, centres[180], profiles[(180, quantity, days)])
                - bands[quantity][days][:, 0]
            ),
            np.min(
                bands[quantity][days][:, 1]
                - np.interp(at, centres[180], profiles[(180, quantity, days)])
            ),
        )
        for days in (7, 30, 365)
        for at in (
            (
                positions[quantity]
                if quantity == "temperature"
                else positions[quantity][days]
            ),
        )
    ]
    differences = [
        np.max(
            np.abs(
                np.interp(at, centres[180], profiles[(180, quantity, days)])
                - np.interp(at, centres[120], profiles[(120, quantity, days)])
            )
        )
        for days in (7, 30, 365)
        for at in (
            (
                positions[quantity]
                if quantity == "temperature"
                else positions[quantity][days]
            ),
        )
    ]
    print(
        f"{quantity}: smallest margin to a band limit {min(margins):+.3f}, largest difference between the two grids {max(differences):.4f} "
        f"({len(bands[quantity][7]) + len(bands[quantity][30]) + len(bands[quantity][365])} published band positions)"
    )

# ## Figure
#
# Left: the temperature profiles over the first five metres with the acceptance bands of the
# standard (shaded) at the eight published positions. Middle: the moisture content in the first
# decimetre, where the wetting front stays, with the band after a year and the published limits
# after 7 and 30 days as markers. Right: the relative humidity in the pores, which carries the
# strong nonlinearity of the problem, over the same depth.

depth = centres[180]
labels = {7: "7 d", 30: "30 d", 365: "365 d"}
fig = plots.figure(1, 3, size=(19, 5.5))
plots.line(
    positions["temperature"],
    y={
        labels[days]: (depth, profiles[(180, "temperature", days)])
        for days in (7, 30, 365)
    },
    band={
        labels[days]: (
            bands["temperature"][days][:, 0],
            bands["temperature"][days][:, 1],
        )
        for days in (7, 30, 365)
    },
    xlimits=(0.0, 5.2),
    xlabel="depth x [m]",
    ylabel="temperature [C]",
    title="Temperature and the bands of the standard",
    legend="upper right",
    ax=fig[0],
)
plots.line(
    positions["moisture"][365],
    y={
        labels[days]: (depth, profiles[(180, "moisture", days)])
        for days in (7, 30, 365)
    },
    band={labels[365]: (bands["moisture"][365][:, 0], bands["moisture"][365][:, 1])},
    points={
        labels[days]: (
            np.r_[positions["moisture"][days], positions["moisture"][days]],
            np.r_[bands["moisture"][days][:, 0], bands["moisture"][days][:, 1]],
        )
        for days in (7, 30)
    },
    xlimits=(0.0, 0.105),
    xlabel="depth x [m]",
    ylabel="moisture content w [kg/m³]",
    title="Moisture content and its bands",
    legend="upper right",
    ax=fig[1],
)
plots.line(
    y={
        labels[days]: (depth, 100.0 * profiles[(180, "humidity", days)])
        for days in (7, 30, 365)
    },
    xlimits=(0.0, 0.105),
    xlabel="depth x [m]",
    ylabel="relative humidity [%]",
    title="Relative humidity in the pores",
    legend="lower left",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# `HygrothermalLayer` stacks several materials along the line, so a rendered and insulated wall
# follows from the same declaration; interfaces then carry perfect capillary and thermal contact.
# The same model runs on a planar or revolved section and in three dimensions, for a corner or a
# window reveal, and `VapourSurfaceTransfer` replaces the prescribed surface state by the exchange
# with the outdoor climate.
