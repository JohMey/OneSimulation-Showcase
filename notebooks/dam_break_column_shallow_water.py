"""OneSimulation example: dam break on a square column with the shallow-water equations (2D).
Requires the installed, activated OneSimulation runtime.

A 0.30 m deep body of water is released by a gate in a tank and the bore strikes a square column.
The plan of the tank is read from a STEP file and the 2D shallow-water equations are solved with
the library's planar free-surface model on three triangle grids.

Before the impact the depth field is compared with Stoker's exact dam-break solution, the peak
force on the column with the closed-form bore reflection, and the water volume with its initial
value.
"""

# # Dam break on a column (2D shallow-water equations)
#
# A tank 1.60 m long and 0.61 m wide holds a 0.40 m long, 0.30 m deep body of water behind a
# gate; the rest of the floor is covered by a 0.01 m layer. A column with a 0.12 m square base
# stands 0.50 m downstream of the gate and 0.24 m from one side wall. At $t=0$ the gate is
# removed: a bore runs down the tank, strikes the column, wraps around it, is reflected by the
# far wall and returns. The arrangement follows the dam-break experiment reported by
# M. S. Raad and R. Bidoae, *J. Comput. Phys.* 203, 668-699 (2005).
#
# Where the water is shallow compared with the length of its waves, the pressure is hydrostatic
# and the velocity nearly uniform over the depth. Mass and momentum balances over the water
# column give the 2D shallow-water (Saint-Venant) equations for the depth $h$ and the discharge
# $\mathbf q=h\mathbf u$ over a flat, frictionless floor,
#
# $$\partial_t h+\nabla\cdot\mathbf q=0,\qquad
#   \partial_t\mathbf q+\nabla\cdot\Bigl(\mathbf q\otimes\mathbf u+\tfrac12 g h^2\mathbf I\Bigr)=0 .$$
#
# The pressure is hydrostatic, so the load on a wall is the depth-integrated momentum flux along
# it, $\rho\oint(\tfrac12 g h^2)\,\mathbf n\,\mathrm ds$ in still water. `PlanarShallowWater`
# reports that load for any named boundary through `wall_force`, so the force on the column is a
# result of the model rather than a post-processing formula.
#
# | boundary | condition |
# |---|---|
# | `walls` (the four tank walls) | reflecting, $\mathbf q\cdot\mathbf n=0$ |
# | `column` (the four column faces) | reflecting, $\mathbf q\cdot\mathbf n=0$ |
#
# | initial condition | value |
# |---|---|
# | $x<0.40$ m (reservoir) | $h=0.30$ m, $\mathbf q=0$ |
# | $x>0.40$ m (tank floor) | $h=0.01$ m, $\mathbf q=0$ |
#
# ## Reference
#
# **(i) Stoker's exact dam-break solution.** Until the bore reaches the column the flow is
# exactly one-dimensional: a rarefaction runs back into the reservoir, a uniform middle state
# $(h_m,u_m)$ follows and a bore of speed $S$ advances into the thin layer
# (J. J. Stoker, *Water Waves*, Interscience 1957, ch. 10). The depth field over the whole tank
# is compared with it at $t=0.20$ s on three grids.
#
# **(ii) Closed-form impact force.** At the instant the straight bore meets the flat front face
# it is reflected, the depth there jumps to the exact reflected depth $h_r$ of the wall Riemann
# problem while the back face still sees the 0.01 m layer, and the net load is
# $\rho g\,b\,(h_r^2-h_0^2)/2$. Lateral relief from the column edges lowers it immediately
# afterwards, so a finite grid, on which the bore is spread over a few cells, approaches this
# value from below.
#
# **(iii) Mass conservation.** The scheme is conservative, so the water volume must stay at its
# initial value to round-off.
#
# **Method.** Cell-centred finite volumes on triangles with the HLL Riemann flux
# (E. F. Toro, *Shock-Capturing Methods for Free-Surface Shallow Flows*, Wiley 2001), a limited
# MUSCL reconstruction, the well-balanced hydrostatic reconstruction of E. Audusse, F. Bouchut,
# M.-O. Bristeau, R. Klein and B. Perthame, *SIAM J. Sci. Comput.* 25, 2050-2065 (2004), a
# positivity limiter for the nearly dry layer and an explicit Euler step whose size the model
# limits by the local wave speed. A run without the reconstruction on the middle grid shows what
# the limited reconstruction gains.

import numpy as np
from onesim.cad.exchange import load
from onesim.meshing import TriangularMesher
from onesim.numerics import Numerics
from onesim.numerics.fluxes import HLL
from onesim.numerics.fvm import MUSCL, FiniteVolume
from onesim.numerics.time import ForwardEuler, TimeStepLimits
from onesim.physics.hydrodynamics import PlanarShallowWater
from onesim.simulation import Problem, ReflectingWall, Simulation
from onesim.simulation.initial_conditions import InitialValue
from onesim.visualization import plots, theme
from scipy.optimize import brentq

theme.set()

# ## Parameters and the exact reference states
#
# The middle depth $h_m$ of the wet-bed dam break joins the rarefaction from the reservoir to the
# bore, $2(c_0-\sqrt{gh_m})=(h_m-h_0)\sqrt{g(h_m+h_0)/(2h_mh_0)}$ with $c_0=\sqrt{gh_1}$, and the
# bore moves at $S=h_mu_m/(h_m-h_0)$. The reflected depth at the front face is the root of
# $(h_r-h_m)\sqrt{g(h_r+h_m)/(2h_rh_m)}=u_m$.

g, rho = 9.81, 1000.0
gate, h_reservoir, h_layer = 0.40, 0.30, 0.01
side, x_column, y_column = 0.12, 0.90, 0.24
tank_length, tank_width = 1.60, 0.61
end_time, output_step = 1.5, 0.005
grids = (0.030, 0.020, 0.0133)
snapshots = (0.22, 0.45, 1.00)

celerity = np.sqrt(g * h_reservoir)
h_middle = brentq(
    lambda h: 2 * (celerity - np.sqrt(g * h))
    - (h - h_layer) * np.sqrt(0.5 * g * (h + h_layer) / (h * h_layer)),
    h_layer,
    h_reservoir,
)
u_middle = 2 * (celerity - np.sqrt(g * h_middle))
bore_speed = h_middle * u_middle / (h_middle - h_layer)
arrival = (x_column - gate) / bore_speed
h_reflected = brentq(
    lambda h: (h - h_middle) * np.sqrt(0.5 * g * (h + h_middle) / (h * h_middle))
    - u_middle,
    h_middle,
    2.0,
)
impact_force = rho * g * side * (h_reflected**2 - h_layer**2) / 2
stoker = lambda x, t: np.select(
    [
        (x - gate) / t < -celerity,
        (x - gate) / t < u_middle - np.sqrt(g * h_middle),
        (x - gate) / t < bore_speed,
    ],
    [h_reservoir, (2 * celerity - (x - gate) / t) ** 2 / (9 * g), h_middle],
    h_layer,
)
print(
    f"Stoker middle state: h_m = {h_middle:.5f} m, u_m = {u_middle:.5f} m/s, bore speed S = {bore_speed:.5f} m/s"
)
print(
    f"the bore reaches the column at t = {arrival:.4f} s; reflected depth h_r = {h_reflected:.5f} m"
)
print(f"closed-form net load on the column at that instant: {impact_force:.3f} N")

# ## Geometry and mesh
#
# The STEP file holds the water body of the tank as a slab with the column cut through it;
# `section` takes its plan at half thickness, so the four column faces are exact boundaries of
# the computational region. The plan is meshed with triangles of 30, 20 and 13.3 mm.

part = load("dam_break_column_shallow_water.step")
tank = part.section((0, 0, 1), origin=(0, 0, 0.2))
faces = tank.boundaries
meshes = {size: TriangularMesher(target_size=size).generate(tank) for size in grids}

fig = plots.figure(1, 2, size=(16, 5))
plots.geometry(
    part,
    selection={"column": part.boundaries.column, "tank walls": part.boundaries.walls},
    labels=False,
    camera=plots.Camera(elevation=50, azimuth=-70),
    title="Water body of the tank (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[grids[1]],
    groups=("all",),
    legend=False,
    title=f"Plan of the tank: {meshes[grids[1]].cell_count} triangles",
    ax=fig[1],
)
plots.show()

# ## Model
#
# One problem, four runs: the limited MUSCL scheme on the three grids and a first-order run on
# the middle grid, which is stopped after the first impact. The depth and the two momentum
# components are the unknowns; the walls of the tank and the column reflect.

water = PlanarShallowWater(
    domain=tank.domain(), gravity=g, density=rho, bed_elevation=0.0
)
problem = Problem(
    name="Dam break on a column",
    geometry=tank,
    physics=(water,),
    initial_conditions=(
        InitialValue(water.depth, lambda x: np.where(x < gate, h_reservoir, h_layer)),
        InitialValue(water.momentum_x, 0.0),
        InitialValue(water.momentum_y, 0.0),
    ),
    boundary_conditions=(
        ReflectingWall(physics=water, boundary=faces.walls | faces.column),
    ),
)
cases = (
    ("MUSCL", grids[0], end_time),
    ("MUSCL", grids[1], end_time),
    ("MUSCL", grids[2], end_time),
    ("first order", grids[1], 0.6),
)
results = {
    (scheme, size): Simulation(
        problem=problem,
        mesh=meshes[size],
        numerics=Numerics(
            spatial=FiniteVolume(
                convection=HLL(),
                reconstruction=MUSCL() if scheme == "MUSCL" else None,
                face_quadrature_order=2,
                cell_quadrature_order=2,
            ),
            time_integrator=ForwardEuler(),
            step_limits=TimeStepLimits(stability_safety_factor=0.8),
        ),
    ).run(start_time=0.0, end_time=until, time_step=output_step)
    for scheme, size, until in cases
}
depths = {key: result.field(water.depth) for key, result in results.items()}
loads = {
    key: np.array(
        [water.wall_force(result, faces.column, time=t)[0] for t in result.times]
    )
    for key, result in results.items()
}

# ## Comparison with the reference
#
# **Depth at $t=0.20$ s.** The bore stands at $x=0.40+S\,t$, well upstream of the column, so the
# flow is still exactly one-dimensional and Stoker's solution holds over the whole tank. The
# error is the mean absolute depth error over a grid of sample points that covers the tank
# outside the column, keeping one coarse cell away from every wall and from the column. It contains the rarefaction (smooth) and the bore (a discontinuity, at best
# first order in this norm), so an observed order near one is expected.

sample = np.array(
    [
        (a, b)
        for a in np.linspace(0.02, tank_length - 0.02, 160)
        for b in np.linspace(0.02, tank_width - 0.02, 31)
        if not (
            x_column - 0.02 < a < x_column + side + 0.02
            and y_column - 0.02 < b < y_column + side + 0.02
        )
    ]
)
exact = stoker(sample[:, 0], 0.20)
errors = {
    key: float(
        np.mean(
            np.abs(
                np.ravel(
                    field.evaluate(
                        sample,
                        time=min(field.times, key=lambda moment: abs(moment - 0.20)),
                    )
                )
                - exact
            )
        )
    )
    for key, field in depths.items()
}
orders = [np.nan] + [
    np.log(errors[("MUSCL", coarse)] / errors[("MUSCL", fine)]) / np.log(coarse / fine)
    for coarse, fine in zip(grids[:-1], grids[1:])
]
print(
    "Depth at t = 0.20 s against Stoker's exact dam-break solution (mean absolute error, m)"
)
print("  triangle size [mm]   cells   mean error   observed order")
for size, order in zip(grids, orders):
    print(
        f"  {1e3 * size:18.1f} {meshes[size].cell_count:7d} {errors[('MUSCL', size)]:12.3e} {order:15.2f}"
    )
print(
    f"  first order on the {1e3 * grids[1]:.0f} mm grid: {errors[('first order', grids[1])]:.3e} "
    f"({errors[('first order', grids[1])] / errors[('MUSCL', grids[1])]:.1f} x the MUSCL error)"
)

# **Load on the column.** `wall_force` returns the Cartesian force of the water on a boundary
# group; its component along the tank is the streamwise load. The peak of the first impact is
# compared with the closed-form bore reflection.

print(
    f"Peak streamwise load at the first impact (closed form {impact_force:.3f} N at t = {arrival:.4f} s)"
)
for scheme, size, _ in cases:
    times, load = np.asarray(results[(scheme, size)].times), loads[(scheme, size)]
    peak = int(np.argmax(load))
    print(
        f"  {scheme:11s} {1e3 * size:5.1f} mm: {load[peak]:7.3f} N at t = {times[peak]:.3f} s, "
        f"deviation {100 * (load[peak] / impact_force - 1):+6.2f} %"
    )

# **Mass conservation.** The released water plus the layer on the tank floor gives the initial
# volume; the model integrates the depth over the plan at any stored time.

volume = (
    gate * tank_width * h_reservoir
    + ((tank_length - gate) * tank_width - side**2) * h_layer
)
print(f"Water volume (initial value {volume:.6f} m³ per unit density)")
for scheme, size, _ in cases:
    final = (
        depths[(scheme, size)].integrate(time=results[(scheme, size)].times[-1]).value
    )
    print(
        f"  {scheme:11s} {1e3 * size:5.1f} mm: {final:.6f} m³, relative change {final / volume - 1:+.2e}"
    )

# ## Figure
#
# Top: the water depth on the finest grid at the impact, during the wrap-around and when the wave
# reflected by the far wall comes back. Bottom left: the depth along the tank at $t=0.20$ s
# against Stoker's solution. Bottom centre: the streamwise load on the column on the three grids
# and for the first-order run, with the closed-form impact load. Bottom right: the grid study.

centre_line = np.column_stack(
    (np.linspace(0.005, x_column - 0.005, 400), np.full(400, 0.10))
)
across = np.linspace(0.02, tank_length - 0.02, 193)
along = np.linspace(0.02, tank_width - 0.02, 73)
grid = np.array([(a, b) for b in along for a in across])
blocked = (
    (x_column - 0.02 < grid[:, 0])
    & (grid[:, 0] < x_column + side + 0.02)
    & (y_column - 0.02 < grid[:, 1])
    & (grid[:, 1] < y_column + side + 0.02)
)
fig = plots.figure(2, 3, size=(18, 9))
for panel, instant in enumerate(snapshots):
    field = depths[("MUSCL", grids[2])]
    moment = min(field.times, key=lambda value: abs(value - instant))
    depth = np.where(
        blocked,
        np.nan,
        np.ravel(field.evaluate(np.where(blocked[:, None], 0.02, grid), time=moment)),
    )
    plots.heatmap(
        across,
        along,
        depth.reshape(len(along), len(across)).T,
        limits=(0.0, h_reservoir),
        contours=8,
        label="water depth h [m]",
        xlabel="x [m]",
        ylabel="y [m]",
        title=f"t = {moment:.2f} s",
        ax=fig[panel],
    )
plots.line(
    centre_line[:, 0],
    {
        f"MUSCL, {1e3 * size:.0f} mm": np.ravel(
            depths[("MUSCL", size)].evaluate(
                centre_line,
                time=min(
                    depths[("MUSCL", size)].times, key=lambda moment: abs(moment - 0.20)
                ),
            )
        )
        for size in grids
    },
    reference={"Stoker, exact": stoker(centre_line[:, 0], 0.20)},
    xlabel="x [m]",
    ylabel="depth h [m]",
    ylimits=(0.0, 0.32),
    title="Depth along the tank at t = 0.20 s (before the impact)",
    ax=fig[3],
)
plots.line(
    y={
        f"{scheme}, {1e3 * size:.0f} mm": (
            np.asarray(results[(scheme, size)].times),
            loads[(scheme, size)],
        )
        for scheme, size, _ in cases
    },
    styles={f"first order, {1e3 * grids[1]:.0f} mm": "dashed"},
    points={
        f"closed-form impact load {impact_force:.1f} N": ([arrival], [impact_force])
    },
    hlines=0.0,
    xlimits=(0.0, end_time),
    xlabel="t [s]",
    ylabel="streamwise load on the column [N]",
    title="Load on the column",
    ax=fig[4],
)
plots.convergence(
    list(grids),
    {
        "MUSCL, mean depth error at t = 0.20 s": [
            errors[("MUSCL", size)] for size in grids
        ],
    },
    order=1,
    xlabel="triangle size [m]",
    ylabel="mean depth error [m]",
    title="Grid study",
    ax=fig[5],
)
plots.show()

# ## Going further
#
# Give the floor a slope or a raised block with `bed_elevation` and watch the bore climb it: the
# hydrostatic reconstruction keeps a lake at rest exactly. Move the column closer to the side
# wall to strengthen the jet in the gap, or replace the square column by a round one in the
# geometry script - the same model runs unchanged on the new triangles.
