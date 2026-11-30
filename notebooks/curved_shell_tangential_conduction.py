"""OneSimulation example: tangential heat conduction in a curved shell (3D shell).
Requires the installed, activated OneSimulation runtime.

A 10 mm steel plate of 1 m by 0.6 m is rolled into a quarter cylinder. One straight edge is held hot,
the bottom arc and the opposite straight edge lose heat by convection, the top arc is insulated. The
wall is not meshed through its thickness: the temperature is a field on the curved surface that is
read from a STEP file, and the heat flows along that surface.

The temperature at a point of the cooled arc is compared with the published value of the thermal
benchmark the case is taken from, the same shell unrolled into a flat plate must give the same
temperature because rolling a plate is an isometry, and the heat entering through the hot edge is
compared with the heat the convecting edges carry away.
"""

# # Tangential heat conduction in a curved shell
#
# A steel plate of thickness $t=10$ mm and conductivity $k=52$ W/(m K) is 1 m long and $H=0.6$ m
# high. It is rolled into a quarter cylinder of radius $R=2/\pi$ m, so that the quarter arc $\pi R/2$
# is again exactly 1 m. Nothing is meshed through the wall: the temperature is a field on the curved
# surface and obeys the shell equation with the surface gradient $\nabla_s$,
#
# $$\nabla_s\cdot\left(k\,t\,\nabla_sT\right)=0,\qquad -k\,t\,\partial_nT=h\,t\,(T-T_\infty)
#   \quad\text{on the cooled edges} .$$
#
# Conduction along the shell and convection out of its edges carry the same factor $t$, so the
# temperature does not depend on the thickness at all, and it is the temperature of the flat plate the
# shell was rolled from. That is the point of the case: the shell operator has to know the metric of
# the curved surface and nothing else.
#
# | edge | condition |
# |---|---|
# | straight edge at $0^\circ$ | fixed temperature 100 °C |
# | bottom arc ($z=0$) and straight edge at $90^\circ$ | convection, $h=750$ W/(m² K) to $T_\infty=0$ °C |
# | top arc ($z=H$) | insulated |
#
# The quarter cylinder and the flat plate come from the CAD files
# `curved_shell_tangential_conduction_quarter.step` and
# `curved_shell_tangential_conduction_plate.step`, written by
# `curved_shell_tangential_conduction_geometry.py` with the CAD objects of OneSimulation; the shell is
# the curved wall of the first body (the group `shell`) and the large face of the second. The quarter
# cylinder is built as two sectors, of $18^\circ$ and of $72^\circ$, so that its wall carries a CAD
# edge exactly through the benchmark point. A triangulated curved surface is a chain of flat facets
# that lie inside the true cylinder, so a point computed from the analytic radius misses it by the
# sagitta of a facet; the CAD edge puts a mesh node on the benchmark point in every mesh, and the
# temperature can be read there without any tolerance.
#
# **Reference.** (i) The case is the thermal benchmark T4 of NAFEMS, "two-dimensional heat transfer
# with convection" (A. D. Cameron, J. A. Casey and G. B. Simpson, *NAFEMS Benchmark Tests for Thermal
# Analysis*, NAFEMS, Glasgow, 1986): on the cooled long edge, 0.2 m from the hot edge, the target
# temperature is 18.25 °C. On the rolled shell that point sits at $18^\circ$ of arc. (ii) The
# unrolled plate must reproduce the curved shell to the accuracy of the two meshes, because the two
# surfaces are isometric. (iii) In the steady state the heat entering through the hot edge equals the
# heat the convecting edges carry away, $\int h\,t\,(T-T_\infty)\,\mathrm ds$.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import IsotropicSolid
from onesim.meshing import FaceMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import SparseDirect
from onesim.physics.heat_transfer import (
    ConvectiveHeatFlux,
    FixedTemperature,
    HeatFlux,
    ShellHeatConduction,
)
from onesim.results.comparisons import convergence
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

radius, height, thickness = 2 / np.pi, 0.6, 0.01
hot, ambient, film = 373.15, 273.15, 750.0

# ## Geometry and mesh
#
# `surface` takes the curved wall of the quarter cylinder, which the group `shell` holds as its two
# sectors, and the large face of the slab as shells; their edges come with them, and the straight
# edges and the arcs are picked by where their midpoints lie, so the two halves of the bottom arc
# carry the same condition. Each shell is covered with one layer of triangles; the curved one at
# target sizes of 60, 30 and 15 mm, the flat one at 15 mm.

part = load("curved_shell_tangential_conduction_quarter.step")
slab = load("curved_shell_tangential_conduction_plate.step")
shells = {
    "shell": part.surface(part.boundaries.shell),
    "plate": slab.surface(slab.boundaries.plate),
}
edges = {
    "shell": (
        shells["shell"].select(
            edges=lambda edge: edge.kind == "line" and edge.midpoint[1] < 1e-9
        ),
        shells["shell"].select(
            edges=lambda edge: edge.kind == "circle" and edge.midpoint[2] < 1e-9
        )
        | shells["shell"].select(
            edges=lambda edge: edge.kind == "line" and edge.midpoint[0] < 1e-9
        ),
        shells["shell"].select(
            edges=lambda edge: edge.kind == "circle" and edge.midpoint[2] > 0.5 * height
        ),
    ),
    "plate": (
        shells["plate"].select(edges=lambda edge: edge.midpoint[0] < 1e-9),
        shells["plate"].select(edges=lambda edge: edge.midpoint[2] < 1e-9)
        | shells["plate"].select(
            edges=lambda edge: edge.midpoint[0] > 0.5 * np.pi * radius - 1e-9
        ),
        shells["plate"].select(edges=lambda edge: edge.midpoint[2] > 0.5 * height),
    ),
}
sizes = (0.06, 0.03, 0.015)
meshes = {
    ("shell", size): FaceMesher(target_size=size, grading=0.3).generate(shells["shell"])
    for size in sizes
}
meshes["plate", sizes[-1]] = FaceMesher(target_size=sizes[-1], grading=0.3).generate(
    shells["plate"]
)

view = plots.Camera(elevation=25, azimuth=-60)
fig = plots.figure(1, 2, size=(15, 6))
plots.geometry(
    part,
    selection={
        "shell (curved wall)": part.boundaries.shell,
        "plane of the hot edge": part.boundaries.hot_face,
    },
    labels=False,
    camera=view,
    title="Quarter cylinder; its wall is the shell",
    ax=fig[0],
)
plots.mesh(
    meshes["shell", sizes[-1]],
    camera=view,
    title=f"Surface mesh at 15 mm: {len(meshes['shell', sizes[-1]].triangles)} triangles",
    ax=fig[1],
)
plots.show()

# ## Model
#
# `ShellHeatConduction` carries the thickness and the material; the three edge conditions are the
# fixed temperature, the convection and the insulation. The steady shell problem is linear, so a
# sparse direct solve on first-order Lagrange triangles with four-point Gauss quadrature is enough.
# The same model runs on the three curved meshes and on the unrolled plate.

steel = IsotropicSolid(
    density=7850.0,
    specific_heat_capacity=460.0,
    thermal_conductivity=52.0,
    youngs_modulus=200e9,
    poisson_ratio=0.3,
    thermal_expansion_coefficient=12e-6,
)
numerics = Numerics(
    spatial=FiniteElement(element=Lagrange(order=1), quadrature_order=4),
    linear_solver=SparseDirect(),
)
models = {
    name: ShellHeatConduction(domain=shell.surface, material=steel, thickness=thickness)
    for name, shell in shells.items()
}
solve = lambda name, size: Simulation(
    problem=Problem(
        name="Rolled plate",
        geometry=shells[name],
        physics=(models[name],),
        boundary_conditions=(
            FixedTemperature(physics=models[name], boundary=edges[name][0], value=hot),
            ConvectiveHeatFlux(
                physics=models[name],
                boundary=edges[name][1],
                heat_transfer_coefficient=film,
                ambient_temperature=ambient,
            ),
            HeatFlux(physics=models[name], boundary=edges[name][2], value=0.0),
        ),
    ),
    mesh=meshes[name, size],
    numerics=numerics,
).solve_stationary()
runs = {key: solve(*key) for key in meshes}

# ## Results
#
# The test point sits at $18^\circ$ of arc on the bottom edge of the shell and at 0.2 m on the bottom
# edge of the plate. On the rolled shell the seam between the two sectors makes it a node of every
# mesh, so the temperature can be read there directly; the plate is planar, where any point of the
# face can be read. The convective loss is the edge integral of $h\,t\,(T-T_\infty)$, the heat
# entering through the hot edge is the normal component of the thickness-integrated heat flux over
# that edge.

angle = np.deg2rad(18.0)
probes = {
    "shell": np.array([[radius * np.cos(angle), radius * np.sin(angle), 0.0]]),
    "plate": np.array([[radius * angle, 0.0, 1e-6]]),
}
measured, balance = {}, {}
for name, size in runs:
    temperature = runs[name, size].field(models[name].temperature)
    measured[name, size] = float(temperature.evaluate(probes[name])[0]) - 273.15
    balance[name, size] = (
        -models[name]
        .heat_flow(runs[name, size])
        .integrate(boundary=edges[name][0], normal_component=True)
        .value,
        temperature.derive(
            lambda values, points: film * thickness * (values - ambient),
            name="edge_convection",
            unit="W/m",
        )
        .integrate(boundary=edges[name][1])
        .value,
    )
print(
    "model   target size [mm]   triangles   T at the test point [°C]   benchmark   deviation [K]   heat in [W]   convective loss [W]"
)
for name, size in runs:
    print(
        f"{name:7s} {1e3 * size:16.0f} {len(meshes[name, size].triangles):11d} {measured[name, size]:25.4f} {18.25:11.2f} "
        f"{measured[name, size] - 18.25:15.4f} {balance[name, size][0]:13.3f} {balance[name, size][1]:21.3f}"
    )
errors = np.array([abs(measured["shell", size] - 18.25) for size in sizes])
imbalance = np.array(
    [abs(balance["shell", size][0] - balance["shell", size][1]) for size in sizes]
)
print(
    f"deviation from the benchmark value over the three meshes: "
    + ", ".join(f"{value:.4f} K" for value in errors)
    + f"; observed order {convergence(errors, np.array(sizes)).order:.2f}"
)
print(
    f"energy imbalance over the three meshes: "
    + ", ".join(
        f"{100 * value / balance['shell', size][1]:.2f} %"
        for value, size in zip(imbalance, sizes)
    )
    + f"; observed order {convergence(imbalance, np.array(sizes)).order:.2f}"
)
print(
    f"finest shell {measured['shell', sizes[-1]]:.4f} °C against the unrolled plate {measured['plate', sizes[-1]]:.4f} °C: "
    f"{abs(measured['shell', sizes[-1]] - measured['plate', sizes[-1]]):.4f} K apart"
)

# ## Figure
#
# Left: the steady temperature on the curved shell, hot at the straight edge and coldest where the two
# convecting edges meet. Middle: the temperature along the cooled bottom edge over the arc length from
# the hot edge, for the three curved meshes and for the unrolled plate, with the benchmark point. The
# curved meshes are read at their own nodes on that edge, which is where the faceted surface and the
# true cylinder meet. Right: how the deviation from the benchmark value and the energy imbalance fall
# with the mesh size.

arc = np.linspace(0.0, 0.5 * np.pi * radius, 201)
corners = {size: np.asarray(meshes["shell", size].coordinates) for size in sizes}
rims = {size: nodes[nodes[:, 2] < 1e-12] for size, nodes in corners.items()}
rims = {
    size: nodes[np.argsort(np.arctan2(nodes[:, 1], nodes[:, 0]))]
    for size, nodes in rims.items()
}
fig = plots.figure(1, 3, size=(21, 6))
across, along = np.linspace(0.0, 0.5 * np.pi * radius, 121), np.linspace(
    0.0, height, 61
)
plots.heatmap(
    across,
    along,
    (
        runs["plate", sizes[-1]]
        .field(models["plate"].temperature)
        .evaluate(np.array([[a, 0.0, b] for b in along for a in across]))
        - 273.15
    )
    .reshape(len(along), len(across))
    .T,
    contours=12,
    label="T [°C]",
    xlabel="arc length from the hot edge [m]",
    ylabel="height [m]",
    title="Steady temperature of the unrolled plate",
    ax=fig[0],
)
plots.line(
    y={
        f"shell, {1e3 * size:.0f} mm": (
            radius * np.arctan2(rims[size][:, 1], rims[size][:, 0]),
            runs["shell", size].field(models["shell"].temperature).evaluate(rims[size])
            - 273.15,
        )
        for size in sizes
    },
    reference={
        "unrolled plate, 15 mm": (
            arc,
            runs["plate", sizes[-1]]
            .field(models["plate"].temperature)
            .evaluate(
                np.column_stack((arc, np.zeros_like(arc), np.full_like(arc, 1e-6)))
            )
            - 273.15,
        )
    },
    points={"benchmark point": ([0.2], [18.25])},
    xlabel="arc length from the hot edge [m]",
    ylabel="temperature [°C]",
    title="Temperature along the cooled edge",
    legend="upper right",
    ax=fig[1],
)
plots.convergence(
    1e3 * np.array(sizes),
    {"deviation at the test point [K]": errors, "energy imbalance [W]": imbalance},
    order=2,
    xlabel="target size [mm]",
    ylabel="deviation",
    title="Convergence of the shell",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Roll the plate tighter by lowering the radius in the geometry script and keeping the arc at 1 m: the
# shell temperature stays the same, because the metric of the surface does not change. Give the shell
# a heating per surface area with `heating=`, add a time integrator and an initial temperature for the
# warm-up, or weld a stiffener onto the wall with `ThinThermalLayer`.
