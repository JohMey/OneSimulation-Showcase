"""OneSimulation example: capacitance of a tunable MEMS plate capacitor (3D, boundary elements).
Requires the installed, activated OneSimulation runtime.

A micromachined variable capacitor is two square metal plates of 50 um side whose gap is set by an actuator.
The plates are read from STEP files, their surfaces are triangulated, and the exterior electrostatic problem
in an unbounded dielectric is solved with boundary elements for gaps from 1 to 4 um. The capacitance is compared
with the parallel-plate formula and with Palmer's closed form for the fringing field; the charge balance of a
differential drive, the potential in the middle of the gap and a panel study complete the check.
"""

# # Tunable MEMS plate capacitor
#
# A variable capacitor in a micro-electro-mechanical system is a metal plate suspended over a fixed electrode;
# an actuator changes the gap $d$ and with it the capacitance $C(d)$. Here the electrodes are two square plates
# of side $w=50$ um and thickness 1 um in a dielectric of relative permittivity $\varepsilon_r=4.2$ that fills all
# space. Outside the conductors the potential obeys Laplace's equation and vanishes at infinity; with the surface
# charge density $\sigma$ on the conductors
#
# $$\varphi(\mathbf x)=\frac{1}{4\pi\varepsilon}\oint\frac{\sigma(\mathbf y)}{|\mathbf x-\mathbf y|}\,\mathrm dS_y,\qquad
#   \varphi=V_k\ \text{on conductor }k,\qquad C=\frac{Q_\mathrm{plate}}{V_\mathrm{plate}-V_\mathrm{ground}} .$$
#
# The boundary-element method of OneSimulation (`ExteriorElectrostatics`) puts a constant charge on every surface
# triangle and enforces the potentials at the panel centres; the unbounded exterior needs no air box.
#
# | conductor | potential |
# |---|---|
# | `ground`, the fixed plate | 0 V (checks: -0.5 V and 1 V) |
# | `plate`, the movable plate at gap $d=1,\ 1.5,\ 2,\ 3,\ 4$ um | 1 V (checks: 0.5 V and 1 V) |
#
# The plates come from the CAD files `mems_tunable_plate_capacitor_ground.step` and `mems_tunable_plate_capacitor_plate.step`
# (the movable plate at the smallest gap), written by `mems_tunable_plate_capacitor_geometry.py` with the CAD objects of
# OneSimulation; the notebook moves the upper plate to the other gaps.
#
# **Reference.** (i) The parallel-plate formula $C_0=\varepsilon w^2/d$ neglects the field that reaches round the edges and
# is a lower bound. (ii) H. B. Palmer, *Trans. AIEE* 56, 363 (1937), derived with a Schwarz-Christoffel map the capacitance of
# two thin rectangular plates including the fringing field; for a square of side $w$
# $$C_\mathrm P=\frac{\varepsilon w^2}{d}\Big[1+\frac{d}{\pi w}\Big(1+\ln\frac{2\pi w}{d}\Big)\Big]^2 .$$
# The plates here have a finite thickness of 1 um, whose outer faces add a little charge, so the computed capacitance
# should lie slightly above Palmer's value. (iii) Conservation: driven with $\pm0.5$ V the two charges must be equal and
# opposite, at a common potential they must be equal, and in the middle of the gap the potential is $V/2$.
# (iv) A panel study at the smallest gap, where the panels are coarsest relative to the gap.

import numpy as np
from onesim.cad.exchange import load
from onesim.meshing import LocalRefinement, TetrahedralMesher
from onesim.physics.electrostatics import (
    ElectrostaticSurfaceConductor,
    ExteriorElectrostatics,
)
from onesim.visualization import plots, theme
from scipy.constants import epsilon_0

theme.set()

# ## Geometry and panels
#
# `load` reads the two plates; `moved` shifts the upper plate to each gap and returns a new part, whose own boundary
# selections belong to its mesh. The surface triangles of a tetrahedral mesh of every plate are the boundary-element
# panels: `mesh.facets(part.boundaries.all)` returns them for the part the mesh was generated from. The face
# that looks into the gap gets panels of 1.5 um (4 and 2.5 um in the panel study), the rest of the surface twice that.

ground = load("mems_tunable_plate_capacitor_ground.step")
plate = load("mems_tunable_plate_capacitor_plate.step")
side, gaps, sizes = 50e-6, (1e-6, 1.5e-6, 2e-6, 3e-6, 4e-6), (4e-6, 2.5e-6, 1.5e-6)
plates = {gap: plate.moved((0.0, 0.0, gap - gaps[0])) for gap in gaps}
mesher = lambda facing, size: TetrahedralMesher(
    target_size=2 * size,
    grading=0.3,
    refinements=(LocalRefinement(region=facing, target_size=size),),
)
ground_meshes = {
    size: mesher(ground.boundaries.z_max, size).generate(ground) for size in sizes
}
cases = [(gap, sizes[-1]) for gap in gaps] + [(gaps[0], size) for size in sizes[:-1]]
plate_meshes = {
    (gap, size): mesher(plates[gap].boundaries.z_min, size).generate(plates[gap])
    for gap, size in cases
}
conductor = lambda part, mesh, name, voltage: ElectrostaticSurfaceConductor(
    name=name,
    vertices=np.asarray(mesh.coordinates),
    triangles=np.asarray(mesh.facets(part.boundaries.all)),
    potential=voltage,
)

fig = plots.figure(1, 2, size=(16, 6))
plots.geometry(
    [ground.named("fixed plate"), plates[gaps[-1]].named("movable plate, gap 4 um")],
    camera=plots.Camera(elevation=30, azimuth=-60),
    length_unit="um",
    title="The two electrodes (STEP)",
    ax=fig[0],
)
plots.mesh(
    plate_meshes[(gaps[0], sizes[-1])],
    groups=("all",),
    legend=False,
    camera=plots.Camera(elevation=30, azimuth=-60),
    length_unit="um",
    title=f"Movable plate: {len(plate_meshes[(gaps[0], sizes[-1])].facets(plates[gaps[0]].boundaries.all))} surface panels",
    ax=fig[1],
)
plots.show()

# ## Model
#
# One boundary-element solve per gap with the finest panels, the panel study at 1 um, and the two drive variants for
# the conservation checks. The dense system is solved directly.

permittivity = 4.2 * epsilon_0
solve = lambda gap, size, voltages: ExteriorElectrostatics(
    conductors=(
        conductor(ground, ground_meshes[size], "ground", voltages[0]),
        conductor(plates[gap], plate_meshes[(gap, size)], "plate", voltages[1]),
    ),
    permittivity=permittivity,
    linear_solver=np.linalg.solve,
).solve()
results = {gap: solve(gap, sizes[-1], (0.0, 1.0)) for gap in gaps}
study = {size: solve(gaps[0], size, (0.0, 1.0)) for size in sizes[:-1]} | {
    sizes[-1]: results[gaps[0]]
}
differential = solve(gaps[0], sizes[-1], (-0.5, 0.5))
common = solve(gaps[0], sizes[-1], (1.0, 1.0))

# ## Results
#
# Capacitance against gap with the two formulas, the electrostatic force on the plate at 1 V from
# $F=\tfrac12V^2\,\mathrm dC/\mathrm dd$ (the quantity that an actuator works against), the conservation checks and
# the panel study. The derivative is a difference quotient over the five gaps of the sweep, so the force is only
# indicative: at the ends of the sweep the quotient is one-sided and misses the curvature of $C\sim1/d$, which is why the
# value at 1 um falls below the parallel-plate force while the capacitance lies above it.

plate_formula = lambda gap: permittivity * side**2 / gap
palmer = (
    lambda gap: plate_formula(gap)
    * (1 + gap / (np.pi * side) * (1 + np.log(2 * np.pi * side / gap))) ** 2
)
capacitance = np.array([results[gap].conductor_charges["plate"] for gap in gaps])
force = 0.5 * np.gradient(capacitance, np.array(gaps))
print(
    "gap [um]   C [fF]   eps w^2/d [fF]   Palmer [fF]   C / Palmer   force at 1 V [nN]   eps w^2 / (2 d^2) [nN]   panels"
)
for k, gap in enumerate(gaps):
    print(
        f"{1e6 * gap:8.1f} {1e15 * capacitance[k]:9.3f} {1e15 * plate_formula(gap):14.3f} {1e15 * palmer(gap):13.3f} {capacitance[k] / palmer(gap):11.4f} "
        f"{1e9 * abs(force[k]):18.3f} {1e9 * 0.5 * permittivity * side**2 / gap**2:23.3f} {sum(len(c.triangles) for c in results[gap].problem.conductors):8d}"
    )
print(
    f"largest residual of the panel potentials: {max(result.boundary_residual for result in results.values()):.1e} V"
)
print(
    f"differential drive (-0.5 V, +0.5 V) at 1 um: charges {1e15 * differential.conductor_charges['ground']:+.4f} and {1e15 * differential.conductor_charges['plate']:+.4f} fC, "
    f"sum {1e15 * (differential.conductor_charges['ground'] + differential.conductor_charges['plate']):+.1e} fC"
)
print(
    f"common potential 1 V at 1 um: charges {1e15 * common.conductor_charges['ground']:.4f} and {1e15 * common.conductor_charges['plate']:.4f} fC, "
    f"difference {1e15 * (common.conductor_charges['plate'] - common.conductor_charges['ground']):+.1e} fC"
)
print(
    f"potential in the middle of the 1 um gap: {results[gaps[0]].potential_at([[0.0, 0.0, gaps[0] / 2]])[0]:.4f} V (expected 0.5 V)"
)
print("panel study at 1 um: panel size [um]   panels   C [fF]")
for size, result in study.items():
    print(
        f"{1e6 * size:36.1f} {sum(len(c.triangles) for c in result.problem.conductors):8d} {1e15 * result.conductor_charges['plate']:9.3f}"
    )

# ## Figure
#
# The capacitance over the gap with both formulas, the field strength in the plane $y=0$ at the edge of the plates for
# the 1 um gap, and the potential along the middle of the gap for the smallest and the largest gap. The field jumps across a
# charged surface, so the sampling points of the map lie between the faces of the plates, never on one.

x_edge, z_edge = 15e-6 + 0.125e-6 * (np.arange(160) + 0.5), -3e-6 + 0.0625e-6 * (
    np.arange(112) + 0.5
)
points = np.array([[a, 0.0, b] for a in x_edge for b in z_edge])
inside = (np.abs(points[:, 0]) <= side / 2) & (
    ((points[:, 2] >= -1e-6) & (points[:, 2] <= 0.0))
    | ((points[:, 2] >= gaps[0]) & (points[:, 2] <= gaps[0] + 1e-6))
)
strength = np.linalg.norm(results[gaps[0]].electric_field_at(points), axis=1)
strength[inside] = np.nan
line = np.linspace(-40e-6, 40e-6, 401)
fig = plots.figure(1, 3, size=(21, 6))
plots.line(
    1e6 * np.array(gaps),
    {"boundary elements": 1e15 * capacitance},
    reference={
        "Palmer (thin plates)": 1e15 * palmer(np.array(gaps)),
        "eps w^2 / d": 1e15 * plate_formula(np.array(gaps)),
    },
    markers=True,
    xlabel="gap [um]",
    ylabel="capacitance [fF]",
    title="Tuning curve",
    ax=fig[0],
)
plots.heatmap(
    x_edge,
    z_edge,
    strength.reshape(len(x_edge), len(z_edge)),
    limits=(0, 1.5e6),
    contours=10,
    label="|E| [V/m]",
    length_unit="um",
    xlabel="x [um]",
    ylabel="z [um]",
    title="Field at the plate edge, gap 1 um, plane y = 0",
    ax=fig[1],
)
plots.line(
    1e6 * line,
    {
        f"gap {1e6 * gap:.0f} um": results[gap].potential_at(
            np.column_stack((line, np.zeros_like(line), np.full_like(line, gap / 2)))
        )
        for gap in (gaps[0], gaps[-1])
    },
    xlabel="x [um]",
    ylabel="potential [V]",
    title="Potential in the middle of the gap (y = 0)",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Add the suspension springs and the anchors to the STEP files to see their stray capacitance, or replace the fixed
# gap by the balance of the electrostatic force with a spring: the capacitor pulls in where $\mathrm dF/\mathrm dd$
# exceeds the spring stiffness, at a gap of two thirds of the rest gap for ideal plates.
