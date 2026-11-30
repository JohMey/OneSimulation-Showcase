"""OneSimulation example: shape optimization of a two-layer capacitor (3D).
Requires the installed, activated OneSimulation runtime.

Two lossless dielectrics fill the 0.2 m gap between two square metre plates. One design parameter
moves the material interface between them, which changes the capacitance of the stack; the design is
found that gives exactly 100 pF. OneSimulation solves the electrostatic potential on a graded
tetrahedral mesh of the block read from a STEP file, takes the plate charge from the reaction of the
prescribed potential, and gets the derivative of the capacitance with respect to the design from the
electrostatic coenergy shape density, so that the optimizer never needs a perturbed mesh.
"""

# # Shape optimization of a two-layer capacitor
#
# A capacitor is a geometry problem: its capacitance follows from where the conductors and the
# dielectrics sit. Here the geometry has one degree of freedom. Two lossless dielectrics of relative
# permittivity 2 and 4 fill the gap between two plates, and the design parameter $p$ moves their
# interface, $h_1=h_0(1+p)$ and $h_2=h_0(1-p)$ with $h_0=0.1$ m, keeping the plate distance at
# $t=0.2$ m. The potential obeys Gauss's law for a linear dielectric,
#
# $$-\nabla\cdot(\varepsilon\,\nabla\phi)=0,\qquad \varepsilon=\varepsilon(z;p),$$
#
# and the capacitance is $C=Q/V_0$ with the charge $Q$ on the driven plate, which OneSimulation
# returns as the reaction of the prescribed potential on that face.
#
# To optimize a shape one needs more than the solution: one needs how it changes when the geometry
# moves. The *coenergy shape density* gives that locally. With the virtual motion $\mathbf w$ of the
# interface, its gradient $\mathbf G=\nabla\mathbf w$ and the fields $\mathbf E$, $\mathbf D$,
#
# $$\frac{\partial}{\partial p}\int\tfrac12\mathbf E\cdot\mathbf D\,\mathrm dV
#   =\int\Big[\tfrac12(\mathbf E\cdot\mathbf D)\,\mathrm{tr}\,\mathbf G-\mathbf E\cdot\mathbf G\,\mathbf D\Big]\mathrm dV,
#   \qquad \frac{\partial C}{\partial p}=\frac{2}{V_0^2}\frac{\partial W}{\partial p},$$
#
# evaluated at the stationary solution. The fields are uniform in each layer, so the two samples of
# the density times the two layer volumes give the exact derivative of the capacitance.
#
# | boundary | condition |
# |---|---|
# | `z_min` (grounded plate) | $\phi=0$ |
# | `z_max` (driven plate) | $\phi=1$ V |
# | `side` (four lateral faces) | insulated, $\mathbf D\cdot\mathbf n=0$ |
#
# The block comes from the CAD file `layered_capacitor_interface_optimization.step`, written by
# `layered_capacitor_interface_optimization_geometry.py` with the CAD objects of OneSimulation. The
# interface is not a CAD face: the structured mesh is graded so that a mesh plane always lies on it,
# which moves the interface while the cell connectivity stays the same.
#
# **Reference.** With insulated sides the stack is two plane capacitors in series, which is exact
# (see e.g. J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley 1999, §4.4, for the
# dielectric boundary conditions $D_{z}$ continuous and $E_z$ discontinuous):
#
# $$C(p)=\frac{A}{h_1/\varepsilon_1+h_2/\varepsilon_2},\qquad
#   \frac{\partial C}{\partial p}=-\frac{A\,h_0\,(1/\varepsilon_1-1/\varepsilon_2)}{(h_1/\varepsilon_1+h_2/\varepsilon_2)^2},\qquad
#   p^\star=\frac{A/C^\star-t/\varepsilon_2}{h_0\,(1/\varepsilon_1-1/\varepsilon_2)}-1 .$$
#
# So the capacitance, the shape derivative and the design that reaches the target are all known in
# closed form, and the potential is piecewise linear in $z$. The computation is checked against all
# four, plus the charge balance of the two plates and the continuity of $D_z$, and the optimized
# design is solved again on a finer mesh.

from functools import lru_cache

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import VacuumPermittivity
from onesim.meshing import StructuredTetrahedralMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import SLSQPMinimizer
from onesim.physics.electrostatics import (
    FixedPotential,
    PoissonEquation,
    ZeroNormalElectricDisplacement,
    electric_coenergy_shape_density,
)
from onesim.simulation import Problem, Simulation, regionwise
from onesim.visualization import plots, theme

theme.set()

# ## Geometry and mesh
#
# The block is one metre square and 0.2 m high. The structured tetrahedral mesher grades the vertical
# direction so that the interface is a mesh plane: the design mesh has six cells in each direction
# per layer, the verification mesh ten.

block = load("layered_capacitor_interface_optimization.step")
faces = block.boundaries
side, thickness, base, target, voltage = 1.0, 0.2, 0.1, 100e-12, 1.0
permittivity = float(VacuumPermittivity().evaluate())
first, second = 2.0 * permittivity, 4.0 * permittivity
series = lambda design: side**2 / (
    base * (1.0 + design) / first + base * (1.0 - design) / second
)
series_slope = (
    lambda design: -(side**2)
    * base
    * (1.0 / first - 1.0 / second)
    / (base * (1.0 + design) / first + base * (1.0 - design) / second) ** 2
)
exact_design = (side**2 / target - thickness / second) / (
    base * (1.0 / first - 1.0 / second)
) - 1.0

grid = StructuredTetrahedralMesher(
    cells=(6, 6, 12),
    grading=(
        None,
        None,
        tuple(
            np.r_[np.linspace(0.0, base, 7), np.linspace(base, thickness, 7)[1:]]
            / thickness
        ),
    ),
).generate(block)

fig = plots.figure(1, 2, size=(15, 5.5))
plots.geometry(
    block,
    selection={
        "grounded plate": faces.z_min,
        "driven plate": faces.z_max,
        "insulated sides": faces.side,
    },
    labels=False,
    camera=plots.Camera(elevation=24, azimuth=-62),
    title="Dielectric block, 1 m x 1 m x 0.2 m (STEP)",
    ax=fig[0],
)
plots.mesh(
    grid,
    groups=("all",),
    legend=False,
    title=f"Graded mesh of the undesigned stack: {grid.cell_count} tetrahedra",
    ax=fig[1],
)
plots.show()

# ## One design
#
# Each design builds its own graded mesh, gives the two layers their permittivity with `regionwise`,
# solves the potential with linear tetrahedra and a sparse direct solver, and returns the plate
# charges together with the coenergy shape density of the two layers. The virtual motion of the
# interface stretches the lower layer by $h_0/h_1$ and compresses the upper one by $-h_0/h_2$, so its
# gradient has the single entry $G_{zz}$.


def solved(design, resolution):
    """Potential, plate charges and the exact shape derivative of the capacitance of one design."""
    interface = base * (1.0 + design)
    mesh = StructuredTetrahedralMesher(
        cells=(resolution, resolution, 2 * resolution),
        grading=(
            None,
            None,
            tuple(
                np.r_[
                    np.linspace(0.0, interface, resolution + 1),
                    np.linspace(interface, thickness, resolution + 1)[1:],
                ]
                / thickness
            ),
        ),
    ).generate(block)
    model = PoissonEquation(
        domain=block.volume,
        permittivity=regionwise(
            ((lambda points: points[:, 2] < interface, first),),
            default=second,
            unit="F/m",
        ),
    )
    result = Simulation(
        problem=Problem(
            name="Two-layer capacitor",
            geometry=block,
            physics=(model,),
            boundary_conditions=(
                FixedPotential(physics=model, boundary=faces.z_min, value=0.0),
                FixedPotential(physics=model, boundary=faces.z_max, value=voltage),
                ZeroNormalElectricDisplacement(physics=model, boundary=faces.side),
            ),
        ),
        mesh=mesh,
        numerics=Numerics(
            spatial=FiniteElement(element=Lagrange(order=1), quadrature_order=4),
            linear_solver=SparseDirect(),
        ),
    ).solve_stationary()
    potential = result.field(model.potential)
    electric = np.asarray(
        result.field(model.electric_field).evaluate(
            np.array([[0.47, 0.48, interface - 1e-6], [0.47, 0.48, interface + 1e-6]])
        )
    )
    gradient = np.array([base / interface, -base / (thickness - interface)])[
        :, None, None
    ] * np.diag([0.0, 0.0, 1.0])
    density = np.asarray(
        electric_coenergy_shape_density(
            electric, np.array([first, second])[:, None] * electric, gradient
        )
    )
    return {
        "interface": interface,
        "mesh": mesh,
        "potential": potential,
        "electric": electric,
        "charge": float(potential.reaction(faces.z_max)),
        "ground": float(potential.reaction(faces.z_min)),
        "slope": 2.0
        * float(density @ (side**2 * np.array([interface, thickness - interface])))
        / voltage**2,
    }


design_of = lru_cache(maxsize=None)(solved)
state = lambda design, resolution=6: design_of(float(design), resolution)

# ## The undesigned stack against the closed forms
#
# The capacitance of the starting design, its shape derivative, the charge balance of the two plates
# and the continuity of the normal displacement across the interface.

start = state(0.0)
print(
    f"capacitance {1e12 * start['charge'] / voltage:.6f} pF, series formula {1e12 * series(0.0):.6f} pF, "
    f"relative difference {abs(start['charge'] / voltage / series(0.0) - 1.0):.2e}"
)
print(
    f"shape derivative {1e12 * start['slope']:.6f} pF per unit design, closed form {1e12 * series_slope(0.0):.6f} pF, "
    f"relative difference {abs(start['slope'] / series_slope(0.0) - 1.0):.2e}"
)
print(
    f"plate charges {1e12 * start['charge']:+.6f} pC and {1e12 * start['ground']:+.6f} pC, out of balance by "
    f"{abs(start['charge'] + start['ground']) / abs(start['charge']):.2e} of the charge"
)
print(
    f"E_z below and above the interface {start['electric'][0, 2]:.6f} and {start['electric'][1, 2]:.6f} V/m, "
    f"D_z continuous to {abs(first * start['electric'][0, 2] / (second * start['electric'][1, 2]) - 1.0):.2e}"
)

# ## The design sweep and the optimum
#
# Thirteen designs against the series formula, then the optimizer. The objective is the squared
# relative miss of the target capacitance and its gradient comes from the shape derivative, so the
# sequential quadratic program needs no finite differences of the geometry.

sweep = np.linspace(-0.6, 0.6, 13)
print(
    f"{'design p':>9s} {'h_1 [m]':>8s} {'C [pF]':>11s} {'series [pF]':>12s} {'dC/dp [pF]':>12s} {'closed form':>12s}"
)
for design in sweep:
    run = state(design)
    print(
        f"{design:9.2f} {run['interface']:8.4f} {1e12 * run['charge'] / voltage:11.6f} {1e12 * series(design):12.6f} "
        f"{1e12 * run['slope']:12.6f} {1e12 * series_slope(design):12.6f}"
    )
optimum = float(
    SLSQPMinimizer(tolerance=1e-14, max_iterations=55)(
        np.zeros(1),
        lower=np.array([-0.9]),
        upper=np.array([0.9]),
        value=lambda design: (state(design[0])["charge"] / voltage / target - 1.0) ** 2,
        gradient=lambda design: np.array(
            [
                2.0
                * (state(design[0])["charge"] / voltage / target - 1.0)
                * state(design[0])["slope"]
                / target
            ]
        ),
    )[0]
)
best, refined = state(optimum), state(optimum, 10)
print(
    f"optimized design p = {optimum:.8f}, closed form {exact_design:.8f}, difference {optimum - exact_design:+.2e}"
)
print(
    f"layers {best['interface']:.6f} m and {thickness - best['interface']:.6f} m; capacitance {1e12 * best['charge'] / voltage:.6f} pF "
    f"on the design mesh and {1e12 * refined['charge'] / voltage:.6f} pF on the mesh of {refined['mesh'].cell_count} tetrahedra, target {1e12 * target:.6f} pF"
)
print(
    f"the design mesh keeps its connectivity: {np.array_equal(np.asarray(start['mesh'].cells), np.asarray(best['mesh'].cells))}, "
    f"while its nodes move by up to {np.max(np.abs(np.asarray(start['mesh'].coordinates) - np.asarray(best['mesh'].coordinates))):.4f} m"
)

# ## Figure
#
# Left: the potential along a vertical line through the stack for the starting and the optimized
# design, with the exact piecewise-linear solution dashed; the kink marks the interface, where the
# slope jumps by the ratio of the permittivities. Right: the capacitance over the design parameter
# against the series formula, with the target and the design that meets it.

height = np.linspace(0.0, thickness, 201)
axis = np.column_stack((np.full_like(height, 0.47), np.full_like(height, 0.48), height))
divider = (
    lambda run: voltage
    * (run["interface"] / first)
    / (run["interface"] / first + (thickness - run["interface"]) / second)
)
fig = plots.figure(1, 2, size=(16, 5.5))
plots.line(
    height,
    y={
        "starting design": np.asarray(start["potential"].evaluate(axis)).ravel(),
        "optimized design": np.asarray(best["potential"].evaluate(axis)).ravel(),
    },
    reference={
        "starting design": np.interp(
            height, [0.0, start["interface"], thickness], [0.0, divider(start), voltage]
        ),
        "optimized design": np.interp(
            height, [0.0, best["interface"], thickness], [0.0, divider(best), voltage]
        ),
    },
    vlines={"interface, optimized": best["interface"]},
    xlabel="height z [m]",
    ylabel="potential [V]",
    title="Potential through the stack",
    legend="upper left",
    ax=fig[0],
)
plots.line(
    sweep,
    points={
        "OneSimulation": 1e12
        * np.array([state(design)["charge"] / voltage for design in sweep])
    },
    reference={"series formula": 1e12 * series(sweep)},
    hlines={"target 100 pF": 1e12 * target},
    vlines={f"optimum p = {optimum:.4f}": optimum},
    xlabel="design parameter p",
    ylabel="capacitance [pF]",
    title="Capacitance over the design",
    legend="upper right",
    ax=fig[1],
)
plots.show()

# ## Going further
#
# More design parameters follow the same pattern: several interfaces, or a plate whose spacing varies
# over the area, each with its own virtual motion and its own entry in the gradient. The same
# coenergy density drives force and stiffness computations of electrostatic actuators, and
# `MMAMinimizer` replaces the sequential quadratic program when there are many parameters.
