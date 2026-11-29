"""OneSimulation example: the Magnus effect - steady laminar flow past a rotating cylinder (2D).
Requires the installed, activated OneSimulation runtime.

A cylinder in a uniform stream at Reynolds number 20 spins at five rates. The rotation drags fluid round the cylinder,
speeds up the flow on one side and slows it on the other, and the cylinder feels a lift across the stream. The
cross-section of the fluid is read from a STEP file and the steady Navier-Stokes equations are solved with Taylor-Hood
triangles. The drag of the resting cylinder is compared with the literature, the lift with the circulation round the cylinder (Kutta-Joukowski), and a mesh study shows the convergence.
"""

# # The Magnus effect on a rotating cylinder
#
# A spinning ball curves because the rotating surface drags the surrounding fluid along: on one side the fluid moves with the
# stream and faster, on the other against it and slower, the pressure differs, and a force acts across the stream. A circular
# cylinder of diameter $D$ in a uniform stream $U$ shows the same effect in two dimensions. With the spin ratio $\alpha=\omega D/(2U)$ and
# the Reynolds number $Re=\rho UD/\mu=20$ the steady flow obeys
#
# $$\rho(\mathbf u\cdot\nabla)\mathbf u=-\nabla p+\mu\nabla^2\mathbf u,\qquad\nabla\cdot\mathbf u=0 .$$
#
# In units of $D$, $U$ and $\rho$: $\mu=1/20$, spin ratios $\alpha=0,\ 0.5,\ 1,\ 1.5,\ 2$ (counter-clockwise rotation).
#
# | boundary | condition |
# |---|---|
# | `inlet` (10 $D$ upstream) | uniform velocity $U$ |
# | `sides` (15 $D$ to each side) | zero traction (open: the stream can bend and carry the circulation) |
# | `outlet` (30 $D$ downstream) | zero traction |
# | `cylinder` | rotating wall, $\mathbf u=\boldsymbol\omega\times\mathbf r$ |
#
# The fluid region comes from the CAD file `magnus_effect_rotating_cylinder.step`, written by `magnus_effect_rotating_cylinder_geometry.py` with the CAD
# objects of OneSimulation; the model lives on its cross-section.
#
# **Reference.** (i) Drag of the resting cylinder at $Re=20$: $C_D=2.045$ (S. C. R. Dennis and G.-Z. Chang, *J. Fluid Mech.* 42, 471, 1970), for an unbounded
# stream; the open boundaries at 15 $D$ change it by a few percent. (ii) Kutta-Joukowski: in inviscid steady flow the lift per unit length is $L=-\rho U\Gamma$ with the circulation $\Gamma$ round the
# cylinder, $C_L=-2\Gamma/(UD)$. In viscous flow the vorticity spreads from the wall and the circulation depends on the contour; on circles of 2, 4 and
# 8 $D$ it brackets the lift from the wall force, an independent estimate rather than an exact check. (iii) The potential-flow value $|C_L|=2\pi\alpha$ is the inviscid limit, which the viscous flow at this Reynolds number does not reach.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import NewtonianFluid
from onesim.meshing import TriangularMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, TaylorHood
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.physics.hydrodynamics import (
    FixedVelocity,
    FlowTraction,
    IncompressibleNavierStokes,
    RotatingWall,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

# ## Geometry and mesh
#
# `section` cuts the slab at half thickness. The triangles are $0.03\,D/\ell$ on the cylinder and grow slowly away from it (grading 0.12) to $D/\ell$, for the mesh levels $\ell=1,\ 1.4,\ 2$.

part = load("magnus_effect_rotating_cylinder.step")
fluid = part.section((0, 0, 1), origin=(0, 0, 0.25))
faces = fluid.boundaries
levels = (1.0, 1.4, 2.0)
meshes = {
    level: TriangularMesher(
        target_size=1.0 / level, grading=0.12, local_sizes={"cylinder": 0.03 / level}
    ).generate(fluid)
    for level in levels
}

fig = plots.figure(1, 2, size=(16, 6))
plots.geometry(
    part,
    selection={
        "inlet": part.boundaries.inlet,
        "outlet": part.boundaries.outlet,
        "cylinder": part.boundaries.cylinder,
    },
    labels=False,
    camera=plots.Camera(elevation=50, azimuth=-80),
    title="Fluid around the cylinder (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[1.0],
    groups=("all",),
    legend=False,
    title=f"Level 1: {meshes[1.0].cell_count} triangles",
    ax=fig[1],
)
plots.show()

# ## Model
#
# One steady Navier-Stokes solve per spin ratio and mesh with Taylor-Hood elements and Newton's method from rest. The force on the cylinder is the
# reaction of the prescribed wall velocity: `velocity.reaction(cylinder)` gives the force the wall exerts on the fluid, the cylinder feels the opposite.

fluid_material = NewtonianFluid(density=1.0, dynamic_viscosity=1.0 / 20.0)
model = IncompressibleNavierStokes(domain=fluid.domain(), material=fluid_material)
numerics = Numerics(
    spatial=FiniteElement(element=TaylorHood()),
    initial_guess={model.velocity: (1.0, 0.0)},
    nonlinear_solver=Newton(
        linear_solver=SparseDirect(),
        absolute_tolerance=1e-10,
        relative_tolerance=1e-10,
        maximum_iterations=40,
    ),
)
solve = lambda spin, mesh: Simulation(
    problem=Problem(
        name="Rotating cylinder",
        geometry=fluid,
        physics=(model,),
        boundary_conditions=(
            FixedVelocity(boundary=faces.inlet, physics=model, value=(1.0, 0.0)),
            FlowTraction(
                boundary=faces.outlet | faces.sides, physics=model, value=(0.0, 0.0)
            ),
            RotatingWall(
                boundary=faces.cylinder,
                physics=model,
                angular_velocity=(0.0, 0.0, 2 * spin),
            ),
        ),
    ),
    mesh=mesh,
    numerics=numerics,
).solve_stationary()
spins = (0.0, 0.5, 1.0, 1.5, 2.0)
results = {spin: solve(spin, meshes[2.0]) for spin in spins}
study = {level: solve(1.0, meshes[level]) for level in levels[:2]} | {2.0: results[1.0]}

# ## Results
#
# Drag and lift coefficients $C=2F/(\rho U^2D)$ from the wall force, and the lift from the circulation $\Gamma=\oint\mathbf u\cdot\mathrm d\mathbf s$ on the circle of radius 4.

angle = np.linspace(0.0, 2 * np.pi, 4001)
tangent = np.column_stack((-np.sin(angle), np.cos(angle)))
coefficients = (
    lambda result: -2
    * np.asarray(result.field(model.velocity).reaction(faces.cylinder))[:2]
)
circulation = lambda result, radius: np.trapezoid(
    np.sum(
        result.field(model.velocity).evaluate(
            radius * np.column_stack((np.cos(angle), np.sin(angle)))
        )
        * tangent,
        axis=1,
    ),
    radius * angle,
)
print(
    "spin ratio   C_D       C_L (wall force)   C_L from the circulation, r = 2 D   r = 4 D   r = 8 D   C_L potential flow"
)
for spin, result in results.items():
    drag, lift = coefficients(result)
    print(
        f"{spin:10.1f} {drag:9.4f} {lift:16.4f} "
        + " ".join(f"{-2 * circulation(result, r):10.4f}" for r in (2.0, 4.0, 8.0))
        + f" {-2 * np.pi * spin:18.3f}"
    )
print(
    f"resting cylinder: C_D = {coefficients(results[0.0])[0]:.4f}, Dennis & Chang (unbounded) 2.045"
)
print("mesh study at spin ratio 1: level   triangles   C_D       C_L")
for level, result in study.items():
    drag, lift = coefficients(result)
    print(f"{level:31.2f} {meshes[level].cell_count:11d} {drag:9.5f} {lift:9.5f}")

# ## Figure
#
# Speed and streamlines around the cylinder at three spin ratios: with growing spin the stagnation points move round the cylinder and the
# wake bends away; on the right the lift and drag against the spin ratio.

grid_x, grid_y = np.linspace(-3, 6, 91), np.linspace(-3, 3, 61)
points = np.array([[a, b] for a in grid_x for b in grid_y])
inside = np.hypot(points[:, 0], points[:, 1]) < 0.5
fig = plots.figure(1, 4, size=(24, 5))
for panel, spin in enumerate((0.0, 1.0, 2.0)):
    samples = np.where(
        inside[:, None],
        0.0,
        results[spin]
        .field(model.velocity)
        .evaluate(np.where(inside[:, None], 1.0, points)),
    ).reshape(len(grid_x), len(grid_y), 2)
    plots.streamlines(
        grid_x,
        grid_y,
        samples[..., 0],
        samples[..., 1],
        density=1.2,
        label="speed / U",
        xlabel="x / D",
        ylabel="y / D",
        title=f"Spin ratio {spin}",
        ax=fig[panel],
    )
plots.line(
    np.array(spins),
    {
        "C_L": [coefficients(results[s])[1] for s in spins],
        "C_D": [coefficients(results[s])[0] for s in spins],
    },
    reference={"C_L, potential flow": -2 * np.pi * np.array(spins)},
    points={
        "-2 Gamma / UD on r = 4 D": (
            list(spins),
            [-2 * circulation(results[s], 4.0) for s in spins],
        )
    },
    markers=True,
    xlabel="spin ratio",
    ylabel="force coefficient",
    title="Lift and drag",
    legend="lower left",
    ax=fig[3],
)
plots.show()

# ## Going further
#
# Raise the Reynolds number to 100 and solve in time: the resting cylinder sheds a Karman vortex street, and a fast enough rotation suppresses it.
# A turbulence model (`turbulence=KOmegaSST()`) gives the Magnus effect of a fast ball.
