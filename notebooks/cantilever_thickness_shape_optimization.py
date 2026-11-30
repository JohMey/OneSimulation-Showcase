"""OneSimulation example: shape optimization of a loaded cantilever (2D).
Requires the installed, activated OneSimulation runtime.

A clamped aluminium cantilever carries a distributed load on its upper edge. Its lower edge is free
to move: four shape parameters bend it as a degree-four Bernstein polynomial, and the mass of the
beam is minimized while the deflection of the loaded corner stays below 0.5 mm and the beam only
gets thinner towards its free end. The plane cross-section comes from a STEP file, the equilibrium
and the discrete shape derivative of the volume come from the elastic shape model, and a sequential
quadratic program drives the four parameters.
"""

# # Shape optimization of a loaded cantilever
#
# Shape optimization asks not for the stresses of a given part but for the part that carries the
# load with the least material. The design is a continuous motion of the boundary, so the
# optimization needs the *shape derivative*: how the volume and the elastic response change when the
# boundary moves. OneSimulation's elastic shape model carries the design as a set of prescribed
# boundary motions, extends them into the mesh without changing its connectivity, solves the
# plane-stress equilibrium
#
# $$\nabla\cdot\boldsymbol\sigma=\mathbf 0,\qquad
#   \boldsymbol\sigma=\frac{E}{1-\nu^2}\big[(1-\nu)\,\boldsymbol\varepsilon+\nu\,\mathrm{tr}(\boldsymbol\varepsilon)\mathbf I\big],$$
#
# and differentiates the volume and the compliance with respect to the design parameters through the
# discrete adjoint, so that no mesh is ever perturbed by finite differences.
#
# **Design.** The beam is $L=1$ m long, $d=0.2$ m deep and 1 m wide. The upper edge stays where it
# is; the lower edge rises by $d\sum_{i=1}^{4}p_i\,B_{i,4}(x/L)$ with the Bernstein polynomials
# $B_{i,4}(s)=\binom{4}{i}s^i(1-s)^{4-i}$, so the relative thickness is
# $t(s)=1-\sum_{i=1}^{4}p_i\,B_{i,4}(s)$ and the clamped root keeps its full depth, $t(0)=1$. The
# four parameters obey $-1.2\le p_i\le 0.9$, which bounds the thinnest section by $t\ge0.1$.
#
# $$\min_{\mathbf p}\ \frac{V(\mathbf p)}{V_0}\quad\text{subject to}\quad
#   |\mathbf u(L,d)|\le0.5\ \mathrm{mm},\qquad t'(s)\le0\ \ \forall s .$$
#
# | boundary | condition |
# |---|---|
# | `x_min` (root) | clamped, $u_x=u_y=0$ |
# | `y_max` (upper edge) | traction $-q_0\,s^4(1-s)\,\mathbf e_y$ with $q_0=1$ MN/m², $s=x/L$ |
# | `y_min` (lower edge) | free, moved by the design |
# | `x_max` (free end) | free |
#
# Aluminium, $E=70$ GPa and $\nu=0.33$. The design space comes from the CAD file
# `cantilever_thickness_shape_optimization.step`, written by
# `cantilever_thickness_shape_optimization_geometry.py` with the CAD objects of OneSimulation; the
# model lives on its cross-section.
#
# **Reference.** (i) *The tip deflection of the undesigned beam.* For the slender beam the
# Euler-Bernoulli solution of $EIw''''=-q$ with $q=q_0s^4(1-s)$ gives
# $w(L)=\frac{5}{756}\,q_0L^4/(EI)$ with $I=bd^3/12$ (S. Timoshenko and J. N. Goodier, *Theory of
# Elasticity*, 3rd ed., McGraw-Hill 1970, §21). Shear adds $q_0L^2/(42\,\kappa GA)$ with
# $\kappa=5/6$ for a rectangle; the plane-stress model contains that shear, and the first-order
# triangles approach the sum from below. (ii) *The volume and its shape derivative.* Because
# $\int_0^1B_{i,4}\,\mathrm ds=\tfrac15$ for every $i$, the design volume is known exactly,
# $V/V_0=1-\tfrac15\sum_ip_i$, and so is its gradient, $\partial V/\partial p_i=-V_0/5$. Printing the
# discrete adjoint gradient against that constant is an exact check of the shape derivative itself.
# (iii) *The optimum.* The deflection constraint must be active at the optimum, the thickness must
# never grow along the beam and must stay at or above 0.1; two meshes show how far the optimal mass
# still depends on the discretization.

from functools import lru_cache
from math import comb

import numpy as np
from onesim.cad.exchange import load
from onesim.meshing import TriangularMesher
from onesim.meshing.adaptation import FreeShape
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import SLSQPMinimizer
from onesim.physics.solid_mechanics import ElasticShape, SmallStrainSolid
from onesim.visualization import plots, theme

theme.set()

# ## Geometry and mesh
#
# `section` cuts the slab at half width and keeps the edge names of the box: the beam runs along $x$,
# its depth is $y$, and the 1 m width of the plane-stress model is the $z$ extent of the slab. Two
# unstructured triangulations of 20 mm and 12.5 mm resolve the beam over its depth.

slab = load("cantilever_thickness_shape_optimization.step")
beam = slab.section((0, 0, 1), origin=(0, 0, 0.5))
edges = beam.boundaries
length, depth, limit, modulus, poisson, intensity = 1.0, 0.2, 0.5e-3, 70e9, 0.33, 1e6
meshes = {
    size: TriangularMesher(target_size=size).generate(beam) for size in (0.02, 0.0125)
}

fig = plots.figure(2, 1, size=(11, 6.5))
plots.geometry(
    slab,
    selection={
        "clamped root": slab.boundaries.x_min,
        "loaded edge": slab.boundaries.y_max,
        "moved by the design": slab.boundaries.y_min,
    },
    labels=False,
    camera=plots.Camera(elevation=50, azimuth=-78),
    title="Design space, 1 m x 0.2 m x 1 m (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[0.0125],
    groups=("all",),
    legend=False,
    title=f"Cross-section, 12.5 mm: {meshes[0.0125].cell_count} triangles",
    ax=fig[1],
)
plots.show()

# ## Design problem
#
# `FreeShape` takes the four nodal motions, one per Bernstein mode, and `ElasticShape` turns them
# into the equilibrium, the physical volume and the exact discrete derivative of both. The objective
# is the relative mass, the gradient is the shape derivative of the volume, and the inequalities
# collect the deflection of the loaded corner and the slope of the thickness at 101 stations; the
# sequential quadratic program keeps every design inside its box. One cached solve serves the
# objective, the gradient and the constraints of each design.

bernstein = lambda s, degree: np.stack(
    [comb(degree, i) * s**i * (1 - s) ** (degree - i) for i in range(degree + 1)],
    axis=-1,
)
stations = np.linspace(0.0, 1.0, 101)
aluminium = SmallStrainSolid(
    youngs_modulus=modulus,
    poisson_ratio=poisson,
    kinematics="plane_stress",
    thickness=1.0,
)
traction = lambda x, y: np.column_stack(
    (np.zeros_like(x), -intensity * (x / length) ** 4 * (1.0 - x / length))
)


def designed(mesh):
    """The baseline and the minimum-mass design of the beam on one mesh."""
    points = np.asarray(mesh.coordinates)
    nodes = np.arange(len(points))
    shape = FreeShape(
        mesh,
        modes=tuple(
            (
                nodes,
                np.column_stack(
                    (
                        np.zeros(len(nodes)),
                        (depth - points[:, 1])
                        * bernstein(points[:, 0] / length, 4)[:, mode],
                    )
                ),
            )
            for mode in range(1, 5)
        ),
    )
    design = ElasticShape(
        aluminium,
        shape,
        displacements=((edges.x_min, "x", 0.0), (edges.x_min, "y", 0.0)),
        tractions=((edges.y_max, traction),),
        linear_solver=SparseDirect(),
    )
    cached = lru_cache(maxsize=None)(
        lambda parameters: design.evaluate(np.asarray(parameters))
    )
    state = lambda parameters: cached(tuple(float(value) for value in parameters))
    corner = int(np.argmin(np.linalg.norm(points[:, :2] - [length, depth], axis=1)))
    deflection = lambda parameters: float(
        np.linalg.norm(state(parameters).displacement[corner])
    )
    optimum = SLSQPMinimizer(tolerance=1e-10, max_iterations=70)(
        np.zeros(4),
        lower=np.full(4, -1.2),
        upper=np.full(4, 0.9),
        value=lambda parameters: state(parameters).volume / (length * depth),
        gradient=lambda parameters: state(parameters).volume_gradient
        / (length * depth),
        gaps=lambda parameters: np.r_[
            1.0 - deflection(parameters) / limit,
            4.0 * bernstein(stations, 3) @ np.diff(np.r_[0.0, parameters]),
        ],
    )
    return {
        "mesh": mesh,
        "corner": corner,
        "baseline": state(np.zeros(4)),
        "optimal": state(optimum),
        "tip": deflection(np.zeros(4)),
        "tip_optimal": deflection(optimum),
        "parameters": np.asarray(optimum),
    }


runs = {size: designed(mesh) for size, mesh in meshes.items()}

# ## The undesigned beam against beam theory
#
# The deflection of the loaded corner of the uniform beam, and the volume and its gradient of the
# optimized design against the closed forms of the Bernstein thickness.

inertia = depth**3 / 12.0
slender = 5.0 / 756.0 * intensity * length**4 / (modulus * inertia)
shear = (
    intensity
    * length**2
    / (42.0 * (5.0 / 6.0) * modulus / (2.0 * (1.0 + poisson)) * depth)
)
print(
    f"Euler-Bernoulli tip deflection {1e3 * slender:.6f} mm, with the shear part {1e3 * shear:.6f} mm the sum is {1e3 * (slender + shear):.6f} mm"
)
print(
    f"{'mesh [mm]':>10s} {'triangles':>10s} {'tip deflection [mm]':>20s} {'minus the sum':>14s} {'volume [m³]':>12s} {'exact':>10s} {'gradient error [m³]':>20s}"
)
for size, run in runs.items():
    probe = run["optimal"]
    exact = length * depth * (1.0 - probe.parameters.sum() / 5.0)
    print(
        f"{1e3 * size:10.1f} {run['mesh'].cell_count:10d} {1e3 * run['tip']:20.6f} {1e3 * (run['tip'] - slender - shear):+14.6f} "
        f"{probe.volume:12.6f} {exact:10.6f} {np.max(np.abs(probe.volume_gradient + length * depth / 5.0)):20.2e}"
    )
print(
    f"the exact shape derivative of the volume is dV/dp_i = -V_0/5 = {-length * depth / 5.0:.6f} m³ for all four parameters"
)

# ## The optimized beam
#
# The relative mass, the deflection of the loaded corner against its limit, the four parameters and
# the relative thickness at five stations, for both meshes.

print(
    f"{'mesh [mm]':>10s} {'relative mass':>14s} {'corner [mm]':>12s} {'limit used':>11s} {'p_1 ... p_4':>44s} {'t(0), t(0.25), t(0.5), t(0.75), t(1)':>40s}"
)
for size, run in runs.items():
    thickness = (
        1.0 - bernstein(np.linspace(0.0, 1.0, 5), 4) @ np.r_[0.0, run["parameters"]]
    )
    print(
        f"{1e3 * size:10.1f} {run['optimal'].volume / (length * depth):14.6f} {1e3 * run['tip_optimal']:12.6f} "
        f"{run['tip_optimal'] / limit:11.6f} {np.array2string(run['parameters'], precision=6):>44s} {np.array2string(thickness, precision=4):>40s}"
    )
masses = [run["optimal"].volume / (length * depth) for run in runs.values()]
slopes = [
    np.max(
        np.diff(
            1.0
            - bernstein(np.linspace(0.0, 1.0, 1001), 4) @ np.r_[0.0, run["parameters"]]
        )
    )
    for run in runs.values()
]
print(
    f"the two meshes differ in the optimal mass by {abs(masses[0] - masses[1]):.5f} ({100 * abs(masses[0] - masses[1]) / masses[1]:.2f} % of it); "
    f"the thickness never grows along the beam (largest rise between 1001 stations {max(slopes):+.2e}) and its smallest value is "
    f"{min(np.min(1.0 - bernstein(np.linspace(0.0, 1.0, 1001), 4) @ np.r_[0.0, run['parameters']]) for run in runs.values()):.4f}"
)

# ## Figure
#
# Left: the elastic displacement on the optimized shape of the finer mesh; the load bends the thin
# free end down. Right: the relative thickness along the beam for both meshes against the undesigned
# beam, with the bound that the parameters impose at the free end.

fine = runs[0.0125]
fig = plots.figure(1, 2, size=(17, 4.6))
plots.heatmap(
    fine["optimal"].coordinates[:, 0],
    fine["optimal"].coordinates[:, 1],
    1e3 * np.linalg.norm(fine["optimal"].displacement, axis=1),
    triangles=np.asarray(fine["mesh"].cells),
    label="elastic displacement [mm]",
    contours=8,
    title="Minimum-mass shape, 12.5 mm mesh",
    ax=fig[0],
)
plots.line(
    stations,
    y={
        f"{1e3 * size:.1f} mm mesh": 1.0
        - bernstein(stations, 4) @ np.r_[0.0, run["parameters"]]
        for size, run in runs.items()
    },
    reference={"undesigned beam": np.ones_like(stations)},
    hlines={"bound t = 0.1": 0.1},
    xlabel="x / L",
    ylabel="relative thickness t",
    title="Thickness along the beam",
    legend="lower left",
    ax=fig[1],
)
plots.show()

# ## Going further
#
# More Bernstein modes, or a second group of modes on the upper edge, widen the design space; the
# declaration of the modes is the only thing that changes. `ElasticShape.minimize` solves the dual
# problem, the stiffest shape under a volume cap, with the adjoint compliance gradient instead of
# the volume gradient, and `MMAMinimizer` replaces the sequential quadratic program for many
# parameters.
