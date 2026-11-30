"""OneSimulation example: self-demagnetization of a cylindrical AlNiCo magnet (3D).
Requires the installed, activated OneSimulation runtime.

A cylindrical magnet is solved in three settings: shorted by a closed soft-iron yoke, where it works at
its remanence; free in air with the magnetization held rigid, where the central field of a uniformly
magnetized cylinder is known exactly and verifies the solver and the demagnetizing factor; and free in
air with the high recoil permeability of AlNiCo, the physical case, where the magnetization responds to
its own stray field and the working point slides further down still. The field is the magnetic vector
potential with edge elements and the Coulomb gauge, the remanence a permanent-magnet source and the
recoil permeability a region-wise linear permeability.
"""

# # Self-demagnetization of a cylindrical AlNiCo magnet
#
# A permanent magnet does not keep its remanence once it stands on its own. The poles at its ends drive
# a field *inside* the magnet that opposes its own magnetization, so the working point slides from the
# remanence $B_r$ down the second quadrant of the hysteresis loop. How far it slides is decided by the
# shape and by the slope of that curve: a long thin magnet keeps almost all of its induction, a flat
# disc almost none. That is why a magnet is shipped with a soft-iron keeper, and why the catalogue value
# $B_r$ is measured in a closed magnetic circuit.
#
# The magnet is a cylinder of radius $R=2.5$ mm magnetized along its axis, of length $L=5$, 10 or 20 mm.
# The field solves
#
# $$\nabla\times\mathbf H=\mathbf 0,\qquad \mathbf B=\nabla\times\mathbf A,\qquad
#   \nabla\cdot\mathbf A=0,\qquad \mathbf B=\mu_0\mu_\mathrm{rec}\mathbf H+\mathbf B_r
#   \ \text{in the magnet},$$
#
# with the remanence $\mathbf B_r=1.2\,\mathrm{T}\,\hat{\mathbf z}$. **The demagnetization curve is
# taken as the straight line** from the remanence $B_r=1.2$ T to the coercivity $H_{cB}=50$ kA/m, the
# values of a cast AlNiCo 5 alloy (R. J. Parker, *Advances in Permanent Magnetism*, Wiley 1990, Ch. 3).
# Its slope is the recoil permeability
#
# $$\mu_\mathrm{rec}=\frac{B_r}{\mu_0H_{cB}}=\frac{1.2\ \mathrm T}{\mu_0\cdot 50\ \mathrm{kA/m}}=19.1,$$
#
# the unusually high recoil permeability of the AlNiCo family, and precisely the reason why AlNiCo
# demagnetizes so easily: a magnet whose second quadrant is this flat loses most of its induction as
# soon as a little demagnetizing field appears. Modern rare-earth magnets have $\mu_\mathrm{rec}$ close
# to one and behave quite differently in the same shape. The susceptibility that goes with that slope,
# $\chi=\mu_\mathrm{rec}-1=18.1$, is also what makes the familiar textbook estimate of the working point
# inapplicable here, and the notebook adds a second material setting to keep the comparison honest.
#
# | region | law |
# |---|---|
# | `magnet`, physical case | $\mathbf B=\mu_0\mu_\mathrm{rec}\mathbf H+\mathbf B_r$, $\mu_\mathrm{rec}=19.1$, $B_r=1.2$ T |
# | `magnet`, verification run | $\mathbf B=\mu_0\mathbf H+\mathbf B_r$, rigid magnetization, $\chi=0$ |
# | `yoke` (only in the shorted circuit) | soft iron, $\mu_r=560$ and 4000 |
# | air | vacuum, $\mu_0$ |
# | `outer` (the ball of air) | $\mathbf n\times\mathbf A=\mathbf 0$ |
#
# The air balls of 40 and 60 mm radius, the three magnets and the yoke, a second leg of the same
# cross-section 10 mm away joined to the first by two half-torus arcs, come from the CAD files
# `alnico_cylinder_self_demagnetization.step`, `..._wide.step`, `..._magnet_<length>.step` and
# `..._yoke.step`, written by `alnico_cylinder_self_demagnetization_geometry.py` with the CAD objects of
# OneSimulation.
#
# **Reference.** *(i) Closed circuit.* Around the shorted circuit
# $\oint\mathbf H\cdot\mathrm d\mathbf l=0$; as the permeability of the yoke grows, its share of the
# magnetic potential vanishes, the magnet works at $\mathbf H\to\mathbf 0$ and its induction approaches
# the remanence $B_r=1.2$ T.
#
# *(ii) Verification: the rigidly magnetized cylinder.* Hold the magnetization frozen at
# $\mathbf M=M\hat{\mathbf z}$ with $\mu_0M=B_r$ — the limit $\mu_\mathrm{rec}=1$, susceptibility
# $\chi=0$ — and the field of the cylinder is known in closed form. Integrating the surface pole density
# of the two end faces gives on the axis at the centre
# $B_z=\mu_0M\,(L/2)/\sqrt{(L/2)^2+R^2}$, that is $H=-N_cM$ with the central (ballistic) demagnetizing
# factor
#
# $$N_c=1-\frac{L/2}{\sqrt{(L/2)^2+R^2}},\qquad\text{so}\qquad
#   B=(1-N_c)B_r,\qquad H=-\frac{N_cB_r}{\mu_0}.$$
#
# This is exact, not an estimate, because uniform magnetization is here an assumption that holds by
# construction. Each of the three cylinders is therefore solved a second time with the permeability of
# the magnet set to $\mu_0$ exactly, and **those runs are the quantitative check** of the solver, of the
# edge-element discretization and of the demagnetizing factor.
#
# *(iii) The physical magnet.* AlNiCo has $\chi=18.1$, and a body of that susceptibility does not stay
# uniformly magnetized: every part of it responds to the stray field of every other part, the
# magnetization thins out towards the ends, and the field inside is no longer the uniform $-N_cM$. The
# demagnetizing factor that would reproduce the central field is itself a function of the
# susceptibility, $N(\chi)$, and that dependence is exactly what D.-X. Chen, J. A. Brug and
# R. B. Goldfarb, *IEEE Trans. Magn.* **27**, 3601, 1991, tabulate for cylinders. Combining the
# uniform-magnetization load line $B=-\mu_0(1-N_c)H/N_c$ with the demagnetization line
# $B=B_r+\mu_0\mu_\mathrm{rec}H$ would give the familiar estimate
# $B=(1-N_c)B_r/[1+N_c(\mu_\mathrm{rec}-1)]$, but that feeds a $\chi\to0$ factor into a $\chi=18.1$
# body, so it is not a reference this case can be held to. The AlNiCo runs are reported as the
# **physical result**, measured against the exact $\chi=0$ working point of the same shape, together
# with the effective factor $N_\mathrm{eff}=-\mu_0H/(B-\mu_0H)$ read back from the solution. The
# graphical load-line construction itself is in J. M. D. Coey, *Magnetism and Magnetic Materials*,
# Cambridge 2010, §2.2.4.

import numpy as np
from onesim.cad.d2 import Plane
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, regionwise
from onesim.meshing import LocalRefinement, TetrahedralMesher
from onesim.meshing.quality import quality
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Nedelec
from onesim.numerics.linear import SparseDirect
from onesim.physics.magnetostatics import (
    CoulombGauge,
    MagneticInsulation,
    MagneticVectorPotential,
    Magnetostatics,
    PermanentMagnet,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

mu0, radius, remanence, coercivity = VACUUM_PERMEABILITY, 2.5e-3, 1.2, 50e3
recoil = remanence / (mu0 * coercivity)
lengths = (5, 10, 20)
print(
    f"straight demagnetization line from B_r = {remanence:.1f} T to H_cB = {coercivity / 1e3:.0f} kA/m: "
    f"recoil permeability mu_rec = {recoil:.2f}, susceptibility chi = {recoil - 1:.2f}"
)

# ## Geometry and mesh
#
# `load` reads the air balls with their named outer face, the three magnets and the yoke. The tetrahedra
# are 1 mm in the magnet, 1.35 mm in the yoke and grow to 9 mm towards the outer boundary; the ball of
# 60 mm radius is the check that the boundary is far enough away.

balls = {
    40: load("alnico_cylinder_self_demagnetization.step"),
    60: load("alnico_cylinder_self_demagnetization_wide.step"),
}
magnets = {
    length: load(f"alnico_cylinder_self_demagnetization_magnet_{length}.step").named(
        "magnet"
    )
    for length in lengths
}
yoke = load("alnico_cylinder_self_demagnetization_yoke.step").named("yoke")
cell_size = {"magnet": 0.0008, "yoke": 0.00135}
grid = lambda parts, outer: TetrahedralMesher(
    target_size=0.009,
    grading=0.38,
    embedded_regions=parts,
    refinements=tuple(
        LocalRefinement(region=part, target_size=cell_size[part.name]) for part in parts
    ),
).generate(balls[outer])
meshes = {("free", length, 40): grid((magnets[length],), 40) for length in lengths}
meshes[("free", 10, 60)] = grid((magnets[10],), 60)
meshes[("yoke", 10, 40)] = grid((magnets[10], yoke), 40)

view = plots.Camera(elevation=22, azimuth=-62)
fig = plots.figure(1, 2, size=(14, 6))
plots.geometry(
    [magnets[10].named("AlNiCo magnet"), yoke.named("soft-iron yoke")],
    labels=False,
    camera=view,
    title="The 10 mm magnet shorted by the closed yoke",
    ax=fig[0],
)
plots.mesh(
    meshes[("yoke", 10, 40)],
    cell_values=1e3 * np.cbrt(quality(meshes[("yoke", 10, 40)])["size"]),
    plane=((0.0, 1e-6, 0.0), (0.0, -1.0, 0.0)),
    label="cell size [mm]",
    camera=plots.Camera(elevation=5, azimuth=-90),
    title=f"{meshes[('yoke', 10, 40)].cell_count} tetrahedra, cut through the axis",
    ax=fig[1],
)
plots.show()

# ## Model
#
# `PermanentMagnet` carries the remanence $\mathbf B_r$ on the embedded magnet region, so the
# magnetization follows the cells of the magnet, and `regionwise` gives that same region its
# permeability, the yoke $\mu_0\mu_r$ and everything else $\mu_0$. Together they are the straight law
# $\mathbf B=\mu_0\mu_\mathrm{rec}\mathbf H+\mathbf B_r$. The last entry of each configuration key is
# precisely that $\mu_\mathrm{rec}$: `recoil` for the AlNiCo magnet, and `1.0` for the verification
# runs, where the magnet is magnetically indistinguishable from air and its magnetization therefore
# cannot respond to the stray field at all. Nine linear solves in all: first-order edge elements, the
# Coulomb gauge and a sparse direct factorization.

numerics = Numerics(
    spatial=FiniteElement(element=Nedelec(order=1), quadrature_order=3),
    linear_solver=SparseDirect(),
)
permeability = lambda length, magnet, relative: regionwise(
    ((magnets[length], magnet * mu0), (yoke, relative * mu0)), default=mu0, unit="H/m"
)
declare = lambda key: Magnetostatics(
    domain=balls[key[2]].volume,
    permeability=permeability(key[1], key[4], key[3]),
    formulation=MagneticVectorPotential(gauge=CoulombGauge()),
    magnets=(PermanentMagnet(region=magnets[key[1]], remanence=(0.0, 0.0, remanence)),),
)
solve = lambda key, model: Simulation(
    problem=Problem(
        name="AlNiCo magnet",
        geometry=balls[key[2]],
        physics=(model,),
        boundary_conditions=(
            MagneticInsulation(boundary=balls[key[2]].boundaries.outer, physics=model),
        ),
    ),
    mesh=meshes[key[:3]],
    numerics=numerics,
).solve_stationary()

runs = {}
for key in (
    ("yoke", 10, 40, 560.0, recoil),
    ("yoke", 10, 40, 4000.0, recoil),
    *(("free", length, 40, 1.0, 1.0) for length in lengths),
    *(("free", length, 40, 1.0, recoil) for length in lengths),
    ("free", 10, 60, 1.0, recoil),
):
    model = declare(key)
    runs[key] = (solve(key, model), model)
print(
    "configuration                                                             tetrahedra"
)
for key in runs:
    print(
        f"{key[0]:>5s}, L = {key[1]:2d} mm, air ball {key[2]:2d} mm, yoke mu_r = {key[3]:6.0f}, magnet mu_rec = {key[4]:5.2f} {meshes[key[:3]].cell_count:9d}"
    )

# ## Results
#
# The axial induction and the axial field strength at the centre of the magnet, in four blocks: the
# closed circuit, where the magnet must sit at its remanence; the **verification**, the three rigidly
# magnetized cylinders against the exact closed-form working point $(1-N_c)B_r$, $-N_cB_r/\mu_0$; the
# **physical result**, the same three shapes with the AlNiCo recoil permeability, reported against that
# same $\chi=0$ working point and with the effective demagnetizing factor read back from the solution;
# and the boundary and mesh study.

centre = {
    key: np.array(
        [
            result.field(model.magnetic_flux_density).evaluate(np.zeros((1, 3)))[0, 2],
            result.field(model.magnetic_field_strength).evaluate(np.zeros((1, 3)))[
                0, 2
            ],
        ]
    )
    for key, (result, model) in runs.items()
}
factor = lambda length: 1 - (length / 2) / np.hypot(length / 2, radius)
rigid = lambda n: ((1 - n) * remanence, -n * remanence / mu0)
print("closed circuit, shorted by the yoke, L = 10 mm:")
for relative in (560.0, 4000.0):
    flux, strength = centre[("yoke", 10, 40, relative, recoil)]
    print(
        f"  yoke mu_r = {relative:6.0f}: B_z = {flux:.4f} T, {100 * (flux / remanence - 1):+.2f} % of the remanence 1.2 T; H_z = {strength / 1e3:+9.3f} kA/m"
    )
print(
    "VERIFICATION, rigid magnetization (mu_rec = 1, chi = 0), where the closed form is exact:"
)
print(
    "  L/D     N_c      B_z [T]   (1-N_c) B_r [T]   deviation      H_z [kA/m]   -N_c B_r/mu0 [kA/m]   deviation"
)
for length in lengths:
    flux, strength = centre[("free", length, 40, 1.0, 1.0)]
    exact_flux, exact_strength = rigid(factor(length * 1e-3))
    print(
        f"{length / 5:6.1f} {factor(length * 1e-3):8.5f} {flux:11.4f} {exact_flux:17.4f} {100 * (flux / exact_flux - 1):+10.2f} % {strength / 1e3:14.3f} {exact_strength / 1e3:21.3f} {100 * (strength / exact_strength - 1):+10.2f} %"
    )
print(
    f"PHYSICAL RESULT, AlNiCo free in air (mu_rec = {recoil:.2f}, chi = {recoil - 1:.2f}), against that same chi = 0 working point:"
)
print(
    "  L/D    B_z [T]  share of (1-N_c) B_r     H_z [kA/m]  share of -N_cB_r/mu0     N_eff(chi = 18.1)      N_c(chi = 0)"
)
for length in lengths:
    flux, strength = centre[("free", length, 40, 1.0, recoil)]
    exact_flux, exact_strength = rigid(factor(length * 1e-3))
    print(
        f"{length / 5:6.1f} {flux:10.4f} {100 * flux / exact_flux:19.1f} % {strength / 1e3:14.3f} {100 * strength / exact_strength:19.1f} % {-mu0 * strength / (flux - mu0 * strength):21.5f} {factor(length * 1e-3):17.5f}"
    )
wide, narrow = (
    centre[("free", 10, 60, 1.0, recoil)],
    centre[("free", 10, 40, 1.0, recoil)],
)
print(
    f"boundary and mesh study at L = 10 mm: 40 mm ball, {meshes[('free', 10, 40)].cell_count} tetrahedra: B_z = {narrow[0]:.4f} T, H_z = {narrow[1] / 1e3:.3f} kA/m; "
    f"60 mm ball, {meshes[('free', 10, 60)].cell_count} tetrahedra: B_z = {wide[0]:.4f} T, H_z = {wide[1] / 1e3:.3f} kA/m "
    f"({100 * (wide[0] / narrow[0] - 1):+.2f} % and {100 * (wide[1] / narrow[1] - 1):+.2f} %)"
)
print(
    f"self-demagnetization: free in air the 10 mm AlNiCo magnet keeps {100 * narrow[0] / centre[('yoke', 10, 40, 4000.0, recoil)][0]:.1f} % of the induction it carries in the closed circuit, "
    f"and {100 * narrow[0] / centre[('free', 10, 40, 1.0, 1.0)][0]:.1f} % of what the same shape would carry with its magnetization held rigid"
)

# ## Figure
#
# Left: the induction along the axis of the magnet, shorted, rigid and free for the three aspect ratios,
# against the remanence. Middle: the verification, the three load lines of the shape crossing the nearly
# horizontal $\chi=0$ material line $B=B_r+\mu_0H$, with the computed and the closed-form working points
# on top of each other. Right: the physical case, the same three load lines and the flat AlNiCo
# demagnetization line, with the computed working points; note the field strength axis, six times
# shorter than in the middle panel. Those points sit exactly on the material line — the constitutive law
# $B=\mu_0\mu_\mathrm{rec}H+B_r$ holds in every cell — but not at its crossing with the load line, and
# that offset is the $\chi$ dependence of the demagnetizing factor, not an error: the load line drawn
# here is the one of a uniformly magnetized cylinder, which a body of $\chi=18.1$ is not.

relative_position = np.linspace(-0.48, 0.48, 121)
profile = (
    lambda key: runs[key][0]
    .field(runs[key][1].magnetic_flux_density)
    .evaluate(
        np.column_stack(
            (np.zeros(121), np.zeros(121), relative_position * key[1] * 1e-3)
        )
    )[:, 2]
)
load_line = lambda strength: {
    f"load line, L/D = {length // 5}": -mu0
    * (1 - factor(length * 1e-3))
    / factor(length * 1e-3)
    * strength
    for length in lengths
}
rigid_strength, line_strength = np.linspace(-300e3, 0.0, 241), np.linspace(
    -coercivity, 0.0, 241
)
fig = plots.figure(1, 3, size=(19, 5.6))
plots.line(
    y={
        "shorted by the yoke, L = 10 mm": (
            10 * relative_position,
            profile(("yoke", 10, 40, 4000.0, recoil)),
        ),
        "rigid magnetization, L = 10 mm": (
            10 * relative_position,
            profile(("free", 10, 40, 1.0, 1.0)),
        ),
        **{
            f"AlNiCo free in air, L = {length} mm": (
                length * relative_position,
                profile(("free", length, 40, 1.0, recoil)),
            )
            for length in lengths
        },
    },
    hlines={"remanence 1.2 T": remanence},
    ylimits=(0.0, 1.9),
    xlabel="axial position in the magnet [mm]",
    ylabel="axial induction B_z [T]",
    title="Induction along the axis of the magnet",
    ax=fig[0],
)
plots.line(
    rigid_strength / 1e3,
    {"rigid material line B = B_r + mu0 H": remanence + mu0 * rigid_strength},
    reference=load_line(rigid_strength),
    points={
        "working point, simulation": (
            [centre[("free", length, 40, 1.0, 1.0)][1] / 1e3 for length in lengths],
            [centre[("free", length, 40, 1.0, 1.0)][0] for length in lengths],
        ),
        "working point, closed form": (
            [rigid(factor(length * 1e-3))[1] / 1e3 for length in lengths],
            [rigid(factor(length * 1e-3))[0] for length in lengths],
        ),
    },
    ylimits=(0.0, 1.3),
    legend="upper left",
    xlabel="field strength H_z [kA/m]",
    ylabel="induction B_z [T]",
    title="Verification: rigid magnetization, chi = 0",
    ax=fig[1],
)
plots.line(
    line_strength / 1e3,
    {"AlNiCo demagnetization line": remanence + mu0 * recoil * line_strength},
    reference=load_line(line_strength),
    points={
        "working point, simulation": (
            [centre[("free", length, 40, 1.0, recoil)][1] / 1e3 for length in lengths],
            [centre[("free", length, 40, 1.0, recoil)][0] for length in lengths],
        )
    },
    hlines={"remanence 1.2 T": remanence},
    ylimits=(0.0, 1.3),
    legend="upper left",
    xlabel="field strength H_z [kA/m]",
    ylabel="induction B_z [T]",
    title="Physical case: AlNiCo, chi = 18.1",
    ax=fig[2],
)
plots.show()

# ## Figure: the stray field
#
# The induction in the plane through the axis of the magnet and the second leg of the yoke. The closed yoke
# carries the flux round and leaves almost no field inside the magnet; without it the flux closes through
# the air and the field inside the magnet points against the magnetization.

plane = Plane(origin=(0.0, 1e-6, 0.0), normal=(0, 1, 0))
fig = plots.figure(1, 2, size=(18, 6))
for index, (key, title, ceiling) in enumerate(
    (
        (("yoke", 10, 40, 4000.0, recoil), "Shorted by the yoke", 1.3),
        (("free", 10, 40, 1.0, recoil), "AlNiCo free in air", 0.45),
    )
):
    plots.section(
        runs[key][0].field(runs[key][1].magnetic_flux_density),
        plane=plane,
        component=lambda B, position: np.linalg.norm(B, axis=1),
        limits=(0.0, ceiling),
        contours=13,
        subdivisions=2,
        label="|B| [T]",
        xlimits=(-0.022, 0.022),
        ylimits=(-0.018, 0.018),
        length_unit="mm",
        xlabel="x [mm]",
        ylabel="z [mm]",
        title=title,
        ax=fig[index],
    )
plots.show()

# ## Going further
#
# Add more lengths in `alnico_cylinder_self_demagnetization_geometry.py` and the working point sweeps the
# whole line. Two mechanisms are at work and the two sets of runs separate them: the shape, through the
# demagnetizing factor of the rigid cylinder, and the material, through the susceptibility that lets the
# magnetization follow its own stray field. Raising the coercivity at the same remanence flattens the
# recoil permeability and switches the second mechanism off: a modern NdFeB magnet with $B_r=1.2$ T and
# $H_{cB}=900$ kA/m has $\mu_\mathrm{rec}=1.06$, $\chi=0.06$, and the same cylinder then lands on the
# verification runs above, at $(1-N_c)B_r$, almost immune to its own stray field. To go after the shape
# instead, a stepped or tapered pole piece, or a second magnet facing it, changes $N_c$; and to put the
# $\chi$ dependence itself on a chart, sweep `recoil` at a fixed length and plot
# $N_\mathrm{eff}$ against $\chi$ for the tabulated cylinder curves.
