"""OneSimulation example: a cantilever beam with a channel section - section properties, deflection, twist and natural frequencies.
Requires the installed, activated OneSimulation runtime.

A 2 m steel cantilever with a lipless channel section is read from a STEP file. Its cross-section is cut and
meshed, and the section properties - area, second moments, torsion constant from the warping function and the
shear centre - are computed on it. They feed a 3D beam model, which gives the tip deflection and twist under two
end loads, the torsional shear stress, and the natural frequencies, compared with Euler-Bernoulli and Saint-Venant theory.
"""

# # Cantilever beam with a channel section
#
# A channel is symmetric about one axis only. Its shear centre - the point through which a transverse load bends the beam without
# twisting it - lies outside the section, behind the web. A load through the centroid parallel to the web therefore also twists the
# beam, and the bending perpendicular to the axis of symmetry is coupled with torsion in the vibrations.
#
# The beam is 2 m long, clamped at one end, steel ($E=210$ GPa, $G=81$ GPa, $\rho=7850$ kg/m³), with a lipless channel of 140 mm height,
# 60 mm flange width and 4 mm wall. Two load cases at the free end, 1 kN each:
#
# | case | load at the free end | effect |
# |---|---|---|
# | A | along the axis of symmetry $x$ | bending in the plane of symmetry, no twist |
# | B | along the web $y$, through the centroid | bending about the strong axis and twist, torque $P\,e$ about the shear centre |
#
# The beam comes from the CAD file `channel_cantilever_beam.step`, written by `channel_cantilever_beam_geometry.py` with the CAD objects of
# OneSimulation. The section is its cut at mid-length; the beam model follows its centre line with 20 elements.
#
# **Reference.** Euler-Bernoulli bending and Saint-Venant torsion of a cantilever (S. P. Timoshenko and J. M. Gere, *Mechanics of Materials*; W. C. Young and R. G. Budynas,
# *Roark's Formulas for Stress and Strain*, 7th ed., tables 8.1 and 10.1): tip deflection $PL^3/(3EI)$, twist $TL/(GJ)$ under the torque $T$; natural frequencies
# $f_k=\frac{(\beta_kL)^2}{2\pi L^2}\sqrt{EI/(\rho A)}$ with $\beta_kL=1.8751,\ 4.6941$ for bending and $f_k=\frac{2k-1}{4L}\sqrt{GJ/(\rho I_p)}$ for torsion, $I_p$ the polar moment
# about the axis of rotation. The section values are compared with the thin-walled formulas $J=(2b+h)t^3/3$ and $e=3b^2/(6b+h)$ for the centre-line dimensions $b$, $h$
# (W. D. Pilkey, *Formulas for Stress, Strain, and Structural Matrices*). Restrained warping at the clamp, which the Saint-Venant beam neglects, would stiffen
# the beam against the twist.

import numpy as np
from onesim.cad.exchange import load
from onesim.meshing import TriangularMesher
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import SparseDirect, SparseSymmetricEigenSolver
from onesim.physics.solid_mechanics import (
    FrameMember,
    SpatialFrame,
    frame_modes,
    section_properties,
)
from onesim.physics.solid_mechanics.elasticity.numerics.spatial_frame import (
    assemble_frame,
)
from onesim.visualization import plots, theme

theme.set()

E, G, density, length, load_size, elements = 210e9, 81e9, 7850.0, 2.0, 1000.0, 20

# ## Geometry and section
#
# `section` cuts the beam at mid-length; quadratic triangles of 1.5 mm across the 4 mm wall. `section_properties` integrates area and second
# moments and solves the warping function for the torsion constant and the shear centre.

beam = load("channel_cantilever_beam.step")
section = beam.section((0, 0, 1), origin=(0, 0, length / 2))
mesh = TriangularMesher(target_size=0.0015).generate(section)
props = section_properties(
    mesh, spatial=FiniteElement(element=Lagrange(order=2)), linear_solver=SparseDirect()
)
offset = props.shear_centre[0] - props.centroid[0]

fig = plots.figure(1, 2, size=(14, 6.5))
plots.geometry(
    beam,
    selection={"channel": beam.boundaries.all},
    labels=False,
    camera=plots.Camera(elevation=20, azimuth=-60),
    title="Channel beam, 2 m (STEP)",
    ax=fig[0],
)
plots.mesh(
    mesh,
    groups=("all",),
    legend=False,
    title=f"Section at mid-length: {mesh.cell_count} quadratic triangles",
    ax=fig[1],
)
plots.show()

t, b, h = 0.004, 0.058, 0.136
print(
    f"area {props.area * 1e4:.3f} cm², I_x {props.second_moments[0] * 1e8:.1f} cm⁴ (strong axis), I_y {props.second_moments[1] * 1e8:.2f} cm⁴"
)
print(
    f"torsion constant J {props.torsion_constant * 1e8:.4f} cm⁴ (thin-walled {(2 * b + h) * t**3 / 3 * 1e8:.4f})"
)
print(
    f"shear centre {1e3 * abs(props.shear_centre[0] - t / 2):.2f} mm behind the web centre line (thin-walled {1e3 * 3 * b**2 / (6 * b + h):.2f}); "
    f"distance from the centroid e = {1e3 * abs(offset):.2f} mm"
)

# ## Beam model
#
# The members run along $z$ through the centroids; their local $y$ axis is the axis of symmetry $x$ of the section, so the section values enter
# as `bending_inertia_y` = $I_x$ and `bending_inertia_z` = $I_y$. In this beam model the members bend about the shear-centre line, so a load through the
# centroid is a force there plus the torque $P\,e$ about the beam axis.

joints = np.array([[0.0, 0.0, length * k / elements] for k in range(elements + 1)])
member = dict(
    youngs_modulus=E,
    shear_modulus=G,
    area=props.area,
    bending_inertia_y=props.second_moments[0],
    bending_inertia_z=props.second_moments[1],
    torsion_constant=props.torsion_constant,
    local_y=(1.0, 0.0, 0.0),
)
frame = lambda shear_centre: SpatialFrame(
    joints=joints,
    members=tuple(
        FrameMember(
            name=f"member {k}", start=k, end=k + 1, shear_centre=shear_centre, **member
        )
        for k in range(elements)
    ),
)
clamp = [(0, dof, 0.0) for dof in ("x", "y", "z", "rx", "ry", "rz")]
cases = {
    "A": frame(None).solve(
        assembly=assemble_frame,
        linear_solver=SparseDirect(),
        supports=clamp,
        forces={elements: (load_size, 0.0, 0.0)},
    ),
    "B": frame(None).solve(
        assembly=assemble_frame,
        linear_solver=SparseDirect(),
        supports=clamp,
        forces={elements: (0.0, load_size, 0.0)},
        moments={elements: (0.0, 0.0, -offset * load_size)},
    ),
}

# ## Deflection, twist and shear stress
#
# Tip displacement and twist against the beam formulas. In case B the centroid moves by the deflection of the shear-centre line plus the twist times $e$.
# The torsional shear stress of the torque follows from the warping solution of the section.

deflection_a, deflection_b = load_size * length**3 / (
    3 * E * props.second_moments[1]
), load_size * length**3 / (3 * E * props.second_moments[0])
twist = offset * load_size * length / (G * props.torsion_constant)
print(
    f"case A: tip deflection {1e3 * cases['A'].displacement[elements][0]:.4f} mm, Euler-Bernoulli {1e3 * deflection_a:.4f} mm; twist {cases['A'].rotation[elements][2]:.1e} rad"
)
print(
    f"case B: tip deflection of the shear-centre line {1e3 * cases['B'].displacement[elements][1]:.4f} mm, Euler-Bernoulli {1e3 * deflection_b:.4f} mm"
)
print(
    f"        twist {cases['B'].rotation[elements][2]:.5f} rad, Saint-Venant {-twist:.5f} rad; centroid displacement {1e3 * (cases['B'].displacement[elements][1] + abs(cases['B'].rotation[elements][2]) * abs(offset)):.3f} mm"
)
shear = np.linalg.norm(props.torsion_shear(abs(offset) * load_size), axis=1)
print(
    f"torsional shear stress of the torque {abs(offset) * load_size:.1f} N m: largest {shear.max() / 1e6:.1f} MPa, thin-walled estimate T t / J = {abs(offset) * load_size * t / props.torsion_constant / 1e6:.1f} MPa"
)
print(
    f"bending stress at the clamp, case B: {load_size * length * (h / 2 + t / 2) / props.second_moments[0] / 1e6:.1f} MPa"
)

# ## Natural frequencies
#
# `frame_modes` with the consistent mass of the members. Without the shear-centre offset the bending modes in the two planes and the torsional modes are
# independent and have the closed forms; with the offset the mass of the section rotates about the shear centre, and the bending along the web couples with the twist.

solver = SparseSymmetricEigenSolver()
plain = frame_modes(
    frame(None),
    supports=clamp,
    density=density,
    mode_count=8,
    target_frequency=0.0,
    eigensolver=solver,
)
coupled = frame_modes(
    frame((offset, 0.0)),
    supports=clamp,
    density=density,
    mode_count=8,
    target_frequency=0.0,
    eigensolver=solver,
)
beam_frequency = (
    lambda beta, inertia: beta**2
    / (2 * np.pi * length**2)
    * np.sqrt(E * inertia / (density * props.area))
)
torsion_frequency = (
    lambda k: (2 * k - 1)
    / (4 * length)
    * np.sqrt(
        G
        * props.torsion_constant
        / (density * (props.second_moments[0] + props.second_moments[1]))
    )
)
closed = sorted(
    [
        (
            "bending along the axis of symmetry",
            beam_frequency(beta, props.second_moments[1]),
        )
        for beta in (1.875104, 4.694091)
    ]
    + [("bending along the web", beam_frequency(1.875104, props.second_moments[0]))]
    + [("torsion", torsion_frequency(k)) for k in (1, 2, 3)],
    key=lambda item: item[1],
)
print(
    "mode   closed form [Hz]   kind                                   beam model without offset [Hz]   with offset [Hz]"
)
for k, (kind, value) in enumerate(closed):
    print(
        f"{k + 1:4d} {value:16.3f}   {kind:38s} {np.sort(plain.frequencies)[k]:26.3f} {np.sort(coupled.frequencies)[k]:18.3f}"
    )

# ## Figure
#
# The twist and the deflection along the beam in case B, and the natural frequencies of the beam with and without the shear-centre offset against the closed forms.

z = joints[:, 2]
fig = plots.figure(1, 2, size=(16, 6.5))
plots.line(
    z,
    {
        "twist, case B (beam model)": cases["B"].rotation[:, 2],
        "deflection x 30, case B (beam model)": 30 * cases["B"].displacement[:, 1],
    },
    reference={
        "Saint-Venant twist": -offset * load_size * z / (G * props.torsion_constant),
        "Euler-Bernoulli deflection x 30": 30
        * load_size
        * z**2
        * (3 * length - z)
        / (6 * E * props.second_moments[0]),
    },
    xlabel="position along the beam z [m]",
    ylabel="twist [rad], deflection x 30 [m]",
    title="Twist and deflection along the beam, case B",
    legend="upper left",
    ax=fig[0],
)
plots.bars(
    [f"{k + 1}: {kind}" for k, (kind, _) in enumerate(closed)],
    {
        "closed form": [v for _, v in closed],
        "beam, no offset": list(np.sort(plain.frequencies)[:6]),
        "beam, shear-centre offset": list(np.sort(coupled.frequencies)[:6]),
    },
    horizontal=True,
    ylabel="frequency [Hz]",
    title="Natural frequencies",
    ax=fig[1],
)
plots.show()

# ## Going further
#
# Load the beam through its shear centre - the force alone, without the torque - and the twist vanishes. Cut the section of another profile from its STEP file:
# the same lines give its section properties and beam model.
