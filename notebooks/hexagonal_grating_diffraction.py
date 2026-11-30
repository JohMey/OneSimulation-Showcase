"""OneSimulation example: a hexagonal grating of metal bosses in the near infrared (3D).
Requires the installed, activated OneSimulation runtime.

Hemispheres of 0.25 um radius sit on a flat conductor in a hexagonal pattern. One rhombic primitive cell,
read from a STEP file, is solved in 3D with Nedelec elements, two Bloch-periodic pairs and a Floquet port
for light arriving 60 degrees off the normal between 0.90 and 1.10 um, in both polarizations. The power of
every diffraction order is compared with the Rayleigh condition that predicts where an order disappears,
with the perfect mirror of a flat floor, and with the power balance of the lossless grating.
"""

# # A hexagonal grating of metal bosses
#
# A flat metal mirror sends light back in one direction. Press a regular pattern of small bumps into it,
# with a period comparable to the wavelength, and the mirror becomes a grating: the light leaves in a
# handful of discrete directions, and how much goes into each of them depends on the wavelength and on
# the polarization. Here the bumps are hemispheres of radius $a=0.25\ \mu$m on a perfect conductor,
# arranged hexagonally with a Voronoi cell of side $0.5\ \mu$m, so that neighbouring bosses are
# $\sqrt3\cdot0.5=0.866\ \mu$m apart.
#
# A hexagonal array is not a square one, so its unit cell is not a box. The *rhombic primitive cell*
# spanned by the two lattice vectors
#
# $$\mathbf a_1=\big(0,\,-\tfrac{\sqrt3}{2}\big)\ \mu\mathrm{m},\qquad
#   \mathbf a_2=\big(\tfrac34,\,\tfrac{\sqrt3}{4}\big)\ \mu\mathrm{m}\qquad(120^\circ\ \text{apart})$$
#
# holds exactly one hemisphere and has one pair of opposite faces per lattice direction, which is what the
# two periodic conditions need. The field obeys the time-harmonic Maxwell equation
#
# $$\nabla\times\big(\mu_r^{-1}\nabla\times\mathbf E\big)-k_0^2\,\varepsilon_r\,\mathbf E=0$$
#
# in the air above the conductor. A plane wave arrives at $60^\circ$ to the surface normal and
# $12^\circ$ to the $x$ axis, so its tangential wave vector is
# $\mathbf k_t=k_0\sin60^\circ(\cos12^\circ,\sin12^\circ)$, and the Bloch condition
# $\mathbf E(\mathbf r+\mathbf a_j)=\mathbf E(\mathbf r)\,e^{\mathrm i\mathbf k_t\cdot\mathbf a_j}$
# carries that phase from one face of the cell to the opposite one. Above the bosses the reflected field
# is a sum of plane-wave orders $(m,n)$ with the tangential wave vectors
# $\mathbf k_t+m\mathbf g_1+n\mathbf g_2$, where $\mathbf g_i$ is the reciprocal lattice of
# $\mathbf a_1,\mathbf a_2$; each order carries a TE and a TM wave.
#
# | face | condition |
# |---|---|
# | `u1min` ↔ `u1max` | Bloch periodic, translation $\mathbf a_1$, wave vector $\mathbf k_t$ |
# | `u2min` ↔ `u2max` | Bloch periodic, translation $\mathbf a_2$, wave vector $\mathbf k_t$ |
# | `metal` (floor and hemisphere) | perfect electric conductor |
# | `top` | Floquet port, all orders radiate, the specular one is fed |
#
# The cell comes from `hexagonal_grating_diffraction.step`, the tall control cell and the cell with a flat
# floor from `..._tall.step` and `..._flat.step`, all drawn in micrometres by
# `hexagonal_grating_diffraction_geometry.py` with the CAD objects of OneSimulation; `scaled` brings the
# mesh to metres. The air above the bosses is only 0.7 um high: the Floquet port carries the evanescent
# orders as well, so the port may sit close to the structure, and the 3 um cell checks that.
#
# **Reference.** (i) *Rayleigh condition* (R. Petit, ed., *Electromagnetic Theory of Gratings*, Springer
# 1980, §1.2): the order $(m,n)$ leaves the grating only while
# $|\mathbf k_t+m\mathbf g_1+n\mathbf g_2|<k_0$; at longer wavelengths it decays and carries no power. The
# order $(1,-1)$ reaches this limit at $\lambda_0=1.00865\ \mu$m, inside the band, so three orders
# propagate below that wavelength and two above it. (ii) *Power balance*: the perfect conductor absorbs
# nothing, so the powers of all orders of both polarizations add up to the incident power. (iii) *Perfect
# mirror*: with the hemisphere removed the flat conductor reflects everything into the specular order
# $(0,0)$ with the polarization of the incident wave, and nothing into the others. (iv) *Mesh and
# truncation*: a finer mesh, a cell three times as high and one more ring of evanescent orders must leave
# the powers unchanged.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import IsotropicElectromagneticMaterial
from onesim.meshing import LocalRefinement, PeriodicPair, TetrahedralMesher, scaled
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Nedelec
from onesim.numerics.linear import ComplexSparseDirect
from onesim.physics.electromagnetics import (
    BlochPeriodicBoundary,
    FloquetPort,
    FrequencyDomainMaxwell,
    PerfectElectricConductor,
    diffraction_efficiencies,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)
lattice = np.array([[0.0, -np.sqrt(3) / 2], [0.75, np.sqrt(3) / 4]])
reciprocal = np.linalg.inv(lattice).T
tilt = np.sin(np.radians(60.0)) * np.array(
    [np.cos(np.radians(12.0)), np.sin(np.radians(12.0))]
)

# ## Geometry and mesh
#
# `load` reads the three cells with their named faces; `PeriodicPair` ties the opposite faces of the rhombus
# together and the mesher matches their nodes one by one along $\mathbf a_1$ and $\mathbf a_2$.
# Tetrahedra of 0.17 um in the air, refined to 0.075 um on the hemisphere and graded by the curvature of its
# surface; the fine mesh uses 0.124 and 0.05 um. The facets approximate the hemisphere, so the mesh study
# below shows how much that costs.

cells = {
    name: load(f"hexagonal_grating_diffraction{suffix}.step")
    for name, suffix in (("grating", ""), ("tall", "_tall"), ("flat", "_flat"))
}
pairs = {
    name: (
        PeriodicPair(part.boundaries.u1min, part.boundaries.u1max),
        PeriodicPair(part.boundaries.u2min, part.boundaries.u2max),
    )
    for name, part in cells.items()
}
refinements = {
    ("grating", 0.17): (
        LocalRefinement(region=cells["grating"].boundaries.boss, target_size=0.075),
    ),
    ("grating", 0.124): (
        LocalRefinement(region=cells["grating"].boundaries.boss, target_size=0.05),
    ),
    ("tall", 0.17): (
        LocalRefinement(region=cells["tall"].boundaries.boss, target_size=0.075),
    ),
    ("flat", 0.17): (),
}
meshes = {
    key: scaled(
        TetrahedralMesher(
            target_size=key[1],
            curvature_angle=0.5,
            periodic_pairs=pairs[key[0]],
            refinements=value,
        ).generate(cells[key[0]]),
        "um",
    )
    for key, value in refinements.items()
}

fig = plots.figure(1, 2, size=(15, 6.5))
plots.geometry(
    cells["grating"],
    selection={
        "conductor and boss": cells["grating"].boundaries.metal,
        "Floquet port": cells["grating"].boundaries.top,
    },
    labels=False,
    camera=plots.Camera(elevation=25, azimuth=-55),
    length_unit="um",
    drawing_unit="um",
    title="Rhombic primitive cell of the hexagonal array (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[("grating", 0.17)],
    groups=("all",),
    legend=False,
    length_unit="um",
    title=f"{meshes[('grating', 0.17)].cell_count} tetrahedra, graded to the hemisphere",
    ax=fig[1],
)
plots.show()

# ## Model
#
# One solve per wavelength, polarization and cell. `incident_amplitude` is the tangential electric field of
# the incident wave on the port, which is the full amplitude for TE and $\cos60^\circ$ for TM;
# `orders=2` keeps two rings of orders beyond the specular one, so every propagating order and several
# evanescent ones are carried. `diffraction_efficiencies` returns the power of each order and outgoing
# polarization relative to the incident power.

numerics = Numerics(
    spatial=FiniteElement(element=Nedelec(order=2)), linear_solver=ComplexSparseDirect()
)
model = lambda name, wavelength: FrequencyDomainMaxwell(
    domain=cells[name].volume,
    frequency=light / (1e-6 * wavelength),
    material=IsotropicElectromagneticMaterial(),
    phasor_convention="exp(-i*omega*t)",
    amplitude_convention="peak",
)
solve = lambda key, wavelength, beam, reach=2: (
    lambda m: {
        k[1:]: v
        for k, v in diffraction_efficiencies(
            Simulation(
                problem=Problem(
                    name="Hexagonal grating",
                    geometry=cells[key[0]],
                    physics=(m,),
                    boundary_conditions=(
                        *(
                            BlochPeriodicBoundary(
                                pair=pair,
                                physics=m,
                                wavevector=(
                                    *(2 * np.pi / (1e-6 * wavelength) * tilt),
                                    0.0,
                                ),
                            )
                            for pair in pairs[key[0]]
                        ),
                        PerfectElectricConductor(
                            physics=m, boundary=cells[key[0]].boundaries.metal
                        ),
                        FloquetPort(
                            physics=m,
                            boundary=cells[key[0]].boundaries.top,
                            orders=reach,
                            incident_polarization=beam,
                            incident_amplitude=(
                                1.0 if beam == "TE" else np.cos(np.radians(60.0))
                            ),
                        ),
                    ),
                ),
                mesh=meshes[key],
                numerics=numerics,
            ).solve_stationary(),
            m,
        ).items()
    }
)(model(key[0], wavelength))

beams = ("TE", "TM")
wavelengths = tuple(np.round(np.linspace(0.90, 1.10, 21), 2))
checked = (0.90, 0.95, 1.00, 1.01, 1.03, 1.10)
spectrum = {
    (wavelength, beam): solve(("grating", 0.17), wavelength, beam)
    for wavelength in wavelengths
    for beam in beams
}
fine = {
    (wavelength, beam): solve(("grating", 0.124), wavelength, beam)
    for wavelength in checked
    for beam in beams
}
tall = {beam: solve(("tall", 0.17), 1.07, beam) for beam in beams}
flat = {beam: solve(("flat", 0.17), 1.00, beam) for beam in beams}
wider = {beam: solve(("grating", 0.124), 0.95, beam, reach=3) for beam in beams}

# ## Results
#
# The Rayleigh wavelength of each order follows from $|\mathbf k_t+\lambda_0(m\mathbf G_1+n\mathbf G_2)|=1$
# with $\mathbf G_i=\mathbf g_i/(2\pi)$, a quadratic equation in $\lambda_0$. Then the power of the
# propagating orders over the band, summed over the two outgoing polarizations, and the balance.

orders = ((0, 0), (0, -1), (1, -1))
shift = {order: np.array(order) @ reciprocal for order in orders}
cutoff = {
    order: max(
        np.roots(
            [shift[order] @ shift[order], 2 * tilt @ shift[order], tilt @ tilt - 1]
        )
    )
    for order in orders[1:]
}
power = lambda table, order: sum(table.get((order, beam), 0.0) for beam in beams)
print(
    "Rayleigh wavelength of the orders of the hexagonal lattice [um]: "
    + ", ".join(f"{order} {value:.5f}" for order, value in cutoff.items())
)
print(
    f"inside the band 0.90-1.10 um only the order (1, -1) disappears, at {cutoff[(1, -1)]:.5f} um"
)
print(
    "\nwavelength [um]   orders propagating   TE incidence: (0,0)    (0,-1)    (1,-1)       sum   TM incidence: (0,0)    (0,-1)    (1,-1)       sum"
)
for wavelength in wavelengths:
    counted = len({order for order, _ in spectrum[(wavelength, "TE")]})
    print(
        f"{wavelength:12.2f} {counted:19d}   "
        + "   ".join(
            " ".join(
                f"{power(spectrum[(wavelength, beam)], order):9.5f}" for order in orders
            )
            + f" {sum(spectrum[(wavelength, beam)].values()):9.6f}"
            for beam in beams
        )
    )
print(
    "\npolarization of the reflected light at 0.90 um, power into each order and outgoing polarization:"
)
for beam in beams:
    print(
        f"  {beam} incidence: "
        + ", ".join(
            f"{order} {out} {spectrum[(0.90, beam)][(order, out)]:.5f}"
            for order in orders
            for out in beams
        )
    )

# ## Independent checks
#
# The balance of the lossless grating, the refinement of the mesh, the height of the air above the bosses,
# one more ring of evanescent orders in the port, and the flat conductor against the perfect mirror.

print(
    f"power balance over all {len(spectrum)} solves: largest |sum - 1| = {max(abs(sum(table.values()) - 1) for table in spectrum.values()):.2e}"
)
print(
    f"mesh study at {len(checked)} wavelengths, {meshes[('grating', 0.17)].cell_count} against {meshes[('grating', 0.124)].cell_count} tetrahedra: "
    f"largest change of an order = {max(abs(fine[key][k] - spectrum[key][k]) for key in fine for k in fine[key]):.2e}"
)
print(
    f"air 0.7 um against 3.0 um high at 1.07 um ({meshes[('tall', 0.17)].cell_count} tetrahedra): largest change of an order = "
    f"{max(abs(tall[beam][k] - spectrum[(1.07, beam)][k]) for beam in beams for k in tall[beam]):.2e}"
)
print(
    f"three rings of orders instead of two at 0.95 um: largest change of an order = "
    f"{max(abs(wider[beam][k] - fine[(0.95, beam)][k]) for beam in beams for k in wider[beam]):.2e}"
)
for beam in beams:
    print(
        f"flat conductor at 1.00 um, {beam} incidence: specular {beam} power {flat[beam][((0, 0), beam)]:.6f} (perfect mirror 1), "
        f"everything else {sum(flat[beam].values()) - flat[beam][((0, 0), beam)]:.2e}"
    )

# ## Figure
#
# The power of the three orders over the band for both incident polarizations, with the fine mesh as
# markers and the Rayleigh wavelength of the order $(1,-1)$ as a vertical line: there the order hands its
# power over to the two remaining ones and the specular reflection jumps. On the right, how much of the
# light the bosses turn into the other polarization under TE illumination.

grid = np.array(wavelengths)
fig = plots.figure(1, 3, size=(21, 6))
for panel, beam in enumerate(beams):
    plots.line(
        grid,
        {
            f"order {order}": [
                power(spectrum[(wavelength, beam)], order) for wavelength in wavelengths
            ]
            for order in orders
        },
        points={
            f"order {order}, fine mesh": (
                np.array(checked),
                [power(fine[(wavelength, beam)], order) for wavelength in checked],
            )
            for order in orders
        },
        vlines={"Rayleigh wavelength of (1, -1)": cutoff[(1, -1)]},
        xlabel="vacuum wavelength [um]",
        ylabel="power / incident power",
        title=f"{beam} illumination at 60 deg",
        legend="center left",
        ax=fig[panel],
    )
plots.line(
    grid,
    {
        f"order {order}, {out} out": [
            spectrum[(wavelength, "TE")].get((order, out), 0.0)
            for wavelength in wavelengths
        ]
        for order in orders
        for out in beams
    },
    vlines={"Rayleigh wavelength of (1, -1)": cutoff[(1, -1)]},
    xlabel="vacuum wavelength [um]",
    ylabel="power / incident power",
    title="Polarization of the reflected light, TE illumination",
    legend="upper center",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Change the radius of the hemisphere in `hexagonal_grating_diffraction_geometry.py`: a flatter boss keeps
# more light in the specular order, a taller one spreads it. A dielectric boss instead of a metal one needs
# only a `RegionwiseElectromagneticMaterial`, and a transparent substrate with a second Floquet port below
# it turns the reflection grating into a transmission grating.
