"""OneSimulation example: a slab with a negative refractive index, solved in one 3D unit cell with parameter retrieval.
Requires the installed, activated OneSimulation runtime.

A slab whose permittivity and permeability are both negative is placed in a unit cell with Bloch-periodic sides
and Floquet ports, and a plane wave falls on it at normal incidence. The 3D Maxwell solution gives reflection and
transmission with their phases; the standard retrieval turns them back into the refractive index and the impedance of the
slab, and recovers the negative index. The FE result is compared with the exact transfer-matrix solution of the slab.
"""

# # Slab with a negative refractive index
#
# Materials with a negative permittivity $\varepsilon$ and a negative permeability $\mu$ have a negative refractive index
# $n=-\sqrt{\varepsilon\mu}$: the phase of a wave in them *decreases* along the direction in which the energy travels, and a wave refracts
# to the same side of the normal. Such media are built from periodic metallic structures that are small compared with the wavelength,
# and a model of one structure can be replaced by a homogeneous slab with the retrieved parameters. Here the slab is homogeneous from the start,
# with $\varepsilon_r=-3+0.1\,\mathrm i$ and $\mu_r=-1.5+0.05\,\mathrm i$ (for $e^{-\mathrm i\omega t}$, constant over the band): $n=-2.12+0.07\,\mathrm i$
# and the wave impedance $z=\sqrt{\mu/\varepsilon}=0.707$ relative to air. The slab is 12 mm thick, in a cell of 5 mm with 15 mm of air on each side.
#
# | face | condition |
# |---|---|
# | `left` ↔ `right`, `front` ↔ `back` | Bloch periodic, wave vector 0 |
# | `top` | Floquet port, plane wave of amplitude 1 V/m |
# | `bottom` | Floquet port |
#
# The cell comes from `negative_index_slab_cell.step`, the slab for display from `negative_index_slab_cell_slab.step`, written by
# `negative_index_slab_cell_geometry.py` with the CAD objects of OneSimulation. The tetrahedra are aligned in layers whose planes lie
# on the faces of the slab, so that the material jump coincides with element faces.
#
# **Reference.** (i) The exact solution of a slab of thickness $d$ in air (D. M. Pozar, *Microwave Engineering*, 4th ed., §4.1; J. B. Pendry, *Phys. Rev. Lett.* 85, 3966, 2000):
# with $r_0=(z-1)/(z+1)$ and $p=e^{\mathrm i nk_0d}$,
#
# $$S_{11}=\frac{r_0(1-p^2)}{1-r_0^2p^2},\qquad S_{21}=\frac{(1-r_0^2)\,p}{1-r_0^2p^2}.$$
#
# (ii) The retrieval of D. R. Smith, S. Schultz, P. Markos and C. M. Soukoulis, *Phys. Rev. B* 65, 195104 (2002): from the reflection and transmission at the faces
# of the slab, $\Gamma=X\pm\sqrt{X^2-1}$ with $X=(S_{11}^2-S_{21}^2+1)/(2S_{11})$ and $|\Gamma|\le1$, $z=(1+\Gamma)/(1-\Gamma)$, $p=(S_{11}+S_{21}-\Gamma)/(1-(S_{11}+S_{21})\Gamma)$ and
# $n=\ln p/(\mathrm ik_0d)$, where the branch of the logarithm is followed from the lowest frequency, at which $|nk_0d|<\pi$. (iii) Power: the reflected and the transmitted power from the amplitudes of the Floquet ports must equal the values fitted from the fields; the rest of the incident power is absorbed in the slab.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import MappedElectromagneticMaterial
from onesim.meshing import PeriodicPair, StructuredTetrahedralMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Nedelec
from onesim.numerics.linear import ComplexSparseDirect
from onesim.physics.electromagnetics import (
    BlochPeriodicBoundary,
    FloquetPort,
    FrequencyDomainMaxwell,
    diffraction_efficiencies,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

permittivity, permeability = -3 + 0.1j, -1.5 + 0.05j
air, thickness = 0.015, 0.012
light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)

# ## Geometry and mesh
#
# `load` reads the cell with its named faces. The structured tetrahedral mesher divides it into $N$ layers of tetrahedra along
# the axis; with $N=42$ (1 mm), 84 and 168 layers the slab faces at 15 and 27 mm are always layer planes.

cell, slab = load("negative_index_slab_cell.step"), load(
    "negative_index_slab_cell_slab.step"
)
faces = cell.boundaries
pairs = (PeriodicPair(faces.left, faces.right), PeriodicPair(faces.front, faces.back))
meshes = {
    layers: StructuredTetrahedralMesher(cells=(2, 2, layers)).generate(cell)
    for layers in (42, 84, 168)
}

view = plots.Camera(elevation=25, azimuth=-50)
fig = plots.figure(1, 2, size=(14, 6.5))
plots.geometry(
    [cell.named("air"), slab.named("slab")],
    camera=view,
    title="One cell with the slab (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[84],
    groups=("all",),
    legend=False,
    camera=view,
    title=f"{meshes[84].cell_count} tetrahedra",
    ax=fig[1],
)
plots.show()

# ## Model
#
# `MappedElectromagneticMaterial` takes permittivity and permeability as functions of position. After each solution the electric field is read on two
# lines along the axis, in the air above the slab and below it, and the amplitudes of the waves that travel in the two directions are fitted
# by least squares; referred to the faces of the slab they are the complex $S_{11}$ and $S_{21}$.


def solve(frequency, layers):
    model = FrequencyDomainMaxwell(
        domain=cell.volume,
        frequency=frequency,
        phasor_convention="exp(-i*omega*t)",
        amplitude_convention="peak",
        material=MappedElectromagneticMaterial(
            relative_permittivity=lambda x, y, z: np.where(
                (z > air) & (z < air + thickness), permittivity, 1.0
            ),
            relative_permeability=lambda x, y, z: np.where(
                (z > air) & (z < air + thickness), permeability, 1.0
            ),
        ),
    )
    result = Simulation(
        problem=Problem(
            name="Negative-index slab",
            geometry=cell,
            physics=(model,),
            boundary_conditions=(
                BlochPeriodicBoundary(
                    pair=pairs[0], physics=model, wavevector=(0.0, 0.0, 0.0)
                ),
                BlochPeriodicBoundary(
                    pair=pairs[1], physics=model, wavevector=(0.0, 0.0, 0.0)
                ),
                FloquetPort(
                    physics=model,
                    boundary=faces.top,
                    incident_amplitude=1.0,
                    incident_polarization="TE",
                ),
                FloquetPort(physics=model, boundary=faces.bottom),
            ),
        ),
        mesh=meshes[layers],
        numerics=Numerics(
            spatial=FiniteElement(element=Nedelec(order=2)),
            linear_solver=ComplexSparseDirect(),
        ),
    ).solve_stationary()
    k0, above, below = (
        2 * np.pi * frequency / light,
        np.linspace(0.0285, 0.0405, 25),
        np.linspace(0.0015, 0.0135, 25),
    )
    field = lambda z: result.field(model.electric_field).evaluate(
        np.column_stack((np.full_like(z, 0.0025), np.full_like(z, 0.0025), z))
    )
    column = np.argmax(np.abs(field(below)).sum(axis=0))
    up = np.linalg.lstsq(
        np.column_stack((np.exp(-1j * k0 * above), np.exp(1j * k0 * above))),
        field(above)[:, column],
        rcond=None,
    )[0]
    down = np.linalg.lstsq(
        np.exp(-1j * k0 * below)[:, None], field(below)[:, column], rcond=None
    )[0][0]
    efficiencies = diffraction_efficiencies(result, model)
    return (
        up[1] * np.exp(2j * k0 * (air + thickness)) / up[0],
        down * np.exp(-1j * k0 * air) / (up[0] * np.exp(-1j * k0 * (air + thickness))),
        sum(v for k, v in efficiencies.items() if k[0] == 0),
        sum(v for k, v in efficiencies.items() if k[0] == 1),
    )


frequencies = np.arange(2e9, 14.01e9, 0.5e9)
sweep = [solve(f, 84) for f in frequencies]
study = {layers: solve(10e9, layers) for layers in meshes}

# ## Results
#
# The exact $S$-parameters of the slab, the retrieved refractive index and impedance against frequency, and the power balance. The retrieved
# index must be $-2.12+0.07\mathrm i$ at every frequency, and $S_{11}$, $S_{21}$ must follow the formulas above.

k = 2 * np.pi * frequencies / light
z0, n0 = np.sqrt(permeability / permittivity), -np.sqrt(permittivity * permeability)
n0 = n0 if n0.imag > 0 else -n0
r0 = (z0 - 1) / (z0 + 1)
phase = np.exp(1j * n0 * k * thickness)
exact11, exact21 = r0 * (1 - phase**2) / (1 - r0**2 * phase**2), (
    1 - r0**2
) * phase / (1 - r0**2 * phase**2)
s11, s21 = np.array([s[0] for s in sweep]), np.array([s[1] for s in sweep])
x = (s11**2 - s21**2 + 1) / (2 * s11)
gamma = x + np.sqrt(x**2 - 1)
gamma = np.where(np.abs(gamma) > 1, x - np.sqrt(x**2 - 1), gamma)
impedance = (1 + gamma) / (1 - gamma)
transfer = (s11 + s21 - gamma) / (1 - (s11 + s21) * gamma)
index = (np.log(np.abs(transfer)) + 1j * np.unwrap(np.angle(transfer))) / (
    1j * k * thickness
)
print(f"slab: n = {n0:.4f}, z = {z0.real:.4f}")
print(
    "f [GHz]   |S11|^2   exact      |S21|^2   exact      retrieved n              retrieved z    port R - fit   port T - fit"
)
for k_, f in enumerate(frequencies):
    print(
        f"{f / 1e9:7.1f}  {abs(s11[k_]) ** 2:8.5f} {abs(exact11[k_]) ** 2:9.5f}  {abs(s21[k_]) ** 2:8.5f} {abs(exact21[k_]) ** 2:9.5f}   {index[k_].real:+.4f}{index[k_].imag:+.4f}j   {impedance[k_].real:.4f}{impedance[k_].imag:+.4f}j   {sweep[k_][2] - abs(s11[k_]) ** 2:+.1e}   {sweep[k_][3] - abs(s21[k_]) ** 2:+.1e}"
    )
print(
    f"\nlargest deviation of the retrieved index from {n0:.4f}: {np.max(np.abs(index - n0)):.1e}; of S11 and S21 from the exact values: {np.max(np.abs(s11 - exact11)):.1e}, {np.max(np.abs(s21 - exact21)):.1e}"
)
print("mesh study at 10 GHz: layers   tetrahedra   |S11|^2   |S21|^2")
for layers, (a, b, c, d) in study.items():
    print(
        f"{layers:28d} {meshes[layers].cell_count:12d} {abs(a) ** 2:10.5f} {abs(b) ** 2:10.5f}"
    )

# ## Figure
#
# Phase of the transmission against frequency: it falls, the signature of the negative index, against the rise for the same slab with a positive
# index (the exact formulas with $+n$). Right: the retrieved index and the power fractions.

positive = np.exp(1j * (-n0) * k * thickness)
transmission_positive = (1 - r0**2) * positive / (1 - r0**2 * positive**2)
fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    frequencies / 1e9,
    {
        "negative index (FE)": np.unwrap(np.angle(s21)),
        "positive index (exact)": np.unwrap(np.angle(transmission_positive)),
    },
    reference={"negative index (exact)": np.unwrap(np.angle(exact21))},
    xlabel="frequency [GHz]",
    ylabel="phase of S21 [rad]",
    title="Phase of the transmitted wave",
    legend="lower left",
    ax=fig[0],
)
plots.line(
    frequencies / 1e9,
    {"Re n retrieved": index.real, "Im n retrieved": index.imag},
    hlines={"Re n of the slab": n0.real, "Im n of the slab": n0.imag},
    markers=True,
    xlabel="frequency [GHz]",
    ylabel="refractive index",
    title="Retrieved refractive index",
    legend="center right",
    ax=fig[1],
)
plots.line(
    frequencies / 1e9,
    {
        "reflected": np.abs(s11) ** 2,
        "transmitted": np.abs(s21) ** 2,
        "absorbed": 1 - np.abs(s11) ** 2 - np.abs(s21) ** 2,
    },
    reference={
        "reflected, exact": np.abs(exact11) ** 2,
        "transmitted, exact": np.abs(exact21) ** 2,
    },
    xlabel="frequency [GHz]",
    ylabel="fraction of the incident power",
    title="Power balance",
    legend="upper left",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Give the slab a Lorentz resonance (`DrudeLorentzElectromagneticMaterial` for the permittivity, a second dispersive material for the permeability) and the negative band
# follows the resonances; replace the homogeneous slab by a unit cell with a split ring and a wire, whose retrieved parameters
# are then no longer known beforehand. An oblique wave, with the wave vector of the two Bloch pairs and the port set to the angle, refracts to the negative side.
