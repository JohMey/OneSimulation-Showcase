"""OneSimulation example: an optical slab whose refractive index turns negative in a band, solved in one 3D unit cell.
Requires the installed, activated OneSimulation runtime.

A thin slab with a Drude permittivity and a Lorentz permeability, the effective response of an optical
metamaterial, is placed in a periodic unit cell between two Floquet ports. Light from 120 to 330 THz falls on it. The
3D Maxwell solution gives reflection and transmission with their phases, the standard retrieval turns them into the
refractive index, and the index comes out negative exactly in the band where both permittivity and permeability are
negative. Every frequency is compared with the exact solution of the slab.
"""

# # Dispersive slab with a negative refractive index band
#
# A negative refractive index needs a negative permittivity and a negative permeability at the same frequency. In an optical
# metamaterial thin metal wires give a plasma-like permittivity and small resonators a magnetic resonance:
#
# $$\varepsilon(\omega)=1-\frac{\omega_p^2}{\omega(\omega+\mathrm i\gamma)},\qquad
#   \mu(\omega)=1-\frac{F\omega^2}{\omega^2-\omega_0^2+\mathrm i\gamma\omega}\qquad(e^{-\mathrm i\omega t}),$$
#
# with $\omega_p/2\pi=300$ THz, $\omega_0/2\pi=170$ THz, $F=0.6$ and $\gamma/2\pi=5$ THz (J. B. Pendry, A. J. Holden, D. J. Robbins and W. J. Stewart, *IEEE Trans. Microwave
# Theory Tech.* 47, 2075, 1999). $\varepsilon<0$ below 300 THz and $\mu<0$ between 170 and 269 THz, so the index is negative between 170 and 269 THz, imaginary (the slab
# is opaque) in the two bands where only one of them is negative, and positive above 300 THz. The slab is 150 nm thick, in a cell of 200 nm with 600 nm of air on each side.
#
# | face | condition |
# |---|---|
# | `left` ↔ `right`, `front` ↔ `back` | Bloch periodic, wave vector 0 |
# | `top` | Floquet port, plane wave of amplitude 1 V/m |
# | `bottom` | Floquet port |
#
# The cell comes from `dispersive_negative_index_slab.step`, the slab for display from `dispersive_negative_index_slab_slab.step`, written by
# `dispersive_negative_index_slab_geometry.py` with the CAD objects of OneSimulation in micrometres; `scaled` brings the mesh to metres. The
# tetrahedra lie in layers whose planes include the faces of the slab.
#
# **Reference.** (i) The exact transmission and reflection of a slab of index $n=\sqrt\varepsilon\sqrt\mu$ and impedance $z=\sqrt{\mu/\varepsilon}$
# (D. M. Pozar, *Microwave Engineering*, 4th ed., §4.1): with $r_0=(z-1)/(z+1)$ and $p=e^{\mathrm ink_0d}$, $S_{11}=r_0(1-p^2)/(1-r_0^2p^2)$ and $S_{21}=(1-r_0^2)p/(1-r_0^2p^2)$.
# (ii) The retrieval of D. R. Smith, S. Schultz, P. Markos and C. M. Soukoulis, *Phys. Rev. B* 65, 195104 (2002), which must return $n$ and $z$ of the model at every frequency.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import MappedElectromagneticMaterial
from onesim.meshing import PeriodicPair, StructuredTetrahedralMesher, scaled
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

air, thickness = 0.6e-6, 0.15e-6
light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)
plasma, resonance, strength, damping = (
    2 * np.pi * 300e12,
    2 * np.pi * 170e12,
    0.6,
    2 * np.pi * 5e12,
)
permittivity = lambda omega: 1 - plasma**2 / (omega * (omega + 1j * damping))
permeability = lambda omega: 1 - strength * omega**2 / (
    omega**2 - resonance**2 + 1j * damping * omega
)

# ## Geometry and mesh
#
# `load` reads the cell; the structured mesher divides it into $N$ layers along the axis. $N=45$, 90 and 180 put the slab faces at layer planes.

cell, slab = load("dispersive_negative_index_slab.step"), load(
    "dispersive_negative_index_slab_slab.step"
)
faces = cell.boundaries
pairs = (PeriodicPair(faces.left, faces.right), PeriodicPair(faces.front, faces.back))
meshes = {
    layers: scaled(
        StructuredTetrahedralMesher(cells=(2, 2, layers)).generate(cell), "um"
    )
    for layers in (45, 90, 180)
}

view = plots.Camera(elevation=25, azimuth=-50)
fig = plots.figure(1, 2, size=(14, 6.5))
plots.geometry(
    [cell.named("air"), slab.named("slab")],
    camera=view,
    length_unit="um",
    drawing_unit="um",
    title="One cell with the slab (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[90],
    groups=("all",),
    legend=False,
    camera=view,
    length_unit="um",
    title=f"{meshes[90].cell_count} tetrahedra",
    ax=fig[1],
)
plots.show()

# ## Model
#
# For each frequency the permittivity and the permeability of the slab are evaluated and passed to `MappedElectromagneticMaterial` as functions of
# position. After the solution the field on two lines along the axis, in the air above and below the slab, gives the amplitudes of the waves that travel up and
# down, and with them the complex $S_{11}$ and $S_{21}$ at the faces of the slab.


def solve(frequency, layers):
    omega = 2 * np.pi * frequency
    inside = lambda z: (z > air) & (z < air + thickness)
    model = FrequencyDomainMaxwell(
        domain=cell.volume,
        frequency=frequency,
        phasor_convention="exp(-i*omega*t)",
        amplitude_convention="peak",
        material=MappedElectromagneticMaterial(
            relative_permittivity=lambda x, y, z: np.where(
                inside(z), permittivity(omega), 1.0
            ),
            relative_permeability=lambda x, y, z: np.where(
                inside(z), permeability(omega), 1.0
            ),
        ),
    )
    result = Simulation(
        problem=Problem(
            name="Dispersive slab",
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
        omega / light,
        np.linspace(0.85e-6, 1.3e-6, 25),
        np.linspace(0.05e-6, 0.5e-6, 25),
    )
    field = lambda z: result.field(model.electric_field).evaluate(
        np.column_stack((np.full_like(z, 0.1e-6), np.full_like(z, 0.1e-6), z))
    )
    column = np.argmax(np.abs(field(above)).sum(axis=0))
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


frequencies = np.arange(120e12, 330.1e12, 7.5e12)
sweep = [solve(f, 90) for f in frequencies]
study = {layers: solve(220e12, layers) for layers in meshes}

# ## Results
#
# The exact index and $S$-parameters of the slab next to the FE values and the retrieved index and impedance.

omega = 2 * np.pi * frequencies
k = omega / light
n0, z0 = np.sqrt(permittivity(omega)) * np.sqrt(permeability(omega)), np.sqrt(
    permeability(omega)
) / np.sqrt(permittivity(omega))
r0, phase = (z0 - 1) / (z0 + 1), np.exp(1j * n0 * k * thickness)
exact11, exact21 = r0 * (1 - phase**2) / (1 - r0**2 * phase**2), (
    1 - r0**2
) * phase / (1 - r0**2 * phase**2)
s11, s21 = np.array([s[0] for s in sweep]), np.array([s[1] for s in sweep])
x = (s11**2 - s21**2 + 1) / (2 * s11)
gamma = np.where(
    np.abs(x + np.sqrt(x**2 - 1)) <= 1, x + np.sqrt(x**2 - 1), x - np.sqrt(x**2 - 1)
)
impedance = (1 + gamma) / (1 - gamma)
index = np.log((s11 + s21 - gamma) / (1 - (s11 + s21) * gamma)) / (1j * k * thickness)
print(
    "f [THz]   eps_r            mu_r             n exact           n retrieved       |S21|^2   exact     port R - fit  port T - fit"
)
for j, f in enumerate(frequencies):
    e, m = permittivity(omega[j]), permeability(omega[j])
    print(
        f"{f / 1e12:6.1f}  {e.real:+7.3f}{e.imag:+.3f}j  {m.real:+7.3f}{m.imag:+.3f}j  {n0[j].real:+7.4f}{n0[j].imag:+.4f}j  {index[j].real:+7.4f}{index[j].imag:+.4f}j  "
        f"{abs(s21[j]) ** 2:8.5f} {abs(exact21[j]) ** 2:8.5f}  {sweep[j][2] - abs(s11[j]) ** 2:+.1e}  {sweep[j][3] - abs(s21[j]) ** 2:+.1e}"
    )
band = (n0.real < 0) & (np.abs(n0.imag) < np.abs(n0.real))
print(
    f"\nlargest deviation of S11 and S21 from the exact values: {np.max(np.abs(s11 - exact11)):.1e}, {np.max(np.abs(s21 - exact21)):.1e}"
)
print(
    f"retrieved index in the negative band ({frequencies[band].min() / 1e12:.0f}-{frequencies[band].max() / 1e12:.0f} THz): largest deviation {np.max(np.abs(index[band] - n0[band])):.1e}"
)
print(
    f"retrieved index over the whole sweep: largest deviation {np.max(np.abs(index - n0)):.1e}"
)
print("mesh study at 220 THz: layers   tetrahedra   |S11|^2    |S21|^2")
for layers, (a, b, c, d) in study.items():
    print(
        f"{layers:30d} {meshes[layers].cell_count:12d} {abs(a) ** 2:10.6f} {abs(b) ** 2:10.6f}"
    )

# ## Figure
#
# Left: real part of the retrieved index with the model index; the negative band lies between the magnetic resonance and the edge of the magnetic band. Middle:
# imaginary part, large where the slab is opaque. Right: transmitted and reflected power.

fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    frequencies / 1e12,
    {"Re n, retrieved": index.real},
    reference={"Re n, model": n0.real},
    markers=True,
    hlines={"": 0.0},
    xlabel="frequency [THz]",
    ylabel="Re n",
    title="Real part of the refractive index",
    legend="lower right",
    ax=fig[0],
)
plots.line(
    frequencies / 1e12,
    {"Im n, retrieved": index.imag},
    reference={"Im n, model": n0.imag},
    markers=True,
    xlabel="frequency [THz]",
    ylabel="Im n",
    title="Imaginary part of the refractive index",
    legend="upper right",
    ax=fig[1],
)
plots.line(
    frequencies / 1e12,
    {"transmitted": np.abs(s21) ** 2, "reflected": np.abs(s11) ** 2},
    reference={
        "transmitted, exact": np.abs(exact21) ** 2,
        "reflected, exact": np.abs(exact11) ** 2,
    },
    xlabel="frequency [THz]",
    ylabel="fraction of the incident power",
    title="Transmission and reflection",
    legend="center right",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Make the slab thicker: the retrieval then has to follow the branch of the logarithm from one frequency to the next. Replace the homogeneous slab by
# a fishnet of two silver films with a dielectric spacer and holes; its retrieved index shows a negative band of the same kind, now from the geometry.
