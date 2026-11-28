"""OneSimulation example: reflectivity of a pyramidal microwave absorber on a metal wall (3D).
Requires the installed, activated OneSimulation runtime.

One unit cell of an infinite array of lossy square pyramids on a metal backing, as used in anechoic
chambers, is solved in 3D with Nédélec elements, Bloch-periodic sides and a Floquet port for a plane wave at
normal incidence. The reflected power over frequency shows the broadband absorption of the graded
pyramids; the power balance of reflection and dissipation is checked, a flat slab of the same material
validates the setup against the exact transfer-matrix result, and an effective-medium estimate
describes the pyramids at long wavelengths.
"""

# # Pyramidal microwave absorber
#
# A flat sheet of lossy material reflects part of an incident wave from its front surface. A *pyramid*
# avoids that: its cross-section grows from nothing at the tip to the full cell at the base, so the
# effective permittivity rises gradually from that of air to that of the material and the wave
# enters without a jump of impedance. Once inside, the lossy material takes up the wave before the
# metal backing returns it. Arrays of such pyramids line anechoic chambers.
#
# The cell is 50 mm wide; the square pyramid, 200 mm high, stands on the metal backing, with 100 mm of air above it. The
# material has the relative permittivity $\varepsilon_r=2.5+1.0\,\mathrm i$ (for $e^{-\mathrm i\omega t}$). The wave
# arrives along the axis, polarized across the cell; frequencies from 0.5 to 5 GHz.
#
# | face | condition |
# |---|---|
# | `left` ↔ `right`, `front` ↔ `back` | Bloch periodic, wave vector 0 (normal incidence) |
# | `top` | Floquet port, plane wave of amplitude 1 V/m |
# | `bottom` | perfect electric conductor |
#
# The cell comes from `pyramidal_absorber_cell.step`, the pyramid for display from
# `pyramidal_absorber_cell_pyramid.step`, both written by `pyramidal_absorber_cell_geometry.py` with the CAD
# objects of OneSimulation. The permittivity is a function of position: $\varepsilon_r$ inside the pyramid, 1
# outside. The tetrahedra do not follow the pyramid faces, so the pyramid converges only slowly with the cell size, by about 1 dB between
# the coarsest meshes; the mesh study shows it. The flat slab, whose faces the tetrahedra do follow, converges quickly.
#
# **Reference.** (i) *Power balance:* the incident power of the plane wave is the reflected power plus the power
# dissipated in the absorber, computed independently from the absorbed power density. (ii) *Flat slab:* the same
# cell with a flat layer of the material, 40 mm thick, on the backing has the exact reflection of a lossy layer on a
# perfect conductor from the input impedance $Z=\eta\,\mathrm i\tan(k_0\sqrt{\varepsilon_r}\,d)/\sqrt{\varepsilon_r}$, $R=|(Z-\eta_0)/(Z+\eta_0)|^2$
# (D. M. Pozar, *Microwave Engineering*, 4th ed., §2.3 and §4.1). (iii) *Effective medium:* for wavelengths long compared with the
# cell the pyramid acts as a stack of thin layers whose permittivity follows from the area fraction $(1-z/H)^2$ of the
# material with the two-dimensional Bruggeman rule $f\frac{\varepsilon-\varepsilon_e}{\varepsilon+\varepsilon_e}+(1-f)\frac{1-\varepsilon_e}{1+\varepsilon_e}=0$,
# and the same impedance recursion over 400 layers gives its reflection; it is an estimate, not exact, and
# it fails when the wavelength approaches the cell width. Below about -40 dB the
# reflection of the pyramids is below what the staircase representation of the pyramid faces resolves.

import numpy as np
from onesim.cad.d3 import Box
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import MappedElectromagneticMaterial
from onesim.meshing import PeriodicPair, TetrahedralMesher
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

period, height, flat, material = 0.05, 0.2, 0.04, 2.5 + 1.0j
light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)
eta0 = np.sqrt(VACUUM_PERMEABILITY / VACUUM_PERMITTIVITY)

# ## Geometry and mesh
#
# `load` reads the cell with its named faces; the two periodic pairs are matched node for node by the
# mesher. Tetrahedra of at most 8 mm for the sweep (the wavelength inside the material at 5 GHz is 38 mm) and from 20 down to 6 mm for the mesh study.

cell, pyramid = load("pyramidal_absorber_cell.step"), load(
    "pyramidal_absorber_cell_pyramid.step"
)
faces = cell.boundaries
pairs = (PeriodicPair(faces.left, faces.right), PeriodicPair(faces.front, faces.back))
mesh_of = lambda size: TetrahedralMesher(
    target_size=size, periodic_pairs=pairs
).generate(cell)
meshes = {size: mesh_of(size) for size in (0.02, 0.015, 0.011, 0.008, 0.006)}

view = plots.Camera(elevation=25, azimuth=-50)
fig = plots.figure(1, 2, size=(14, 6.5))
plots.geometry(
    [cell.named("air cell"), pyramid.named("absorber")],
    camera=view,
    title="One cell of the array (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[0.008],
    groups=("all",),
    legend=False,
    camera=view,
    title=f"{meshes[0.008].cell_count} tetrahedra",
    ax=fig[1],
)
plots.show()

# ## Model
#
# `MappedElectromagneticMaterial` takes the permittivity as a function of position: the material inside the
# pyramid, whose half width falls linearly from half the cell at the base to zero at the tip, or inside the flat
# layer. `solve` returns the reflected fraction of the incident power and the power taken up by the absorber
# relative to it, with $P_\mathrm{inc}=A|E_0|^2/(2\eta_0)$ for the cell area $A$.

inside = {
    "pyramid": lambda x, y, z: (np.abs(x - period / 2) <= period / 2 * (1 - z / height))
    & (np.abs(y - period / 2) <= period / 2 * (1 - z / height))
    & (z < height),
    "flat": lambda x, y, z: z < flat,
}


def solve(shape, frequency, size):
    model = FrequencyDomainMaxwell(
        domain=cell.volume,
        frequency=frequency,
        phasor_convention="exp(-i*omega*t)",
        amplitude_convention="peak",
        material=MappedElectromagneticMaterial(
            relative_permittivity=lambda x, y, z: np.where(
                inside[shape](x, y, z), material, 1.0
            )
        ),
    )
    result = Simulation(
        problem=Problem(
            name="Absorber cell",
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
                PerfectElectricConductor(physics=model, boundary=faces.bottom),
            ),
        ),
        mesh=meshes[size],
        numerics=Numerics(
            spatial=FiniteElement(element=Nedelec(order=2)),
            linear_solver=ComplexSparseDirect(),
        ),
    ).solve_stationary()
    reflected = diffraction_efficiencies(result, model)[(0, (0, 0), "TE")]
    absorbed = result.field(model.absorbed_power_density).integrate().value / (
        period**2 / (2 * eta0)
    )
    return reflected, absorbed


frequencies = np.arange(0.5e9, 5.01e9, 0.5e9)
sweep = {shape: [solve(shape, f, 0.008) for f in frequencies] for shape in inside}
study = {size: solve("pyramid", 2e9, size) for size in meshes}

# ## Results
#
# The reflected power of the pyramid and of the flat slab with the exact value for the slab and the
# effective-medium estimate for the pyramid, the power balance, and the mesh study at 2 GHz.

layers = 400
fraction = (1 - (np.arange(layers) + 0.5) / layers) ** 2
bruggeman = np.array(
    [
        (lambda r: r[np.argmax(r.real)])(
            np.roots([-1.0, q * (material - 1) + (1 - q) * (1 - material), material])
        )
        for q in fraction
    ]
)
exact_slab, estimate = [], []
for f in frequencies:
    exact_slab.append(
        abs(
            (
                1j
                * np.tan(2 * np.pi * f / light * np.sqrt(np.conj(material)) * flat)
                / np.sqrt(np.conj(material))
                - 1
            )
            / (
                1j
                * np.tan(2 * np.pi * f / light * np.sqrt(np.conj(material)) * flat)
                / np.sqrt(np.conj(material))
                + 1
            )
        )
        ** 2
    )
    z = 0j
    for e in np.conj(bruggeman):
        eta, delta = (
            1 / np.sqrt(e),
            2 * np.pi * f / light * np.sqrt(e) * height / layers,
        )
        z = eta * (z + 1j * eta * np.tan(delta)) / (eta + 1j * z * np.tan(delta))
    estimate.append(abs((z - 1) / (z + 1)) ** 2)
print(
    "f [GHz]   pyramid: R [dB]   absorbed   R + A - 1   effective-medium R [dB]   flat slab: R [dB]   exact [dB]   R + A - 1"
)
for k, f in enumerate(frequencies):
    (rp, ap), (rf, af) = sweep["pyramid"][k], sweep["flat"][k]
    print(
        f"{f / 1e9:7.1f}   {10 * np.log10(rp):14.2f} {ap:10.4f} {rp + ap - 1:11.1e} {10 * np.log10(estimate[k]):24.2f} {10 * np.log10(rf):18.2f} {10 * np.log10(exact_slab[k]):12.2f} {rf + af - 1:11.1e}"
    )
print("\nmesh study at 2 GHz, pyramid: cell size [mm]   tetrahedra   R [dB]")
for size, (r, a) in study.items():
    print(f"{1e3 * size:35.0f} {meshes[size].cell_count:12d} {10 * np.log10(r):10.2f}")

# ## Figure
#
# Reflection of the pyramid array and of the flat slab against frequency, with the exact slab values and the
# effective-medium estimate for the pyramid, and the electric field in the vertical mid-plane of the cell at 2 GHz.

fig = plots.figure(1, 2, size=(16, 6))
plots.line(
    frequencies / 1e9,
    {
        "pyramids (FE)": [10 * np.log10(r) for r, _ in sweep["pyramid"]],
        "flat slab (FE)": [10 * np.log10(r) for r, _ in sweep["flat"]],
    },
    reference={
        "flat slab, exact": 10 * np.log10(exact_slab),
        "pyramids, effective medium": 10 * np.log10(estimate),
    },
    markers=True,
    xlabel="frequency [GHz]",
    ylabel="reflected power [dB]",
    ylimits=(-45, 2),
    title="Reflectivity of the absorber",
    legend="lower left",
    ax=fig[0],
)
plots.line(
    1e3 * np.array(list(study)),
    {"pyramid at 2 GHz": [10 * np.log10(r) for r, _ in study.values()]},
    markers=True,
    scale="logx",
    xlabel="cell size [mm]",
    ylabel="reflected power [dB]",
    title="Mesh study",
    ax=fig[1],
)
plots.show()

# ## Going further
#
# Change the height of the pyramid in `pyramidal_absorber_cell_geometry.py` and in `inside`: the reflection at the
# lowest frequencies falls roughly with the height measured in wavelengths. A wave at an oblique angle
# only changes the wave vector of the two `BlochPeriodicBoundary` pairs and the port.
