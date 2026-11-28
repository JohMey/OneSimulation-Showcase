"""OneSimulation example: a moth-eye antireflection structure on a silicon wafer for infrared light (3D).
Requires the installed, activated OneSimulation runtime.

A silicon surface reflects 30 % of infrared light. A square array of pyramids smaller than the wavelength
grades the transition from air to silicon and removes the reflection. One unit cell of the array is solved
in 3D with Nédélec elements, Bloch-periodic sides and Floquet ports in the air and in the silicon. A flat wafer
validates the setup against the Fresnel formula, the reflection falls with the height of the pyramids,
and an effective-medium stack of thin layers describes it.
"""

# # Moth-eye antireflection structure on silicon
#
# Silicon ($n=3.42$ in the mid infrared) reflects $R=((n-1)/(n+1))^2=30\,\%$ of the light at normal incidence.
# The eyes of moths avoid such losses with a field of tiny cones: seen from the light, their cross-section grows
# from nothing at the tip to the whole cell at the base, so the effective index rises gradually from 1 to $n$,
# there is no sudden step, and little light is reflected. The structure works when its period is smaller than the
# wavelength in the substrate, so that all diffraction orders but the zeroth fade away.
#
# One cell has a period of 0.8 um; the square pyramid stands on a silicon wafer of 1 um thickness (the port in the
# silicon follows below), with 1.5 um of air above its tip. Light of 3 to 5 um falls along the axis, polarized across the cell.
#
# | face | condition |
# |---|---|
# | `left` ↔ `right`, `front` ↔ `back` | Bloch periodic, wave vector 0 |
# | `top` | Floquet port in the air, plane wave of amplitude 1 V/m |
# | `bottom` | Floquet port in the silicon |
#
# The cell comes from `moth_eye_antireflection_cell.step`, the pyramid for display from
# `moth_eye_antireflection_cell_pyramid.step`, written by `moth_eye_antireflection_cell_geometry.py` with the CAD
# objects of OneSimulation in micrometres; `scaled` brings the mesh to metres. The refractive index is a function
# of position: $n$ in the wafer and inside the pyramid, 1 outside. The tetrahedra do not follow the pyramid faces, so the
# mesh study shows the convergence.
#
# **Reference.** (i) *Fresnel:* a flat wafer reflects $R=((n-1)/(n+1))^2=0.2998$ (M. Born and E. Wolf, *Principles of Optics*, 7th ed., §1.5).
# (ii) *Energy:* the lossless cell conserves power, the reflected plus the transmitted power of all orders is the incident power.
# (iii) *Effective medium:* for a period much smaller than the wavelength the pyramid acts as a stack of 400 thin layers whose
# permittivity follows from the area fraction $(1-s)^2$ of silicon at the relative height $s$ with the two-dimensional
# Bruggeman rule $f\frac{\varepsilon-\varepsilon_e}{\varepsilon+\varepsilon_e}+(1-f)\frac{1-\varepsilon_e}{1+\varepsilon_e}=0$ (D. G. Stavenga, S. Foletti, G. Palasantzas, K. Arikawa,
# *Proc. R. Soc. B* 273, 661, 2006); the impedance recursion over the layers gives the reflection. It is an estimate, which fails when
# the wavelength in the silicon approaches the period: here the period is 0.7 of it, so the estimate is only qualitative.

from functools import reduce

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import MappedElectromagneticMaterial
from onesim.meshing import PeriodicPair, TetrahedralMesher, scaled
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

period, wafer, index = 0.8e-6, 1e-6, 3.42
light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)

# ## Geometry and mesh
#
# `load` reads the cell with its named faces; the periodic pairs are matched node for node. Tetrahedra of 0.1 um for the sweeps
# (the wavelength in silicon is 0.88 um at 3 um), and 0.3 to 0.075 um for the mesh study. The pyramid tip is resolved only on the fine meshes: on the coarse ones the reflection
# is too small.

cell, pyramid = load("moth_eye_antireflection_cell.step"), load(
    "moth_eye_antireflection_cell_pyramid.step"
)
faces = cell.boundaries
pairs = (PeriodicPair(faces.left, faces.right), PeriodicPair(faces.front, faces.back))
meshes = {
    size: scaled(
        TetrahedralMesher(target_size=size, periodic_pairs=pairs).generate(cell), "um"
    )
    for size in (0.3, 0.2, 0.15, 0.1, 0.075)
}

view = plots.Camera(elevation=25, azimuth=-50)
fig = plots.figure(1, 2, size=(14, 6.5))
plots.geometry(
    [cell.named("cell"), pyramid.named("pyramid")],
    camera=view,
    length_unit="um",
    drawing_unit="um",
    title="One cell of the array (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[0.1],
    groups=("all",),
    legend=False,
    camera=view,
    length_unit="um",
    title=f"{meshes[0.1].cell_count} tetrahedra",
    ax=fig[1],
)
plots.show()

# ## Model
#
# The refractive index of the pyramid falls linearly in half width, from the full cell at the base of height $H$ to
# zero at the tip. `solve` returns the reflected power into the air, summed over all orders, and the total of all
# ports, which must be 1.


def solve(height, wavelength, size):
    inside = lambda x, y, z: (z < wafer) | (
        (
            np.abs(x - period / 2)
            <= period / 2 * (1 - (z - wafer) / (1e-6 * max(height, 1e-3)))
        )
        & (
            np.abs(y - period / 2)
            <= period / 2 * (1 - (z - wafer) / (1e-6 * max(height, 1e-3)))
        )
        & (z < wafer + 1e-6 * height)
    )
    model = FrequencyDomainMaxwell(
        domain=cell.volume,
        frequency=light / (1e-6 * wavelength),
        phasor_convention="exp(-i*omega*t)",
        amplitude_convention="peak",
        material=MappedElectromagneticMaterial(
            relative_permittivity=lambda x, y, z: np.where(
                inside(x, y, z), index**2, 1.0
            )
        ),
    )
    result = Simulation(
        problem=Problem(
            name="Moth-eye cell",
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
        mesh=meshes[size],
        numerics=Numerics(
            spatial=FiniteElement(element=Nedelec(order=2)),
            linear_solver=ComplexSparseDirect(),
        ),
    ).solve_stationary()
    efficiencies = diffraction_efficiencies(result, model)
    return sum(v for k, v in efficiencies.items() if k[0] == 0), sum(
        efficiencies.values()
    )


heights = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5])
wavelengths = np.arange(3.0, 5.01, 0.25)
by_height = {h: solve(h, 4.0, 0.1) for h in heights}
by_wavelength = {wl: solve(2.0, wl, 0.1) for wl in wavelengths}
study = {size: solve(2.0, 4.0, size) for size in meshes}

# ## Results
#
# The reflection against the height of the pyramids at 4 um and against the wavelength for 2 um pyramids, with the Fresnel value
# of the flat wafer and the effective-medium estimate; and the mesh study.

layers = 400
fraction = (1 - (np.arange(layers) + 0.5) / layers) ** 2
bruggeman = np.array(
    [
        (lambda r: r[np.argmax(r.real)])(
            np.roots([-1.0, q * (index**2 - 1) + (1 - q) * (1 - index**2), index**2])
        )
        for q in fraction
    ]
)
step = lambda z, e, height, wavelength: (
    lambda eta, delta: eta
    * (z + 1j * eta * np.tan(delta))
    / (eta + 1j * z * np.tan(delta))
)(1 / np.sqrt(e), 2 * np.pi / wavelength * np.sqrt(e) * height / layers)
estimate = (
    lambda height, wavelength: abs(
        (lambda z: (z - 1) / (z + 1))(
            reduce(
                lambda z, e: step(z, e, height, wavelength), bruggeman, 1 / index + 0j
            )
        )
    )
    ** 2
)
fresnel = ((index - 1) / (index + 1)) ** 2
print(f"flat wafer: R = {by_height[0.0][0]:.5f}, Fresnel {fresnel:.5f}")
print("\nheight [um] (4 um light)   R (FE)    R effective medium    R + T")
for h in heights[1:]:
    print(
        f"{h:10.2f}            {by_height[h][0]:10.5f} {estimate(h, 4.0):14.5f} {by_height[h][1]:17.6f}"
    )
print("\nwavelength [um] (2 um pyramids)   R (FE)    R effective medium    R + T")
for wl, (r, total) in by_wavelength.items():
    print(f"{wl:14.2f}               {r:10.5f} {estimate(2.0, wl):14.5f} {total:17.6f}")
print("\nmesh study, 2 um pyramids at 4 um: cell size [um]   tetrahedra   R")
for size, (r, total) in study.items():
    print(f"{size:46.2f} {meshes[size].cell_count:12d} {r:10.5f}")

# ## Figure
#
# Reflection against the height of the pyramids and against the wavelength, with the Fresnel value of the flat wafer and the
# effective-medium estimate.

fig = plots.figure(1, 2, size=(16, 6))
plots.line(
    heights,
    {"FE": [by_height[h][0] for h in heights]},
    reference={
        "effective medium": [estimate(h, 4.0) if h > 0 else fresnel for h in heights]
    },
    hlines={"Fresnel, flat wafer": fresnel},
    markers=True,
    xlabel="height of the pyramids [um]",
    ylabel="reflected power",
    title="Reflection at 4 um",
    legend="upper right",
    ax=fig[0],
)
plots.line(
    wavelengths,
    {"FE": [by_wavelength[wl][0] for wl in wavelengths]},
    reference={"effective medium": [estimate(2.0, wl) for wl in wavelengths]},
    hlines={"Fresnel, flat wafer": fresnel},
    markers=True,
    scale="logy",
    xlabel="wavelength [um]",
    ylabel="reflected power",
    title="Reflection of 2 um pyramids",
    legend="center right",
    ax=fig[1],
)
plots.show()

# ## Going further
#
# Change the period or the height in `moth_eye_antireflection_cell_geometry.py` and in `solve`; shorter wavelengths approach the period, a diffraction order
# of the silicon appears and the reflection of the effective-medium picture breaks down. Another substrate only changes `index`.
