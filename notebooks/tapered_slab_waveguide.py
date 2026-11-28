"""OneSimulation example: a tapered slab waveguide that widens from single-mode to multimode (2D).
Requires the installed, activated OneSimulation runtime.

A silicon nitride core in silica widens from 0.4 to 1.2 um, over a taper of 0, 4, 10 or 20 um, and the
fundamental mode of the thin guide is sent through it. The section, read from STEP files, is solved
with waveguide ports that resolve all modes of both guides. The port modes are compared with the exact
slab dispersion; the abrupt step is compared with the overlap of the exact mode profiles, and the
long taper approaches the adiabatic limit.
"""

# # Tapered slab waveguide
#
# A slab waveguide of core index $n_1=2.0$ in a cladding of index $n_2=1.45$ guides light of
# 1.55 um. With a core of 0.4 um thickness it carries one mode; widened to 1.2 um it carries three
# TE modes. A *taper* connects the two. If it is long compared with the beat length of the modes, the
# fundamental mode follows the widening and arrives in the fundamental mode of the wide guide
# (*adiabatic* transmission); a short taper, in the limit an abrupt step, excites other modes and
# radiates part of the light. Because the taper is symmetric about the axis, only the even modes can be
# excited.
#
# The section solves $E_z$ (TE) of the time-harmonic Maxwell equation; absorbing layers
# (`CartesianPML`) 0.8 um thick above and below take the radiation, and the waveguide ports run
# through them.
#
# | boundary | condition |
# |---|---|
# | `x_min` | waveguide port, the fundamental mode fed with 1 W/m, one more mode absorbed |
# | `x_max` | waveguide port, four modes |
# | `y_min`, `y_max` (behind the absorbing layers) | perfect electric conductor |
#
# The cladding and the four cores come from the STEP files `tapered_slab_waveguide.step` and
# `tapered_slab_waveguide_core_<length>.step`, written by `tapered_slab_waveguide_geometry.py` with the
# CAD objects of OneSimulation. The STEP parts are drawn in micrometres; `scaled` brings the mesh to
# metres.
#
# **Reference** (D. Marcuse, *Theory of Dielectric Optical Waveguides*, 2nd ed., §1.3 and §3.4). With
# $\kappa=k_0\sqrt{n_1^2-n_\mathrm{eff}^2}$ and $\gamma=k_0\sqrt{n_\mathrm{eff}^2-n_2^2}$ the TE modes of a slab of
# thickness $d$ satisfy $\kappa d=m\pi+2\arctan(\gamma/\kappa)$. Their profiles $u_m(y)$ are $\cos\kappa y$
# (even $m$) or $\sin\kappa y$ (odd $m$) in the core and decay as $e^{-\gamma|y|}$ outside. At an abrupt
# step between the thin guide (mode 0, constant $\beta_0$) and the wide guide (mode $m$, $\beta_m$) the power
# transmitted into mode $m$ is, to first order in the coupling and neglecting reflection and radiation,
#
# $$T_m=\frac{4\beta_0\beta_m}{(\beta_0+\beta_m)^2}\Big(\int u_0u_m\,\mathrm dy\Big)^2,$$
#
# with unit-normalised profiles. For a long taper $T_0\to1$.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import (
    CartesianPML,
    IsotropicElectromagneticMaterial,
    RegionwiseElectromagneticMaterial,
)
from onesim.meshing import TriangularMesher, scaled
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import ComplexSparseDirect
from onesim.physics.electromagnetics import (
    FrequencyDomainMaxwell,
    PerfectElectricConductor,
    SectionWaveguidePort,
    port_modes,
    scattering_parameters,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme
from scipy.optimize import brentq

theme.set()

core, cladding, thin, thick, wavelength = 2.0, 1.45, 0.4e-6, 1.2e-6, 1.55e-6
light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)
tapers = (0, 4, 10, 20)

# ## Geometry and mesh
#
# `load` reads the cladding and the cores; `section` cuts them at half thickness. Quadratic triangles
# of 80 nm in the cladding and 40 nm in the core. The mesh study at the end halves and doubles
# them.

cladding_part = load("tapered_slab_waveguide.step")
section = cladding_part.section((0, 0, 1), origin=(0, 0, 0.05))
sides = section.boundaries
cores = {
    length: load(f"tapered_slab_waveguide_core_{length}.step")
    .section((0, 0, 1), origin=(0, 0, 0.05))
    .named("core")
    for length in tapers
}
mesh_of = lambda length, size: scaled(
    TriangularMesher(
        target_size=size,
        embedded_regions=(cores[length],),
        region_sizes={"core": size / 2},
    ).generate(section),
    "um",
)
meshes = {length: mesh_of(length, 0.08) for length in tapers}

fig = plots.figure(1, 2, size=(18, 5.5))
plots.geometry(
    [
        cladding_part.named("cladding"),
        load("tapered_slab_waveguide_core_10.step").named("core"),
    ],
    camera=plots.Camera(elevation=60, azimuth=-90),
    title="Cladding and a 10 um taper (STEP)",
    length_unit="um",
    drawing_unit="um",
    ax=fig[0],
)
plots.mesh(
    meshes[10],
    groups=("all",),
    legend=False,
    title=f"{meshes[10].cell_count} quadratic triangles",
    length_unit="um",
    ax=fig[1],
)
plots.show()

# ## Model
#
# The damping of the absorbing layers grows quadratically over the outer 0.8 um above and below.
# The input port keeps two modes (the guided mode and the first mode of the absorbing layers), the
# output port four: the three guided modes of the wide guide and one more.

omega = 2 * np.pi * light / wavelength
material = CartesianPML(
    material=RegionwiseElectromagneticMaterial(
        {"core": IsotropicElectromagneticMaterial(relative_permittivity=core**2)},
        default=IsotropicElectromagneticMaterial(relative_permittivity=cladding**2),
    ),
    damping=lambda x, y, z: np.column_stack(
        (0 * x, 3 * omega * np.clip((np.abs(y) - 1.7e-6) / 0.8e-6, 0, None) ** 2, 0 * x)
    ),
)
model = FrequencyDomainMaxwell(
    domain=section.domain(),
    frequency=light / wavelength,
    material=material,
    polarization="Ez",
    phasor_convention="exp(-i*omega*t)",
    amplitude_convention="peak",
)
solve = lambda mesh: Simulation(
    problem=Problem(
        name="Taper",
        geometry=section,
        physics=(model,),
        boundary_conditions=(
            SectionWaveguidePort(
                physics=model, boundary=sides.x_min, modes=2, incident_power=1.0
            ),
            SectionWaveguidePort(physics=model, boundary=sides.x_max, modes=4),
            PerfectElectricConductor(physics=model, boundary=sides.y_min | sides.y_max),
        ),
    ),
    mesh=mesh,
    numerics=Numerics(
        spatial=FiniteElement(element=Lagrange(order=2)),
        linear_solver=ComplexSparseDirect(),
    ),
).solve_stationary()
results = {length: solve(mesh) for length, mesh in meshes.items()}
scattering = {
    length: scattering_parameters(result, model) for length, result in results.items()
}
study_meshes = {size: mesh_of(10, size) for size in (0.16, 0.12, 0.06)}
study = {
    size: scattering_parameters(solve(mesh), model)
    for size, mesh in study_meshes.items()
}

# ## Results
#
# The port modes against the exact slab dispersion, the power in the modes of the wide guide for every
# taper, and the abrupt step against the overlap estimate. Output mode 1 is odd and is not excited;
# "other" is what is neither reflected nor transmitted into a guided mode of the wide guide: radiation
# taken up by the absorbing layers.
# The profiles of the even modes are all that the symmetric taper excites.

k0 = 2 * np.pi / wavelength
neff = lambda d, m: brentq(
    lambda n: k0 * np.sqrt(core**2 - n**2) * d
    - m * np.pi
    - 2 * np.arctan(np.sqrt(n**2 - cladding**2) / np.sqrt(core**2 - n**2)),
    cladding + 1e-9,
    core - 1e-9,
)
port_in, port_out = port_modes(results[10], model)
print("port modes (effective index)    computed      exact")
print(
    f"  thin guide, mode 0           {port_in['effective_index'][0].real:.6f}    {neff(thin, 0):.6f}"
)
for m in range(3):
    print(
        f"  wide guide, mode {m}           {port_out['effective_index'][m].real:.6f}    {neff(thick, m):.6f}"
    )

y = np.linspace(-3e-6, 3e-6, 60001)
profile = lambda d, m: np.where(
    np.abs(y) < d / 2,
    np.cos(k0 * np.sqrt(core**2 - neff(d, m) ** 2) * y),
    np.cos(k0 * np.sqrt(core**2 - neff(d, m) ** 2) * d / 2)
    * np.exp(-k0 * np.sqrt(neff(d, m) ** 2 - cladding**2) * (np.abs(y) - d / 2)),
)
unit = lambda d, m: profile(d, m) / np.sqrt(np.trapezoid(profile(d, m) ** 2, y))
beta = lambda d, m: k0 * neff(d, m)
overlap = [
    4
    * beta(thin, 0)
    * beta(thick, m)
    / (beta(thin, 0) + beta(thick, m)) ** 2
    * np.trapezoid(unit(thin, 0) * unit(thick, m), y) ** 2
    for m in (0, 2)
]
print(
    "\ntaper length [um]   |S11|^2   T into mode 0   T into mode 1   T into mode 2   other"
)
for length, s in scattering.items():
    reflected = abs(s[(0, 0)]) ** 2
    transmitted = [abs(s[(1, 0)]) ** 2, abs(s[(1, 1)]) ** 2, abs(s[(1, 2)]) ** 2]
    print(
        f"{length:15d} {reflected:11.2e} {transmitted[0]:15.5f} {transmitted[1]:15.2e} {transmitted[2]:15.5f} {1 - reflected - sum(transmitted):11.2e}"
    )
print(
    f"abrupt step, overlap estimate: T into mode 0 {overlap[0]:.5f}, into mode 2 {overlap[1]:.5f}"
)
print(
    "\nmesh study, 10 um taper: cladding cell size [um]   triangles   T into mode 0   T into mode 2"
)
for size, s in {**study, 0.08: scattering[10]}.items():
    print(
        f"{size:46.2f} {({**study_meshes, 0.08: meshes[10]}[size]).cell_count:12d} {abs(s[(1, 0)]) ** 2:15.5f} {abs(s[(1, 2)]) ** 2:15.5f}"
    )

# ## Figure
#
# The power in the modes of the wide guide over the taper length, with the overlap estimate for the
# abrupt step (markers), and the electric field of the abrupt step and of the 10 um taper.

fig = plots.figure(1, 3, size=(21, 5.5))
plots.line(
    np.array(tapers, dtype=float),
    {
        "fundamental mode": [abs(scattering[length][(1, 0)]) ** 2 for length in tapers],
        "second even mode": [abs(scattering[length][(1, 2)]) ** 2 for length in tapers],
    },
    points={"overlap estimate, abrupt step": ([0.0, 0.0], overlap)},
    markers=True,
    xlabel="taper length [um]",
    ylabel="power in the output mode",
    title="Power in the modes of the wide guide",
    legend="center right",
    ax=fig[0],
)
for panel, length in ((1, 0), (2, 10)):
    x, yy = np.asarray(meshes[length].coordinates).T
    values = np.abs(
        results[length]
        .field(model.electric_field)
        .evaluate(np.column_stack((x, yy)))[:, 2]
    )
    plots.heatmap(
        x,
        yy,
        values,
        triangles=np.asarray(meshes[length].cells),
        limits=(0, np.percentile(values, 99.5)),
        label="|E_z| [V/m]",
        ylimits=(-1.7e-6, 1.7e-6),
        aspect="auto",
        title=f"{'Abrupt step' if length == 0 else f'Taper of {length} um'}",
        length_unit="um",
        ax=fig[panel],
    )
plots.show()

# ## Going further
#
# Change the end widths in `tapered_slab_waveguide_geometry.py`, or give the core a curved (parabolic) profile,
# which reaches the adiabatic limit with a shorter taper. A wide guide that carries only one mode
# (a core of 0.6 um) makes the output mode unique.
