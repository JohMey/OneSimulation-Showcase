"""OneSimulation example: exploiting symmetry planes in a waveguide model (3D).
Requires the installed, activated OneSimulation runtime.

A rectangular waveguide with a metal ball at its centre is solved three times with Nédélec elements
and waveguide ports: as a whole, as the half behind its vertical mid-plane and as the quarter behind both
mid-planes, with a magnetic wall on the first and an electric wall on the second. The reduced models
give the same scattering parameters as the whole guide, at a fraction of the cost.
"""

# # Exploiting symmetry in a waveguide model
#
# A hollow rectangular waveguide of width $a=22.86$ mm and height $b=10.16$ mm (WR-90) carries the
# TE$_{10}$ wave of the X band. Its only electric field component $E_z$ runs across the height and
# varies as $\sin(\pi y/a)$ across the width. A metal ball of radius 4.2 mm sits in the middle of the
# guide, 60 mm long, and reflects part of the wave. The guide, the ball and the wave are all symmetric
# about the planes $y=a/2$ and $z=b/2$, so a quarter of the guide holds all the information:
#
# - on $y=a/2$ the field $E_z$ lies in the plane and has a maximum: the tangential electric field is
#   even, the plane is a **perfect magnetic conductor**;
# - on $z=b/2$ the field $E_z$ is normal to the plane and even about it: the tangential electric field
#   vanishes, the plane is a **perfect electric conductor**.
#
# | faces | whole guide | half guide | quarter guide |
# |---|---|---|---|
# | `port_in`, `port_out` | waveguide ports, TE$_{10}$ fed with 1 W | same, fed with 0.5 W | same, fed with 0.25 W |
# | `metal` (walls), `ball` | perfect electric conductor | same | same |
# | `mirror_y` ($y=a/2$) | – | perfect magnetic conductor | perfect magnetic conductor |
# | `mirror_z` ($z=b/2$) | – | – | perfect electric conductor |
#
# The three bodies come from the CAD files `waveguide_symmetry_full.step`, `waveguide_symmetry_half.step`
# and `waveguide_symmetry_quarter.step`, written by `waveguide_symmetry_reduction_geometry.py` with the
# CAD objects of OneSimulation.
#
# **Reference.** The whole guide is the reference: the S-parameters of the reduced models must
# agree with it when the meshes are refined. In addition the TE$_{10}$ propagation constant of every
# port, $\beta=\sqrt{k_0^2-(\pi/a)^2}$ (D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley 2012,
# §3.3), must be the same in the half and the quarter port as in the whole port, and the lossless
# ball conserves power, $|S_{11}|^2+|S_{21}|^2=1$.

import time

import numpy as np
from onesim.cad.d2 import Plane
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import IsotropicElectromagneticMaterial
from onesim.meshing import TetrahedralMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Nedelec
from onesim.numerics.linear import ComplexSparseDirect, PortModeEigenSolver
from onesim.physics.electromagnetics import (
    FrequencyDomainMaxwell,
    PerfectElectricConductor,
    PerfectMagneticConductor,
    SectionWaveguidePort,
    port_modes,
    scattering_parameters,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme
from scipy.linalg import eig
from scipy.sparse.linalg import eigs

theme.set()

light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)

# ## Geometry and mesh
#
# `load` reads the three bodies with their named faces. Each is meshed with quadratic tetrahedra,
# curved to follow the ball, of at most 5, 4, 3 and 2.5 mm; the reduced bodies get the same cell size as the whole guide, so
# they have about half and a quarter of its cells.

names = ("full", "half", "quarter")
parts = {name: load(f"waveguide_symmetry_reduction_{name}.step") for name in names}
sizes = (0.005, 0.004, 0.003, 0.0025)
meshes = {
    (name, size): TetrahedralMesher(target_size=size, geometry_order=2).generate(part)
    for name, part in parts.items()
    for size in sizes
}

view = plots.Camera(elevation=30, azimuth=-55)
fig = plots.figure(1, 3, size=(20, 5.5))
for index, name in enumerate(names):
    faces = parts[name].boundaries
    selection = {"ports": faces.port_in | faces.port_out, "ball": faces.ball}
    selection.update({"magnetic wall": faces.mirror_y} if name != "full" else {})
    selection.update({"electric wall": faces.mirror_z} if name == "quarter" else {})
    plots.geometry(
        parts[name],
        selection=selection,
        labels=False,
        camera=view,
        title=f"{name} guide: {meshes[(name, 0.004)].cell_count} tetrahedra at 4 mm",
        ax=fig[index],
    )
plots.show()

# ## Model
#
# The ports compute the modes of their face with an explicit eigen solver. The incident power is
# 1 W, 0.5 W and 0.25 W, so that every model feeds the same power density. The first
# study fixes the frequency at 10 GHz and refines the mesh; the second sweeps the X band on the 3 mm
# meshes.

power = {"full": 1.0, "half": 0.5, "quarter": 0.25}
modes = PortModeEigenSolver(dense_limit=500, tolerance=1e-10, dense=eig, krylov=eigs)
model = lambda name, frequency: FrequencyDomainMaxwell(
    domain=parts[name].volume,
    frequency=frequency,
    material=IsotropicElectromagneticMaterial(),
    phasor_convention="exp(-i*omega*t)",
    amplitude_convention="peak",
)
solve = lambda name, size, m: Simulation(
    problem=Problem(
        name="Guide with a ball",
        geometry=parts[name],
        physics=(m,),
        boundary_conditions=(
            SectionWaveguidePort(
                mode_solver=modes,
                physics=m,
                boundary=parts[name].boundaries.port_in,
                modes=1,
                incident_power=power[name],
            ),
            SectionWaveguidePort(
                mode_solver=modes,
                physics=m,
                boundary=parts[name].boundaries.port_out,
                modes=1,
            ),
            PerfectElectricConductor(
                physics=m,
                boundary=parts[name].boundaries.metal | parts[name].boundaries.ball,
            ),
            *(
                (
                    PerfectElectricConductor(
                        physics=m, boundary=parts[name].boundaries.mirror_z
                    ),
                )
                if name == "quarter"
                else ()
            ),
            *(
                (
                    PerfectMagneticConductor(
                        physics=m, boundary=parts[name].boundaries.mirror_y
                    ),
                )
                if name != "full"
                else ()
            ),
        ),
    ),
    mesh=meshes[(name, size)],
    numerics=Numerics(
        spatial=FiniteElement(element=Nedelec(order=2)),
        linear_solver=ComplexSparseDirect(),
    ),
).solve_stationary()

timing, study = {}, {}
for name in names:
    for size in sizes:
        start = time.perf_counter()
        study[(name, size)] = solve(name, size, m := model(name, 10e9)), m
        timing[(name, size)] = time.perf_counter() - start

sweep_frequencies = np.arange(8.4e9, 12.01e9, 0.3e9)
sweep = {}
for name in names:
    sweep[name] = {
        f: scattering_parameters(solve(name, 0.003, m := model(name, f)), m)
        for f in sweep_frequencies
    }

# ## Results
#
# The scattering parameters at 10 GHz for every mesh, and their difference to the whole guide on the same
# mesh size; the propagation constant of the port mode; the power balance; and the cost of the finest
# models.

s10 = {key: scattering_parameters(*pair) for key, pair in study.items()}
k0 = 2 * np.pi * 10e9 / light
exact = np.sqrt(k0**2 - (np.pi / 0.02286) ** 2)
print(
    "cell size [mm]   model     tetrahedra   S11                  S21                  |S21|^2    |S11|^2+|S21|^2-1   |S21 - S21(full)|   time [s]"
)
for size in sizes:
    for name in names:
        s = s10[(name, size)]
        print(
            f"{1e3 * size:12.1f}   {name:8s} {meshes[(name, size)].cell_count:9d}   {s[(0, 0)].real:+.5f}{s[(0, 0)].imag:+.5f}j   {s[(1, 0)].real:+.5f}{s[(1, 0)].imag:+.5f}j   "
            f"{abs(s[(1, 0)]) ** 2:.5f}   {abs(s[(0, 0)]) ** 2 + abs(s[(1, 0)]) ** 2 - 1:+17.1e}   {abs(s[(1, 0)] - s10[('full', size)][(1, 0)]):17.2e}   {timing[(name, size)]:7.1f}"
        )
print("TE10 propagation constant of the input port at 10 GHz, 1/m:")
for name in names:
    beta = k0 * port_modes(*study[(name, 0.0025)])[0]["effective_index"][0]
    print(
        f"  {name:8s} {beta.real:.4f}   exact {exact:.4f}   deviation {beta.real / exact - 1:+.1e}"
    )
print(
    f"cost at {1e3 * sizes[-1]:.1f} mm: "
    + ", ".join(
        f"{name} {meshes[(name, sizes[-1])].cell_count} tetrahedra in {timing[(name, sizes[-1])]:.0f} s"
        for name in names
    )
)
print(
    "largest difference over 8.4-12 GHz at 3 mm: "
    + ", ".join(
        f"{name} {max(abs(sweep[name][f][(1, 0)] - sweep['full'][f][(1, 0)]) for f in sweep_frequencies):.1e}"
        for name in names[1:]
    )
    + " (S21), "
    + ", ".join(
        f"{name} {max(abs(sweep[name][f][(0, 0)] - sweep['full'][f][(0, 0)]) for f in sweep_frequencies):.1e}"
        for name in names[1:]
    )
    + " (S11)"
)

# ## Figure
#
# Transmission and reflection of the ball over the band for the three models, the difference of the
# reduced models to the whole guide over the mesh size, and the electric field in the plane $z=b/2$ at 10 GHz: the whole
# guide, and the quarter, which fills the lower half of that plane.

fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    sweep_frequencies / 1e9,
    {
        **{
            f"|S21|^2, {name}": [
                abs(sweep[name][f][(1, 0)]) ** 2 for f in sweep_frequencies
            ]
            for name in ("full",)
        },
        **{
            f"|S11|^2, {name}": [
                abs(sweep[name][f][(0, 0)]) ** 2 for f in sweep_frequencies
            ]
            for name in ("full",)
        },
    },
    points={
        f"|S21|^2, {name}": (
            sweep_frequencies[::2] / 1e9,
            [abs(sweep[name][f][(1, 0)]) ** 2 for f in sweep_frequencies[::2]],
        )
        for name in names[1:]
    },
    xlabel="frequency [GHz]",
    ylabel="power fraction",
    title="Ball in the WR-90 guide",
    legend="center right",
    ax=fig[0],
)
plots.line(
    1e3 * np.array(sizes),
    {
        name: [
            abs(s10[(name, size)][(1, 0)] - s10[("full", size)][(1, 0)])
            for size in sizes
        ]
        for name in names[1:]
    },
    markers=True,
    scale="loglog",
    xlabel="cell size [mm]",
    ylabel="|S21 - S21 (whole guide)|",
    title="Difference to the whole guide at 10 GHz",
    ax=fig[1],
)
plots.line(
    1e3 * np.array(sizes),
    {name: [timing[(name, size)] for size in sizes] for name in names},
    markers=True,
    scale="loglog",
    xlabel="cell size [mm]",
    ylabel="time for mesh, assembly and solution [s]",
    title="Cost of the three models",
    ax=fig[2],
)
plots.show()

plane = Plane(origin=(0.0, 0.0, 0.00508 - 1e-6), normal=(0, 0, 1))
fig = plots.figure(1, 2, size=(18, 5))
for index, name in enumerate(("full", "quarter")):
    plots.section(
        study[(name, 0.0025)][0].field(study[(name, 0.0025)][1].electric_field),
        plane=plane,
        component=lambda E, position: np.linalg.norm(E, axis=1),
        limits=(0, 3000),
        contours=14,
        label="|E| [V/m]",
        title=f"{name} model, plane z = b/2",
        ax=fig[index],
    )
plots.show()

# ## Going further
#
# Move the ball off the axis in `waveguide_symmetry_reduction_geometry.py` and the symmetry planes
# disappear one after the other: the quarter model is no longer valid, and only the whole guide is. A
# ball displaced along the guide keeps both planes, so the reduced models still apply.
