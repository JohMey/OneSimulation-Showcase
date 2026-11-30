"""OneSimulation example: the apparent emissivity of a gray spherical cavity (3D).
Requires the installed, activated OneSimulation runtime.

A tungsten shell of 1 m inner radius is held at 2500 K on the outside and loses heat only through a small hole in its
wall. The inside of the shell is a gray diffuse surface of emissivity 0.5, yet the hole radiates almost like a black
body, because a ray that enters it is reflected many times before it finds the way out. Six apertures are read from
STEP files, meshed with tetrahedra, and solved as heat conduction in the shell coupled to a radiosity balance on the
cavity wall whose view factors are integrated on an independent surface mesh. The apparent emissivity of the hole is
compared with the classical cavity formula of radiation heat transfer, corrected for the conduction drop in the wall.
"""

# # Apparent emissivity of a spherical cavity
#
# A hole in the wall of an isothermal cavity is the oldest black-body source there is: radiation that enters it is
# reflected again and again before it can leave, so the hole emits far more than the gray wall material would on its
# own. A spherical cavity is the one shape for which this is exact arithmetic, because every point of a sphere's
# inner surface sees every other point, and the view factor between two parts of the surface is simply their area
# ratio.
#
# The cavity here has radius $R=1$ m and is cut into a tungsten shell of thickness $t=50$ mm, $k=175$ W/(m K). A cone through
# the shell opens a circular aperture of radius $a=R\sin\theta$ in the wall, where $\theta$ is the polar angle of the
# rim. The depth of the cavity below the aperture plane is $L=R(1+\cos\theta)$, and the six cases are run for
# $L/a=1.5,\ 2,\ 4,\ 8,\ 16,\ 32$. The wall of the cavity is diffuse and gray with $\varepsilon=0.5$, the surroundings
# are at 0 K, so nothing shines back in.
#
# One radiosity $J$ and one area-averaged wall temperature $T_w$ describe the cavity:
#
# $$J=\varepsilon\sigma T_w^4+(1-\varepsilon)G,\qquad G=F_{ww}J,\qquad q_{\mathrm{out}}=J-G ,$$
#
# while the shell carries the heat from the hot outside to the radiating wall,
#
# $$\nabla\cdot(k\nabla T)=0 .$$
#
# The apparent emissivity of the hole is $\varepsilon_{\mathrm{app}}=J/(\sigma T_o^4)$ with the outer wall temperature
# $T_o=2500$ K.
#
# | boundary | condition |
# |---|---|
# | `exterior` (outer sphere) | fixed temperature $T_o=2500$ K |
# | `cavity` (inner sphere) | diffuse gray surface-to-surface radiation, $\varepsilon=0.5$, no incoming radiation |
# | `lip` (conical bore) | thermally insulated |
#
# The six shells come from the CAD files `spherical_cavity_apparent_emissivity_<L/a>.step`, written by
# `spherical_cavity_apparent_emissivity_geometry.py` with the CAD objects of OneSimulation.
#
# **Reference.** (i) *Geometry.* For a sphere the view factor from the cavity wall to the aperture equals the area
# ratio $f=A_a/A_w=1/(1+(L/a)^2)$, and the wall area is $A_w=4\pi R^2(L/a)^2/(1+(L/a)^2)$ — both exact.
# (ii) *Enclosure algebra.* An isothermal gray spherical cavity has the apparent emissivity
# $\varepsilon_{\mathrm{iso}}=\varepsilon/(\varepsilon+(1-\varepsilon)f)$, the classical aperture correction of
# A. Gouffé, *Revue d'Optique* 24, 1 (1945), and of R. Siegel and J. R. Howell, *Thermal Radiation Heat Transfer*,
# 4th ed., Taylor & Francis 2002, for the diffuse-gray enclosure. (iii) *Conduction drop.* The wall is not at 2500 K:
# the escaping flux $q=fJ$ is conducted radially through the shell, $T_o-T_w=qR^2(1/R-1/(R+t))/k$. Together with (ii)
# this closes a lumped reference model, $\varepsilon_{\mathrm{app}}=\varepsilon_{\mathrm{iso}}(T_w/T_o)^4$, that needs
# no simulation. (iv) *Conservation.* In the steady state the power entering through the outer sphere must equal the
# power leaving through the aperture.

from functools import partial

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import IsotropicSolid
from onesim.meshing import FaceMesher, TetrahedralMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.physics.heat_transfer import (
    FixedTemperature,
    HeatConduction,
    HeatFlux,
    RadiatingFace,
    SurfaceRadiationBoundary,
    SurfaceToSurfaceRadiation,
    TriangulatedRadiationFaces,
    diffuse_exchange_kernel,
    diffuse_surface_exchange,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme
from scipy.optimize import brentq

theme.set()

radius, thickness, conductivity = 1.0, 0.05, 175.0
emissivity, outer_temperature, sigma = 0.5, 2500.0, 5.670374419e-8
ratios = (1.5, 2.0, 4.0, 8.0, 16.0, 32.0)

# ## Geometry and mesh
#
# `load` reads the six shells with their named faces. Each is filled with tetrahedra of at most 0.19 m, which the
# 50 mm wall thins out by itself; the deepest case is meshed a second time at 0.12 m for the refinement study.

parts = {
    ratio: load(
        f"spherical_cavity_apparent_emissivity_{str(ratio).replace('.', 'p')}.step"
    )
    for ratio in ratios
}
meshes = {
    (ratio, 0.19): TetrahedralMesher(target_size=0.19, grading=0.3).generate(
        parts[ratio]
    )
    for ratio in ratios
} | {(4.0, 0.12): TetrahedralMesher(target_size=0.12, grading=0.3).generate(parts[4.0])}

view = plots.Camera(elevation=35, azimuth=-55)
fig = plots.figure(1, 3, size=(21, 6))
for panel, ratio in enumerate((1.5, 32.0)):
    plots.geometry(
        parts[ratio],
        selection={"aperture lip": parts[ratio].boundaries.lip},
        labels=False,
        camera=view,
        title=f"Shell with the aperture of L/a = {ratio}",
        ax=fig[panel],
    )
plots.mesh(
    meshes[(1.5, 0.19)],
    groups=("all",),
    legend=False,
    title=f"L/a = 1.5: {meshes[(1.5, 0.19)].cell_count} tetrahedra",
    ax=fig[2],
)
plots.show()

# ## Model
#
# `SurfaceToSurfaceRadiation` carries the enclosure, `SurfaceRadiationBoundary` ties it to the conduction field: the
# wall temperature of the patch is the area-weighted mean of the finite-element trace, and the outward power returns
# to the heat balance through the transpose of the same weights. The view factors are integrated on their own
# triangulation of the CAD face, 0.08 m here, independent of the tetrahedral mesh. Newton's method starts from 2300 K.
# The temperature in the shell is almost purely radial and nearly linear across the 50 mm wall, so linear tetrahedra
# with a third-order quadrature carry it; the refinement at the end of the results confirms that.

tungsten = IsotropicSolid(
    density=17800.0,
    specific_heat_capacity=132.0,
    thermal_conductivity=conductivity,
    youngs_modulus=360e9,
    poisson_ratio=0.28,
    thermal_expansion_coefficient=4.5e-6,
)
heats = {
    ratio: HeatConduction(domain=parts[ratio].domain(), material=tungsten)
    for ratio in ratios
}
numerics = {
    ratio: Numerics(
        spatial=FiniteElement(element=Lagrange(order=1), quadrature_order=3),
        nonlinear_solver=Newton(
            linear_solver=SparseDirect(),
            absolute_tolerance=1e-6,
            relative_tolerance=1e-8,
            maximum_iterations=40,
        ),
        initial_guess={heats[ratio].temperature: 2300.0},
    )
    for ratio in ratios
}

main = tuple((ratio, 0.19, 0.08) for ratio in ratios)
refinement = (
    (4.0, 0.19, 0.16),
    (4.0, 0.19, 0.12),
    (4.0, 0.19, 0.08),
    (4.0, 0.12, 0.08),
)
cases = main + tuple(case for case in refinement if case not in main)
radiations = {
    case: SurfaceRadiationBoundary(
        physics=heats[case[0]],
        radiation=SurfaceToSurfaceRadiation(
            faces=(
                RadiatingFace(
                    name="cavity",
                    geometry=parts[case[0]],
                    boundary=parts[case[0]].boundaries.cavity,
                    emissivity=emissivity,
                ),
            ),
            closed_enclosure=False,
            tolerance=1e-8,
        ),
        sample=TriangulatedRadiationFaces(
            mesher=FaceMesher(target_size=case[2], grading=0.3), quadrature_order=2
        ),
        exchange=partial(
            diffuse_surface_exchange, directional_kernel=diffuse_exchange_kernel
        ),
        linear_solve=np.linalg.solve,
        external_irradiation=0.0,
    )
    for case in cases
}
results = {
    case: Simulation(
        problem=Problem(
            name="Radiating spherical cavity",
            geometry=parts[case[0]],
            physics=(heats[case[0]],),
            boundary_conditions=(
                FixedTemperature(
                    physics=heats[case[0]],
                    boundary=parts[case[0]].boundaries.exterior,
                    value=outer_temperature,
                ),
                HeatFlux(
                    physics=heats[case[0]],
                    boundary=parts[case[0]].boundaries.lip,
                    value=0.0,
                ),
                radiations[case],
            ),
        ),
        mesh=meshes[(case[0], case[1])],
        numerics=numerics[case[0]],
    ).solve_stationary()
    for case in cases
}

# ## Results
#
# The radiosity response gives $J$, $G$ and the power through the aperture per patch; the exchange quantities are read
# back as $F_{ww}=G/J$ and $A_w=P_{\mathrm{out}}/(J-G)$. The lumped reference model of the introduction is solved for
# every aperture with a scalar root find.

balances = {case: radiations[case].response(results[case]) for case in cases}
fields = {case: results[case].field(heats[case[0]].temperature) for case in cases}
walls = {
    case: np.asarray(fields[case].sample(along=parts[case[0]].boundaries.cavity).values)
    for case in cases
}
fraction = {ratio: 1.0 / (1.0 + ratio**2) for ratio in ratios}
isothermal = {
    ratio: emissivity / (emissivity + (1.0 - emissivity) * fraction[ratio])
    for ratio in ratios
}
resistance = radius**2 * (1.0 / radius - 1.0 / (radius + thickness)) / conductivity
wall_model = {
    ratio: brentq(
        lambda temperature, ratio=ratio: outer_temperature
        - temperature
        - resistance * sigma * fraction[ratio] * isothermal[ratio] * temperature**4,
        0.5 * outer_temperature,
        outer_temperature,
    )
    for ratio in ratios
}
emitted = {
    case: balances[case].radiosity[0] / (sigma * outer_temperature**4) for case in cases
}
model = {
    ratio: isothermal[ratio] * (wall_model[ratio] / outer_temperature) ** 4
    for ratio in ratios
}
apertures = {
    case: 1 - balances[case].irradiation[0] / balances[case].radiosity[0]
    for case in cases
}
areas = {
    case: balances[case].outward_power[0]
    / (balances[case].radiosity[0] - balances[case].irradiation[0])
    for case in cases
}

print(
    "L/a    aperture radius [m]   wall area [m^2]: computed      exact   aperture view factor: computed      exact"
    "   deviation"
)
for case in main:
    ratio = case[0]
    print(
        f"{ratio:5.1f} {2 * ratio * radius / (1 + ratio**2):21.5f} {areas[case]:26.4f} "
        f"{4 * np.pi * radius**2 * (1 - fraction[ratio]):10.4f} {apertures[case]:32.6f} {fraction[ratio]:10.6f} "
        f"{apertures[case] - fraction[ratio]:+11.2e}"
    )
print(
    "L/a    tetrahedra   cavity wall [K]: lowest       mean      model   apparent emissivity: computed      model"
    "   deviation   aperture power [MW]   steady-state residual"
)
for case in main:
    ratio = case[0]
    residual = fields[case].boundary_flux(parts[ratio].boundaries.exterior) + fields[
        case
    ].boundary_flux(parts[ratio].boundaries.cavity)
    print(
        f"{ratio:5.1f} {meshes[(ratio, case[1])].cell_count:12d} {walls[case].min():24.2f} {walls[case].mean():10.2f} "
        f"{wall_model[ratio]:10.2f} {emitted[case]:35.6f} {model[ratio]:10.6f} "
        f"{emitted[case] - model[ratio]:+11.2e} {1e-6 * balances[case].outward_power[0]:21.4f} "
        f"{abs(residual) / balances[case].outward_power[0]:23.2e}"
    )
print(
    f"largest deviation from the lumped model: {max(abs(emitted[case] - model[case[0]]) for case in main):.2e} in the "
    f"apparent emissivity, {max(abs(apertures[case] - fraction[case[0]]) for case in main):.2e} in the aperture "
    f"view factor, {max(abs(walls[case].mean() - wall_model[case[0]]) for case in main):.2f} K in the wall temperature"
)
print(
    "refinement at L/a = 4: tetrahedra   radiation triangle size [m]   aperture view factor   apparent emissivity"
)
for case in refinement:
    print(
        f"{meshes[(case[0], case[1])].cell_count:34d} {case[2]:29.2f} {apertures[case]:22.6f} {emitted[case]:21.6f}"
    )
print(
    f"exact aperture view factor at L/a = 4: {fraction[4.0]:.6f}, lumped model {model[4.0]:.6f}"
)

# ## Figure
#
# The apparent emissivity against the depth-to-aperture ratio, with the isothermal cavity as the upper bound the
# conduction drop keeps the simulation below; the aperture view factor against the exact area ratio; and the
# temperature of the cavity wall, which falls further below 2500 K the wider the hole is.

fig = plots.figure(1, 3, size=(21, 6))
plots.line(
    np.array(ratios),
    {"OneSimulation": [emitted[case] for case in main]},
    reference={
        "gray cavity with the conduction drop": [model[ratio] for ratio in ratios],
        "isothermal gray cavity": [isothermal[ratio] for ratio in ratios],
    },
    markers=True,
    scale="logx",
    xlabel="depth-to-aperture ratio L/a",
    ylabel="apparent emissivity",
    title="Apparent emissivity of the hole",
    legend="lower right",
    ax=fig[0],
)
plots.line(
    np.array(ratios),
    {"OneSimulation": [apertures[case] for case in main]},
    reference={"exact area ratio 1/(1+(L/a)^2)": [fraction[ratio] for ratio in ratios]},
    markers=True,
    scale="loglog",
    xlabel="depth-to-aperture ratio L/a",
    ylabel="view factor wall to aperture",
    title="Aperture view factor",
    legend="lower left",
    ax=fig[1],
)
plots.line(
    np.array(ratios),
    {
        "cavity wall, mean": [walls[case].mean() for case in main],
        "cavity wall, lowest": [walls[case].min() for case in main],
    },
    reference={"radial conduction model": [wall_model[ratio] for ratio in ratios]},
    markers=True,
    scale="logx",
    xlabel="depth-to-aperture ratio L/a",
    ylabel="temperature [K]",
    title="Cavity wall below the 2500 K outer wall",
    legend="lower right",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Give `RadiatingFace` an emissivity law instead of a constant and the gray wall becomes a real material whose
# emissivity follows the local temperature. Splitting the cavity into several named faces resolves a wall that is no
# longer isothermal — the deep end of a long cavity is colder than the rim. A thinner shell or a worse conductor
# raises the conduction drop until the hole, not the wall, sets the temperature of the source.
