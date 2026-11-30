"""OneSimulation example: sound scattered by an elastic aluminium cylinder in water (3D, acoustic-structure interaction).
Requires the installed, activated OneSimulation runtime.

A 60 kHz plane wave in water meets an aluminium cylinder of 10 mm diameter and 20 mm length at an oblique angle. The
water and the cylinder are read from STEP files and meshed as one body with the cylinder embedded, so that the two
meshes share the interface; the harmonic pressure in the water and the harmonic displacement of the solid are solved
together, the pressure loading the solid and the normal acceleration of the solid driving the water. A second run holds
the cylinder fixed and gives the sound-hard scatterer. The interface area, the power exchanged across the interface, the
difference to the sound-hard case and a mesh study check the result.
"""

# # Sound scattered by an elastic cylinder in water
#
# An ultrasonic plane wave $p_\mathrm i=p_0\,\mathrm e^{-\mathrm i\mathbf k\cdot\mathbf x}$ of 1 Pa at $f=60$ kHz travels through
# water ($\rho=997$ kg/m³, $c=1500$ m/s, wavelength 25 mm) in the direction $(0.75,\,-\sqrt3/4,\,-0.5)$ and meets an aluminium
# cylinder ($E=69$ GPa, $\nu=0.33$, $\rho_\mathrm s=2730$ kg/m³) of radius $a=5$ mm and length $L=20$ mm. The total pressure
# $p=p_\mathrm i+p_\mathrm s$ obeys the Helmholtz equation, the cylinder the equations of harmonic elasticity, and both are
# coupled on the wetted surface:
#
# $$\nabla^2p+k^2p=0,\qquad \nabla\cdot\boldsymbol\sigma(\mathbf u)+\rho_\mathrm s\omega^2\mathbf u=0,\qquad
#   \boldsymbol\sigma\,\mathbf n=-p\,\mathbf n,\qquad \frac{\partial p}{\partial n}=\rho\,\omega^2\,\mathbf u\cdot\mathbf n .$$
#
# | boundary | condition |
# |---|---|
# | `interface`, the wetted surface of the cylinder | pressure load on the solid, normal acceleration into the water |
# | `outer`, sphere of radius $R=30$ mm | first-order outgoing spherical wave for $p_\mathrm s$ ($kR=7.5$) |
# | `interface` in the sound-hard run | $\mathbf u=0$: the surface does not move |
#
# The longitudinal wavelength in aluminium is about 100 mm, so the cylinder is small against it and responds almost as a
# rigid body: the aluminium-water impedance ratio of about 11 makes the surface nearly sound-hard, and the second run shows
# how much the elasticity changes the field.
#
# The bodies come from the CAD files `elastic_cylinder_acoustic_scattering.step` (the whole sphere), `_water.step` and
# `_cylinder.step`, written by `elastic_cylinder_acoustic_scattering_geometry.py` with the CAD objects of OneSimulation.
#
# **Reference.** There is no closed form for a finite elastic cylinder (the infinite cylinder and the sphere have one; see
# M. C. Junger and D. Feit, *Sound, Structures, and Their Interaction*, 2nd ed., MIT Press 1986, ch. 10), so the check rests on
# conservation and convergence. (i) The wetted area of the meshes against $2\pi a(a+L)$; the coupling needs straight-sided
# tetrahedra, so the faceted cylinder keeps a deficit of 1.4 % that refinement does not remove. (ii) Power: the time-averaged work
# the water does on the solid, $\tfrac12\mathrm{Re}\,\mathbf p^\dagger\mathbf q$ with the volume velocities $\mathbf q$ of the
# interface, equals the work the solid receives, $\tfrac12\mathrm{Re}\,\mathbf v^\dagger\mathbf F$; for a lossless solid both
# vanish against the reactive power $\tfrac12|\mathbf v^\dagger\mathbf F|$. (iii) The sound-hard run as the stiff limit.
# (iv) Two meshes, 4.5 and 3 mm (a sixth and a ninth of the 25 mm wavelength, with quadratic elements).

import numpy as np
from onesim.cad.exchange import load
from onesim.meshing import TetrahedralMesher, region_mesh
from onesim.numerics.linear import ComplexSparseDirect
from onesim.physics.acoustics import (
    BackgroundPressureField,
    HarmonicAcousticStructure,
    PressureAcoustics,
    SphericalWaveRadiation,
)
from onesim.physics.solid_mechanics import SmallStrainSolid
from onesim.visualization import plots, theme
from scipy.interpolate import LinearNDInterpolator

theme.set()

# ## Geometry and meshes
#
# The sphere is meshed with the cylinder as an embedded region, so the tetrahedra of water and metal meet face to face;
# `region_mesh` then splits the mesh into the water mesh and the cylinder mesh, each with the faces of its own body, and
# the coupling finds the same triangles on both sides of the interface.

sphere, water, metal = (
    load(f"elastic_cylinder_acoustic_scattering{name}.step")
    for name in ("", "_water", "_cylinder")
)
radius, length, outer = 0.005, 0.020, 0.030
sizes = (0.0045, 0.003)
whole = {
    size: TetrahedralMesher(
        target_size=size, grading=0.3, embedded_regions=(metal.named("cylinder"),)
    ).generate(sphere)
    for size in sizes
}
meshes = {
    size: (
        region_mesh(mesh, water, geometry=water),
        region_mesh(mesh, metal, geometry=metal),
    )
    for size, mesh in whole.items()
}

view = plots.Camera(elevation=25, azimuth=-55)
fig = plots.figure(1, 2, size=(15, 7))
plots.geometry(
    water,
    selection={
        "outer sphere": water.boundaries.outer,
        "wetted surface": water.boundaries.interface,
    },
    labels=False,
    camera=view,
    length_unit="mm",
    title="Water around the cylinder (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[sizes[0]][1],
    groups=("all",),
    legend=False,
    camera=view,
    length_unit="mm",
    title=f"Cylinder: {meshes[sizes[0]][1].cell_count} tetrahedra, water: {meshes[sizes[0]][0].cell_count}",
    ax=fig[1],
)
plots.show()

# ## Model
#
# `PressureAcoustics` on the water domain with the plane wave as background field, `SmallStrainSolid` for the aluminium (the
# material law alone; its mesh and interface are given to the coupling), and `HarmonicAcousticStructure` binding both on their
# meshes with quadratic Lagrange tetrahedra for pressure and displacement (`pressure_order`, `solid_order`) and a fifth-order
# quadrature; the radiation condition belongs to the acoustic side, the fixed displacements of the sound-hard run to the solid side.

density, sound_speed, frequency = 997.0, 1500.0, 60e3
omega = 2 * np.pi * frequency
incident = BackgroundPressureField.plane_wave(
    density=density,
    sound_speed=sound_speed,
    direction=(0.75, -np.sqrt(3) / 4, -0.5),
    amplitude=1.0,
)
acoustics = PressureAcoustics(
    domain=water.domain(),
    density=density,
    sound_speed=sound_speed,
    frequency=frequency,
    background_field=incident,
)
aluminium = SmallStrainSolid(
    youngs_modulus=69e9, poisson_ratio=0.33, kinematics="volume"
)
radiation = SphericalWaveRadiation(
    physics=acoustics,
    boundary=water.boundaries.outer,
    density=density,
    sound_speed=sound_speed,
    radius=outer,
)
fixed = tuple(
    (metal.boundaries.interface, component, 0.0) for component in ("x", "y", "z")
)
solve = lambda size, displacements: HarmonicAcousticStructure(
    acoustics,
    aluminium,
    acoustic_mesh=meshes[size][0],
    solid_mesh=meshes[size][1],
    acoustic_interface=water.boundaries.interface,
    solid_interface=metal.boundaries.interface,
    acoustic_conditions=(radiation,),
    solid_density=2730.0,
    displacements=displacements,
    pressure_order=2,
    solid_order=2,
    quadrature_order=5,
    linear_solver=ComplexSparseDirect(),
).solve()
results = {
    (size, name): solve(size, displacements)
    for size in sizes
    for name, displacements in (("elastic", ()), ("sound-hard", fixed))
}

# ## Results
#
# The wetted area, the strength of the scattered field and the change the elasticity makes against the sound-hard
# cylinder (both on a fixed circle of 15 mm radius, so that the two meshes are compared at the same points), the largest
# displacement and the power balance of the interface, for both meshes.

angle = np.linspace(0.0, 2 * np.pi, 361)
circle = np.column_stack(
    (0.015 * np.cos(angle), 0.015 * np.sin(angle), np.zeros_like(angle))
)
on_circle = lambda result: LinearNDInterpolator(
    result.pressure_coordinates, result.pressure
)(circle)
print(
    f"wetted area: {', '.join(f'{results[(size, 'elastic')].interface_measure:.6e} m^2 at {1e3 * size:.1f} mm' for size in sizes)}; exact 2 pi a (a + L) = {2 * np.pi * radius * (radius + length):.6e} m^2"
)
print(
    "mesh [mm]   |p_s| / |p_i|   |p - p_hard| / |p_i|   max |u| [m]   work of the water on the solid [W]   work received by the solid [W]   reactive power [W]   net interface power [W]"
)
for size in sizes:
    elastic, hard = results[(size, "elastic")], results[(size, "sound-hard")]
    p_in = incident.sample_pressure(omega, circle)
    velocity = -1j * omega * elastic.displacement
    print(
        f"{1e3 * size:9.1f} {np.linalg.norm(on_circle(elastic) - p_in) / np.linalg.norm(p_in):14.4f} {np.linalg.norm(on_circle(elastic) - on_circle(hard)) / np.linalg.norm(p_in):21.4f} "
        f"{np.max(np.linalg.norm(elastic.displacement, axis=1)):13.3e} {0.5 * np.vdot(elastic.pressure, elastic.interface_volume_velocity).real:34.3e} "
        f"{0.5 * np.vdot(velocity, elastic.interface_force).real:30.3e} {0.5 * abs(np.vdot(velocity, elastic.interface_force)):19.3e} {elastic.interface_power:22.3e}"
    )
print(
    f"sound-hard run: largest displacement {np.max(np.abs(results[(sizes[-1], 'sound-hard')].displacement)):.1e} m"
)
print(
    f"pressure amplitude on the circle r = 15 mm, z = 0: largest change between the meshes {np.max(np.abs(on_circle(results[(sizes[-1], 'elastic')]) - on_circle(results[(sizes[0], 'elastic')]))):.4f} Pa "
    f"of a largest amplitude {np.max(np.abs(on_circle(results[(sizes[-1], 'elastic')]))):.4f} Pa"
)

# ## Figure
#
# The pressure amplitude in the plane $z=0$ through the middle of the cylinder for the elastic and the sound-hard
# cylinder, their difference, and the amplitude along the $x$ axis for both.

grid = np.linspace(-outer, outer, 181)
points = np.array([[a, b, 0.0] for a in grid for b in grid])
radial = np.hypot(points[:, 0], points[:, 1])
field = lambda result: np.where(
    (radial < radius) | (radial > outer - 1e-4),
    np.nan,
    LinearNDInterpolator(result.pressure_coordinates, result.pressure)(points),
).reshape(len(grid), len(grid))
elastic, hard = results[(sizes[-1], "elastic")], results[(sizes[-1], "sound-hard")]
axis = np.linspace(-outer + 1e-4, outer - 1e-4, 601)
axis_points = np.column_stack((axis, np.zeros_like(axis), np.zeros_like(axis)))
fig = plots.figure(1, 4, size=(26, 6))
plots.heatmap(
    grid,
    grid,
    np.abs(field(elastic)),
    limits=(0, 2),
    contours=10,
    label="|p| [Pa]",
    length_unit="mm",
    xlabel="x [mm]",
    ylabel="y [mm]",
    title="Elastic cylinder, plane z = 0",
    ax=fig[0],
)
plots.heatmap(
    grid,
    grid,
    np.abs(field(hard)),
    limits=(0, 2),
    contours=10,
    label="|p| [Pa]",
    length_unit="mm",
    xlabel="x [mm]",
    ylabel="y [mm]",
    title="Sound-hard cylinder",
    ax=fig[1],
)
plots.heatmap(
    grid,
    grid,
    np.abs(field(elastic) - field(hard)),
    contours=8,
    label="|p - p_hard| [Pa]",
    length_unit="mm",
    xlabel="x [mm]",
    ylabel="y [mm]",
    title="Effect of the elasticity",
    ax=fig[2],
)
plots.line(
    1e3 * axis,
    {
        name: np.where(
            np.abs(axis) < radius,
            np.nan,
            np.abs(
                LinearNDInterpolator(result.pressure_coordinates, result.pressure)(
                    axis_points
                )
            ),
        )
        for name, result in (("elastic", elastic), ("sound-hard", hard))
    },
    xlabel="x [mm]",
    ylabel="|p| [Pa]",
    title="Amplitude along the x axis (cylinder between -5 and 5 mm)",
    ax=fig[3],
)
plots.show()

# ## Going further
#
# Lower the stiffness or raise the frequency until the cylinder resonates: near a structural mode the elastic and the
# sound-hard fields differ strongly, and `loss_factor` adds damping that turns the net interface power positive.
# A sweep over the frequency with `solve(frequency=...)` finds those modes.
