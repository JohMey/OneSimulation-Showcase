"""OneSimulation example: the focal spot of a stepped Fresnel lens (2D).
Requires the installed, activated OneSimulation runtime.

A plane wave of 0.5 um passes through a glass Fresnel lens whose spherical relief is folded back every
wavelength of optical path and quantized into sixteen height levels. The near field of the staircase is
solved with quadratic triangles and absorbing layers, and the complex field one micrometre above the
lens is carried 150 um to the focal plane with the paraxial envelope equation. Peak amplitude, spot
width, side maximum and the curvature of the exit phase are compared with the diffraction pattern of an
ideal lens of the same aperture.
"""

# # The focal spot of a stepped Fresnel lens
#
# A Fresnel lens replaces the thick body of a refractive lens by a thin relief: wherever the optical
# path through the glass has grown by one wavelength, the surface is folded back to the substrate. A
# *stepped* (or digitized, binary-optics) Fresnel lens goes one step further and quantizes each fold
# into a finite number of flat levels, which is what lithography can actually etch.
#
# The lens here approximates a spherical surface of radius $\rho=75$ µm over an aperture of
# $D=50$ µm in glass of index $n=1.5$, at the vacuum wavelength $\lambda=0.5$ µm. The fold depth is
# $\lambda/(n-1)=1$ µm and each fold carries $16$ levels of $1/16$ µm, which gives five Fresnel zones
# per aperture half and treads as narrow as 0.18 µm at the rim. The design focal length of a thin lens
# with one spherical surface is $f=\rho/(n-1)=150$ µm.
#
# The near field solves the time-harmonic wave equation for the out-of-plane field $E_z$ (TE),
#
# $$\nabla\cdot\big(\nabla E_z\big)+k_0^2\,\varepsilon_r\,E_z=0,\qquad k_0=2\pi/\lambda,$$
#
# in a box 54 µm wide and 3.56 µm high around the relief. The field one micrometre above the lens is
# then carried to the focal plane with the paraxial envelope equation for $A$, where
# $E_z=A\,e^{\mathrm ikz}$,
#
# $$\frac{\partial A}{\partial z}=\frac{\mathrm i}{2k}\frac{\partial^2A}{\partial x^2},$$
#
# solved as an initial-value problem along $z$ on a 96 µm window: the distance to the focus is 300
# wavelengths, far too long to mesh at a tenth of a wavelength, and far shorter than the Rayleigh
# distance $D^2/\lambda=5$ mm, so neither a full-wave mesh nor a far-field formula applies.
#
# | boundary | condition |
# |---|---|
# | `inlet` ($y=-1/16$ µm) | wave admittance $n Y_0$ under the aperture, $Y_0$ beside it, incident field 1 V/m under the aperture |
# | `top` ($y=3.5$ µm) | wave admittance $Y_0$, outgoing |
# | `sides` | perfect conductor, behind absorbing layers 2 µm thick |
# | ends of the propagation window | zero envelope, imposed weakly |
#
# The near-field box and the lens come from the CAD files `stepped_fresnel_lens_focus.step` and
# `stepped_fresnel_lens_focus_lens.step`, written by `stepped_fresnel_lens_focus_geometry.py` with the
# CAD objects of OneSimulation. The STEP parts are drawn in micrometres; `scaled` brings the mesh to
# metres.
#
# **Reference** (J. W. Goodman, *Introduction to Fourier Optics*, 3rd ed., McGraw-Hill 2005, §5.2 and
# §4.4.2; M. Born and E. Wolf, *Principles of Optics*, 7th ed., §8.8). An ideal thin lens of aperture
# $D$ and focal length $f$, uniformly illuminated with amplitude $A_0$, produces in its focal plane the
# one-dimensional diffraction pattern
#
# $$U(x)=A_0\,\frac{D}{\sqrt{\lambda f}}\,\operatorname{sinc}\!\Big(\frac{Dx}{\lambda f}\Big),$$
#
# with the amplitude $A_0 D/\sqrt{\lambda f}$ on the axis, the first zero at $\lambda f/D=1.5$ µm and the
# universal shape of $|\operatorname{sinc}|$: half-power width $0.886\,\lambda f/D$, first side maximum
# $0.2172$ of the peak at $1.4303\,\lambda f/D$. The exit amplitude of the lens is the Fresnel
# transmission $2n/(n+1)=1.2$ of the glass-air interface, and the exit phase of a lens that focuses at
# $f$ is the parabola $-\pi x^2/(\lambda f)$, so its curvature is $-\pi/(\lambda f)$. Shape, spot width,
# side maximum and phase curvature are properties of the ideal lens; the ratio of the measured peak to
# $2n/(n+1)\cdot D/\sqrt{\lambda f}$ is the efficiency the sixteen levels achieve.

import numpy as np
from onesim.cad.d1 import Line
from onesim.cad.exchange import load
from onesim.materials import VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY
from onesim.materials.electromagnetic import (
    CartesianPML,
    IsotropicElectromagneticMaterial,
    RegionwiseElectromagneticMaterial,
)
from onesim.meshing import StructuredLineMesher, TriangularMesher, scaled
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, GalerkinDiffusion, Lagrange, Nitsche
from onesim.numerics.linear import ComplexSparseDirect, SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.numerics.time import BDF
from onesim.physics.electromagnetics import (
    FrequencyDomainMaxwell,
    ImpedanceBoundary,
    PerfectElectricConductor,
)
from onesim.physics.optics import ComplexParaxialEnvelope
from onesim.simulation import (
    ExecutionOptions,
    PrescribedValueBoundary,
    Problem,
    Simulation,
)
from onesim.simulation.initial_conditions import InitialValue
from onesim.visualization import plots, theme

theme.set()

wavelength, focal, aperture, index = 0.5e-6, 150e-6, 50e-6, 1.5
light = 1 / np.sqrt(VACUUM_PERMEABILITY * VACUUM_PERMITTIVITY)
admittance = np.sqrt(VACUUM_PERMITTIVITY / VACUUM_PERMEABILITY)
frequency, wavenumber = light / wavelength, 2 * np.pi / wavelength
spot = wavelength * focal / aperture

# ## Geometry and mesh
#
# `section` cuts the two plates at half thickness; the lens becomes the embedded region `lens` of the
# near-field mesh, so the triangles follow every tread of the staircase. Two cell sizes, 0.17 and
# 0.12 µm, make the mesh study.

part = load("stepped_fresnel_lens_focus.step")
box = part.section((0, 0, 1), origin=(0, 0, 0.05))
lens = (
    load("stepped_fresnel_lens_focus_lens.step")
    .section((0, 0, 1), origin=(0, 0, 0.05))
    .named("lens")
)
sides = box.boundaries
cells = (0.17, 0.12)
meshes = {
    size: scaled(
        TriangularMesher(
            target_size=size, embedded_regions=(lens,), region_sizes={"lens": size}
        ).generate(box),
        "um",
    )
    for size in cells
}

fig = plots.figure(1, 2, size=(18, 5.5))
plots.geometry(
    [
        part.named("near-field box"),
        load("stepped_fresnel_lens_focus_lens.step").named("glass lens"),
    ],
    labels=False,
    camera=plots.Camera(elevation=62, azimuth=-90),
    title="Near-field box and the stepped lens (STEP)",
    length_unit="um",
    drawing_unit="um",
    ax=fig[0],
)
plots.mesh(
    meshes[0.12],
    groups=("inlet", "top", "sides"),
    legend=True,
    length_unit="um",
    title=f"{meshes[0.12].cell_count} quadratic triangles at 0.12 um",
    ax=fig[1],
)
plots.show()

# ## Near field of the staircase
#
# The absorbing layers damp quadratically over the outer 2 µm on each side. The inlet carries the wave
# admittance of the glass under the aperture and of air beside it, with an incident amplitude of 1 V/m
# under the aperture only.

material = CartesianPML(
    material=RegionwiseElectromagneticMaterial(
        {"lens": IsotropicElectromagneticMaterial(relative_permittivity=index**2)},
        default=IsotropicElectromagneticMaterial(),
    ),
    damping=lambda x, y, z: np.column_stack(
        (
            5
            * 2
            * np.pi
            * frequency
            * np.clip((np.abs(x) - aperture / 2) / 2e-6, 0.0, None) ** 2,
            0 * x,
            0 * x,
        )
    ),
)
wave = FrequencyDomainMaxwell(
    domain=box.domain(),
    frequency=frequency,
    material=material,
    polarization="Ez",
    phasor_convention="exp(-i*omega*t)",
    amplitude_convention="peak",
)
illuminate = lambda mesh: Simulation(
    problem=Problem(
        name="Stepped Fresnel lens",
        geometry=box,
        physics=(wave,),
        boundary_conditions=(
            ImpedanceBoundary(
                physics=wave,
                boundary=sides.inlet,
                admittance=lambda x, y, z: np.where(
                    np.abs(x) < aperture / 2, index * admittance, admittance
                ),
                incident_electric_field=lambda x, y, z: np.column_stack(
                    (0 * x, 0 * x, 1.0 * (np.abs(x) < aperture / 2))
                ),
            ),
            ImpedanceBoundary(physics=wave, boundary=sides.top, admittance=admittance),
            PerfectElectricConductor(physics=wave, boundary=sides.sides),
        ),
    ),
    mesh=mesh,
    numerics=Numerics(
        spatial=FiniteElement(element=Lagrange(order=2), quadrature_order=5),
        linear_solver=ComplexSparseDirect(),
    ),
).solve_stationary()
near = {size: illuminate(meshes[size]) for size in cells}
exit_field = lambda size, x: np.where(
    np.abs(x) < aperture / 2,
    near[size]
    .field(wave.electric_field)
    .evaluate(
        np.column_stack(
            (
                np.clip(x, -aperture / 2 + 1e-11, aperture / 2 - 1e-11),
                np.full(np.shape(x), 1e-6),
            )
        )
    )[:, 2],
    0j,
)

# ## Propagation to the focal plane
#
# The complex field at $y=1$ µm is the initial value of the paraxial envelope on a window of 96 µm with
# 1440 quadratic cells, stepped along $z$ with the second-order BDF method in steps of 0.4 µm and a
# Newton solve with the analytic Jacobian. At that step the method is accurate to better than half a
# percent for everything inside the numerical aperture $D/2f=0.167$ of the lens and damps away what lies
# beyond an aperture of 0.3, the non-paraxial content that the sharp treads of the staircase radiate. One
# run to 170 µm supplies every plane on the way, including the focal plane; the focal plane is run again
# on the coarser near-field mesh for the mesh study.

window, segments, step = 96e-6, 1440, 5e-7
distances = (
    130e-6,
    134e-6,
    138e-6,
    142e-6,
    146e-6,
    150e-6,
    154e-6,
    158e-6,
    162e-6,
    166e-6,
    170e-6,
)
beam = Line(start=(-window / 2, 0.0, 0.0), end=(window / 2, 0.0, 0.0))
beam_mesh = StructuredLineMesher(cells=segments).generate(beam)
envelope = ComplexParaxialEnvelope(
    domain=beam.line,
    wavenumber=wavenumber,
    group_speed=light,
    permittivity=VACUUM_PERMITTIVITY,
)
propagate = lambda size, distance: Simulation(
    problem=Problem(
        name="Propagation to the focus",
        geometry=beam,
        physics=(envelope,),
        boundary_conditions=(
            PrescribedValueBoundary(
                physics=envelope, boundary=beam.boundaries.all, value={"envelope": 0j}
            ),
        ),
        initial_conditions=(
            InitialValue(envelope.envelope, lambda x: exit_field(size, x)),
        ),
    ),
    mesh=beam_mesh,
    numerics=Numerics(
        spatial=FiniteElement(
            element=Lagrange(order=2),
            diffusion=GalerkinDiffusion(),
            boundary_enforcement=Nitsche(),
        ),
        time_integrator=BDF(order=2),
        nonlinear_solver=Newton(
            linear_solver=SparseDirect(),
            jacobian="analytic",
            absolute_tolerance=1e-14,
            relative_tolerance=1e-12,
        ),
    ),
).run(
    start_time=0.0,
    end_time=distance / light,
    time_step=step / light,
    execution_options=ExecutionOptions(max_steps=None),
)

probe = np.linspace(-14e-6, 14e-6, 5601)
points = np.column_stack((probe, 0 * probe, 0 * probe))
flight = propagate(0.12, max(distances)).field(envelope.envelope)
scan = {
    distance: np.abs(
        flight.evaluate(
            points,
            time=min(flight.times, key=lambda moment: abs(moment - distance / light)),
        )
    ).ravel()
    for distance in distances
}
focal_plane = {
    0.17: np.abs(
        propagate(0.17, 150e-6).field(envelope.envelope).evaluate(points)
    ).ravel(),
    0.12: scan[150e-6],
}

# ## Results
#
# The focal spot against the ideal lens: peak amplitude, half-power width, position and height of the
# first side maximum, the curvature of the exit phase and the distance at which the axis is brightest.
# The ideal shape constants come from $|\operatorname{sinc}|$ itself.

shape = np.linspace(0.0, 4.0, 400001)
ideal = np.abs(np.sinc(shape))
inner, outer = shape <= 1.0, (shape > 1.0) & (shape < 2.0)
reference = {
    "peak": 2 * index / (index + 1) * aperture / np.sqrt(wavelength * focal),
    "width": 2
    * spot
    * np.interp(1 / np.sqrt(2), ideal[inner][::-1], shape[inner][::-1]),
    "side position": spot * shape[outer][np.argmax(ideal[outer])],
    "side ratio": ideal[outer].max(),
}
right = (probe >= 0.0) & (probe < spot)
lobe = (probe > 0.95 * spot) & (probe < 1.95 * spot)
print(
    "cell size [um]   triangles   peak |E| [V/m]   half-power width [um]   side maximum [V/m]   at [um]   side / peak"
)
for size, values in focal_plane.items():
    width = 2 * np.interp(
        values.max() / np.sqrt(2), values[right][::-1], probe[right][::-1]
    )
    print(
        f"{size:14.2f} {meshes[size].cell_count:11d} {values.max():16.4f} {1e6 * width:23.4f} {values[lobe].max():20.4f} {1e6 * probe[lobe][np.argmax(values[lobe])]:9.3f} {values[lobe].max() / values.max():13.4f}"
    )
print(
    f"ideal lens of the same aperture: peak {reference['peak']:.4f} V/m (exit amplitude {2 * index / (index + 1):.2f} V/m), "
    f"half-power width {1e6 * reference['width']:.4f} um, side maximum {reference['side ratio'] * reference['peak']:.4f} V/m at {1e6 * reference['side position']:.3f} um, "
    f"side / peak {reference['side ratio']:.4f}"
)
fine = focal_plane[0.12]
print(
    f"the sixteen levels reach {100 * fine.max() / reference['peak']:.1f} % of the ideal peak amplitude; "
    f"the half-power width deviates by {100 * (2 * np.interp(fine.max() / np.sqrt(2), fine[right][::-1], probe[right][::-1]) / reference['width'] - 1):+.2f} %, "
    f"the side maximum sits {1e6 * probe[lobe][np.argmax(fine[lobe])]:.3f} um against {1e6 * reference['side position']:.3f} um and reaches "
    f"{fine[lobe].max() / fine.max() / reference['side ratio']:.3f} of its ideal ratio"
)
print(
    f"mesh study: the peak changes by {100 * (focal_plane[0.12].max() / focal_plane[0.17].max() - 1):+.2f} % between {meshes[0.17].cell_count} and {meshes[0.12].cell_count} triangles"
)

exit_x = np.linspace(-23e-6, 23e-6, 4601)
phase = np.unwrap(np.angle(exit_field(0.12, exit_x)))
curvature = np.polyfit(exit_x, phase, 2)[0]
print(
    f"curvature of the exit phase {curvature * 1e-12:.6f} rad/um^2 against -pi / (lambda f) = {-np.pi / (wavelength * focal) * 1e-12:.6f} rad/um^2 "
    f"({100 * (curvature / (-np.pi / (wavelength * focal)) - 1):+.2f} %)"
)
on_axis = {
    distance: values[np.abs(probe) < 0.3 * spot].max()
    for distance, values in scan.items()
}
print(
    "distance from the exit plane [um]   "
    + "   ".join(f"{1e6 * d + 1:.0f}" for d in sorted(scan))
)
print(
    "brightest point on the axis [V/m]  "
    + "   ".join(f"{on_axis[d]:.3f}" for d in sorted(scan))
)
print(
    f"the axis is brightest {1e6 * max(on_axis, key=on_axis.get) + 1:.0f} um behind the lens, against the design focal length {1e6 * focal:.0f} um"
)

# ## Figure
#
# The amplitude and the relative phase of the field one micrometre above the lens, where the sixteen
# levels show as a staircase of phase; the focal spot with the diffraction pattern of the ideal lens; and
# the brightness on the axis over the propagation distance.

fig = plots.figure(1, 3, size=(21, 5.5))
plots.line(
    1e6 * exit_x,
    {"amplitude |E_z|": np.abs(exit_field(0.12, exit_x))},
    right={"phase, relative [rad]": phase - phase[len(phase) // 2]},
    xlabel="x [um]",
    ylabel="exit amplitude [V/m]",
    right_label="relative exit phase [rad]",
    title="Field 1 um above the lens",
    legend="lower center",
    ax=fig[0],
)
plots.line(
    1e6 * probe,
    {
        f"stepped lens, {meshes[size].cell_count} triangles": focal_plane[size]
        for size in cells
    },
    reference={
        "ideal lens of the same aperture": reference["peak"]
        * np.abs(np.sinc(probe / spot))
    },
    xlimits=(-8.0, 8.0),
    xlabel="x in the focal plane [um]",
    ylabel="amplitude |E_z| [V/m]",
    title="Focal spot 150 um behind the exit plane",
    legend="upper right",
    ax=fig[1],
)
plots.line(
    np.array([1e6 * d + 1 for d in sorted(scan)]),
    {"brightest point on the axis": [on_axis[d] for d in sorted(scan)]},
    vlines=[1e6 * focal],
    markers=True,
    xlabel="distance behind the lens [um]",
    ylabel="amplitude |E_z| [V/m]",
    title="Brightness along the axis",
    legend="lower center",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Change `levels` in `stepped_fresnel_lens_focus_geometry.py`: two levels per fold make a binary phase
# grating that splits the light into two symmetric orders, eight already reach most of the efficiency of
# the continuous relief. Raising the fold depth to two wavelengths gives a second-order lens with wider,
# easier treads and a stronger wavelength dependence of the focus.
