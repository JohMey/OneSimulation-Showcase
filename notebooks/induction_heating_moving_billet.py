"""OneSimulation example: induction heating of a steel billet moving through a coil (2D-axisymmetric).
Requires the installed, activated OneSimulation runtime.

A round steel billet is pushed at constant speed through a short ring coil fed with current at 18 kHz. The
time-harmonic eddy currents are solved on the meridian section of the air region read from STEP parts, with the
billet and the winding as embedded regions; their time-averaged Joule heat is the source of a steady heat balance
on the billet alone, in which the steel moves with the billet speed, conducts and loses heat to the surroundings.
The energy balance of both models, the quadratic scaling with the coil current and the skin-effect profile of the
heat source check the result.
"""

# # Induction heating of a moving steel billet
#
# In a continuous induction heater a bar is pushed through a coil; every cross-section of the bar collects heat
# while it passes the coil and carries it on. Seen from the coil the process is steady: the field does not change,
# and the temperature is a fixed pattern through which the steel flows. Two models describe it.
#
# **Eddy currents.** The coil current $I$ at frequency $f$ induces the azimuthal vector potential $A_\varphi$,
#
# $$\nabla\times\Big(\frac1\mu\nabla\times\mathbf A\Big)+\mathrm j\omega\sigma\mathbf A=\mathbf J_\mathrm{coil},
# \qquad q=\frac{|\mathbf J|^2}{2\sigma}=\frac{\omega^2\sigma|A_\varphi|^2}{2},$$
#
# with $q$ the time-averaged Joule heat density. It is confined to a skin $\delta=\sqrt{2/(\omega\mu\sigma)}$ under the
# surface of the billet.
#
# **Heat.** In the frame of the coil the steel moves with the velocity $v$ along the axis and the temperature is steady:
#
# $$\rho c\,v\,\frac{\partial T}{\partial z}=\nabla\cdot(k\nabla T)+q .$$
#
# | boundary | eddy currents | heat |
# |---|---|---|
# | outer boundary of the air (`outer`) | $A_\varphi=0$ (`MagneticInsulation`) | – |
# | axis (`axis`) | $A_\varphi=0$ | natural boundary of the revolved space |
# | billet `inlet`, $z=25$ mm | – | $T=293.15$ K |
# | billet `outlet`, $z=145$ mm | – | $\partial T/\partial n=0$: the heat leaves with the steel |
# | billet `surface`, $r=10$ mm | – | film $h=25$ W/(m²K) to 293.15 K |
#
# Billet: radius 10 mm, length 120 mm, $\sigma=1.7\cdot10^6$ S/m, $\mu_r=5$, $k=38$ W/(m K), $\rho=7800$ kg/m³, $c=460$ J/(kg K),
# $v=8$ mm/s. Coil: 14 to 17 mm radius, 25 mm long, centred 68.5 mm along the axis, 16 turns of 20 A (320 ampere-turns) at
# 18 kHz, so $\delta=1.29$ mm. The constant material data keep the problem linear. A second run doubles the current.
#
# The parts come from the CAD files `induction_heating_moving_billet.step` (the air region), `_billet.step` and
# `_coil.step`, written by `induction_heating_moving_billet_geometry.py` with the CAD objects of OneSimulation; the models
# live on their meridian sections.
#
# **Reference.** (i) Energy balance: the induced power $P$ of the field model equals the heat carried out of the billet,
# $\rho c\,v\int(T-T_\mathrm a)\,\mathrm dA$ over the outlet, plus the film loss through the surface (the conduction back
# through the inlet is negligible). (ii) In a linear model $P$ and the temperature rise grow with the square of the coil
# current. (iii) Skin effect: across the billet under the centre of the coil the heat density falls off from the surface as
# $q\propto\mathrm e^{-2(R-r)/\delta}$, the law of a plane conductor (E. J. Davies, *Conduction and Induction Heating*, Peter
# Peregrinus 1990, ch. 2), which the round billet follows closely for $R/\delta=7.7$.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import IsotropicSolid, VacuumPermeability, regionwise
from onesim.meshing import TriangularMesher
from onesim.numerics import Numerics
from onesim.numerics.fem import (
    FiniteElement,
    GalerkinAdvection,
    Lagrange,
    RevolvedH1SpaceFactory,
)
from onesim.numerics.linear import ComplexSparseDirect, SparseDirect
from onesim.physics.heat_transfer import (
    ConvectiveHeatFlux,
    ConvectiveHeatTransfer,
    FixedTemperature,
    HeatFlux,
)
from onesim.physics.magnetostatics import (
    Coil,
    EddyCurrents,
    MagneticInsulation,
    joule_losses,
)
from onesim.results.sampling import field_function
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

# ## Geometry and meshes
#
# `section` cuts the three parts in the plane $y=0$; the section coordinates are $(r,z)$. The field mesh covers the
# air with the billet and the winding as embedded regions, 0.6 mm in the billet to resolve the skin depth; the heat mesh
# covers the billet alone and is refined to 0.4 mm under its surface, where the heat is released.

domain, steel, winding = (
    load(f"induction_heating_moving_billet{name}.step").section((0, 1, 0))
    for name in ("", "_billet", "_coil")
)
billet_region, coil_region = steel.named("billet"), winding.named("coil")
radius, length, offset, speed, ambient = 0.010, 0.120, 0.025, 0.008, 293.15
field_mesh = TriangularMesher(
    target_size=0.004,
    grading=0.2,
    embedded_regions=(billet_region, coil_region),
    region_sizes=(("billet", 0.0006), ("coil", 0.001)),
).generate(domain)
heat_mesh = TriangularMesher(
    target_size=0.001, grading=0.2, local_sizes={"surface": 0.0004}
).generate(steel)
faces = steel.boundaries

fig = plots.figure(1, 2, size=(16, 7))
plots.geometry(
    [
        load(f"induction_heating_moving_billet{name}.step").named(label)
        for name, label in (("_billet", "steel billet"), ("_coil", "coil"), ("", "air"))
    ],
    camera=plots.Camera(elevation=25, azimuth=-60),
    length_unit="mm",
    title="Billet in the coil, half of the air region (STEP)",
    ax=fig[0],
)
plots.mesh(
    field_mesh,
    groups=("all",),
    legend=False,
    length_unit="mm",
    title=f"Meridian section: {field_mesh.cell_count} triangles for the field, {heat_mesh.cell_count} for the heat",
    ax=fig[1],
)
plots.show()

# ## Model
#
# `EddyCurrents` with region-wise conductivity and permeability and a stranded `Coil` on the winding region, solved in a
# revolved quadratic space with a complex direct solver. The loss density of its solution is handed to
# `ConvectiveHeatTransfer` as the heat source through `field_function`, which evaluates the solved field at the quadrature
# points of the heat mesh. The
# steel moves with `velocity=(0, v)`; with cells of 1 mm the cell Peclet number $\rho c v h/k$ stays below one, so the plain
# Galerkin advection is stable.

mu0 = float(VacuumPermeability().evaluate())
frequency, turns, current = 18e3, 16, 20.0
skin = np.sqrt(2 / (2 * np.pi * frequency * 5 * mu0 * 1.7e6))
eddy = lambda amplitude: EddyCurrents(
    domain=domain.domain(),
    frequency=frequency,
    permeability=regionwise({"billet": 5 * mu0}, default=mu0, unit="H/m"),
    conductivity=regionwise({"billet": 1.7e6}, default=0.0, unit="S/m"),
    coils=(Coil(coil_region, turns=turns, current=amplitude),),
)
field_numerics = Numerics(
    spatial=FiniteElement(
        element=Lagrange(order=2), quadrature_order=4, provider=RevolvedH1SpaceFactory()
    ),
    linear_solver=ComplexSparseDirect(),
)
steel_material = IsotropicSolid(
    density=7800.0,
    specific_heat_capacity=460.0,
    thermal_conductivity=38.0,
    youngs_modulus=2.1e11,
    poisson_ratio=0.3,
    thermal_expansion_coefficient=1.2e-5,
)
heat_numerics = Numerics(
    spatial=FiniteElement(
        element=Lagrange(order=2),
        quadrature_order=4,
        provider=RevolvedH1SpaceFactory(),
        convection=GalerkinAdvection(),
    ),
    linear_solver=SparseDirect(),
)
runs = {}
for amplitude in (current, 2 * current):
    field_model = eddy(amplitude)
    field = Simulation(
        problem=Problem(
            name="Coil around the billet",
            geometry=domain,
            physics=(field_model,),
            boundary_conditions=(
                MagneticInsulation(boundary=domain.boundaries.all, physics=field_model),
            ),
        ),
        mesh=field_mesh,
        numerics=field_numerics,
    ).solve_stationary()
    heat_model = ConvectiveHeatTransfer(
        domain=steel.domain(),
        material=steel_material,
        velocity=(0.0, speed),
        heating=field_function(field.field(field_model.loss_density)),
    )
    heat = Simulation(
        problem=Problem(
            name="Moving billet",
            geometry=steel,
            physics=(heat_model,),
            boundary_conditions=(
                FixedTemperature(
                    boundary=faces.inlet, physics=heat_model, value=ambient
                ),
                HeatFlux(
                    boundary=faces.outlet | faces.axis, physics=heat_model, value=0.0
                ),
                ConvectiveHeatFlux(
                    boundary=faces.surface,
                    physics=heat_model,
                    heat_transfer_coefficient=25.0,
                    ambient_temperature=ambient,
                ),
            ),
        ),
        mesh=heat_mesh,
        numerics=heat_numerics,
    ).solve_stationary()
    runs[amplitude] = (
        field.field(field_model.loss_density),
        joule_losses(field, field_model, billet_region),
        joule_losses(field, field_model),
        heat.field(heat_model.temperature),
    )

# ## Results
#
# The induced power against the heat that leaves the billet with the steel and through its surface, the mean outlet
# temperature, the scaling with the current, and the skin-effect profile under the centre of the coil.

r = np.linspace(0.0, radius, 401)
coil_centre = offset + 0.031 + 0.0125
print(
    "ampere-turns   induced power in the billet [W]   total Joule power [W]   enthalpy flow out [W]   film loss [W]   balance [W]   mean outlet rise [K]   surface rise at the outlet [K]"
)
summary = {}
for amplitude, (loss, induced, total, temperature) in runs.items():
    outlet = (
        temperature.evaluate(
            np.column_stack((r, np.full_like(r, offset + length)))
        ).ravel()
        - ambient
    )
    mean_rise = 2 * np.trapezoid(outlet * r, r) / radius**2
    carried = 7800.0 * 460.0 * speed * np.pi * radius**2 * mean_rise
    film = temperature.boundary_flux(faces.surface)
    summary[amplitude] = (induced, mean_rise)
    print(
        f"{turns * amplitude:12.0f} {induced:32.4f} {total:22.4f} {carried:22.4f} {film:15.4f} {induced - carried - film:+12.4f} {mean_rise:21.3f} {outlet[-1]:30.3f}"
    )
print(
    f"doubling the current multiplies the induced power by {summary[2 * current][0] / summary[current][0]:.4f} and the mean temperature rise by {summary[2 * current][1] / summary[current][1]:.4f} (expected 4)"
)
loss = runs[current][0]
profile = loss.evaluate(np.column_stack((r, np.full_like(r, coil_centre)))).ravel()
print(
    f"skin depth {1e3 * skin:.2f} mm; heat density under the coil centre at the surface {profile[-1]:.3e} W/m^3, at one skin depth below it {np.interp(radius - skin, r, profile) / profile[-1]:.4f} "
    f"of the surface value (plane conductor: e^-2 = {np.exp(-2):.4f}), at two skin depths {np.interp(radius - 2 * skin, r, profile) / profile[-1]:.4f} (e^-4 = {np.exp(-4):.4f})"
)

# ## Figure
#
# The heat density and the temperature rise in the billet (the billet is 12 times longer than wide, so the panels are
# stretched), the skin-effect profile against the plane-conductor law, and the temperature rise along the axis and
# along the surface of the billet.

temperature = runs[current][3]
z = np.linspace(offset, offset + length, 481)
fig = plots.figure(1, 4, size=(24, 6.5))
plots.surface(
    loss,
    xlimits=(0, radius),
    ylimits=(offset, offset + length),
    aspect="auto",
    contours=12,
    length_unit="mm",
    xlabel="r [mm]",
    ylabel="z [mm]",
    label="q [W/m^3]",
    title="Time-averaged Joule heat",
    ax=fig[0],
)
plots.surface(
    temperature,
    component=lambda T, position: T - ambient,
    aspect="auto",
    contours=12,
    length_unit="mm",
    xlabel="r [mm]",
    ylabel="z [mm]",
    label="T - T_ambient [K]",
    title="Temperature rise of the moving steel",
    ax=fig[1],
)
plots.line(
    1e3 * (radius - r),
    {"computed, under the coil centre": profile / profile[-1]},
    reference={
        "plane conductor exp(-2 (R - r) / delta)": np.exp(-2 * (radius - r) / skin)
    },
    scale="logy",
    xlimits=(0, 6),
    ylimits=(1e-4, 1.5),
    xlabel="depth below the surface R - r [mm]",
    ylabel="q / q(R)",
    title="Skin effect of the heat source",
    ax=fig[2],
)
plots.line(
    1e3 * z,
    {
        "axis r = 0": temperature.evaluate(
            np.column_stack((np.full_like(z, 1e-9), z))
        ).ravel()
        - ambient,
        "surface r = R": temperature.evaluate(
            np.column_stack((np.full_like(z, radius), z))
        ).ravel()
        - ambient,
    },
    vlines=[1e3 * (offset + 0.031), 1e3 * (offset + 0.056)],
    xlabel="z [mm]",
    ylabel="T - T_ambient [K]",
    title="Temperature rise along the billet (coil between the lines)",
    legend="upper left",
    ax=fig[3],
)
plots.show()

# ## Going further
#
# Raise the ampere-turns: a tenfold current gives a hundredfold power and a rise of several hundred kelvin, where the
# conductivity, the permeability and the heat capacity of steel change with temperature and the Curie point removes
# $\mu_r$. A temperature-dependent conductivity (`TabulatedLaw` with a `FieldCoupling` of the temperature) then closes the
# loop in both directions, and a slower billet or a longer coil raises the outlet temperature.
