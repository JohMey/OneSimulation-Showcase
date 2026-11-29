"""OneSimulation example: catalytic dehalogenation in a tortuous microreactor (2D).
Requires the installed, activated OneSimulation runtime.

A halogenated hydrocarbon dissolved in water flows through a serpentine microchannel whose walls carry a catalyst
that removes the halogen. The laminar flow is solved first; the transport of the reactant and the product with the
first-order wall reaction follows in the computed velocity field. The conversion is compared with a plug-flow estimate
with wall mass transfer, the species balance is checked, and a mesh study shows the convergence.
"""

# # Catalytic dehalogenation in a tortuous microreactor
#
# Removing halogens from organic molecules is a step in water purification and in organic synthesis. In a catalytic microreactor
# the reaction takes place on the channel walls, and the reactant must diffuse there from the flow. A serpentine channel of
# 100 um width packs a long reactor into a small chip. The model is a section through the chip plane:
#
# $$\rho(\mathbf u\cdot\nabla)\mathbf u=-\nabla p+\mu\nabla^2\mathbf u,\quad\nabla\cdot\mathbf u=0;\qquad
#   \mathbf u\cdot\nabla c_i=D\nabla^2c_i,\qquad -D\,\partial_nc_\mathrm A=k_s\,c_\mathrm A\ \text{on the walls}.$$
#
# Water ($\rho=1000$ kg/m³, $\mu=1$ mPa s), mean speed 1 mm/s (Reynolds number 0.1), diffusivity $D=10^{-9}$ m²/s for the reactant A and the dehalogenated
# product B, wall rate constant $k_s=5\cdot10^{-6}$ m/s, A $\to$ B on the wall.
#
# | boundary | flow | species |
# |---|---|---|
# | `inlet` | parabolic (fully developed) profile, mean speed 1 mm/s | $c_\mathrm A=1$ mol/m³, $c_\mathrm B=0$ |
# | `outlet` | zero traction | outflow |
# | `wall` | no slip | wall reaction $r=k_sc_\mathrm A$: A consumed, B produced |
#
# The channel comes from the CAD file `tortuous_microreactor_dehalogenation.step`, written by `tortuous_microreactor_dehalogenation_geometry.py` with the CAD objects of
# OneSimulation in micrometres; `scaled` brings the mesh to metres.
#
# **Reference.** (i) *Species balance:* what enters at the inlet and does not leave at the outlet is converted on the walls, and every A converted appears as B.
# (ii) *Plug-flow estimate:* for a straight channel of the same centre-line length $L$ and width $h$ with fully developed flow, the wall reaction and the
# transverse diffusion act in series, $k_\mathrm{eff}=\big(1/k_s+2h/(\mathrm{Sh}\,D)\big)^{-1}$ with the Sherwood number $\mathrm{Sh}=7.54$ of parallel plates (based on the
# hydraulic diameter $2h$), and the conversion is $X=1-\exp(-2k_\mathrm{eff}L/(\bar uh))$ (R. K. Shah and A. L. London, *Laminar Flow Forced Convection in Ducts*, 1978).
# The estimate ignores the turns and the entrance region, so agreement within a few percent is what to expect. A small part of the product
# diffuses back out through the inlet, where its concentration is held at zero, so B at the outlet is slightly less than the A converted.

import numpy as np
from onesim.cad.exchange import load
from onesim.materials import NewtonianFluid
from onesim.meshing import TriangularMesher, scaled
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange, TaylorHood
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.physics.chemistry import (
    FixedConcentration,
    SpeciesOutflow,
    SpeciesTransport,
    SurfaceReaction,
    TransportSpecies,
)
from onesim.physics.hydrodynamics import (
    FixedVelocity,
    FlowTraction,
    IncompressibleNavierStokes,
    NoSlipWall,
)
from onesim.results.sampling import field_function
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

width, speed, diffusivity, rate = 100e-6, 1e-3, 1e-9, 5e-6

# ## Geometry and mesh
#
# `section` cuts the plate at mid-depth. Triangles of 10, 7 and 5 um across the channel for the mesh study.

part = load("tortuous_microreactor_dehalogenation.step")
channel = part.section((0, 0, 1), origin=(0, 0, 5.0))
faces = channel.boundaries
meshes = {
    size: scaled(TriangularMesher(target_size=size).generate(channel), "um")
    for size in (10.0, 7.0, 5.0)
}

fig = plots.figure(1, 2, size=(16, 6))
plots.geometry(
    part,
    selection={
        "inlet": part.boundaries.inlet,
        "outlet": part.boundaries.outlet,
        "catalytic wall": part.boundaries.wall,
    },
    labels=False,
    drawing_unit="um",
    length_unit="um",
    camera=plots.Camera(elevation=70, azimuth=-90),
    title="Serpentine microchannel (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[7.0],
    groups=("all",),
    legend=False,
    length_unit="um",
    title=f"{meshes[7.0].cell_count} triangles",
    ax=fig[1],
)
plots.show()

# ## Models
#
# The flow (Taylor-Hood) is solved once per mesh; `field_function` hands its velocity to the species transport, which carries both species with
# quadratic elements and the nonlinear-capable wall reaction `SurfaceReaction`.

water = NewtonianFluid(density=1000.0, dynamic_viscosity=1e-3)
species_numerics = Numerics(
    spatial=FiniteElement(element=Lagrange(order=2)),
    nonlinear_solver=Newton(
        linear_solver=SparseDirect(), absolute_tolerance=1e-12, relative_tolerance=1e-10
    ),
)
results = {}
for size, mesh in meshes.items():
    flow = IncompressibleNavierStokes(domain=channel.domain(), material=water)
    flow_numerics = Numerics(
        spatial=FiniteElement(element=TaylorHood()),
        initial_guess={flow.velocity: (0.0, 0.0)},
        nonlinear_solver=Newton(
            linear_solver=SparseDirect(),
            absolute_tolerance=1e-12,
            relative_tolerance=1e-10,
        ),
    )
    flowing = Simulation(
        problem=Problem(
            name="Microchannel flow",
            geometry=channel,
            physics=(flow,),
            boundary_conditions=(
                FixedVelocity(
                    boundary=faces.inlet,
                    physics=flow,
                    value=lambda x, y: np.column_stack(
                        (0 * x, 6 * speed * (x / width) * (1 - x / width))
                    ),
                ),
                NoSlipWall(boundary=faces.wall, physics=flow),
                FlowTraction(boundary=faces.outlet, physics=flow, value=(0.0, 0.0)),
            ),
        ),
        mesh=mesh,
        numerics=flow_numerics,
    ).solve_stationary()
    transport = SpeciesTransport(
        domain=channel.domain(),
        velocity=field_function(flowing.field(flow.velocity)),
        species=(
            TransportSpecies("A", diffusivity=diffusivity),
            TransportSpecies("B", diffusivity=diffusivity),
        ),
    )
    reacting = Simulation(
        problem=Problem(
            name="Wall reaction",
            geometry=channel,
            physics=(transport,),
            boundary_conditions=(
                FixedConcentration(
                    physics=transport, boundary=faces.inlet, value={"A": 1.0, "B": 0.0}
                ),
                SpeciesOutflow(physics=transport, boundary=faces.outlet),
                SurfaceReaction(
                    physics=transport,
                    boundary=faces.wall,
                    rate=lambda c, t: rate * c["A"],
                    stoichiometry={"A": -1, "B": 1},
                ),
            ),
        ),
        mesh=mesh,
        numerics=species_numerics,
    ).solve_stationary()
    results[size] = (flow, flowing, transport, reacting)

# ## Results
#
# Conversion $X=1-\dot n_\mathrm{A,out}/\dot n_\mathrm{A,in}$ from the boundary fluxes, the species balance, and the plug-flow estimate. The centre-line length of the
# serpentine is the sum of its legs and turns.

centre_line = 2 * 1550e-6 + 4 * 1100e-6 + 5 * 300e-6 - 6 * 50e-6
sherwood = 7.54
effective = 1 / (1 / rate + 2 * width / (sherwood * diffusivity))
estimate = 1 - np.exp(-2 * effective * centre_line / (speed * width))
print(
    f"centre-line length {1e3 * centre_line:.2f} mm, residence time {centre_line / speed:.1f} s, wall Damkoehler number k_s h / D = {rate * width / diffusivity:.2f}"
)
print(
    "cell size [um]   triangles   A in [mol/(m s)]   A out      conversion   B out / A converted   A converted / wall reaction"
)
conversion = {}
for size, (flow, flowing, transport, reacting) in results.items():
    a, b = reacting.field(transport.field("A")), reacting.field(transport.field("B"))
    a_in, a_out, b_out, a_wall = (
        -a.boundary_flux(faces.inlet),
        a.boundary_flux(faces.outlet),
        b.boundary_flux(faces.outlet),
        a.boundary_flux(faces.wall),
    )
    conversion[size] = 1 - a_out / a_in
    print(
        f"{size:14.1f} {meshes[size].cell_count:11d} {a_in:18.4e} {a_out:10.4e} {conversion[size]:12.5f} {b_out / (a_in - a_out):21.6f} {(a_in - a_out) / a_wall:26.6f}"
    )
print(
    f"plug-flow estimate with wall mass transfer: X = {estimate:.4f}; reaction-limited (well mixed) X = {1 - np.exp(-2 * rate * centre_line / (speed * width)):.4f}"
)

# ## Figure
#
# Speed in the channel and the concentration of the reactant, which falls along the serpentine and towards the catalytic walls.

flow, flowing, transport, reacting = results[5.0]
fig = plots.figure(1, 2, size=(18, 7))
plots.surface(
    flowing.field(flow.velocity),
    component=lambda u, x: np.linalg.norm(u, axis=1),
    contours=10,
    length_unit="um",
    label="|u| [m/s]",
    title="Speed",
    ax=fig[0],
)
plots.surface(
    reacting.field(transport.field("A")),
    limits=(0, 1),
    contours=12,
    length_unit="um",
    label="c_A [mol/m^3]",
    title=f"Reactant, conversion {conversion[5.0]:.1%}",
    ax=fig[1],
)
plots.show()

# ## Going further
#
# Make the channel longer or the catalyst faster in `rate`: once $k_sh/D$ exceeds about 1 the conversion is limited by diffusion to the walls, and turns with
# obstacles that stir the flow pay off. A temperature field with an Arrhenius rate constant gives the effect of heating the chip.
