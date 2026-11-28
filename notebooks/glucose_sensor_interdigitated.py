"""OneSimulation example: an amperometric glucose sensor on an interdigitated electrode (2D).
Requires the installed, activated OneSimulation runtime.

Glucose and the ferri/ferrocyanide mediator diffuse in the electrolyte above an interdigitated electrode. The
enzyme turns glucose into gluconolactone and reduces the mediator, the electrode fingers oxidize it back, and the
current grows linearly with the glucose concentration. One half period of the array, read from a STEP file, is
solved with quadratic elements; the redox cycling between two fingers is checked against its exact solution by
conformal mapping, and the sensor against the balance of the mediator.
"""

# # Amperometric glucose sensor on an interdigitated electrode
#
# In a mediated glucose sensor the enzyme glucose oxidase oxidizes glucose and passes the electrons to ferricyanide, which becomes
# ferrocyanide; the electrode oxidizes the ferrocyanide back and the current measures the glucose. Fingers of 10 um width with gaps of 10 um form
# the interdigitated electrode. The model is the electrolyte above one half period - from the middle of one finger to the middle of the next - 100 um
# high, with the bulk solution on top. In the solution
#
# $$D_i\nabla^2c_i+\nu_i\,r=0,\qquad r=k\,c_\mathrm G\,c_\mathrm{ox},\qquad \mathrm G+2\,\mathrm{ox}\to\text{gluconolactone}+2\,\mathrm{red},$$
#
# with $D_\mathrm G=6.7\cdot10^{-10}$ m²/s, $D_\mathrm{ox}=D_\mathrm{red}=7\cdot10^{-10}$ m²/s and the rate constant of the enzyme layer $k=0.5$ m³/(mol s).
#
# | boundary | redox cycling (calibration) | sensor |
# |---|---|---|
# | `generator` (half finger) | $c_\mathrm{red}=0$, $c_\mathrm{ox}=c_0$ (oxidizing) | $c_\mathrm{red}=0$, $c_\mathrm{ox}=c_0$ |
# | `collector` (half finger) | $c_\mathrm{ox}=0$, $c_\mathrm{red}=c_0$ (reducing) | $c_\mathrm{red}=0$, $c_\mathrm{ox}=c_0$ (both fingers oxidize) |
# | `top` | no flux | bulk: $c_\mathrm G$, $c_\mathrm{ox}=c_0=10$ mM, $c_\mathrm{red}=0$ |
# | `gap`, `left`, `right` | no flux (insulator, symmetry planes) | no flux |
#
# The cell comes from the CAD file `glucose_sensor_interdigitated.step`, written by `glucose_sensor_interdigitated_geometry.py` with the CAD objects of
# OneSimulation in micrometres; `scaled` brings the mesh to metres.
#
# **Reference.** (i) *Redox cycling.* Without glucose, with the generator at $c_\mathrm{red}=0$ and the collector at $c_\mathrm{ox}=0$, $c_\mathrm{red}/c_0$ solves Laplace's equation.
# The map $t=\cos(\pi z/P)$ takes the half period of width $P$ onto a half plane in which the two half fingers are the segments $[k,1]$ and $[-1,-k]$, $k=\cos(\pi w/2P)$;
# the flux between two such segments is a ratio of complete elliptic integrals, so per unit length of the fingers and per half period
# (K. Aoki, M. Morita, O. Niwa and H. Tabei, *J. Electroanal. Chem.* 256, 269, 1988)
#
# $$\frac{N}{D c_0}=\frac{K\big(\sqrt{1-k^2}\big)}{2K(k)} .$$
#
# (ii) *Mediator balance.* The enzyme turns every glucose molecule that enters through the top into two ferrocyanide ions, $2\int r\,\mathrm dA$, which leave through
# the fingers or through the top.

import numpy as np
from onesim.cad.exchange import load
from onesim.meshing import TriangularMesher, scaled
from onesim.numerics import Numerics
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.physics.chemistry import (
    FixedConcentration,
    ReactionIR,
    SpeciesTransport,
    TransportSpecies,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme
from scipy.constants import physical_constants
from scipy.special import ellipk

theme.set()

pitch, finger, mediator = 20e-6, 10e-6, 10.0
faraday = physical_constants["Faraday constant"][0]

# ## Geometry and mesh
#
# `section` cuts the plate at mid-depth. Quadratic triangles of 2 um, refined at the fingers, whose edges carry the singular flux: 0.25, 0.1, 0.04 and 0.016 um there.

part = load("glucose_sensor_interdigitated.step")
cell = part.section((0, 0, 1), origin=(0, 0, 0.5))
sides = cell.boundaries
meshes = {
    edge: scaled(
        TriangularMesher(
            target_size=2.0,
            grading=0.3,
            local_sizes={"generator": edge, "collector": edge},
        ).generate(cell),
        "um",
    )
    for edge in (0.25, 0.1, 0.04, 0.016)
}

fig = plots.figure(1, 2, size=(13, 7))
plots.geometry(
    part,
    selection={
        "generator": part.boundaries.generator,
        "collector": part.boundaries.collector,
        "bulk solution": part.boundaries.top,
    },
    labels=False,
    drawing_unit="um",
    length_unit="um",
    camera=plots.Camera(elevation=70, azimuth=-90),
    title="Electrolyte above half a period (STEP)",
    ax=fig[0],
)
plots.mesh(
    meshes[0.04],
    groups=("all",),
    legend=False,
    length_unit="um",
    title=f"{meshes[0.04].cell_count} quadratic triangles",
    ax=fig[1],
)
plots.show()

# ## Models
#
# One `SpeciesTransport` model with the three species; the enzyme reaction is first order in glucose and in ferricyanide (`forward_orders`). The calibration
# leaves out glucose and the reaction.

numerics = Numerics(
    spatial=FiniteElement(element=Lagrange(order=2)),
    nonlinear_solver=Newton(
        linear_solver=SparseDirect(), absolute_tolerance=1e-12, relative_tolerance=1e-10
    ),
)
cycling = SpeciesTransport(
    domain=cell.domain(),
    species=(
        TransportSpecies("ox", diffusivity=7e-10),
        TransportSpecies("red", diffusivity=7e-10),
    ),
)
calibration = {
    edge: Simulation(
        problem=Problem(
            name="Redox cycling",
            geometry=cell,
            physics=(cycling,),
            boundary_conditions=(
                FixedConcentration(
                    physics=cycling,
                    boundary=sides.generator,
                    value={"ox": mediator, "red": 0.0},
                ),
                FixedConcentration(
                    physics=cycling,
                    boundary=sides.collector,
                    value={"ox": 0.0, "red": mediator},
                ),
            ),
        ),
        mesh=mesh,
        numerics=numerics,
    ).solve_stationary()
    for edge, mesh in meshes.items()
}

enzyme = ReactionIR(
    "glucose oxidase",
    {"G": 1, "ox": 2},
    {"red": 2},
    {"kind": "constant", "unit": "m^3/mol/s", "value": 0.5},
    forward_orders={"G": 1, "ox": 1},
)
sensor = SpeciesTransport(
    domain=cell.domain(),
    reactions=(enzyme,),
    species=(
        TransportSpecies("G", diffusivity=6.7e-10),
        TransportSpecies("ox", diffusivity=7e-10),
        TransportSpecies("red", diffusivity=7e-10),
    ),
)
glucose = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
readings = {
    c: Simulation(
        problem=Problem(
            name="Glucose sensor",
            geometry=cell,
            physics=(sensor,),
            boundary_conditions=(
                FixedConcentration(
                    physics=sensor,
                    boundary=sides.generator | sides.collector,
                    value={"ox": mediator, "red": 0.0},
                ),
                FixedConcentration(
                    physics=sensor,
                    boundary=sides.top,
                    value={"G": c, "ox": mediator, "red": 0.0},
                ),
            ),
        ),
        mesh=meshes[0.04],
        numerics=numerics,
    ).solve_stationary()
    for c in glucose
}

# ## Results
#
# The ferrocyanide flux into the generator during redox cycling against the elliptic-integral solution on the four meshes, then the sensor current per
# unit length of finger, $I=F\,N_\mathrm{red}$ (one electron per ferrocyanide), and the balance of the mediator.

k = np.cos(np.pi * finger / (2 * pitch))
exact = 7e-10 * mediator * ellipk(1 - k**2) / (2 * ellipk(k**2))
print(f"redox cycling, exact flux per half period: {exact:.6e} mol/(m s)")
print(
    "edge cell size [um]   triangles   flux generator   flux collector   deviation from exact"
)
for edge, result in calibration.items():
    field = result.field(cycling.field("red"))
    print(
        f"{edge:19.3f} {meshes[edge].cell_count:11d} {field.boundary_flux(sides.generator):16.6e} {-field.boundary_flux(sides.collector):16.6e} {field.boundary_flux(sides.generator) / exact - 1:+20.2e}"
    )

print(
    "\nglucose [mM]   current [uA/m]   current / glucose   produced ferrocyanide   to the fingers   through the top   balance"
)
current = {}
for c, result in readings.items():
    red = result.field(sensor.field("red"))
    to_fingers, to_top = red.boundary_flux(
        sides.generator | sides.collector
    ), red.boundary_flux(sides.top)
    rate = -result.field(sensor.field("G")).boundary_flux(sides.top)
    current[c] = faraday * to_fingers
    print(
        f"{c:12.1f} {1e6 * current[c]:16.4f} {1e6 * current[c] / c:19.4f} {2 * rate:22.4e} {to_fingers:16.4e} {to_top:17.4e} {(to_fingers + to_top) / (2 * rate) - 1:+10.1e}"
    )
slope = np.polyfit(glucose[:4], [current[c] for c in glucose[:4]], 1)[0]
print(
    f"\nsensitivity from 0.5 to 5 mM: {1e6 * slope:.4f} uA/m per mM; deviation from linearity at 20 mM: {current[20.0] / (slope * 20.0) - 1:+.1%}"
)

# ## Figure
#
# Ferrocyanide during redox cycling (left), during the measurement at 5 mM glucose (middle), and the sensor current against the glucose concentration.

fig = plots.figure(1, 3, size=(20, 6))
plots.surface(
    calibration[0.04].field(cycling.field("red")),
    limits=(0, mediator),
    contours=12,
    length_unit="um",
    ylimits=(0, 4e-5),
    aspect="auto",
    label="ferrocyanide [mM]",
    title="Redox cycling: ferrocyanide",
    ax=fig[0],
)
plots.surface(
    readings[5.0].field(sensor.field("red")),
    contours=12,
    length_unit="um",
    aspect="auto",
    label="ferrocyanide [mM]",
    title="Sensor, 5 mM glucose: ferrocyanide",
    ax=fig[1],
)
plots.line(
    glucose,
    {"current": [1e6 * current[c] for c in glucose]},
    reference={"linear fit to 0.5-5 mM": 1e6 * slope * glucose},
    markers=True,
    xlabel="glucose [mM]",
    ylabel="current per finger length [uA/m]",
    title="Sensor response",
    legend="upper left",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Narrow the gap in `glucose_sensor_interdigitated_geometry.py`: the redox cycling current grows as $K(\sqrt{1-k^2})/K(k)$. Hold one finger at a reducing potential
# in the sensor and the ferricyanide it makes feeds the enzyme next to the other finger; a time-dependent study gives the response time of the sensor.
