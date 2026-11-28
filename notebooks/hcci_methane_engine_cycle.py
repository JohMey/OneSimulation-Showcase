"""OneSimulation example: homogeneous charge compression ignition of lean methane in an engine cylinder (0D).
Requires the installed, activated OneSimulation runtime.

A lean methane-air charge is compressed and expanded by a slider-crank piston and auto-ignites near the
top dead centre. The 53 species and 325 reactions of GRI-Mech 3.0 react in one well-stirred volume that
follows the piston, and the energy equation of the ideal gas closes the system. Pressure, temperature and
methane fraction are compared with a moving-wall reactor of the Cantera library, and the atoms of the
charge are checked for conservation.
"""

# # Homogeneous charge compression ignition of methane
#
# In a homogeneous charge compression ignition (HCCI) engine a premixed charge is compressed until it
# ignites everywhere at once. The ignition time follows from the chemistry alone: it depends on the
# temperature history of the charge, and the temperature in turn rises with the heat of the reactions. The
# cylinder is modelled as one well-stirred, adiabatic reactor of volume $V(t)$ set by the slider-crank
# kinematics. With the concentrations $c_i$ of the $N=53$ species of GRI-Mech 3.0, the molar internal
# energies $u_i(T)$ and heat capacities $c_{v,i}(T)$ of the ideal-gas mixture,
#
# $$\frac{\mathrm d(Vc_i)}{\mathrm dt}=V\,\dot\omega_i(c,T),\qquad
#   \sum_i Vc_i\,c_{v,i}\,\frac{\mathrm dT}{\mathrm dt}=-p\,\frac{\mathrm dV}{\mathrm dt}-\sum_i u_i\,V\dot\omega_i,\qquad p=RT\sum_ic_i .$$
#
# **Setup.** Bore 130 mm, stroke 160 mm, connecting rod 269.3 mm, compression ratio 15, 1500 rpm, so
# that one revolution takes 40 ms and the top dead centre is reached after 20 ms. The charge is
# methane and air (21 % O$_2$, 79 % N$_2$) at an equivalence ratio of 0.5, at 1.5 bar and 400 or 500 K at bottom
# dead centre. Two initial temperatures: at 400 K the charge only compresses and expands, at 500 K it ignites
# before the top dead centre.
#
# The mechanism is read from `hcci_methane_engine_cycle.json`, GRI-Mech 3.0 (G. P. Smith et al.,
# http://combustion.berkeley.edu/gri-mech/version30/text30.html) written as a reaction network with its
# NASA polynomials.
#
# **Reference.** (i) *Cantera* 3.2 (D. G. Goodwin et al., https://cantera.org), an `IdealGasMoleReactor` of the same mechanism whose wall
# moves with the piston velocity, integrated with tolerances of $10^{-10}$: pressure, temperature and
# methane mole fraction at thirteen times are listed in the notebook. (ii) *Conservation of atoms*: the
# amounts of C, H, O and N in the cylinder, $V\sum_ic_ia_{ie}$, do not change in any reaction. The ratios of the amounts are
# unaffected by the time integration of the volume change and so test the reactions alone.

import json

import numpy as np
from onesim.cad.geometry import LumpedDomain
from onesim.meshing import LumpedMesh
from onesim.numerics import Numerics
from onesim.numerics.discretization import LumpedParameters
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.numerics.time import BDF, AdaptiveTimeStep
from onesim.physics.chemistry import ReactionNetworkIR
from onesim.physics.multiphysics import AdiabaticReaction, SliderCrankVolume
from onesim.simulation import ExecutionOptions, Problem, Simulation
from onesim.simulation.initial_conditions import InitialValue
from onesim.visualization import plots, theme
from scipy.constants import gas_constant
from scipy.interpolate import CubicSpline

theme.set()

# ## Reactor and mechanism
#
# `SliderCrankVolume` prescribes the volume and its rate from the crank geometry; `AdiabaticReaction` carries
# the species concentrations and the temperature of the 0D system on a `LumpedDomain`. The time is stepped
# with the second-order BDF method with a step that adapts to the ignition (from 0.1 us up to 0.2 ms), and a Newton
# method with the analytic Jacobian of the 325 reactions.

network = ReactionNetworkIR.from_dict(json.load(open("hcci_methane_engine_cycle.json")))
names = [species.species_id for species in network.species]
elements = sorted(
    {
        atom
        for species in network.species
        for atom, _ in dict(species.composition).items()
    }
)
amounts = np.array(
    [
        [dict(species.composition).get(atom, 0) for species in network.species]
        for atom in elements
    ]
)
cylinder = SliderCrankVolume(
    bore=0.13,
    stroke=0.16,
    connecting_rod=0.2693,
    compression_ratio=15,
    rotation_frequency=25.0,
)
charge = {"CH4": 1.0, "O2": 4.0, "N2": 4 * 79 / 21}
fraction = np.array([charge.get(name, 0.0) for name in names])
fraction /= fraction.sum()
pressure_start, duration = 1.5e5, 0.024

runs = {}
for start in (400.0, 500.0):
    domain = LumpedDomain()
    reactor = AdiabaticReaction(
        domain=domain.system,
        network=network,
        volumetric_heat_capacity=None,
        volume_law=cylinder,
    )
    fields = tuple(reactor.concentration(name) for name in names) + (
        reactor.temperature,
    )
    problem = Problem(
        name=f"HCCI of methane, {start:.0f} K",
        geometry=domain,
        physics=(reactor,),
        initial_conditions=tuple(
            InitialValue(field, value)
            for field, value in zip(
                fields, (*(fraction * pressure_start / (gas_constant * start)), start)
            )
        ),
    )
    result = Simulation(
        problem=problem,
        mesh=LumpedMesh(domain),
        numerics=Numerics(
            spatial=LumpedParameters(),
            time_integrator=BDF(order=2),
            nonlinear_solver=Newton(
                linear_solver=SparseDirect(),
                jacobian="analytic",
                absolute_tolerance=1e-10,
                relative_tolerance=1e-8,
            ),
        ),
    ).run(
        start_time=0.0,
        end_time=duration,
        time_step=AdaptiveTimeStep(
            initial=1e-7,
            minimum=1e-14,
            maximum=2e-4,
            absolute_tolerance=1e-9,
            relative_tolerance=1e-5,
        ),
        execution_options=ExecutionOptions(max_steps=None),
    )
    runs[start] = (reactor, result)
print(
    f"{len(names)} species, {len(network.reactions)} reactions; accepted steps: "
    + ", ".join(
        f"{len(result.times)} at {start:.0f} K" for start, (_, result) in runs.items()
    )
)

# ## Comparison with the moving-wall reactor
#
# Pressure, temperature and methane mole fraction at the thirteen reference times, then the time of
# ignition (the largest pressure rise between 16 and 22 ms) and the peak values, and the
# conservation of the atoms over the whole cycle. The mole fraction of methane is $c_\mathrm{CH_4}RT/p$.

times = np.array(
    [
        0.0,
        0.004,
        0.008,
        0.012,
        0.016,
        0.018,
        0.019,
        0.0192,
        0.0193,
        0.0195,
        0.020,
        0.022,
        0.024,
    ]
)
cantera = {
    400.0: (
        np.array(
            [
                1.5,
                1.646,
                2.266,
                4.453,
                15.52,
                35.654,
                50.183,
                52.657,
                53.753,
                55.595,
                57.64,
                35.664,
                15.525,
            ]
        )
        * 1e5,
        np.array(
            [
                400.0,
                410.4,
                448.13,
                538.07,
                744.64,
                914.07,
                991.75,
                1003.08,
                1007.97,
                1016.01,
                1024.71,
                914.33,
                744.88,
            ]
        ),
        np.array(
            [
                0.049881,
                0.049881,
                0.049881,
                0.049881,
                0.049881,
                0.049881,
                0.049881,
                0.04988,
                0.04988,
                0.049879,
                0.049873,
                0.04985,
                0.049848,
            ]
        ),
    ),
    500.0: (
        np.array(
            [
                1.5,
                1.645,
                2.257,
                4.401,
                15.074,
                34.253,
                48.298,
                52.067,
                107.116,
                110.306,
                113.516,
                71.533,
                32.442,
            ]
        )
        * 1e5,
        np.array(
            [
                500.0,
                512.57,
                557.92,
                664.68,
                904.07,
                1097.68,
                1193.1,
                1239.27,
                2506.86,
                2515.82,
                2518.61,
                2290.82,
                1945.49,
            ]
        ),
        np.array(
            [
                0.049881,
                0.049881,
                0.049881,
                0.049881,
                0.049881,
                0.049873,
                0.049124,
                0.046092,
                2.0389e-15,
                1.2296e-18,
                1.4551e-18,
                3.061e-20,
                1.6306e-23,
            ]
        ),
    ),
}
cantera_ignition = {500.0: 0.01925}
history = {}
for start, (reactor, result) in runs.items():
    time = np.asarray(result.field(reactor.volume).history["times"])
    series = lambda ref: np.asarray(result.field(ref).history["values"]).ravel()
    temperature, volume = series(reactor.temperature), series(reactor.volume)
    concentration = np.column_stack(
        [series(reactor.concentration(name)) for name in names]
    )
    pressure = concentration.sum(axis=1) * gas_constant * temperature
    methane = (
        concentration[:, names.index("CH4")] * gas_constant * temperature / pressure
    )
    history[start] = (time, pressure, temperature, methane, volume, concentration)
print(
    f"{'':>8s}  {'time [ms]':>9s} {'p [bar]':>9s} {'Cantera':>9s} {'T [K]':>9s} {'Cantera':>9s} {'T deviation':>11s} {'x(CH4)':>11s} {'Cantera':>11s}"
)
for start, (
    time,
    pressure,
    temperature,
    methane,
    volume,
    concentration,
) in history.items():
    spline = CubicSpline(time, np.column_stack((pressure, temperature, methane)))(times)
    for k, t in enumerate(times):
        print(
            f"{start:6.0f} K  {1e3 * t:9.2f} {spline[k, 0] / 1e5:9.3f} {cantera[start][0][k] / 1e5:9.3f} {spline[k, 1]:9.2f} {cantera[start][1][k]:9.2f} "
            f"{spline[k, 1] - cantera[start][1][k]:+11.2f} {spline[k, 2]:11.4e} {cantera[start][2][k]:11.4e}"
        )
print()
for start, (
    time,
    pressure,
    temperature,
    methane,
    volume,
    concentration,
) in history.items():
    window = (time >= 0.016) & (time <= 0.022)
    rate = CubicSpline(time, pressure)(time, 1)
    inventory = (volume[:, None] * concentration) @ amounts.T
    present = inventory[0] > 0
    ratio = inventory[:, present] / inventory[:, [elements.index("N")]]
    line = f"{start:.0f} K: peak pressure {pressure.max() / 1e5:.2f} bar, peak temperature {temperature.max():.1f} K, lowest CH4 fraction {methane.min():.3e}, "
    line += f"atoms of {', '.join(np.array(elements)[present])}: ratios to N change by at most {np.abs(ratio / ratio[0] - 1).max():.1e}, amounts by {np.abs(inventory[:, present] / inventory[0, present] - 1).max():.1e}"
    if start in cantera_ignition:
        line += f"; ignition at {1e3 * time[window][np.argmax(rate[window])]:.3f} ms (Cantera {1e3 * cantera_ignition[start]:.3f} ms)"
    print(line)
print("Cantera peak values: 400 K 57.64 bar, 1024.7 K; 500 K 113.52 bar, 2520.8 K")

# ## Figure
#
# Pressure and temperature of the cycle for both initial temperatures with the Cantera values (markers),
# and for the igniting charge the pressure rise rate around the top dead centre and the mole fractions of
# methane and of some intermediates and products.

fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    y={
        "500 K": (1e3 * history[500.0][0], history[500.0][1] / 1e5),
        "400 K": (1e3 * history[400.0][0], history[400.0][1] / 1e5),
    },
    points={
        "Cantera, 500 K": (1e3 * times, cantera[500.0][0] / 1e5),
        "Cantera, 400 K": (1e3 * times, cantera[400.0][0] / 1e5),
    },
    scale="logy",
    xlabel="time [ms]",
    ylabel="pressure [bar]",
    title="Pressure in the cylinder",
    legend="upper left",
    ax=fig[0],
)
plots.line(
    y={
        "500 K": (1e3 * history[500.0][0], history[500.0][2]),
        "400 K": (1e3 * history[400.0][0], history[400.0][2]),
    },
    points={
        "Cantera, 500 K": (1e3 * times, cantera[500.0][1]),
        "Cantera, 400 K": (1e3 * times, cantera[400.0][1]),
    },
    xlabel="time [ms]",
    ylabel="temperature [K]",
    title="Temperature of the charge",
    legend="upper left",
    ax=fig[1],
)
time, pressure, temperature, methane, volume, concentration = history[500.0]
total = concentration.sum(axis=1)
window = (time >= 0.0189) & (time <= 0.0197)
plots.line(
    y={
        name: (
            1e3 * time[window],
            concentration[window, names.index(name)] / total[window],
        )
        for name in ("CH4", "CO", "CO2", "H2O", "OH")
    },
    scale="logy",
    xlabel="time [ms]",
    ylabel="mole fraction",
    title="Species during the ignition at 500 K",
    legend="lower right",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Change the compression ratio, the equivalence ratio or the engine speed in `cylinder` and `charge`: a
# richer charge or a higher speed shifts the ignition towards the top dead centre. A heat loss
# through the cylinder walls, or another mechanism, only changes the reactor and the network that
# are passed to `Simulation`.
