"""OneSimulation example: the periodic state of a periodically fed well-mixed reactor (0D).
Requires the installed, activated OneSimulation runtime.

A species enters a well-mixed volume at a rate that pulses twice per second and is consumed by a
first-order and a second-order reaction. Wanted is the one initial concentration whose trajectory closes
after exactly one second: a bounded least-squares fit over real transient runs drives the difference
between the end and the start of that interval to zero, and the derivative of the fit is the Floquet
multiplier of the period map. The periodic state, that multiplier and the balance over one period are
compared with closed-form results, and a run over a hundred periods shows the approach to the state.
"""

# # The periodic state of a periodically fed reactor
#
# A reactor that is fed in pulses never reaches a steady state: after the start-up it settles on a state
# that repeats with the period of the feed. Finding that state by waiting for it is slow, because the
# memory of the initial charge decays only as fast as the slowest reaction. The direct way is a boundary
# value problem in time: look for the initial concentration whose trajectory returns to itself after one
# period, and solve the single scalar equation $c(T)-c(0)=0$ for it.
#
# One species $U$ is fed into a well-mixed volume with the rate $q(t)=q_0\sin^2(2\pi f t)$ and consumed by
# a first-order reaction $U\to\varnothing$ and a second-order reaction $2U\to\varnothing$, so that
#
# $$\frac{\mathrm dc}{\mathrm dt}=q_0\sin^2(2\pi f t)-k_1c-k_2c^2 .$$
#
# | quantity | value |
# |---|---|
# | feed amplitude $q_0$ | 0.25 mol m$^{-3}$ s$^{-1}$ |
# | feed frequency $f$ | 1 s$^{-1}$ (the feed itself repeats every 0.5 s) |
# | first-order coefficient $k_1$ | 0.05 s$^{-1}$ |
# | second-order coefficient $k_2$ | 0.015 m$^3$ mol$^{-1}$ s$^{-1}$ |
# | shooting interval $T=1/f$ | 1 s, that is two feed cycles |
# | unknown | the initial concentration $c(0)$ |
#
# The reactor is a lumped (0D) volume, the two reactions are ordinary mass-action laws (the rate of
# $2U\to\varnothing$ is $k_2c^2/2$ per reaction event, so that two molecules leave per event), and the
# pulsed feed is the time function $q_0/2-(q_0/2)\cos(4\pi f t)$, which is $q_0\sin^2(2\pi ft)$ exactly.
#
# **Reference.** All reference values follow from the equation itself.
#
# 1. *Averaged balance.* Over one period the left-hand side integrates to zero, so
#    $k_1\overline c+k_2\overline{c^2}=\bar q=q_0/2$. The state of the reactor fed with the mean rate is the
#    positive root of $k_2c^2+k_1c-q_0/2=0$, that is
#    $c^\ast=\bigl(-k_1+\sqrt{k_1^2+2k_2q_0}\bigr)/(2k_2)=5/3$ mol m$^{-3}$ for these numbers. The periodic
#    state oscillates about it, and the integral identity $\int_0^T(k_1c+k_2c^2)\,\mathrm dt=q_0T/2$ holds exactly.
# 2. *Floquet multiplier.* A disturbance $\delta$ of the periodic state obeys
#    $\dot\delta=-(k_1+2k_2c(t))\,\delta$, so after one period it is multiplied by
#    $\mu=\exp\bigl(-k_1T-2k_2\int_0^Tc\,\mathrm dt\bigr)$. That number is also the derivative of the shooting
#    residual plus one, and it governs how fast any initial charge approaches the periodic state
#    (J. Guckenheimer and P. Holmes, *Nonlinear Oscillations, Dynamical Systems, and Bifurcations of
#    Vector Fields*, Springer 1983, §1.5).
# 3. *Shooting.* Solving a periodic boundary value problem by driving the mismatch of one integration to
#    zero is the single-shooting method of U. M. Ascher, R. M. M. Mattheij and R. D. Russell, *Numerical
#    Solution of Boundary Value Problems for Ordinary Differential Equations*, SIAM 1995, §4.2.
# 4. *Self-similarity.* Because the feed repeats every $T/2$, the periodic state must repeat every $T/2$
#    as well: the two halves of the computed orbit must coincide.

import numpy as np
from onesim.cad.geometry import LumpedDomain
from onesim.meshing import LumpedMesh
from onesim.numerics import Numerics
from onesim.numerics.discretization import LumpedParameters
from onesim.numerics.nonlinear import LeastSquares
from onesim.numerics.time import ClassicalRungeKutta4
from onesim.physics.chemistry import (
    ReactionIR,
    ReactionKinetics,
    ReactionNetworkIR,
    SpeciesIR,
)
from onesim.simulation import ExecutionOptions, Problem, Simulation, periodic
from onesim.simulation.initial_conditions import InitialValue
from onesim.simulation.studies import SimulationStudyService, StudyParameter
from onesim.visualization import plots, theme

theme.set()

# ## Reactor and feed
#
# The network holds one species and the two consuming reactions; neither has a product, so the element
# balance is not enforced. `periodic` builds the pulsed feed as a species source, and the rate
# coefficients are constants, so the declared reactor temperature never enters the rates.

feed_rate, first_order, second_order, frequency = 0.25, 0.05, 0.015, 1.0
period = 1.0 / frequency
network = ReactionNetworkIR(
    "periodically_fed_consumption",
    "1",
    species=(SpeciesIR("U", 0, 1e-25),),
    reactions=(
        ReactionIR("removal", {"U": 1}, {}, {"kind": "constant", "value": first_order}),
        ReactionIR(
            "pairing", {"U": 2}, {}, {"kind": "constant", "value": 0.5 * second_order}
        ),
    ),
    strict_balance=False,
)
feed = periodic(
    frequency=2.0 * frequency,
    amplitude=-0.5 * feed_rate,
    mean=0.5 * feed_rate,
    shape="cosine",
)
domain = LumpedDomain()
model = ReactionKinetics(
    domain=domain.system, network=network, species_sources={"U": feed}
)
concentration = model.concentration("U")
equilibrium = (
    -first_order + np.sqrt(first_order**2 + 2 * second_order * feed_rate)
) / (2 * second_order)
print(
    f"feed: {feed_rate:.3f} mol/m^3/s peak, mean {0.5 * feed_rate:.4f} mol/m^3/s, repeating every {0.5 / frequency:.3f} s"
)
print(f"state of the reactor fed with the mean rate: c* = {equilibrium:.9f} mol/m^3")

# ## Shooting over real runs
#
# Each trial is one transient simulation of the reactor over one period with the classical four-stage
# explicit Runge-Kutta method at a fixed step, so the period map is a smooth function of the initial
# concentration. `SimulationStudyService` builds and runs those simulations, `LeastSquares` moves the
# initial concentration inside the bounds $[0,4]$ mol m$^{-3}$ until the mismatch $c(T)-c(0)$ vanishes, with
# the central-difference derivative of the residual and tolerances of $10^{-13}$. Three step sizes show
# that the located state does not depend on the integration step.

numerics = Numerics(spatial=LumpedParameters(), time_integrator=ClassicalRungeKutta4())
build = lambda values: Simulation(
    problem=Problem(
        name="Periodically fed reactor",
        geometry=domain,
        physics=(model,),
        initial_conditions=(InitialValue(concentration, values["start"]),),
    ),
    mesh=LumpedMesh(domain),
    numerics=numerics,
)
advance = lambda simulation, step, periods=1.0: simulation.run(
    start_time=0.0,
    end_time=periods * period,
    time_step=step,
    execution_options=ExecutionOptions(max_steps=None),
)
history = lambda result: result.field(concentration).time_series()
measure = lambda result: {
    "mismatch": float(history(result)[1][-1] - history(result)[1][0])
}
steps = (0.02, 0.01, 0.005)
studies = {
    step: SimulationStudyService(
        parameters=(StudyParameter("start", 0.0, 4.0),),
        build=build,
        measure=measure,
        solve=lambda simulation, step=step: advance(simulation, step),
    )
    for step in steps
}
fitter = LeastSquares(
    method="trust_region_reflective",
    jacobian="3-point",
    options={"ftol": 1e-13, "xtol": 1e-13, "gtol": 1e-14},
)
fits = {
    step: studies[step].fit(
        residuals=lambda measured: np.array([measured["mismatch"]]),
        solver=fitter,
        maximum_runs=80,
        start={"start": 0.25},
    )
    for step in steps
}
periodic_start = fits[steps[-1]].parameters["start"]
orbit = advance(build({"start": periodic_start}), steps[-1])
times, values = history(orbit)
long_run = advance(build({"start": 0.25}), steps[1], periods=100.0)
long_times, long_values = history(long_run)
sweep = studies[steps[1]].sweep(
    combinations=[{"start": value} for value in np.linspace(0.2, 3.6, 10)]
)

# ## Results
#
# The located initial concentration for the three steps, the mismatch it leaves and the measured Floquet
# multiplier; then the closed-form comparisons. The multiplier comes from the Jacobian of the fit,
# $\mu=\partial(c(T)-c(0))/\partial c(0)+1$, and is compared with
# $\exp(-k_1T-2k_2\int_0^Tc\,\mathrm dt)$ evaluated on the computed orbit.

print("step [s]   runs   c(0) [mol/m^3]   mismatch [mol/m^3]   multiplier   converged")
for step in steps:
    fit = fits[step]
    print(
        f"{step:8.3f} {fit.run_count:6d} {fit.parameters['start']:16.9f} {fit.residuals[0]:20.2e} "
        f"{fit.jacobian[0, 0] + 1.0:12.9f}   {fit.converged}"
    )
multiplier = fits[steps[-1]].jacobian[0, 0] + 1.0
exponent = first_order * period + 2 * second_order * np.trapezoid(values, times)
removed = np.trapezoid(first_order * values + second_order * values**2, times)
halves = np.abs(values[: 1 + len(times) // 2] - values[len(times) // 2 :]).max()
print(
    f"periodic state c(0) = {periodic_start:.9f} mol/m^3, against the averaged equilibrium c* = {equilibrium:.9f} mol/m^3 "
    f"({periodic_start / equilibrium - 1:+.2e} relative)"
)
print(
    f"orbit between {values.min():.9f} and {values.max():.9f} mol/m^3, mean {np.trapezoid(values, times) / period:.9f} mol/m^3"
)
print(
    f"step study: c(0) changes by {fits[steps[0]].parameters['start'] - periodic_start:+.2e} mol/m^3 from step "
    f"{steps[0]:.3f} s to {steps[-1]:.3f} s and by {fits[steps[1]].parameters['start'] - periodic_start:+.2e} mol/m^3 from {steps[1]:.3f} s"
)
print(
    f"Floquet multiplier {multiplier:.9f}, closed form exp(-{exponent:.9f}) = {np.exp(-exponent):.9f} "
    f"({multiplier / np.exp(-exponent) - 1:+.1e} relative)"
)
print(
    f"balance over one period: removed {removed:.9f} mol/m^3, fed {feed_rate * period / 2:.9f} mol/m^3 "
    f"(difference {removed - feed_rate * period / 2:+.2e})"
)
print(
    f"the two halves of the orbit differ by at most {halves:.2e} mol/m^3, as the feed period demands"
)
print(
    f"after 100 periods from c(0) = 0.25 mol/m^3: {long_values[-1]:.9f} mol/m^3, deviation from the periodic state "
    f"{long_values[-1] - periodic_start:+.3e}, predicted {(0.25 - periodic_start) * multiplier ** 100:+.3e}"
)

# ## Figure
#
# The periodic orbit over one period together with the pulsed feed on the right axis; the shooting
# residual over the whole bracket of initial concentrations, which crosses zero once; and the approach of
# the hundred-period run, sampled once per period, against the geometric decay with the Floquet
# multiplier.

stride = round(period / steps[1])
fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    times,
    {"concentration": values},
    right={"feed rate": np.asarray(feed(times))},
    reference={"averaged equilibrium": np.full_like(times, equilibrium)},
    xlabel="time [s]",
    ylabel="concentration [mol/m^3]",
    right_label="feed rate [mol/m^3/s]",
    title="The periodic state and its feed",
    legend="lower right",
    ax=fig[0],
)
plots.line(
    np.array(sweep.column("start")),
    {"c(T) - c(0)": np.array(sweep.column("mismatch"))},
    markers=True,
    hlines={"closed orbit": 0.0},
    vlines={"located state": periodic_start},
    xlabel="initial concentration [mol/m^3]",
    ylabel="mismatch after one period [mol/m^3]",
    title="The shooting residual",
    legend="upper right",
    ax=fig[1],
)
plots.line(
    long_times[::stride],
    {"run from 0.25 mol/m^3": np.abs(long_values[::stride] - periodic_start)},
    reference={
        "geometric decay with the multiplier": np.abs(0.25 - periodic_start)
        * multiplier ** np.arange(len(long_times[::stride]))
    },
    scale="logy",
    xlabel="time [s]",
    ylabel="distance from the periodic state [mol/m^3]",
    title="Approach to the periodic state",
    legend="lower left",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Raise the second-order coefficient and the multiplier shrinks: the reactor forgets its charge within a
# few periods, and waiting for the periodic state becomes as cheap as shooting for it. Lower $k_1$ and
# $k_2$ and the multiplier approaches one, the approach takes thousands of periods, and only the fit
# finds the state. A second species, a temperature balance or a feed read from a measured table changes
# the declaration alone: the shooting stays one scalar unknown per stored field.
