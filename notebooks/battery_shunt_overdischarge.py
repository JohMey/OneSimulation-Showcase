"""OneSimulation example: overdischarge protection of a two-cell battery string with shunt resistors.
Requires the installed, activated OneSimulation runtime.

Two lumped lithium-ion cells in series, one of them with an internal short, are discharged by a
current source; a shunt resistor across each cell is switched on the moment that cell falls to 20 %
state of charge, so the weak cell is bypassed instead of being driven into reversal.

The string is declared as a circuit of batteries, switched resistors and a current source, advanced
with variable-step BDF2 and a Newton solve of the nodal equations, and switched by events that the
integrator locates on the state of charge. The switching times, the bypass transient and the
unprotected end state are compared with the closed-form solution of the same network.
"""

# # Overdischarge protection of a battery string with shunt resistors
#
# A string of two identical 12 Ah lithium-ion cells is discharged by a current source
# $I=C_\mathrm{rate}\times 12$ A. From $t=50$ s cell 1 develops an internal short of $2\,\Omega$,
# so it drains faster than cell 2. Without protection the string ends with cell 1 pushed past
# empty into voltage reversal while cell 2 still holds charge. With protection a shunt resistor
# across each cell is switched from $100\,\mathrm{M}\Omega$ to about $2\cdot10^{-8}\,\Omega$ the
# moment that cell's state of charge reaches 0.2: the cell is bypassed, empties into its shunt and
# the string current flows past it. This is the cell-balancing idea of the battery-management
# literature.
#
# **Cell.** Each cell is an equivalent circuit with an open-circuit voltage that is affine in the
# state of charge $z$, a series resistance and coulomb counting,
#
# $$V = V_\mathrm{oc}(z) + R\,i,\qquad V_\mathrm{oc}(z) = V_\mathrm{empty} +
#   (V_\mathrm{full}-V_\mathrm{empty})\,z,\qquad Q\,\frac{\mathrm dz}{\mathrm dt} = i ,$$
#
# with the branch current $i$ counted positive from the plus to the minus terminal, so $i<0$ while
# the cell delivers charge. The affine curve reaches 0 V at the empty cell and continues below, so
# a cell can be driven into reversal.
#
# **Network.** The library writes the modified nodal equations of the whole string,
# $\mathsf B\,\mathbf i=\mathbf 0$ and $\mathbf v=\mathsf B^{\mathsf T}\mathbf u$ together with the
# element laws; the charge states of the two cells are the differential unknowns and the node
# potentials the algebraic ones. The short and the two shunts are switched resistors: their mode is
# a state that changes only at an event.
#
# | element | terminals | law |
# |---|---|---|
# | current source | top $\to$ ground | $I=C_\mathrm{rate}\times 12$ A, constant |
# | cell 1 | top $\to$ middle | 12 Ah, $R=4$ m$\Omega$, 4.15 V full, 0 V empty, $z(0)=1$ |
# | cell 2 | middle $\to$ ground | the same cell |
# | internal short of cell 1 | top $\to$ middle | $100\,\mathrm{M}\Omega$, switched to $2\,\Omega$ after 50 s |
# | shunt of cell 1 | top $\to$ middle | $100\,\mathrm{M}\Omega$, switched to $\varepsilon\cdot10^{8}\,\Omega$ at $z_1=0.2$ |
# | shunt of cell 2 | middle $\to$ ground | $100\,\mathrm{M}\Omega$, switched to $\varepsilon\cdot10^{8}\,\Omega$ at $z_2=0.2$ |
#
# **Numerical method.** Variable-step BDF2, with Newton's method on the analytic Jacobian and a
# sparse direct solve for the nodal system; the step controller runs between $10^{-9}$ s and 25 s.
# The three switchings are declared as field events: the integrator locates the crossing of the
# state of charge, resets the switch mode there and continues. The short is switched in when cell 2
# has delivered the charge of its first 50 s, which is $t=50$ s.
#
# **Reference.** The equivalent circuit with coulomb counting follows G. L. Plett, *Battery
# Management Systems, Volume I: Battery Modeling*, ch. 2; the nodal formulation follows C.-W. Ho,
# A. E. Ruehli and P. A. Brennan, *The modified nodal approach to network analysis*, IEEE Trans.
# Circuits Syst. 22, 504 (1975). With an affine open-circuit curve the network has a closed-form
# solution, which is used as the reference:
#
# * cell 2 carries only the source current until its shunt fires, so $z_2(t)=1-It/Q$ and
#   $t_2=0.8\,Q/I$;
# * cell 1 with the short of conductance $G=1/R_\mathrm{s}$ obeys
#   $\mathrm dz_1/\mathrm dt=-(I+G(V_\mathrm{full}-V_\mathrm{empty})z_1)/(Q(1+RG))$, so with
#   $\zeta=IR_\mathrm{s}/(V_\mathrm{full}-V_\mathrm{empty})$ and
#   $\theta=Q(R_\mathrm{s}+R)/(V_\mathrm{full}-V_\mathrm{empty})$
#   $$z_1(t)=\bigl(z_1(50\,\mathrm s)+\zeta\bigr)e^{-(t-50\,\mathrm s)/\theta}-\zeta ,\qquad
#     t_1 = 50\,\mathrm s + \theta\,\ln\frac{z_1(50\,\mathrm s)+\zeta}{0.2+\zeta} ,$$
#   which also gives the state of charge the unprotected cell ends at;
# * a bypassed cell relaxes with the time constant $\tau=RQ/(V_\mathrm{full}-V_\mathrm{empty})$
#   towards the terminal voltage $-IR_\mathrm{on}$ of its closed shunt;
# * charge balance: $z(t)=1+\int_0^t i\,\mathrm dt/Q$ for both cells.
#
# The values usually quoted for this protection case are shunts firing near 4400 s and 5800 s at
# 0.5C and near 1350 s and 1450 s at 2C, with the unprotected string at 0.5C ending near
# $z_1=-0.1$ and $z_2=0.07$ after 6700 s.

import time

import numpy as np
from onesim.cad.geometry import LumpedDomain
from onesim.meshing import LumpedMesh
from onesim.numerics import Numerics
from onesim.numerics.discretization import LumpedParameters
from onesim.numerics.linear import SparseDirect
from onesim.numerics.nonlinear import Newton
from onesim.numerics.time import BDF, AdaptiveTimeStep
from onesim.physics.systems import (
    Circuit,
    CircuitBattery,
    CircuitCurrentSource,
    CircuitSwitchedResistor,
)
from onesim.simulation import Problem, Simulation
from onesim.visualization import plots, theme

theme.set()

# ## Cells, short and shunts
#
# A 12 Ah cell with a 4 m$\Omega$ series resistance, which is the 25 mV loss of the cell at 6 A.
# The open shunt of 100 M$\Omega$ leaks 40 nA and the closed shunt is as small as double precision
# allows next to it.

capacity, one_c, resistance = 12.0 * 3600.0, 12.0, 4.0e-3
full_voltage, empty_voltage = 4.15, 0.0
open_resistance, closed_resistance, short_resistance = (
    1.0e8,
    1.0e8 * np.finfo(float).eps,
    2.0,
)
threshold, delay, rates = 0.2, 50.0, (0.5, 2.0)
quoted = {(0.5, 1): 4400.0, (0.5, 2): 5800.0, (2.0, 1): 1350.0, (2.0, 2): 1450.0}

# ## The string as a circuit
#
# One circuit per C-rate, on a lumped domain. `Circuit.as_model` turns the network into a transient
# model whose consistent initial state comes from `initial_values`; the same declaration serves the
# unprotected and the protected string, which differ only in the events that are handed to the run.

domain = LumpedDomain()
strings = {
    rate: Circuit(
        components=(
            CircuitCurrentSource(
                name="load", positive="top", negative="0", current=rate * one_c
            ),
            CircuitBattery(
                name="cell 1",
                positive="top",
                negative="middle",
                charge_capacity=capacity,
                internal_resistance=resistance,
                empty_voltage=empty_voltage,
                full_voltage=full_voltage,
                initial_state_of_charge=1.0,
            ),
            CircuitBattery(
                name="cell 2",
                positive="middle",
                negative="0",
                charge_capacity=capacity,
                internal_resistance=resistance,
                empty_voltage=empty_voltage,
                full_voltage=full_voltage,
                initial_state_of_charge=1.0,
            ),
            CircuitSwitchedResistor(
                name="short",
                positive="top",
                negative="middle",
                open_resistance=open_resistance,
                closed_resistance=short_resistance,
            ),
            CircuitSwitchedResistor(
                name="shunt 1",
                positive="top",
                negative="middle",
                open_resistance=open_resistance,
                closed_resistance=closed_resistance,
            ),
            CircuitSwitchedResistor(
                name="shunt 2",
                positive="middle",
                negative="0",
                open_resistance=open_resistance,
                closed_resistance=closed_resistance,
            ),
        )
    ).as_model(domain=domain.system)
    for rate in rates
}
problems = {
    rate: Problem(
        name=f"Two-cell string at {rate:.1f}C",
        geometry=domain,
        physics=(model,),
        initial_conditions=model.initial_values(),
    )
    for rate, model in strings.items()
}
mesh = LumpedMesh(domain)
print(
    "circuit states per string: "
    + ", ".join(
        reference.name
        for reference in strings[0.5].fields()
        if reference.role == "differential"
    )
)

# ## Events
#
# Every switching is a threshold on a physical field: the short closes when cell 2 has given the
# charge of 50 s, each shunt closes when its own cell falls through 0.2 on the way down.

declared = {
    (rate, protected): (
        strings[rate].switch_at_threshold(
            "short",
            strings[rate].state_of_charge("cell 2"),
            1.0 - rate * one_c * delay / capacity,
            closed=True,
        ),
    )
    + tuple(
        strings[rate].switch_at_threshold(
            f"shunt {cell}",
            strings[rate].state_of_charge(f"cell {cell}"),
            threshold,
            closed=True,
        )
        for cell in (1, 2)
        if protected
    )
    for rate in rates
    for protected in (False, True)
}

# ## Simulation
#
# Both C-rates without and with protection, and the protected 0.5C string once more at a looser and
# at a tighter step tolerance. The histories of the states of charge, the terminal voltages, the
# cell currents and the switch modes come from the accepted steps of each run; the firing time of a
# shunt is the step at which its mode changes.

tolerances = (1e-5, 1e-7, 1e-9)
end_times = {
    (0.5, False): 6700.0,
    (0.5, True): 10000.0,
    (2.0, False): 1700.0,
    (2.0, True): 10000.0,
}
numerics = Numerics(
    spatial=LumpedParameters(),
    time_integrator=BDF(order=2),
    nonlinear_solver=Newton(
        linear_solver=SparseDirect(relative_tolerance=1e-12, absolute_tolerance=1e-14),
        jacobian="analytic",
        relative_tolerance=1e-10,
        absolute_tolerance=1e-12,
        maximum_iterations=30,
    ),
)
cases = [(rate, protected, 1e-7) for rate in rates for protected in (False, True)]
cases += [(0.5, True, tolerance) for tolerance in tolerances if tolerance != 1e-7]
runs = {}
for rate, protected, tolerance in cases:
    model = strings[rate]
    started = time.perf_counter()
    result = Simulation(problem=problems[rate], mesh=mesh, numerics=numerics).run(
        start_time=0.0,
        end_time=end_times[rate, protected],
        time_step=AdaptiveTimeStep(
            initial=0.1,
            minimum=1e-9,
            maximum=25.0,
            relative_tolerance=tolerance,
            absolute_tolerance=1e-10,
        ),
        events=declared[rate, protected],
    )
    times, charge = result.field(model.state_of_charge("cell 1")).time_series()
    modes = [
        result.field(model.switch_mode(f"shunt {cell}")).time_series()[1]
        for cell in (1, 2)
    ]
    runs[rate, protected, tolerance] = dict(
        times=times,
        charge=np.column_stack(
            (charge, result.field(model.state_of_charge("cell 2")).time_series()[1])
        ),
        voltage=np.column_stack(
            [
                result.field(model.terminal_voltage(f"cell {cell}")).time_series()[1]
                for cell in (1, 2)
            ]
        ),
        current=np.column_stack(
            [
                result.field(model.branch_current(f"cell {cell}")).time_series()[1]
                for cell in (1, 2)
            ]
        ),
        fired=[
            times[np.argmax(np.ravel(mode) > 0.5)] if protected else np.nan
            for mode in modes
        ],
        steps=len(times) - 1,
        seconds=time.perf_counter() - started,
    )
    print(
        f"{rate:4.1f}C  {'with' if protected else 'without':7s} protection, tolerance {tolerance:.0e}: "
        f"{runs[rate, protected, tolerance]['steps']:5d} accepted steps in "
        f"{runs[rate, protected, tolerance]['seconds']:6.1f} s"
    )

# ## Comparison with the closed form
#
# The closed-form switching times, the end state of the unprotected string and the relaxation of a
# bypassed cell, all from the formulas above. The affine open-circuit curve keeps the cell voltage
# proportional to its charge, so the short drains cell 1 less in the second half of the discharge
# than a cell with a voltage plateau would: its shunt fires about ten per cent later than the quoted
# 4400 s, and the unprotected cell ends less deep in reversal. The healthy cell carries only the
# source current and meets its quoted time whatever the shape of the curve.

lag = {
    rate: rate * one_c * short_resistance / (full_voltage - empty_voltage)
    for rate in rates
}
decay = capacity * (short_resistance + resistance) / (full_voltage - empty_voltage)
relax = resistance * capacity / (full_voltage - empty_voltage)
start = {rate: 1.0 - rate * one_c * delay / capacity for rate in rates}
exact = {
    **{
        (rate, 1): delay
        + decay * np.log((start[rate] + lag[rate]) / (threshold + lag[rate]))
        for rate in rates
    },
    **{(rate, 2): (1.0 - threshold) * capacity / (rate * one_c) for rate in rates},
}
unprotected = {
    rate: (
        (start[rate] + lag[rate]) * np.exp(-(end_times[rate, False] - delay) / decay)
        - lag[rate],
        1.0 - rate * one_c * end_times[rate, False] / capacity,
    )
    for rate in rates
}
relaxation = lambda elapsed: threshold * np.exp(-elapsed / relax)

print(
    "\nC-rate  shunt   measured      closed form   quoted    deviation from the closed form"
)
for rate in rates:
    for cell in (1, 2):
        measured = runs[rate, True, 1e-7]["fired"][cell - 1]
        print(
            f"{rate:5.1f}  {cell:5d}   {measured:9.2f} s   {exact[rate, cell]:9.2f} s   "
            f"{quoted[rate, cell]:6.0f} s   {measured / exact[rate, cell] - 1:+8.2e}"
        )
print("\nunprotected string at the end of the run")
for rate in rates:
    final = runs[rate, False, 1e-7]["charge"][-1]
    print(
        f"{rate:5.1f}C after {end_times[rate, False]:6.0f} s: cell 1 {final[0]:+.4f} (closed form "
        f"{unprotected[rate][0]:+.4f}), cell 2 {final[1]:+.4f} (closed form {unprotected[rate][1]:+.4f})"
    )
print("\nbypassed cells and charge balance")
for rate in rates:
    run = runs[rate, True, 1e-7]
    print(
        f"{rate:5.1f}C: terminal voltages at the end {run['voltage'][-1, 0]:.3e} V and "
        f"{run['voltage'][-1, 1]:.3e} V, closed form {-rate * one_c * closed_resistance:.3e} V; "
        f"relaxation time constant {relax:.2f} s"
    )
for (rate, protected, tolerance), run in runs.items():
    balance = np.abs(
        run["charge"][-1]
        - 1.0
        - np.trapezoid(run["current"], run["times"], axis=0) / capacity
    ).max()
    print(
        f"{rate:5.1f}C  {'with' if protected else 'without':7s} protection, tolerance "
        f"{tolerance:.0e}: largest |z - 1 - integral i dt / Q| = {balance:.2e}"
    )
print("\ntolerance  accepted steps   run time [s]   |t_1 - closed form| [s]")
for tolerance in tolerances:
    run = runs[0.5, True, tolerance]
    print(
        f"{tolerance:9.0e}  {run['steps']:14d}   {run['seconds']:12.1f}   "
        f"{abs(run['fired'][0] - exact[0.5, 1]):23.2e}"
    )

# ## Figure
#
# The 0.5C string without protection (solid) and with it (dashed): terminal voltages and states of
# charge. Then the bypass transient of cell 1 against the closed-form relaxation, the 2C string,
# the step count and switching error over the three tolerances, and the accepted step over the run,
# which collapses at every event and grows back afterwards.

plain, guarded = runs[0.5, False, 1e-7], runs[0.5, True, 1e-7]
fast, fast_guarded = runs[2.0, False, 1e-7], runs[2.0, True, 1e-7]
fired = guarded["fired"][0]
window = (guarded["times"] >= fired) & (guarded["times"] <= fired + 6 * relax)
elapsed = guarded["times"][window] - fired
colours = {"cell 1": 0, "cell 2": 1, "cell 1, shunts": 0, "cell 2, shunts": 1}
dashed = {"cell 1, shunts": "dashed", "cell 2, shunts": "dashed"}
fig = plots.figure(2, 3, size=(17, 10))
plots.line(
    y={
        "cell 1": (plain["times"], plain["voltage"][:, 0]),
        "cell 2": (plain["times"], plain["voltage"][:, 1]),
        "cell 1, shunts": (guarded["times"], guarded["voltage"][:, 0]),
        "cell 2, shunts": (guarded["times"], guarded["voltage"][:, 1]),
    },
    colors=colours,
    styles=dashed,
    xlimits=(0, 7000),
    ylimits=(-1, 5),
    xlabel="time [s]",
    ylabel="terminal voltage [V]",
    title="Cell voltages at 0.5C",
    legend="lower left",
    ax=fig[0],
)
plots.line(
    y={
        "cell 1": (plain["times"], plain["charge"][:, 0]),
        "cell 2": (plain["times"], plain["charge"][:, 1]),
        "cell 1, shunts": (guarded["times"], guarded["charge"][:, 0]),
        "cell 2, shunts": (guarded["times"], guarded["charge"][:, 1]),
    },
    colors=colours,
    styles=dashed,
    hlines={"shunt threshold": threshold},
    xlimits=(0, 7000),
    xlabel="time [s]",
    ylabel="state of charge",
    title="State of charge at 0.5C",
    legend="upper right",
    ax=fig[1],
)
plots.line(
    y={"state of charge": (elapsed, guarded["charge"][window, 0])},
    reference={"state of charge": (elapsed, relaxation(elapsed))},
    right={"discharge current": (elapsed, -guarded["current"][window, 0])},
    xlabel="time after the shunt of cell 1 fires [s]",
    ylabel="state of charge",
    right_label="discharge current [A]",
    title="Bypass transient against the closed form",
    legend="upper right",
    ax=fig[2],
)
plots.line(
    y={
        "cell 1": (fast["times"], fast["charge"][:, 0]),
        "cell 2": (fast["times"], fast["charge"][:, 1]),
        "cell 1, shunts": (fast_guarded["times"], fast_guarded["charge"][:, 0]),
        "cell 2, shunts": (fast_guarded["times"], fast_guarded["charge"][:, 1]),
    },
    colors=colours,
    styles=dashed,
    hlines={"shunt threshold": threshold},
    xlimits=(0, 2000),
    xlabel="time [s]",
    ylabel="state of charge",
    title="State of charge at 2C",
    legend="upper right",
    ax=fig[3],
)
plots.line(
    np.array(tolerances),
    {
        "accepted steps": [
            runs[0.5, True, tolerance]["steps"] for tolerance in tolerances
        ]
    },
    right={
        "switching error": [
            abs(runs[0.5, True, tolerance]["fired"][0] - exact[0.5, 1])
            for tolerance in tolerances
        ]
    },
    markers=True,
    scale="logx",
    xlabel="relative step tolerance",
    ylabel="accepted steps",
    right_label="|t_1 - closed form| [s]",
    title="Steps and switching error over the tolerance",
    legend="upper right",
    ax=fig[4],
)
plots.line(
    y={"accepted step": (guarded["times"][1:], np.diff(guarded["times"]))},
    vlines={"shunt 1": guarded["fired"][0], "shunt 2": guarded["fired"][1]},
    scale="logy",
    xlabel="time [s]",
    ylabel="step [s]",
    title="Adaptive step of the protected 0.5C run",
    legend="lower right",
    ax=fig[5],
)
plots.show()

# ## Going further
#
# Replace the near-short of the closed shunt by a balancing resistor of a few ohms: the bypassed
# cell then drains slowly and a second event on a rising state of charge can open the shunt again.
# More cells in series only add components to the same circuit declaration, and a cell whose
# open-circuit curve has a plateau and a knee would drive its short harder in the second half of the
# discharge, so its shunt would fire earlier than the affine cell used here.
