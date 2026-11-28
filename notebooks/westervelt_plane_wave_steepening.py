"""OneSimulation example: nonlinear steepening of a plane sound wave in water, the 1D Westervelt equation.
Requires the installed, activated OneSimulation runtime.

A sinusoidal pressure wave of 5 MPa and 100 kHz travels through water. Its crests move faster than its
troughs, so the wave steepens and develops harmonics until a shock forms at the distance of about 10 cm.
The wave is computed in two ways: as a transient finite-element solution of the lossless Westervelt
equation in one dimension, and with a spectral plane-wave model in the distance. Both are compared with the
exact solution before the shock, the characteristic form of the equation and the Fubini harmonics.
"""

# # Nonlinear steepening of a plane wave: the 1D Westervelt equation
#
# Sound of finite amplitude does not keep its shape. The speed of a pressure disturbance is $c_0$ plus a term
# proportional to the local particle velocity and to the nonlinearity coefficient $\beta$ of the fluid ($\beta=1+B/2A$;
# 10 for water at this temperature in the model), so the crests of a wave overtake its troughs. The waveform
# steepens, and as it does the energy of the fundamental passes to its harmonics. In one dimension and without
# losses the pressure obeys the Westervelt equation
#
# $$\frac{1}{\rho_0}\frac{\partial^2p}{\partial x^2}=\frac{\partial^2}{\partial t^2}\Big(\kappa\,p+\beta\kappa^2\,p^2\Big),\qquad \kappa=\frac1{\rho_0c_0^2},$$
#
# which OneSimulation solves in the form of two first-order fields, the pressure $p$ and the compression rate
# $\partial_t(\kappa p+\beta\kappa^2p^2)$, with quadratic elements and the fourth-order Runge-Kutta method.
# Water: $\rho_0=999.6$ kg/m³, $c_0=1481.44$ m/s, $\beta=10$; source of 5 MPa at 100 kHz. The
# parameter $\varepsilon=\beta\kappa p_0=0.0228$ sets the shock distance $\bar x=1/(\varepsilon k)=10.3$ cm, with
# $k=\omega/c_0$ the wavenumber, and the scaled distance $\sigma=x/\bar x$ measures the progress: the wave is
# smooth for $\sigma<1$.
#
# | boundary | condition |
# |---|---|
# | $x=0$ (source) | normal acceleration of the exact incident wave |
# | $x=0.6\bar x$ (far end) | normal acceleration of the exact wave: the wave leaves without reflection |
#
# **Reference.** (i) The Fubini solution of the lossless Burgers form of the equation (D. T. Blackstock, *J. Acoust. Soc. Am.* 36, 534, 1964):
# for a sinusoidal source of amplitude $p_0$ the waveform before the shock is
#
# $$\frac{p}{p_0}=\sum_{n=1}^\infty\frac{2J_n(n\sigma)}{n\sigma}\,\sin n\phi,\qquad \phi=\omega\Big(t-\frac{x}{c_0}\Big),$$
#
# with Bessel functions $J_n$. (ii) The exact solution of the full lossless Westervelt equation before the shock,
# the right-going characteristic: pressure is carried unchanged along $\mathrm dx/\mathrm dt=c_0/\sqrt{1-2\varepsilon p/p_0}$, so the
# source phase $\varphi$ of a point $(x,t)$ solves $\varphi+kx\sqrt{1-2\varepsilon\sin\varphi}=\omega t$ and $p=p_0\sin\varphi$.

import numpy as np
from onesim.cad.d1 import Line
from onesim.meshing import StructuredLineMesher, TensorCollocationMesh
from onesim.numerics import Numerics
from onesim.numerics.discretization import FourierPlaneTransform
from onesim.numerics.fem import FiniteElement, Lagrange
from onesim.numerics.linear import SparseDirect
from onesim.numerics.time import ClassicalRungeKutta4, create_time_integrator
from onesim.physics.acoustics import (
    AcousticNormalAcceleration,
    ForwardUltrasound,
    ForwardUltrasoundMaterial,
    WesterveltAcoustics,
)
from onesim.simulation import Problem, Simulation
from onesim.simulation.initial_conditions import InitialValue
from onesim.visualization import plots, theme
from scipy.special import jv

theme.set()

density, speed, beta, amplitude, frequency = 999.6, 1481.44, 10.0, 5e6, 1e5
omega, period = 2 * np.pi * frequency, 1 / frequency
wavenumber, kappa = omega / speed, 1 / (density * speed**2)
epsilon = beta * kappa * amplitude
shock = 1 / (epsilon * wavenumber)
harmonics = np.arange(1, 101)
fubini = lambda sigma, phase: np.sin(phase[..., None] * harmonics) @ (
    2 * jv(harmonics, harmonics * sigma) / (harmonics * sigma)
)
print(
    f"epsilon = {epsilon:.5f}, shock distance {100 * shock:.2f} cm, wavelength {100 * speed / frequency:.2f} cm"
)

# ## Spectral model in the distance
#
# `ForwardUltrasound` represents the wave by its Fourier coefficients in time at one position and advances
# them in distance with the fourth-order Runge-Kutta method (the wave is right-going, so distance is the
# evolution variable). One period is sampled at 128 points; the model
# advances from the source to $\sigma=0.25$, $0.5$ and $0.75$ in 96 steps each, and the first six harmonics are compared with the Fubini
# amplitudes.

samples = np.arange(128) * period / 128
phase = omega * samples
spectral = ForwardUltrasound(
    mesh=TensorCollocationMesh(
        axes=(0.001 * np.arange(4),), coordinate_system="cartesian", periodic=(True,)
    ),
    spatial=FourierPlaneTransform(),
    time_integrator=create_time_integrator("classical_rk4"),
    time_samples=samples,
    reference_speed=speed,
)
water = ForwardUltrasoundMaterial(density=density, sound_speed=speed, nonlinearity=beta)
start = spectral.pressure_spectrum(np.tile(amplitude * np.sin(phase), (4, 1)))
sigmas = (0.25, 0.5, 0.75)
states = {
    sigma: spectral.advance(
        start, water, distance=sigma * shock, step=sigma * shock / 96
    )
    for sigma in sigmas
}
waveforms = {
    sigma: spectral.pressure(state)[0] / amplitude for sigma, state in states.items()
}
orders = np.arange(1, 7)
computed = {
    sigma: 2
    * spectral.pressure_coefficients(state, frequency_indices=orders)[0]
    / (len(samples) * amplitude)
    for sigma, state in states.items()
}
exact = {
    sigma: -1j * 2 * jv(orders, orders * sigma) / (orders * sigma) for sigma in sigmas
}

print(
    "spectral model, harmonics n = 1 ... 6 (amplitude / p0); exact Fubini value in brackets"
)
for sigma in sigmas:
    print(
        f"sigma = {sigma:4.2f}: "
        + "  ".join(
            f"{abs(computed[sigma][k]):.5f} ({abs(exact[sigma][k]):.5f})"
            for k in range(6)
        )
        + f"   waveform error {np.linalg.norm(waveforms[sigma] - fubini(sigma, phase)) / np.linalg.norm(fubini(sigma, phase)):.1e}"
    )

# ## Finite-element model of the Westervelt equation
#
# The domain is a line of length $0.6\bar x$. The exact solution of the characteristic form is the
# initial state and gives the acceleration at both ends. Meshes of 24, 48 and 96 quadratic elements; 240 Runge-Kutta
# steps per period; one period is computed. The waveforms at $\sigma=0.25$ and $0.5$ are compared with the
# characteristic solution and with the Fubini series.


def westervelt_wave(x, time):
    phase_range, retarded = wavenumber * x, omega * time - wavenumber * x
    source = retarded
    for _ in range(8):
        sine = np.sin(source)
        slowness = np.sqrt(1 - 2 * epsilon * sine)
        source = source - (
            source - retarded - 2 * phase_range * epsilon * sine / (1 + slowness)
        ) / (1 - phase_range * epsilon * np.cos(source) / slowness)
    slowness = np.sqrt(1 - 2 * epsilon * np.sin(source))
    rate = (
        omega
        * amplitude
        * np.cos(source)
        / (1 - phase_range * epsilon * np.cos(source) / slowness)
    )
    return (
        amplitude * np.sin(source),
        kappa * slowness**2 * rate,
        -slowness * rate / speed,
    )


line = Line(start=(0.0, 0.0, 0.0), end=(0.6 * shock, 0.0, 0.0))
model = WesterveltAcoustics(
    domain=line.line,
    inverse_density=1 / density,
    compressibility=kappa,
    nonlinear_compliance=beta * kappa**2,
)
problem = Problem(
    name="Westervelt plane wave",
    geometry=line,
    physics=(model,),
    boundary_conditions=tuple(
        AcousticNormalAcceleration(
            physics=model,
            boundary=line.boundaries[side],
            acceleration=lambda *, points, normal, time: -normal[:, 0]
            * westervelt_wave(points[:, 0], time)[2]
            / density,
        )
        for side in ("start", "end")
    ),
    initial_conditions=(
        InitialValue(model.pressure, lambda x, y, t=0: westervelt_wave(x, t)[0]),
        InitialValue(
            model.compression_rate, lambda x, y, t=0: westervelt_wave(x, t)[1]
        ),
    ),
)
numerics = Numerics(
    spatial=FiniteElement(element=Lagrange(order=2), quadrature_order=4),
    linear_solver=SparseDirect(),
    time_integrator=ClassicalRungeKutta4(),
)
runs = {
    cells: Simulation(
        problem=problem,
        mesh=StructuredLineMesher(cells=cells).generate(line),
        numerics=numerics,
    ).run(start_time=0.0, end_time=period, time_step=period / 240)
    for cells in (24, 48, 96)
}

# ## Comparison with the exact solutions
#
# The pressure at $\sigma=0.25$ and $0.5$ over one period, sampled at 80 instants, against the characteristic solution, and
# the amplitude of the first four harmonics of the finest solution against the Fubini series.

positions = np.array([0.25, 0.5]) * shock
points = np.column_stack((positions, np.zeros((2, 2))))
instants = np.arange(80) * period / 80
reference = westervelt_wave(positions, instants[:, None])[0]
finite = {}
for cells, result in runs.items():
    accepted = np.asarray(result.times)
    nearest = accepted[np.argmin(np.abs(accepted[None, :] - instants[:, None]), axis=1)]
    finite[cells] = np.array(
        [result.field(model.pressure).evaluate(points, time=t) for t in nearest]
    )
print("elements   pressure error (relative to the characteristic solution)")
for cells, values in finite.items():
    print(
        f"{cells:8d}   {np.linalg.norm(values - reference) / np.linalg.norm(reference):.2e}"
    )
retarded = omega * instants[:, None] - wavenumber * positions
series = np.column_stack(
    [fubini(sigma, retarded[:, k]) for k, sigma in enumerate((0.25, 0.5))]
)
print(
    f"finest mesh against the Fubini series: waveform error {np.linalg.norm(finite[96] / amplitude - series) / np.linalg.norm(series):.2e}"
)
harmonic_fe, harmonic_fubini = 2 * np.fft.rfft(finite[96] / amplitude, axis=0)[
    1:5
] / len(instants), 2 * np.fft.rfft(series, axis=0)[1:5] / len(instants)
print("harmonic n   FE sigma = 0.25   Fubini    FE sigma = 0.5    Fubini")
for k in range(4):
    print(
        f"{k + 1:9d}   {abs(harmonic_fe[k, 0]):13.5f}   {abs(harmonic_fubini[k, 0]):8.5f}   {abs(harmonic_fe[k, 1]):13.5f}   {abs(harmonic_fubini[k, 1]):8.5f}"
    )

# ## Figure
#
# The waveform over one period at the four scaled distances from the spectral model (lines) with the
# Fubini solution (markers): the crest leans forward and the front steepens. Middle: the amplitudes of the harmonics over the distance,
# markers for the Fubini series. Right: the finite-element pressure at $\sigma=0.5$ on the three meshes and the
# characteristic solution.

dense = np.linspace(0.02, 0.98, 24)
curve = np.array(
    [
        2 * jv(np.arange(1, 5), np.arange(1, 5) * s) / (np.arange(1, 5) * s)
        for s in dense
    ]
)
fig = plots.figure(1, 3, size=(20, 5.5))
plots.line(
    phase / (2 * np.pi),
    {f"sigma = {sigma}": waveforms[sigma] for sigma in sigmas},
    points={
        f"Fubini, sigma = {sigma}": (
            phase[::4] / (2 * np.pi),
            fubini(sigma, phase[::4]),
        )
        for sigma in sigmas
    },
    xlabel="phase / 2 pi",
    ylabel="p / p0",
    title="Waveform at three distances",
    legend="upper right",
    ax=fig[0],
)
plots.line(
    dense,
    {f"harmonic {n + 1}": curve[:, n] for n in range(4)},
    points={
        f"spectral model, harmonic {n + 1}": (
            list(sigmas),
            [abs(computed[s][n]) for s in sigmas],
        )
        for n in range(4)
    },
    xlabel="distance / shock distance",
    ylabel="amplitude / p0",
    title="Growth of the harmonics",
    legend="center right",
    ax=fig[1],
)
plots.line(
    instants / period,
    {f"{cells} elements": finite[cells][:, 1] / amplitude for cells in finite},
    points={
        "characteristic solution": (
            instants[::3] / period,
            reference[::3, 1] / amplitude,
        )
    },
    xlabel="t / T",
    ylabel="p / p0",
    title="Finite-element pressure at sigma = 0.5",
    legend="lower left",
    ax=fig[2],
)
plots.show()

# ## Going further
#
# Move the far end of the line beyond $\sigma=1$: the solution of the lossless equation then
# develops a shock, which the quadratic elements resolve only with a much finer mesh or with a loss term. The
# spectral model passes the shock distance with a growing Gibbs oscillation; adding the absorption of the water
# gives the sawtooth wave of the classical Fay solution.
