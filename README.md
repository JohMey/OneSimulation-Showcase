# OneSimulation

> **Development status: OneSimulation 0.2 (alpha).** Version 1.0 has not been released. Runtime and MCP starter downloads are temporarily unavailable.

**API-first · AI-first · fully flexible**

Every part of OneSimulation is a Python API: geometry, mesh, physics, numerics and results. The included MCP server opens the same studies to Codex and Claude Code, so your assistant builds, runs and reads simulations on your machine. Nothing is fixed: 16 physics modules, finite elements, finite volumes, finite differences and discontinuous Galerkin, implicit and explicit time integrators, direct and Krylov solvers, multiphysics couplings and equations of your own.

<p>
<a href="https://onesimulation.onrender.com/blog/halbach_rotor_field/"><img src="https://onesimulation.onrender.com/assets/hero-3d/halbach_rotor_field.webp" width="24%" alt="Static field of a Halbach rotor, computed with OneSimulation"></a>
<a href="https://onesimulation.onrender.com/blog/turbine_stator_blade_thermal_stress/"><img src="https://onesimulation.onrender.com/assets/hero-3d/turbine_stator_blade_thermal_stress.webp" width="24%" alt="Thermal stress in a cooled turbine stator blade, computed with OneSimulation"></a>
<a href="https://onesimulation.onrender.com/blog/tesla_valve_diodicity/"><img src="https://onesimulation.onrender.com/assets/hero-3d/tesla_valve_diodicity.webp" width="24%" alt="Flow through a Tesla valve, computed with OneSimulation"></a>
<a href="https://onesimulation.onrender.com/blog/double_slit_diffraction/"><img src="https://onesimulation.onrender.com/assets/hero-3d/double_slit_diffraction.webp" width="24%" alt="Double-slit diffraction of sound, computed with OneSimulation"></a>
</p>

| | |
| --- | --- |
| **[Website](https://onesimulation.onrender.com/)** | What OneSimulation does: 377 worked examples with reference checks, [one model through every method](https://onesimulation.onrender.com/tutorials/sod-shock-tube/), tutorials and courses. |
| **[Documentation](https://johmey.github.io/OneSimulation-Showcase/)** | How to use it: [quickstart](https://johmey.github.io/OneSimulation-Showcase/quickstart.html), MCP setup for Codex and Claude Code, guide, [API reference](https://johmey.github.io/OneSimulation-Showcase/reference/a-physics-api-reference/index.html), [licence and terms](https://johmey.github.io/OneSimulation-Showcase/plans.html). |

OneSimulation 0.2 runs on macOS (Apple Silicon), Ubuntu 22.04 (x86-64) and Windows x64 with CPython 3.13, delivered as package build
0.2.1a8. OneSimulation is a closed binary package. Its results are numerically verified
against references; they are not experimentally validated.

## MCP integration

The MCP integration is under development. The MCP starter and runtime are temporarily unavailable for download. The starter previously published as version 1.0.0 was a separate starter version, not OneSimulation 1.0.

## Showcase materials

- [Sod shock tube, 6,400-point WENO5 + RK4 preview and script](https://github.com/JohMey/OneSimulation-Showcase/releases/tag/sod-weno5-2026-11-10)
- [Vertical shear instability, 512 × 512 cells over 15 orbits](https://github.com/JohMey/OneSimulation-Showcase/releases/tag/vsi-512-2026-11-11)
- [Original field figures up to 6,400 × 4,440 pixels with numerical checks](https://github.com/JohMey/OneSimulation-Showcase/releases/tag/field-details-2026-11-11)

Questions: [contact form](https://onesimulation-contact.yummy-bee-0467.chatgpt.site/).
