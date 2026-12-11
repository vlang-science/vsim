# VSIM Roadmap

> **How to contribute:** pick a scoped item below or open a feature request before writing code or
> opening a PR. Every PR must link an issue (`Closes #n`, `Fixes #n`, `Resolves #n`, `Refs #n`,
> or `Part of #n`) outside HTML comments in the PR description. See [`AGENTS.md`](AGENTS.md) and
> [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

`vsim` (`v.mod`: `v0.1.0`, `dependencies: ['vsl@v0.2.0-beta.7', 'vtl@v0.2.0-beta.7']`) is the
Vlang Science physics, robotics, control, and RL simulation library.

---

## v0.1.0 — Vertical Slice & Hard Safety Gate (Current)

- **`vsim.physics`:** 2D/3D rigid bodies (`RigidBody2D`, `RigidBody3D`, `Quaternion`), RK4 &
  semi-implicit Euler integrators, `vsl.ode.solve_rk45` verification bridge, `CartPole`,
  `DoublePendulum`, `Planar2LinkArm`, and `DifferentialDriveRobot`.
- **`vsim.control`:** Bounded `PIDController` with anti-windup, `LQRController` (DARE via `vsl.la`),
  and box-constrained `MPCController`.
- **`vsim.rl`:** Gymnasium-style `Env` (`CartPoleEnv`, `PlanarArmReachEnv`), vectorized `BatchEnv`
  backed by `vtl.Tensor[f64]`, and deterministic `ReinforceAgent` & `TabularQLearningAgent`.
- **`vsim.safety`:** Default `DeploymentMode.simulation_only`, SHA-256 `ValidationCertificate`
  envelope verification, and compile-time + runtime `SafetyInterlock` with negative tests.
- **`examples/` & `benchmarks/`:** 4 runnable examples and `-prod` `taskset -c 0` step-rate
  benchmarks vs Python/NumPy.

---

## Planned Future Milestones

- **v0.2.0 — Contact & Multi-Body Constraints (`physics/`):**
  - Impulse-based 2D/3D rigid-body contact resolution, Coulomb friction cones, and URDF kinematic
    chain loader.
- **v0.3.0 — Nonlinear Trajectory Optimization & PPO (`control/`, `rl/`):**
  - iLQR / DDP trajectory optimization and VTL autograd-backed Actor-Critic / PPO control.
