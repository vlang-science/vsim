# VSIM Architecture Guide

This document defines the module architecture, `vsl`/`vtl` integration boundaries, and hard
simulation-only safety gates of `vlang-science/vsim`.

---

## 1. Ecosystem Placement & Dependencies

`vsim` builds directly atop `vsl` (`vsl.la`, `vsl.ode`) and `vtl` (`vtl.Tensor[f64]`):

```text
          V Stdlib (math, rand.pcg32, crypto.sha256, x.json2, time)
                         |                        |
                         v                        v
                 vlang-science/vsl        vlang-science/vtl
                         |                        |
                         +-----------+------------+
                                     |
                                     v
                         vlang-science/vsim
         +---------------+-----------+-----------+---------------+
         |               |                       |               |
      physics/        control/                  rl/           safety/
```

---

## 2. Package Responsibilities

- `vsim.physics`: Rigid-body 2D/3D kinematics and dynamics (`RigidBody2D`, `RigidBody3D`,
  `Quaternion`), fixed-`dt` `rk4_step` and `semi_implicit_euler_step`, adaptive `integrate_ode_rk45`
  via `vsl.ode.solve_rk45`, and canonical dynamical systems (`CartPole`, `DoublePendulum`,
  `Planar2LinkArm`, `DifferentialDriveRobot`) with energy/momentum conservation diagnostics.
- `vsim.control`: `PIDController` (anti-windup & derivative filtering), `LQRController`
  (discrete-time Riccati solver via `vsl.la` dense matrix operations), and box-constrained linear
  `MPCController` (discrete adjoint gradients + Armijo projected gradient descent).
- `vsim.rl`: Gymnasium-compatible `Env` interface (`reset(seed)`, `step(action) -> StepResult`),
  `CartPoleEnv`, `PlanarArmReachEnv`, vectorized `BatchEnv` using `vtl.Tensor[f64]` storage, and
  deterministic-seed `ReinforceAgent` and `TabularQLearningAgent` baselines.
- `vsim.safety`: Hard simulation-only gate (`DeploymentMode.simulation_only`), `SafetyLimits`,
  SHA-256 `ValidationCertificate`, simulation envelope verifier `verify_cartpole_envelope`, and
  paired conditional compilation files `hardware_notd_vsim_allow_hardware_actuation.v` and
  `hardware_d_vsim_allow_hardware_actuation.v`.

---

## 3. Hard Simulation-Only Safety Gate

`SafetyInterlock` defaults to `DeploymentMode.simulation_only` and guards every `HardwareSink`:

1. Default builds compile `hardware_notd_vsim_allow_hardware_actuation.v`, which unconditionally
   refuses `actuate_hardware` and `request_hardware_mode`.
2. Opt-in builds (`-d vsim_allow_hardware_actuation`) compile
   `hardware_d_vsim_allow_hardware_actuation.v`, which still rejects actuation unless
   `mode == .hardware_hil_opt_in`, a valid passing `ValidationCertificate` checksum is verified,
   and `check_simulation_step` passes all position, velocity, torque, and finiteness checks.
