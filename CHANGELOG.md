# Changelog

All notable changes to `vlang-science/vsim` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Organization standards parity: transparent vector SVG/PNG logo (`assets/vsim-logo.svg`),
  Portal/Project #8/safety badges, `CITATION.cff`, `CODE_OF_CONDUCT.md`, `Makefile`,
  `docs/adr/`, `benchmarks/RESULTS.md`, linter configs, Dependabot, MegaLinter, and path-filtered
  `CI Gate` / `V Lint Gate` workflows.

## [0.1.0] - 2026-12-11

### Added
- `vsim.physics`: Rigid-body 2D/3D kinematics & dynamics (`CartPole`, `DoublePendulum`,
  `Planar2LinkArm`, `DifferentialDriveRobot`), RK4 & symplectic Euler integrators, and
  `vsl.ode.solve_rk45` bridge.
- `vsim.control`: Anti-windup `PIDController`, discrete `LQRController` via `vsl.la`, and
  box-constrained linear `MPCController`.
- `vsim.rl`: Gymnasium-style `Env` interface, vectorized `BatchEnv` (`vtl.Tensor[f64]`), and
  deterministic-seed `ReinforceAgent` & `TabularQLearningAgent`.
- `vsim.safety`: Hard `DeploymentMode.simulation_only` default, SHA-256 `ValidationCertificate`,
  and paired `_d_vsim_allow_hardware_actuation` / `_notd_vsim_allow_hardware_actuation` gate.
