# Changelog

All notable changes to `vlang-science/vsim` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2027-01-02

### Added
- `rl/arena_rollout.c.v`: Adopted V stdlib `vlib/arena` via `rl.RolloutScratch`
  (`step`, `temp_step`, `reset`, `used`, `capacity`, `owns`, `free`) for
  bounded-memory RL episode rollouts (#22).

### Chore
- Updated `vlang/setup-v` CI workflow pin to `b3b98e3` (#20).

## [0.2.0] - 2026-12-31

### Added
- `physics/` & `rl/`: Added zero-alloc `StepArena`, SoA integrators and systems
  (`physics/integrators.v`, `physics/systems.v`, `physics/fluid_soa.v`), SoA
  batched CartPole environment (`rl/soa_batch_env.v`), benchmarks
  (`benchmarks/soa_bench.v`), and unit tests (#15).

### Performance
- `rl/soa_batch_env.v`: Precomputed reciprocals to eliminate 12 divisions per
  RK4 env-step, removed the redundant second derivative evaluation in
  semi-implicit Euler, added a branchless finite-action fast check, and
  unrolled both RK4 and Euler loops 4-wide with `@[direct_array_access]` (#16).
- `rl/batch_env.v`: Backed `BatchEnv` with `SoABatchCartPole` while preserving
  public fields and deterministic reset/step semantics, reaching 13.09M
  steps/sec on 64 envs x 4000 RK4 steps (113.9x over the prior 114.9k
  steps/sec baseline) (#16).

## [0.1.1] - 2026-12-28

### Added
- Organization standards parity: transparent vector SVG/PNG logo (`assets/vsim-logo.svg`),
  Portal/Project #8/safety badges, `CITATION.cff`, `CODE_OF_CONDUCT.md`, `Makefile`,
  `docs/adr/`, `benchmarks/RESULTS.md`, linter configs, Dependabot, MegaLinter, and path-filtered
  `CI Gate` / `V Lint Gate` workflows.
- Formal safety interlock proofs using `x.verify`.

### Changed
- Upgraded toolchain to V `0.5.3` master (`d339825c96`), adopting `vlib/simd` and
  `sync.parallel_for`.
- Migrated repository tooling scripts to V (`.vsh`).
- Bumped `vsl` and `vtl` dependency pins to `v0.2.0-beta.7`.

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
