# AGENTS.md — Maintainer & AI Agent Guide for `vlang-science/vsim`

This file is the canonical operational contract for human maintainers and AI coding agents working
on `vlang-science/vsim`. Read it together with [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`ROADMAP.md`](ROADMAP.md), [`MAINTAINERS.md`](MAINTAINERS.md), and [`SECURITY.md`](SECURITY.md)
before modifying code.

---

## 1. Purpose and Ecosystem Boundary

`vsim` (`v.mod`: `v0.1.0`, `dependencies: ['vsl@v0.2.0-beta.6', 'vtl@v0.2.0-beta.6']`) is the
**Physics, Robotics, Control, and Reinforcement Learning Simulator** in Vlang Science.

- Reuse `vsl.la` (`Matrix[f64]`, `den_solve`, `matrix_matrix_mul`, `matrix_vector_mul`),
  `vsl.ode` (`solve_rk45`), and `vtl` (`Tensor[f64]`) instead of re-implementing linear algebra or
  tensor buffers.
- Keep `vsim` strictly simulation-only by default (`DeploymentMode.simulation_only`). Never bypass
  or weaken `SafetyInterlock` or the `-d vsim_allow_hardware_actuation` compile gate.

---

## 2. Repository and Module Map

| Path | Responsibility | Notes |
|---|---|---|
| `physics/` | Integrators, 2D/3D rigid bodies, `CartPole`, `DoublePendulum`, `Planar2LinkArm`, `DifferentialDriveRobot` | Reuses `vsl.la` & `vsl.ode` |
| `control/` | `PIDController`, `LQRController` (DARE via `vsl.la`), box-constrained `MPCController` | Verified CartPole & tracking tests |
| `rl/` | Gymnasium `Env` (`CartPoleEnv`, `PlanarArmReachEnv`), `BatchEnv` (`vtl.Tensor[f64]`), REINFORCE & Q-learning | Deterministic `PCG32RNG` seeds |
| `safety/` | `SafetyInterlock`, `SafetyLimits`, `ValidationCertificate`, paired hardware gate `_d_` / `_notd_` files | Simulation-only by default |
| `examples/` | Standalone runnable `main.v` programs + `examples/README.md` | Compiled & executed by `bin/test` |
| `benchmarks/` | Reproducible `-prod` `taskset -c 0` step-rate benchmarks vs Python/NumPy | Warm-up outside timing loops |
| `assets/` | Transparent SVG & PNG brand logos (`vsim-logo.{svg,png}`) | QA-verified on light & dark themes |
| `bin/`, `tools/`, `.github/` | Sequential runner (`bin/test`), `audit_public_docs.py`, Danger.js, templates, workflows | |
| `docs/` | Architecture guide (`docs/ARCHITECTURE.md`) and ADRs (`docs/adr/`) | |

Do **not** introduce new top-level directories or `*/v.mod` submodules without updating this map,
`docs/ARCHITECTURE.md`, and `knownTopLevelDirs` in `.github/danger/danger-core.mjs`.

---

## 3. Hard Safety Gate Rules (`safety/`)

- Default `SafetyInterlock` mode MUST remain `DeploymentMode.simulation_only`.
- `hardware_notd_vsim_allow_hardware_actuation.v` MUST unconditionally reject `HardwareSink`
  actuation, even if a valid `ValidationCertificate` is supplied.
- `hardware_d_vsim_allow_hardware_actuation.v` MUST STILL refuse actuation unless
  `mode == .hardware_hil_opt_in`, a checksummed and passing `ValidationCertificate` is verified,
  and all state/torque limits pass `check_simulation_step`.
- Every PR modifying `safety/` MUST retain negative safety tests verifying rejection.

---

## 4. Verification Commands (Workstation Safe)

Run all V commands sequentially, one package at a time, after confirming zero competing `v`
processes (`pgrep -a -x v || true`), wrapped in `flock` + `systemd-run`:

```bash
./vsim/bin/test
python3 vsim/tools/audit_public_docs.py --root vsim --summary
node --test vsim/.github/danger/dangerfile.test.mjs
python3 vsim/benchmarks/run_benchmarks.py
```
