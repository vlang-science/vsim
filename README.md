<div align="center">
  <p>
    <img
      width="188"
      height="188"
      src="assets/vsim-logo.svg"
      alt="VSIM physics, robotics, control, and RL simulator logo"
    >
  </p>
  <h1>VSIM — V Physics, Robotics, Control & RL Simulator</h1>

[Vlang Science](https://github.com/vlang-science) |
[vlang.io](https://vlang.io) |
[Portal](https://vlang-science.github.io/vsim/) |
[Project #8](https://github.com/orgs/vlang-science/projects/8) |
[Architecture](./docs/ARCHITECTURE.md) |
[Roadmap](./ROADMAP.md) |
[Examples](./examples/) |
[Benchmarks](./benchmarks/) |
[Security](./SECURITY.md) |
[Contributing](./CONTRIBUTING.md)

[![VSIM CI][cibadge]][ciurl]
[![V Lint][lintbadge]][linturl]
[![Danger PR Policy][dangerbadge]][dangerurl]
[![Portal][portalbadge]][portalurl]
[![Project #8][projbadge]][projurl]
[![License: MIT][licensebadge]][licenseurl]
![Simulation-Only Default][safetybadge]
![VSL + VTL Backed][backedbadge]

</div>

High-speed physics, classical & optimal control, Gymnasium-style reinforcement learning, and
hardware-gated safety verification in V, built on [`vlang-science/vsl`](https://github.com/vlang-science/vsl)
(`vsl.la`, `vsl.ode`) and [`vlang-science/vtl`](https://github.com/vlang-science/vtl) (`vtl.Tensor[f64]`).

> **Maturity:** `v0.1.0` early verified vertical slice. Strictly simulation-only by default
> (`DeploymentMode.simulation_only`).

## Installation

```bash
v install https://github.com/vlang-science/vsim
```

`v.mod` (`v0.1.0`) declares `dependencies: ['vsl@v0.2.0-beta.6', 'vtl@v0.2.0-beta.6']`.

## Packages

- `vsim.physics` — Rigid-body 2D/3D kinematics & dynamics (`RigidBody2D`, `RigidBody3D`,
  `Quaternion`), fixed-`dt` RK4 and symplectic semi-implicit Euler integrators, adaptive
  `vsl.ode.solve_rk45` reference bridge, and benchmark systems (`CartPole`, `DoublePendulum`,
  `Planar2LinkArm`, `DifferentialDriveRobot`) with energy and momentum diagnostics.
- `vsim.control` — Bounded discrete `PIDController` with anti-windup, infinite-horizon
  discrete-time `LQRController` (DARE solver powered by `vsl.la` dense matrix algebra), and
  box-constrained finite-horizon linear `MPCController` via adjoint projected gradient descent.
- `vsim.rl` — Gymnasium-style `Env` interface (`reset(seed)`, `step(action) -> StepResult`),
  `CartPoleEnv`, `PlanarArmReachEnv`, vectorized `BatchEnv` backed by `vtl.Tensor[f64]`, and
  deterministic-seed `ReinforceAgent` & `TabularQLearningAgent` baselines.
- `vsim.safety` — **Hard simulation-only safety gate** (`DeploymentMode.simulation_only` by
  default), `SafetyLimits`, SHA-256 checksummed `ValidationCertificate` generation from simulation
  envelope tests, and `SafetyInterlock` blocking `HardwareSink` actuation.

## Safety Policy (Simulation-Only by Default)

**VSIM is strictly simulation-only by default (`DeploymentMode.simulation_only`).**

1. **Default Build Hard Lock:** Without `-d vsim_allow_hardware_actuation`, `SafetyInterlock`
   unconditionally refuses all `HardwareSink` actuation requests—even if a `ValidationCertificate`
   is supplied.
2. **Dual Opt-In + Certification Required:** Physical actuation is only permitted when **both**
   compiled explicitly with `-d vsim_allow_hardware_actuation` **and** switched via
   `request_hardware_mode(cert)` with a verified, non-tampered `ValidationCertificate` generated
   from simulation envelope tests (`verify_cartpole_envelope`), while continuously enforcing
   finite-value, position, velocity, and torque limits at every step.
3. **Never Auto-Deploy:** Unverified or failing controllers are never auto-deployed to real robot
   hardware. See [`SECURITY.md`](SECURITY.md).

## Quick Example

```v
import vsl.la
import vsim.control
import vsim.physics

fn main() {
	dt := 0.02
	mut cp := physics.CartPole{
		x:     0.2
		theta: 0.15
	}
	ad, bd := cp.linearize_upright_discrete(dt)!
	q := la.Matrix.deep2([
		[1.0, 0.0, 0.0, 0.0],
		[0.0, 0.1, 0.0, 0.0],
		[0.0, 0.0, 20.0, 0.0],
		[0.0, 0.0, 0.0, 2.0],
	])
	r := la.Matrix.deep2([[0.1]])
	lqr := control.solve_discrete_lqr(ad, bd, q, r, control.LQRConfig{})!
	for _ in 0 .. 200 {
		u := lqr.compute_action(cp.state(), [0.0, 0.0, 0.0, 0.0])!
		cp.step(u[0], dt, .rk4)!
	}
	println('theta=${cp.theta:.6f}')
}
```

## Benchmarks, Examples & Verification

- **4 Runnable Examples:** see [`examples/README.md`](examples/README.md).
- **Reproducible Single-Core Benchmarks (`taskset -c 0`, `-prod -O3 -fno-lto`):**
  - `CartPole RK4` (single env): **`1,386,411 steps/s`** (**`17.09x`** faster than NumPy `2.5.5`
    `81,130 steps/s`).
  - Full methodology & results: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

```bash
./bin/test
python3 tools/audit_public_docs.py --summary
node --test .github/danger/dangerfile.test.mjs
python3 benchmarks/run_benchmarks.py
```

## License

MIT — see [`LICENSE`](LICENSE).

[cibadge]: https://github.com/vlang-science/vsim/actions/workflows/ci.yml/badge.svg
[ciurl]: https://github.com/vlang-science/vsim/actions/workflows/ci.yml
[lintbadge]: https://github.com/vlang-science/vsim/actions/workflows/v-lint.yml/badge.svg
[linturl]: https://github.com/vlang-science/vsim/actions/workflows/v-lint.yml
[dangerbadge]: https://github.com/vlang-science/vsim/actions/workflows/danger.yml/badge.svg
[dangerurl]: https://github.com/vlang-science/vsim/actions/workflows/danger.yml
[portalbadge]: https://img.shields.io/badge/Portal-VSIM-F59E0B.svg
[portalurl]: https://vlang-science.github.io/vsim/
[projbadge]: https://img.shields.io/badge/Roadmap-Project%20%238-A78BFA.svg
[projurl]: https://github.com/orgs/vlang-science/projects/8
[licensebadge]: https://img.shields.io/badge/License-MIT-blue.svg
[licenseurl]: LICENSE
[safetybadge]: https://img.shields.io/badge/Safety-Simulation%20Only%20Default-10B981.svg
[backedbadge]: https://img.shields.io/badge/Backed%20by-VSL%20%2B%20VTL-027d9c.svg
