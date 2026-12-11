# VSIM Examples

Runnable demonstrations of `vsim` physics, control, vectorized RL, and the hard
simulation-only safety gate.

| Example | Packages | Description |
|---|---|---|
| [`cartpole_lqr`](cartpole_lqr/main.v) | `physics`, `control`, `safety` | Discrete LQR stabilization, envelope certification, and negative hardware gate test |
| [`planar_arm_mpc`](planar_arm_mpc/main.v) | `physics`, `control` | 2-DOF manipulator box-constrained MPC with gravity compensation |
| [`cartpole_rl_batch`](cartpole_rl_batch/main.v) | `rl`, `vtl` | Deterministic REINFORCE training and `vtl.Tensor[f64]` vectorized `BatchEnv` rollout |
| [`double_pendulum_energy`](double_pendulum_energy/main.v) | `physics` | RK4 energy conservation diagnostics on a double pendulum |

Run any example from `~/.vmodules`:

```bash
v -no-parallel -cc gcc run ./vsim/examples/cartpole_lqr/main.v
```
