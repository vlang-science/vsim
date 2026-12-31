module rl

import math
import rand.pcg32
import vtl
import vsim.physics

// SoABatchCartPole is a Structure-of-Arrays (SoA) vectorized CartPole batch
// environment. State coordinates live in contiguous `[]f64` columns and all
// output buffers are pre-allocated once, eliminating per-step heap allocations
// and AoS pointer chasing.
pub struct SoABatchCartPole {
pub:
	num_envs int
	obs_dim  int = 4
	act_dim  int = 1
	cfg      CartPoleConfig
	mc       f64 = 1.0
	mp       f64 = 0.1
	length   f64 = 0.5
	gravity  f64 = 9.81
pub mut:
	x            []f64
	x_dot        []f64
	theta        []f64
	theta_dot    []f64
	t            []f64
	steps        []int
	reset_counts []u64
	rngs         []pcg32.PCG32RNG
	observations &vtl.Tensor[f64]
	rewards      &vtl.Tensor[f64]
	terminated   []bool
	truncated    []bool
	actions_buf  []f64
	base_seed    u64
}

// new_soa_batch_cartpole creates a zero-allocation-stepping SoA batch of
// `num_envs` CartPole environments backed by `vtl.Tensor[f64]` outputs.
pub fn new_soa_batch_cartpole(num_envs int, cfg CartPoleConfig) !SoABatchCartPole {
	if num_envs <= 0 {
		return error('rl: SoABatchCartPole num_envs must be positive')
	}
	if !math.is_finite(cfg.dt) || cfg.dt <= 0.0 || cfg.max_episode_steps <= 0 {
		return error('rl: invalid CartPoleConfig dt or max_episode_steps')
	}
	if cfg.force_mag <= 0.0 || cfg.x_threshold <= 0.0 || cfg.theta_threshold <= 0.0 {
		return error('rl: CartPoleConfig thresholds and force_mag must be positive')
	}
	mut rngs := []pcg32.PCG32RNG{len: num_envs}
	for i in 0 .. num_envs {
		rngs[i] = seed_pcg32(0)
	}
	return SoABatchCartPole{
		num_envs:     num_envs
		obs_dim:      4
		act_dim:      1
		cfg:          cfg
		x:            []f64{len: num_envs}
		x_dot:        []f64{len: num_envs}
		theta:        []f64{len: num_envs}
		theta_dot:    []f64{len: num_envs}
		t:            []f64{len: num_envs}
		steps:        []int{len: num_envs}
		reset_counts: []u64{len: num_envs}
		rngs:         rngs
		observations: vtl.zeros[f64]([num_envs, 4])
		rewards:      vtl.zeros[f64]([num_envs])
		terminated:   []bool{len: num_envs}
		truncated:    []bool{len: num_envs}
		actions_buf:  []f64{len: num_envs}
	}
}

@[inline]
fn (mut b SoABatchCartPole) reset_env(i int, seed u64) {
	mut rng := seed_pcg32(seed)
	x0 := uniform_range(mut rng, -0.05, 0.05)
	v0 := uniform_range(mut rng, -0.05, 0.05)
	th0 := uniform_range(mut rng, -0.05, 0.05)
	w0 := uniform_range(mut rng, -0.05, 0.05)
	b.rngs[i] = rng
	b.x[i] = x0
	b.x_dot[i] = v0
	b.theta[i] = th0
	b.theta_dot[i] = w0
	b.t[i] = 0.0
	b.steps[i] = 0
	obs_base := i * 4
	b.observations.data.data[obs_base] = x0
	b.observations.data.data[obs_base + 1] = v0
	b.observations.data.data[obs_base + 2] = th0
	b.observations.data.data[obs_base + 3] = w0
}

// reset_all deterministically resets every environment in the SoA batch and
// returns `[num_envs, 4]` observations.
@[direct_array_access]
pub fn (mut b SoABatchCartPole) reset_all(base_seed u64) !&vtl.Tensor[f64] {
	b.base_seed = base_seed
	for i in 0 .. b.num_envs {
		b.reset_counts[i] = 0
		seed_i := base_seed + u64(i) * u64(1000003)
		b.reset_env(i, seed_i)
		b.rewards.data.data[i] = 0.0
		b.terminated[i] = false
		b.truncated[i] = false
	}
	return b.observations
}

@[inline]
fn soa_cartpole_accel(inv_mt f64, mp_len f64, mp_inv_mt f64, len f64, g f64, force f64, th f64, w f64) (f64, f64) {
	sin_t := math.sin(th)
	cos_t := math.cos(th)
	temp := (force + mp_len * w * w * sin_t) * inv_mt
	denom := len * (1.0 - mp_inv_mt * cos_t * cos_t)
	theta_dd := (g * sin_t - cos_t * temp) / denom
	x_dd := temp - (mp_len * theta_dd * cos_t) * inv_mt
	return x_dd, theta_dd
}

@[direct_array_access; inline]
fn (mut b SoABatchCartPole) step_env_rk4(i int, act f64, dt f64, half_dt f64, h6 f64, inv_mt f64, mp_len f64, mp_inv_mt f64, len f64, g f64, force_mag f64, x_thresh f64, th_thresh f64, max_steps int, continuous bool) {
	force := if continuous {
		math.max(-1.0, math.min(1.0, act)) * force_mag
	} else if act >= 0.5 {
		force_mag
	} else {
		-force_mag
	}
	x0 := b.x[i]
	v0 := b.x_dot[i]
	th0 := b.theta[i]
	w0 := b.theta_dot[i]

	k1v, k1w := soa_cartpole_accel(inv_mt, mp_len, mp_inv_mt, len, g, force, th0, w0)
	v2 := v0 + half_dt * k1v
	k2v, k2w := soa_cartpole_accel(inv_mt, mp_len, mp_inv_mt, len, g, force, th0 + half_dt * w0,
		w0 + half_dt * k1w)
	v3 := v0 + half_dt * k2v
	th3 := th0 + half_dt * (w0 + half_dt * k1w)
	w3 := w0 + half_dt * k2w
	k3v, k3w := soa_cartpole_accel(inv_mt, mp_len, mp_inv_mt, len, g, force, th3, w3)
	v4 := v0 + dt * k3v
	th4 := th0 + dt * w3
	w4 := w0 + dt * k3w
	k4v, k4w := soa_cartpole_accel(inv_mt, mp_len, mp_inv_mt, len, g, force, th4, w4)

	nx := x0 + h6 * (v0 + 2.0 * v2 + 2.0 * v3 + v4)
	nv := v0 + h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
	nth := th0 + h6 * (w0 + 2.0 * (w0 + half_dt * k1w) + 2.0 * w3 + w4)
	nw := w0 + h6 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)

	next_step := b.steps[i] + 1
	b.steps[i] = next_step
	b.t[i] += dt
	term := math.abs(nx) > x_thresh || math.abs(nth) > th_thresh
	trunc := !term && next_step >= max_steps
	b.terminated[i] = term
	b.truncated[i] = trunc
	b.rewards.data.data[i] = if term { 0.0 } else { 1.0 }

	if term || trunc {
		b.reset_counts[i]++
		next_seed := b.base_seed + u64(i) * u64(1000003) + b.reset_counts[i] * u64(7919)
		b.reset_env(i, next_seed)
		return
	}
	b.x[i] = nx
	b.x_dot[i] = nv
	b.theta[i] = nth
	b.theta_dot[i] = nw
	obs_base := i * 4
	b.observations.data.data[obs_base] = nx
	b.observations.data.data[obs_base + 1] = nv
	b.observations.data.data[obs_base + 2] = nth
	b.observations.data.data[obs_base + 3] = nw
}

@[direct_array_access; inline]
fn (mut b SoABatchCartPole) step_env_euler(i int, act f64, dt f64, inv_mt f64, mp_len f64, mp_inv_mt f64, len f64, g f64, force_mag f64, x_thresh f64, th_thresh f64, max_steps int, continuous bool) {
	force := if continuous {
		math.max(-1.0, math.min(1.0, act)) * force_mag
	} else if act >= 0.5 {
		force_mag
	} else {
		-force_mag
	}
	x0 := b.x[i]
	v0 := b.x_dot[i]
	th0 := b.theta[i]
	w0 := b.theta_dot[i]

	x_dd, th_dd := soa_cartpole_accel(inv_mt, mp_len, mp_inv_mt, len, g, force, th0, w0)
	nv := v0 + dt * x_dd
	nw := w0 + dt * th_dd
	nx := x0 + dt * nv
	nth := th0 + dt * nw

	next_step := b.steps[i] + 1
	b.steps[i] = next_step
	b.t[i] += dt
	term := math.abs(nx) > x_thresh || math.abs(nth) > th_thresh
	trunc := !term && next_step >= max_steps
	b.terminated[i] = term
	b.truncated[i] = trunc
	b.rewards.data.data[i] = if term { 0.0 } else { 1.0 }

	if term || trunc {
		b.reset_counts[i]++
		next_seed := b.base_seed + u64(i) * u64(1000003) + b.reset_counts[i] * u64(7919)
		b.reset_env(i, next_seed)
		return
	}
	b.x[i] = nx
	b.x_dot[i] = nv
	b.theta[i] = nth
	b.theta_dot[i] = nw
	obs_base := i * 4
	b.observations.data.data[obs_base] = nx
	b.observations.data.data[obs_base + 1] = nv
	b.observations.data.data[obs_base + 2] = nth
	b.observations.data.data[obs_base + 3] = nw
}

// step_soa advances every environment in-place from a flat `actions` slice of
// length `num_envs` using a 4-wide unrolled SoA kernel with zero heap allocations.
@[direct_array_access]
pub fn (mut b SoABatchCartPole) step_soa(actions []f64) !BatchStepResult {
	if actions.len != b.num_envs {
		return error('rl: SoABatchCartPole actions length ${actions.len} does not match num_envs ${b.num_envs}')
	}
	n := b.num_envs
	// Fast finite validation with zero branches on valid inputs.
	mut act_sum := 0.0
	for i in 0 .. n {
		act_sum += actions[i]
	}
	if !math.is_finite(act_sum) {
		for a in actions {
			if !math.is_finite(a) {
				return error('rl: SoABatchCartPole expects finite actions')
			}
		}
	}
	dt := b.cfg.dt
	half_dt := 0.5 * dt
	h6 := dt / 6.0
	force_mag := b.cfg.force_mag
	x_thresh := b.cfg.x_threshold
	th_thresh := b.cfg.theta_threshold
	max_steps := b.cfg.max_episode_steps
	continuous := b.cfg.continuous_action
	use_rk4 := b.cfg.integrator == physics.IntegratorKind.rk4
	inv_mt := 1.0 / (b.mc + b.mp)
	mp_len := b.mp * b.length
	mp_inv_mt := b.mp * inv_mt
	len := b.length
	g := b.gravity

	if use_rk4 {
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			b.step_env_rk4(i, actions[i], dt, half_dt, h6, inv_mt, mp_len, mp_inv_mt,
				len, g, force_mag, x_thresh, th_thresh, max_steps, continuous)
			b.step_env_rk4(i + 1, actions[i + 1], dt, half_dt, h6, inv_mt, mp_len, mp_inv_mt,
				len, g, force_mag, x_thresh, th_thresh, max_steps, continuous)
			b.step_env_rk4(i + 2, actions[i + 2], dt, half_dt, h6, inv_mt, mp_len, mp_inv_mt,
				len, g, force_mag, x_thresh, th_thresh, max_steps, continuous)
			b.step_env_rk4(i + 3, actions[i + 3], dt, half_dt, h6, inv_mt, mp_len, mp_inv_mt,
				len, g, force_mag, x_thresh, th_thresh, max_steps, continuous)
		}
		for ; i < n; i++ {
			b.step_env_rk4(i, actions[i], dt, half_dt, h6, inv_mt, mp_len, mp_inv_mt,
				len, g, force_mag, x_thresh, th_thresh, max_steps, continuous)
		}
	} else {
		mut i := 0
		for ; i + 4 <= n; i += 4 {
			b.step_env_euler(i, actions[i], dt, inv_mt, mp_len, mp_inv_mt, len, g, force_mag,
				x_thresh, th_thresh, max_steps, continuous)
			b.step_env_euler(i + 1, actions[i + 1], dt, inv_mt, mp_len, mp_inv_mt, len,
				g, force_mag, x_thresh, th_thresh, max_steps, continuous)
			b.step_env_euler(i + 2, actions[i + 2], dt, inv_mt, mp_len, mp_inv_mt, len,
				g, force_mag, x_thresh, th_thresh, max_steps, continuous)
			b.step_env_euler(i + 3, actions[i + 3], dt, inv_mt, mp_len, mp_inv_mt, len,
				g, force_mag, x_thresh, th_thresh, max_steps, continuous)
		}
		for ; i < n; i++ {
			b.step_env_euler(i, actions[i], dt, inv_mt, mp_len, mp_inv_mt, len, g, force_mag,
				x_thresh, th_thresh, max_steps, continuous)
		}
	}

	return BatchStepResult{
		observations: b.observations
		rewards:      b.rewards
		terminated:   b.terminated
		truncated:    b.truncated
	}
}

// step_batch advances every environment using `actions` (`[num_envs]` or
// `[num_envs, 1]`), matching `BatchEnv.step_batch` with zero per-step heap
// allocations.
pub fn (mut b SoABatchCartPole) step_batch(actions &vtl.Tensor[f64]) !BatchStepResult {
	valid_1d := actions.rank() == 1 && actions.shape[0] == b.num_envs
	valid_2d := actions.rank() == 2 && actions.shape[0] == b.num_envs && actions.shape[1] == b.act_dim
	if !valid_1d && !valid_2d {
		return error('rl: SoABatchCartPole actions tensor shape ${actions.shape} must match [${b.num_envs}] or [${b.num_envs}, ${b.act_dim}]')
	}
	if actions.is_row_major_contiguous() && actions.data.data.len >= b.num_envs {
		return b.step_soa(actions.data.data[..b.num_envs])
	}
	for i in 0 .. b.num_envs {
		b.actions_buf[i] = if valid_1d { actions.get([i]) } else { actions.get([i, 0]) }
	}
	return b.step_soa(b.actions_buf)
}
