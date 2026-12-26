module rl

import sync
import vtl

const batch_parallel_threshold = 16

// BatchStepResult holds vectorized observations, rewards, and episode flags backed by `vtl.Tensor[f64]`.
pub struct BatchStepResult {
pub:
	observations &vtl.Tensor[f64]
	rewards      &vtl.Tensor[f64]
	terminated   []bool
	truncated    []bool
}

// BatchEnv manages `num_envs` independent `CartPoleEnv` instances with `vtl.Tensor[f64]` buffers
// and deterministic auto-reset on episode termination/truncation.
pub struct BatchEnv {
pub:
	num_envs int
	obs_dim  int = 4
	act_dim  int = 1
pub mut:
	envs         []CartPoleEnv
	observations &vtl.Tensor[f64]
	rewards      &vtl.Tensor[f64]
	reset_counts []u64
	base_seed    u64
}

// new_batch_cartpole creates a vectorized batch of `num_envs` CartPole environments backed by `vtl.Tensor[f64]`.
pub fn new_batch_cartpole(num_envs int, cfg CartPoleConfig) !BatchEnv {
	if num_envs <= 0 {
		return error('rl: BatchEnv num_envs must be positive')
	}
	mut envs := []CartPoleEnv{cap: num_envs}
	for _ in 0 .. num_envs {
		envs << new_cartpole_env(cfg)!
	}
	return BatchEnv{
		num_envs:     num_envs
		obs_dim:      4
		act_dim:      1
		envs:         envs
		observations: vtl.zeros[f64]([num_envs, 4])
		rewards:      vtl.zeros[f64]([num_envs])
		reset_counts: []u64{len: num_envs}
	}
}

// reset_all deterministically resets every environment in the batch and returns `[num_envs, 4]` observations.
pub fn (mut b BatchEnv) reset_all(base_seed u64) !&vtl.Tensor[f64] {
	b.base_seed = base_seed
	for i in 0 .. b.num_envs {
		b.reset_counts[i] = 0
		seed_i := base_seed + u64(i) * u64(1000003)
		obs := b.envs[i].reset(seed_i)!
		for j in 0 .. b.obs_dim {
			b.observations.set([i, j], obs[j])
		}
		b.rewards.set([i], 0.0)
	}
	return b.observations
}

// step_batch advances every environment using `actions` (`[num_envs]` or `[num_envs, 1]`),
// auto-resetting finished environments with deterministic derived seeds.
pub fn (mut b BatchEnv) step_batch(actions &vtl.Tensor[f64]) !BatchStepResult {
	valid_1d := actions.rank() == 1 && actions.shape[0] == b.num_envs
	valid_2d := actions.rank() == 2 && actions.shape[0] == b.num_envs && actions.shape[1] == b.act_dim
	if !valid_1d && !valid_2d {
		return error('rl: BatchEnv actions tensor shape ${actions.shape} must match [${b.num_envs}] or [${b.num_envs}, ${b.act_dim}]')
	}

	mut terminated := []bool{len: b.num_envs}
	mut truncated := []bool{len: b.num_envs}

	if b.num_envs >= batch_parallel_threshold {
		mut act_vals := []f64{len: b.num_envs}
		for i in 0 .. b.num_envs {
			act_vals[i] = if valid_1d { actions.get([i]) } else { actions.get([i, 0]) }
		}
		mut rewards_out := []f64{len: b.num_envs}
		mut obs_out := [][]f64{len: b.num_envs}
		mut err_msgs := []string{len: b.num_envs}
		mut envs_ref := &b.envs
		mut counts_ref := &b.reset_counts
		mut term_ref := &terminated
		mut trunc_ref := &truncated
		mut rew_ref := &rewards_out
		mut obs_ref := &obs_out
		mut err_ref := &err_msgs
		base_seed := b.base_seed

		sync.parallel_for(0, b.num_envs, fn [act_vals, base_seed, mut envs_ref, mut counts_ref, mut term_ref, mut trunc_ref, mut rew_ref, mut obs_ref, mut err_ref] (i int) {
			res := unsafe { envs_ref[i].step([act_vals[i]]) } or {
				unsafe {
					err_ref[i] = err.msg()
				}
				return
			}
			unsafe {
				rew_ref[i] = res.reward
				term_ref[i] = res.terminated
				trunc_ref[i] = res.truncated
			}
			if res.terminated || res.truncated {
				unsafe {
					counts_ref[i]++
					next_seed := base_seed + u64(i) * u64(1000003) + counts_ref[i] * u64(7919)
					obs_reset := envs_ref[i].reset(next_seed) or {
						err_ref[i] = err.msg()
						return
					}
					obs_ref[i] = obs_reset
				}
			} else {
				unsafe {
					obs_ref[i] = res.observation
				}
			}
		})

		for i in 0 .. b.num_envs {
			if err_msgs[i].len > 0 {
				return error(err_msgs[i])
			}
			b.rewards.set([i], rewards_out[i])
			for j in 0 .. b.obs_dim {
				b.observations.set([i, j], obs_out[i][j])
			}
		}
	} else {
		for i in 0 .. b.num_envs {
			act_val := if valid_1d { actions.get([i]) } else { actions.get([i, 0]) }
			res := b.envs[i].step([act_val])!
			b.rewards.set([i], res.reward)
			terminated[i] = res.terminated
			truncated[i] = res.truncated
			if res.terminated || res.truncated {
				b.reset_counts[i]++
				next_seed := b.base_seed + u64(i) * u64(1000003) + b.reset_counts[i] * u64(7919)
				obs_reset := b.envs[i].reset(next_seed)!
				for j in 0 .. b.obs_dim {
					b.observations.set([i, j], obs_reset[j])
				}
			} else {
				for j in 0 .. b.obs_dim {
					b.observations.set([i, j], res.observation[j])
				}
			}
		}
	}

	return BatchStepResult{
		observations: b.observations
		rewards:      b.rewards
		terminated:   terminated
		truncated:    truncated
	}
}
