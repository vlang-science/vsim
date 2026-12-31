module rl

import vtl

// BatchStepResult holds vectorized observations, rewards, and episode flags backed by `vtl.Tensor[f64]`.
pub struct BatchStepResult {
pub:
	observations &vtl.Tensor[f64]
	rewards      &vtl.Tensor[f64]
	terminated   []bool
	truncated    []bool
}

// BatchEnv manages `num_envs` independent CartPole environments with a
// zero-allocation 4-wide unrolled SoA step kernel, `vtl.Tensor[f64]` output
// buffers, and deterministic auto-reset on episode termination/truncation.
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
mut:
	soa SoABatchCartPole
}

// new_batch_cartpole creates a vectorized batch of `num_envs` CartPole environments backed by `vtl.Tensor[f64]`.
pub fn new_batch_cartpole(num_envs int, cfg CartPoleConfig) !BatchEnv {
	if num_envs <= 0 {
		return error('rl: BatchEnv num_envs must be positive')
	}
	soa := new_soa_batch_cartpole(num_envs, cfg)!
	mut envs := []CartPoleEnv{cap: num_envs}
	for _ in 0 .. num_envs {
		envs << new_cartpole_env(cfg)!
	}
	return BatchEnv{
		num_envs:     num_envs
		obs_dim:      4
		act_dim:      1
		envs:         envs
		observations: soa.observations
		rewards:      soa.rewards
		reset_counts: soa.reset_counts
		soa:          soa
	}
}

// reset_all deterministically resets every environment in the batch and returns `[num_envs, 4]` observations.
pub fn (mut b BatchEnv) reset_all(base_seed u64) !&vtl.Tensor[f64] {
	b.base_seed = base_seed
	for i in 0 .. b.num_envs {
		seed_i := base_seed + u64(i) * u64(1000003)
		_ = b.envs[i].reset(seed_i)!
	}
	return b.soa.reset_all(base_seed)
}

// step_batch advances every environment using `actions` (`[num_envs]` or `[num_envs, 1]`),
// auto-resetting finished environments with deterministic derived seeds.
pub fn (mut b BatchEnv) step_batch(actions &vtl.Tensor[f64]) !BatchStepResult {
	return b.soa.step_batch(actions)
}
