module rl

import math
import vtl
import vsim.physics

fn test_soa_batch_cartpole_matches_batch_env_and_single_envs() {
	num_envs := 24
	mut soa := new_soa_batch_cartpole(num_envs, CartPoleConfig{})!
	mut aos := new_batch_cartpole(num_envs, CartPoleConfig{})!

	soa_obs0 := soa.reset_all(31415)!
	aos_obs0 := aos.reset_all(31415)!
	for i in 0 .. num_envs {
		for j in 0 .. 4 {
			assert math.abs(soa_obs0.get([i, j]) - aos_obs0.get([i, j])) < 1e-15
		}
	}

	mut act_vals := []f64{len: num_envs, init: f64(index % 2)}
	acts := vtl.from_array(act_vals, [num_envs])!
	for _ in 0 .. 40 {
		s_res := soa.step_batch(acts)!
		a_res := aos.step_batch(acts)!
		for i in 0 .. num_envs {
			assert math.abs(s_res.rewards.get([i]) - a_res.rewards.get([i])) < 1e-15
			assert s_res.terminated[i] == a_res.terminated[i]
			assert s_res.truncated[i] == a_res.truncated[i]
			for j in 0 .. 4 {
				assert math.abs(s_res.observations.get([i, j]) - a_res.observations.get([
					i,
					j,
				])) < 1e-14
			}
		}
	}
}

fn test_soa_batch_cartpole_semi_implicit_euler_and_continuous_actions() {
	cfg := CartPoleConfig{
		continuous_action: true
		integrator:        physics.IntegratorKind.semi_implicit_euler
		max_episode_steps: 25
	}
	num_envs := 8
	mut soa := new_soa_batch_cartpole(num_envs, cfg)!
	mut aos := new_batch_cartpole(num_envs, cfg)!
	_ = soa.reset_all(77)!
	_ = aos.reset_all(77)!

	mut act_vals := []f64{len: num_envs, init: (f64(index) - 3.5) * 0.25}
	acts := vtl.from_array(act_vals, [num_envs, 1])!
	for _ in 0 .. 30 {
		s_res := soa.step_batch(acts)!
		a_res := aos.step_batch(acts)!
		for i in 0 .. num_envs {
			assert s_res.terminated[i] == a_res.terminated[i]
			assert s_res.truncated[i] == a_res.truncated[i]
			assert math.abs(s_res.rewards.get([i]) - a_res.rewards.get([i])) < 1e-15
			for j in 0 .. 4 {
				assert math.abs(s_res.observations.get([i, j]) - a_res.observations.get([
					i,
					j,
				])) < 1e-14
			}
		}
	}
}

fn test_soa_batch_cartpole_rejects_invalid_inputs() {
	if _ := new_soa_batch_cartpole(0, CartPoleConfig{}) {
		assert false, 'expected zero num_envs to fail'
	}
	mut soa := new_soa_batch_cartpole(4, CartPoleConfig{})!
	_ = soa.reset_all(1)!
	if _ := soa.step_soa([0.0, 1.0]) {
		assert false, 'expected action length mismatch to fail'
	}
	if _ := soa.step_soa([0.0, 1.0, math.nan(), 0.0]) {
		assert false, 'expected NaN action to fail'
	}
}
