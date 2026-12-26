module rl

import math
import vtl
import vsim.physics

fn test_cartpole_env_reset_determinism() {
	mut env1 := new_cartpole_env(CartPoleConfig{})!
	mut env2 := new_cartpole_env(CartPoleConfig{})!

	s1 := env1.reset(12345)!
	s2 := env2.reset(12345)!
	for i in 0 .. 4 {
		assert math.abs(s1[i] - s2[i]) < 1e-15
	}

	r1 := env1.step([1.0])!
	r2 := env2.step([1.0])!
	for i in 0 .. 4 {
		assert math.abs(r1.observation[i] - r2.observation[i]) < 1e-15
	}
	assert r1.reward == r2.reward
}

fn test_batch_env_vtl_tensor_equivalence() {
	num_envs := 4
	mut batch := new_batch_cartpole(num_envs, CartPoleConfig{})!
	obs_t := batch.reset_all(99)!
	assert obs_t.shape == [num_envs, 4]

	mut singles := []CartPoleEnv{}
	for i in 0 .. num_envs {
		mut e := new_cartpole_env(CartPoleConfig{})!
		s_obs := e.reset(u64(99) + u64(i) * u64(1000003))!
		for j in 0 .. 4 {
			assert math.abs(obs_t.get([i, j]) - s_obs[j]) < 1e-15
		}
		singles << e
	}

	acts := vtl.from_array([0.0, 1.0, 0.0, 1.0], [num_envs])!
	res := batch.step_batch(acts)!
	assert res.observations.shape == [num_envs, 4]
	assert res.rewards.shape == [num_envs]
	for i in 0 .. num_envs {
		sr := singles[i].step([acts.get([i])])!
		assert math.abs(res.rewards.get([i]) - sr.reward) < 1e-15
		if !sr.terminated && !sr.truncated {
			for j in 0 .. 4 {
				assert math.abs(res.observations.get([i, j]) - sr.observation[j]) < 1e-15
			}
		}
	}
}

fn test_reinforce_improves_cartpole_return_deterministically() {
	mut agent, report := train_cartpole_reinforce(ReinforceConfig{
		seed:              42
		episodes:          140
		learning_rate:     0.08
		max_episode_steps: 200
	})!
	assert report.final_mean_return > report.early_mean_return + 40.0
	assert report.final_mean_return >= 100.0
	assert report.best_return >= 150.0

	mut batch := new_batch_cartpole(4, CartPoleConfig{})!
	mean_eval := evaluate_batch_policy(mut batch, mut agent, 777, 150)!
	assert mean_eval > report.early_mean_return
}

fn test_tabular_qlearning_improves_cartpole_return_deterministically() {
	_, report := train_cartpole_qlearning(QLearningConfig{
		seed:              17
		episodes:          450
		max_episode_steps: 200
	})!
	assert report.final_mean_return > report.early_mean_return + 40.0
	assert report.final_mean_return >= 100.0
	assert report.best_return >= 160.0
}

fn test_planar_arm_reach_env_steps() {
	mut arm_env := new_planar_arm_env(physics.Vec2{1.0, 0.8}, 50)!
	obs0 := arm_env.reset(5)!
	assert obs0.len == 6
	res := arm_env.step([0.2, -0.1])!
	assert res.observation.len == 6
	assert math.is_finite(res.reward)
}

fn test_batch_env_parallel_stepping_matches_single_envs() {
	num_envs := 32
	mut batch := new_batch_cartpole(num_envs, CartPoleConfig{})!
	obs_t := batch.reset_all(123)!
	assert obs_t.shape == [num_envs, 4]

	mut singles := []CartPoleEnv{cap: num_envs}
	for i in 0 .. num_envs {
		mut e := new_cartpole_env(CartPoleConfig{})!
		s_obs := e.reset(u64(123) + u64(i) * u64(1000003))!
		for j in 0 .. 4 {
			assert math.abs(obs_t.get([i, j]) - s_obs[j]) < 1e-15
		}
		singles << e
	}

	mut act_arr := []f64{len: num_envs, init: f64(index % 2)}
	acts := vtl.from_array(act_arr, [num_envs])!
	for _ in 0 .. 5 {
		res := batch.step_batch(acts)!
		for i in 0 .. num_envs {
			sr := singles[i].step([act_arr[i]])!
			assert math.abs(res.rewards.get([i]) - sr.reward) < 1e-15
			assert res.terminated[i] == sr.terminated
			assert res.truncated[i] == sr.truncated
			if !sr.terminated && !sr.truncated {
				for j in 0 .. 4 {
					assert math.abs(res.observations.get([i, j]) - sr.observation[j]) < 1e-15
				}
			}
		}
	}
}
