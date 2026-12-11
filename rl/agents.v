module rl

import math
import rand.pcg32
import vtl

// TrainReport summarizes deterministic RL training progression on CartPole.
pub struct TrainReport {
pub:
	algorithm         string
	seed              u64
	episodes          int
	episode_returns   []f64
	early_mean_return f64
	final_mean_return f64
	best_return       f64
}

// ReinforceConfig configures the deterministic-seed REINFORCE policy-gradient baseline.
@[params]
pub struct ReinforceConfig {
pub:
	seed              u64 = 42
	episodes          int = 140
	gamma             f64 = 0.99
	learning_rate     f64 = 0.08
	max_episode_steps int = 200
}

// ReinforceAgent implements a linear-softmax policy gradient agent with return normalization.
pub struct ReinforceAgent {
pub mut:
	weights []f64
	bias    []f64
	rng     pcg32.PCG32RNG
}

// new_reinforce_agent creates a seeded 2-action linear-softmax REINFORCE policy over 4 CartPole features.
pub fn new_reinforce_agent(seed u64) ReinforceAgent {
	return ReinforceAgent{
		weights: []f64{len: 8}
		bias:    []f64{len: 2}
		rng:     seed_pcg32(seed)
	}
}

fn normalize_cartpole_features(obs []f64) []f64 {
	return [
		obs[0] / 2.4,
		obs[1] / 3.0,
		obs[2] / 0.21,
		obs[3] / 3.0,
	]
}

// action_probs returns `[p(left), p(right)]` for a CartPole observation.
pub fn (a ReinforceAgent) action_probs(obs []f64) []f64 {
	phi := normalize_cartpole_features(obs)
	mut z0 := a.bias[0]
	mut z1 := a.bias[1]
	for i in 0 .. 4 {
		z0 += a.weights[i] * phi[i]
		z1 += a.weights[4 + i] * phi[i]
	}
	m := math.max(z0, z1)
	e0 := math.exp(z0 - m)
	e1 := math.exp(z1 - m)
	inv_s := 1.0 / (e0 + e1)
	return [e0 * inv_s, e1 * inv_s]
}

// sample_action samples `{0, 1}` stochastically during training or picks greedy argmax during eval.
pub fn (mut a ReinforceAgent) sample_action(obs []f64, greedy bool) int {
	probs := a.action_probs(obs)
	if greedy {
		return if probs[1] >= probs[0] { 1 } else { 0 }
	}
	u := f64(a.rng.u32()) / 4294967296.0
	return if u < probs[0] { 0 } else { 1 }
}

fn mean_slice(xs []f64) f64 {
	if xs.len == 0 {
		return 0.0
	}
	mut s := 0.0
	for v in xs {
		s += v
	}
	return s / f64(xs.len)
}

// train_cartpole_reinforce trains `ReinforceAgent` on `CartPoleEnv` using deterministic seeds
// and returns the episode return progression.
pub fn train_cartpole_reinforce(cfg ReinforceConfig) !(ReinforceAgent, TrainReport) {
	if cfg.episodes < 20 || cfg.learning_rate <= 0.0 || cfg.gamma <= 0.0 || cfg.gamma > 1.0 {
		return error('rl: invalid ReinforceConfig')
	}
	mut env := new_cartpole_env(CartPoleConfig{
		max_episode_steps: cfg.max_episode_steps
	})!
	mut agent := new_reinforce_agent(cfg.seed ^ u64(0x55555555))
	mut returns := []f64{cap: cfg.episodes}
	mut best := 0.0

	// Adam state for stable policy-gradient updates
	mut m_w := []f64{len: 8}
	mut v_w := []f64{len: 8}
	mut m_b := []f64{len: 2}
	mut v_b := []f64{len: 2}
	beta1 := 0.9
	beta2 := 0.999
	eps := 1e-8

	for ep in 0 .. cfg.episodes {
		mut obs := env.reset(cfg.seed + u64(ep) * u64(131))!
		mut traj_obs := [][]f64{}
		mut traj_act := []int{}
		mut traj_rew := []f64{}
		mut ep_ret := 0.0

		for {
			act := agent.sample_action(obs, false)
			res := env.step([f64(act)])!
			traj_obs << obs
			traj_act << act
			traj_rew << res.reward
			ep_ret += res.reward
			obs = res.observation
			if res.terminated || res.truncated {
				break
			}
		}
		returns << ep_ret
		if ep_ret > best {
			best = ep_ret
		}

		// Compute discounted returns-to-go G_t
		t_len := traj_rew.len
		mut g_vals := []f64{len: t_len}
		mut running := 0.0
		for t := t_len - 1; t >= 0; t-- {
			running = traj_rew[t] + cfg.gamma * running
			g_vals[t] = running
		}
		g_mean := mean_slice(g_vals)
		mut var_sum := 0.0
		for g in g_vals {
			d := g - g_mean
			var_sum += d * d
		}
		g_std := math.sqrt(var_sum / f64(math.max(1, t_len))) + 1e-8

		mut grad_w := []f64{len: 8}
		mut grad_b := []f64{len: 2}
		for t in 0 .. t_len {
			adv := (g_vals[t] - g_mean) / g_std
			phi := normalize_cartpole_features(traj_obs[t])
			probs := agent.action_probs(traj_obs[t])
			act := traj_act[t]
			for c in 0 .. 2 {
				ind := if c == act { 1.0 } else { 0.0 }
				d_logp := (ind - probs[c]) * adv
				grad_b[c] += d_logp
				for i in 0 .. 4 {
					grad_w[c * 4 + i] += d_logp * phi[i]
				}
			}
		}
		inv_t := 1.0 / f64(math.max(1, t_len))
		step_t := f64(ep + 1)
		b1_corr := 1.0 - math.pow(beta1, step_t)
		b2_corr := 1.0 - math.pow(beta2, step_t)

		for idx in 0 .. 8 {
			g := grad_w[idx] * inv_t
			m_w[idx] = beta1 * m_w[idx] + (1.0 - beta1) * g
			v_w[idx] = beta2 * v_w[idx] + (1.0 - beta2) * g * g
			m_hat := m_w[idx] / b1_corr
			v_hat := v_w[idx] / b2_corr
			agent.weights[idx] += cfg.learning_rate * m_hat / (math.sqrt(v_hat) + eps)
		}
		for idx in 0 .. 2 {
			g := grad_b[idx] * inv_t
			m_b[idx] = beta1 * m_b[idx] + (1.0 - beta1) * g
			v_b[idx] = beta2 * v_b[idx] + (1.0 - beta2) * g * g
			m_hat := m_b[idx] / b1_corr
			v_hat := v_b[idx] / b2_corr
			agent.bias[idx] += cfg.learning_rate * m_hat / (math.sqrt(v_hat) + eps)
		}
	}

	win := math.min(20, cfg.episodes / 4)
	early := mean_slice(returns[..win])
	final := mean_slice(returns[cfg.episodes - win..])
	return agent, TrainReport{
		algorithm:         'REINFORCE'
		seed:              cfg.seed
		episodes:          cfg.episodes
		episode_returns:   returns
		early_mean_return: early
		final_mean_return: final
		best_return:       best
	}
}

// QLearningConfig configures a deterministic-seed discretized Tabular Q-learning baseline.
@[params]
pub struct QLearningConfig {
pub:
	seed              u64 = 7
	episodes          int = 450
	alpha             f64 = 0.15
	gamma             f64 = 0.99
	epsilon_start     f64 = 0.5
	epsilon_end       f64 = 0.01
	max_episode_steps int = 200
}

// TabularQLearningAgent discretizes CartPole `[x, x_dot, theta, theta_dot]` into `1 x 3 x 6 x 8` bins.
pub struct TabularQLearningAgent {
pub mut:
	q_table []f64
	rng     pcg32.PCG32RNG
}

const q_bins_x = 1
const q_bins_xd = 3
const q_bins_th = 6
const q_bins_thd = 8
const q_num_states = 1 * 3 * 6 * 8

// new_tabular_q_agent initializes a zeroed Q-table for discrete CartPole control.
pub fn new_tabular_q_agent(seed u64) TabularQLearningAgent {
	return TabularQLearningAgent{
		q_table: []f64{len: q_num_states * 2}
		rng:     seed_pcg32(seed)
	}
}

fn digitize(val f64, lo f64, hi f64, bins int) int {
	if val <= lo {
		return 0
	}
	if val >= hi {
		return bins - 1
	}
	norm := (val - lo) / (hi - lo)
	idx := int(norm * f64(bins))
	return math.max(0, math.min(bins - 1, idx))
}

fn discretize_cartpole(obs []f64) int {
	ix := digitize(obs[0], -2.4, 2.4, q_bins_x)
	ixd := digitize(obs[1], -2.5, 2.5, q_bins_xd)
	ith := digitize(obs[2], -0.21, 0.21, q_bins_th)
	ithd := digitize(obs[3], -2.5, 2.5, q_bins_thd)
	return ((ix * q_bins_xd + ixd) * q_bins_th + ith) * q_bins_thd + ithd
}

// select_action chooses an epsilon-greedy action `{0, 1}` for `obs`.
pub fn (mut a TabularQLearningAgent) select_action(obs []f64, epsilon f64) int {
	u := f64(a.rng.u32()) / 4294967296.0
	if u < epsilon {
		return int(a.rng.u32() & u32(1))
	}
	s := discretize_cartpole(obs)
	q0 := a.q_table[s * 2]
	q1 := a.q_table[s * 2 + 1]
	return if q1 > q0 { 1 } else { 0 }
}

// train_cartpole_qlearning trains `TabularQLearningAgent` on `CartPoleEnv` with deterministic seed.
pub fn train_cartpole_qlearning(cfg QLearningConfig) !(TabularQLearningAgent, TrainReport) {
	if cfg.episodes < 20 || cfg.alpha <= 0.0 || cfg.gamma <= 0.0 || cfg.gamma > 1.0 {
		return error('rl: invalid QLearningConfig')
	}
	mut env := new_cartpole_env(CartPoleConfig{
		max_episode_steps: cfg.max_episode_steps
	})!
	mut agent := new_tabular_q_agent(cfg.seed ^ u64(0x12345678))
	mut returns := []f64{cap: cfg.episodes}
	mut best := 0.0

	for ep in 0 .. cfg.episodes {
		frac := f64(ep) / f64(cfg.episodes - 1)
		eps := cfg.epsilon_start + (cfg.epsilon_end - cfg.epsilon_start) * frac
		mut obs := env.reset(cfg.seed + u64(ep) * u64(97))!
		mut ep_ret := 0.0
		for {
			s := discretize_cartpole(obs)
			act := agent.select_action(obs, eps)
			res := env.step([f64(act)])!
			s_next := discretize_cartpole(res.observation)
			next_max := if res.terminated {
				0.0
			} else {
				math.max(agent.q_table[s_next * 2], agent.q_table[s_next * 2 + 1])
			}
			td_target := res.reward + cfg.gamma * next_max
			idx := s * 2 + act
			agent.q_table[idx] += cfg.alpha * (td_target - agent.q_table[idx])
			ep_ret += res.reward
			obs = res.observation
			if res.terminated || res.truncated {
				break
			}
		}
		returns << ep_ret
		if ep_ret > best {
			best = ep_ret
		}
	}

	win := math.min(30, cfg.episodes / 4)
	early := mean_slice(returns[..win])
	final := mean_slice(returns[cfg.episodes - win..])
	return agent, TrainReport{
		algorithm:         'TabularQLearning'
		seed:              cfg.seed
		episodes:          cfg.episodes
		episode_returns:   returns
		early_mean_return: early
		final_mean_return: final
		best_return:       best
	}
}

// evaluate_batch_policy evaluates a trained `ReinforceAgent` across `BatchEnv` using `vtl.Tensor[f64]`.
pub fn evaluate_batch_policy(mut batch BatchEnv, mut agent ReinforceAgent, seed u64, steps int) !f64 {
	if steps <= 0 {
		return error('rl: evaluation steps must be positive')
	}
	mut obs_tensor := batch.reset_all(seed)!
	mut total_reward := 0.0
	mut act_tensor := vtl.zeros[f64]([batch.num_envs])
	for _ in 0 .. steps {
		for i in 0 .. batch.num_envs {
			obs_i := [
				obs_tensor.get([i, 0]),
				obs_tensor.get([i, 1]),
				obs_tensor.get([i, 2]),
				obs_tensor.get([i, 3]),
			]
			act_tensor.set([i], f64(agent.sample_action(obs_i, true)))
		}
		step_res := batch.step_batch(act_tensor)!
		obs_tensor = step_res.observations
		for i in 0 .. batch.num_envs {
			total_reward += step_res.rewards.get([i])
		}
	}
	return total_reward / f64(batch.num_envs)
}
