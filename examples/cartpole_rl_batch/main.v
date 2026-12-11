module main

import vsim.rl

fn main() {
	mut agent, report := rl.train_cartpole_reinforce(rl.ReinforceConfig{
		seed:              42
		episodes:          140
		learning_rate:     0.08
		max_episode_steps: 200
	}) or { panic(err) }

	println('REINFORCE CartPole (${report.episodes} episodes, seed=${report.seed}):')
	println('  early_mean_return = ${report.early_mean_return:.2f}')
	println('  final_mean_return = ${report.final_mean_return:.2f}')
	println('  best_return       = ${report.best_return:.2f}')

	mut batch := rl.new_batch_cartpole(8, rl.CartPoleConfig{}) or { panic(err) }
	eval_ret := rl.evaluate_batch_policy(mut batch, mut agent, 999, 200) or { panic(err) }
	println('BatchEnv (8 envs x 200 steps, vtl.Tensor[f64]) mean return = ${eval_ret:.2f}')
}
