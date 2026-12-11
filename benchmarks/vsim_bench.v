module main

import math
import os
import time
import vtl
import vsim.physics
import vsim.rl

fn bench_cartpole_rk4_steps(steps int) !f64 {
	mut cp := physics.CartPole{
		x:         0.01
		x_dot:     0.02
		theta:     0.05
		theta_dot: -0.01
	}
	dt := 0.02
	// Warmup
	for i in 0 .. 10000 {
		force := if (i & 1) == 0 { 10.0 } else { -10.0 }
		cp.step(force, dt, .rk4)!
		if math.abs(cp.theta) > 1.0 {
			cp.theta = 0.05
			cp.x = 0.0
		}
	}

	cp = physics.CartPole{
		x:         0.01
		x_dot:     0.02
		theta:     0.05
		theta_dot: -0.01
	}
	sw := time.new_stopwatch()
	mut acc := 0.0
	for i in 0 .. steps {
		force := if (i & 1) == 0 { 10.0 } else { -10.0 }
		cp.step(force, dt, .rk4)!
		acc += cp.theta
		if math.abs(cp.theta) > 1.0 {
			cp.theta = 0.05
			cp.x = 0.0
		}
	}
	elapsed_s := f64(sw.elapsed().nanoseconds()) / 1e9
	if math.is_nan(acc) {
		return error('nan checksum')
	}
	return f64(steps) / elapsed_s
}

fn bench_batch_cartpole(num_envs int, batch_steps int) !f64 {
	mut batch := rl.new_batch_cartpole(num_envs, rl.CartPoleConfig{})!
	_ = batch.reset_all(42)!
	mut actions := vtl.zeros[f64]([num_envs])
	for i in 0 .. num_envs {
		actions.set([i], f64(i & 1))
	}
	// Warmup
	for _ in 0 .. 200 {
		_ = batch.step_batch(actions)!
	}

	_ = batch.reset_all(42)!
	sw := time.new_stopwatch()
	mut rew_acc := 0.0
	for _ in 0 .. batch_steps {
		res := batch.step_batch(actions)!
		rew_acc += res.rewards.get([0])
	}
	elapsed_s := f64(sw.elapsed().nanoseconds()) / 1e9
	if math.is_nan(rew_acc) {
		return error('nan reward checksum')
	}
	return f64(num_envs * batch_steps) / elapsed_s
}

fn main() {
	mode := if os.args.len > 1 { os.args[1] } else { 'all' }
	if mode == 'all' || mode == 'single' {
		steps := 200000
		sps := bench_cartpole_rk4_steps(steps) or { panic(err) }
		println('{"kind":"cartpole_rk4_single","steps":${steps},"steps_per_sec":${sps:.2f}}')
	}
	if mode == 'all' || mode == 'batch' {
		num_envs := 64
		batch_steps := 4000
		sps := bench_batch_cartpole(num_envs, batch_steps) or { panic(err) }
		println('{"kind":"cartpole_batch_vtl","num_envs":${num_envs},"batch_steps":${batch_steps},"total_env_steps":${num_envs * batch_steps},"steps_per_sec":${sps:.2f}}')
	}
}
