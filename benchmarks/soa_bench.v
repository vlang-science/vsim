module main

import math
import time
import vtl
import vsim.physics
import vsim.rl

fn bench_cartpole_single(steps int) !f64 {
	mut cp := physics.CartPole{
		x:         0.01
		x_dot:     0.02
		theta:     0.05
		theta_dot: -0.01
	}
	dt := 0.02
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

fn bench_batch_aos(num_envs int, batch_steps int) !f64 {
	mut batch := rl.new_batch_cartpole(num_envs, rl.CartPoleConfig{})!
	_ = batch.reset_all(42)!
	mut actions := vtl.zeros[f64]([num_envs])
	for i in 0 .. num_envs {
		actions.set([i], f64(i & 1))
	}
	for _ in 0 .. 200 {
		_ = batch.step_batch(actions)!
	}
	_ = batch.reset_all(42)!
	sw := time.new_stopwatch()
	mut acc := 0.0
	for _ in 0 .. batch_steps {
		res := batch.step_batch(actions)!
		acc += res.rewards.get([0])
	}
	elapsed_s := f64(sw.elapsed().nanoseconds()) / 1e9
	if math.is_nan(acc) {
		return error('nan checksum')
	}
	return f64(num_envs * batch_steps) / elapsed_s
}

fn bench_batch_soa(num_envs int, batch_steps int) !f64 {
	mut batch := rl.new_soa_batch_cartpole(num_envs, rl.CartPoleConfig{})!
	_ = batch.reset_all(42)!
	mut actions := vtl.zeros[f64]([num_envs])
	for i in 0 .. num_envs {
		actions.set([i], f64(i & 1))
	}
	for _ in 0 .. 200 {
		_ = batch.step_batch(actions)!
	}
	_ = batch.reset_all(42)!
	sw := time.new_stopwatch()
	mut acc := 0.0
	for _ in 0 .. batch_steps {
		res := batch.step_batch(actions)!
		acc += res.rewards.data.data[0]
	}
	elapsed_s := f64(sw.elapsed().nanoseconds()) / 1e9
	if math.is_nan(acc) {
		return error('nan checksum')
	}
	return f64(num_envs * batch_steps) / elapsed_s
}

fn bench_fluid_soa(n int, steps int) !(f64, u64) {
	mut sim := physics.new_particle_fluid_soa(n, physics.ParticleFluidConfig{
		smoothing_radius: 0.06
	})!
	for _ in 0 .. 20 {
		sim.step(0.002)!
	}
	sw := time.new_stopwatch()
	for _ in 0 .. steps {
		sim.step(0.002)!
	}
	elapsed_s := f64(sw.elapsed().nanoseconds()) / 1e9
	return f64(n * steps) / elapsed_s, sim.checksum()
}

fn main() {
	single_sps := bench_cartpole_single(200_000) or { panic(err) }
	aos_sps := bench_batch_aos(64, 4_000) or { panic(err) }
	soa_sps := bench_batch_soa(64, 4_000) or { panic(err) }
	fluid_pps, fluid_ck := bench_fluid_soa(256, 200) or { panic(err) }
	println('{"cartpole_rk4_single_sps":${single_sps:.2f},"cartpole_batch_aos_sps":${aos_sps:.2f},"cartpole_batch_soa_sps":${soa_sps:.2f},"soa_vs_aos_speedup":${soa_sps / aos_sps:.2f},"fluid_soa_256p_particle_steps_per_sec":${fluid_pps:.2f},"fluid_checksum":"0x${fluid_ck:x}"}')
}
