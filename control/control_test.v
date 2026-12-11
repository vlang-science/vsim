module control

import math
import vsl.la
import vsim.physics

fn test_pid_tracks_setpoint_and_respects_bounds() {
	mut pid := new_pid(PIDConfig{
		kp:           8.0
		ki:           4.0
		kd:           2.5
		dt:           0.01
		integral_min: -5.0
		integral_max: 5.0
		output_min:   -10.0
		output_max:   10.0
	})!

	// Simple damped 2nd-order plant: x'' = u - 0.5 * x'
	mut pos := 0.0
	mut vel := 0.0
	target := 1.0
	for _ in 0 .. 800 {
		u := pid.update(target, pos)!
		assert u >= -10.0 && u <= 10.0
		acc := u - 0.5 * vel
		vel += acc * 0.01
		pos += vel * 0.01
	}
	assert math.abs(pos - target) < 0.01
	assert math.abs(vel) < 0.02
}

fn test_lqr_dare_residual_and_cartpole_stabilization() {
	dt := 0.02
	mut cp := physics.CartPole{
		x:         0.25
		x_dot:     0.0
		theta:     0.22
		theta_dot: -0.08
	}
	ad, bd := cp.linearize_upright_discrete(dt)!
	q := la.Matrix.deep2([
		[1.0, 0.0, 0.0, 0.0],
		[0.0, 0.1, 0.0, 0.0],
		[0.0, 0.0, 20.0, 0.0],
		[0.0, 0.0, 0.0, 2.0],
	])
	r := la.Matrix.deep2([[0.1]])

	lqr := solve_discrete_lqr(ad, bd, q, r, LQRConfig{
		tol:   1e-11
		u_min: [-30.0]
		u_max: [30.0]
	})!
	assert lqr.residual < 1e-10

	target := [0.0, 0.0, 0.0, 0.0]
	for _ in 0 .. 300 {
		u := lqr.compute_action(cp.state(), target)!
		cp.step(u[0], dt, .rk4)!
	}
	assert math.abs(cp.x) < 0.02
	assert math.abs(cp.theta) < 0.005
	assert math.abs(cp.theta_dot) < 0.02
}

fn test_mpc_respects_box_bounds_and_stabilizes_cartpole() {
	dt := 0.02
	mut cp := physics.CartPole{
		x:         0.0
		x_dot:     0.0
		theta:     0.18
		theta_dot: 0.0
	}
	ad, bd := cp.linearize_upright_discrete(dt)!
	q := la.Matrix.deep2([
		[1.5, 0.0, 0.0, 0.0],
		[0.0, 0.2, 0.0, 0.0],
		[0.0, 0.0, 25.0, 0.0],
		[0.0, 0.0, 0.0, 2.0],
	])
	r := la.Matrix.deep2([[0.05]])
	lqr_term := solve_discrete_lqr(ad, bd, q, r, LQRConfig{})!
	u_limit := 15.0

	mut mpc := new_mpc(ad, bd, q, r, lqr_term.p, MPCConfig{
		horizon:   25
		u_min:     [-u_limit]
		u_max:     [u_limit]
		max_iters: 30
	})!

	x_ref := [0.5, 0.0, 0.0, 0.0]
	for step_idx in 0 .. 300 {
		sol := mpc.solve(cp.state(), x_ref)!
		assert sol.cost <= sol.initial_cost + 1e-12
		for uk in sol.u_sequence {
			assert uk[0] >= -u_limit - 1e-12 && uk[0] <= u_limit + 1e-12
		}
		if step_idx == 0 {
			assert sol.cost < sol.initial_cost
		}
		cp.step(sol.first_action[0], dt, .rk4)!
	}
	assert math.abs(cp.x - 0.5) < 0.05
	assert math.abs(cp.theta) < 0.01
}
