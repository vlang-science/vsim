module main

import math
import vsl.la
import vsim.control
import vsim.physics

fn main() {
	dt := 0.02
	mut arm := physics.Planar2LinkArm{
		q1: 0.1
		q2: -0.2
	}
	// Linearized double-integrator model in joint space with gravity compensation
	a := la.Matrix.deep2([
		[1.0, dt, 0.0, 0.0],
		[0.0, 1.0, 0.0, 0.0],
		[0.0, 0.0, 1.0, dt],
		[0.0, 0.0, 0.0, 1.0],
	])
	b := la.Matrix.deep2([
		[0.5 * dt * dt, 0.0],
		[dt, 0.0],
		[0.0, 0.5 * dt * dt],
		[0.0, dt],
	])
	q := la.Matrix.deep2([
		[15.0, 0.0, 0.0, 0.0],
		[0.0, 1.5, 0.0, 0.0],
		[0.0, 0.0, 15.0, 0.0],
		[0.0, 0.0, 0.0, 1.5],
	])
	qf := la.Matrix.deep2([
		[40.0, 0.0, 0.0, 0.0],
		[0.0, 4.0, 0.0, 0.0],
		[0.0, 0.0, 40.0, 0.0],
		[0.0, 0.0, 0.0, 4.0],
	])
	r := la.Matrix.deep2([
		[0.05, 0.0],
		[0.0, 0.05],
	])

	mut mpc := control.new_mpc(a, b, q, r, qf, control.MPCConfig{
		horizon:   12
		u_min:     [-15.0, -15.0]
		u_max:     [15.0, 15.0]
		max_iters: 40
	}) or { panic(err) }

	target_q := [0.8, 0.0, -0.5, 0.0]
	for _ in 0 .. 150 {
		sol := mpc.solve(arm.state(), target_q) or { panic(err) }
		grav := arm.gravity_torque()
		tau := [grav[0] + sol.first_action[0], grav[1] + sol.first_action[1]]
		arm.step(tau, dt, .rk4) or { panic(err) }
	}
	_, ee := arm.forward_kinematics()
	err_norm := math.sqrt((arm.q1 - target_q[0]) * (arm.q1 - target_q[0]) +
		(arm.q2 - target_q[2]) * (arm.q2 - target_q[2]))
	println('Planar2LinkArm MPC final joints: q1=${arm.q1:.4f}, q2=${arm.q2:.4f}, err=${err_norm:.4f}, ee=(${ee.x:.3f}, ${ee.y:.3f})')
}
