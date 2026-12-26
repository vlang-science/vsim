module physics

import math

fn test_cartpole_rk4_matches_vsl_ode_rk45() {
	mut cp := CartPole{
		x:         0.0
		x_dot:     0.1
		theta:     0.15
		theta_dot: -0.05
	}
	init_state := cp.state()
	dt := 0.005
	steps := 100
	t_end := f64(steps) * dt

	for _ in 0 .. steps {
		cp.step(0.0, dt, .rk4)!
	}

	ode_ref := fn (t f64, state []f64, params []f64) []f64 {
		_ = t
		c := CartPole{}
		force := if params.len > 0 { params[0] } else { 0.0 }
		return c.derivatives(state, force) or { panic(err) }
	}
	rk45_state := integrate_ode_rk45(0.0, t_end, init_state, ode_ref, [0.0])!

	for i in 0 .. 4 {
		assert math.abs(cp.state()[i] - rk45_state[i]) < 1e-7
	}
}

fn test_cartpole_unforced_energy_conservation() {
	mut cp := CartPole{
		theta:     0.25
		theta_dot: 0.4
	}
	e0 := cp.total_energy()
	for _ in 0 .. 400 {
		cp.step(0.0, 0.005, .rk4)!
	}
	e1 := cp.total_energy()
	assert math.abs(e1 - e0) < 1e-8
}

fn test_double_pendulum_energy_conservation() {
	mut dp := DoublePendulum{
		theta1: 0.7
		omega1: 0.2
		theta2: -0.5
		omega2: -0.3
	}
	e0 := dp.total_energy()
	for _ in 0 .. 1000 {
		dp.step(0.0, 0.0, 0.002, .rk4)!
	}
	e1 := dp.total_energy()
	assert math.abs(e1 - e0) < 1e-6

	// Semi-implicit Euler stays bounded over long rollout (1st-order O(dt) oscillation)
	mut dp_sym := DoublePendulum{
		theta1: 0.7
		omega1: 0.2
		theta2: -0.5
		omega2: -0.3
	}
	e0_sym := dp_sym.total_energy()
	for _ in 0 .. 2000 {
		dp_sym.step(0.0, 0.0, 0.0005, .semi_implicit_euler)!
	}
	e1_sym := dp_sym.total_energy()
	rel_err := math.abs(e1_sym - e0_sym) / math.max(1.0, math.abs(e0_sym))
	assert rel_err < 5e-3
}

fn test_planar_2link_arm_kinematics_jacobian_and_gravity_comp() {
	mut arm := Planar2LinkArm{
		q1: 0.4
		q2: -0.6
	}
	elbow, ee := arm.forward_kinematics()
	assert math.abs(elbow.x - math.cos(0.4)) < 1e-12
	assert math.abs(ee.x - (math.cos(0.4) + math.cos(-0.2))) < 1e-12
	assert math.abs(ee.y - (math.sin(0.4) + math.sin(-0.2))) < 1e-12

	// Finite-difference check on Jacobian
	j := arm.jacobian()
	eps := 1e-6
	mut arm_p1 := arm
	arm_p1.q1 += eps
	_, ee_p1 := arm_p1.forward_kinematics()
	assert math.abs(j.get(0, 0) - (ee_p1.x - ee.x) / eps) < 1e-5
	assert math.abs(j.get(1, 0) - (ee_p1.y - ee.y) / eps) < 1e-5

	// Exact gravity compensation holds stationary pose
	for _ in 0 .. 100 {
		tau_g := arm.gravity_torque()
		arm.step(tau_g, 0.01, .rk4)!
	}
	assert math.abs(arm.q1 - 0.4) < 1e-10
	assert math.abs(arm.q2 + 0.6) < 1e-10
}

fn test_differential_drive_analytical_kinematics() {
	// Straight line
	mut bot1 := DifferentialDriveRobot{}
	for _ in 0 .. 100 {
		bot1.step_velocity(2.0, 0.0, 0.01, .rk4)!
	}
	assert math.abs(bot1.x - 2.0) < 1e-10
	assert math.abs(bot1.y) < 1e-10
	assert math.abs(bot1.theta) < 1e-10

	// Pure rotation via opposite wheel speeds
	mut bot2 := DifferentialDriveRobot{
		wheel_base:   0.5
		wheel_radius: 0.1
	}
	for _ in 0 .. 100 {
		bot2.step_wheel_speeds(-2.5, 2.5, 0.01, .rk4)!
	}
	// v = 0, omega = (0.25 - (-0.25)) / 0.5 = 1.0 rad/s -> theta = 1.0 rad
	assert math.abs(bot2.x) < 1e-10
	assert math.abs(bot2.y) < 1e-10
	assert math.abs(bot2.theta - 1.0) < 1e-10
}

fn test_rigid_body_2d_and_3d_conservation() {
	mut b2 := RigidBody2D{
		mass:    2.0
		inertia: 0.5
		vx:      1.5
		vy:      -0.8
		omega:   3.0
	}
	d2_0 := b2.diagnostics()
	for _ in 0 .. 200 {
		b2.step(0.0, 0.0, 0.0, 0.01, .rk4)!
	}
	d2_1 := b2.diagnostics()
	assert math.abs(d2_1.total_energy - d2_0.total_energy) < 1e-12
	assert d2_1.linear_momentum.sub(d2_0.linear_momentum).norm() < 1e-12
	assert d2_1.angular_momentum.sub(d2_0.angular_momentum).norm() < 1e-12

	// Free asymmetric 3D rigid body (torque-free precession) conserves energy & world angular momentum
	mut b3 := RigidBody3D{
		mass:         1.5
		inertia_diag: Vec3{1.0, 2.0, 3.0}
		vel:          Vec3{0.4, -0.2, 0.7}
		omega:        Vec3{1.2, 0.5, -0.8}
	}
	d3_0 := b3.diagnostics()
	for _ in 0 .. 500 {
		b3.step(Vec3{}, Vec3{}, 0.005, .rk4)!
	}
	d3_1 := b3.diagnostics()
	assert math.abs(d3_1.total_energy - d3_0.total_energy) < 1e-9
	assert d3_1.linear_momentum.sub(d3_0.linear_momentum).norm() < 1e-12
	assert d3_1.angular_momentum.sub(d3_0.angular_momentum).norm() < 1e-9
}

fn test_rk4_simd_matches_scalar_across_tail_lengths() {
	for n in [1, 3, 4, 5, 7, 8, 13, 17] {
		mut state := []f64{len: n}
		for i in 0 .. n {
			state[i] = f64(i + 1) * 0.25 - 0.5
		}
		deriv := fn (_ f64, s []f64) ![]f64 {
			mut d := []f64{len: s.len}
			for i in 0 .. s.len {
				d[i] = -0.3 * s[i] + 0.1 * f64(i % 3)
			}
			return d
		}
		dt := 0.02
		actual := rk4_step(state, 0.0, dt, deriv)!

		// Reference scalar RK4
		k1 := deriv(0.0, state)!
		mut s2 := []f64{len: n}
		for i in 0 .. n {
			s2[i] = state[i] + 0.5 * dt * k1[i]
		}
		k2 := deriv(0.5 * dt, s2)!
		mut s3 := []f64{len: n}
		for i in 0 .. n {
			s3[i] = state[i] + 0.5 * dt * k2[i]
		}
		k3 := deriv(0.5 * dt, s3)!
		mut s4 := []f64{len: n}
		for i in 0 .. n {
			s4[i] = state[i] + dt * k3[i]
		}
		k4 := deriv(dt, s4)!
		for i in 0 .. n {
			expected := state[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
			assert math.abs(actual[i] - expected) < 1e-14
		}
	}
}
