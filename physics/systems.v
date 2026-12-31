module physics

import math
import vsl.la

// CartPole models the nonlinear underactuated inverted pendulum on a cart.
// Convention: `theta = 0` is upright unstable equilibrium; positive `theta` tilts toward `+x`.
pub struct CartPole {
pub:
	mc                  f64 = 1.0
	mp                  f64 = 0.1
	length              f64 = 0.5
	gravity             f64 = 9.81
	pole_inertia_factor f64 = 1.0
pub mut:
	x         f64
	x_dot     f64
	theta     f64
	theta_dot f64
	t         f64
}

// state returns `[x, x_dot, theta, theta_dot]`.
pub fn (c CartPole) state() []f64 {
	return [c.x, c.x_dot, c.theta, c.theta_dot]
}

// set_state updates `[x, x_dot, theta, theta_dot]` after validation.
pub fn (mut c CartPole) set_state(s []f64) ! {
	if s.len != 4 {
		return error('physics: CartPole state must have length 4')
	}
	for v in s {
		if !math.is_finite(v) {
			return error('physics: CartPole state contains non-finite value')
		}
	}
	c.x = s[0]
	c.x_dot = s[1]
	c.theta = s[2]
	c.theta_dot = s[3]
}

// derivatives computes `[x_dot, x_ddot, theta_dot, theta_ddot]` for horizontal cart force `force`.
pub fn (c CartPole) derivatives(s []f64, force f64) ![]f64 {
	if s.len != 4 {
		return error('physics: CartPole state must have length 4')
	}
	if !math.is_finite(force) {
		return error('physics: CartPole force must be finite')
	}
	mt := c.mc + c.mp
	sin_t := math.sin(s[2])
	cos_t := math.cos(s[2])
	tdot := s[3]
	temp := (force + c.mp * c.length * tdot * tdot * sin_t) / mt
	denom := c.length * (c.pole_inertia_factor - (c.mp * cos_t * cos_t) / mt)
	if math.abs(denom) <= 1e-12 {
		return error('physics: CartPole singular mass matrix denominator')
	}
	theta_dd := (c.gravity * sin_t - cos_t * temp) / denom
	x_dd := temp - (c.mp * c.length * theta_dd * cos_t) / mt
	return [s[1], x_dd, tdot, theta_dd]
}

@[inline]
fn cartpole_deriv_4(mc f64, mp f64, length f64, gravity f64, inertia_factor f64, force f64, x_dot f64, theta f64, theta_dot f64) !(f64, f64, f64, f64) {
	mt := mc + mp
	sin_t := math.sin(theta)
	cos_t := math.cos(theta)
	temp := (force + mp * length * theta_dot * theta_dot * sin_t) / mt
	denom := length * (inertia_factor - (mp * cos_t * cos_t) / mt)
	if math.abs(denom) <= 1e-12 {
		return error('physics: CartPole singular mass matrix denominator')
	}
	theta_dd := (gravity * sin_t - cos_t * temp) / denom
	x_dd := temp - (mp * length * theta_dd * cos_t) / mt
	return x_dot, x_dd, theta_dot, theta_dd
}

// step advances CartPole by `dt` under horizontal cart force `force` using
// zero-allocation scalar/stack integration.
pub fn (mut c CartPole) step(force f64, dt f64, kind IntegratorKind) ! {
	if !math.is_finite(dt) || dt <= 0.0 {
		return error('physics: dt must be finite and strictly positive')
	}
	if !math.is_finite(c.t) {
		return error('physics: time t must be finite')
	}
	if !math.is_finite(force) {
		return error('physics: CartPole force must be finite')
	}
	x0 := c.x
	v0 := c.x_dot
	th0 := c.theta
	w0 := c.theta_dot
	if !math.is_finite(x0) || !math.is_finite(v0) || !math.is_finite(th0) || !math.is_finite(w0) {
		return error('physics: state contains non-finite value')
	}
	mut nx := 0.0
	mut nv := 0.0
	mut nth := 0.0
	mut nw := 0.0
	match kind {
		.rk4 {
			half_dt := 0.5 * dt
			k1x, k1v, k1th, k1w := cartpole_deriv_4(c.mc, c.mp, c.length, c.gravity,
				c.pole_inertia_factor, force, v0, th0, w0)!
			k2x, k2v, k2th, k2w := cartpole_deriv_4(c.mc, c.mp, c.length, c.gravity,
				c.pole_inertia_factor, force, v0 + half_dt * k1v, th0 + half_dt * k1th,
				w0 + half_dt * k1w)!
			k3x, k3v, k3th, k3w := cartpole_deriv_4(c.mc, c.mp, c.length, c.gravity,
				c.pole_inertia_factor, force, v0 + half_dt * k2v, th0 + half_dt * k2th,
				w0 + half_dt * k2w)!
			k4x, k4v, k4th, k4w := cartpole_deriv_4(c.mc, c.mp, c.length, c.gravity,
				c.pole_inertia_factor, force, v0 + dt * k3v, th0 + dt * k3th, w0 + dt * k3w)!
			h6 := dt / 6.0
			nx = x0 + h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
			nv = v0 + h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
			nth = th0 + h6 * (k1th + 2.0 * k2th + 2.0 * k3th + k4th)
			nw = w0 + h6 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
		}
		.semi_implicit_euler {
			_, d1v, _, d1w := cartpole_deriv_4(c.mc, c.mp, c.length, c.gravity,
				c.pole_inertia_factor, force, v0, th0, w0)!
			nv = v0 + dt * d1v
			nw = w0 + dt * d1w
			if !math.is_finite(nv) || !math.is_finite(nw) {
				return error('physics: semi_implicit_euler_step produced non-finite velocity')
			}
			d2x, _, d2th, _ := cartpole_deriv_4(c.mc, c.mp, c.length, c.gravity,
				c.pole_inertia_factor, force, nv, th0, nw)!
			nx = x0 + dt * d2x
			nth = th0 + dt * d2th
		}
	}
	if !math.is_finite(nx) || !math.is_finite(nv) || !math.is_finite(nth) || !math.is_finite(nw) {
		return error('physics: CartPole step produced non-finite state')
	}
	c.x = nx
	c.x_dot = nv
	c.theta = nth
	c.theta_dot = nw
	c.t += dt
}

// kinetic_energy returns the total translational and rotational kinetic energy of cart and pole.
pub fn (c CartPole) kinetic_energy() f64 {
	cos_t := math.cos(c.theta)
	ke_cart := 0.5 * c.mc * c.x_dot * c.x_dot
	ke_pole_trans := 0.5 * c.mp * (c.x_dot * c.x_dot + 2.0 * c.length * c.x_dot * c.theta_dot * cos_t +
		c.length * c.length * c.theta_dot * c.theta_dot)
	ke_pole_rot := 0.5 * (c.pole_inertia_factor - 1.0) * c.mp * c.length * c.length * c.theta_dot * c.theta_dot
	return ke_cart + ke_pole_trans + ke_pole_rot
}

// potential_energy returns gravitational potential energy `m_p * g * l * cos(theta)`.
pub fn (c CartPole) potential_energy() f64 {
	return c.mp * c.gravity * c.length * math.cos(c.theta)
}

// total_energy returns `kinetic_energy + potential_energy` (conserved when `force == 0`).
pub fn (c CartPole) total_energy() f64 {
	return c.kinetic_energy() + c.potential_energy()
}

// linearize_upright_continuous returns continuous-time `(A_c, B_c)` around `(x=0, x_dot=0, theta=0, theta_dot=0)`.
pub fn (c CartPole) linearize_upright_continuous() !(&la.Matrix[f64], &la.Matrix[f64]) {
	mt := c.mc + c.mp
	denom := c.length * (c.pole_inertia_factor - c.mp / mt)
	if math.abs(denom) <= 1e-12 {
		return error('physics: singular CartPole linearization denominator')
	}
	a32 := c.gravity / denom
	b3 := -1.0 / (mt * denom)
	a12 := -(c.mp * c.length / mt) * a32
	b1 := (1.0 / mt) - (c.mp * c.length / mt) * b3
	a := la.Matrix.deep2([
		[0.0, 1.0, 0.0, 0.0],
		[0.0, 0.0, a12, 0.0],
		[0.0, 0.0, 0.0, 1.0],
		[0.0, 0.0, a32, 0.0],
	])
	b := la.Matrix.deep2([
		[0.0],
		[b1],
		[0.0],
		[b3],
	])
	return a, b
}

// linearize_upright_discrete returns discrete-time `(A_d, B_d)` at step `dt` via 4th-order Taylor/RK4 discretization.
pub fn (c CartPole) linearize_upright_discrete(dt f64) !(&la.Matrix[f64], &la.Matrix[f64]) {
	if !math.is_finite(dt) || dt <= 0.0 {
		return error('physics: dt must be finite and positive')
	}
	ac, bc := c.linearize_upright_continuous()!
	n := 4
	// Ad = I + dt*A + (dt^2/2)*A^2 + (dt^3/6)*A^3 + (dt^4/24)*A^4
	// Bd = (dt*I + (dt^2/2)*A + (dt^3/6)*A^2 + (dt^4/24)*A^3) * B
	mut ad := la.Matrix.new[f64](n, n)
	ad.set_diag(1.0)
	mut psi := la.Matrix.new[f64](n, n)
	psi.set_diag(dt)

	mut a_pow := la.Matrix.new[f64](n, n)
	a_pow.set_diag(1.0)
	mut dt_pow := dt
	mut fact := 1.0
	for k in 1 .. 5 {
		mut next_a := la.Matrix.new[f64](n, n)
		la.matrix_matrix_mul(mut next_a, 1.0, a_pow, ac)
		a_pow = next_a
		fact *= f64(k)
		coeff := dt_pow / fact
		for idx in 0 .. n * n {
			ad.data[idx] += coeff * a_pow.data[idx]
		}
		if k < 4 {
			next_coeff := (dt_pow * dt) / (fact * f64(k + 1))
			for idx in 0 .. n * n {
				psi.data[idx] += next_coeff * a_pow.data[idx]
			}
		}
		dt_pow *= dt
	}
	mut bd := la.Matrix.new[f64](n, 1)
	la.matrix_matrix_mul(mut bd, 1.0, psi, bc)
	return ad, bd
}

// DoublePendulum models a planar double pendulum using `vsl.la` mass-matrix solves.
// Angles `theta1`, `theta2` are measured counter-clockwise from downward vertical (`0` = hanging down).
pub struct DoublePendulum {
pub:
	m1      f64 = 1.0
	m2      f64 = 1.0
	l1      f64 = 1.0
	l2      f64 = 1.0
	gravity f64 = 9.81
pub mut:
	theta1 f64
	omega1 f64
	theta2 f64
	omega2 f64
	t      f64
}

// state returns `[theta1, omega1, theta2, omega2]`.
pub fn (d DoublePendulum) state() []f64 {
	return [d.theta1, d.omega1, d.theta2, d.omega2]
}

// derivatives computes `[omega1, alpha1, omega2, alpha2]` via `vsl.la.den_solve`.
pub fn (d DoublePendulum) derivatives(s []f64, tau1 f64, tau2 f64) ![]f64 {
	if s.len != 4 {
		return error('physics: DoublePendulum state must have length 4')
	}
	th1, w1, th2, w2 := s[0], s[1], s[2], s[3]
	delta := th1 - th2
	cos_d := math.cos(delta)
	sin_d := math.sin(delta)
	m11 := (d.m1 + d.m2) * d.l1 * d.l1
	m12 := d.m2 * d.l1 * d.l2 * cos_d
	m22 := d.m2 * d.l2 * d.l2
	mass := la.Matrix.deep2([
		[m11, m12],
		[m12, m22],
	])
	rhs1 := tau1 - d.m2 * d.l1 * d.l2 * w2 * w2 * sin_d - (d.m1 + d.m2) * d.gravity * d.l1 * math.sin(th1)
	rhs2 := tau2 + d.m2 * d.l1 * d.l2 * w1 * w1 * sin_d - d.m2 * d.gravity * d.l2 * math.sin(th2)
	mut alpha := []f64{len: 2}
	la.den_solve(mut alpha, mass, [rhs1, rhs2], false)
	return [w1, alpha[0], w2, alpha[1]]
}

// step advances the DoublePendulum by `dt` under joint torques `(tau1, tau2)`.
pub fn (mut d DoublePendulum) step(tau1 f64, tau2 f64, dt f64, kind IntegratorKind) ! {
	s := d.state()
	deriv := fn [d, tau1, tau2] (_ f64, st []f64) ![]f64 {
		return d.derivatives(st, tau1, tau2)
	}
	next := match kind {
		.rk4 { rk4_step(s, d.t, dt, deriv)! }
		.semi_implicit_euler { semi_implicit_euler_step(s, d.t, dt, [0, 2], [1, 3], deriv)! }
	}
	d.theta1 = next[0]
	d.omega1 = next[1]
	d.theta2 = next[2]
	d.omega2 = next[3]
	d.t += dt
}

// kinetic_energy returns the total kinetic energy of both point masses.
pub fn (d DoublePendulum) kinetic_energy() f64 {
	v1_sq := d.l1 * d.l1 * d.omega1 * d.omega1
	v2_sq := v1_sq + d.l2 * d.l2 * d.omega2 * d.omega2 +
		2.0 * d.l1 * d.l2 * d.omega1 * d.omega2 * math.cos(d.theta1 - d.theta2)
	return 0.5 * d.m1 * v1_sq + 0.5 * d.m2 * v2_sq
}

// potential_energy returns gravitational potential energy relative to the pivot (`y = 0`).
pub fn (d DoublePendulum) potential_energy() f64 {
	y1 := -d.l1 * math.cos(d.theta1)
	y2 := y1 - d.l2 * math.cos(d.theta2)
	return d.m1 * d.gravity * y1 + d.m2 * d.gravity * y2
}

// total_energy returns `kinetic_energy + potential_energy`.
pub fn (d DoublePendulum) total_energy() f64 {
	return d.kinetic_energy() + d.potential_energy()
}

// Planar2LinkArm models a 2-DOF planar robotic manipulator in the vertical XZ/XY plane.
// Joint angles `q1`, `q2` are relative; `q1 = 0, q2 = 0` points along `+x`.
pub struct Planar2LinkArm {
pub:
	m1      f64 = 1.0
	m2      f64 = 1.0
	l1      f64 = 1.0
	l2      f64 = 1.0
	lc1     f64 = 0.5
	lc2     f64 = 0.5
	i1      f64 = 0.08333333333333333
	i2      f64 = 0.08333333333333333
	gravity f64 = 9.81
pub mut:
	q1  f64
	qd1 f64
	q2  f64
	qd2 f64
	t   f64
}

// state returns `[q1, qd1, q2, qd2]`.
pub fn (a Planar2LinkArm) state() []f64 {
	return [a.q1, a.qd1, a.q2, a.qd2]
}

// forward_kinematics returns `(elbow_pos, end_effector_pos)` in world `(x, y)` coordinates.
pub fn (a Planar2LinkArm) forward_kinematics() (Vec2, Vec2) {
	x1 := a.l1 * math.cos(a.q1)
	y1 := a.l1 * math.sin(a.q1)
	x2 := x1 + a.l2 * math.cos(a.q1 + a.q2)
	y2 := y1 + a.l2 * math.sin(a.q1 + a.q2)
	return Vec2{x1, y1}, Vec2{x2, y2}
}

// jacobian returns the 2x2 geometric end-effector Jacobian `J(q)` as a `vsl.la.Matrix[f64]`.
pub fn (a Planar2LinkArm) jacobian() &la.Matrix[f64] {
	s1 := math.sin(a.q1)
	c1 := math.cos(a.q1)
	s12 := math.sin(a.q1 + a.q2)
	c12 := math.cos(a.q1 + a.q2)
	return la.Matrix.deep2([
		[-a.l1 * s1 - a.l2 * s12, -a.l2 * s12],
		[a.l1 * c1 + a.l2 * c12, a.l2 * c12],
	])
}

// mass_matrix returns the symmetric positive-definite 2x2 manipulator inertia matrix `M(q)`.
pub fn (a Planar2LinkArm) mass_matrix(q2 f64) &la.Matrix[f64] {
	c2 := math.cos(q2)
	m11 := a.m1 * a.lc1 * a.lc1 + a.i1 + a.m2 * (a.l1 * a.l1 + a.lc2 * a.lc2 + 2.0 * a.l1 * a.lc2 * c2) + a.i2
	m12 := a.m2 * (a.lc2 * a.lc2 + a.l1 * a.lc2 * c2) + a.i2
	m22 := a.m2 * a.lc2 * a.lc2 + a.i2
	return la.Matrix.deep2([
		[m11, m12],
		[m12, m22],
	])
}

// gravity_torque_at returns `[g1, g2]` gravity torques at joint configuration `(q1, q2)`.
pub fn (a Planar2LinkArm) gravity_torque_at(q1 f64, q2 f64) []f64 {
	c1 := math.cos(q1)
	c12 := math.cos(q1 + q2)
	g1 := (a.m1 * a.lc1 + a.m2 * a.l1) * a.gravity * c1 + a.m2 * a.lc2 * a.gravity * c12
	g2 := a.m2 * a.lc2 * a.gravity * c12
	return [g1, g2]
}

// gravity_torque returns `[g1, g2]` at the arm's current configuration.
pub fn (a Planar2LinkArm) gravity_torque() []f64 {
	return a.gravity_torque_at(a.q1, a.q2)
}

// derivatives computes `[qd1, qdd1, qd2, qdd2]` from `M(q) qdd + C(q, qd) qd + G(q) = tau`.
pub fn (a Planar2LinkArm) derivatives(s []f64, tau []f64) ![]f64 {
	if s.len != 4 || tau.len != 2 {
		return error('physics: Planar2LinkArm requires 4D state and 2D torque')
	}
	q1, qd1, q2, qd2 := s[0], s[1], s[2], s[3]
	m := a.mass_matrix(q2)
	h := -a.m2 * a.l1 * a.lc2 * math.sin(q2)
	c1 := h * (2.0 * qd1 * qd2 + qd2 * qd2)
	c2 := -h * qd1 * qd1
	g := a.gravity_torque_at(q1, q2)
	rhs := [tau[0] - c1 - g[0], tau[1] - c2 - g[1]]
	mut qdd := []f64{len: 2}
	la.den_solve(mut qdd, m, rhs, false)
	return [qd1, qdd[0], qd2, qdd[1]]
}

// step advances the 2-link arm by `dt` under joint torques `tau = [tau1, tau2]`.
pub fn (mut a Planar2LinkArm) step(tau []f64, dt f64, kind IntegratorKind) ! {
	if tau.len != 2 {
		return error('physics: Planar2LinkArm requires 2 joint torques')
	}
	s := a.state()
	tau_c := tau.clone()
	deriv := fn [a, tau_c] (_ f64, st []f64) ![]f64 {
		return a.derivatives(st, tau_c)
	}
	next := match kind {
		.rk4 { rk4_step(s, a.t, dt, deriv)! }
		.semi_implicit_euler { semi_implicit_euler_step(s, a.t, dt, [0, 2], [1, 3], deriv)! }
	}
	a.q1 = next[0]
	a.qd1 = next[1]
	a.q2 = next[2]
	a.qd2 = next[3]
	a.t += dt
}

// kinetic_energy returns `0.5 * qd^T * M(q) * qd`.
pub fn (a Planar2LinkArm) kinetic_energy() f64 {
	m := a.mass_matrix(a.q2)
	qd := [a.qd1, a.qd2]
	mqd := la.matrix_vector_mul(1.0, m, qd)
	return 0.5 * (qd[0] * mqd[0] + qd[1] * mqd[1])
}

// potential_energy returns gravitational potential energy of both links.
pub fn (a Planar2LinkArm) potential_energy() f64 {
	y1 := a.lc1 * math.sin(a.q1)
	y2 := a.l1 * math.sin(a.q1) + a.lc2 * math.sin(a.q1 + a.q2)
	return a.m1 * a.gravity * y1 + a.m2 * a.gravity * y2
}

// total_energy returns `kinetic_energy + potential_energy`.
pub fn (a Planar2LinkArm) total_energy() f64 {
	return a.kinetic_energy() + a.potential_energy()
}

// DifferentialDriveRobot models a 2-wheel differential drive mobile robot in SE(2).
pub struct DifferentialDriveRobot {
pub:
	wheel_base   f64 = 0.4
	wheel_radius f64 = 0.08
pub mut:
	x     f64
	y     f64
	theta f64
	v     f64
	omega f64
	t     f64
}

// step_velocity advances pose `(x, y, theta)` under commanded linear velocity `v_cmd` and angular velocity `omega_cmd`.
pub fn (mut r DifferentialDriveRobot) step_velocity(v_cmd f64, omega_cmd f64, dt f64, kind IntegratorKind) ! {
	if !math.is_finite(v_cmd) || !math.is_finite(omega_cmd) {
		return error('physics: non-finite velocity command')
	}
	if r.wheel_base <= 0.0 || r.wheel_radius <= 0.0 {
		return error('physics: wheel_base and wheel_radius must be positive')
	}
	if !math.is_finite(dt) || dt <= 0.0 {
		return error('physics: dt must be finite and strictly positive')
	}
	if !math.is_finite(r.t) || !math.is_finite(r.x) || !math.is_finite(r.y)
		|| !math.is_finite(r.theta) {
		return error('physics: state contains non-finite value')
	}
	r.v = v_cmd
	r.omega = omega_cmd
	x0 := r.x
	y0 := r.y
	th0 := r.theta
	mut nx := 0.0
	mut ny := 0.0
	mut nth := 0.0
	match kind {
		.rk4 {
			half_dt := 0.5 * dt
			k1x := v_cmd * math.cos(th0)
			k1y := v_cmd * math.sin(th0)
			th2 := th0 + half_dt * omega_cmd
			k2x := v_cmd * math.cos(th2)
			k2y := v_cmd * math.sin(th2)
			th4 := th0 + dt * omega_cmd
			k4x := v_cmd * math.cos(th4)
			k4y := v_cmd * math.sin(th4)
			h6 := dt / 6.0
			nx = x0 + h6 * (k1x + 4.0 * k2x + k4x)
			ny = y0 + h6 * (k1y + 4.0 * k2y + k4y)
			nth = th0 + dt * omega_cmd
		}
		.semi_implicit_euler {
			nx = x0 + dt * v_cmd * math.cos(th0)
			ny = y0 + dt * v_cmd * math.sin(th0)
			nth = th0 + dt * omega_cmd
		}
	}
	if !math.is_finite(nx) || !math.is_finite(ny) || !math.is_finite(nth) {
		return error('physics: DifferentialDriveRobot step produced non-finite state')
	}
	r.x = nx
	r.y = ny
	r.theta = nth
	r.t += dt
}

// step_wheel_speeds converts left/right wheel angular velocities `(omega_l, omega_r)` [rad/s] and steps pose.
pub fn (mut r DifferentialDriveRobot) step_wheel_speeds(omega_l f64, omega_r f64, dt f64, kind IntegratorKind) ! {
	if !math.is_finite(omega_l) || !math.is_finite(omega_r) {
		return error('physics: non-finite wheel speed')
	}
	v_l := r.wheel_radius * omega_l
	v_r := r.wheel_radius * omega_r
	v_cmd := 0.5 * (v_r + v_l)
	omega_cmd := (v_r - v_l) / r.wheel_base
	r.step_velocity(v_cmd, omega_cmd, dt, kind)!
}
