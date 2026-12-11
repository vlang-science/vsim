module physics

import math

// Vec2 represents a 2D Euclidean vector.
pub struct Vec2 {
pub:
	x f64
	y f64
}

// Vec3 represents a 3D Euclidean vector.
pub struct Vec3 {
pub:
	x f64
	y f64
	z f64
}

// add returns `a + b`.
pub fn (a Vec3) add(b Vec3) Vec3 {
	return Vec3{a.x + b.x, a.y + b.y, a.z + b.z}
}

// sub returns `a - b`.
pub fn (a Vec3) sub(b Vec3) Vec3 {
	return Vec3{a.x - b.x, a.y - b.y, a.z - b.z}
}

// scale returns `s * a`.
pub fn (a Vec3) scale(s f64) Vec3 {
	return Vec3{a.x * s, a.y * s, a.z * s}
}

// dot returns the scalar dot product `a . b`.
pub fn (a Vec3) dot(b Vec3) f64 {
	return a.x * b.x + a.y * b.y + a.z * b.z
}

// cross returns the 3D cross product `a x b`.
pub fn (a Vec3) cross(b Vec3) Vec3 {
	return Vec3{
		x: a.y * b.z - a.z * b.y
		y: a.z * b.x - a.x * b.z
		z: a.x * b.y - a.y * b.x
	}
}

// norm returns the Euclidean norm `||a||_2`.
pub fn (a Vec3) norm() f64 {
	return math.sqrt(a.dot(a))
}

// Quaternion represents a 3D rotation quaternion `w + x i + y j + z k`.
pub struct Quaternion {
pub:
	w f64 = 1.0
	x f64
	y f64
	z f64
}

// Quaternion.identity returns the unit identity quaternion.
pub fn Quaternion.identity() Quaternion {
	return Quaternion{
		w: 1.0
		x: 0.0
		y: 0.0
		z: 0.0
	}
}

// Quaternion.from_axis_angle constructs a unit quaternion from axis and angle (radians).
pub fn Quaternion.from_axis_angle(axis Vec3, angle f64) !Quaternion {
	n := axis.norm()
	if n <= 1e-15 {
		return error('physics: axis norm must be positive')
	}
	half := 0.5 * angle
	s := math.sin(half) / n
	return Quaternion{
		w: math.cos(half)
		x: axis.x * s
		y: axis.y * s
		z: axis.z * s
	}
}

// normalize returns the unit-length normalized quaternion.
pub fn (q Quaternion) normalize() !Quaternion {
	n := math.sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
	if !math.is_finite(n) || n <= 1e-15 {
		return error('physics: cannot normalize zero or non-finite quaternion')
	}
	inv := 1.0 / n
	return Quaternion{
		w: q.w * inv
		x: q.x * inv
		y: q.y * inv
		z: q.z * inv
	}
}

// mul returns the Hamilton quaternion product `q * r`.
pub fn (q Quaternion) mul(r Quaternion) Quaternion {
	return Quaternion{
		w: q.w * r.w - q.x * r.x - q.y * r.y - q.z * r.z
		x: q.w * r.x + q.x * r.w + q.y * r.z - q.z * r.y
		y: q.w * r.y - q.x * r.z + q.y * r.w + q.z * r.x
		z: q.w * r.z + q.x * r.y - q.y * r.x + q.z * r.w
	}
}

// conj returns the conjugate quaternion `q*`.
pub fn (q Quaternion) conj() Quaternion {
	return Quaternion{
		w: q.w
		x: -q.x
		y: -q.y
		z: -q.z
	}
}

// rotate_vec rotates a 3D vector `v` from body frame to world frame (`q * (0, v) * q*`).
pub fn (q Quaternion) rotate_vec(v Vec3) Vec3 {
	qv := Quaternion{
		w: 0.0
		x: v.x
		y: v.y
		z: v.z
	}
	res := q.mul(qv).mul(q.conj())
	return Vec3{
		x: res.x
		y: res.y
		z: res.z
	}
}

// EnergyMomentumDiagnostics summarizes mechanical energy and linear/angular momentum conservation.
pub struct EnergyMomentumDiagnostics {
pub:
	kinetic_energy   f64
	potential_energy f64
	total_energy     f64
	linear_momentum  Vec3
	angular_momentum Vec3
}

// RigidBody2D models a planar rigid body with mass `mass` and scalar moment of inertia `inertia`.
pub struct RigidBody2D {
pub:
	mass    f64 = 1.0
	inertia f64 = 1.0
pub mut:
	x     f64
	y     f64
	theta f64
	vx    f64
	vy    f64
	omega f64
	t     f64
}

// validate checks positive mass and inertia as well as finite state values.
pub fn (b RigidBody2D) validate() ! {
	if !math.is_finite(b.mass) || b.mass <= 0.0 || !math.is_finite(b.inertia) || b.inertia <= 0.0 {
		return error('physics: RigidBody2D mass and inertia must be positive and finite')
	}
}

// step advances the 2D rigid body by `dt` under world force `(fx, fy)` and torque `tau`.
pub fn (mut b RigidBody2D) step(fx f64, fy f64, tau f64, dt f64, kind IntegratorKind) ! {
	b.validate()!
	if !math.is_finite(fx) || !math.is_finite(fy) || !math.is_finite(tau) {
		return error('physics: non-finite force or torque')
	}
	inv_m := 1.0 / b.mass
	inv_i := 1.0 / b.inertia
	state := [b.x, b.y, b.theta, b.vx, b.vy, b.omega]
	deriv := fn [inv_m, inv_i, fx, fy, tau] (_ f64, s []f64) ![]f64 {
		return [s[3], s[4], s[5], fx * inv_m, fy * inv_m, tau * inv_i]
	}
	next := match kind {
		.rk4 { rk4_step(state, b.t, dt, deriv)! }
		.semi_implicit_euler {
			semi_implicit_euler_step(state, b.t, dt, [0, 1, 2], [3, 4, 5], deriv)!
		}
	}
	b.x = next[0]
	b.y = next[1]
	b.theta = next[2]
	b.vx = next[3]
	b.vy = next[4]
	b.omega = next[5]
	b.t += dt
}

// diagnostics returns kinetic energy and linear/angular momenta for the 2D rigid body.
pub fn (b RigidBody2D) diagnostics() EnergyMomentumDiagnostics {
	ke := 0.5 * b.mass * (b.vx * b.vx + b.vy * b.vy) + 0.5 * b.inertia * b.omega * b.omega
	px := b.mass * b.vx
	py := b.mass * b.vy
	lz := b.x * py - b.y * px + b.inertia * b.omega
	return EnergyMomentumDiagnostics{
		kinetic_energy:   ke
		potential_energy: 0.0
		total_energy:     ke
		linear_momentum:  Vec3{px, py, 0.0}
		angular_momentum: Vec3{0.0, 0.0, lz}
	}
}

// RigidBody3D models a 3D rigid body with principal inertia tensor `inertia_diag` in body frame.
pub struct RigidBody3D {
pub:
	mass         f64  = 1.0
	inertia_diag Vec3 = Vec3{1.0, 1.0, 1.0}
pub mut:
	pos         Vec3
	vel         Vec3
	orientation Quaternion = Quaternion.identity()
	omega       Vec3
	t           f64
}

// validate checks positive mass/inertia and finite fields.
pub fn (b RigidBody3D) validate() ! {
	if !math.is_finite(b.mass) || b.mass <= 0.0 {
		return error('physics: RigidBody3D mass must be positive and finite')
	}
	if b.inertia_diag.x <= 0.0 || b.inertia_diag.y <= 0.0 || b.inertia_diag.z <= 0.0 {
		return error('physics: RigidBody3D inertia components must be positive')
	}
}

// step advances the 3D rigid body under world-frame `force_world` and body-frame `torque_body`.
pub fn (mut b RigidBody3D) step(force_world Vec3, torque_body Vec3, dt f64, kind IntegratorKind) ! {
	b.validate()!
	inv_m := 1.0 / b.mass
	ix := b.inertia_diag.x
	iy := b.inertia_diag.y
	iz := b.inertia_diag.z
	// State: [px, py, pz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
	state := [
		b.pos.x,
		b.pos.y,
		b.pos.z,
		b.orientation.w,
		b.orientation.x,
		b.orientation.y,
		b.orientation.z,
		b.vel.x,
		b.vel.y,
		b.vel.z,
		b.omega.x,
		b.omega.y,
		b.omega.z,
	]
	deriv := fn [inv_m, ix, iy, iz, force_world, torque_body] (_ f64, s []f64) ![]f64 {
		qw, qx, qy, qz := s[3], s[4], s[5], s[6]
		wx, wy, wz := s[10], s[11], s[12]
		// Quaternion kinematics: q_dot = 0.5 * q * (0, omega)
		dqw := -0.5 * (qx * wx + qy * wy + qz * wz)
		dqx := 0.5 * (qw * wx + qy * wz - qz * wy)
		dqy := 0.5 * (qw * wy - qx * wz + qz * wx)
		dqz := 0.5 * (qw * wz + qx * wy - qy * wx)
		// Euler rotational equations: I w_dot = tau - w x (I w)
		dwx := (torque_body.x - (iz - iy) * wy * wz) / ix
		dwy := (torque_body.y - (ix - iz) * wz * wx) / iy
		dwz := (torque_body.z - (iy - ix) * wx * wy) / iz
		return [
			s[7],
			s[8],
			s[9],
			dqw,
			dqx,
			dqy,
			dqz,
			force_world.x * inv_m,
			force_world.y * inv_m,
			force_world.z * inv_m,
			dwx,
			dwy,
			dwz,
		]
	}
	next := match kind {
		.rk4 {
			rk4_step(state, b.t, dt, deriv)!
		}
		.semi_implicit_euler {
			semi_implicit_euler_step(state, b.t, dt, [0, 1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12],
				deriv)!
		}
	}
	b.pos = Vec3{next[0], next[1], next[2]}
	q_raw := Quaternion{next[3], next[4], next[5], next[6]}
	b.orientation = q_raw.normalize()!
	b.vel = Vec3{next[7], next[8], next[9]}
	b.omega = Vec3{next[10], next[11], next[12]}
	b.t += dt
}

// diagnostics returns kinetic energy, linear momentum, and world-frame total angular momentum.
pub fn (b RigidBody3D) diagnostics() EnergyMomentumDiagnostics {
	ke_trans := 0.5 * b.mass * b.vel.dot(b.vel)
	ke_rot := 0.5 * (b.inertia_diag.x * b.omega.x * b.omega.x +
		b.inertia_diag.y * b.omega.y * b.omega.y + b.inertia_diag.z * b.omega.z * b.omega.z)
	p := b.vel.scale(b.mass)
	l_body := Vec3{
		x: b.inertia_diag.x * b.omega.x
		y: b.inertia_diag.y * b.omega.y
		z: b.inertia_diag.z * b.omega.z
	}
	l_spin_world := b.orientation.rotate_vec(l_body)
	l_total := b.pos.cross(p).add(l_spin_world)
	return EnergyMomentumDiagnostics{
		kinetic_energy:   ke_trans + ke_rot
		potential_energy: 0.0
		total_energy:     ke_trans + ke_rot
		linear_momentum:  p
		angular_momentum: l_total
	}
}
