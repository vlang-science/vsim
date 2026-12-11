module physics

import math
import vsl.ode

// IntegratorKind selects the fixed-step numerical integration scheme.
pub enum IntegratorKind {
	rk4
	semi_implicit_euler
}

// DerivFn computes the time derivative `dx/dt = f(t, x)` for fixed-step integrators.
pub type DerivFn = fn (t f64, state []f64) ![]f64

// validate_step_inputs verifies that `dt` and every element of `state` are finite and valid.
pub fn validate_step_inputs(state []f64, dt f64) ! {
	if state.len == 0 {
		return error('physics: state vector cannot be empty')
	}
	if !math.is_finite(dt) || dt <= 0.0 {
		return error('physics: dt must be finite and strictly positive')
	}
	for v in state {
		if !math.is_finite(v) {
			return error('physics: state contains non-finite value')
		}
	}
}

// rk4_step advances `state` from `t` to `t + dt` using classic 4th-order Runge-Kutta.
pub fn rk4_step(state []f64, t f64, dt f64, deriv DerivFn) ![]f64 {
	validate_step_inputs(state, dt)!
	if !math.is_finite(t) {
		return error('physics: time t must be finite')
	}
	n := state.len
	k1 := deriv(t, state)!
	if k1.len != n {
		return error('physics: derivative dimension mismatch in k1')
	}

	mut s2 := []f64{len: n}
	for i in 0 .. n {
		s2[i] = state[i] + 0.5 * dt * k1[i]
	}
	k2 := deriv(t + 0.5 * dt, s2)!
	if k2.len != n {
		return error('physics: derivative dimension mismatch in k2')
	}

	mut s3 := []f64{len: n}
	for i in 0 .. n {
		s3[i] = state[i] + 0.5 * dt * k2[i]
	}
	k3 := deriv(t + 0.5 * dt, s3)!
	if k3.len != n {
		return error('physics: derivative dimension mismatch in k3')
	}

	mut s4 := []f64{len: n}
	for i in 0 .. n {
		s4[i] = state[i] + dt * k3[i]
	}
	k4 := deriv(t + dt, s4)!
	if k4.len != n {
		return error('physics: derivative dimension mismatch in k4')
	}

	mut next := []f64{len: n}
	for i in 0 .. n {
		val := state[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
		if !math.is_finite(val) {
			return error('physics: rk4_step produced non-finite state')
		}
		next[i] = val
	}
	return next
}

// semi_implicit_euler_step updates velocity coordinates first, then advances position coordinates
// using the updated velocities (symplectic Euler-Cromer preservation for Hamiltonian systems).
pub fn semi_implicit_euler_step(state []f64, t f64, dt f64, pos_indices []int, vel_indices []int, deriv DerivFn) ![]f64 {
	validate_step_inputs(state, dt)!
	if !math.is_finite(t) {
		return error('physics: time t must be finite')
	}
	n := state.len
	for idx in pos_indices {
		if idx < 0 || idx >= n {
			return error('physics: pos index out of bounds')
		}
	}
	for idx in vel_indices {
		if idx < 0 || idx >= n {
			return error('physics: vel index out of bounds')
		}
	}

	d1 := deriv(t, state)!
	if d1.len != n {
		return error('physics: derivative dimension mismatch in velocity stage')
	}
	mut next := state.clone()
	for idx in vel_indices {
		v := state[idx] + dt * d1[idx]
		if !math.is_finite(v) {
			return error('physics: semi_implicit_euler_step produced non-finite velocity')
		}
		next[idx] = v
	}

	d2 := deriv(t + dt, next)!
	if d2.len != n {
		return error('physics: derivative dimension mismatch in position stage')
	}
	for idx in pos_indices {
		q := state[idx] + dt * d2[idx]
		if !math.is_finite(q) {
			return error('physics: semi_implicit_euler_step produced non-finite position')
		}
		next[idx] = q
	}
	return next
}

// integrate_ode_rk45 delegates continuous-time integration to `vsl.ode.solve_rk45`
// (adaptive Dormand-Prince 5(4)) for high-accuracy reference trajectories.
pub fn integrate_ode_rk45(t_start f64, t_end f64, initial_state []f64, f ode.ODEFunction, params []f64) ![]f64 {
	res := ode.solve_rk45(f, ode.RK45Params{
		t_start:         t_start
		t_end:           t_end
		initial_state:   initial_state
		function_params: params
		abs_tol:         1e-10
		rel_tol:         1e-8
	})!
	if res.status != .converged {
		return error('physics: vsl.ode.solve_rk45 did not converge (status: ${res.status})')
	}
	return res.state
}
