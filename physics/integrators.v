module physics

import math
import simd
import vsl.ode

// IntegratorKind selects the fixed-step numerical integration scheme.
pub enum IntegratorKind {
	rk4
	semi_implicit_euler
}

// DerivFn computes the time derivative `dx/dt = f(t, x)` for fixed-step integrators.
pub type DerivFn = fn (t f64, state []f64) ![]f64

// DerivIntoFn writes the time derivative `dx/dt = f(t, x)` into `deriv_out`
// without allocating on the heap.
pub type DerivIntoFn = fn (t f64, state []f64, mut deriv_out []f64) !

// StepMark records the watermark of a `StepArena` for O(1) rewind.
pub struct StepMark {
	f64_wm       int
	overflow_len int
}

// StepArena is a Blood-inspired watermarked bump scratch arena for zero-alloc
// numerical integration steps. Pre-allocated primary storage serves stage
// vectors in O(1); overflow spikes chain separate slabs so active stage slices
// remain valid, and `reset` promotes peak capacity for subsequent steps.
pub struct StepArena {
mut:
	buf          []f64
	wm           int
	peak         int
	overflow     [][]f64
	growth_count int
}

// StepArena.new allocates a step scratch arena with initial `f64` capacity `cap`.
pub fn StepArena.new(cap int) !StepArena {
	if cap < 0 {
		return error('physics: StepArena capacity must be non-negative')
	}
	return StepArena{
		buf: if cap > 0 { []f64{len: cap} } else { []f64{} }
	}
}

// mark saves the current arena watermark for a matching `rewind`.
@[inline]
pub fn (s &StepArena) mark() StepMark {
	return StepMark{
		f64_wm:       s.wm
		overflow_len: s.overflow.len
	}
}

// rewind restores the arena watermark to `m` in O(1).
@[inline]
pub fn (mut s StepArena) rewind(m StepMark) {
	if m.f64_wm >= 0 && m.f64_wm <= s.wm {
		s.wm = m.f64_wm
	}
	if m.overflow_len >= 0 && m.overflow_len < s.overflow.len {
		s.overflow.trim(m.overflow_len)
	}
}

// reset rewinds the arena to zero and promotes any overflow peak into the
// primary buffer so subsequent steps allocate zero heap memory.
pub fn (mut s StepArena) reset() {
	if s.peak > s.buf.len {
		s.buf = []f64{len: s.peak}
	}
	s.wm = 0
	s.overflow.clear()
}

// alloc_f64 returns a scratch `[]f64` slice of length `count`.
@[inline]
pub fn (mut s StepArena) alloc_f64(count int) ![]f64 {
	if count < 0 {
		return error('physics: StepArena.alloc_f64 count must be non-negative')
	}
	if count == 0 {
		return []f64{}
	}
	if s.wm + count <= s.buf.len {
		start := s.wm
		end := start + count
		s.wm = end
		if end > s.peak {
			s.peak = end
		}
		return s.buf[start..end]
	}
	s.growth_count++
	if s.wm + count > s.peak {
		s.peak = s.wm + count
	}
	s.overflow << []f64{len: count}
	return s.overflow[s.overflow.len - 1]
}

// growth_count returns how many overflow allocations occurred beyond the primary slab.
pub fn (s &StepArena) growth_count() int {
	return s.growth_count
}

// peak returns the peak `f64` watermark observed by this arena.
pub fn (s &StepArena) peak() int {
	return s.peak
}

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

@[direct_array_access]
fn rk4_stage_f64(mut dst []f64, state []f64, k []f64, scale f64) {
	n := state.len
	s_vec := simd.splat_f64x4(scale)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		st := simd.load_f64x4_at(state, i)
		kv := simd.load_f64x4_at(k, i)
		kv.mul_add(s_vec, st).store_at(mut dst, i)
	}
	for ; i < n; i++ {
		dst[i] = state[i] + scale * k[i]
	}
}

@[direct_array_access]
fn rk4_combine_f64(mut dst []f64, state []f64, k1 []f64, k2 []f64, k3 []f64, k4 []f64, h6 f64) {
	n := state.len
	two := simd.splat_f64x4(2.0)
	h6_vec := simd.splat_f64x4(h6)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		st := simd.load_f64x4_at(state, i)
		v1 := simd.load_f64x4_at(k1, i)
		v2 := simd.load_f64x4_at(k2, i)
		v3 := simd.load_f64x4_at(k3, i)
		v4 := simd.load_f64x4_at(k4, i)
		sum_k := v1 + (v2 + v3) * two + v4
		sum_k.mul_add(h6_vec, st).store_at(mut dst, i)
	}
	for ; i < n; i++ {
		dst[i] = state[i] + h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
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
	rk4_stage_f64(mut s2, state, k1, 0.5 * dt)
	k2 := deriv(t + 0.5 * dt, s2)!
	if k2.len != n {
		return error('physics: derivative dimension mismatch in k2')
	}

	mut s3 := []f64{len: n}
	rk4_stage_f64(mut s3, state, k2, 0.5 * dt)
	k3 := deriv(t + 0.5 * dt, s3)!
	if k3.len != n {
		return error('physics: derivative dimension mismatch in k3')
	}

	mut s4 := []f64{len: n}
	rk4_stage_f64(mut s4, state, k3, dt)
	k4 := deriv(t + dt, s4)!
	if k4.len != n {
		return error('physics: derivative dimension mismatch in k4')
	}

	mut next := []f64{len: n}
	rk4_combine_f64(mut next, state, k1, k2, k3, k4, dt / 6.0)
	for val in next {
		if !math.is_finite(val) {
			return error('physics: rk4_step produced non-finite state')
		}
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

// rk4_step_into advances `state` from `t` to `t + dt` into `next` using classic
// 4th-order Runge-Kutta and `arena` scratch buffers with zero heap allocations
// once `arena` holds at least `7 * state.len` elements.
@[direct_array_access]
pub fn rk4_step_into(mut arena StepArena, state []f64, mut next []f64, t f64, dt f64, deriv DerivIntoFn) ! {
	validate_step_inputs(state, dt)!
	if !math.is_finite(t) {
		return error('physics: time t must be finite')
	}
	n := state.len
	if next.len != n {
		return error('physics: next state length ${next.len} does not match state length ${n}')
	}
	mark := arena.mark()
	defer {
		arena.rewind(mark)
	}
	mut k1 := arena.alloc_f64(n)!
	mut k2 := arena.alloc_f64(n)!
	mut k3 := arena.alloc_f64(n)!
	mut k4 := arena.alloc_f64(n)!
	mut s2 := arena.alloc_f64(n)!
	mut s3 := arena.alloc_f64(n)!
	mut s4 := arena.alloc_f64(n)!

	deriv(t, state, mut k1)!
	rk4_stage_f64(mut s2, state, k1, 0.5 * dt)
	deriv(t + 0.5 * dt, s2, mut k2)!
	rk4_stage_f64(mut s3, state, k2, 0.5 * dt)
	deriv(t + 0.5 * dt, s3, mut k3)!
	rk4_stage_f64(mut s4, state, k3, dt)
	deriv(t + dt, s4, mut k4)!

	rk4_combine_f64(mut next, state, k1, k2, k3, k4, dt / 6.0)
	for val in next {
		if !math.is_finite(val) {
			return error('physics: rk4_step_into produced non-finite state')
		}
	}
}

// semi_implicit_euler_step_into advances `state` into `next` using symplectic
// semi-implicit Euler and `arena` scratch buffers with zero heap allocations
// once `arena` holds at least `2 * state.len` elements.
@[direct_array_access]
pub fn semi_implicit_euler_step_into(mut arena StepArena, state []f64, mut next []f64, t f64, dt f64, pos_indices []int, vel_indices []int, deriv DerivIntoFn) ! {
	validate_step_inputs(state, dt)!
	if !math.is_finite(t) {
		return error('physics: time t must be finite')
	}
	n := state.len
	if next.len != n {
		return error('physics: next state length ${next.len} does not match state length ${n}')
	}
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
	mark := arena.mark()
	defer {
		arena.rewind(mark)
	}
	mut d1 := arena.alloc_f64(n)!
	mut d2 := arena.alloc_f64(n)!

	deriv(t, state, mut d1)!
	for i in 0 .. n {
		next[i] = state[i]
	}
	for idx in vel_indices {
		v := state[idx] + dt * d1[idx]
		if !math.is_finite(v) {
			return error('physics: semi_implicit_euler_step_into produced non-finite velocity')
		}
		next[idx] = v
	}

	deriv(t + dt, next, mut d2)!
	for idx in pos_indices {
		q := state[idx] + dt * d2[idx]
		if !math.is_finite(q) {
			return error('physics: semi_implicit_euler_step_into produced non-finite position')
		}
		next[idx] = q
	}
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
