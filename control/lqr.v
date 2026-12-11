module control

import math
import vsl.la

// LQRConfig configures Discrete-Time Algebraic Riccati Equation (DARE) iteration.
@[params]
pub struct LQRConfig {
pub:
	max_iters int = 1000
	tol       f64 = 1e-10
	u_min     []f64
	u_max     []f64
}

// LQRController holds the infinite-horizon discrete-time LQR gain `K` and Riccati solution `P`.
pub struct LQRController {
pub:
	a          &la.Matrix[f64]
	b          &la.Matrix[f64]
	q          &la.Matrix[f64]
	r          &la.Matrix[f64]
	p          &la.Matrix[f64]
	k          &la.Matrix[f64]
	iterations int
	residual   f64
	u_min      []f64
	u_max      []f64
}

fn symmetrize_matrix(mut m la.Matrix[f64]) {
	for i in 0 .. m.m {
		for j in i + 1 .. m.n {
			avg := 0.5 * (m.get(i, j) + m.get(j, i))
			m.set(i, j, avg)
			m.set(j, i, avg)
		}
	}
}

fn invert_spd_matrix(m &la.Matrix[f64]) !&la.Matrix[f64] {
	if m.m != m.n || m.m == 0 {
		return error('control: matrix must be square and non-empty to invert')
	}
	mut inv := la.Matrix.new[f64](m.m, m.n)
	if m.m <= 3 {
		mut det := 0.0
		if m.m == 1 {
			det = m.get(0, 0)
			if math.abs(det) <= 1e-14 {
				return error('control: singular 1x1 matrix in Riccati update')
			}
			inv.set(0, 0, 1.0 / det)
			return inv
		}
		la.matrix_inv_small(mut inv, *m, 1e-14)
		return inv
	}
	mut m_copy := m.clone()
	la.matrix_inv(mut inv, mut m_copy, false)
	return inv
}

fn dare_step(a &la.Matrix[f64], b &la.Matrix[f64], q &la.Matrix[f64], r &la.Matrix[f64], p &la.Matrix[f64]) !(&la.Matrix[f64], &la.Matrix[f64]) {
	n := a.m
	m := b.n
	// PA = P * A (n x n)
	mut pa := la.Matrix.new[f64](n, n)
	la.matrix_matrix_mul(mut pa, 1.0, p, a)
	// ATPA = A^T * PA (n x n)
	mut atpa := la.Matrix.new[f64](n, n)
	la.matrix_tr_matrix_mul(mut atpa, 1.0, a, pa)

	// PB = P * B (n x m)
	mut pb := la.Matrix.new[f64](n, m)
	la.matrix_matrix_mul(mut pb, 1.0, p, b)
	// BTPB = B^T * PB (m x m)
	mut btpb := la.Matrix.new[f64](m, m)
	la.matrix_tr_matrix_mul(mut btpb, 1.0, b, pb)
	// S = R + B^T P B (m x m)
	mut s := la.Matrix.new[f64](m, m)
	la.matrix_add(mut s, 1.0, r, 1.0, btpb)
	symmetrize_matrix(mut s)
	s_inv := invert_spd_matrix(s)!

	// BTPA = B^T * PA (m x n)
	mut btpa := la.Matrix.new[f64](m, n)
	la.matrix_tr_matrix_mul(mut btpa, 1.0, b, pa)
	// K = S^-1 * B^T P A (m x n)
	mut k_mat := la.Matrix.new[f64](m, n)
	la.matrix_matrix_mul(mut k_mat, 1.0, s_inv, btpa)

	// ATPB = A^T * PB (n x m)
	mut atpb := la.Matrix.new[f64](n, m)
	la.matrix_tr_matrix_mul(mut atpb, 1.0, a, pb)
	// correction = ATPB * K (n x n)
	mut corr := la.Matrix.new[f64](n, n)
	la.matrix_matrix_mul(mut corr, 1.0, atpb, k_mat)

	// P_next = Q + ATPA - corr
	mut p_tmp := la.Matrix.new[f64](n, n)
	la.matrix_add(mut p_tmp, 1.0, q, 1.0, atpa)
	mut p_next := la.Matrix.new[f64](n, n)
	la.matrix_add(mut p_next, 1.0, p_tmp, -1.0, corr)
	symmetrize_matrix(mut p_next)
	return p_next, k_mat
}

// solve_discrete_lqr solves the discrete-time infinite-horizon LQR problem via DARE fixed-point iteration
// using `vsl.la` dense matrix operations.
pub fn solve_discrete_lqr(a &la.Matrix[f64], b &la.Matrix[f64], q &la.Matrix[f64], r &la.Matrix[f64], cfg LQRConfig) !LQRController {
	if a.m == 0 || a.m != a.n {
		return error('control: LQR A matrix must be non-empty square')
	}
	n := a.m
	m := b.n
	if b.m != n || m == 0 {
		return error('control: LQR B matrix dimensions do not match A')
	}
	if q.m != n || q.n != n {
		return error('control: LQR Q matrix must be ${n}x${n}')
	}
	if r.m != m || r.n != m {
		return error('control: LQR R matrix must be ${m}x${m}')
	}
	if cfg.max_iters <= 0 || !math.is_finite(cfg.tol) || cfg.tol <= 0.0 {
		return error('control: invalid LQR solver tolerances')
	}
	if (cfg.u_min.len > 0 && cfg.u_min.len != m) || (cfg.u_max.len > 0 && cfg.u_max.len != m) {
		return error('control: LQR saturation bounds must match control dimension ${m}')
	}

	mut p := q.clone()
	mut k_mat := la.Matrix.new[f64](m, n)
	mut max_diff := 1e30
	mut iters := 0
	for it in 0 .. cfg.max_iters {
		iters = it + 1
		p_next, k_next := dare_step(a, b, q, r, p)!
		max_diff = 0.0
		for idx in 0 .. n * n {
			val := p_next.data[idx]
			if !math.is_finite(val) {
				return error('control: DARE diverged with non-finite entry')
			}
			diff := math.abs(val - p.data[idx])
			if diff > max_diff {
				max_diff = diff
			}
		}
		p = p_next
		k_mat = k_next
		if max_diff < cfg.tol {
			break
		}
	}
	if max_diff >= cfg.tol {
		return error('control: DARE failed to converge within ${cfg.max_iters} iterations (residual=${max_diff})')
	}
	return LQRController{
		a:          a.clone()
		b:          b.clone()
		q:          q.clone()
		r:          r.clone()
		p:          p
		k:          k_mat
		iterations: iters
		residual:   max_diff
		u_min:      cfg.u_min.clone()
		u_max:      cfg.u_max.clone()
	}
}

// compute_action returns `u = -K * (state - target)` clamped to optional `[u_min, u_max]` bounds.
pub fn (c LQRController) compute_action(state []f64, target []f64) ![]f64 {
	n := c.a.m
	m := c.b.n
	if state.len != n || target.len != n {
		return error('control: state and target lengths must equal ${n}')
	}
	mut err := []f64{len: n}
	for i in 0 .. n {
		if !math.is_finite(state[i]) || !math.is_finite(target[i]) {
			return error('control: non-finite state or target in LQR compute_action')
		}
		err[i] = state[i] - target[i]
	}
	mut u := la.matrix_vector_mul(-1.0, c.k, err)
	for j in 0 .. m {
		if c.u_min.len == m && u[j] < c.u_min[j] {
			u[j] = c.u_min[j]
		}
		if c.u_max.len == m && u[j] > c.u_max[j] {
			u[j] = c.u_max[j]
		}
	}
	return u
}
