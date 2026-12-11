module control

import math
import vsl.la

// MPCConfig configures a box-constrained finite-horizon linear Model Predictive Controller.
@[params]
pub struct MPCConfig {
pub:
	horizon   int = 15
	u_min     []f64
	u_max     []f64
	max_iters int = 80
	tol       f64 = 1e-6
}

// MPCSolution holds the optimal control trajectory, first-step action, cost, and solver diagnostics.
pub struct MPCSolution {
pub:
	u_sequence   [][]f64
	first_action []f64
	cost         f64
	initial_cost f64
	iterations   int
	grad_norm    f64
}

// MPCController solves box-constrained linear-quadratic finite-horizon MPC via discrete-time
// adjoint gradients and Armijo backtracking projected gradient descent.
pub struct MPCController {
pub:
	a   &la.Matrix[f64]
	b   &la.Matrix[f64]
	q   &la.Matrix[f64]
	r   &la.Matrix[f64]
	qf  &la.Matrix[f64]
	cfg MPCConfig
mut:
	warm_u [][]f64
}

// new_mpc validates dimensions and constraints and constructs an `MPCController`.
pub fn new_mpc(a &la.Matrix[f64], b &la.Matrix[f64], q &la.Matrix[f64], r &la.Matrix[f64], qf &la.Matrix[f64], cfg MPCConfig) !MPCController {
	if a.m == 0 || a.m != a.n {
		return error('control: MPC A matrix must be non-empty square')
	}
	n := a.m
	m := b.n
	if b.m != n || m == 0 {
		return error('control: MPC B matrix dimensions do not match A')
	}
	if q.m != n || q.n != n || qf.m != n || qf.n != n {
		return error('control: MPC Q and Qf matrices must be ${n}x${n}')
	}
	if r.m != m || r.n != m {
		return error('control: MPC R matrix must be ${m}x${m}')
	}
	if cfg.horizon <= 0 || cfg.max_iters <= 0 {
		return error('control: MPC horizon and max_iters must be positive')
	}
	if (cfg.u_min.len > 0 && cfg.u_min.len != m) || (cfg.u_max.len > 0 && cfg.u_max.len != m) {
		return error('control: MPC u_min/u_max must match control dimension ${m}')
	}
	if cfg.u_min.len == m && cfg.u_max.len == m {
		for j in 0 .. m {
			if cfg.u_min[j] > cfg.u_max[j] {
				return error('control: MPC u_min[${j}] exceeds u_max[${j}]')
			}
		}
	}
	return MPCController{
		a:      a.clone()
		b:      b.clone()
		q:      q.clone()
		r:      r.clone()
		qf:     qf.clone()
		cfg:    cfg
		warm_u: [][]f64{len: cfg.horizon, init: []f64{len: m}}
	}
}

fn clamp_action_vec(u []f64, u_min []f64, u_max []f64) []f64 {
	mut out := u.clone()
	for j in 0 .. out.len {
		if u_min.len == out.len && out[j] < u_min[j] {
			out[j] = u_min[j]
		}
		if u_max.len == out.len && out[j] > u_max[j] {
			out[j] = u_max[j]
		}
	}
	return out
}

fn quad_form(mat &la.Matrix[f64], v []f64) f64 {
	mv := la.matrix_vector_mul(1.0, mat, v)
	return la.vector_dot(v, mv)
}

fn (c MPCController) rollout_cost_and_grad(x0 []f64, x_ref []f64, u_seq [][]f64) (f64, [][]f64) {
	h := c.cfg.horizon
	n := c.a.m
	m := c.b.n
	mut xs := [][]f64{cap: h + 1}
	xs << x0.clone()
	mut cost := 0.0
	for k in 0 .. h {
		mut err := []f64{len: n}
		for i in 0 .. n {
			err[i] = xs[k][i] - x_ref[i]
		}
		cost += quad_form(c.q, err) + quad_form(c.r, u_seq[k])
		ax := la.matrix_vector_mul(1.0, c.a, xs[k])
		bu := la.matrix_vector_mul(1.0, c.b, u_seq[k])
		mut x_next := []f64{len: n}
		for i in 0 .. n {
			x_next[i] = ax[i] + bu[i]
		}
		xs << x_next
	}
	mut err_f := []f64{len: n}
	for i in 0 .. n {
		err_f[i] = xs[h][i] - x_ref[i]
	}
	cost += quad_form(c.qf, err_f)

	// Discrete-time adjoint backward pass:
	// lambda_H = 2 * Qf * (x_H - x_ref)
	// grad_u[k] = 2 * R * u[k] + B^T * lambda_{k+1}
	// lambda_k = 2 * Q * (x_k - x_ref) + A^T * lambda_{k+1}
	mut lam := la.matrix_vector_mul(2.0, c.qf, err_f)
	mut grads := [][]f64{len: h, init: []f64{len: m}}
	for k := h - 1; k >= 0; k-- {
		bt_lam := la.matrix_tr_vector_mul(1.0, c.b, lam)
		two_ru := la.matrix_vector_mul(2.0, c.r, u_seq[k])
		for j in 0 .. m {
			grads[k][j] = two_ru[j] + bt_lam[j]
		}
		if k > 0 {
			mut err_k := []f64{len: n}
			for i in 0 .. n {
				err_k[i] = xs[k][i] - x_ref[i]
			}
			two_qerr := la.matrix_vector_mul(2.0, c.q, err_k)
			at_lam := la.matrix_tr_vector_mul(1.0, c.a, lam)
			for i in 0 .. n {
				lam[i] = two_qerr[i] + at_lam[i]
			}
		}
	}
	return cost, grads
}

fn (c MPCController) riccati_feasible_init(x0 []f64, x_ref []f64) ![][]f64 {
	h := c.cfg.horizon
	n := c.a.m
	m := c.b.n

	// d = A * x_ref - x_ref
	ax_ref := la.matrix_vector_mul(1.0, c.a, x_ref)
	mut d := []f64{len: n}
	for i in 0 .. n {
		d[i] = ax_ref[i] - x_ref[i]
	}

	mut p := c.qf.clone()
	mut p_vec := []f64{len: n}
	mut ks := []&la.Matrix[f64]{len: h, init: la.Matrix.new[f64](m, n)}
	mut k_ffs := [][]f64{len: h, init: []f64{len: m}}

	for k := h - 1; k >= 0; k-- {
		mut pa := la.Matrix.new[f64](n, n)
		la.matrix_matrix_mul(mut pa, 1.0, p, c.a)
		mut atpa := la.Matrix.new[f64](n, n)
		la.matrix_tr_matrix_mul(mut atpa, 1.0, c.a, pa)

		mut pb := la.Matrix.new[f64](n, m)
		la.matrix_matrix_mul(mut pb, 1.0, p, c.b)
		mut btpb := la.Matrix.new[f64](m, m)
		la.matrix_tr_matrix_mul(mut btpb, 1.0, c.b, pb)
		mut quu := la.Matrix.new[f64](m, m)
		la.matrix_add(mut quu, 1.0, c.r, 1.0, btpb)
		symmetrize_matrix(mut quu)
		quu_inv := invert_spd_matrix(quu)!

		mut qux := la.Matrix.new[f64](m, n)
		la.matrix_tr_matrix_mul(mut qux, 1.0, c.b, pa)
		mut k_mat := la.Matrix.new[f64](m, n)
		la.matrix_matrix_mul(mut k_mat, 1.0, quu_inv, qux)
		ks[k] = k_mat

		pd := la.matrix_vector_mul(1.0, p, d)
		mut pd_p := []f64{len: n}
		for i in 0 .. n {
			pd_p[i] = pd[i] + p_vec[i]
		}
		qu := la.matrix_tr_vector_mul(1.0, c.b, pd_p)
		k_ff := la.matrix_vector_mul(1.0, quu_inv, qu)
		k_ffs[k] = k_ff

		mut qxu_k := la.Matrix.new[f64](n, n)
		la.matrix_tr_matrix_mul(mut qxu_k, 1.0, qux, k_mat)
		mut p_tmp := la.Matrix.new[f64](n, n)
		la.matrix_add(mut p_tmp, 1.0, c.q, 1.0, atpa)
		mut p_prev := la.Matrix.new[f64](n, n)
		la.matrix_add(mut p_prev, 1.0, p_tmp, -1.0, qxu_k)
		symmetrize_matrix(mut p_prev)
		p = p_prev

		at_pdp := la.matrix_tr_vector_mul(1.0, c.a, pd_p)
		qxu_kff := la.matrix_tr_vector_mul(1.0, qux, k_ff)
		for i in 0 .. n {
			p_vec[i] = at_pdp[i] - qxu_kff[i]
		}
	}

	mut u_seq := [][]f64{cap: h}
	mut x := x0.clone()
	for k in 0 .. h {
		mut err := []f64{len: n}
		for i in 0 .. n {
			err[i] = x[i] - x_ref[i]
		}
		k_err := la.matrix_vector_mul(-1.0, ks[k], err)
		mut uk := []f64{len: m}
		for j in 0 .. m {
			uk[j] = k_err[j] - k_ffs[k][j]
		}
		uk_clamped := clamp_action_vec(uk, c.cfg.u_min, c.cfg.u_max)
		u_seq << uk_clamped
		ax := la.matrix_vector_mul(1.0, c.a, x)
		bu := la.matrix_vector_mul(1.0, c.b, uk_clamped)
		mut x_next := []f64{len: n}
		for i in 0 .. n {
			x_next[i] = ax[i] + bu[i]
		}
		x = x_next.clone()
	}
	return u_seq
}

// solve computes the constrained finite-horizon optimal control sequence from `x0` toward `x_ref`.
pub fn (mut c MPCController) solve(x0 []f64, x_ref []f64) !MPCSolution {
	n := c.a.m
	m := c.b.n
	h := c.cfg.horizon
	if x0.len != n || x_ref.len != n {
		return error('control: MPC x0 and x_ref must have length ${n}')
	}
	for i in 0 .. n {
		if !math.is_finite(x0[i]) || !math.is_finite(x_ref[i]) {
			return error('control: non-finite MPC state or reference')
		}
	}

	riccati_u := c.riccati_feasible_init(x0, x_ref)!
	mut warm_cand := [][]f64{cap: h}
	for k in 0 .. h {
		warm_cand << clamp_action_vec(c.warm_u[k], c.cfg.u_min, c.cfg.u_max)
	}

	ric_cost, ric_grads := c.rollout_cost_and_grad(x0, x_ref, riccati_u)
	warm_cost, warm_grads := c.rollout_cost_and_grad(x0, x_ref, warm_cand)
	mut u_seq := if ric_cost <= warm_cost { riccati_u.clone() } else { warm_cand.clone() }
	mut cost := if ric_cost <= warm_cost { ric_cost } else { warm_cost }
	mut grads := if ric_cost <= warm_cost { ric_grads.clone() } else { warm_grads.clone() }
	initial_cost := math.max(ric_cost, warm_cost)
	mut step := 0.1
	mut pg_norm := 0.0
	mut iters := 0

	for it in 0 .. c.cfg.max_iters {
		iters = it + 1
		mut accepted := false
		mut trial_step := step
		for _ in 0 .. 24 {
			mut cand := [][]f64{cap: h}
			mut diff_sq := 0.0
			for k in 0 .. h {
				mut uk := []f64{len: m}
				for j in 0 .. m {
					uk[j] = u_seq[k][j] - trial_step * grads[k][j]
				}
				uk_proj := clamp_action_vec(uk, c.cfg.u_min, c.cfg.u_max)
				for j in 0 .. m {
					d := uk_proj[j] - u_seq[k][j]
					diff_sq += d * d
				}
				cand << uk_proj
			}
			pg_norm = math.sqrt(diff_sq) / math.max(trial_step, 1e-12)
			if diff_sq <= 1e-24 {
				accepted = true
				break
			}
			cand_cost, cand_grads := c.rollout_cost_and_grad(x0, x_ref, cand)
			if cand_cost <= cost - 1e-4 * diff_sq / trial_step {
				u_seq = cand.clone()
				cost = cand_cost
				grads = cand_grads.clone()
				step = math.min(trial_step * 1.25, 1.0)
				accepted = true
				break
			}
			trial_step *= 0.5
		}
		if !accepted || pg_norm < c.cfg.tol {
			break
		}
	}

	// Shift warm-start buffer by 1 step for receding-horizon reuse
	for k in 0 .. h - 1 {
		c.warm_u[k] = u_seq[k + 1].clone()
	}
	c.warm_u[h - 1] = u_seq[h - 1].clone()

	return MPCSolution{
		u_sequence:   u_seq
		first_action: u_seq[0].clone()
		cost:         cost
		initial_cost: initial_cost
		iterations:   iters
		grad_norm:    pg_norm
	}
}

// reset_warm_start zeroes the internal warm-start control sequence.
pub fn (mut c MPCController) reset_warm_start() {
	m := c.b.n
	for k in 0 .. c.cfg.horizon {
		c.warm_u[k] = []f64{len: m}
	}
}
