module main

import vsl.la
import vsim.control
import vsim.physics
import vsim.safety

fn main() {
	dt := 0.02
	mut cp := physics.CartPole{
		x:         0.3
		x_dot:     0.0
		theta:     0.2
		theta_dot: -0.05
	}
	ad, bd := cp.linearize_upright_discrete(dt) or { panic(err) }
	q := la.Matrix.deep2([
		[1.0, 0.0, 0.0, 0.0],
		[0.0, 0.1, 0.0, 0.0],
		[0.0, 0.0, 20.0, 0.0],
		[0.0, 0.0, 0.0, 2.0],
	])
	r := la.Matrix.deep2([[0.1]])

	lqr := control.solve_discrete_lqr(ad, bd, q, r, control.LQRConfig{
		u_min: [-20.0]
		u_max: [20.0]
	}) or { panic(err) }

	target := [0.0, 0.0, 0.0, 0.0]
	for _ in 0 .. 250 {
		u := lqr.compute_action(cp.state(), target) or { panic(err) }
		cp.step(u[0], dt, .rk4) or { panic(err) }
	}
	println('CartPole LQR final state: x=${cp.x:.4f}, theta=${cp.theta:.6f} rad')

	limits := safety.SafetyLimits{
		pos_min:    [-2.4, -0.20944]
		pos_max:    [2.4, 0.20944]
		vel_max:    [10.0, 10.0]
		torque_max: [20.0]
	}
	policy := fn [lqr] (obs []f64) ![]f64 {
		return lqr.compute_action(obs, [0.0, 0.0, 0.0, 0.0])
	}
	cert := safety.verify_cartpole_envelope('cartpole-lqr', policy, limits, 5, 200, 42) or {
		panic(err)
	}
	println('Safety envelope certificate passed=${cert.passed}, margin=${cert.envelope_margin:.4f}')

	mut interlock := safety.new_safety_interlock(limits) or { panic(err) }
	mut sink := safety.MockHardwareSink{}
	if _ := interlock.actuate_hardware(mut sink, cert, [cp.x, cp.theta], [cp.x_dot, cp.theta_dot],
		[0.0])
	{
		panic('expected hardware actuation to be blocked in simulation-only default build')
	} else {
		println('Hard safety gate verified: ${err.msg()}')
	}
}
