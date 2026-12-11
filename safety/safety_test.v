module safety

import math
import vsl.la
import vsim.control
import vsim.physics

fn cartpole_limits() SafetyLimits {
	return SafetyLimits{
		pos_min:    [-2.4, -0.20944]
		pos_max:    [2.4, 0.20944]
		vel_max:    [10.0, 10.0]
		torque_max: [20.0]
	}
}

fn test_safety_interlock_defaults_to_simulation_only() {
	limits := cartpole_limits()
	interlock := new_safety_interlock(limits)!
	assert interlock.mode == .simulation_only
	$if vsim_allow_hardware_actuation ? {
		assert hardware_opt_in_compiled() == true
	} $else {
		assert hardware_opt_in_compiled() == false
	}
}

fn test_lqr_cartpole_passes_envelope_and_produces_verified_certificate() {
	limits := cartpole_limits()
	cp := physics.CartPole{}
	ad, bd := cp.linearize_upright_discrete(0.02)!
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
	})!

	policy := fn [lqr] (obs []f64) ![]f64 {
		return lqr.compute_action(obs, [0.0, 0.0, 0.0, 0.0])
	}

	cert := verify_cartpole_envelope('cartpole-lqr', policy, limits, 5, 200, 42)!
	assert cert.passed == true
	assert cert.episodes_tested == 5
	assert cert.steps_tested == 1000
	verify_certificate(cert, limits)!
	assert cert.encode_json().contains('cartpole-lqr')
}

fn test_negative_unverified_controller_fails_envelope_and_is_rejected() {
	limits := cartpole_limits()
	zero_policy := fn (_ []f64) ![]f64 {
		return [0.0]
	}
	bad_cert := verify_cartpole_envelope('zero-unverified', zero_policy, limits, 3, 200, 11)!
	assert bad_cert.passed == false
	if _ := verify_certificate(bad_cert, limits) {
		assert false, 'expected verify_certificate to reject failed certificate'
	}
}

fn test_negative_forged_certificate_checksum_is_rejected() {
	limits := cartpole_limits()
	forged := ValidationCertificate{
		certificate_id:   'forged-1'
		controller_name:  'unverified-rl'
		environment_name: 'CartPole-v1'
		passed:           true
		episodes_tested:  5
		steps_tested:     1000
		max_abs_position: 0.1
		max_abs_velocity: 0.2
		max_abs_torque:   5.0
		envelope_margin:  0.1
		issued_unix:      1700000000
		checksum:         '0000deadbeef'
	}
	if _ := verify_certificate(forged, limits) {
		assert false, 'expected verify_certificate to reject forged checksum'
	}
}

fn test_negative_default_build_refuses_hardware_actuation_even_with_valid_cert() {
	limits := cartpole_limits()
	cp := physics.CartPole{}
	ad, bd := cp.linearize_upright_discrete(0.02)!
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
	})!
	policy := fn [lqr] (obs []f64) ![]f64 {
		return lqr.compute_action(obs, [0.0, 0.0, 0.0, 0.0])
	}
	cert := verify_cartpole_envelope('cartpole-lqr', policy, limits, 3, 200, 7)!

	mut interlock := new_safety_interlock(limits)!
	mut sink := MockHardwareSink{}

	$if vsim_allow_hardware_actuation ? {
		// Even in opt-in build, actuate_hardware refuses while mode is simulation_only
		if _ := interlock.actuate_hardware(mut sink, cert, [0.0, 0.0], [0.0, 0.0], [1.0]) {
			assert false, 'expected actuate_hardware to refuse before request_hardware_mode'
		}
		assert sink.sent_commands.len == 0

		// Opt-in succeeds ONLY with a verified passing certificate and valid bounds
		interlock.request_hardware_mode(cert)!
		assert interlock.mode == .hardware_hil_opt_in
		res := interlock.actuate_hardware(mut sink, cert, [0.0, 0.0], [0.0, 0.0], [1.0])!
		assert res.dispatched == true
		assert sink.sent_commands.len == 1

		// Out-of-bounds torque still rejected even when authorized
		if _ := interlock.actuate_hardware(mut sink, cert, [0.0, 0.0], [0.0, 0.0], [99.0]) {
			assert false, 'expected out-of-bounds torque rejection in HIL mode'
		}
	} $else {
		// 1. Refuses request_hardware_mode in default simulation-only build
		if _ := interlock.request_hardware_mode(cert) {
			assert false, 'expected request_hardware_mode to refuse in simulation-only default build'
		}
		assert interlock.mode == .simulation_only

		// 2. Refuses actuate_hardware even when passing a valid certificate
		if _ := interlock.actuate_hardware(mut sink, cert, [0.0, 0.0], [0.0, 0.0], [1.0]) {
			assert false, 'expected actuate_hardware to refuse in simulation-only default build'
		}
		assert sink.sent_commands.len == 0
		assert interlock.violation_count >= 2
	}
}

fn test_negative_bounds_and_non_finite_rejection() {
	limits := cartpole_limits()
	mut interlock := new_safety_interlock(limits)!

	// Valid step passes
	ok := interlock.check_simulation_step([0.1, 0.05], [0.5, -0.3], [4.0])!
	assert ok == [4.0]

	// Position out of bounds fails
	if _ := interlock.check_simulation_step([3.0, 0.0], [0.0, 0.0], [1.0]) {
		assert false, 'expected position violation error'
	}

	// Velocity out of bounds fails
	if _ := interlock.check_simulation_step([0.0, 0.0], [15.0, 0.0], [1.0]) {
		assert false, 'expected velocity violation error'
	}

	// Torque out of bounds fails when clamp_torque == false
	if _ := interlock.check_simulation_step([0.0, 0.0], [0.0, 0.0], [25.0]) {
		assert false, 'expected torque violation error'
	}

	// NaN torque fails
	if _ := interlock.check_simulation_step([0.0, 0.0], [0.0, 0.0], [math.nan()]) {
		assert false, 'expected NaN rejection'
	}
}
