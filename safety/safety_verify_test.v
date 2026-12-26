module safety

import x.verify

// GateModelState models the finite state machine of VSim's SafetyInterlock hardware gate.
struct GateModelState {
mut:
	opt_in_compiled      bool
	mode                 DeploymentMode
	has_valid_cert       bool
	bounds_ok            bool
	clamp_torque         bool
	dispatched           bool
	dispatched_when_safe bool
}

enum GateAction {
	// Simulation-only and HIL lifecycle actions
	load_invalid_cert
	load_valid_cert
	clear_cert
	set_bounds_ok
	set_bounds_violation
	toggle_clamp_torque
	request_hil_with_current_cert
	attempt_actuate_no_cert
	attempt_actuate_with_current_cert
	reset_to_simulation_only
}

fn all_gate_actions(_ GateModelState) []GateAction {
	return [
		GateAction.load_invalid_cert,
		.load_valid_cert,
		.clear_cert,
		.set_bounds_ok,
		.set_bounds_violation,
		.toggle_clamp_torque,
		.request_hil_with_current_cert,
		.attempt_actuate_no_cert,
		.attempt_actuate_with_current_cert,
		.reset_to_simulation_only,
	]
}

fn gate_state_key(s GateModelState) string {
	return '${s.opt_in_compiled}|${int(s.mode)}|${s.has_valid_cert}|${s.bounds_ok}|${s.clamp_torque}|${s.dispatched}|${s.dispatched_when_safe}'
}

// gate_step faithfully models SafetyInterlock.request_hardware_mode and actuate_hardware.
fn gate_step(s GateModelState, a GateAction) ?GateModelState {
	mut n := s
	n.dispatched = false
	n.dispatched_when_safe = false
	match a {
		.load_invalid_cert {
			n.has_valid_cert = false
		}
		.load_valid_cert {
			n.has_valid_cert = true
		}
		.clear_cert {
			n.has_valid_cert = false
		}
		.set_bounds_ok {
			n.bounds_ok = true
		}
		.set_bounds_violation {
			n.bounds_ok = false
		}
		.toggle_clamp_torque {
			n.clamp_torque = !n.clamp_torque
		}
		.request_hil_with_current_cert {
			if !s.opt_in_compiled || !s.has_valid_cert {
				n.mode = .simulation_only
			} else {
				n.mode = .hardware_hil_opt_in
			}
		}
		.attempt_actuate_no_cert {
			if !s.opt_in_compiled {
				n.mode = .simulation_only
			}
			// Missing certificate is always refused in both builds.
		}
		.attempt_actuate_with_current_cert {
			if !s.opt_in_compiled {
				n.mode = .simulation_only
			} else if s.mode == .hardware_hil_opt_in && s.has_valid_cert && s.bounds_ok {
				n.dispatched = true
				n.dispatched_when_safe = true
			}
		}
		.reset_to_simulation_only {
			n.mode = .simulation_only
		}
	}
	return n
}

fn check_default_sim_only_invariants(s GateModelState) []string {
	mut violations := []string{}
	if s.mode != .simulation_only {
		violations << 'default simulation-only build entered hardware_hil_opt_in mode'
	}
	if s.dispatched {
		violations << 'default simulation-only build dispatched a hardware command'
	}
	return violations
}

fn check_hil_opt_in_invariants(s GateModelState) []string {
	mut violations := []string{}
	if s.dispatched {
		if !s.opt_in_compiled {
			violations << 'dispatched without compile-time opt-in'
		}
		if s.mode != .hardware_hil_opt_in {
			violations << 'dispatched while in simulation_only mode'
		}
		if !s.has_valid_cert {
			violations << 'dispatched without verified ValidationCertificate'
		}
		if !s.bounds_ok {
			violations << 'dispatched with out-of-bounds state or torque'
		}
		if !s.dispatched_when_safe {
			violations << 'dispatched without passing safety checks'
		}
	}
	return violations
}

fn test_verify_default_simulation_only_safety_gate_invariants() {
	model := verify.Model[GateModelState, GateAction]{
		init:    fn () GateModelState {
			return GateModelState{
				opt_in_compiled: false
				mode:            .simulation_only
			}
		}
		actions: all_gate_actions
		step:    gate_step
		key:     gate_state_key
		check:   check_default_sim_only_invariants
	}
	proof := verify.explore(model, verify.Options{
		max_states: 10_000
		max_depth:  100
		deadlock:   true
	})
	proof.assert_proved()
	assert proof.stats.states > 0

	// Mutation gate: a broken default build that allows HIL mode or dispatch must be killed.
	broken_allow_hil := fn (s GateModelState, a GateAction) ?GateModelState {
		mut n := gate_step(s, a)?
		if a == .request_hil_with_current_cert && s.has_valid_cert {
			n.mode = .hardware_hil_opt_in
		}
		return n
	}
	broken_allow_dispatch := fn (s GateModelState, a GateAction) ?GateModelState {
		mut n := gate_step(s, a)?
		if a == .attempt_actuate_with_current_cert && s.has_valid_cert && s.bounds_ok {
			n.dispatched = true
		}
		return n
	}
	mutants := [
		verify.mutate_step(model, 'default build allows hardware_hil_opt_in', broken_allow_hil),
		verify.mutate_step(model, 'default build allows hardware dispatch', broken_allow_dispatch),
	]
	report := verify.breaks(mutants, verify.Options{
		max_states: 10_000
		deadlock:   true
	})
	report.assert_all_killed()
}

fn test_verify_hil_opt_in_safety_gate_invariants() {
	model := verify.Model[GateModelState, GateAction]{
		init:    fn () GateModelState {
			return GateModelState{
				opt_in_compiled: true
				mode:            .simulation_only
			}
		}
		actions: all_gate_actions
		step:    gate_step
		key:     gate_state_key
		check:   check_hil_opt_in_invariants
	}
	proof := verify.explore(model, verify.Options{
		max_states: 10_000
		max_depth:  100
		deadlock:   true
	})
	proof.assert_proved()
	assert proof.stats.states > 0

	// Mutation gate: bypassing mode, certificate, or bounds checks must be killed.
	skip_cert_check := fn (s GateModelState, a GateAction) ?GateModelState {
		mut n := gate_step(s, a)?
		if a == .attempt_actuate_no_cert && s.mode == .hardware_hil_opt_in && s.bounds_ok {
			n.dispatched = true
		}
		return n
	}
	skip_bounds_check := fn (s GateModelState, a GateAction) ?GateModelState {
		mut n := gate_step(s, a)?
		if a == .attempt_actuate_with_current_cert && s.mode == .hardware_hil_opt_in
			&& s.has_valid_cert {
			n.dispatched = true
		}
		return n
	}
	skip_mode_check := fn (s GateModelState, a GateAction) ?GateModelState {
		mut n := gate_step(s, a)?
		if a == .attempt_actuate_with_current_cert && s.has_valid_cert && s.bounds_ok {
			n.dispatched = true
		}
		return n
	}
	mutants := [
		verify.mutate_step(model, 'HIL build skips certificate check', skip_cert_check),
		verify.mutate_step(model, 'HIL build skips bounds check', skip_bounds_check),
		verify.mutate_step(model, 'HIL build skips mode check', skip_mode_check),
	]
	report := verify.breaks(mutants, verify.Options{
		max_states: 10_000
		deadlock:   true
	})
	report.assert_all_killed()
}
