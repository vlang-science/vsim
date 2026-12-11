module safety

// hardware_opt_in_compiled returns true only when compiled with `-d vsim_allow_hardware_actuation`.
pub fn hardware_opt_in_compiled() bool {
	return true
}

fn hardware_gate_dispatch(mut s SafetyInterlock, mut sink HardwareSink, cert ?ValidationCertificate, positions []f64, velocities []f64, torques []f64) !ActuationResult {
	if s.mode != .hardware_hil_opt_in {
		s.violation_count++
		s.audit_log << 'blocked hardware actuation: SafetyInterlock mode is simulation_only'
		return error('safety: hardware actuation refused; SafetyInterlock is in simulation_only mode (call request_hardware_mode with a verified ValidationCertificate)')
	}
	c := cert or {
		s.violation_count++
		s.audit_log << 'blocked hardware actuation: missing ValidationCertificate'
		return error('safety: hardware actuation refused; ValidationCertificate is required')
	}
	verify_certificate(c, s.limits) or {
		s.violation_count++
		s.audit_log << 'blocked hardware actuation: ${err.msg()}'
		return err
	}
	safe_torques := s.check_simulation_step(positions, velocities, torques)!
	sink.send_command(safe_torques)!
	return ActuationResult{
		dispatched: true
		sink_name:  sink.sink_name()
		command:    safe_torques
		mode:       s.mode
	}
}
