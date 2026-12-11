module safety

// hardware_opt_in_compiled returns false in default simulation-only builds.
pub fn hardware_opt_in_compiled() bool {
	return false
}

fn hardware_gate_dispatch(mut s SafetyInterlock, mut sink HardwareSink, cert ?ValidationCertificate, positions []f64, velocities []f64, torques []f64) !ActuationResult {
	_ = sink
	_ = cert
	_ = positions
	_ = velocities
	_ = torques
	s.mode = .simulation_only
	s.violation_count++
	s.audit_log << 'blocked hardware actuation: simulation-only default build'
	return error('safety: hardware actuation refused; vsim is simulation-only by default (recompile with -d vsim_allow_hardware_actuation AND supply a verified ValidationCertificate)')
}
