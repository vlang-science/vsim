module safety

import crypto.sha256
import math
import time
import x.json2
import vsim.rl

// DeploymentMode enforces simulation-only execution by default.
pub enum DeploymentMode {
	simulation_only
	hardware_hil_opt_in
}

// SafetyLimits specifies hard operational bounds for positions, velocities, and actuator torques/forces.
pub struct SafetyLimits {
pub:
	pos_min      []f64
	pos_max      []f64
	vel_max      []f64
	torque_max   []f64
	clamp_torque bool
}

// ValidationCertificate attests that a controller passed simulation envelope verification.
pub struct ValidationCertificate {
pub:
	certificate_id   string
	controller_name  string
	environment_name string
	passed           bool
	episodes_tested  int
	steps_tested     int
	max_abs_position f64
	max_abs_velocity f64
	max_abs_torque   f64
	envelope_margin  f64
	issued_unix      i64
	checksum         string
}

// ActuationResult records the outcome of a hardware sink dispatch check.
pub struct ActuationResult {
pub:
	dispatched bool
	sink_name  string
	command    []f64
	mode       DeploymentMode
}

// HardwareSink represents a physical actuator sink gated by `SafetyInterlock`.
pub interface HardwareSink {
	sink_name() string
mut:
	send_command(cmd []f64) !
}

// MockHardwareSink records dispatched commands in tests to verify negative gating.
pub struct MockHardwareSink {
pub:
	name string = 'mock-actuator-sink'
pub mut:
	sent_commands [][]f64
}

// sink_name returns the mock sink identifier.
pub fn (m MockHardwareSink) sink_name() string {
	return m.name
}

// send_command appends `cmd` to `sent_commands`.
pub fn (mut m MockHardwareSink) send_command(cmd []f64) ! {
	m.sent_commands << cmd.clone()
}

// SafetyInterlock enforces joint/velocity/torque bounds and hard simulation-only hardware gating.
pub struct SafetyInterlock {
pub:
	limits SafetyLimits
pub mut:
	mode            DeploymentMode = .simulation_only
	violation_count int
	audit_log       []string
}

// validate checks that `SafetyLimits` fields are finite and consistently sized.
pub fn (l SafetyLimits) validate() ! {
	if l.pos_min.len == 0 || l.pos_min.len != l.pos_max.len || l.pos_min.len != l.vel_max.len {
		return error('safety: pos_min, pos_max, and vel_max must be non-empty and equal length')
	}
	if l.torque_max.len == 0 {
		return error('safety: torque_max must be non-empty')
	}
	for i in 0 .. l.pos_min.len {
		if !math.is_finite(l.pos_min[i]) || !math.is_finite(l.pos_max[i]) || !math.is_finite(l.vel_max[i]) {
			return error('safety: non-finite position or velocity limit at index ${i}')
		}
		if l.pos_min[i] > l.pos_max[i] {
			return error('safety: pos_min[${i}] exceeds pos_max[${i}]')
		}
		if l.vel_max[i] <= 0.0 {
			return error('safety: vel_max[${i}] must be strictly positive')
		}
	}
	for j in 0 .. l.torque_max.len {
		if !math.is_finite(l.torque_max[j]) || l.torque_max[j] <= 0.0 {
			return error('safety: torque_max[${j}] must be finite and strictly positive')
		}
	}
}

// new_safety_interlock creates a `SafetyInterlock` strictly locked to `DeploymentMode.simulation_only`.
pub fn new_safety_interlock(limits SafetyLimits) !SafetyInterlock {
	limits.validate()!
	return SafetyInterlock{
		limits: limits
		mode:   .simulation_only
	}
}

fn compute_certificate_checksum(c ValidationCertificate) string {
	payload := '${c.certificate_id}|${c.controller_name}|${c.environment_name}|${c.passed}|${c.episodes_tested}|${c.steps_tested}|${c.max_abs_position:.9f}|${c.max_abs_velocity:.9f}|${c.max_abs_torque:.9f}|${c.envelope_margin:.9f}|${c.issued_unix}'
	return sha256.hexhash(payload)
}

// encode_json serializes a `ValidationCertificate` using V stdlib `x.json2`.
pub fn (c ValidationCertificate) encode_json() string {
	return json2.encode(c)
}

// verify_certificate validates integrity, pass status, coverage, and safety envelope compliance.
pub fn verify_certificate(cert ValidationCertificate, limits SafetyLimits) ! {
	limits.validate()!
	if cert.certificate_id.len == 0 || cert.controller_name.len == 0 || cert.environment_name.len == 0 {
		return error('safety: ValidationCertificate is missing required metadata')
	}
	if !cert.passed {
		return error('safety: ValidationCertificate did not pass simulation envelope tests')
	}
	if cert.episodes_tested <= 0 || cert.steps_tested <= 0 {
		return error('safety: ValidationCertificate has zero tested episodes or steps')
	}
	expected := compute_certificate_checksum(cert)
	if cert.checksum != expected {
		return error('safety: ValidationCertificate checksum mismatch (forged or corrupted)')
	}
	mut max_allowed_torque := 0.0
	for t in limits.torque_max {
		if t > max_allowed_torque {
			max_allowed_torque = t
		}
	}
	if cert.max_abs_torque > max_allowed_torque + 1e-12 {
		return error('safety: certificate max_abs_torque exceeds SafetyLimits')
	}
	mut max_allowed_vel := 0.0
	for v in limits.vel_max {
		if v > max_allowed_vel {
			max_allowed_vel = v
		}
	}
	if cert.max_abs_velocity > max_allowed_vel + 1e-12 {
		return error('safety: certificate max_abs_velocity exceeds SafetyLimits')
	}
}

// check_simulation_step validates positions, velocities, and torques against `SafetyLimits`.
pub fn (mut s SafetyInterlock) check_simulation_step(positions []f64, velocities []f64, torques []f64) ![]f64 {
	if positions.len != s.limits.pos_min.len || velocities.len != s.limits.vel_max.len {
		s.violation_count++
		return error('safety: state dimension mismatch against SafetyLimits')
	}
	if torques.len != s.limits.torque_max.len {
		s.violation_count++
		return error('safety: torque dimension mismatch against SafetyLimits')
	}
	for i in 0 .. positions.len {
		p := positions[i]
		v := velocities[i]
		if !math.is_finite(p) || !math.is_finite(v) {
			s.violation_count++
			msg := 'non-finite state at axis ${i}'
			s.audit_log << msg
			return error('safety: ${msg}')
		}
		if p < s.limits.pos_min[i] || p > s.limits.pos_max[i] {
			s.violation_count++
			msg := 'position bound violation at axis ${i}: ${p} not in [${s.limits.pos_min[i]}, ${s.limits.pos_max[i]}]'
			s.audit_log << msg
			return error('safety: ${msg}')
		}
		if math.abs(v) > s.limits.vel_max[i] {
			s.violation_count++
			msg := 'velocity bound violation at axis ${i}: |${v}| > ${s.limits.vel_max[i]}'
			s.audit_log << msg
			return error('safety: ${msg}')
		}
	}

	mut out_torques := torques.clone()
	for j in 0 .. torques.len {
		t := torques[j]
		if !math.is_finite(t) {
			s.violation_count++
			msg := 'non-finite torque command at channel ${j}'
			s.audit_log << msg
			return error('safety: ${msg}')
		}
		if math.abs(t) > s.limits.torque_max[j] {
			if s.limits.clamp_torque {
				out_torques[j] = if t > 0.0 {
					s.limits.torque_max[j]
				} else {
					-s.limits.torque_max[j]
				}
				s.audit_log << 'clamped torque at channel ${j}: ${t} -> ${out_torques[j]}'
			} else {
				s.violation_count++
				msg := 'torque bound violation at channel ${j}: |${t}| > ${s.limits.torque_max[j]}'
				s.audit_log << msg
				return error('safety: ${msg}')
			}
		}
	}
	return out_torques
}

// request_hardware_mode attempts to switch from `simulation_only` to `hardware_hil_opt_in`.
// Refuses unless compiled with `-d vsim_allow_hardware_actuation` AND provided a valid certificate.
pub fn (mut s SafetyInterlock) request_hardware_mode(cert ValidationCertificate) ! {
	if !hardware_opt_in_compiled() {
		s.mode = .simulation_only
		s.violation_count++
		s.audit_log << 'blocked hardware_hil_opt_in request: simulation-only build'
		return error('safety: hardware actuation is disabled in simulation-only build; compile with -d vsim_allow_hardware_actuation AND provide a verified ValidationCertificate')
	}
	verify_certificate(cert, s.limits) or {
		s.mode = .simulation_only
		s.violation_count++
		s.audit_log << 'blocked hardware_hil_opt_in request: ${err.msg()}'
		return err
	}
	s.mode = .hardware_hil_opt_in
	s.audit_log << 'authorized hardware_hil_opt_in with certificate ${cert.certificate_id}'
}

// actuate_hardware enforces the hard simulation-only safety gate before sending any command to `sink`.
pub fn (mut s SafetyInterlock) actuate_hardware(mut sink HardwareSink, cert ?ValidationCertificate, positions []f64, velocities []f64, torques []f64) !ActuationResult {
	return hardware_gate_dispatch(mut s, mut sink, cert, positions, velocities, torques)
}

// PolicyFn maps an environment observation vector to a control action vector.
pub type PolicyFn = fn (obs []f64) ![]f64

// verify_cartpole_envelope executes a multi-seed CartPole simulation envelope suite and issues
// a checksummed `ValidationCertificate` attesting pass/fail status.
pub fn verify_cartpole_envelope(controller_name string, policy PolicyFn, limits SafetyLimits, episodes int, steps_per_episode int, base_seed u64) !ValidationCertificate {
	limits.validate()!
	if controller_name.len == 0 || episodes <= 0 || steps_per_episode <= 0 {
		return error('safety: invalid verification parameters')
	}
	if limits.pos_min.len != 2 || limits.torque_max.len != 1 {
		return error('safety: CartPole SafetyLimits requires 2 state axes ([x, theta]) and 1 force channel')
	}

	mut env := rl.new_cartpole_env(rl.CartPoleConfig{
		max_episode_steps: steps_per_episode
		continuous_action: true
		force_mag:         limits.torque_max[0]
	})!

	mut passed := true
	mut total_steps := 0
	mut max_pos := 0.0
	mut max_vel := 0.0
	mut max_tau := 0.0
	mut min_margin := 1e9

	for ep in 0 .. episodes {
		mut obs := env.reset(base_seed + u64(ep) * u64(101))!
		for _ in 0 .. steps_per_episode {
			act := policy(obs)!
			if act.len != 1 || !math.is_finite(act[0]) {
				passed = false
				break
			}
			force := act[0]
			norm_act := force / limits.torque_max[0]
			res := env.step([norm_act])!
			total_steps++
			obs = res.observation

			ax0 := math.abs(obs[0])
			ax1 := math.abs(obs[2])
			av0 := math.abs(obs[1])
			av1 := math.abs(obs[3])
			at0 := math.abs(force)
			max_pos = math.max(max_pos, math.max(ax0, ax1))
			max_vel = math.max(max_vel, math.max(av0, av1))
			max_tau = math.max(max_tau, at0)

			if obs[0] < limits.pos_min[0] || obs[0] > limits.pos_max[0] || obs[2] < limits.pos_min[1]
				|| obs[2] > limits.pos_max[1] || av0 > limits.vel_max[0] || av1 > limits.vel_max[1]
				|| at0 > limits.torque_max[0] || res.terminated {
				passed = false
			}

			m0 := math.min(obs[0] - limits.pos_min[0], limits.pos_max[0] - obs[0])
			m1 := math.min(obs[2] - limits.pos_min[1], limits.pos_max[1] - obs[2])
			min_margin = math.min(min_margin, math.min(m0, m1))
			if res.terminated || res.truncated {
				break
			}
		}
	}

	if min_margin > 1e8 {
		min_margin = 0.0
	}
	now_unix := time.now().unix()
	cert_id := 'cert-${controller_name}-${base_seed}-${episodes}x${steps_per_episode}'
	draft := ValidationCertificate{
		certificate_id:   cert_id
		controller_name:  controller_name
		environment_name: 'CartPole-v1'
		passed:           passed && total_steps == episodes * steps_per_episode
		episodes_tested:  episodes
		steps_tested:     total_steps
		max_abs_position: max_pos
		max_abs_velocity: max_vel
		max_abs_torque:   max_tau
		envelope_margin:  min_margin
		issued_unix:      now_unix
		checksum:         ''
	}
	return ValidationCertificate{
		certificate_id:   draft.certificate_id
		controller_name:  draft.controller_name
		environment_name: draft.environment_name
		passed:           draft.passed
		episodes_tested:  draft.episodes_tested
		steps_tested:     draft.steps_tested
		max_abs_position: draft.max_abs_position
		max_abs_velocity: draft.max_abs_velocity
		max_abs_torque:   draft.max_abs_torque
		envelope_margin:  draft.envelope_margin
		issued_unix:      draft.issued_unix
		checksum:         compute_certificate_checksum(draft)
	}
}
