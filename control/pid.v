module control

import math

// PIDConfig configures a discrete-time PID controller with anti-windup and output saturation.
@[params]
pub struct PIDConfig {
pub:
	kp                      f64
	ki                      f64
	kd                      f64
	dt                      f64 = 0.01
	integral_min            f64 = -1e6
	integral_max            f64 = 1e6
	output_min              f64 = -1e6
	output_max              f64 = 1e6
	derivative_filter_alpha f64 = 1.0
}

// PIDController implements a bounded discrete-time PID loop with derivative filtering.
pub struct PIDController {
pub:
	cfg PIDConfig
mut:
	integral   f64
	prev_error f64
	filtered_d f64
	has_prev   bool
}

// new_pid validates `cfg` and constructs a `PIDController`.
pub fn new_pid(cfg PIDConfig) !PIDController {
	if !math.is_finite(cfg.dt) || cfg.dt <= 0.0 {
		return error('control: PID dt must be finite and positive')
	}
	if !math.is_finite(cfg.kp) || !math.is_finite(cfg.ki) || !math.is_finite(cfg.kd) {
		return error('control: PID gains must be finite')
	}
	if cfg.integral_min > cfg.integral_max || cfg.output_min > cfg.output_max {
		return error('control: PID min bounds cannot exceed max bounds')
	}
	if !math.is_finite(cfg.derivative_filter_alpha) || cfg.derivative_filter_alpha <= 0.0
		|| cfg.derivative_filter_alpha > 1.0 {
		return error('control: derivative_filter_alpha must lie in (0, 1]')
	}
	return PIDController{
		cfg: cfg
	}
}

// reset clears accumulated integral and derivative state.
pub fn (mut p PIDController) reset() {
	p.integral = 0.0
	p.prev_error = 0.0
	p.filtered_d = 0.0
	p.has_prev = false
}

// update computes the clamped PID control effort for `setpoint - measurement`.
pub fn (mut p PIDController) update(setpoint f64, measurement f64) !f64 {
	if !math.is_finite(setpoint) || !math.is_finite(measurement) {
		return error('control: PID inputs must be finite')
	}
	err := setpoint - measurement
	p.integral += err * p.cfg.dt
	if p.integral > p.cfg.integral_max {
		p.integral = p.cfg.integral_max
	} else if p.integral < p.cfg.integral_min {
		p.integral = p.cfg.integral_min
	}

	raw_d := if p.has_prev { (err - p.prev_error) / p.cfg.dt } else { 0.0 }
	p.filtered_d = p.cfg.derivative_filter_alpha * raw_d +
		(1.0 - p.cfg.derivative_filter_alpha) * p.filtered_d
	p.prev_error = err
	p.has_prev = true

	mut u := p.cfg.kp * err + p.cfg.ki * p.integral + p.cfg.kd * p.filtered_d
	if u > p.cfg.output_max {
		u = p.cfg.output_max
	} else if u < p.cfg.output_min {
		u = p.cfg.output_min
	}
	return u
}
