module rl

import math
import rand.pcg32
import vsim.physics

// SpaceSpec describes observation or action space bounds and shape.
pub struct SpaceSpec {
pub:
	shape       []int
	low         []f64
	high        []f64
	is_discrete bool
	n_actions   int
}

// StepResult is the Gymnasium-style transition tuple returned by `Env.step`.
pub struct StepResult {
pub:
	observation []f64
	reward      f64
	terminated  bool
	truncated   bool
	info        map[string]string
}

// Env defines the standard Gymnasium-style simulation environment interface.
pub interface Env {
	observation_space() SpaceSpec
	action_space() SpaceSpec
	max_steps() int
mut:
	reset(seed u64) ![]f64
	step(action []f64) !StepResult
}

fn seed_pcg32(seed u64) pcg32.PCG32RNG {
	mut rng := pcg32.PCG32RNG{}
	lo := u32(seed & u64(0xffffffff))
	hi := u32((seed >> 32) & u64(0xffffffff))
	stream := u32(0x9e3779b9) ^ lo
	rng.seed([lo, hi, stream, u32(0x85ebca6b)])
	return rng
}

fn uniform_range(mut rng pcg32.PCG32RNG, lo f64, hi f64) f64 {
	u := f64(rng.u32()) / 4294967296.0
	return lo + (hi - lo) * u
}

// CartPoleConfig configures the Gymnasium-style CartPole balancing environment.
@[params]
pub struct CartPoleConfig {
pub:
	dt                f64 = 0.02
	force_mag         f64 = 10.0
	x_threshold       f64 = 2.4
	theta_threshold   f64 = 12.0 * math.pi / 180.0
	max_episode_steps int = 200
	continuous_action bool
	integrator        physics.IntegratorKind = .rk4
}

// CartPoleEnv wraps `physics.CartPole` in a deterministic-seed Gymnasium `Env`.
pub struct CartPoleEnv {
pub:
	cfg CartPoleConfig
mut:
	plant        physics.CartPole
	steps        int
	done         bool
	rng          pcg32.PCG32RNG
	current_seed u64
}

// new_cartpole_env validates `cfg` and returns a `CartPoleEnv`.
pub fn new_cartpole_env(cfg CartPoleConfig) !CartPoleEnv {
	if !math.is_finite(cfg.dt) || cfg.dt <= 0.0 || cfg.max_episode_steps <= 0 {
		return error('rl: invalid CartPoleConfig dt or max_episode_steps')
	}
	if cfg.force_mag <= 0.0 || cfg.x_threshold <= 0.0 || cfg.theta_threshold <= 0.0 {
		return error('rl: CartPoleConfig thresholds and force_mag must be positive')
	}
	return CartPoleEnv{
		cfg: cfg
		rng: seed_pcg32(0)
	}
}

// observation_space returns the 4D continuous CartPole state space.
pub fn (e CartPoleEnv) observation_space() SpaceSpec {
	return SpaceSpec{
		shape: [4]
		low:   [-e.cfg.x_threshold * 2.0, -1e6, -e.cfg.theta_threshold * 2.0, -1e6]
		high:  [e.cfg.x_threshold * 2.0, 1e6, e.cfg.theta_threshold * 2.0, 1e6]
	}
}

// action_space returns either the 2-action discrete space or 1D continuous force space.
pub fn (e CartPoleEnv) action_space() SpaceSpec {
	if e.cfg.continuous_action {
		return SpaceSpec{
			shape: [1]
			low:   [-1.0]
			high:  [1.0]
		}
	}
	return SpaceSpec{
		shape:       [1]
		low:         [0.0]
		high:        [1.0]
		is_discrete: true
		n_actions:   2
	}
}

// max_steps returns the episode truncation horizon.
pub fn (e CartPoleEnv) max_steps() int {
	return e.cfg.max_episode_steps
}

// reset deterministically initializes `[x, x_dot, theta, theta_dot]` in `[-0.05, 0.05]`.
pub fn (mut e CartPoleEnv) reset(seed u64) ![]f64 {
	e.current_seed = seed
	e.rng = seed_pcg32(seed)
	e.plant = physics.CartPole{
		x:         uniform_range(mut e.rng, -0.05, 0.05)
		x_dot:     uniform_range(mut e.rng, -0.05, 0.05)
		theta:     uniform_range(mut e.rng, -0.05, 0.05)
		theta_dot: uniform_range(mut e.rng, -0.05, 0.05)
	}
	e.steps = 0
	e.done = false
	return e.plant.state()
}

// step applies `action` (discrete `{0, 1}` or continuous `[-1, 1]`) and advances physics by `dt`.
pub fn (mut e CartPoleEnv) step(action []f64) !StepResult {
	if action.len != 1 || !math.is_finite(action[0]) {
		return error('rl: CartPoleEnv expects a finite 1-element action')
	}
	if e.done {
		return error('rl: CartPoleEnv.step called after episode finished; call reset()')
	}
	mut force := 0.0
	if e.cfg.continuous_action {
		clamped := math.max(-1.0, math.min(1.0, action[0]))
		force = clamped * e.cfg.force_mag
	} else {
		force = if action[0] >= 0.5 { e.cfg.force_mag } else { -e.cfg.force_mag }
	}
	e.plant.step(force, e.cfg.dt, e.cfg.integrator)!
	e.steps++

	obs := e.plant.state()
	terminated := math.abs(obs[0]) > e.cfg.x_threshold || math.abs(obs[2]) > e.cfg.theta_threshold
	truncated := !terminated && e.steps >= e.cfg.max_episode_steps
	e.done = terminated || truncated

	reward := if terminated { 0.0 } else { 1.0 }
	return StepResult{
		observation: obs
		reward:      reward
		terminated:  terminated
		truncated:   truncated
		info:        {
			'steps': e.steps.str()
		}
	}
}

// PlanarArmReachEnv wraps `physics.Planar2LinkArm` in a continuous-control 2D target reaching task.
pub struct PlanarArmReachEnv {
pub:
	dt                f64          = 0.02
	max_torque        f64          = 12.0
	max_episode_steps int          = 200
	target            physics.Vec2 = physics.Vec2{1.2, 0.8}
mut:
	arm   physics.Planar2LinkArm
	steps int
	done  bool
	rng   pcg32.PCG32RNG
}

// new_planar_arm_env creates a `PlanarArmReachEnv` targeting `target`.
pub fn new_planar_arm_env(target physics.Vec2, max_episode_steps int) !PlanarArmReachEnv {
	if max_episode_steps <= 0 || !math.is_finite(target.x) || !math.is_finite(target.y) {
		return error('rl: invalid PlanarArmReachEnv parameters')
	}
	return PlanarArmReachEnv{
		max_episode_steps: max_episode_steps
		target:            target
		rng:               seed_pcg32(0)
	}
}

// observation_space returns `[q1, qd1, q2, qd2, dx, dy]` (6D).
pub fn (e PlanarArmReachEnv) observation_space() SpaceSpec {
	return SpaceSpec{
		shape: [6]
		low:   [-math.pi, -20.0, -math.pi, -20.0, -4.0, -4.0]
		high:  [math.pi, 20.0, math.pi, 20.0, 4.0, 4.0]
	}
}

// action_space returns the 2D continuous joint torque space normalized to `[-1, 1]`.
pub fn (e PlanarArmReachEnv) action_space() SpaceSpec {
	return SpaceSpec{
		shape: [2]
		low:   [-1.0, -1.0]
		high:  [1.0, 1.0]
	}
}

// max_steps returns the episode truncation horizon.
pub fn (e PlanarArmReachEnv) max_steps() int {
	return e.max_episode_steps
}

fn (e PlanarArmReachEnv) current_obs() []f64 {
	_, ee := e.arm.forward_kinematics()
	return [e.arm.q1, e.arm.qd1, e.arm.q2, e.arm.qd2, e.target.x - ee.x, e.target.y - ee.y]
}

// reset deterministically resets joint angles near `(0, 0)`.
pub fn (mut e PlanarArmReachEnv) reset(seed u64) ![]f64 {
	e.rng = seed_pcg32(seed)
	e.arm = physics.Planar2LinkArm{
		q1: uniform_range(mut e.rng, -0.2, 0.2)
		q2: uniform_range(mut e.rng, -0.2, 0.2)
	}
	e.steps = 0
	e.done = false
	return e.current_obs()
}

// step applies scaled joint torques and returns dense reaching reward.
pub fn (mut e PlanarArmReachEnv) step(action []f64) !StepResult {
	if action.len != 2 || !math.is_finite(action[0]) || !math.is_finite(action[1]) {
		return error('rl: PlanarArmReachEnv expects 2 finite actions')
	}
	if e.done {
		return error('rl: PlanarArmReachEnv.step called after episode finished; call reset()')
	}
	t0 := math.max(-1.0, math.min(1.0, action[0])) * e.max_torque
	t1 := math.max(-1.0, math.min(1.0, action[1])) * e.max_torque
	e.arm.step([t0, t1], e.dt, .rk4)!
	e.steps++

	obs := e.current_obs()
	dist := math.sqrt(obs[4] * obs[4] + obs[5] * obs[5])
	terminated := dist < 0.05 && (math.abs(e.arm.qd1) + math.abs(e.arm.qd2)) < 0.2
	truncated := !terminated && e.steps >= e.max_episode_steps
	e.done = terminated || truncated
	reward := -dist - 0.01 * (action[0] * action[0] + action[1] * action[1])
	return StepResult{
		observation: obs
		reward:      reward
		terminated:  terminated
		truncated:   truncated
		info:        {
			'dist': '${dist:.4f}'
		}
	}
}
