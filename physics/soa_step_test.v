module physics

import math

fn test_step_arena_rk4_matches_rk4_step_with_zero_growth() {
	n := 8
	mut state := []f64{len: n}
	for i in 0 .. n {
		state[i] = f64(i + 1) * 0.15 - 0.5
	}
	dt := 0.01

	deriv_alloc := fn (_ f64, s []f64) ![]f64 {
		mut d := []f64{len: s.len}
		for i in 0 .. s.len {
			d[i] = -0.4 * s[i] + 0.05 * math.sin(s[(i + 1) % s.len])
		}
		return d
	}
	deriv_into := fn (_ f64, s []f64, mut out []f64) ! {
		for i in 0 .. s.len {
			out[i] = -0.4 * s[i] + 0.05 * math.sin(s[(i + 1) % s.len])
		}
	}

	mut ref_state := state.clone()
	mut arena_state := state.clone()
	mut next_buf := []f64{len: n}
	mut arena := StepArena.new(7 * n)!

	for step_idx in 0 .. 40 {
		t := f64(step_idx) * dt
		ref_state = rk4_step(ref_state, t, dt, deriv_alloc)!
		rk4_step_into(mut arena, arena_state, mut next_buf, t, dt, deriv_into)!
		for i in 0 .. n {
			arena_state[i] = next_buf[i]
			assert math.abs(arena_state[i] - ref_state[i]) < 1e-14
		}
	}
	assert arena.growth_count() == 0
	assert arena.peak() == 7 * n
}

fn test_step_arena_semi_implicit_euler_and_overflow_promotion() {
	// Harmonic oscillator q'' = -q, state = [q, v]
	mut arena := StepArena.new(2)! // intentionally small to trigger overflow once
	mut state := [1.0, 0.0]
	mut next := [0.0, 0.0]
	deriv_into := fn (_ f64, s []f64, mut out []f64) ! {
		out[0] = s[1]
		out[1] = -s[0]
	}
	semi_implicit_euler_step_into(mut arena, state, mut next, 0.0, 0.01, [0], [1], deriv_into)!
	assert arena.growth_count() == 1
	arena.reset()
	growth_after_reset := arena.growth_count()
	for _ in 0 .. 20 {
		state[0] = next[0]
		state[1] = next[1]
		semi_implicit_euler_step_into(mut arena, state, mut next, 0.0, 0.01, [0], [1],
			deriv_into)!
		assert math.is_finite(next[0]) && math.is_finite(next[1])
	}
	assert arena.growth_count() == growth_after_reset
}

fn test_particle_fluid_soa_evolves_deterministically_with_zero_growth() {
	cfg := ParticleFluidConfig{
		domain_width:     1.0
		domain_height:    1.0
		smoothing_radius: 0.08
		rest_density:     1000.0
		particle_mass:    1.0
		stiffness:        35.0
		viscosity:        0.02
		gravity_y:        -9.81
		wall_damping:     0.5
	}
	mut sim1 := new_particle_fluid_soa(64, cfg)!
	mut sim2 := new_particle_fluid_soa(64, cfg)!

	c0 := sim1.checksum()
	for _ in 0 .. 50 {
		sim1.step(0.002)!
		sim2.step(0.002)!
	}
	assert sim1.step_count() == 50
	assert sim1.alloc_growth_count() == 0
	assert sim1.checksum() == sim2.checksum()
	assert sim1.checksum() != c0
	assert math.is_finite(sim1.total_energy())
	assert sim1.kinetic_energy() > 0.0
	assert sim1.mean_density() > 0.0
	mom := sim1.linear_momentum()
	assert math.is_finite(mom.x) && math.is_finite(mom.y)
	for i in 0 .. sim1.n {
		assert sim1.x[i] >= 0.0 && sim1.x[i] <= cfg.domain_width
		assert sim1.y[i] >= 0.0 && sim1.y[i] <= cfg.domain_height
	}
}

fn test_particle_fluid_soa_rejects_invalid_inputs() {
	if _ := new_particle_fluid_soa(0, ParticleFluidConfig{}) {
		assert false, 'expected zero particles to fail'
	}
	if _ := new_particle_fluid_soa(16, ParticleFluidConfig{
		smoothing_radius: -0.1
	}) {
		assert false, 'expected negative smoothing_radius to fail'
	}
	mut sim := new_particle_fluid_soa(16, ParticleFluidConfig{})!
	if _ := sim.step(0.0) {
		assert false, 'expected zero dt to fail'
	}
}

fn test_particle_fluid_soa_narrow_domain_stays_in_bounds_or_rejects() {
	for w in [0.005, 0.001] {
		cfg := ParticleFluidConfig{
			domain_width:     w
			domain_height:    1.0
			smoothing_radius: 0.06
		}
		if mut sim := new_particle_fluid_soa(8, cfg) {
			for i in 0 .. sim.n {
				assert sim.x[i] >= 0.0 && sim.x[i] <= cfg.domain_width, 'narrow domain w=${w}: init x[${i}]=${sim.x[i]} outside [0, ${cfg.domain_width}]'
			}
			sim.step(0.002)!
			for i in 0 .. sim.n {
				assert sim.x[i] >= 0.0 && sim.x[i] <= cfg.domain_width, 'narrow domain w=${w}: stepped x[${i}]=${sim.x[i]} outside [0, ${cfg.domain_width}]'
			}
		}
	}
}
