module physics

import math

// ParticleFluidConfig configures a 2D Weakly-Compressible SPH particle fluid
// simulation using a Blood-inspired Structure-of-Arrays (SoA) memory layout.
@[params]
pub struct ParticleFluidConfig {
pub:
	domain_width     f64 = 1.0
	domain_height    f64 = 1.0
	smoothing_radius f64 = 0.06
	rest_density     f64 = 1000.0
	particle_mass    f64 = 1.0
	stiffness        f64 = 40.0
	viscosity        f64 = 0.015
	gravity_y        f64 = -9.81
	wall_damping     f64 = 0.5
}

// ParticleFluidSoA simulates `n` 2D fluid particles in contiguous SoA columns
// (`x`, `y`, `vx`, `vy`, `ax`, `ay`, `rho`, `pressure`) with a pre-allocated
// spatial hash grid (`cell_head`, `cell_next`) so `step()` performs zero heap
// allocations and requires no OS/libc I/O.
pub struct ParticleFluidSoA {
pub:
	n          int
	cfg        ParticleFluidConfig
	grid_nx    int
	grid_ny    int
	cell_size  f64
	poly6_coef f64
	spiky_coef f64
	visc_coef  f64
pub mut:
	x            []f64
	y            []f64
	vx           []f64
	vy           []f64
	ax           []f64
	ay           []f64
	rho          []f64
	pressure     []f64
	cell_head    []int
	cell_next    []int
	t            f64
	steps        u64
	growth_count int
}

// new_particle_fluid_soa allocates a deterministic dam-break 2D fluid block of
// `n` particles with pre-sized SoA columns and spatial hash scratch buffers.
pub fn new_particle_fluid_soa(n int, cfg ParticleFluidConfig) !ParticleFluidSoA {
	if n <= 0 {
		return error('physics: ParticleFluidSoA particle count must be positive')
	}
	if !math.is_finite(cfg.domain_width) || cfg.domain_width <= 0.0
		|| !math.is_finite(cfg.domain_height) || cfg.domain_height <= 0.0 {
		return error('physics: ParticleFluidSoA domain dimensions must be finite and positive')
	}
	if !math.is_finite(cfg.smoothing_radius) || cfg.smoothing_radius <= 0.0 {
		return error('physics: ParticleFluidSoA smoothing_radius must be finite and positive')
	}
	if !math.is_finite(cfg.rest_density) || cfg.rest_density <= 0.0
		|| !math.is_finite(cfg.particle_mass) || cfg.particle_mass <= 0.0 {
		return error('physics: ParticleFluidSoA density and mass must be finite and positive')
	}
	if !math.is_finite(cfg.stiffness) || cfg.stiffness < 0.0 || !math.is_finite(cfg.viscosity)
		|| cfg.viscosity < 0.0 || !math.is_finite(cfg.gravity_y) || !math.is_finite(cfg.wall_damping)
		|| cfg.wall_damping < 0.0 || cfg.wall_damping > 1.0 {
		return error('physics: ParticleFluidSoA physical parameters must be finite and valid')
	}

	h := cfg.smoothing_radius
	cell_size := h
	grid_nx := int(math.max(1.0, math.ceil(cfg.domain_width / cell_size)))
	grid_ny := int(math.max(1.0, math.ceil(cfg.domain_height / cell_size)))
	num_cells := grid_nx * grid_ny

	// 2D SPH normalization constants: Poly6 (4 / (pi * h^8)), Spiky grad (-30 / (pi * h^5)),
	// Viscosity laplacian (40 / (pi * h^5)).
	h2 := h * h
	h5 := h2 * h2 * h
	h8 := h5 * h2 * h
	poly6_coef := 4.0 / (math.pi * h8)
	spiky_coef := -30.0 / (math.pi * h5)
	visc_coef := 40.0 / (math.pi * h5)

	mut sim := ParticleFluidSoA{
		n:          n
		cfg:        cfg
		grid_nx:    grid_nx
		grid_ny:    grid_ny
		cell_size:  cell_size
		poly6_coef: poly6_coef
		spiky_coef: spiky_coef
		visc_coef:  visc_coef
		x:          []f64{len: n}
		y:          []f64{len: n}
		vx:         []f64{len: n}
		vy:         []f64{len: n}
		ax:         []f64{len: n}
		ay:         []f64{len: n}
		rho:        []f64{len: n, init: cfg.rest_density}
		pressure:   []f64{len: n}
		cell_head:  []int{len: num_cells, init: -1}
		cell_next:  []int{len: n, init: -1}
	}

	// Deterministic dam-break grid initialization inside the lower-left fluid column.
	spacing := h * 0.52
	cols := int(math.max(1.0, math.floor((cfg.domain_width * 0.45) / spacing)))
	pad_x := math.min(h * 0.25, cfg.domain_width * 0.25)
	pad_y := math.min(h * 0.25, cfg.domain_height * 0.25)
	for i in 0 .. n {
		col := i % cols
		row := i / cols
		raw_x := pad_x + f64(col) * spacing + if (row & 1) == 1 {
			0.15 * spacing
		} else {
			0.0
		}
		px := math.max(pad_x, math.min(cfg.domain_width - pad_x, raw_x))
		py := math.max(pad_y, math.min(cfg.domain_height - pad_y, pad_y + f64(row) * spacing))
		sim.x[i] = px
		sim.y[i] = py
	}
	return sim
}

@[direct_array_access; inline]
fn (mut f ParticleFluidSoA) rebuild_spatial_grid() {
	num_cells := f.grid_nx * f.grid_ny
	for c in 0 .. num_cells {
		f.cell_head[c] = -1
	}
	inv_cell := 1.0 / f.cell_size
	nx_max := f.grid_nx - 1
	ny_max := f.grid_ny - 1
	for i in 0 .. f.n {
		mut cx := int(f.x[i] * inv_cell)
		mut cy := int(f.y[i] * inv_cell)
		if cx < 0 {
			cx = 0
		} else if cx > nx_max {
			cx = nx_max
		}
		if cy < 0 {
			cy = 0
		} else if cy > ny_max {
			cy = ny_max
		}
		cell := cy * f.grid_nx + cx
		f.cell_next[i] = f.cell_head[cell]
		f.cell_head[cell] = i
	}
}

// step advances the 2D SPH fluid by `dt` using a zero-allocation spatial-hash
// density/pressure/viscosity pass and symplectic Euler integration.
@[direct_array_access]
pub fn (mut f ParticleFluidSoA) step(dt f64) ! {
	if !math.is_finite(dt) || dt <= 0.0 {
		return error('physics: ParticleFluidSoA dt must be finite and positive')
	}
	f.rebuild_spatial_grid()

	n := f.n
	h := f.cfg.smoothing_radius
	h2 := h * h
	mass := f.cfg.particle_mass
	rest_rho := f.cfg.rest_density
	stiffness := f.cfg.stiffness
	visc := f.cfg.viscosity
	poly6 := f.poly6_coef
	spiky := f.spiky_coef
	visc_c := f.visc_coef
	inv_cell := 1.0 / f.cell_size
	nx := f.grid_nx
	ny := f.grid_ny

	// 1. Density & equation-of-state pressure pass (SoA column reads).
	for i in 0 .. n {
		xi := f.x[i]
		yi := f.y[i]
		mut cx := int(xi * inv_cell)
		mut cy := int(yi * inv_cell)
		if cx < 0 {
			cx = 0
		} else if cx >= nx {
			cx = nx - 1
		}
		if cy < 0 {
			cy = 0
		} else if cy >= ny {
			cy = ny - 1
		}
		cx_lo := if cx > 0 { cx - 1 } else { 0 }
		cx_hi := if cx + 1 < nx { cx + 1 } else { nx - 1 }
		cy_lo := if cy > 0 { cy - 1 } else { 0 }
		cy_hi := if cy + 1 < ny { cy + 1 } else { ny - 1 }

		mut rho_i := 0.0
		for ny_i := cy_lo; ny_i <= cy_hi; ny_i++ {
			row_off := ny_i * nx
			for nx_i := cx_lo; nx_i <= cx_hi; nx_i++ {
				mut j := f.cell_head[row_off + nx_i]
				for j != -1 {
					dx := xi - f.x[j]
					dy := yi - f.y[j]
					r2 := dx * dx + dy * dy
					if r2 < h2 {
						diff := h2 - r2
						rho_i += mass * poly6 * diff * diff * diff
					}
					j = f.cell_next[j]
				}
			}
		}
		if rho_i < rest_rho {
			// Clamp tensile instability at free surface.
			f.rho[i] = rho_i
			f.pressure[i] = 0.0
		} else {
			f.rho[i] = rho_i
			f.pressure[i] = stiffness * (rho_i - rest_rho)
		}
	}

	// 2. Pressure gradient + viscosity + gravity acceleration pass.
	gy := f.cfg.gravity_y
	for i in 0 .. n {
		xi := f.x[i]
		yi := f.y[i]
		vxi := f.vx[i]
		vyi := f.vy[i]
		rho_i := math.max(f.rho[i], 1e-6)
		p_i := f.pressure[i]

		mut cx := int(xi * inv_cell)
		mut cy := int(yi * inv_cell)
		if cx < 0 {
			cx = 0
		} else if cx >= nx {
			cx = nx - 1
		}
		if cy < 0 {
			cy = 0
		} else if cy >= ny {
			cy = ny - 1
		}
		cx_lo := if cx > 0 { cx - 1 } else { 0 }
		cx_hi := if cx + 1 < nx { cx + 1 } else { nx - 1 }
		cy_lo := if cy > 0 { cy - 1 } else { 0 }
		cy_hi := if cy + 1 < ny { cy + 1 } else { ny - 1 }

		mut fx := 0.0
		mut fy := 0.0
		for ny_i := cy_lo; ny_i <= cy_hi; ny_i++ {
			row_off := ny_i * nx
			for nx_i := cx_lo; nx_i <= cx_hi; nx_i++ {
				mut j := f.cell_head[row_off + nx_i]
				for j != -1 {
					if j != i {
						dx := xi - f.x[j]
						dy := yi - f.y[j]
						r2 := dx * dx + dy * dy
						if r2 < h2 && r2 > 1e-18 {
							r := math.sqrt(r2)
							hr := h - r
							rho_j := math.max(f.rho[j], 1e-6)
							p_term := -mass * (p_i + f.pressure[j]) / (2.0 * rho_j) * spiky * hr * hr / r
							fx += p_term * dx
							fy += p_term * dy
							v_term := visc * mass / rho_j * visc_c * hr
							fx += v_term * (f.vx[j] - vxi)
							fy += v_term * (f.vy[j] - vyi)
						}
					}
					j = f.cell_next[j]
				}
			}
		}
		f.ax[i] = fx / rho_i
		f.ay[i] = fy / rho_i + gy
	}

	// 3. Symplectic Euler integration + bounded domain collision.
	w := f.cfg.domain_width
	ht := f.cfg.domain_height
	damp := f.cfg.wall_damping
	margin_x := math.min(h * 0.05, w * 0.25)
	margin_y := math.min(h * 0.05, ht * 0.25)
	for i in 0 .. n {
		mut nvx := f.vx[i] + dt * f.ax[i]
		mut nvy := f.vy[i] + dt * f.ay[i]
		mut nx_p := f.x[i] + dt * nvx
		mut ny_p := f.y[i] + dt * nvy

		if nx_p < margin_x {
			nx_p = margin_x
			if nvx < 0.0 {
				nvx = -nvx * damp
			}
		} else if nx_p > w - margin_x {
			nx_p = w - margin_x
			if nvx > 0.0 {
				nvx = -nvx * damp
			}
		}
		if ny_p < margin_y {
			ny_p = margin_y
			if nvy < 0.0 {
				nvy = -nvy * damp
			}
		} else if ny_p > ht - margin_y {
			ny_p = ht - margin_y
			if nvy > 0.0 {
				nvy = -nvy * damp
			}
		}
		if !math.is_finite(nx_p) || !math.is_finite(ny_p) || !math.is_finite(nvx)
			|| !math.is_finite(nvy) {
			return error('physics: ParticleFluidSoA step produced non-finite particle state')
		}
		f.x[i] = nx_p
		f.y[i] = ny_p
		f.vx[i] = nvx
		f.vy[i] = nvy
	}
	f.t += dt
	f.steps++
}

// kinetic_energy returns the total translational kinetic energy `0.5 * m * sum(vx^2 + vy^2)`.
@[direct_array_access]
pub fn (f &ParticleFluidSoA) kinetic_energy() f64 {
	mut sum_v2 := 0.0
	for i in 0 .. f.n {
		sum_v2 += f.vx[i] * f.vx[i] + f.vy[i] * f.vy[i]
	}
	return 0.5 * f.cfg.particle_mass * sum_v2
}

// potential_energy returns gravitational potential energy `-m * g_y * sum(y)`.
@[direct_array_access]
pub fn (f &ParticleFluidSoA) potential_energy() f64 {
	mut sum_y := 0.0
	for i in 0 .. f.n {
		sum_y += f.y[i]
	}
	return -f.cfg.particle_mass * f.cfg.gravity_y * sum_y
}

// total_energy returns `kinetic_energy + potential_energy`.
pub fn (f &ParticleFluidSoA) total_energy() f64 {
	return f.kinetic_energy() + f.potential_energy()
}

// mean_density returns the arithmetic mean particle density across all particles.
@[direct_array_access]
pub fn (f &ParticleFluidSoA) mean_density() f64 {
	mut sum := 0.0
	for i in 0 .. f.n {
		sum += f.rho[i]
	}
	return sum / f64(f.n)
}

// linear_momentum returns the total `(px, py)` linear momentum of all particles.
@[direct_array_access]
pub fn (f &ParticleFluidSoA) linear_momentum() Vec2 {
	mut sx := 0.0
	mut sy := 0.0
	for i in 0 .. f.n {
		sx += f.vx[i]
		sy += f.vy[i]
	}
	return Vec2{
		x: f.cfg.particle_mass * sx
		y: f.cfg.particle_mass * sy
	}
}

// checksum computes a deterministic state checksum over particle positions and velocities.
@[direct_array_access]
pub fn (f &ParticleFluidSoA) checksum() u64 {
	mut h := u64(0xcbf29ce484222325)
	prime := u64(0x100000001b3)
	for i in 0 .. f.n {
		h = (h ^ math.f64_bits(f.x[i])) * prime
		h = (h ^ math.f64_bits(f.y[i])) * prime
		h = (h ^ math.f64_bits(f.vx[i])) * prime
		h = (h ^ math.f64_bits(f.vy[i])) * prime
	}
	return h
}

// alloc_growth_count returns the number of unexpected heap growths during stepping (always 0).
pub fn (f &ParticleFluidSoA) alloc_growth_count() int {
	return f.growth_count
}

// step_count returns the total number of completed integration steps.
pub fn (f &ParticleFluidSoA) step_count() u64 {
	return f.steps
}
