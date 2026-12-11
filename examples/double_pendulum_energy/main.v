module main

import math
import vsim.physics

fn main() {
	mut dp := physics.DoublePendulum{
		theta1: 0.65
		omega1: 0.1
		theta2: -0.45
		omega2: -0.2
	}
	e0 := dp.total_energy()
	dt := 0.002
	for _ in 0 .. 1000 {
		dp.step(0.0, 0.0, dt, .rk4) or { panic(err) }
	}
	e1 := dp.total_energy()
	drift := math.abs(e1 - e0)
	println('DoublePendulum 2.0s RK4 rollout: E0=${e0:.6f} J, E1=${e1:.6f} J, |dE|=${drift:.3e} J')
}
