module rl

struct RolloutAccum {
mut:
	reward_sum f64
	obs_ptr    voidptr
}

fn test_rollout_scratch_bounded_episodes() {
	mut scratch := RolloutScratch.new(32 * 1024)
	defer {
		scratch.free()
	}
	mut acc := RolloutAccum{}
	mut initial_cap := 0
	for ep in 0 .. 200 {
		scratch.step(mut acc, fn (mut state RolloutAccum) {
			mut obs := []f64{len: 128}
			for i in 0 .. obs.len {
				obs[i] = f64(i) * 0.01
			}
			state.reward_sum += obs[127]
		})
		if ep == 0 {
			assert scratch.used() > 0
			initial_cap = scratch.capacity()
		}
		scratch.reset()
		assert scratch.used() == 0
	}
	assert scratch.capacity() == initial_cap
	assert acc.reward_sum > 250.0
}

fn test_rollout_scratch_temp_step_reclaims() {
	mut scratch := RolloutScratch.new(32 * 1024)
	defer {
		scratch.free()
	}
	mut acc := RolloutAccum{}
	scratch.step(mut acc, fn (mut state RolloutAccum) {
		base := []f64{len: 32, init: f64(index)}
		state.obs_ptr = base.data
	})
	assert scratch.owns(acc.obs_ptr)
	baseline := scratch.used()

	scratch.temp_step(mut acc, fn (mut state RolloutAccum) {
		actions := []f64{len: 256, init: f64(index)}
		state.reward_sum = actions[255]
	})
	assert acc.reward_sum == 255.0
	assert scratch.used() == baseline
}
