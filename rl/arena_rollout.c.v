module rl

import arena

// RolloutScratch wraps V's standard library `vlib/arena` to provide bounded-memory,
// thread-local scratch workspaces for RL episode and batch rollout loops without GC churn.
@[noinit]
pub struct RolloutScratch {
mut:
	backing arena.Arena
}

// RolloutScratch.new allocates a reusable rollout scratch arena backed by `vlib/arena`.
// Call `free()` when the rollout runner is torn down.
pub fn RolloutScratch.new(chunk_size int) RolloutScratch {
	size := if chunk_size > 0 { chunk_size } else { 64 * 1024 }
	return RolloutScratch{
		backing: arena.new(chunk_size: size)
	}
}

// step executes `work(mut ctx)` with the rollout arena active on the current thread.
// Call `reset()` between episodes or rollout steps to reuse committed memory without growth.
pub fn (mut s RolloutScratch) step[T](mut ctx T, work fn (mut T)) {
	s.backing.push()
	defer {
		s.backing.pop()
	}
	work(mut ctx)
}

// temp_step executes `work(mut ctx)` inside a nested temporary arena mark and
// immediately reclaims scratch allocations when the step returns.
pub fn (mut s RolloutScratch) temp_step[T](mut ctx T, work fn (mut T)) {
	mark := s.backing.temp_begin()
	s.backing.push()
	defer {
		s.backing.pop()
		s.backing.temp_end(mark)
	}
	work(mut ctx)
}

// used returns the bytes currently used in the rollout scratch arena.
pub fn (s &RolloutScratch) used() int {
	return s.backing.used()
}

// capacity returns the committed byte capacity of the rollout scratch arena.
pub fn (s &RolloutScratch) capacity() int {
	return s.backing.capacity()
}

// owns reports whether `ptr` points inside the rollout scratch arena.
pub fn (s &RolloutScratch) owns(ptr voidptr) bool {
	return s.backing.owns(ptr)
}

// reset reclaims all rollout scratch allocations while keeping one backing chunk for reuse.
pub fn (mut s RolloutScratch) reset() {
	s.backing.reset()
}

// free releases all memory owned by the rollout scratch arena.
pub fn (mut s RolloutScratch) free() {
	s.backing.free()
}
