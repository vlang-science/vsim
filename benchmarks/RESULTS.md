# VSIM Reproducible Benchmark Results (`v0.1.0`)

Measured on `x86_64` (`AMD Ryzen 9 5900X`, `taskset -c 0`, `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`, `VJOBS=1`), V `0.5.3` (`2ff4c3d`,
`-prod -no-prod-options -cc gcc -cflags -O3 -cflags -fno-lto`)
vs `Python 3.14.10` / `NumPy 2.5.5` via `python3 benchmarks/run_benchmarks.py`.

| Workload | VSIM (`-prod`) | NumPy `2.5.5` | Relative Speedup | Notes |
|---|---|---|---|---|
| `CartPole RK4` (single env) | `1,386,411 steps/s` | `81,130 steps/s` | **`17.09x`** | Tight Pure-V struct RK4 stepping |
| `CartPole BatchEnv` (`n=64`, `vtl.Tensor`) | `604,683 env-steps/s` | `1,065,791 env-steps/s` | `0.57x` | Batched vectorized baseline; future SIMD optimization target |
