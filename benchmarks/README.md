# VSIM Benchmarks

Reproducible single-core (`taskset -c 0`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`)
step-rate benchmarks comparing `vsim` (`-prod -no-prod-options -cflags -O3 -cflags -fno-lto`)
against a Python/NumPy CartPole RK4 baseline.

## Running

```bash
python3 benchmarks/run_benchmarks.py
```

Or compile and run the V benchmark binary directly from `~/.vmodules`:

```bash
v -no-parallel -prod -no-prod-options -cc gcc -cflags -O3 -cflags -fno-lto -o /tmp/vsim_bench ./vsim/benchmarks/vsim_bench.v
taskset -c 0 /tmp/vsim_bench
```
