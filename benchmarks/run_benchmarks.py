#!/usr/bin/env python3
"""Reproducible benchmark runner comparing VSIM (-prod) CartPole RK4 vs Python/NumPy."""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

VSIM_ROOT = Path(__file__).resolve().parent.parent
VMODULES_HOME = Path.home() / ".vmodules"


def pinned_cmd(cmd: list[str]) -> list[str]:
    if shutil.which("taskset"):
        return ["taskset", "-c", "0", *cmd]
    return cmd


def pin_self_cpu0() -> None:
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {0})
        except OSError:
            pass


def cartpole_deriv_np(state: np.ndarray, force: float) -> np.ndarray:
    mc, mp, length, g = 1.0, 0.1, 0.5, 9.81
    mt = mc + mp
    _, x_dot, theta, theta_dot = state
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    temp = (force + mp * length * theta_dot * theta_dot * sin_t) / mt
    denom = length * (1.0 - (mp * cos_t * cos_t) / mt)
    theta_dd = (g * sin_t - cos_t * temp) / denom
    x_dd = temp - (mp * length * theta_dd * cos_t) / mt
    return np.array([x_dot, x_dd, theta_dot, theta_dd], dtype=np.float64)


def numpy_single_cartpole_rk4_bench(steps: int) -> float:
    dt = 0.02
    s = np.array([0.01, 0.02, 0.05, -0.01], dtype=np.float64)
    for i in range(1000):
        force = 10.0 if (i & 1) == 0 else -10.0
        k1 = cartpole_deriv_np(s, force)
        k2 = cartpole_deriv_np(s + 0.5 * dt * k1, force)
        k3 = cartpole_deriv_np(s + 0.5 * dt * k2, force)
        k4 = cartpole_deriv_np(s + dt * k3, force)
        s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if abs(s[2]) > 1.0:
            s[2] = 0.05
            s[0] = 0.0

    s = np.array([0.01, 0.02, 0.05, -0.01], dtype=np.float64)
    t0 = time.perf_counter()
    for i in range(steps):
        force = 10.0 if (i & 1) == 0 else -10.0
        k1 = cartpole_deriv_np(s, force)
        k2 = cartpole_deriv_np(s + 0.5 * dt * k1, force)
        k3 = cartpole_deriv_np(s + 0.5 * dt * k2, force)
        k4 = cartpole_deriv_np(s + dt * k3, force)
        s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if abs(s[2]) > 1.0:
            s[2] = 0.05
            s[0] = 0.0
    elapsed = time.perf_counter() - t0
    return steps / elapsed


def numpy_batch_cartpole_rk4_bench(num_envs: int, batch_steps: int) -> float:
    dt = 0.02
    mc, mp, length, g = 1.0, 0.1, 0.5, 9.81
    mt = mc + mp

    def deriv_batch(st: np.ndarray, force: np.ndarray) -> np.ndarray:
        sin_t = np.sin(st[:, 2])
        cos_t = np.cos(st[:, 2])
        td = st[:, 3]
        temp = (force + mp * length * td * td * sin_t) / mt
        denom = length * (1.0 - (mp * cos_t * cos_t) / mt)
        theta_dd = (g * sin_t - cos_t * temp) / denom
        x_dd = temp - (mp * length * theta_dd * cos_t) / mt
        return np.stack([st[:, 1], x_dd, td, theta_dd], axis=1)

    st = np.tile(np.array([0.01, 0.02, 0.05, -0.01]), (num_envs, 1))
    force = np.where((np.arange(num_envs) & 1) == 0, -10.0, 10.0)
    for _ in range(100):
        k1 = deriv_batch(st, force)
        k2 = deriv_batch(st + 0.5 * dt * k1, force)
        k3 = deriv_batch(st + 0.5 * dt * k2, force)
        k4 = deriv_batch(st + dt * k3, force)
        st = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        mask = np.abs(st[:, 2]) > 0.20944
        st[mask] = np.array([0.01, 0.02, 0.05, -0.01])

    st = np.tile(np.array([0.01, 0.02, 0.05, -0.01]), (num_envs, 1))
    t0 = time.perf_counter()
    for _ in range(batch_steps):
        k1 = deriv_batch(st, force)
        k2 = deriv_batch(st + 0.5 * dt * k1, force)
        k3 = deriv_batch(st + 0.5 * dt * k2, force)
        k4 = deriv_batch(st + dt * k3, force)
        st = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        mask = np.abs(st[:, 2]) > 0.20944
        if np.any(mask):
            st[mask] = np.array([0.01, 0.02, 0.05, -0.01])
    elapsed = time.perf_counter() - t0
    return (num_envs * batch_steps) / elapsed


def run_vsim_benchmarks() -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="vsim_bench_") as tmp:
        tmp_path = Path(tmp)
        vsim_bin = tmp_path / "vsim_bench.bin"
        v_cmd = [
            "v",
            "-no-parallel",
            "-prod",
            "-no-prod-options",
            "-cc",
            "gcc",
            "-cflags",
            "-O3",
            "-cflags",
            "-fno-lto",
            "-o",
            str(vsim_bin),
            str(VSIM_ROOT / "benchmarks" / "vsim_bench.v"),
        ]
        vmod_env = str(VMODULES_HOME)
        if shutil.which("systemd-run") and os.environ.get("CI") != "true":
            cmd = [
                "flock",
                "/tmp/vlang_science_v.lock",
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                f"--working-directory={VMODULES_HOME}",
                "-p",
                "MemoryMax=2G",
                "-p",
                "MemorySwapMax=0",
                "-p",
                "CPUQuota=150%",
                "/usr/bin/env",
                "VJOBS=1",
                f"VMODULES={vmod_env}",
                *v_cmd,
            ]
        else:
            cmd = v_cmd

        env = os.environ.copy()
        env["VJOBS"] = "1"
        env["VMODULES"] = vmod_env
        subprocess.run(cmd, cwd=VMODULES_HOME, env=env, check=True)

        res = subprocess.run(pinned_cmd([str(vsim_bin)]), capture_output=True, text=True, check=True)
        return [json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()]


def main() -> int:
    pin_self_cpu0()
    v_ver = subprocess.check_output(["v", "--version"], text=True).strip()
    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0].strip()
    print(f"Host: {platform.machine()} / {platform.platform()}")
    print(f"V: {v_ver} | GCC: {gcc_ver}")
    print(f"Python: {platform.python_version()} | NumPy: {np.__version__}")
    print("Flags: -prod -no-prod-options -cflags -O3 -cflags -fno-lto (taskset -c 0, OPENBLAS_NUM_THREADS=1)")
    print()

    rows = run_vsim_benchmarks()
    for row in rows:
        kind = row["kind"]
        if kind == "cartpole_rk4_single":
            np_sps = numpy_single_cartpole_rk4_bench(25000)
            ratio = row["steps_per_sec"] / np_sps
            print(
                f"CartPole RK4 (single env): VSIM={row['steps_per_sec']:,.0f} steps/s | "
                f"NumPy={np_sps:,.0f} steps/s | speedup={ratio:.2f}x"
            )
        elif kind == "cartpole_batch_vtl":
            np_sps = numpy_batch_cartpole_rk4_bench(row["num_envs"], 2000)
            ratio = row["steps_per_sec"] / np_sps
            print(
                f"CartPole BatchEnv (n={row['num_envs']}, vtl.Tensor): VSIM={row['steps_per_sec']:,.0f} env-steps/s | "
                f"NumPy={np_sps:,.0f} env-steps/s | speedup={ratio:.2f}x"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
