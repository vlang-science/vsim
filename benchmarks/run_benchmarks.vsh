#!/usr/bin/env -S v run

// Reproducible single-core benchmark runner for VSIM (-prod) CartPole RK4.
import json2
import os

struct BenchRow {
	kind          string
	num_envs      int
	steps_per_sec f64
}

fn run_process(exe string, args []string, cwd string, extra_env map[string]string, capture bool) !(int, string) {
	mut p := os.new_process(exe)
	p.set_args(args)
	if cwd.len > 0 {
		p.set_work_folder(cwd)
	}
	if extra_env.len > 0 {
		mut env_map := os.environ()
		for k, v in extra_env {
			env_map[k] = v
		}
		p.set_environment(env_map)
	}
	if capture {
		p.set_redirect_stdio()
	}
	p.run()
	mut out := ''
	if capture {
		out = p.stdout_slurp()
		err_out := p.stderr_slurp()
		if err_out.len > 0 {
			eprint(err_out)
		}
	}
	p.wait()
	code := p.code
	p.close()
	return code, out
}

fn format_commas(val f64) string {
	s := '${val:.0f}'
	if s.len <= 3 {
		return s
	}
	mut parts := []string{}
	mut idx := s.len
	for idx > 3 {
		parts << s[idx - 3..idx]
		idx -= 3
	}
	parts << s[0..idx]
	parts.reverse_in_place()
	return parts.join(',')
}

fn main() {
	vsim_root := os.dir(os.dir(os.real_path(@FILE)))
	vsim_parent := os.dir(vsim_root)
	vmod_home := os.getenv_opt('VMODULES') or {
		if os.exists(os.join_path(vsim_parent, 'vsl')) {
			vsim_parent
		} else {
			os.join_path(os.home_dir(), '.vmodules')
		}
	}

	v_exe := os.find_abs_path_of_executable('v') or {
		eprintln('error: v executable not found in PATH')
		exit(1)
	}
	_, v_ver_raw := run_process(v_exe, ['--version'], '', map[string]string{}, true) or {
		0, 'unknown'
	}
	v_ver := v_ver_raw.trim_space()

	mut gcc_ver := 'unavailable'
	if gcc_exe := os.find_abs_path_of_executable('gcc') {
		_, gcc_raw := run_process(gcc_exe, ['--version'], '', map[string]string{}, true) or {
			0, 'unknown'
		}
		lines := gcc_raw.split_into_lines()
		if lines.len > 0 {
			gcc_ver = lines[0].trim_space()
		}
	}

	u := os.uname()
	println('Host: ${u.machine} / ${u.sysname} ${u.release}')
	println('V: ${v_ver} | GCC: ${gcc_ver}')
	println('Flags: -prod -no-prod-options -cflags -O3 -cflags -fno-lto (taskset -c 0)')
	println('')

	tmp_dir := os.join_path(os.temp_dir(), 'vsim_bench_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {
		eprintln('error: failed to create temp dir ${tmp_dir}: ${err}')
		exit(1)
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	vsim_bin := os.join_path(tmp_dir, 'vsim_bench.bin')
	bench_src := os.join_path(vsim_root, 'benchmarks', 'vsim_bench.v')
	v_args := ['-no-parallel', '-prod', '-no-prod-options', '-cc', 'gcc', '-cflags', '-O3', '-cflags',
		'-fno-lto', '-o', vsim_bin, bench_src]

	is_ci := os.getenv('CI') == 'true'
	flock_exe := os.find_abs_path_of_executable('flock') or { '' }
	systemd_exe := os.find_abs_path_of_executable('systemd-run') or { '' }

	mut build_code := 0
	if !is_ci && flock_exe.len > 0 && systemd_exe.len > 0 {
		mut cmd_args := [
			'/tmp/vlang_science_v.lock',
			systemd_exe,
			'--user',
			'--scope',
			'--quiet',
			'--working-directory=${vmod_home}',
			'-p',
			'MemoryMax=2G',
			'-p',
			'MemorySwapMax=0',
			'-p',
			'CPUQuota=150%',
			'/usr/bin/env',
			'VJOBS=1',
			'VMODULES=${vmod_home}',
			v_exe,
		]
		cmd_args << v_args
		build_code, _ = run_process(flock_exe, cmd_args, vmod_home, map[string]string{}, false) or {
			eprintln('error: build failed: ${err}')
			exit(1)
		}
	} else {
		build_code, _ = run_process(v_exe, v_args, vmod_home, {
			'VJOBS':    '1'
			'VMODULES': vmod_home
		}, false) or {
			eprintln('error: build failed: ${err}')
			exit(1)
		}
	}
	if build_code != 0 {
		exit(build_code)
	}

	taskset_exe := os.find_abs_path_of_executable('taskset') or { '' }
	mut run_exe := vsim_bin
	mut run_args := os.args[1..].clone()
	if taskset_exe.len > 0 {
		run_exe = taskset_exe
		mut pinned := ['-c', '0', vsim_bin]
		pinned << os.args[1..]
		run_args = pinned.clone()
	}

	run_code, out := run_process(run_exe, run_args, '', map[string]string{}, true) or {
		eprintln('error: benchmark execution failed: ${err}')
		exit(1)
	}
	if run_code != 0 {
		exit(run_code)
	}

	for raw_line in out.split_into_lines() {
		line := raw_line.trim_space()
		if line.len == 0 {
			continue
		}
		row := json2.decode[BenchRow](line) or {
			eprintln('error: failed to parse benchmark JSON "${line}": ${err}')
			exit(1)
		}
		if row.kind == 'cartpole_rk4_single' {
			println('CartPole RK4 (single env): VSIM=${format_commas(row.steps_per_sec)} steps/s')
		} else if row.kind == 'cartpole_batch_vtl' {
			println('CartPole BatchEnv (n=${row.num_envs}, vtl.Tensor): VSIM=${format_commas(row.steps_per_sec)} env-steps/s')
		} else {
			println(line)
		}
	}
}
