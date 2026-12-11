# Contributing to VSIM

Thank you for contributing to `vlang-science/vsim`. Please read this guide before writing code or
opening a pull request.

---

## Step 0 — Issue First (Mandatory Policy)

**Every new feature, refactor, API addition, or module change must be discussed in a GitHub issue
BEFORE you open a PR.**

1. Check [`ROADMAP.md`](ROADMAP.md) for planned milestones or open a new issue using
   [`.github/ISSUE_TEMPLATE/feature-request.yml`](.github/ISSUE_TEMPLATE/feature-request.yml)
   (or `bug-report.yml` / `documentation.yml`).
2. **Danger.js enforcement:** the PR description must contain a closing or reference keyword
   followed by an issue, for example `Closes #123`, `Fixes #123`, `Resolves #123`, `Refs #123`,
   or `Part of #123` outside HTML comments.

---

## Step 1 — Architecture & Safety Gate

Before creating any file, read [`AGENTS.md`](AGENTS.md),
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and [`SECURITY.md`](SECURITY.md).

- Reuse `vsl.la`, `vsl.ode`, and `vtl.Tensor[f64]` instead of duplicating linear algebra or
  tensor code.
- Keep `safety/` strictly simulation-only by default (`DeploymentMode.simulation_only`).
- Do **not** create new top-level directories or `*/v.mod` submodules without updating `AGENTS.md`,
  `docs/ARCHITECTURE.md`, and `.github/danger/danger-core.mjs` (`knownTopLevelDirs`).

---

## Step 2 — Coding, Doc, and Test Standards

- Format V files before committing (`v fmt -w <files>`).
- Every `pub fn`, `pub struct`, `pub interface`, `pub enum`, `pub type`, and `pub const` outside
  tests, examples, benchmarks, and C bindings must have an immediate `//` doc comment directly
  above it (skipping `@[...]` attributes):

```bash
python3 tools/audit_public_docs.py --summary
# Must print: missing_public_docs=0
```

- Tests live next to each package as `*_test.v`. Never chain multiple `or { return }` blocks inside
  one `fn test_*` (use one failure mode per test function with `if _ := ... { assert false }`).
- Benchmarks must separate `-prod` compilation from execution and warm up outside timing loops.

---

## Step 3 — Local Verification Before Opening a PR

Check that no other `v` process is running (`pgrep -a -x v || true`) and run sequential checks
from `~/.vmodules` under `systemd-run`:

```bash
flock /tmp/vlang_science_v.lock systemd-run --user --scope --quiet \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% \
  /usr/bin/env VJOBS=1 VMODULES="$HOME/.vmodules" \
  v -no-parallel -cc gcc test ./vsim/physics

python3 tools/audit_public_docs.py --summary
node --test .github/danger/dangerfile.test.mjs
```
