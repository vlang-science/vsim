## Linked Issue
<!--
Required by Danger.js: a closing/reference keyword followed by the issue, on its own line.
Accepted: Closes|Fixes|Resolves|Refs|Part of + #123, owner/repo#123, or a full issue URL.
A bare #123 or a PR number in the title does not count. Text in HTML comments is ignored.
-->
Closes #

## Summary
<!-- Describe what this PR changes and why; reference ROADMAP.md context. -->

## Architecture & Safety Gate
- [ ] Changes fit into canonical modules (`physics/`, `control/`, `rl/`, `safety/`).
- [ ] Simulation-only default and hardware interlocks are preserved with negative safety tests.
- [ ] `vsl` (`vsl.la`, `vsl.ode`) and `vtl` (`vtl.Tensor[f64]`) are reused cleanly.

## Verification Checklist
- [ ] `v fmt -verify` passes on changed `.v` files
- [ ] `python3 tools/audit_public_docs.py --summary` reports `missing_public_docs=0`
- [ ] Sequential package tests and examples (`./bin/test`) pass locally (default and `--prod`)
- [ ] `v check-md -hide-warnings` passes on modified Markdown files
- [ ] `node --test .github/danger/dangerfile.test.mjs` passes
