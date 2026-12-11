# ADR-001: Ecosystem DAG and Non-Duplication Boundaries (`vsim`)

**Status:** Accepted  
**Organization Reference:** `vlang-science` `ADR-001` & `ADR-008`

## Decision

`vsim` builds strictly atop `vsl` (`v0.2.0-beta.6`) and `vtl` (`v0.2.0-beta.6`):

```text
vsl (deps: []) ──▶ vtl (deps: ['vsl']) ──▶ vsim (deps: ['vsl', 'vtl'])
```

- `vsim` delegates dense matrix algebra to `vsl.la`, adaptive ODE integration to `vsl.ode`,
  and batched RL observations/actions to `vtl.Tensor[f64]`.
- Lower-level libraries (`vsl`, `vtl`, `vql`, `vpqc`, `vdl`) never import `vsim`.
