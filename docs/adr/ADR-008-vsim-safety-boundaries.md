# ADR-008: Hard Simulation-Only Safety Interlock Architecture (`vsim`)

**Status:** Accepted  
**Organization Reference:** `vlang-science` `ADR-008`

## Decision

1. **Simulation-Only Default:** `SafetyInterlock` MUST default to `DeploymentMode.simulation_only`
   and route actuators only to `MockHardwareSink`.
2. **Compile-Time & Runtime Dual Gate:** Without `-d vsim_allow_hardware_actuation`,
   `hardware_notd_vsim_allow_hardware_actuation.v` unconditionally refuses `HardwareSink` actuation.
   Even when compiled with `-d vsim_allow_hardware_actuation`, `SafetyInterlock` refuses actuation
   unless a checksummed, passing `ValidationCertificate` is verified and every step passes
   position, velocity, torque, and finiteness bounds.
3. **Never Auto-Deploy:** Unverified or failing controllers are never auto-deployed to hardware.
