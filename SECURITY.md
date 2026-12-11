# Security & Physical Safety Policy

## Supported Versions

Security and safety fixes are prepared for the latest release and the `main` branch of
`vlang-science/vsim`. Users should upgrade to the latest release to receive fixes.

## Simulation-Only Default & Physical Actuation Gate

`vsim` is designed for physics simulation, control synthesis, and reinforcement learning research.
Unverified controllers or software bugs can cause physical damage or injury if connected directly to
motors or robotic actuators. Therefore:

1. **Simulation-Only Default:** All builds default to `DeploymentMode.simulation_only`.
   `SafetyInterlock.actuate_hardware` unconditionally refuses hardware actuation in default builds.
2. **Explicit Compile-Time Opt-In:** Hardware-in-the-loop (HIL) dispatch requires explicit
   compilation with `-d vsim_allow_hardware_actuation`.
3. **Mandatory Verification Certificate:** Even with `-d vsim_allow_hardware_actuation`,
   `SafetyInterlock` refuses `hardware_hil_opt_in` mode and refuses `actuate_hardware` unless
   supplied a verified, SHA-256 checksummed `ValidationCertificate` with `passed == true` from
   simulation envelope verification, AND all runtime joint/velocity/torque limits pass.

## Reporting a Vulnerability

Please report suspected vulnerabilities (including safety-interlock bypasses, certificate forgery
vectors, or numerical/overflow bugs) through GitHub's private vulnerability reporting feature on the
[VSIM Security page](https://github.com/vlang-science/vsim/security) or privately to the
`vlang-science` maintainers. Do not disclose safety bypasses in public issues or pull requests.

Maintainers acknowledge private reports within 72 hours and disclose after a patched release is
available.
