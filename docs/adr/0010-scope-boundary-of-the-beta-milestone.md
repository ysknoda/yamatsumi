---
status: accepted
---

# Scope boundary: what yamatsumi will not do

yamatsumi is a CI-NEB driver for VASP, used by its author and research group
on a workstation or inside a single HPC job. The 1.0.0b1 milestone hardens
that use (docs/implementation_plan.md). The following are outside the scope
and are not to be added piecemeal:

- **Calculators other than VASP.** The parsers, the single-point INCAR guard,
  the SCF check (ADR 0003) and the phonon check all rest on VASP's file
  formats. There is no calculator abstraction, and none is planned.
- **Variable-cell NEB (solid-state NEB).** Every image shares the lattice of
  the initial endpoint, and endpoints with different lattices are rejected.
- **Job-scheduler integration.** yamatsumi runs VASP as a child process. It
  does not submit one queue job per image or poll a scheduler.
- **Endpoint relaxation.** Unchanged from
  [ADR 0004](0004-yamatsumi-does-not-relax-endpoints.md).

## Deferred, not rejected

These were considered for 1.0.0b1 and left out. Each can be reopened without
contradicting this ADR:

- Harmonic transition-state-theory rates (Vineyard prefactor) and zero-point
  corrections. They need a phonon calculation at the initial state as well.
  First candidate for the milestone after 1.0.0b1.
- A global (all-image) L-BFGS optimizer, and energy-weighted springs. The
  gas-phase oscillation of the H2/Cu(111) run
  ([ADR 0009](0009-stage-b-validates-against-sbh17-h2-cu111-with-a-frozen-surface.md))
  was never reproduced on an analytic surface, so there is no test that
  would show whether either cures it.
- Adding images to a converged path, and a user-supplied waypoint image.
- A multi-element real-VASP validation stage (c), and a repeat of stage (b).
- YAML configuration, a `--log-file` option, CI on GitHub Actions, PyPI
  publication, a PDF manual, and dropping Python 3.9. These belong to a
  public release, not to the beta.

## Considered Options

- Add a calculator interface now so other codes can follow. Rejected: with
  one calculator the interface would be guessed, and every robustness check
  made so far is VASP-specific.
