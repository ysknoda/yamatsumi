---
status: accepted
---

# An unconverged run still reports, and exit codes tell outcomes apart

Up to 1.0.0a4 a run that used up `--max-iter` printed a warning and exited
with status 0, without a result file, a plot, or the climbing-image
geometry. The stage-(b) script had to recover the last energies from the
log to check the climbing image
([ADR 0009](0009-stage-b-validates-against-sbh17-h2-cu111-with-a-frozen-surface.md),
Amendment 4), and no caller could tell a converged run from an unconverged
one by its exit status.

Every run that ends, converged or not, now writes
`yamatsumi_result.txt`, `yamatsumi_result.json` and the energy-profile
plot, with `converged` stated in both result files. The geometry file is
`TS_POSCAR` only for a converged run; an unconverged run writes
`CI_POSCAR`, so that a file named "TS" never holds an unconverged image.
No phonon check runs automatically on an unconverged path;
`--phase verify` runs it on request.

| exit code | meaning |
|---|---|
| 0 | converged, and the TS check passed or was skipped on request |
| 1 | error (`NEBError`, a failed VASP run, bad input) |
| 2 | stopped unconverged: `--max-iter`, a `STOP` file, or `--max-walltime` |
| 3 | converged, but the TS check failed or the phonon run failed |

A run stops cleanly at the next iteration boundary when
`<work-dir>/STOP` exists (the file is then removed), or when
`--max-walltime HOURS` would be exceeded: elapsed time plus the longest
iteration so far. The wall-time limit covers the NEB loop only. The phonon
check that follows convergence is not held to it, because its duration
cannot be predicted (13 minutes for Si7, 4.2 hours for H2/Cu(111)), and an
interrupted phonon check can be repeated with `--phase verify`.

## Consequences

Exit code 0 used to cover codes 2 and 3. Scripts that only test for 0 now
see a failure where they saw success; that is the purpose. Accepted as a
breaking change of an alpha release, and listed in the changelog.

## Considered Options

- Keep exit code 0 and put the outcome only in the JSON. Rejected: shell
  scripts and job scripts act on the exit status.
- Write `TS_POSCAR` in every case. Rejected: the name asserts something an
  unconverged run has not shown.
