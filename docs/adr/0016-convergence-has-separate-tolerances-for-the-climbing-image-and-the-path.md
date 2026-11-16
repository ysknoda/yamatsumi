---
status: accepted
---

# Convergence has separate tolerances for the climbing image and the path

A run converged when max|F_NEB| over all intermediate images fell below
`--force-tol`. In the stage-(b) H2/Cu(111) run the climbing image was steady
to 2 meV from iteration 68, with a residual force of 0.0018 eV/Ang on its H
atoms, while the run needed 160 iterations: the images 4-5 Ang above the
surface sit where the energy is flat to a few meV and the tangent is poorly
defined, and their forces kept the global maximum up
([ADR 0009](0009-stage-b-validates-against-sbh17-h2-cu111-with-a-frozen-surface.md)).
The barrier and the TS geometry depend on the climbing image; the other
images only have to hold the tangent there.

`--path-force-tol` is added. A run is converged when the climbing image is
below `--force-tol` **and** every other intermediate image is below
`--path-force-tol`. The default of `--path-force-tol` is the value of
`--force-tol`, so a command line that does not mention it behaves as
before. A value below `--force-tol` is rejected. Both residuals are written
to the result files, so a result obtained with a looser path tolerance
always says so.

Before the climbing image is active (`--ci-start-iter`), all images are
held to `--force-tol`.

## Considered Options

- Keep the single global criterion. Rejected: it spends most of a run on
  images that do not enter the result, as stage (b) showed.
- Judge convergence on the climbing image alone. Rejected: an unrelaxed
  path gives a wrong tangent at the climbing image, and so a wrong saddle,
  while the run reports success. A finite path tolerance keeps that bounded
  and visible.
- Choose a looser default for the path. Rejected: no value has been
  validated. How loose the path may be before the climbing image moves is
  UNCERTAIN and system dependent.
