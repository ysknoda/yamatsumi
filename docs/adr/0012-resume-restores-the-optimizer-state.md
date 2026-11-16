---
status: accepted
---

# `--resume` restores the optimizer state

Up to 1.0.0a4 `phase_neb` built fresh optimizer states on every start, so a
resumed FIRE run began again with zero velocity, `dt = dt0`, `alpha =
alpha0`, and no memory of which image was the climbing image. A resume was
therefore also an optimizer reset. In the stage-(b) run this made the cause
of the final convergence impossible to isolate
([ADR 0009](0009-stage-b-validates-against-sbh17-h2-cu111-with-a-frozen-surface.md),
Amendment 6: the FIRE change, the extra iterations, or the reset).

yamatsumi now saves, every iteration, each image's velocity, `dt`, `alpha`
and `n_pos`, and the previous climbing-image index, and `--resume` restores
them. The invariant that follows, and the acceptance test:

> With the mock VASP, a run interrupted at any iteration and finished with
> `--resume` produces the same image geometries, energies and iteration
> count, bit for bit, as the same run left uninterrupted.

`--reset-optimizer` discards the saved state, which is the old behaviour.
The state is also discarded, with a message, when the resume changes
`--optimizer`.

## Consequences

The checkpoint and the image POSCARs must describe the same iteration. A
run can be killed between the two writes, so the checkpoint carries the
iteration number and is written atomically (temporary file, then rename);
a checkpoint that does not match the state on disk is discarded with a
warning instead of being applied to the wrong geometry.

## Considered Options

- Keep resetting, and document it. Rejected: an interruption then changes
  the trajectory, and a resumed run cannot be compared with an
  uninterrupted one.
- Reset by default and restore on request. Rejected: the transparent
  behaviour should be the one that needs no flag.
