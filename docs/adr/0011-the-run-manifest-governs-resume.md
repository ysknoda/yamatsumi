---
status: accepted
---

# The run manifest governs `--resume`

Up to 1.0.0a4 a resumed run trusted whatever flags the new command line
carried. `phase_neb` only checked that the image directories named by
`--num-images` exist. A run started with `--num-images 7` and resumed
without the flag (default 5) would therefore take directories `00`-`06` and
treat `06`, an intermediate image, as the final endpoint, without any
message. (Read from the code; not reproduced.)

yamatsumi now writes `<work-dir>/yamatsumi_run.json` when a run starts: the
yamatsumi version and every flag. On `--resume` the flags fall into two
classes:

- **Structural** (`--num-images`, `--init`, `--final`, `--copy-dir`, and the
  Selective Dynamics mask of the images): a value that differs from the
  manifest is an error.
- **Tunable** (`--step-size`, `--force-tol`, `--path-force-tol`,
  `--max-iter`, `--optimizer` and the optimizer parameters, timeouts,
  logging): a value given explicitly on the command line overrides the
  manifest, and the change is appended to a history list in the manifest
  with the iteration at which it took effect. A flag not given is inherited
  from the manifest, not reset to its default.

A work directory without a manifest (created by 1.0.0a4 or earlier) is
adopted: yamatsumi warns, and writes a manifest from the current flags. It
still stops if the number of image directories is not `--num-images + 2`.

## Consequences

"Given explicitly" has to be distinguished from "left at the default", so
the parser can no longer rely on plain argparse defaults for tunable flags.

The stage-(b) run changed `--step-size` twice by stopping and resuming
(ADR 0009, Amendments 3 and 4). That stays possible, and is now recorded.

## Considered Options

- Require every flag to match. Rejected: changing the step size or raising
  `--max-iter` on a resume is the ordinary use of `--resume`.
- Warn only. Rejected: the `--num-images` case gives a wrong result, not a
  degraded one.
- Refuse work directories without a manifest. Rejected: existing runs,
  including the multi-day stage-(b) run, would become unresumable.

## Clarification (2026-11-30, at implementation)

A structural flag that is not given on the command line is inherited from
the manifest rather than compared with its default; only a value given
explicitly and different from the manifest is an error. That is what makes
the motivating case work: a run started with `--num-images 7` and resumed
without the flag continues with 7. The same inheritance applies to
`--phase plot` and `--phase verify`, which read the manifest but never
write it. A non-resume `--phase neb` after a separate `--phase init` takes
its tunable flags from the command line (defaults included) and records
any difference from the manifest as a change.
