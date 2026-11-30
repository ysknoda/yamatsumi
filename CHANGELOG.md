# Changelog

All notable changes to yamatsumi. The package is a beta release: command
lines and output formats may change between releases, and every such
change is listed here under **Breaking**.

## 1.0.0b1 (2026-11-30)

The work of docs/implementation_plan.md, stages 1-3. Decisions:
ADR 0010-0019. Beta gate passed: a fresh stage-(a) Si7 run met A1-A8
(docs/real_vasp_validation.md).

### Breaking

- **Exit codes** (ADR 0015): 0 converged and the TS check passed or was
  skipped on request; 1 error; 2 stopped unconverged (`--max-iter`, a
  `STOP` file, `--max-walltime`); 3 converged but the TS check failed or
  its phonon run failed. 1.0.0a4 exited 0 in the cases now given 2 and 3.
- **An INCAR that assigns a tag twice is rejected** at start-up, also with
  `--allow-vasp-relaxation` (ADR 0013). VASP 6.6.1 uses the first
  assignment, 1.0.0a4 read the last, so `NSW = 3 ... NSW = 0` passed the
  single-point guard while VASP relaxed the ions.
- **`--resume` inherits flags from the run manifest** (ADR 0011): a flag not
  given is taken from the run, not reset to its default; a structural flag
  (`--num-images`, `--init`, `--final`, `--copy-dir`) given with another
  value is an error.
- **`--resume` restores the optimizer state** (ADR 0012) instead of
  restarting FIRE / Quick-Min. `--reset-optimizer` gives the old behaviour.
- **Unconverged runs write their result** (ADR 0015): result files, plot
  and `CI_POSCAR` (never `TS_POSCAR`), with `Converged : False`.
- **The energy profile is plotted against path length** (Ang) with a cubic
  Hermite spline whose slope at each image is -F.tau (ADR 0018). Barriers
  are unchanged.
- `--vasp-timeout` no longer applies to the phonon run; see
  `--phonon-timeout`.

### Fixed

- The phonon INCAR lost the neighbours of a removed tag on a `;` line
  (`EDIFF = 1E-6 ; ENCUT = 400` dropped ENCUT) and kept a tag that was not
  first on its line (`... ; NSW = 0` beside the appended `NSW = 1`). All
  INCAR handling now goes through one assignment-level parser (ADR 0013).
- `--resume` without `--num-images` on a run started with another value
  took an intermediate image as the final endpoint (ADR 0011).
- `--sanitize-mpi-env` was not passed to the phonon run.
- The eigenvector-tangent alignment compared the mass-weighted VASP
  eigenvector with the Cartesian tangent; with free atoms of different
  masses it could not reach 1 on a converged path. It is now computed
  from the Cartesian Hessian block of the phonon OUTCAR (ADR 0014).
- A stale `TS_POSCAR` is removed when a later result is unconverged.

### Added

- `yamatsumi_run.json` (run manifest), `yamatsumi_result.json`,
  `optimizer_state.json`, `history.jsonl`, `history/iter_NNNN/` path
  snapshots (`--snapshot-interval`), and `neb.dat` in the VTST layout.
- `--phase verify`: phonon check of the current climbing image, converged
  path or not; a finished phonon run of the same geometry is re-analysed
  (`--rerun-phonon` forces a new one).
- `--path-force-tol`: a separate threshold for the images other than the
  climbing image (default: `--force-tol`) (ADR 0016).
- `--phonon-atoms`, `--phonon-radius`: partial-Hessian TS check with the
  verdict `consistent_partial` (ADR 0017); the TS verdict is now one of
  `verified`, `consistent_partial`, `failed`, `not_checked`.
- `--phonon-potim`, `--phonon-nfree`, `--phonon-ediff`, `--phonon-timeout`;
  the phonon run starts from the climbing image's WAVECAR when the single
  points used no symmetry (`ISYM = 0` or `-1`).
- `--perturb-images AMP`, `--seed`: seeded perturbation of the intermediate
  images, off by default (ADR 0019).
- `STOP` file in the work directory and `--max-walltime HOURS`: stop at an
  iteration boundary.
- Warnings: smearing entropy above 1 meV/atom (with the `energy(sigma->0)`
  barrier reported beside the TOTEN one), an endpoint relaxed less tightly
  than `--force-tol`, an intermediate minimum deeper than
  `--intermediate-min-tol` (default 10 meV).
- The validation scripts in `examples/` use these features instead of
  their own copies.

## 1.0.0a4 and earlier

From the README of 1.0.0a4 ("Notes on this version"):

Earlier single-file versions of this script had three correctness issues,
fixed in 1.0.0a1:

- Non-orthogonal lattices (hexagonal, monoclinic, triclinic, or any sheared
  cell) previously had their Cartesian<->Direct coordinate conversion
  silently corrupted on every optimiser step. Regression-tested in
  `tests/test_geometry.py`.
- The POSCAR "universal scaling factor" (including VASP's negative-scale
  "target cell volume" convention) was not applied consistently; it is now
  resolved and baked into the lattice once at parse time.
  Regression-tested in `tests/test_poscar.py`.
- Selective Dynamics (per-atom fixed/free flags) were parsed but then
  silently discarded. They are now preserved through read/write and
  enforced throughout the NEB force engine and every optimiser.

A later code-quality audit found and fixed two further issues:

- `--optimizer quickmin` applied its adaptive `step_size / max_force` scale
  factor to the position update twice, so the displacement blew up past
  the `--step-size` cap as the force shrank (a 1e-4 eV/Ang residual with
  `--step-size 0.05` produced a 25 Ang step). Any past run using
  `--optimizer quickmin` should be re-checked.
- `--rate-estimate arrhenius` with a non-positive `--temperature` (or
  `--attempt-freq`) raised `ZeroDivisionError` only after the NEB had
  converged. Both are validated before the loop.

A second audit pass added:

- Resuming a run that had used up every iteration crashed with a bare
  `IndexError`; it now says so and asks for a larger `--max-iter`.
- Numeric CLI values are validated up front (`--log-interval 0`,
  non-positive `--step-size`, negative `--spring-const`,
  `--vasp-timeout 0`, ...).
- `--path-interpolation idpp` with a duplicated atom produced NaN
  coordinates silently; it now reports which two atoms coincide.

1.0.0a2-a4 (2026-10): VTST optimizer semantics with FIRE as the default
(ADR 0002, amended twice), unconverged SCF as a hard failure (ADR 0003),
two-digit image directories (ADR 0005), zero-mode threshold for the
imaginary-mode count (ADR 0006), unwrapping of a VASP-wrapped final
endpoint (ADR 0001), `--skip-ts-verification`, `--version`, and the
stage-(a) and stage-(b) real-VASP validations.
