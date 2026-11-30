# Implementation plan: 1.0.0a4 to 1.0.0b1

Status: agreed with the user on 2026-11-16; stages 1-3 implemented on
2026-11-30 (see "Implementation status" at the end). The version number
stayed 1.0.0a4 until the beta gate passed (2026-11-30); released as 1.0.0b1.

Goal: a beta that the author and research group can rely on, on a
workstation or inside a single HPC job. The work is the set of defects
found by reading 1.0.0a4, the features that the two real-VASP validations
had to implement outside the package, and four method extensions. What is
left out, and why, is in
[ADR 0010](adr/0010-scope-boundary-of-the-beta-milestone.md).

Breaking changes to the command line and to output formats are accepted
while the package is an alpha. Each one is listed in `CHANGELOG.md`.

## Rules for every item

1. Write the regression test first and see it fail on the current code.
2. Make the change, then run the whole suite, not only the new tests.
3. A new OUTCAR parser is tested on a byte-for-byte excerpt of real VASP
   output ([ADR 0007](adr/0007-real-vasp-output-enters-the-repo-only-as-excerpts.md)),
   not only on a synthetic fixture.
4. No new dependency. The manifest, checkpoint, history and result files
   are JSON written with the standard library.
5. An item marked UNCERTAIN starts with its fact check; the result is
   recorded in the ADR named beside it.

## Stage 1: 1.0.0a5, defects

Order matters: 1.1 and 1.2 are the two that can give a wrong result without
any message, and 1.2 needs the manifest of 1.3.

| # | Item | Where | Decision |
|---|---|---|---|
| 1.1 | One shared INCAR parser that works on `;`-separated assignments. The phonon INCAR removes and appends single assignments. Start-up rejects an INCAR with a duplicated tag. | `directories.py`, `phonon.py` | [ADR 0013](adr/0013-an-incar-with-a-duplicated-tag-is-rejected.md) |
| 1.2 | `--resume` checks structural flags against the manifest and inherits tunable ones; explicit overrides are logged in the manifest. A work directory without a manifest is adopted with a warning; an image-directory count other than `--num-images + 2` is an error. | `cli.py`, `phases/neb_phase.py` | [ADR 0011](adr/0011-the-run-manifest-governs-resume.md) |
| 1.3 | Write `yamatsumi_run.json` (version, all flags, change history) at the start of a run, and `yamatsumi_result.json` beside `yamatsumi_result.txt`. `--phase plot` reads the JSON instead of matching strings in the text file. | new module, `phases/plot_phase.py` | ADR 0011 |
| 1.4 | Save the optimizer state and the previous climbing-image index every iteration, atomically and tagged with the iteration; restore on `--resume`; `--reset-optimizer`; discard on a changed `--optimizer` or a mismatched checkpoint. | `optimizers.py`, `phases/neb_phase.py` | [ADR 0012](adr/0012-resume-restores-the-optimizer-state.md) |
| 1.5 | A run that ends unconverged writes the result files, the plot and `CI_POSCAR`. Exit codes 0 / 1 / 2 / 3. | `phases/neb_phase.py`, `cli.py` | [ADR 0015](adr/0015-unconverged-runs-report-and-exit-codes-tell-outcomes-apart.md) |
| 1.6 | `--phonon-timeout` (default: none). `--vasp-timeout` no longer applies to the phonon run. Pass `--sanitize-mpi-env` on to the phonon run. | `phonon.py`, `cli.py` | below |
| 1.7 | Alignment from the Cartesian Hessian: parse `SECOND DERIVATIVES (NOT SYMMETRIZED)`, symmetrize, negate, diagonalize over the free degrees of freedom. Compare the count of negative eigenvalues with VASP's imaginary-mode count. | `outcar.py`, `phonon.py` | [ADR 0014](adr/0014-alignment-uses-the-cartesian-hessian.md) |
| 1.8 | Remove the stale "PROVISIONAL" comment on `DEFAULT_ZERO_MODE_TOL_MEV`; ADR 0006 closed the calibration. | `constants.py` | - |
| 1.9 | Start `CHANGELOG.md`; move "Notes on this version" out of the README into it. | docs | - |

Notes:

- 1.6: the H2/Cu(111) phonon check took 15 057 s for 6 degrees of freedom,
  about 20 minutes per single point. A `--vasp-timeout` sized for one
  single point would have killed it.
- 1.4 acceptance test: with the mock VASP, a run interrupted at an
  arbitrary iteration and resumed equals the uninterrupted run bit for bit
  (geometries, energies, iteration count). Run it for `fire` and `quickmin`,
  and with an interruption both at an iteration boundary and inside a VASP
  call.
- 1.2 needs to know whether a tunable flag was given explicitly. The parser
  therefore stops relying on argparse defaults for those flags.

### Fact checks in stage 1

| Check | How | Cost | Recorded in |
|---|---|---|---|
| Are VASP's printed eigenvectors mass-weighted? Do the Hessian row labels number POSCAR atoms or free atoms? | IBRION = 5 on the stage-(b) climbing image with the upper half of the Cu atoms (8 of 16) and both H atoms free: 30 degrees of freedom, 61 single points. Light settings (for example 4x4x1 k-points, 350 eV); only formats and definitions are tested, so the production settings are not needed, but every SCF must reach EDIFF. No relaxation. | UNCERTAIN: time one single point first; if the projected total exceeds 2 hours, ask the user before running. | ADR 0014 |
| Does VASP 6.6.1 use the first or the last assignment of a repeated INCAR tag? | Two single points on a small cell with `NSW` assigned twice in opposite orders. | minutes | ADR 0013 (data only; no code depends on it) |

The first run also yields the fixtures for 1.7 and for 3.2: a Hessian block
and an eigenvector block with two elements and with fixed and free atoms
mixed. Run one VASP job at a time (docs/real_vasp_validation.md).

## Stage 2: 1.0.0a6, features the validations needed

| # | Item | Details |
|---|---|---|
| 2.1 | `--perturb-images AMP`, `--seed` | Init phase, before the first VASP call. Free degrees of freedom only; mean displacement over the free atoms removed. Default 0. The TS check suggests `--perturb-images 0.05` when it finds two or more imaginary modes. [ADR 0019](adr/0019-image-perturbation-is-opt-in.md) |
| 2.2 | `--phase verify` | Builds the climbing image and its tangent from the current POSCARs and OUTCARs and runs the phonon check, converged path or not; the result states the current max\|F\| and whether the path is converged. A finished phonon OUTCAR whose geometry matches the climbing image is re-analysed, not re-run; `--rerun-phonon` forces a new run. |
| 2.3 | History | `convergence_history.csv` keeps its columns. New `history.jsonl`, one line per iteration: every image's energy and max\|F\|, the climbing image, each image's `dt` and `alpha`. Path snapshots as `history/iter_NNNN/XX.vasp` every `--snapshot-interval` iterations (default 1). |
| 2.4 | Clean stop | `<work-dir>/STOP`, checked at iteration boundaries and removed on stopping. `--max-walltime HOURS`: stop when elapsed time plus the longest iteration so far would exceed it. NEB loop only. Exit code 2. ADR 0015 |
| 2.5 | Smearing entropy | Parse `EENTRO` and `energy(sigma->0)`. Warn when \|T*S\| exceeds 1 meV per atom in any image. Report the `sigma->0` profile and barrier beside the `TOTEN` ones. [ADR 0018](adr/0018-the-barrier-is-the-climbing-image-free-energy-over-path-length.md) |
| 2.6 | Path warnings | Endpoint: max\|F\| over free degrees of freedom above `--force-tol`. Intermediate minimum: an image lower than both neighbours by more than `--intermediate-min-tol` (default 10 meV). Warnings only. |
| 2.7 | Validation scripts | `examples/si7_vacancy_vasp` and `examples/h2_cu111_vasp` call 2.1, 2.2 and the exit codes instead of their own copies (`perturb_images`, `perturb_h`, `part_ts_phonon`, `last_energy_profile`). |

Parameter sources:

| Value | Source | Confidence |
|---|---|---|
| 0.05 Ang perturbation (suggested, not default) | Used in Si7 attempt 4 and in stage (b); both reached a first-order saddle | high for these two systems; UNCERTAIN elsewhere |
| 1 meV/atom entropy limit | Validation criteria A8 and B8, after the VASP Wiki's smearing guidance | high |
| Endpoint force limit = `--force-tol` | A path cannot be converged more tightly than its endpoints are relaxed | high |
| 10 meV intermediate-minimum depth | Above the few-meV flatness of the gas-phase images in stage (b); below kT at 300 K, 25.9 meV | UNCERTAIN; hence a flag, and a warning only |

## Stage 3: 1.0.0b1, method extensions

| # | Item | Details |
|---|---|---|
| 3.1 | `--path-force-tol` | Converged when the climbing image is below `--force-tol` and all other images are below `--path-force-tol`. Default: equal to `--force-tol`. Smaller values rejected. Both residuals in the result files. [ADR 0016](adr/0016-convergence-has-separate-tolerances-for-the-climbing-image-and-the-path.md) |
| 3.2 | Partial-Hessian check | `--phonon-atoms 12,15-18` (1-based, POSCAR order), `--phonon-radius R` (adds free atoms within R Ang of those, minimum image, climbing-image geometry). Four-valued verdict: `verified`, `consistent_partial` (k of N), `failed`, `not_checked`. [ADR 0017](adr/0017-a-partial-hessian-check-is-reported-as-a-weaker-verdict.md) |
| 3.3 | Energy profile | x axis: cumulative 3N-dimensional Cartesian distance (Ang). Curve: cubic Hermite spline with slope -F.tau at each image. Barrier stays the climbing-image energy; the spline maximum is added when it differs by more than 1 meV. `neb.dat` in the VTST column layout. ADR 0018 |
| 3.4 | Phonon settings | `--phonon-potim` (0.015 Ang), `--phonon-nfree` (2; choices 2, 4), `--phonon-ediff` (1E-8). Copy the climbing image's WAVECAR into the phonon directory when there is one. |

Notes:

- 3.4 defaults are the values hard-coded in 1.0.0a4, under which both
  validations passed, so results stay comparable. That 0.015 Ang is also
  VASP's own default for IBRION = 5 is held at about 90% confidence; check
  the VASP Wiki when implementing.
- 3.3: the `neb.dat` column layout (image, distance, relative energy, force
  along the path, image) is quoted from memory. Check it against the VTST
  scripts before using the file name. The Hermite spline needs a
  finite-difference test: its derivative at each image must equal -F.tau,
  and it must pass through every energy.
- 3.2 depends on the label convention established by the stage-1 fact
  check.

### Gate for 1.0.0b1

- The whole test suite passes.
- Stage (a), the Si7 vacancy hop, is run again from scratch and meets
  criteria A1-A8 of docs/real_vasp_validation.md, unchanged. About 5 hours
  net on the validation machine (attempt 4 took 8 h 46 min including a
  3 h 44 min sleep). It exercises the resume, phonon and verdict paths that
  stages 1-3 rewrite.
- Stage (b) is not repeated (several days).

## Out of this plan

See ADR 0010: harmonic TST and zero-point corrections, a global L-BFGS,
energy-weighted springs, adding images and waypoints, YAML configuration,
`--log-file`, GitHub Actions, PyPI, a PDF manual, Python 3.9, a new
validation stage.

## Decision records written with this plan

ADRs 0010 to 0019. History format, the verify phase, the warning limits and
the phonon flags are specified here only: they are easy to change later.

## Implementation status (2026-11-30)

All items of stages 1-3 are implemented, with tests, merged into `main`
and released as 1.0.0b1 (tag `v1.0.0b1`). Deviations from the text above,
each also recorded in the ADR named:

| Item | Status | Note |
|---|---|---|
| 1.1 | done | VASP 6.6.1 uses the first of two assignments (ADR 0013, fact check) |
| 1.2, 1.3 | done | structural flags not given are inherited, not compared with defaults (ADR 0011 clarification) |
| 1.4 | done | checkpoint keyed on a SHA-256 of the image POSCARs; images read from disk every iteration (ADR 0012 notes); bit-identical resume tested for FIRE and Quick-Min, boundary and inside-VASP interruptions |
| 1.5 | done | |
| 1.6 | done | |
| 1.7 | done | sign and units of the Hessian block confirmed on the existing Si7 and H2/Cu(111) OUTCARs (frequencies reproduced to 0.006 and 0.0001 meV); the mixed-element run is recorded in ADR 0014 |
| 1.8, 1.9 | done | CHANGELOG.md |
| 2.1 | done | mean removed only when every atom is free (ADR 0019 clarification); reproduces the Si7 attempt-4 displacements bit for bit |
| 2.2 | done | a finished phonon run is recognised by its mode list and matching geometry and Selective Dynamics |
| 2.3-2.6 | done | |
| 2.7 | done | both scripts now call `--perturb-images`, `--phase verify`, and read `yamatsumi_result.json` |
| 3.1, 3.2 | done | |
| 3.3 | done | `neb.dat` layout and sign conventions checked against vtstscripts (ADR 0018) |
| 3.4 | done | POTIM default 0.015 Ang confirmed on the VASP Wiki. WAVECAR is reused only when the single points used `ISYM = 0` or `-1`: IBRION = 5 uses no symmetry, so a symmetry-reduced k-point set would not match. Whether VASP would read a mismatched WAVECAR gracefully is UNCERTAIN and not relied on |

Beta gate: passed on 2026-11-30 (fresh stage-(a) Si7 run, A1-A8 all PASS;
see docs/real_vasp_validation.md, "Beta gate rerun").
