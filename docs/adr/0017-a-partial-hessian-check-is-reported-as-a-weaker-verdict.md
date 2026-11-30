---
status: accepted
---

# A partial-Hessian TS check is reported as a weaker verdict

The finite-difference phonon check costs 6N single points for N free atoms:
378 for a 63-atom cell. `--phonon-atoms 12,15-18` (1-based, POSCAR order)
restricts the displaced atoms, and `--phonon-radius R` adds every free atom
within R Ang (minimum image, at the climbing-image geometry) of the listed
ones. The other atoms are fixed in the phonon POSCAR only. There is no
automatic selection and no default radius: no generally valid value can be
cited.

The Hessian of the selected atoms is a principal submatrix of the Hessian
of all free atoms, and the same holds after mass weighting. By Cauchy's
interlacing theorem a principal submatrix has at most as many negative
eigenvalues as the full matrix. So:

| imaginary modes in the partial Hessian | what it shows about the full one |
|---|---|
| 2 or more | at least 2: not a first-order saddle, for certain |
| 1 | at least 1: consistent with a transition state, not proof |
| 0 | nothing |

A single boolean cannot carry this. The TS verdict becomes one of four
values, in the result files and in the plot:

- `verified`: exactly one imaginary mode in the Hessian of all free atoms;
- `consistent_partial`: exactly one in a partial Hessian, with the number
  of atoms displaced and free (k of N) stated beside it;
- `failed`: any other count, or a failed phonon run;
- `not_checked`.

Atoms fixed by Selective Dynamics in the NEB itself are not part of the
problem being solved, so a Hessian over all atoms the NEB moves is
`verified`, as in stage (b) (six H coordinates, all Cu fixed). A partial
Hessian has no translational modes, so the three-zero-modes warning of
[ADR 0006](0006-imaginary-mode-counting-uses-a-zero-mode-threshold.md)
applies only to an unconstrained cell.

For exit codes
([ADR 0015](0015-unconverged-runs-report-and-exit-codes-tell-outcomes-apart.md)),
`consistent_partial` counts as passed: the user asked for the cheaper check.

## Considered Options

- Report a partial check as verified. Rejected: it claims more than the
  calculation shows.
- Pick the atoms automatically from the endpoint displacements. Rejected:
  it needs a displacement threshold with no source, and a wrong automatic
  choice is harder to notice than an explicit list.
