---
status: accepted
---

# The eigenvector-tangent alignment is measured on the Cartesian Hessian

The alignment diagnostic compares the unstable direction at the climbing
image with the NEB tangent. Up to 1.0.0a4 the unstable direction was the
eigenvector VASP prints under "Eigenvectors and eigenvalues of the
dynamical matrix".

yamatsumi relaxes the path in Cartesian coordinates with a unit metric, so
its converged path is a Cartesian steepest-descent path, and at the saddle
that path is tangent to the negative-curvature eigenvector of the Cartesian
Hessian H. The dynamical matrix is D = M^(-1/2) H M^(-1/2). When all free
atoms have the same mass the two matrices share their eigenvectors; when
they do not, the eigenvectors differ, and the alignment of a perfectly
converged path would stay below 1. That VASP's printed eigenvectors are
those of D, not divided by sqrt(mass), is held at about 85% confidence
(UNCERTAIN). Both validation systems so far moved atoms of one element
only (Si; H with all Cu fixed), so they cannot show the difference.

The alignment is now computed from the `SECOND DERIVATIVES (NOT
SYMMETRIZED)` block of the phonon OUTCAR, which holds -H in eV/Ang^2 at the
default `NWRITE = 2`: read it, symmetrize, negate, diagonalize over the
free degrees of freedom, and compare the eigenvector of the single negative
eigenvalue with the tangent. The frequency list and the mode counts still
come from VASP's printed values. H and D have the same number of negative
eigenvalues (Sylvester's law of inertia), so the count is unaffected; a
disagreement between the two counts is reported as an error in the
Hessian read.

## Fact check, before the code changes

One IBRION = 5 run on the stage-(b) slab with the upper half of the Cu atoms
and both H atoms free (30 degrees of freedom), at light settings, since
only formats and definitions are tested. It settles two things: whether the
printed eigenvectors are mass-weighted (the H/Cu mass ratio is about 64),
and whether the row labels of the Hessian block (`1X`, `2X`, ...) number
the atoms of the POSCAR or only the free atoms. The existing stage-(b)
OUTCAR cannot settle the second, because its two free atoms are the first
two of the POSCAR. Excerpts become regression fixtures
([ADR 0007](0007-real-vasp-output-enters-the-repo-only-as-excerpts.md)).
The result is recorded here. One single point is timed first; a projected
total above two hours is put to the user before the run.

## Considered Options

- Divide VASP's eigenvector by sqrt(mass) and renormalize. Rejected: that
  is the Cartesian displacement of the vibrational mode, which is still not
  an eigenvector of H.
- Keep the printed eigenvector and document that the value is exact only
  for one element. Rejected: mixed-element paths (an adsorbate with a
  relaxing surface) are the ordinary case.

## Fact check results (VASP 6.6.1, 2026-11-30)

**Sign and units**, on the existing single-element phonon OUTCARs: the
block holds dF/dx = -H in eV/Ang^2. Diagonalising -sym(block)/m reproduces
VASP's frequency list to 0.006 meV (Si7 attempt 4, 21 modes) and 0.0001
meV (stage-(b) climbing image, 6 modes).

**Mixed-element run**, as decided above but with all 8 Cu atoms of the
upper two layers free (the user chose this over 4 Cu after the 2 h
projection was exceeded): the stage-(b) climbing image, H 2 + Cu 8 free,
30 degrees of freedom, 61 single points, ENCUT 350 eV, 4x4x1 k-points,
PREC = Normal, EDIFF = 1E-6, `NWRITE = 2`. Wall time 2 h 05 min (one timed
single point first: 275 s). Every SCF reached EDIFF (61 of 61).

- **Row labels number the atoms by their position in the POSCAR**: the free
  atoms are POSCAR atoms 1, 2, 5, 6, 9, 10, 13, 14, 17, 18, interleaved with
  fixed ones, and the block is labelled `1X` ... `18Z` with exactly those
  numbers. This is the convention `phonon._dof_indices` implements.
- **The printed eigenvectors are those of the mass-weighted dynamical
  matrix**, normalised to 1, not divided by sqrt(mass): over all 30 modes
  the smallest overlap with an eigenvector of M^-1/2 H M^-1/2 built from the
  block is 1.00000000, while the displacement reading (divided by sqrt(m))
  gives overlaps down to 0.644. The premise held at 85% above is confirmed.
- Frequencies from the block with the masses of the parameter summary
  (`POMASS = 1.00 63.55`) reproduce VASP's list to 0.0009 meV; one
  imaginary mode at 64.45 meV.
- On this system the Cartesian unstable mode and the printed eigenvector
  of the imaginary mode overlap by 0.981: the quantity 1.0.0a4 reported
  could not exceed 0.981 here even for a perfectly converged path. The
  stage-(b) value of 0.9776 (H only free) is unaffected, since one mass
  makes the two eigenvectors equal.

Excerpts committed under ADR 0007: the Hessian and eigenvector blocks, the
`POMASS` summary line, and the phonon POSCAR (written by yamatsumi), in
`tests/fixtures/real_vasp_excerpts/h2cu111_mixed_partial_*`.
