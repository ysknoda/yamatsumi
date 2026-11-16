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
