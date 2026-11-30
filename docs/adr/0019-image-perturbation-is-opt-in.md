---
status: accepted
---

# Random perturbation of the images is opt-in

When the endpoints are related by a symmetry operation, the interpolated
path and every NEB force on it keep that symmetry, and CI-NEB can only
reach a stationary point inside the symmetric subspace. In Si7 attempt 3
that was a saddle with three imaginary modes
([ADR 0008](0008-si7-ts-criterion-is-an-energy-bound-not-the-bond-midpoint.md)).
Both real-VASP validations then displaced the intermediate images by a
seeded random vector of at most 0.05 Ang, each with its own copy of the
code, and both reached a first-order saddle.

That code moves into the package as `--perturb-images AMP` (largest
displacement of any atom, in Ang) with `--seed`, applied in the init phase
before the first VASP call. Only degrees of freedom that Selective
Dynamics leaves free are displaced, and the mean displacement over the
free atoms is removed, so an image is not translated. The seed is stored
in the run manifest
([ADR 0011](0011-the-run-manifest-governs-resume.md)).

The default is 0: no perturbation. When the TS check finds two or more
imaginary modes, the message names the option and the value 0.05 Ang that
worked in both validations.

## Considered Options

- Perturb by default. Rejected: the same input would no longer give the
  same path unless the user also knew to fix the seed, and most paths do
  not start in a symmetric subspace. The phonon check already catches the
  case the perturbation is meant to prevent, at the cost of one wasted
  run.
- Detect symmetric endpoints and perturb only then. Rejected: it needs a
  symmetry finder and a tolerance, for a case the check above already
  reports.

## Clarification (2026-11-30, at implementation)

The mean displacement is removed only when every atom is free. When some
atoms are fixed, translating the free atoms together is a real
displacement relative to the fixed ones, not a translation of the image,
and removing it would cancel the whole perturbation of a single free atom.
For an all-free cell the package draws the same random numbers in the same
order as the Si7 validation script's own copy did, so seed 20260929
reproduces the attempt-4 images bit for bit (tested). The H2/Cu(111)
script's copy drew numbers for the H atoms only, so its seed no longer
reproduces the 2026-10 stage-(b) images.
