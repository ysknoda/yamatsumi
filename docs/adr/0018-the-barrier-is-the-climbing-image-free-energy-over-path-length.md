---
status: accepted
---

# The barrier is the climbing image's TOTEN, plotted against path length

Three linked choices about what yamatsumi reports as "the barrier".

**Energy.** VASP prints the free energy `TOTEN` (with the smearing entropy
term), the energy without entropy, and `energy(sigma->0)`. The forces VASP
returns are derivatives of `TOTEN`, so the path is optimized on `TOTEN`,
and the barrier is reported from it. The result files additionally give
the `energy(sigma->0)` profile and barrier, and yamatsumi warns when
|T*S| exceeds 1 meV per atom in any image. That limit is the one the
validation stages already used (criteria A8 and B8, from the VASP Wiki's
guidance on smearing); it moves from the validation scripts into the
package.

**Barrier value.** The barrier is the energy of the climbing image minus
that of the endpoint, both computed points. The maximum of the
interpolating curve is given beside it only when the two differ by more
than 1 meV, as a sign that the climbing image is not at the top or the
path is under-resolved.

**Reaction coordinate.** The profile was plotted against image number over
(n - 1), which draws unequal image spacings as equal. The coordinate is
now the cumulative distance between adjacent images in 3N-dimensional
Cartesian space, in Ang. The curve is a cubic Hermite spline whose slope
at each image is -F.tau, the true force along the tangent, instead of a
natural spline through the energies alone. The same data are written as
`neb.dat` in the column layout of the VTST scripts (image, distance,
relative energy, force along the path, image). That layout is quoted from
memory and is to be checked against the VTST source before the file name
is used.

## Consequences

Plots and the x values of any downstream script change. Barriers do not:
they were, and remain, climbing-image `TOTEN` differences.

## Considered Options

- Report the `sigma->0` barrier as the headline value. Rejected: the path
  was not optimized on that energy, so its climbing image is not that
  surface's saddle. Printing both lets the reader see the difference.
- Report the spline maximum. Rejected: it is an interpolation, and with a
  converged climbing image it adds nothing.
