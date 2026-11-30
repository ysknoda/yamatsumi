---
status: accepted
---

# An INCAR with a duplicated tag is rejected

`check_vasp_relaxation_disabled` reads the *last* assignment of `NSW` and
`IBRION` in `CopyDir/INCAR`. Whether VASP itself uses the first or the last
assignment of a repeated tag is UNCERTAIN (not checked on 6.6.1). If VASP
uses the first, an INCAR with `NSW = 100` followed later by `NSW = 0`
passes the single-point guard while VASP relaxes the ions.

yamatsumi does not depend on the answer. At start-up it stops if any tag is
assigned more than once in `CopyDir/INCAR`, naming the tag and both lines.
`--allow-vasp-relaxation` does not switch this check off: it covers an
intentional relaxation, not an ambiguous file.

The phonon INCAR is built from the same file, and the same reading error
existed there in another form. Tags were removed by testing how a *line*
starts, so

    EDIFF = 1E-6 ; ENCUT = 400

lost `ENCUT` together with `EDIFF`, and the phonon ran at the POTCAR default
cutoff, while

    ISMEAR = 0 ; SIGMA = 0.02 ; NSW = 0

kept `NSW = 0` next to the appended `NSW = 1` (reproduced in memory on the
1.0.0a4 filter). INCAR files are now read and edited as `;`-separated
assignments by one shared parser, and a removed tag never takes its
neighbours with it.

## Consequences

The VASP behaviour will still be measured once with a real run and recorded
here as data, but no code path depends on it.

## Considered Options

- Find out which assignment VASP uses and read the INCAR the same way.
  Rejected: the answer could differ between VASP versions, and a file in
  which a tag appears twice is a mistake in either case
  ([ADR 0003](0003-unconverged-scf-is-a-hard-failure.md) takes the same
  stop-rather-than-guess position).

## Fact check (VASP 6.6.1, 2026-11-30)

Two single points on a 2-atom Si cell, `IBRION = 2`, with `NSW` assigned
twice in opposite orders. VASP took the **first** assignment both times
(`NSW = 0` then `NSW = 3`: one ionic step; `NSW = 3` then `NSW = 0`: the
OUTCAR parameter list shows `NSW = 3` and two ionic steps were run) and
printed no warning. yamatsumi 1.0.0a4 read the last assignment, so an INCAR
of the second kind passed the single-point guard while VASP moved the ions.
The risk this ADR guards against was real; the code does not depend on the
answer, as decided above.
