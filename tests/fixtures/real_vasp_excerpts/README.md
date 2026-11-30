# Real VASP output excerpts

Byte-for-byte excerpts of real VASP output, committed as regression fixtures
under [ADR 0007](../../../docs/adr/0007-real-vasp-output-enters-the-repo-only-as-excerpts.md).
Only the section a parser reads is kept. Full OUTCARs repeat POTCAR header
information and stay local.

| File | Source | Lines | Source SHA-256 |
|---|---|---|---|
| `si8_bulk_ibrion6_vasp643_phonon.OUTCAR` | VASP 6.4.3, 8-atom conventional diamond Si, `IBRION = 6`, `NFREE = 2`, `POTIM = 0.01` | 9401-9669 (from the "Eigenvectors and eigenvalues of the dynamical matrix" header to just before "ELASTIC MODULI") | `c0acffdee2ab8632878dab87a8d911070e794bd3c304214afc97815546855aa3` |
| `si7_symmetric_saddle_ibrion5_vasp661_phonon.OUTCAR` | VASP 6.6.1, climbing image of the Si7 vacancy hop, attempt 3 (`examples/si7_vacancy_vasp`), `IBRION = 5`, `NFREE = 2`, `POTIM = 0.015` | 61464-61677 (from the "Eigenvectors and eigenvalues of the dynamical matrix" header to the end of mode 21) | `14d656bf10753e07fbc2ad46ed5374859b07ca7b112fd5e05ce920da400ddc1e` |
| `si7_offaxis_saddle_ibrion5_vasp661_hessian.OUTCAR` | VASP 6.6.1, climbing image of the Si7 vacancy hop, attempt 4 (the first-order saddle, `examples/si7_vacancy_vasp`), `IBRION = 5`, `NFREE = 2`, `POTIM = 0.015`, `NWRITE = 2` | 60488-60728 (from the "SECOND DERIVATIVES (NOT SYMMETRIZED)" header to the end of mode 21) | `586fc5e01e52df635ff5762db0f43f0da7c67de5076a5ade975c87fc135cd89e` |
| `h2cu111_mixed_partial_ibrion5_vasp661_hessian.OUTCAR` | VASP 6.6.1, stage-(b) H2/Cu(111) climbing image with H and the upper two Cu layers free (30 dof; ADR 0014 fact check), `IBRION = 5`, `NFREE = 2`, `POTIM = 0.015`, ENCUT 350 eV, 4x4x1 k-points | 106242-106910 (from the "SECOND DERIVATIVES (NOT SYMMETRIZED)" header to the end of mode 30) | `b542c26400222d073b5cadc1cc0b20a48530af5c445b86550c1267456b1a7aea` |
| `h2cu111_mixed_partial_ibrion5_vasp661_pomass.OUTCAR` | same run, the parameter-summary mass line | 430 | `b542c26400222d073b5cadc1cc0b20a48530af5c445b86550c1267456b1a7aea` |

The source is a perfect crystal at its minimum, so the correct count of
imaginary modes is zero. VASP labels the three translational modes `f/i`
at about 3e-6 meV, which is the case
[ADR 0006](../../../docs/adr/0006-imaginary-mode-counting-uses-a-zero-mode-threshold.md)
addresses.

The Si7 source is a saddle of a path held on the C3v axis, with three
imaginary modes (12.78, 12.78 and 32.45 meV) and three translational modes
below 0.007 meV, so the correct counts are 3 imaginary and 3 zero, and it
is not a first-order transition state.

The Si7 attempt-4 excerpt holds the force-constant block VASP prints at
`NWRITE = 2`: dF/dx = -H in eV/Ang^2, unsymmetrized, rows and columns
labelled `1X` ... `7Z`. Diagonalising -sym(block)/m reproduces VASP's own
frequency list to 0.006 meV (one imaginary mode at 21.22 meV, three
translational modes below 0.1 meV), which fixes the sign and units
[ADR 0014](../../../docs/adr/0014-alignment-uses-the-cartesian-hessian.md)
relies on.

The H2/Cu(111) mixed-element excerpts come with the phonon POSCAR that
yamatsumi wrote for that run (`h2cu111_mixed_partial_phonon.POSCAR`; not
VASP output). They fix two facts recorded in ADR 0014: the Hessian rows are
labelled by POSCAR atom number (free atoms 1, 2, 5, 6, 9, 10, 13, 14, 17,
18), and VASP's printed eigenvectors belong to the mass-weighted dynamical
matrix.
