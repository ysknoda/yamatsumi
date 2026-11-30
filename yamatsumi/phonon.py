"""
Transition-state verification via a finite-difference phonon calculation.

The run (VASP, IBRION = 5) and its analysis are separate so that a finished
phonon OUTCAR can be analysed again, for instance with another
--zero-mode-tol, without repeating 6N single points (--phase verify).

Verdicts (ADR 0017):

* ``verified``: exactly one imaginary mode in the Hessian of every atom the
  NEB moves;
* ``consistent_partial``: exactly one in the Hessian of a subset of them
  (--phonon-atoms / --phonon-radius); by Cauchy interlacing that is
  consistent with a first-order saddle but does not prove one;
* ``failed``: any other count, or a phonon run that failed;
* ``not_checked``: no phonon check was made.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

import numpy as np

from .constants import (
    DEFAULT_PHONON_EDIFF,
    DEFAULT_PHONON_NFREE,
    DEFAULT_PHONON_POTIM,
    DEFAULT_ZERO_MODE_TOL_MEV,
)
from .constraints import apply_mask, build_mask
from .directories import prepare_image_directory
from .errors import NEBError
from .geometry import direct_to_cartesian, mic_displacement
from .incar import edit_incar, get_tag
from .outcar import (
    parse_eigenvectors_from_outcar,
    parse_frequencies_from_outcar,
    parse_ionic_masses,
    parse_second_derivatives,
)
from .poscar import Poscar, read_poscar, write_poscar
from .vasp_runner import run_vasp

logger = logging.getLogger(__name__)

VERIFIED = "verified"
CONSISTENT_PARTIAL = "consistent_partial"
FAILED = "failed"
NOT_CHECKED = "not_checked"

# hbar * sqrt(eV / (Ang^2 amu)) in meV: converts an eigenvalue of the
# mass-weighted Hessian (eV/Ang^2/amu) to an energy hbar*omega.
# eV = 1.602176634e-19 J, amu = 1.66053906660e-27 kg, hbar = 6.582119569e-16 eV s
# (CODATA 2018).
_MEV_PER_SQRT_EV_ANG2_AMU = (
    6.582119569e-16 * 1000.0 * np.sqrt(1.602176634e-19 / 1e-20 / 1.66053906660e-27)
)


@dataclass
class PhononSettings:
    """Finite-difference settings appended to the phonon INCAR."""

    potim: float = DEFAULT_PHONON_POTIM
    nfree: int = DEFAULT_PHONON_NFREE
    ediff: float = DEFAULT_PHONON_EDIFF

    @classmethod
    def from_args(cls, args) -> PhononSettings:
        return cls(
            potim=getattr(args, "phonon_potim", DEFAULT_PHONON_POTIM),
            nfree=getattr(args, "phonon_nfree", DEFAULT_PHONON_NFREE),
            ediff=getattr(args, "phonon_ediff", DEFAULT_PHONON_EDIFF),
        )


def _fortran_float(x: float) -> str:
    """1e-08 -> '1E-8': the form VASP INCARs conventionally use."""
    mantissa, exponent = f"{x:.6E}".split("E")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}E{int(exponent)}"


def hessian_frequencies_mev(hessian: np.ndarray, masses: Sequence[float]) -> np.ndarray:
    """
    Signed harmonic energies hbar*omega (meV, imaginary as negative) of a
    Cartesian Hessian *hessian* (eV/Ang^2) with one mass per degree of
    freedom (amu): the eigenvalues of M^-1/2 H M^-1/2.
    """
    inv = 1.0 / np.sqrt(np.asarray(masses, dtype=float))
    lam = np.linalg.eigvalsh(hessian * inv[:, None] * inv[None, :])
    return np.sign(lam) * np.sqrt(np.abs(lam)) * _MEV_PER_SQRT_EV_ANG2_AMU


# ---------------------------------------------------------------------------
# Atom selection for a partial Hessian (ADR 0017)
# ---------------------------------------------------------------------------


def parse_atom_list(spec: str) -> List[int]:
    """'12,15-18' -> [11, 14, 15, 16, 17] (1-based input, 0-based output)."""
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-", 1))
                if hi < lo:
                    raise ValueError
                out.extend(range(lo - 1, hi))
            else:
                out.append(int(part) - 1)
        except ValueError:
            raise NEBError(
                f"--phonon-atoms: cannot read {part!r}; use 1-based atom numbers "
                "in POSCAR order, e.g. 12,15-18."
            ) from None
    if any(i < 0 for i in out):
        raise NEBError("--phonon-atoms: atom numbers start at 1.")
    if not out:
        raise NEBError("--phonon-atoms: no atom given.")
    return sorted(set(out))


def select_phonon_atoms(
    poscar: Poscar, spec: Optional[str], radius: Optional[float]
) -> Optional[Set[int]]:
    """
    0-based indices of the atoms to displace, or None for every atom the NEB
    moves. *radius* (Ang) adds every NEB-free atom within that distance
    (minimum image, at this geometry) of a listed atom.
    """
    if not spec:
        if radius is not None:
            raise NEBError("--phonon-radius needs --phonon-atoms to measure from.")
        return None
    free = build_mask(poscar.selective_dynamics, (poscar.n_atoms, 3)).any(axis=1)
    listed = parse_atom_list(spec)
    for i in listed:
        if i >= poscar.n_atoms:
            raise NEBError(
                f"--phonon-atoms: atom {i + 1} does not exist ({poscar.n_atoms} atoms)."
            )
        if not free[i]:
            raise NEBError(
                f"--phonon-atoms: atom {i + 1} is fixed by Selective Dynamics in the "
                "NEB, so it is not part of the saddle search and cannot be displaced."
            )
    selected = set(listed)
    if radius is not None:
        d = mic_displacement(
            poscar.positions[listed][:, None, :], poscar.positions[None, :, :]
        )
        dist = np.linalg.norm(direct_to_cartesian(d, poscar.lattice), axis=2)
        near = np.nonzero((dist <= radius).any(axis=0) & free)[0]
        selected.update(int(i) for i in near)
    return selected


def phonon_poscar(poscar: Poscar, displaced: Optional[Set[int]]) -> Poscar:
    """The NEB image with every atom outside *displaced* fixed (phonon run only)."""
    if displaced is None:
        return poscar
    mask = build_mask(poscar.selective_dynamics, (poscar.n_atoms, 3)).copy()
    for i in range(poscar.n_atoms):
        if i not in displaced:
            mask[i, :] = False
    out = poscar.copy()
    out.selective_dynamics = mask
    return out


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _stage_phonon(
    poscar: Poscar,
    image_dir: Path,
    phonon_dir: Path,
    copy_dir: Path,
    settings: PhononSettings,
) -> None:
    prepare_image_directory(phonon_dir, copy_dir)
    write_poscar(str(phonon_dir / "POSCAR"), poscar)

    incar_path = phonon_dir / "INCAR"
    incar_lines = (
        incar_path.read_text().splitlines(keepends=True) if incar_path.exists() else []
    )
    # Whole assignments are removed, never whole lines (ADR 0013).
    incar_path.write_text(
        "".join(
            edit_incar(
                incar_lines,
                remove={"IBRION", "NSW", "POTIM", "NFREE", "EDIFF", "ICHAIN", "IMAGES"},
                append=[
                    "\n# --- Finite-difference phonon (appended by yamatsumi) ---\n",
                    "IBRION = 5\n",
                    "NSW    = 1\n",
                    f"NFREE  = {settings.nfree}\n",
                    f"POTIM  = {settings.potim:g}\n",
                    f"EDIFF  = {_fortran_float(settings.ediff)}\n",
                ],
            )
        )
    )

    # Start from the climbing image's wavefunction only when it is safe to
    # read: IBRION = 5 uses no symmetry (VASP Wiki, "IBRION"), so the
    # single points must not have used a symmetry-reduced k-point set
    # either. With symmetry on, the run starts from scratch as before.
    wavecar = image_dir / "WAVECAR"
    isym = get_tag(incar_lines, "ISYM")
    if wavecar.is_file() and isym is not None and isym.strip() in ("0", "-1"):
        shutil.copyfile(wavecar, phonon_dir / "WAVECAR")
        logger.info(f"  Phonon run starts from {wavecar}.")


def _finished_phonon_matches(phonon_dir: Path, poscar: Poscar) -> bool:
    """True if phonon_dir holds a complete phonon run of exactly *poscar*."""
    pos_path, outcar = phonon_dir / "POSCAR", phonon_dir / "OUTCAR"
    if not (pos_path.is_file() and outcar.is_file()):
        return False
    try:
        done = read_poscar(str(pos_path))
    except (NEBError, OSError):
        return False
    if done.n_atoms != poscar.n_atoms:
        return False
    done_mask = build_mask(done.selective_dynamics, (done.n_atoms, 3))
    want_mask = build_mask(poscar.selective_dynamics, (poscar.n_atoms, 3))
    return (
        np.array_equal(done_mask, want_mask)
        and np.allclose(done.positions, poscar.positions, atol=1e-10, rtol=0.0)
        # VASP prints the mode list once, at the end of the run, so its
        # presence marks a finished run; a killed one has none.
        and len(parse_frequencies_from_outcar(outcar)) > 0
    )


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _dof_indices(labels, phonon_pos: Poscar) -> Optional[List[int]]:
    """
    Global 3N indices of the Hessian rows. VASP 6.6.1 numbers the rows by
    the atom's position in the POSCAR (fact check recorded in ADR 0014);
    every labelled degree of freedom must be free in the phonon POSCAR.
    """
    mask = build_mask(phonon_pos.selective_dynamics, (phonon_pos.n_atoms, 3))
    out = []
    for atom, comp in labels:
        a = atom - 1
        if not (0 <= a < phonon_pos.n_atoms) or not mask[a, comp]:
            return None
        out.append(3 * a + comp)
    if len(out) != int(mask.sum()):
        return None
    return out


def _masses_per_atom(
    poscar: Poscar, species_masses: Optional[List[float]]
) -> Optional[np.ndarray]:
    if not species_masses or len(species_masses) != len(poscar.counts):
        return None
    return np.repeat(np.asarray(species_masses, dtype=float), poscar.counts)


def _hessian_alignment(phonon_dir, phonon_pos, tangent, zero_mode_tol_mev, n_imaginary):
    """
    (alignment, negative-mode count from the block, status) from the
    Cartesian Hessian (ADR 0014). status is 'ok', 'absent' or 'mismatch'.
    """
    outcar = phonon_dir / "OUTCAR"
    parsed = parse_second_derivatives(outcar)
    if parsed is None:
        return None, None, "absent"
    labels, block = parsed
    dofs = _dof_indices(labels, phonon_pos)
    if dofs is None:
        logger.error(
            "  The Hessian block's row labels do not match the free degrees of "
            "freedom of the phonon POSCAR; alignment not computed."
        )
        return None, None, "mismatch"
    hessian = -(block + block.T) / 2.0
    n_negative = None
    masses = _masses_per_atom(phonon_pos, parse_ionic_masses(outcar))
    if masses is not None:
        freqs = hessian_frequencies_mev(hessian, masses[[d // 3 for d in dofs]])
        n_negative = int(np.sum(freqs < -zero_mode_tol_mev))
        if n_negative != n_imaginary:
            logger.error(
                f"  The Hessian block gives {n_negative} imaginary modes, VASP's list "
                f"{n_imaginary}: the block was not read as VASP used it; alignment "
                "not computed (docs/adr/0014)."
            )
            return None, n_negative, "mismatch"
    if tangent is None:
        return None, n_negative, "ok"
    lam, vec = np.linalg.eigh(hessian)
    unstable = vec[:, int(np.argmin(lam))]
    tan = np.asarray(tangent, dtype=float).ravel()[dofs]
    t_norm = np.linalg.norm(tan)
    if t_norm <= 1e-12:
        return None, n_negative, "ok"
    return float(abs(np.dot(unstable, tan)) / t_norm), n_negative, "ok"


def _eigenvector_alignment(phonon_dir, phonon_pos, tangent, zero_mode_tol_mev):
    """
    Fallback when the OUTCAR has no Hessian block: VASP's printed
    eigenvector. Used only when every displaced atom is of one species,
    since VASP's eigenvectors belong to the mass-weighted matrix (ADR 0014).
    """
    mask = build_mask(phonon_pos.selective_dynamics, (phonon_pos.n_atoms, 3))
    species_of_atom = np.repeat(np.arange(len(phonon_pos.counts)), phonon_pos.counts)
    if len(set(species_of_atom[mask.any(axis=1)])) > 1:
        logger.warning(
            "  No Hessian block in the phonon OUTCAR, and the displaced atoms have "
            "different masses: the printed eigenvector is mass-weighted, so the "
            "alignment is not computed (docs/adr/0014)."
        )
        return None
    modes = parse_eigenvectors_from_outcar(phonon_dir / "OUTCAR", phonon_pos.n_atoms)
    # Select by the same threshold as the count, never by float equality:
    # translational modes share the imaginary mode's sign.
    matching = [evec for freq, evec in modes if freq < -zero_mode_tol_mev]
    if len(matching) != 1:
        logger.warning(
            "  Could not locate the imaginary mode's eigenvector for the "
            "tangent-alignment diagnostic (frequency/eigenvector parse mismatch)."
        )
        return None
    eigvec = matching[0]
    tan = np.asarray(tangent, dtype=float).reshape(eigvec.shape)
    eigvec = apply_mask(eigvec, mask).ravel()
    tan = apply_mask(tan, mask).ravel()
    eig_norm, tan_norm = np.linalg.norm(eigvec), np.linalg.norm(tan)
    if eig_norm <= 1e-12 or tan_norm <= 1e-12:
        return None
    return float(abs(np.dot(eigvec, tan)) / (eig_norm * tan_norm))


def analyse_phonon(
    phonon_dir: Path,
    neb_poscar: Poscar,
    phonon_pos: Poscar,
    tangent: Optional[np.ndarray],
    zero_mode_tol_mev: float,
) -> dict:
    """Mode counts, verdict and alignment of a finished phonon run."""
    frequencies = parse_frequencies_from_outcar(phonon_dir / "OUTCAR")
    n_imaginary = sum(1 for f in frequencies if f < -zero_mode_tol_mev)
    n_zero_modes = sum(1 for f in frequencies if abs(f) <= zero_mode_tol_mev)
    is_ts = n_imaginary == 1

    neb_free = build_mask(neb_poscar.selective_dynamics, (neb_poscar.n_atoms, 3)).any(
        axis=1
    )
    ph_free = build_mask(phonon_pos.selective_dynamics, (phonon_pos.n_atoms, 3)).any(
        axis=1
    )
    n_free, n_displaced = int(neb_free.sum()), int(ph_free.sum())
    partial = n_displaced < n_free

    logger.info(
        "  Phonon frequencies (meV): " + "  ".join(f"{f:+.3f}" for f in frequencies)
    )
    logger.info(
        f"  Imaginary frequencies: {n_imaginary}   "
        f"zero modes (|nu| <= {zero_mode_tol_mev:g} meV): {n_zero_modes}"
    )
    full_hessian = phonon_pos.selective_dynamics is None or bool(
        np.all(np.asarray(phonon_pos.selective_dynamics))
    )
    if full_hessian and n_zero_modes != 3:
        logger.warning(
            f"  Expected 3 translational zero modes for a full Hessian, found "
            f"{n_zero_modes} with --zero-mode-tol {zero_mode_tol_mev:g} meV. "
            "The Hessian may be noisy, or the tolerance may not suit this system; "
            "inspect the frequency list before trusting the imaginary-mode count."
        )

    if is_ts:
        verdict = CONSISTENT_PARTIAL if partial else VERIFIED
        if partial:
            logger.info(
                f"  One imaginary mode in a partial Hessian ({n_displaced} of {n_free} "
                "free atoms): consistent with a first-order saddle, not proof of one "
                "(docs/adr/0017)."
            )
        else:
            logger.info("  TS criterion SATISFIED: exactly one imaginary frequency.")
    else:
        verdict = FAILED
        logger.warning(
            f"  TS criterion NOT satisfied (expected 1 imaginary, found {n_imaginary})."
        )
        if n_imaginary >= 2:
            logger.warning(
                "  Two or more imaginary modes: the path may be held in a symmetric "
                "subspace. A seeded perturbation of the images (--perturb-images 0.05, "
                "which worked in both real-VASP validations) can let it leave "
                "(docs/adr/0019)."
            )

    alignment, n_negative, hessian_status, source = None, None, None, None
    if frequencies:
        alignment, n_negative, hessian_status = _hessian_alignment(
            phonon_dir,
            phonon_pos,
            tangent if is_ts else None,
            zero_mode_tol_mev,
            n_imaginary,
        )
        if alignment is not None:
            source = "hessian"
        elif is_ts and tangent is not None and hessian_status == "absent":
            alignment = _eigenvector_alignment(
                phonon_dir, phonon_pos, tangent, zero_mode_tol_mev
            )
            source = "vasp_eigenvector" if alignment is not None else None
    if alignment is not None:
        logger.info(
            f"  Eigenvector-tangent alignment: {alignment:.4f}  (1.0 = perfectly aligned)"
        )

    return dict(
        frequencies=frequencies,
        n_imaginary=n_imaginary,
        n_zero_modes=n_zero_modes,
        is_transition_state=is_ts,
        verdict=verdict,
        phonon_calculation_failed=False,
        eigenvector_tangent_alignment=alignment,
        alignment_source=source,
        hessian_negative_modes=n_negative,
        hessian_check=hessian_status,
        displaced_atoms=n_displaced,
        free_atoms=n_free,
        verification_skipped=False,
    )


def not_checked(reason: str) -> dict:
    """The phonon summary of a run whose TS was not checked."""
    return dict(
        frequencies=[],
        n_imaginary=0,
        n_zero_modes=0,
        is_transition_state=False,
        verdict=NOT_CHECKED,
        phonon_calculation_failed=False,
        eigenvector_tangent_alignment=None,
        alignment_source=None,
        hessian_negative_modes=None,
        hessian_check=None,
        displaced_atoms=None,
        free_atoms=None,
        verification_skipped=True,
        skip_reason=reason,
    )


def verify_transition_state(
    poscar: Poscar,
    image_dir: Path,
    vasp_cmd: str,
    copy_dir: Path,
    vasp_timeout: Optional[float] = None,
    tangent: Optional[np.ndarray] = None,
    zero_mode_tol_mev: float = DEFAULT_ZERO_MODE_TOL_MEV,
    sanitize_mpi_env: bool = False,
    settings: Optional[PhononSettings] = None,
    displaced_atoms: Optional[Set[int]] = None,
    reuse_finished: bool = False,
) -> dict:
    """
    Run (or, with *reuse_finished*, reuse) a finite-difference phonon
    calculation of *poscar* in image_dir/phonon and analyse it.

    *vasp_timeout* bounds this phonon run only (--phonon-timeout).
    *tangent* is the flat 3N Cartesian CI-NEB tangent at this image, for the
    eigenvector-tangent alignment, computed from the Cartesian Hessian
    (ADR 0014). *displaced_atoms* restricts the displaced atoms (0-based;
    None = every atom the NEB moves), which makes the verdict at best
    ``consistent_partial`` (ADR 0017).

    Returns a dict: frequencies, n_imaginary, n_zero_modes,
    is_transition_state, verdict, phonon_calculation_failed,
    eigenvector_tangent_alignment, alignment_source, hessian_negative_modes,
    hessian_check, displaced_atoms, free_atoms, verification_skipped.
    """
    settings = settings or PhononSettings()
    image_dir = Path(image_dir)
    phonon_dir = image_dir / "phonon"
    ph_pos = phonon_poscar(poscar, displaced_atoms)

    if reuse_finished and _finished_phonon_matches(phonon_dir, ph_pos):
        logger.info(
            f"  Re-analysing the finished phonon run in {phonon_dir} (no VASP call)."
        )
    else:
        _stage_phonon(ph_pos, image_dir, phonon_dir, Path(copy_dir), settings)
        logger.info(f"  Running phonon calculation for TS verification: {phonon_dir}")
        if not run_vasp(
            phonon_dir,
            vasp_cmd,
            sanitize_mpi_env=sanitize_mpi_env,
            timeout=vasp_timeout,
        ):
            logger.warning("  Phonon run failed - TS criterion cannot be verified.")
            result = not_checked("phonon run failed")
            result.update(
                verdict=FAILED,
                phonon_calculation_failed=True,
                verification_skipped=False,
            )
            result.pop("skip_reason")
            return result

    return analyse_phonon(phonon_dir, poscar, ph_pos, tangent, zero_mode_tol_mev)
