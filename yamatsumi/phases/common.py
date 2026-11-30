"""
Pieces shared by the neb, verify and plot phases: reading the current path,
the climbing image and residual forces, warnings about the path, and the
result record (ADR 0015-0018).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..constants import ENTROPY_WARN_EV_PER_ATOM
from ..constraints import build_mask
from ..errors import NEBError
from ..kinetics import arrhenius_rate, compute_barriers
from ..outcar import (
    parse_energy_from_outcar,
    parse_entropy_and_sigma0,
    parse_forces_from_outcar,
)
from ..phonon import CONSISTENT_PARTIAL, FAILED, NOT_CHECKED, VERIFIED
from ..poscar import Poscar, read_poscar
from ..profile import profile_summary

logger = logging.getLogger(__name__)

# The spline maximum is reported beside the climbing-image barrier only when
# the two differ by more than this (ADR 0018).
SPLINE_REPORT_TOL_EV = 1e-3


def parse_iteration_data(
    image_dirs: List[Path], n_atoms: int
) -> Tuple[List[float], List[np.ndarray]]:
    """Energies (TOTEN) and forces from every image's OUTCAR."""
    energies: List[float] = []
    true_forces: List[np.ndarray] = []
    for idir in image_dirs:
        e = parse_energy_from_outcar(idir / "OUTCAR")
        f = parse_forces_from_outcar(idir / "OUTCAR", n_atoms)
        if e is None or f is None:
            raise NEBError(f"Cannot read energy/forces from {idir / 'OUTCAR'}.")
        energies.append(e)
        true_forces.append(f)
    return energies, true_forces


def read_images(image_dirs: Sequence[Path]) -> List[Poscar]:
    """
    Image geometries as VASP evaluated them, i.e. read back from disk. Using
    the files rather than the optimizer's unrounded in-memory positions is
    what makes a resumed run identical to an uninterrupted one (ADR 0012).
    """
    return [read_poscar(str(idir / "POSCAR")) for idir in image_dirs]


def climbing_index(energies: Sequence[float]) -> int:
    inter = list(energies[1:-1])
    return inter.index(max(inter)) + 1


def residuals(
    neb_forces: Sequence[np.ndarray], ci_index: int
) -> Tuple[float, Optional[float]]:
    """
    (max per-atom |F_NEB| of the climbing image, max over the other
    intermediate images or None if there are none).
    """
    norms = [
        float(np.linalg.norm(np.asarray(f, dtype=float), axis=1).max())
        for f in neb_forces
    ]
    ci = norms[ci_index - 1]
    others = [n for j, n in enumerate(norms) if j != ci_index - 1]
    return ci, (max(others) if others else None)


def path_force_tol(args) -> float:
    return args.force_tol if args.path_force_tol is None else args.path_force_tol


def is_converged(
    max_ci: float, max_path: Optional[float], ci_active: bool, args
) -> bool:
    """
    ADR 0016: the climbing image below --force-tol and every other image
    below --path-force-tol; before the climbing image is active, every image
    below --force-tol.
    """
    other_tol = path_force_tol(args) if ci_active else args.force_tol
    return max_ci < args.force_tol and (max_path is None or max_path < other_tol)


def entropy_per_atom(image_dirs: Sequence[Path], n_atoms: int) -> List[Optional[float]]:
    """|T*S| per atom (eV) of every image, None where VASP printed none."""
    out = []
    for idir in image_dirs:
        ts, _ = parse_entropy_and_sigma0(idir / "OUTCAR")
        out.append(None if ts is None else abs(ts) / n_atoms)
    return out


def entropy_warnings(
    image_dirs: Sequence[Path], values: Sequence[Optional[float]]
) -> List[str]:
    return [
        f"|T*S| = {v * 1000:.2f} meV/atom in image {idir.name} exceeds "
        f"{ENTROPY_WARN_EV_PER_ATOM * 1000:g} meV/atom: the smearing contributes to the "
        "energies; compare the energy(sigma->0) barrier (docs/adr/0018)."
        for idir, v in zip(image_dirs, values)
        if v is not None and v > ENTROPY_WARN_EV_PER_ATOM
    ]


def endpoint_force_warnings(
    image_dirs: Sequence[Path], images: Sequence[Poscar], args
) -> List[str]:
    """An endpoint relaxed less tightly than --force-tol (plan item 2.6)."""
    out = []
    for k in (0, len(image_dirs) - 1):
        f = parse_forces_from_outcar(image_dirs[k] / "OUTCAR", images[k].n_atoms)
        if f is None:
            continue
        mask = build_mask(images[k].selective_dynamics, (images[k].n_atoms, 3))
        fmax = float(np.linalg.norm(f * mask, axis=1).max())
        if fmax > args.force_tol:
            out.append(
                f"Endpoint {image_dirs[k].name} has max|F| = {fmax:.4f} eV/Ang on its free "
                f"atoms, above --force-tol {args.force_tol:g}: the path cannot be converged "
                "more tightly than its endpoints are relaxed (docs/adr/0004)."
            )
    return out


def intermediate_minimum_warnings(
    image_dirs: Sequence[Path], energies: Sequence[float], args
) -> List[str]:
    """An intermediate image lower than both neighbours by more than the tolerance."""
    tol = args.intermediate_min_tol / 1000.0
    out = []
    for i in range(1, len(energies) - 1):
        depth = min(energies[i - 1], energies[i + 1]) - energies[i]
        if depth > tol:
            out.append(
                f"Image {image_dirs[i].name} lies {depth * 1000:.1f} meV below both neighbours "
                f"(--intermediate-min-tol {args.intermediate_min_tol:g} meV): the path has an "
                "intermediate minimum, and the barrier may belong to two separate steps."
            )
    return out


def normalise_phonon(phonon: dict) -> dict:
    """Fill keys an older or hand-made phonon summary may lack."""
    out = dict(phonon)
    if "verdict" not in out:
        if out.get("verification_skipped"):
            out["verdict"] = NOT_CHECKED
        elif out.get("phonon_calculation_failed") or not out.get("is_transition_state"):
            out["verdict"] = FAILED
        else:
            out["verdict"] = VERIFIED
    out.setdefault("n_zero_modes", 0)
    out.setdefault("verification_skipped", False)
    out.setdefault("frequencies", [])
    out.setdefault("eigenvector_tangent_alignment", None)
    out.setdefault("phonon_calculation_failed", False)
    out.setdefault("n_imaginary", 0)
    out.setdefault(
        "is_transition_state", out["verdict"] in (VERIFIED, CONSISTENT_PARTIAL)
    )
    return out


def build_result(
    *,
    args,
    image_dirs: Sequence[Path],
    images: Sequence[Poscar],
    energies: Sequence[float],
    ci_index: int,
    converged: bool,
    stop_reason: str,
    iteration: int,
    max_ci: Optional[float],
    max_path: Optional[float],
    phonon: dict,
    geometry_file: str,
    true_forces: Optional[Sequence[np.ndarray]] = None,
    tangents: Optional[Sequence[np.ndarray]] = None,
    warnings: Sequence[str] = (),
) -> dict:
    """The result record written to yamatsumi_result.json / .txt."""
    phonon = normalise_phonon(phonon)
    barrier_fwd, barrier_rev = compute_barriers(list(energies), ci_index)
    prof = profile_summary(images, energies, true_forces, tangents, ci_index)

    sigma0 = [parse_entropy_and_sigma0(Path(d) / "OUTCAR")[1] for d in image_dirs]
    have_sigma0 = all(v is not None for v in sigma0)
    barriers = dict(
        forward_eV=barrier_fwd,
        backward_eV=barrier_rev,
        forward_sigma0_eV=None,
        backward_sigma0_eV=None,
        spline_max_eV=prof["spline_max_eV"],
        spline_max_distance=prof["spline_max_distance"],
        spline_max_reported=False,
    )
    if have_sigma0:
        barriers["forward_sigma0_eV"], barriers["backward_sigma0_eV"] = (
            compute_barriers(sigma0, ci_index)
        )
    if prof["spline_max_eV"] is not None:
        barriers["spline_max_reported"] = (
            abs(prof["spline_max_eV"] - barrier_fwd) > SPLINE_REPORT_TOL_EV
        )

    rate = None
    if args.rate_estimate == "arrhenius":
        rate = dict(
            rate_per_s=arrhenius_rate(barrier_fwd, args.temperature, args.attempt_freq),
            temperature_K=args.temperature,
            attempt_freq_Hz=args.attempt_freq,
        )

    n_atoms = images[0].n_atoms
    ts_per_atom = entropy_per_atom(image_dirs, n_atoms)
    rows = []
    for i, (idir, e) in enumerate(zip(image_dirs, energies)):
        rows.append(
            dict(
                image=Path(idir).name,
                E_eV=e,
                dE_eV=e - energies[0],
                E_sigma0_eV=sigma0[i],
                TS_per_atom_eV=ts_per_atom[i],
                distance_Ang=prof["distance"][i],
                force_along_path=None
                if prof["force_along_path"] is None
                else prof["force_along_path"][i],
            )
        )

    ts = dict(phonon)
    ts["zero_mode_tol_meV"] = args.zero_mode_tol
    return dict(
        converged=converged,
        stop_reason=stop_reason,
        convergence=dict(
            iteration=iteration,
            max_force_ci=max_ci,
            max_force_path=max_path,
            force_tol=args.force_tol,
            path_force_tol=path_force_tol(args),
        ),
        geometry_file=geometry_file,
        ci_index=ci_index,
        ci_directory=str(image_dirs[ci_index]),
        barriers=barriers,
        rate=rate,
        images=rows,
        warnings=list(warnings),
        ts_verification=ts,
    )
