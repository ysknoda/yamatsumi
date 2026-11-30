"""Stand-alone phase: re-generate the energy-profile plot from an existing NEB_run."""

from __future__ import annotations

import logging
from pathlib import Path

from .. import parallel
from ..directories import check_no_legacy_image_dirs, get_image_dirs
from ..errors import NEBError
from ..kinetics import compute_barriers
from ..neb_forces import compute_neb_forces
from ..outcar import parse_energy_from_outcar, parse_forces_from_outcar
from ..plotting import plot_energy_profile, report_energy_profile
from ..poscar import read_poscar
from ..profile import forces_along_path, path_coordinates
from ..results import read_result
from ..run_manifest import apply_structural, read_manifest
from .common import climbing_index

logger = logging.getLogger(__name__)


def _phonon_from_text(result_file: Path) -> dict:
    """The phonon summary of a result written before yamatsumi_result.json existed."""
    phonon = dict(
        frequencies=[],
        n_imaginary=0,
        is_transition_state=False,
        phonon_calculation_failed=False,
        verification_skipped=False,
    )
    if not result_file.exists():
        return phonon
    with open(result_file) as fh:
        for line in fh:
            if "phonon verification: SKIPPED" in line:
                phonon["verification_skipped"] = True
            if "Phonon calculation failed" in line:
                phonon["phonon_calculation_failed"] = (
                    line.split(":")[-1].strip().lower() == "true"
                )
            if "Imaginary frequencies found" in line:
                try:
                    phonon["n_imaginary"] = int(line.split(":")[-1].strip())
                except ValueError:
                    logger.warning(
                        f"Unparseable 'Imaginary frequencies found' line in "
                        f"{result_file}: {line.strip()!r}"
                    )
            if "TS criterion satisfied" in line:
                phonon["is_transition_state"] = (
                    line.split(":")[-1].strip().lower() == "true"
                )
    return phonon


def _path_geometry(image_dirs, energies, ci_index):
    """(distance, slopes) from the image POSCARs and OUTCAR forces, or (None, None)."""
    try:
        images = [read_poscar(str(d / "POSCAR")) for d in image_dirs]
    except (FileNotFoundError, NEBError):
        return None, None
    distance = [float(x) for x in path_coordinates(images)]
    forces = [
        parse_forces_from_outcar(d / "OUTCAR", images[0].n_atoms) for d in image_dirs
    ]
    if any(f is None for f in forces):
        return distance, None
    _, tangents = compute_neb_forces(images, forces, energies, 0.0, ci_index)
    return distance, [-f for f in forces_along_path(images, forces, tangents)]


def phase_plot(args) -> None:
    """Re-generate the energy-profile plot from an existing NEB_run."""
    comm = parallel.get_comm()
    root = parallel.is_root(comm)

    work_dir = Path(args.work_dir).resolve()
    manifest = read_manifest(work_dir)
    if manifest is not None:
        apply_structural(args, manifest)  # e.g. --num-images need not be repeated
    check_no_legacy_image_dirs(work_dir, args.num_images)
    image_dirs = get_image_dirs(work_dir, args.num_images)
    for idir in image_dirs:
        if not (idir / "OUTCAR").exists():
            raise NEBError(
                f"OUTCAR not found in {idir}.\n"
                "Run at least Phase 1 before using --phase plot."
            )
    energies = []
    for idir in image_dirs:
        e = parse_energy_from_outcar(idir / "OUTCAR")
        if e is None:
            raise NEBError(f"Cannot parse energy from {idir / 'OUTCAR'}.")
        energies.append(e)
    ci_index = climbing_index(energies)
    barrier_fwd, barrier_rev = compute_barriers(energies, ci_index)

    saved = read_result(work_dir)
    if saved is not None:
        phonon = saved["ts_verification"]
        converged = bool(saved.get("converged", True))
    else:
        phonon = _phonon_from_text(work_dir / "yamatsumi_result.txt")
        converged = True
    distance, slopes = _path_geometry(image_dirs, energies, ci_index)

    if not root:
        return
    report_energy_profile(image_dirs, energies)
    plot_energy_profile(
        image_dirs=image_dirs,
        energies=energies,
        ci_index=ci_index,
        phonon=phonon,
        barrier_fwd=barrier_fwd,
        barrier_rev=barrier_rev,
        output_path=work_dir / args.plot_out,
        fmt=args.plot_fmt,
        no_show=args.no_show,
        distance=distance,
        slopes=slopes,
        converged=converged,
    )
