"""
Stand-alone phase: phonon check of the current climbing image (plan item 2.2).

Works on a converged or an unconverged path. The climbing image and its
tangent are rebuilt from the image POSCARs and OUTCARs on disk; the result
files state the current residual forces and whether the path is
converged. A finished phonon run of exactly this geometry is re-analysed
instead of repeated (to judge it again with another --zero-mode-tol, for
instance); --rerun-phonon forces a new run.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .. import parallel
from ..directories import check_no_legacy_image_dirs, get_image_dirs
from ..errors import EXIT_OK, EXIT_UNCONVERGED, NEBError
from ..incar import check_incar_tags_unique
from ..neb_forces import compute_neb_forces
from ..poscar import read_poscar
from ..results import exit_code
from ..run_manifest import apply_structural, read_manifest
from ..validation import validate_args
from .common import (
    build_result,
    climbing_index,
    endpoint_force_warnings,
    intermediate_minimum_warnings,
    is_converged,
    parse_iteration_data,
    read_images,
    residuals,
)
from .neb_phase import run_ts_check, write_outputs

logger = logging.getLogger(__name__)


def phase_verify(args) -> int:
    """Phonon check of the current climbing image. Returns the exit code."""
    comm = parallel.get_comm()
    root = parallel.is_root(comm)
    work_dir = Path(args.work_dir).resolve()
    manifest = read_manifest(work_dir)
    if manifest is not None:
        apply_structural(args, manifest)
    validate_args(args)
    check_no_legacy_image_dirs(work_dir, args.num_images)
    image_dirs = get_image_dirs(work_dir, args.num_images)
    for idir in image_dirs:
        if not (idir / "OUTCAR").exists():
            raise NEBError(
                f"OUTCAR not found in {idir}.\n"
                "Run at least Phase 1 before using --phase verify."
            )
    copy_dir = Path(args.copy_dir).resolve()
    check_incar_tags_unique(copy_dir)

    n_atoms = read_poscar(str(image_dirs[0] / "POSCAR")).n_atoms
    energies, true_forces = parse_iteration_data(image_dirs, n_atoms)
    images = read_images(image_dirs)
    ci_index = climbing_index(energies)
    neb_forces, tangents = compute_neb_forces(
        images, true_forces, energies, args.spring_const, ci_index
    )
    max_ci, max_path = residuals(neb_forces, ci_index)
    converged = is_converged(max_ci, max_path, True, args)

    if not root:
        return EXIT_OK
    logger.info("=" * 60)
    logger.info("PHASE verify - phonon check of the current climbing image")
    logger.info(
        f"  Climbing image [{image_dirs[ci_index].name}], path "
        f"{'converged' if converged else 'NOT converged'}: max|F_NEB| CI {max_ci:.5f}"
        + (f", other images {max_path:.5f}" if max_path is not None else "")
        + " eV/Ang"
    )
    logger.info("=" * 60)

    phonon = run_ts_check(
        images,
        ci_index,
        image_dirs,
        copy_dir,
        args,
        tangents[ci_index - 1],
        reuse_finished=not args.rerun_phonon,
    )
    warnings = endpoint_force_warnings(image_dirs, images, args)
    warnings += intermediate_minimum_warnings(image_dirs, energies, args)
    result = build_result(
        args=args,
        image_dirs=image_dirs,
        images=images,
        energies=energies,
        ci_index=ci_index,
        converged=converged,
        stop_reason="verify",
        iteration=_last_iteration(work_dir),
        max_ci=max_ci,
        max_path=max_path,
        phonon=phonon,
        geometry_file="TS_POSCAR" if converged else "CI_POSCAR",
        true_forces=true_forces,
        tangents=tangents,
        warnings=warnings,
    )
    write_outputs(result, images, image_dirs, args)
    # The TS check decides first: a failed check is exit 3 whether or not the
    # path has converged; a passed one on an unconverged path is exit 2.
    ts_code = exit_code(dict(result, converged=True))
    if ts_code != EXIT_OK:
        return ts_code
    return EXIT_OK if converged else EXIT_UNCONVERGED


def _last_iteration(work_dir: Path) -> int:
    from .neb_phase import _last_completed_iteration

    return _last_completed_iteration(work_dir / "convergence_history.csv")
