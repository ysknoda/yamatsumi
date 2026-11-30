"""
Phase 2: CI-NEB optimisation loop.

MPI notes: force/tangent/convergence computation is replicated on every
rank (cheap, and every rank already needs every image's energy/forces to
evaluate the improved tangent, so there is no second synchronisation point
to design around). Only two things are rank-specific: (a) which images a
rank writes a POSCAR for and runs VASP on -- `vasp_runner.run_vasp_for_images`
distributes that deterministically via `parallel.distribute_indices`, using
the same (n_inter, rank, size) on both the write and run steps so a rank
always writes the POSCAR for exactly the images it will also run VASP for;
and (b) all logging / CSV / history / checkpoint / result / plot output,
which is gated to rank 0 (`root`) only, so an MPI run does not write
everything N times. Decisions only rank 0 can make (a STOP file, the
wall-time limit, the exit code) are broadcast to every rank.

How a run ends (ADR 0015): converged (result, TS check, exit 0 or 3), or
stopped at an iteration boundary by --max-iter, a STOP file or
--max-walltime (result of the current path, no TS check, exit 2).
"""

from __future__ import annotations

import csv
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .. import parallel
from ..checkpoint import (
    digest_texts,
    discard_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from ..directories import (
    check_vasp_relaxation_disabled,
    get_image_dirs,
    prepare_image_directory,
)
from ..errors import EXIT_OK, EXIT_UNCONVERGED, NEBError
from ..history import append_history, write_snapshot
from ..incar import check_incar_tags_unique
from ..neb_forces import compute_neb_forces
from ..optimizers import make_optimizer_states, update_all_images
from ..outcar import scf_convergence_problem
from ..phonon import (
    PhononSettings,
    not_checked,
    select_phonon_atoms,
    verify_transition_state,
)
from ..plotting import plot_energy_profile, report_energy_profile
from ..poscar import Poscar, format_poscar, read_poscar, write_poscar
from ..profile import write_neb_dat
from ..results import exit_code, write_result_files
from ..run_manifest import reconcile_for_neb
from ..validation import validate_args
from ..vasp_runner import run_vasp_for_images
from .common import (
    build_result,
    climbing_index,
    endpoint_force_warnings,
    entropy_per_atom,
    entropy_warnings,
    intermediate_minimum_warnings,
    is_converged,
    parse_iteration_data,
    path_force_tol,
    read_images,
    residuals,
)

logger = logging.getLogger(__name__)

STOP_FILE = "STOP"


def _rlog(root: bool, msg: str, level: int = logging.INFO) -> None:
    if root:
        logger.log(level, msg)


# Kept under its old name: tests and the validation scripts import it.
_parse_iteration_data = parse_iteration_data


def _log_energy_profile(
    image_dirs: List[Path],
    energies: List[float],
    n_total: int,
    root: bool,
) -> None:
    """Log relative energy for every image."""
    e0 = energies[0]
    _rlog(root, "  Energy profile (relative to initial endpoint) [eV]:")
    for i, e in enumerate(energies):
        tag = " <-- endpoint" if i in (0, n_total - 1) else ""
        _rlog(root, f"    [{image_dirs[i].name}]  {e - e0:+.6f}{tag}")


def _compute_convergence(
    neb_forces: List[np.ndarray],
    image_dirs: List[Path],
    ci_index: int,
    ci_active: bool,
    opt_states: list,
    optimizer: str,
    force_tol: float,
    verbose: bool,
    root: bool,
) -> Tuple[float, float]:
    """Compute max|F_NEB| and RMS|F_NEB|; *** CI *** label only when active."""
    all_norms: List[np.ndarray] = []
    for j, fmat in enumerate(neb_forces):
        img_idx = j + 1
        norms = np.linalg.norm(np.asarray(fmat, dtype=float), axis=1)
        f_max_img = float(norms.max())
        all_norms.append(norms)

        ci_tag = " *** CI ***" if (ci_active and img_idx == ci_index) else ""
        fire_info = ""
        if optimizer == "fire" and verbose:
            st = opt_states[j]
            fire_info = (
                f"  [FIRE: dt={st.dt:.4f} alpha={st.alpha:.4f} n_pos={st.n_pos}]"
            )
        _rlog(
            root,
            f"  [{image_dirs[img_idx].name}]  "
            f"max|F_NEB| = {f_max_img:.5f} eV/Ang{ci_tag}{fire_info}",
        )

    norms_flat = np.concatenate(all_norms)
    max_force = float(norms_flat.max())
    rms_force = float(np.sqrt(np.mean(norms_flat**2)))
    _rlog(
        root,
        f"  Global  max|F_NEB| = {max_force:.5f} eV/Ang  (threshold = {force_tol:.5f} eV/Ang)",
    )
    _rlog(root, f"  Global  RMS|F_NEB| = {rms_force:.5f} eV/Ang")
    return max_force, rms_force


def _append_convergence_history(
    csv_path: Path,
    iteration: int,
    max_force: float,
    rms_force: float,
    ci_index: int,
    image_dirs: List[Path],
    energies: List[float],
    ci_active: bool,
    root: bool,
) -> None:
    """Append one row to convergence_history.csv (root only)."""
    if not root:
        return
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(
                [
                    "iteration",
                    "max_force_eV_per_Ang",
                    "rms_force_eV_per_Ang",
                    "ci_image",
                    "ci_energy_eV",
                    "ci_active",
                ]
            )
        writer.writerow(
            [
                iteration,
                f"{max_force:.6f}",
                f"{rms_force:.6f}",
                image_dirs[ci_index].name,
                f"{energies[ci_index]:.6f}",
                ci_active,
            ]
        )


def _archive_csv(csv_path: Path, root: bool) -> None:
    """If csv_path exists and --resume was NOT given, archive it (root only)."""
    if not root:
        return
    if csv_path.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive = csv_path.with_name(csv_path.stem + f"_{ts}" + csv_path.suffix)
        csv_path.rename(archive)
        logger.info(f"  Existing convergence history archived: {archive.name}")


def _last_completed_iteration(csv_path: Path) -> int:
    """
    Return the iteration number of the last row in convergence_history.csv,
    or 0 if the file is absent/empty. Used by --resume so the iteration
    counter continues from where a previous, interrupted run left off
    instead of restarting at 1 and producing duplicate iteration numbers in
    the (not archived, since --resume keeps it) retained CSV.
    """
    if not csv_path.exists():
        return 0
    last = 0
    with open(csv_path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # header
        for row in reader:
            if not row:
                continue
            try:
                last = int(row[0])
            except ValueError:
                continue
    return last


def _update_and_run(
    images: List[Poscar],
    neb_forces: List[np.ndarray],
    ci_index: int,
    opt_states: list,
    image_dirs: List[Path],
    copy_dir: Path,
    iteration: int,
    n_inter: int,
    optimizer: str,
    step_size: float,
    vasp_cmd: str,
    comm,
    local_workers: int,
    sanitize_mpi_env: bool,
    vasp_timeout: Optional[float],
    root: bool,
    after_write=None,
) -> List[Poscar]:
    """
    Update POSCARs with the selected optimiser and re-run VASP.

    Returns the updated intermediate-image Poscars (length n_inter, endpoints
    excluded). Force/tangent/optimiser-state computation is replicated on
    every rank (see module docstring), so this return value is identical on
    every rank. *after_write*, if given, is called with that list once the
    POSCARs are written and before VASP runs (the optimizer checkpoint).
    """
    _rlog(root, f"  Updating positions [{optimizer.upper()}] ...")
    updated_poscars = update_all_images(
        images=images,
        neb_forces=neb_forces,
        opt_states=opt_states,
        optimizer=optimizer,
        step_size=step_size,
    )
    for j, new_poscar in enumerate(updated_poscars):
        img_idx = j + 1
        new_poscar.comment = (
            f"CI-NEB iter {iteration}  image {img_idx}  "
            f"opt={optimizer}  "
            f"CI={'yes' if img_idx == ci_index else 'no'}"
        )

    # Every rank has just read *all* images' OUTCARs and POSCARs for this
    # iteration. The writes below start with prepare_image_directory(),
    # which deletes the old OUTCAR, so without this barrier a fast rank
    # deletes or half-rewrites a file a slower rank is still reading: either
    # NEBError "Cannot read energy/forces" or, worse, a silently wrong
    # energy that makes ranks -- and MPI vs serial runs -- diverge.
    parallel.barrier(comm)

    # Each rank writes POSCARs only for the images it will also run VASP
    # for below (same distribute_indices call in both places), avoiding a
    # concurrent-write race on the same file from multiple ranks.
    rank = parallel.get_rank(comm)
    size = parallel.get_size(comm)
    my_indices = set(parallel.distribute_indices(n_inter, rank, size))
    intermediate_dirs = image_dirs[1 : 1 + n_inter]

    for j in range(n_inter):
        if j in my_indices:
            idir = intermediate_dirs[j]
            prepare_image_directory(idir, copy_dir)
            write_poscar(str(idir / "POSCAR"), updated_poscars[j])

    if after_write is not None:
        after_write(updated_poscars)

    _rlog(root, "  Launching VASP for intermediate images ...")
    run_vasp_for_images(
        intermediate_dirs,
        vasp_cmd,
        comm=comm,
        local_workers=local_workers,
        sanitize_mpi_env=sanitize_mpi_env,
        vasp_timeout=vasp_timeout,
    )
    return updated_poscars


def _rerun_unfinished_images(
    image_dirs: List[Path],
    copy_dir: Path,
    args,
    comm,
    root: bool,
) -> None:
    """
    Re-run VASP, before a resumed loop starts, for every image whose OUTCAR
    is missing or holds no finished, SCF-converged ionic step.

    A run killed inside a VASP call leaves that image's OUTCAR deleted (by
    prepare_image_directory) or cut short, while its POSCAR already holds
    the geometry of the interrupted iteration. Re-running VASP on that
    POSCAR is exactly the call that was lost; every other image is left
    as it is.
    """
    unfinished = [
        idir
        for idir in image_dirs
        if scf_convergence_problem(idir / "OUTCAR") is not None
    ]
    if not unfinished:
        return
    _rlog(
        root,
        "  Re-running VASP for images left unfinished by the interruption: "
        + ", ".join(idir.name for idir in unfinished),
    )
    # Every rank has just read these OUTCARs; none may delete one first.
    parallel.barrier(comm)
    rank = parallel.get_rank(comm)
    size = parallel.get_size(comm)
    for j in parallel.distribute_indices(len(unfinished), rank, size):
        prepare_image_directory(unfinished[j], copy_dir)
    run_vasp_for_images(
        unfinished,
        args.vasp_cmd,
        comm=comm,
        local_workers=args.local_workers,
        sanitize_mpi_env=args.sanitize_mpi_env,
        vasp_timeout=args.vasp_timeout,
    )


def run_ts_check(
    images, ci_index, image_dirs, copy_dir, args, ci_tangent, reuse_finished=False
) -> dict:
    """The phonon check of the climbing image, or the reason it is skipped."""
    skip_reason = (
        "dry run"
        if args.dry_run
        else "--skip-ts-verification"
        if args.skip_ts_verification
        else None
    )
    if skip_reason is not None:
        logger.info(f"  Phonon TS verification skipped ({skip_reason}).")
        return not_checked(skip_reason)
    displaced = select_phonon_atoms(
        images[ci_index],
        getattr(args, "phonon_atoms", None),
        getattr(args, "phonon_radius", None),
    )
    return verify_transition_state(
        images[ci_index],
        image_dirs[ci_index],
        args.vasp_cmd,
        copy_dir,
        vasp_timeout=getattr(args, "phonon_timeout", None),
        tangent=ci_tangent,
        zero_mode_tol_mev=args.zero_mode_tol,
        sanitize_mpi_env=getattr(args, "sanitize_mpi_env", False),
        settings=PhononSettings.from_args(args),
        displaced_atoms=displaced,
        reuse_finished=reuse_finished,
    )


def write_outputs(result: dict, images, image_dirs, args) -> None:
    """Geometry file, result files, neb.dat and the plot (rank 0 only)."""
    work_dir = Path(args.work_dir).resolve()
    ci_index = result["ci_index"]
    geometry_path = work_dir / result["geometry_file"]
    write_poscar(str(geometry_path), images[ci_index])
    logger.info(f"\n  {result['geometry_file']} written: {geometry_path}")
    # A stale TS_POSCAR from an earlier converged state must not sit next to
    # a newer, unconverged result (ADR 0015).
    other = work_dir / (
        "CI_POSCAR" if result["geometry_file"] == "TS_POSCAR" else "TS_POSCAR"
    )
    if other.exists():
        other.unlink()
    b = result["barriers"]
    logger.info(f"  Forward  activation barrier: {b['forward_eV']:.4f} eV")
    logger.info(f"  Backward activation barrier: {b['backward_eV']:.4f} eV")
    if result.get("rate"):
        r = result["rate"]
        logger.info(
            f"  Arrhenius rate estimate    : {r['rate_per_s']:.4e} 1/s  "
            f"(T={r['temperature_K']:.1f} K, nu={r['attempt_freq_Hz']:.2e} Hz)"
        )
    for w in result.get("warnings", []):
        logger.warning(f"  {w}")

    write_result_files(work_dir, result)
    logger.info(
        f"  Result summary written: {work_dir / 'yamatsumi_result.txt'} (and .json)"
    )

    rows = result["images"]
    distance = [row["distance_Ang"] for row in rows]
    forces = [row["force_along_path"] for row in rows]
    have_forces = all(f is not None for f in forces)
    if have_forces:
        write_neb_dat(
            work_dir / "neb.dat",
            image_dirs,
            distance,
            [row["dE_eV"] for row in rows],
            forces,
        )
    plot_energy_profile(
        image_dirs=image_dirs,
        energies=[row["E_eV"] for row in rows],
        ci_index=ci_index,
        phonon=result["ts_verification"],
        barrier_fwd=b["forward_eV"],
        barrier_rev=b["backward_eV"],
        output_path=work_dir / args.plot_out,
        fmt=args.plot_fmt,
        no_show=args.no_show,
        distance=distance,
        slopes=[-f for f in forces] if have_forces else None,
        converged=result["converged"],
    )


def finalize(
    images: List[Poscar],
    energies: List[float],
    ci_index: int,
    image_dirs: List[Path],
    copy_dir: Path,
    args,
    ci_tangent: Optional[np.ndarray] = None,
    *,
    converged: bool = True,
    stop_reason: str = "converged",
    iteration: int = 0,
    max_ci: Optional[float] = None,
    max_path: Optional[float] = None,
    true_forces=None,
    tangents=None,
    warnings=(),
) -> int:
    """
    Write the outcome of a run and return its exit code (ADR 0015). Only
    ever called on rank 0 (see phase_neb).

    A converged run gets the phonon check of its climbing image and
    TS_POSCAR; an unconverged one gets CI_POSCAR and no phonon check.
    *ci_tangent* is the flat 3N tangent at the climbing image, for the
    eigenvector-tangent alignment.
    """
    if converged:
        phonon = run_ts_check(images, ci_index, image_dirs, copy_dir, args, ci_tangent)
    else:
        phonon = not_checked(f"path not converged ({stop_reason})")
    warnings = list(warnings) + intermediate_minimum_warnings(
        image_dirs, energies, args
    )
    result = build_result(
        args=args,
        image_dirs=image_dirs,
        images=images,
        energies=energies,
        ci_index=ci_index,
        converged=converged,
        stop_reason=stop_reason,
        iteration=iteration,
        max_ci=max_ci,
        max_path=max_path,
        phonon=phonon,
        geometry_file="TS_POSCAR" if converged else "CI_POSCAR",
        true_forces=true_forces,
        tangents=tangents,
        warnings=warnings,
    )
    write_outputs(result, images, image_dirs, args)
    return exit_code(result)


def _stop_reason(
    work_dir: Path, t_start: float, longest: float, args, comm, root: bool, last: bool = False
) -> Optional[str]:
    """
    STOP file or wall-time limit, decided on rank 0 and broadcast. On the
    *last* iteration the wall time is not checked (the loop ends anyway, as
    'max_iter'), but a STOP file is still consumed so that it cannot stop
    the next, resumed run after one iteration.
    """
    reason = None
    if root:
        stop = work_dir / STOP_FILE
        if stop.exists():
            stop.unlink()
            reason = "stop_file"
            logger.info(
                f"  {stop} found and removed: stopping at this iteration boundary."
            )
        elif args.max_walltime is not None and not last:
            elapsed = time.monotonic() - t_start
            if elapsed + longest > args.max_walltime * 3600.0:
                reason = "max_walltime"
                logger.info(
                    f"  Elapsed {elapsed / 3600:.2f} h plus the longest iteration "
                    f"{longest / 3600:.2f} h would exceed --max-walltime "
                    f"{args.max_walltime:g} h: stopping at this iteration boundary."
                )
    return parallel.bcast(comm, reason)


def phase_neb(args) -> int:
    """CI-NEB iterative optimisation loop. Returns the exit code."""
    work_dir = Path(args.work_dir).resolve()
    csv_path = work_dir / "convergence_history.csv"
    comm = parallel.get_comm()
    root = parallel.is_root(comm)

    start_iteration = _last_completed_iteration(csv_path) + 1 if args.resume else 1

    def image0_selective_dynamics():
        idir = get_image_dirs(work_dir, args.num_images)[0]
        if not (idir / "POSCAR").exists():
            raise NEBError(
                f"Image directory not found: {idir}\n"
                "Run Phase 1 first (--phase init or --phase all)."
            )
        return read_poscar(str(idir / "POSCAR")).selective_dynamics

    # The manifest settles structural flags and, on --resume, inherits the
    # tunable ones (ADR 0011). Rank 0 writes it; the others read it after.
    if root:
        reconcile_for_neb(work_dir, args, image0_selective_dynamics, start_iteration)
    parallel.barrier(comm)
    if not root:
        reconcile_for_neb(
            work_dir, args, image0_selective_dynamics, start_iteration, write=False
        )
    validate_args(args)

    copy_dir = Path(args.copy_dir).resolve()
    if args.rate_estimate == "arrhenius":
        # Fail fast, before the (potentially hours-long) NEB loop; the same
        # values would otherwise be rejected only after convergence.
        if args.temperature <= 0.0:
            raise NEBError(
                f"--temperature must be positive for --rate-estimate arrhenius "
                f"(got {args.temperature})."
            )
        if args.attempt_freq <= 0.0:
            raise NEBError(
                f"--attempt-freq must be positive for --rate-estimate arrhenius "
                f"(got {args.attempt_freq})."
            )
    check_incar_tags_unique(
        copy_dir
    )  # not affected by --allow-vasp-relaxation (ADR 0013)
    check_vasp_relaxation_disabled(copy_dir, allow_override=args.allow_vasp_relaxation)

    _rlog(root, "=" * 60)
    _rlog(root, "PHASE 2 - CI-NEB Optimisation Loop")
    _rlog(root, f"  Optimiser    : {args.optimizer.upper()}")
    _rlog(root, f"  CI activates : iteration {args.ci_start_iter}")
    _rlog(root, f"  Resume mode  : {args.resume}")
    _rlog(
        root,
        f"  Tolerances   : CI {args.force_tol:g}, other images {path_force_tol(args):g} eV/Ang",
    )
    if parallel.is_parallel(comm):
        _rlog(root, f"  MPI ranks    : {parallel.get_size(comm)}")
    _rlog(root, "=" * 60)

    image_dirs = get_image_dirs(work_dir, args.num_images)
    for idir in image_dirs:
        if not idir.exists():
            raise NEBError(
                f"Image directory not found: {idir}\n"
                "Run Phase 1 first (--phase init or --phase all)."
            )

    n_atoms = read_poscar(str(image_dirs[0] / "POSCAR")).n_atoms
    n_inter = args.num_images
    n_total = len(image_dirs)

    if args.resume:
        _rlog(
            root,
            f"  Resuming from iteration {start_iteration} "
            f"(last completed: {start_iteration - 1}).",
        )
    else:
        _archive_csv(csv_path, root)

    # An empty iteration range would skip the loop body entirely. The
    # realistic route here is exactly the case --resume exists for: a
    # previous run that used up all --max-iter iterations without
    # converging, resumed without also raising --max-iter.
    if start_iteration > args.max_iter:
        raise NEBError(
            f"Nothing to do: the run would start at iteration "
            f"{start_iteration} but --max-iter is {args.max_iter}."
            + (
                f"\nThe previous run already completed all {args.max_iter} "
                "iterations without converging. To continue it, re-run with a "
                "larger --max-iter (the CI-NEB path picks up from the POSCARs "
                "already on disk)."
                if args.resume
                else "\n--max-iter must be at least 1."
            )
        )

    if args.resume:
        _rerun_unfinished_images(image_dirs, copy_dir, args, comm, root)

    opt_states = make_optimizer_states(n_inter, n_atoms, args)
    prev_ci = None
    intermediate_poscars = [idir / "POSCAR" for idir in image_dirs[1:-1]]
    if args.resume and not args.reset_optimizer:
        saved = restore_checkpoint(
            work_dir, opt_states, args.optimizer, intermediate_poscars
        )
        if saved is not None:
            prev_ci = saved.get("prev_ci")
    elif args.resume:
        _rlog(root, "  --reset-optimizer: the optimizer starts afresh (docs/adr/0012).")
    if root and not args.resume:
        discard_checkpoint(work_dir)

    warnings: List[str] = []
    images_now = read_images(image_dirs)
    # Check --phonon-atoms now, not after hours of NEB iterations.
    select_phonon_atoms(images_now[0], args.phonon_atoms, args.phonon_radius)
    if root:
        warnings += endpoint_force_warnings(image_dirs, images_now, args)
        for w in warnings:
            logger.warning(f"  {w}")
    entropy_warned: set = set()

    max_ci = max_path = None
    t_start = time.monotonic()
    longest = 0.0
    stop_reason = "max_iter"
    iteration = start_iteration - 1

    for iteration in range(start_iteration, args.max_iter + 1):
        t_iter = time.monotonic()
        _rlog(root, f"\n{'-' * 60}")
        _rlog(
            root, f"Iteration {iteration} / {args.max_iter}  [{args.optimizer.upper()}]"
        )
        _rlog(root, f"{'-' * 60}")

        # (a) Current path, read from disk (ADR 0012)
        energies, true_forces = parse_iteration_data(image_dirs, n_atoms)
        images = read_images(image_dirs)
        if root:
            ts_values = entropy_per_atom(image_dirs, n_atoms)
            for idir, value in zip(image_dirs, ts_values):
                if idir.name in entropy_warned:
                    continue
                for w in entropy_warnings([idir], [value]):
                    entropy_warned.add(idir.name)
                    warnings.append(w)
                    logger.warning(f"  {w}")

        # (b) Energy profile
        if iteration % args.log_interval == 0:
            _log_energy_profile(image_dirs, energies, n_total, root)

        # (c) Climbing image
        ci_index = climbing_index(energies)
        ci_active = iteration >= args.ci_start_iter
        effective_ci = ci_index if ci_active else -1
        if ci_active:
            _rlog(
                root,
                f"  Climbing image: [{image_dirs[ci_index].name}]  "
                f"E = {energies[ci_index] - energies[0]:+.6f} eV",
            )
        else:
            _rlog(
                root,
                f"  Warm-up (CI activates at iter {args.ci_start_iter}): plain NEB",
            )

        if ci_active and prev_ci is not None and ci_index != prev_ci:
            for old in [prev_ci, ci_index]:
                opt_states[old - 1].full_reset()
            _rlog(
                root,
                f"  CI changed [{image_dirs[prev_ci].name}] -> "
                f"[{image_dirs[ci_index].name}]: optimiser states reset.",
            )
        if ci_active:
            prev_ci = ci_index

        # (d) NEB forces and convergence (ADR 0016)
        neb_forces, tangents = compute_neb_forces(
            images, true_forces, energies, args.spring_const, effective_ci
        )
        max_force, rms_force = _compute_convergence(
            neb_forces=neb_forces,
            image_dirs=image_dirs,
            ci_index=ci_index,
            ci_active=ci_active,
            opt_states=opt_states,
            optimizer=args.optimizer,
            force_tol=args.force_tol,
            verbose=args.verbose,
            root=root,
        )
        max_ci, max_path = residuals(neb_forces, ci_index)
        if path_force_tol(args) != args.force_tol and max_path is not None:
            _rlog(
                root,
                f"  CI max|F_NEB| = {max_ci:.5f}, other images {max_path:.5f} eV/Ang",
            )

        _append_convergence_history(
            csv_path,
            iteration,
            max_force,
            rms_force,
            ci_index,
            image_dirs,
            energies,
            ci_active,
            root,
        )
        if root:
            append_history(
                work_dir,
                iteration,
                image_dirs,
                energies,
                neb_forces,
                ci_index,
                ci_active,
                max_ci,
                max_path,
                rms_force,
                opt_states,
            )
            if args.snapshot_interval and iteration % args.snapshot_interval == 0:
                write_snapshot(work_dir, iteration, image_dirs, images)

        if is_converged(max_ci, max_path, ci_active, args):
            _rlog(
                root,
                f"\n{'=' * 60}\n"
                f"  CONVERGENCE REACHED at iteration {iteration}\n"
                f"  max|F_NEB| = {max_force:.5f} eV/Ang\n"
                f"  RMS|F_NEB| = {rms_force:.5f} eV/Ang\n"
                f"{'=' * 60}",
            )
            code = EXIT_OK
            if root:
                report_energy_profile(image_dirs, energies)
                code = finalize(
                    images,
                    energies,
                    ci_index,
                    image_dirs,
                    copy_dir,
                    args,
                    ci_tangent=tangents[ci_index - 1],
                    converged=True,
                    stop_reason="converged",
                    iteration=iteration,
                    max_ci=max_ci,
                    max_path=max_path,
                    true_forces=true_forces,
                    tangents=tangents,
                    warnings=warnings,
                )
            return parallel.bcast(comm, code)

        if args.dry_run:
            _rlog(root, "Dry-run mode: stopping after first convergence check.")
            return EXIT_OK

        # (e) Update positions, checkpoint the optimizer, re-run VASP
        def checkpoint(updated, _iteration=iteration, _prev_ci=prev_ci):
            if root:
                save_checkpoint(
                    work_dir,
                    _iteration,
                    args.optimizer,
                    _prev_ci,
                    opt_states,
                    digest_texts([format_poscar(p) for p in updated]),
                )

        _update_and_run(
            images=images,
            neb_forces=neb_forces,
            ci_index=effective_ci,
            opt_states=opt_states,
            image_dirs=image_dirs,
            copy_dir=copy_dir,
            iteration=iteration,
            n_inter=n_inter,
            optimizer=args.optimizer,
            step_size=args.step_size,
            vasp_cmd=args.vasp_cmd,
            comm=comm,
            local_workers=args.local_workers,
            sanitize_mpi_env=args.sanitize_mpi_env,
            vasp_timeout=args.vasp_timeout,
            root=root,
            after_write=checkpoint,
        )

        longest = max(longest, time.monotonic() - t_iter)
        reason = _stop_reason(work_dir, t_start, longest, args, comm, root,
                              last=iteration == args.max_iter)
        if reason is not None:
            stop_reason = reason
            break

    # Stopped unconverged: report the path as it now stands on disk, i.e.
    # after the last update and its VASP runs (ADR 0015).
    energies, true_forces = parse_iteration_data(image_dirs, n_atoms)
    images = read_images(image_dirs)
    ci_index = climbing_index(energies)
    ci_active = iteration + 1 >= args.ci_start_iter
    neb_forces, tangents = compute_neb_forces(
        images, true_forces, energies, args.spring_const, ci_index if ci_active else -1
    )
    max_ci, max_path = residuals(neb_forces, ci_index)
    _rlog(
        root,
        f"\n{'!' * 60}\n"
        f"  CI-NEB stopped unconverged after iteration {iteration} ({stop_reason}).\n"
        f"  Current max|F_NEB|: CI {max_ci:.5f}, other images "
        f"{max_path if max_path is not None else float('nan'):.5f} eV/Ang\n"
        f"  Continue with --resume (raise --max-iter if it was reached).\n"
        f"{'!' * 60}",
        level=logging.WARNING,
    )
    if root:
        report_energy_profile(image_dirs, energies)
        finalize(
            images,
            energies,
            ci_index,
            image_dirs,
            copy_dir,
            args,
            ci_tangent=tangents[ci_index - 1],
            converged=False,
            stop_reason=stop_reason,
            iteration=iteration,
            max_ci=max_ci,
            max_path=max_path,
            true_forces=true_forces,
            tangents=tangents,
            warnings=warnings,
        )
    return EXIT_UNCONVERGED
