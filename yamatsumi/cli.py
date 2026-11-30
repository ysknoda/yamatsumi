"""Command-line interface: argument parser and program entry point."""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional, Sequence, Set

from . import __version__, parallel
from .constants import (
    DEFAULT_ATTEMPT_FREQ_HZ,
    DEFAULT_CI_START_ITER,
    DEFAULT_COPY_DIR,
    DEFAULT_FINAL_POSCAR,
    DEFAULT_FIRE_ALPHA0,
    DEFAULT_FIRE_DT0,
    DEFAULT_FIRE_DT_MAX,
    DEFAULT_FIRE_F_ALPHA,
    DEFAULT_FIRE_F_DEC,
    DEFAULT_FIRE_F_INC,
    DEFAULT_FIRE_N_MIN,
    DEFAULT_FORCE_TOL,
    DEFAULT_INIT_POSCAR,
    DEFAULT_LOCAL_WORKERS,
    DEFAULT_LOG_INTERVAL,
    DEFAULT_MAX_ITER,
    DEFAULT_NUM_IMAGES,
    DEFAULT_OPTIMIZER,
    DEFAULT_INTERMEDIATE_MIN_TOL_MEV,
    DEFAULT_PATH_INTERPOLATION,
    DEFAULT_PHONON_EDIFF,
    DEFAULT_PHONON_NFREE,
    DEFAULT_PHONON_POTIM,
    DEFAULT_PLOT_FMT,
    DEFAULT_PLOT_OUT,
    DEFAULT_QUICKMIN_DT,
    DEFAULT_RATE_ESTIMATE,
    DEFAULT_SD_ALPHA,
    DEFAULT_SNAPSHOT_INTERVAL,
    DEFAULT_SPRING_CONST,
    DEFAULT_STEP_SIZE,
    DEFAULT_TEMPERATURE_K,
    DEFAULT_VASP_CMD,
    DEFAULT_WORK_DIR,
    DEFAULT_ZERO_MODE_TOL_MEV,
)
from .errors import EXIT_ERROR, EXIT_OK, NEBError
from .validation import validate_args  # noqa: F401  (re-exported)
from .phases.init_phase import phase_init
from .phases.neb_phase import phase_neb
from .phases.plot_phase import phase_plot
from .phases.verify_phase import phase_verify

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser."""
    _EPILOG = """
Examples
--------
  # Full pipeline, 7 images, 4 MPI ranks (per-image VASP), Quick-Min optimiser:
  python -m yamatsumi --phase all --num-images 7 \\
                   --vasp-cmd "mpirun -np 4 vasp_std" --optimizer quickmin

  # Full pipeline with FIRE and a 3-iteration NEB warm-up:
  python -m yamatsumi --phase all --optimizer fire --ci-start-iter 4

  # Resume an interrupted NEB run (keeps existing convergence_history.csv):
  python -m yamatsumi --phase neb --resume

  # Log full energy profile every 5 iterations to reduce output:
  python -m yamatsumi --phase neb --log-interval 5

  # Stop cleanly after the current iteration (exit code 2; resume later):
  touch NEB_run/STOP

  # Phonon check of the current climbing image, converged or not; a
  # finished phonon run of the same geometry is re-analysed, not re-run:
  python -m yamatsumi --phase verify --zero-mode-tol 0.5

  # Re-plot the energy profile in SVG format:
  python -m yamatsumi --phase plot --plot-fmt svg --plot-out mep.svg

  # Non-default structure filenames:
  python -m yamatsumi --init IS/POSCAR --final FS/POSCAR --work-dir run01

  # Parallelise NEB images across a local thread pool (single workstation,
  # no MPI needed):
  python -m yamatsumi --phase all --local-workers 4

  # Parallelise NEB images across MPI ranks (one rank per image):
  mpirun -n 7 python -m yamatsumi --phase all --num-images 5

  # Better initial-path guess for multi-atom systems (IDPP) plus an
  # order-of-magnitude Arrhenius rate estimate at 500 K:
  python -m yamatsumi --phase all --path-interpolation idpp \\
                   --rate-estimate arrhenius --temperature 500

Notes
-----
  * CopyDir must contain INCAR, KPOINTS, and POTCAR (any POSCAR is ignored).
  * Endpoint images (00 and the last) are fixed after Phase 1.
  * Phonon verification (IBRION=5) runs automatically after convergence.
  * convergence_history.csv and history.jsonl are written each iteration.
  * Exit codes: 0 done, 1 error, 2 stopped unconverged, 3 TS check failed.
  * Energy-profile plotting requires matplotlib  (pip install matplotlib).
  * For HPC clusters: --vasp-cmd "mpirun -np 16 vasp_std"
  * Launching this program itself under mpirun (e.g. "mpirun -n 7 python -m
    yamatsumi ...") distributes NEB images across ranks; --local-workers gives
    the same kind of speedup on a single machine without mpirun.
"""
    p = argparse.ArgumentParser(
        prog="yamatsumi",
        description=(
            "CI-NEB (Climbing Image Nudged Elastic Band) transition-state "
            "search using VASP.\n\n"
            "Phases:\n"
            "  init  -- interpolate images and run initial SP calculations\n"
            "  neb   -- CI-NEB geometry optimisation loop\n"
            "  all   -- init then neb  [default]\n"
            "  plot  -- re-plot the energy profile from an existing run\n"
            "  verify -- phonon check of the current climbing image, converged or not\n\n"
            "Run with -h for the full option reference."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument(
        "--version", action="version", version=f"yamatsumi {__version__}",
        help="Print the yamatsumi version and exit",
    )
    p.add_argument(
        "--phase", choices=["init", "neb", "all", "plot", "verify"], default="all",
        metavar="PHASE",
        help="Workflow phase: init | neb | all (default) | plot | verify",
    )

    struct = p.add_argument_group("Input structures")
    struct.add_argument(
        "--init", default=DEFAULT_INIT_POSCAR, metavar="FILE",
        help=f"Initial-state POSCAR  (default: {DEFAULT_INIT_POSCAR})",
    )
    struct.add_argument(
        "--final", default=DEFAULT_FINAL_POSCAR, metavar="FILE",
        help=f"Final-state POSCAR    (default: {DEFAULT_FINAL_POSCAR})",
    )

    neb = p.add_argument_group("CI-NEB algorithm parameters")
    neb.add_argument(
        "--num-images", type=int, default=DEFAULT_NUM_IMAGES, metavar="N",
        help=f"Intermediate images excluding endpoints  (default: {DEFAULT_NUM_IMAGES})",
    )
    neb.add_argument(
        "--path-interpolation", default=DEFAULT_PATH_INTERPOLATION, metavar="MODE",
        choices=["linear", "idpp"],
        help=(
            "Initial-path generation (Phase 1): linear (plain MIC "
            "interpolation) | idpp (Image Dependent Pair Potential; tends "
            f"to avoid atom pass-through on multi-atom paths)  "
            f"(default: {DEFAULT_PATH_INTERPOLATION})"
        ),
    )
    neb.add_argument(
        "--spring-const", type=float, default=DEFAULT_SPRING_CONST, metavar="K",
        help=f"NEB spring constant k [eV/Ang]  (default: {DEFAULT_SPRING_CONST})",
    )
    neb.add_argument(
        "--force-tol", type=float, default=DEFAULT_FORCE_TOL, metavar="TOL",
        help=f"Convergence threshold: max|F_NEB| [eV/Ang]  (default: {DEFAULT_FORCE_TOL})",
    )
    neb.add_argument(
        "--path-force-tol", type=float, default=None, metavar="TOL",
        help=(
            "Convergence threshold for the images other than the climbing image "
            "[eV/Ang]; the climbing image is held to --force-tol. Must not be "
            "below --force-tol (docs/adr/0016)  (default: --force-tol)"
        ),
    )
    neb.add_argument(
        "--perturb-images", type=float, default=0.0, metavar="AMP",
        help=(
            "Displace the free atoms of the intermediate images by a seeded random "
            "vector of at most AMP Ang before the first VASP call (Phase 1), so a "
            "path started in a symmetric subspace can leave it (docs/adr/0019)  "
            "(default: 0, off)"
        ),
    )
    neb.add_argument(
        "--seed", type=int, default=0, metavar="N",
        help="Random seed for --perturb-images  (default: 0)",
    )
    neb.add_argument(
        "--step-size", type=float, default=DEFAULT_STEP_SIZE, metavar="DX",
        help=(
            "Largest per-atom Cartesian displacement in one step, for every "
            f"optimiser (VTST MAXMOVE) [Ang]  (default: {DEFAULT_STEP_SIZE})"
        ),
    )
    neb.add_argument(
        "--max-iter", type=int, default=DEFAULT_MAX_ITER, metavar="N",
        help=f"Maximum CI-NEB iterations  (default: {DEFAULT_MAX_ITER})",
    )
    neb.add_argument(
        "--ci-start-iter", type=int, default=DEFAULT_CI_START_ITER, metavar="N",
        help=(
            f"Iteration at which CI is activated; earlier iters run as plain "
            f"NEB (warm-up)  (default: {DEFAULT_CI_START_ITER})"
        ),
    )
    neb.add_argument(
        "--optimizer", default=DEFAULT_OPTIMIZER, metavar="ALG",
        choices=["sd", "quickmin", "fire"],
        help=(
            "Optimiser: fire | quickmin | sd, with VTST Tools semantics. "
            "fire is the only one validated on an asymmetric test surface; "
            f"see docs/adr/0002  (default: {DEFAULT_OPTIMIZER})"
        ),
    )
    p.add_argument(
        "--sd-alpha", type=float, default=DEFAULT_SD_ALPHA, metavar="A",
        help=(
            "Steepest descent moves A*F before the --step-size cap "
            f"(VTST SDALPHA) [Ang^2/eV]  (default: {DEFAULT_SD_ALPHA})"
        ),
    )
    p.add_argument(
        "--quickmin-dt", type=float, default=DEFAULT_QUICKMIN_DT, metavar="DT",
        help=f"Quick-Min time step, unit mass (VTST TIMESTEP)  (default: {DEFAULT_QUICKMIN_DT})",
    )

    fire = p.add_argument_group(
        "FIRE hyper-parameters",
        description="Stored in OptimizerState. Defaults suit most runs.",
    )
    fire.add_argument("--fire-dt0",     type=float, default=DEFAULT_FIRE_DT0,
                       metavar="DT", help=f"Initial dt  (default: {DEFAULT_FIRE_DT0})")
    fire.add_argument("--fire-dt-max",  type=float, default=DEFAULT_FIRE_DT_MAX,
                       metavar="DT", help=f"Maximum dt  (default: {DEFAULT_FIRE_DT_MAX})")
    fire.add_argument("--fire-n-min",   type=int,   default=DEFAULT_FIRE_N_MIN,
                       metavar="N",  help=f"Min positive-power steps before dt increase  (default: {DEFAULT_FIRE_N_MIN})")
    fire.add_argument("--fire-f-inc",   type=float, default=DEFAULT_FIRE_F_INC,
                       metavar="F",  help=f"dt increase factor  (default: {DEFAULT_FIRE_F_INC})")
    fire.add_argument("--fire-f-dec",   type=float, default=DEFAULT_FIRE_F_DEC,
                       metavar="F",  help=f"dt decrease factor  (default: {DEFAULT_FIRE_F_DEC})")
    fire.add_argument("--fire-alpha0",  type=float, default=DEFAULT_FIRE_ALPHA0,
                       metavar="A",  help=f"Initial alpha  (default: {DEFAULT_FIRE_ALPHA0})")
    fire.add_argument("--fire-f-alpha", type=float, default=DEFAULT_FIRE_F_ALPHA,
                       metavar="F",  help=f"Alpha damping factor  (default: {DEFAULT_FIRE_F_ALPHA})")

    paths = p.add_argument_group("File and directory paths")
    paths.add_argument(
        "--copy-dir", default=DEFAULT_COPY_DIR, metavar="DIR",
        help=f"Template VASP inputs (POSCAR ignored)  (default: {DEFAULT_COPY_DIR})",
    )
    paths.add_argument(
        "--work-dir", default=DEFAULT_WORK_DIR, metavar="DIR",
        help=f"Top-level working directory  (default: {DEFAULT_WORK_DIR})",
    )
    paths.add_argument(
        "--vasp-cmd", default=DEFAULT_VASP_CMD, metavar="CMD",
        help=f"VASP executable / MPI command  (default: {DEFAULT_VASP_CMD})",
    )
    paths.add_argument(
        "--vasp-timeout", type=float, default=None, metavar="SEC",
        help=(
            "Kill and treat as failed any single-point VASP invocation running "
            "longer than SEC seconds. Does not apply to the phonon check; see "
            "--phonon-timeout  (default: no timeout)"
        ),
    )

    parallel_g = p.add_argument_group(
        "Parallelism",
        description=(
            "Priority: MPI (when this program itself is launched via mpirun "
            "with more than one rank) > --local-workers thread pool > serial."
        ),
    )
    parallel_g.add_argument(
        "--local-workers", type=int, default=DEFAULT_LOCAL_WORKERS, metavar="N",
        help=(
            "Run up to N image VASP calculations concurrently in a local "
            f"thread pool (single workstation, no MPI needed)  (default: {DEFAULT_LOCAL_WORKERS})"
        ),
    )
    parallel_g.add_argument(
        "--sanitize-mpi-env", action="store_true",
        help=(
            "Strip OMPI_*/PMI_*/PMIX_*/HYDRA_* environment variables before "
            "launching --vasp-cmd. Only useful if --vasp-cmd itself invokes "
            "mpirun/mpiexec from inside an already MPI-parallel yamatsumi run "
            "(nested MPI); leave off otherwise."
        ),
    )

    ts_g = p.add_argument_group("Transition-state verification (finite-difference phonons)")
    ts_g.add_argument(
        "--zero-mode-tol", type=float, default=DEFAULT_ZERO_MODE_TOL_MEV, metavar="MEV",
        help=(
            "Phonon modes with |nu| at or below this value (meV) are counted as "
            "translational zero modes rather than imaginary modes. VASP prints "
            "the three translational modes of a periodic cell with arbitrary "
            "sign. 0 restores a sign-only count. The default is calibrated on "
            "real VASP output, see docs/adr/0006 "
            f"(default: {DEFAULT_ZERO_MODE_TOL_MEV})"
        ),
    )

    ts_g.add_argument(
        "--phonon-timeout", type=float, default=None, metavar="SEC",
        help=(
            "Kill and treat as failed a phonon (IBRION = 5) run longer than SEC "
            "seconds. It runs 6N single points, so a --vasp-timeout sized for "
            "one would kill it  (default: no timeout)"
        ),
    )
    ts_g.add_argument(
        "--phonon-potim", type=float, default=DEFAULT_PHONON_POTIM, metavar="ANG",
        help=f"Finite-difference displacement (POTIM) [Ang]  (default: {DEFAULT_PHONON_POTIM})",
    )
    ts_g.add_argument(
        "--phonon-nfree", type=int, default=DEFAULT_PHONON_NFREE, choices=[2, 4], metavar="N",
        help=f"Displacements per direction (NFREE): 2 | 4  (default: {DEFAULT_PHONON_NFREE})",
    )
    ts_g.add_argument(
        "--phonon-ediff", type=float, default=DEFAULT_PHONON_EDIFF, metavar="EV",
        help=f"EDIFF of the phonon run [eV]  (default: {DEFAULT_PHONON_EDIFF:g})",
    )
    ts_g.add_argument(
        "--phonon-atoms", default=None, metavar="LIST",
        help=(
            "Displace only these atoms (1-based, POSCAR order, e.g. 12,15-18). The "
            "verdict is then 'consistent_partial' at best (docs/adr/0017)  "
            "(default: every atom the NEB moves)"
        ),
    )
    ts_g.add_argument(
        "--phonon-radius", type=float, default=None, metavar="ANG",
        help=(
            "Also displace every free atom within ANG Ang (minimum image) of an "
            "atom of --phonon-atoms  (default: none)"
        ),
    )
    ts_g.add_argument(
        "--rerun-phonon", action="store_true",
        help=(
            "With --phase verify, repeat the phonon run even if a finished one of "
            "the same geometry exists (default: re-analyse it)"
        ),
    )
    ts_g.add_argument(
        "--skip-ts-verification", action="store_true",
        help=(
            "Do not run the finite-difference phonon check (IBRION = 5) after "
            "convergence. It costs 6N single points for N free atoms -- 378 "
            "for a 63-atom cell -- so skip it when that is unaffordable; the "
            "result then reports the TS as not checked."
        ),
    )

    rate_g = p.add_argument_group(
        "Reaction-rate estimate (optional)",
        description=(
            "Arrhenius is a crude order-of-magnitude estimate from the "
            "electronic barrier and an assumed attempt frequency alone -- "
            "not a rigorous transition-state-theory rate."
        ),
    )
    rate_g.add_argument(
        "--rate-estimate", default=DEFAULT_RATE_ESTIMATE, metavar="MODE",
        choices=["none", "arrhenius"],
        help=f"Rate-constant estimate to report: none | arrhenius  (default: {DEFAULT_RATE_ESTIMATE})",
    )
    rate_g.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE_K, metavar="K",
        help=f"Temperature for --rate-estimate  (default: {DEFAULT_TEMPERATURE_K})",
    )
    rate_g.add_argument(
        "--attempt-freq", type=float, default=DEFAULT_ATTEMPT_FREQ_HZ, metavar="HZ",
        help=f"Attempt frequency (nu) for --rate-estimate arrhenius  (default: {DEFAULT_ATTEMPT_FREQ_HZ:.1e})",
    )

    plot_g = p.add_argument_group("Energy-profile plot (requires matplotlib)")
    plot_g.add_argument(
        "--plot-out", default=DEFAULT_PLOT_OUT, metavar="FILE",
        help=f"Output figure filename  (default: {DEFAULT_PLOT_OUT})",
    )
    plot_g.add_argument(
        "--plot-fmt", default=DEFAULT_PLOT_FMT, metavar="FMT",
        choices=["png", "svg", "pdf", "eps"],
        help="Figure format: png | svg | pdf | eps  (default: png)",
    )
    plot_g.add_argument(
        "--no-show", action="store_true",
        help="Save plot but do NOT open an interactive window (HPC).",
    )

    misc = p.add_argument_group("Miscellaneous")
    misc.add_argument(
        "--resume", action="store_true",
        help=(
            "Resume an interrupted --phase neb run.  "
            "Skips archiving convergence_history.csv and reuses existing "
            "OUTCAR data from the last completed iteration. Images whose "
            "OUTCAR is missing or unfinished (a run killed inside a VASP "
            "call) are re-run on their current POSCAR first."
        ),
    )
    misc.add_argument(
        "--max-walltime", type=float, default=None, metavar="HOURS",
        help=(
            "Stop the NEB loop at an iteration boundary when elapsed time plus the "
            "longest iteration so far would exceed HOURS; exit code 2. The phonon "
            "check is not held to it. A file named STOP in --work-dir stops the "
            "loop the same way  (default: no limit)"
        ),
    )
    misc.add_argument(
        "--snapshot-interval", type=int, default=DEFAULT_SNAPSHOT_INTERVAL, metavar="N",
        help=(
            "Copy the image POSCARs to history/iter_NNNN/ every N iterations; 0 = "
            f"never  (default: {DEFAULT_SNAPSHOT_INTERVAL})"
        ),
    )
    misc.add_argument(
        "--intermediate-min-tol", type=float, default=DEFAULT_INTERMEDIATE_MIN_TOL_MEV,
        metavar="MEV",
        help=(
            "Warn when an intermediate image lies more than MEV meV below both "
            "neighbours (a minimum along the path)  "
            f"(default: {DEFAULT_INTERMEDIATE_MIN_TOL_MEV:g})"
        ),
    )
    misc.add_argument(
        "--reset-optimizer", action="store_true",
        help=(
            "With --resume, discard the saved optimizer state (velocities, "
            "FIRE dt and alpha) and start the optimizer afresh, as yamatsumi "
            "1.0.0a4 always did (docs/adr/0012)."
        ),
    )
    misc.add_argument(
        "--log-interval", type=int, default=DEFAULT_LOG_INTERVAL, metavar="N",
        help=(
            f"Print the full energy profile every N iterations  "
            f"(default: {DEFAULT_LOG_INTERVAL}; 1 = every iteration)"
        ),
    )
    misc.add_argument(
        "--dry-run", action="store_true",
        help="Prepare files but do NOT launch VASP.",
    )
    misc.add_argument(
        "--allow-vasp-relaxation", action="store_true",
        help=(
            "Skip the startup check that CopyDir/INCAR keeps VASP as a "
            "single-point evaluator (NSW=0, IBRION=-1). Only pass this if "
            "you intentionally want VASP to relax ions internally; "
            "yamatsumi otherwise still pairs its result with the "
            "pre-relaxation POSCAR positions it wrote, silently."
        ),
    )
    misc.add_argument(
        "--verbose", action="store_true",
        help="Enable DEBUG-level logging.",
    )

    return p


def explicit_dests(argv: Sequence[str]) -> Set[str]:
    """
    argparse dest names the user actually gave on the command line, as
    opposed to those left at their defaults. The run manifest needs the
    difference (docs/adr/0011): on --resume a flag that was not given is
    inherited from the run, not reset to its default.
    """
    probe = build_parser()
    for action in probe._actions:
        action.default = argparse.SUPPRESS
    return set(vars(probe.parse_args(list(argv))))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse *argv* (default: sys.argv[1:]) and record which flags were given."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.explicit_flags = explicit_dests(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Entry point. Returns the exit code (docs/adr/0015): 0 success, 2 stopped
    unconverged, 3 converged but the TS check failed. Errors exit with 1.
    """
    args = parse_args(argv)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    comm = parallel.get_comm()
    code = EXIT_OK
    try:
        validate_args(args)
        if args.phase in ("init", "all"):
            phase_init(args)
        if args.phase in ("neb", "all"):
            code = phase_neb(args)
        if args.phase == "plot":
            phase_plot(args)
        if args.phase == "verify":
            code = phase_verify(args)
    except NEBError as exc:
        logger.error(f"NEBError: {exc}")
        if parallel.is_parallel(comm):
            comm.Abort(1)
        sys.exit(EXIT_ERROR)
    except Exception:
        # Last-resort safety net: under MPI, an unanticipated exception on
        # one rank must not leave the others blocked forever at the next
        # collective call, so tear down the whole MPI job instead of just
        # this process.
        logger.exception("Unhandled exception in yamatsumi")
        if parallel.is_parallel(comm):
            comm.Abort(1)
        raise
    return code if isinstance(code, int) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
