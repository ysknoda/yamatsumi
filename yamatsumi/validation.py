"""
Semantic checks of the parsed arguments.

Kept apart from cli.py so that the phases can run the checks again after
the run manifest has filled in inherited flags (docs/adr/0011), without
importing the CLI module that imports them.
"""
from __future__ import annotations

from .errors import NEBError


def validate_args(args) -> None:
    """
    Reject numeric CLI values that argparse's type= cannot catch but that
    either crash outright or silently produce meaningless physics.

    argparse only enforces that these parse as int/float, so every check
    below corresponds to a value that is syntactically fine yet has no valid
    interpretation:

    * ``--log-interval 0`` reaches ``iteration % 0`` -> ZeroDivisionError.
    * ``--vasp-timeout 0`` makes every VASP invocation time out instantly.
    * ``--step-size`` of 0 never moves an image (so the run can never
      converge); a negative value steps *along* the force's uphill direction
      and diverges.
    * ``--spring-const`` below 0 is an anti-restoring spring: images repel
      along the path instead of staying evenly spaced. (Exactly 0 is a
      legitimate "no spring" NEB variant and is allowed.)
    * ``--force-tol`` of 0 or less can never be satisfied by a norm.
    * ``--num-images`` below 1 leaves no intermediate image to optimise.

    ``--temperature`` / ``--attempt-freq`` are deliberately not checked here:
    they are consumed only by phase_neb, which validates them itself before
    starting its (expensive) optimisation loop.
    """
    positive_int   = [("--num-images", args.num_images),
                      ("--max-iter", args.max_iter),
                      ("--ci-start-iter", args.ci_start_iter),
                      ("--log-interval", args.log_interval),
                      ("--local-workers", args.local_workers)]
    positive_float = [("--step-size", args.step_size),
                      ("--force-tol", args.force_tol),
                      ("--sd-alpha", args.sd_alpha),
                      ("--quickmin-dt", args.quickmin_dt)]

    for flag, value in positive_int:
        if value < 1:
            raise NEBError(f"{flag} must be at least 1 (got {value}).")
    for flag, value in positive_float:
        if value <= 0.0:
            raise NEBError(f"{flag} must be positive (got {value}).")
    if args.spring_const < 0.0:
        raise NEBError(
            f"--spring-const must not be negative (got {args.spring_const}); "
            "a negative spring constant pushes images apart along the path "
            "instead of keeping them evenly spaced."
        )
    # FIRE (Bitzek et al., PRL 97, 170201 (2006)) needs dt to grow on a
    # downhill run (f_inc > 1), shrink on a reset (0 < f_dec < 1), and a
    # mixing weight in (0, 1]. Out-of-range values froze every image
    # (--fire-dt0 0), made dt run away on resets (--fire-f-dec 1.5), or
    # flipped the velocity each step (--fire-alpha0 2).
    fire_rules = [
        ("--fire-dt0", args.fire_dt0, args.fire_dt0 > 0.0, "must be positive"),
        ("--fire-dt-max", args.fire_dt_max, args.fire_dt_max >= args.fire_dt0,
         f"must be at least --fire-dt0 ({args.fire_dt0})"),
        ("--fire-f-inc", args.fire_f_inc, args.fire_f_inc > 1.0, "must be greater than 1"),
        ("--fire-f-dec", args.fire_f_dec, 0.0 < args.fire_f_dec < 1.0, "must lie strictly between 0 and 1"),
        ("--fire-alpha0", args.fire_alpha0, 0.0 < args.fire_alpha0 <= 1.0, "must lie in (0, 1]"),
        ("--fire-f-alpha", args.fire_f_alpha, 0.0 < args.fire_f_alpha <= 1.0, "must lie in (0, 1]"),
        ("--fire-n-min", args.fire_n_min, args.fire_n_min >= 0, "must not be negative"),
    ]
    for flag, value, ok, rule in fire_rules:
        if not ok:
            raise NEBError(f"{flag} {rule} (got {value}).")
    if args.zero_mode_tol < 0.0:
        raise NEBError(
            f"--zero-mode-tol must not be negative (got {args.zero_mode_tol}); "
            "use 0 for a sign-only imaginary-mode count."
        )
    for flag, value in (("--vasp-timeout", args.vasp_timeout),
                        ("--phonon-timeout", args.phonon_timeout)):
        if value is not None and value <= 0.0:
            raise NEBError(
                f"{flag} must be positive (got {value}); "
                "omit it entirely for the default unbounded wait."
            )
    if args.path_force_tol is not None and args.path_force_tol < args.force_tol:
        raise NEBError(
            f"--path-force-tol ({args.path_force_tol}) must not be below --force-tol "
            f"({args.force_tol}): the climbing image is never held to a looser "
            "threshold than the rest of the path (docs/adr/0016)."
        )
    nonneg = [("--perturb-images", args.perturb_images),
              ("--snapshot-interval", args.snapshot_interval),
              ("--intermediate-min-tol", args.intermediate_min_tol)]
    for flag, value in nonneg:
        if value < 0:
            raise NEBError(f"{flag} must not be negative (got {value}).")
    positive_optional = [("--max-walltime", args.max_walltime),
                         ("--phonon-radius", args.phonon_radius)]
    for flag, value in positive_optional:
        if value is not None and value <= 0.0:
            raise NEBError(f"{flag} must be positive (got {value}).")
    for flag, value in (("--phonon-potim", args.phonon_potim), ("--phonon-ediff", args.phonon_ediff)):
        if value <= 0.0:
            raise NEBError(f"{flag} must be positive (got {value}).")
    if args.phonon_radius is not None and not args.phonon_atoms:
        raise NEBError("--phonon-radius needs --phonon-atoms to measure from.")
    if args.phonon_atoms:
        from .phonon import parse_atom_list
        parse_atom_list(args.phonon_atoms)
