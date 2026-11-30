"""Custom exception type shared across the yamatsumi package."""


class NEBError(RuntimeError):
    """Raised for unrecoverable errors in the CI-NEB workflow."""


# Exit codes of the yamatsumi command (docs/adr/0015).
EXIT_OK = 0           # converged; TS check passed or skipped on request
EXIT_ERROR = 1        # NEBError, failed VASP run, bad input
EXIT_UNCONVERGED = 2  # stopped unconverged: --max-iter, STOP file, --max-walltime
EXIT_TS_FAILED = 3    # converged, but the TS check failed or its phonon run failed
