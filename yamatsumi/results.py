"""
Result files of a run: yamatsumi_result.json and yamatsumi_result.txt.

Both are written whenever a run ends, converged or not (ADR 0015). The JSON
is the machine-readable record; --phase plot and the validation scripts
read it. The text file keeps the labels earlier versions wrote, so that a
reader of an old result still finds them, and adds the new fields.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import __version__
from .errors import EXIT_OK, EXIT_TS_FAILED, EXIT_UNCONVERGED
from .phonon import CONSISTENT_PARTIAL, NOT_CHECKED, VERIFIED
from .run_manifest import write_json_atomic

RESULT_JSON = "yamatsumi_result.json"
RESULT_TXT = "yamatsumi_result.txt"
RESULT_FORMAT = 1

# Verdicts that count as a passed TS check for the exit code (ADR 0015/0017).
_PASSED = {VERIFIED, CONSISTENT_PARTIAL}
# Reasons a TS check may be skipped on request without failing the run.
_SKIPS_ON_REQUEST = {"--skip-ts-verification", "dry run"}


def exit_code(result: dict) -> int:
    """0 / 2 / 3 from a result dict (errors exit 1 before any result exists)."""
    if not result["converged"]:
        return EXIT_UNCONVERGED
    ts = result["ts_verification"]
    if ts["verdict"] in _PASSED:
        return EXIT_OK
    if ts["verdict"] == NOT_CHECKED and ts.get("skip_reason") in _SKIPS_ON_REQUEST:
        return EXIT_OK
    return EXIT_TS_FAILED


def read_result(work_dir: Path) -> Optional[dict]:
    path = Path(work_dir) / RESULT_JSON
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def write_result_files(work_dir: Path, result: dict) -> None:
    work_dir = Path(work_dir)
    result = dict(result)
    result.setdefault("format", RESULT_FORMAT)
    result.setdefault("yamatsumi_version", __version__)
    result.setdefault("written", datetime.now().isoformat(timespec="seconds"))
    write_json_atomic(work_dir / RESULT_JSON, result)
    (work_dir / RESULT_TXT).write_text(format_result_text(result))


def _f(x, fmt):
    return "n/a" if x is None else format(x, fmt)


def format_result_text(r: dict) -> str:
    out = ["CI-NEB Calculation Result", "=" * 50, ""]
    conv = r["convergence"]
    out.append(f"Converged                    : {r['converged']}")
    out.append(f"Stop reason                  : {r['stop_reason']}")
    out.append(f"Last iteration               : {conv['iteration']}")
    out.append(
        f"Residual max|F| CI image     : {_f(conv['max_force_ci'], '.5f')} eV/Ang  "
        f"(threshold {conv['force_tol']:g})"
    )
    out.append(
        f"Residual max|F| other images : {_f(conv['max_force_path'], '.5f')} eV/Ang  "
        f"(threshold {conv['path_force_tol']:g})"
    )
    out.append(f"Geometry file                : {r['geometry_file']}")
    out.append(f"Transition-state image index : {r['ci_index']}")
    out.append(f"Transition-state directory   : {r['ci_directory']}")
    out.append("")
    b = r["barriers"]
    out.append(f"Forward  activation barrier  : {b['forward_eV']:.6f} eV")
    out.append(f"Backward activation barrier  : {b['backward_eV']:.6f} eV")
    if b.get("forward_sigma0_eV") is not None:
        out.append(
            f"Barriers from energy(sigma->0): {b['forward_sigma0_eV']:.6f} / "
            f"{b['backward_sigma0_eV']:.6f} eV (forward / backward)"
        )
    if b.get("spline_max_eV") is not None and b.get("spline_max_reported"):
        out.append(
            f"Spline maximum               : {b['spline_max_eV']:.6f} eV at "
            f"{b['spline_max_distance']:.4f} Ang (differs from the CI by more than 1 meV)"
        )
    rate = r.get("rate")
    if rate:
        out.append(
            f"Arrhenius rate estimate      : {rate['rate_per_s']:.6e} 1/s  "
            f"(T={rate['temperature_K']:.1f} K, nu={rate['attempt_freq_Hz']:.3e} Hz, "
            "order-of-magnitude only, not rigorous TST)"
        )
    out.append("")
    out.append("Energy profile along reaction path:")
    for row in r["images"]:
        extra = f"  s = {row['distance_Ang']:9.4f} Ang"
        if row.get("force_along_path") is not None:
            extra += f"  F.tau = {row['force_along_path']:+.5f} eV/Ang"
        out.append(
            f"  {row['image']}  E = {row['E_eV']:.6f} eV  dE = {row['dE_eV']:+.6f} eV{extra}"
        )
    if r.get("warnings"):
        out.append("")
        out.append("Warnings:")
        out.extend(f"  - {w}" for w in r["warnings"])

    ts = r["ts_verification"]
    out.append("")
    if ts.get("verification_skipped"):
        out.append(
            f"Transition-state phonon verification: SKIPPED ({ts.get('skip_reason')})"
        )
        out.append(f"  TS verdict                  : {ts['verdict']}")
    else:
        tol = ts["zero_mode_tol_meV"]
        out.append("Transition-state phonon verification (IBRION=5):")
        out.append(f"  TS verdict                  : {ts['verdict']}")
        if ts.get("displaced_atoms") is not None:
            out.append(
                f"  Displaced atoms             : {ts['displaced_atoms']} of {ts['free_atoms']} free"
            )
        out.append(f"  Phonon calculation failed   : {ts['phonon_calculation_failed']}")
        out.append(f"  Imaginary frequencies found : {ts['n_imaginary']}")
        out.append(f"  Zero modes (|nu| <= {tol:g} meV): {ts['n_zero_modes']}")
        out.append(f"  TS criterion satisfied      : {ts['is_transition_state']}")
        if ts.get("eigenvector_tangent_alignment") is not None:
            out.append(
                f"  Eigenvector-tangent alignment: {ts['eigenvector_tangent_alignment']:.4f}  "
                "(1.0 = imaginary mode exactly along the NEB reaction coordinate)"
            )
        if ts.get("frequencies"):
            out.append("  All frequencies (meV):")
            for k, freq in enumerate(ts["frequencies"]):
                tag = (
                    " [imaginary]"
                    if freq < -tol
                    else " [zero mode]"
                    if abs(freq) <= tol
                    else ""
                )
                out.append(f"    {k + 1:4d}  {freq:10.4f} meV{tag}")
    return "\n".join(out) + "\n"
