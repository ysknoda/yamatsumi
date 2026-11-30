"""
Run manifest: <work-dir>/yamatsumi_run.json (ADR 0011).

The manifest records the yamatsumi version and every flag of a run, and
governs what a later invocation on the same work directory may change:

* structural flags (num_images, init, final, copy_dir) are inherited when
  not given, and a given value that differs from the manifest is an error;
* tunable flags (everything else that shapes the run) are inherited on
  --resume when not given; a given value overrides the manifest, and the
  change is appended to the manifest's history.

Which flags were given explicitly is carried on the argument namespace as
``args.explicit_flags`` (a set of argparse dest names), filled in by
``cli.parse_args``. A namespace without that attribute (built directly by
an API caller or a test) is treated as giving every flag explicitly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from . import __version__
from .errors import NEBError

logger = logging.getLogger(__name__)

MANIFEST_NAME = "yamatsumi_run.json"
MANIFEST_FORMAT = 1

STRUCTURAL_FLAGS = ("num_images", "init", "final", "copy_dir")
PATH_FLAGS = ("init", "final", "copy_dir")
# Per-invocation switches: never recorded, never inherited.
NOT_RECORDED = frozenset(
    {
        "phase",
        "resume",
        "dry_run",
        "verbose",
        "work_dir",
        "explicit_flags",
        "reset_optimizer",
        "rerun_phonon",
    }
)


def manifest_path(work_dir: Path) -> Path:
    return Path(work_dir) / MANIFEST_NAME


def _is_explicit(args, dest: str) -> bool:
    explicit = getattr(args, "explicit_flags", None)
    return True if explicit is None else dest in explicit


def _flag_value(args, dest: str) -> Any:
    value = getattr(args, dest)
    if dest in PATH_FLAGS and value is not None:
        return str(Path(value).resolve())
    return value


def recorded_flags(args) -> Dict[str, Any]:
    """Every recorded flag of *args*, JSON-serialisable, paths made absolute."""
    return {
        dest: _flag_value(args, dest)
        for dest in sorted(vars(args))
        if dest not in NOT_RECORDED and not dest.startswith("_")
    }


def selective_dynamics_digest(
    selective_dynamics: Optional[np.ndarray],
) -> Optional[str]:
    """SHA-256 of a Selective Dynamics mask (None when the POSCAR has none)."""
    if selective_dynamics is None:
        return None
    mask = np.asarray(selective_dynamics, dtype=bool)
    return hashlib.sha256(mask.tobytes() + str(mask.shape).encode()).hexdigest()


def read_manifest(work_dir: Path) -> Optional[dict]:
    path = manifest_path(work_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise NEBError(f"{path} is not a readable run manifest: {exc}") from exc
    if not isinstance(data, dict) or "flags" not in data:
        raise NEBError(f"{path} is not a yamatsumi run manifest (no 'flags').")
    return data


def write_json_atomic(path: Path, data: dict) -> None:
    """Write *data* as JSON so that a kill can never leave half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def _history_entry(phase: str, changes: dict, **extra) -> dict:
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "yamatsumi_version": __version__,
        "phase": phase,
        "changes": changes,
    }
    entry.update(extra)
    return entry


def write_new_manifest(
    work_dir: Path, args, selective_dynamics: Optional[np.ndarray]
) -> dict:
    """Start a new manifest (phase init: a new run in *work_dir*)."""
    data = {
        "format": MANIFEST_FORMAT,
        "yamatsumi_version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        "flags": recorded_flags(args),
        "selective_dynamics_sha256": selective_dynamics_digest(selective_dynamics),
        "history": [_history_entry("init", {})],
    }
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    write_json_atomic(manifest_path(work_dir), data)
    return data


def _image_dir_count(work_dir: Path) -> int:
    return sum(1 for p in Path(work_dir).iterdir() if p.is_dir() and p.name.isdigit())


def apply_structural(args, manifest: dict) -> None:
    """
    Inherit structural flags not given; reject given ones that differ.
    Used by every phase that reads an existing run.
    """
    flags = manifest["flags"]
    for dest in STRUCTURAL_FLAGS:
        if dest not in flags:
            continue
        stored = flags[dest]
        if _is_explicit(args, dest):
            given = _flag_value(args, dest)
            if given != stored:
                raise NEBError(
                    f"--{dest.replace('_', '-')} {given} differs from the value this "
                    f"run was started with ({stored}, recorded in {MANIFEST_NAME}). "
                    "It fixes the image chain, so it cannot change within a run; "
                    "start a new run in a fresh --work-dir instead (docs/adr/0011)."
                )
        else:
            setattr(args, dest, stored)


def check_selective_dynamics(
    manifest: dict, selective_dynamics: Optional[np.ndarray], where: str
) -> None:
    stored = manifest.get("selective_dynamics_sha256", "absent")
    if stored == "absent":
        return
    if selective_dynamics_digest(selective_dynamics) != stored:
        raise NEBError(
            f"The Selective Dynamics mask of {where} differs from the one this run "
            f"was started with ({MANIFEST_NAME}). Fixed and free atoms cannot "
            "change within a run (docs/adr/0011)."
        )


def reconcile_for_neb(
    work_dir: Path,
    args,
    selective_dynamics_of,
    start_iteration: int,
    write: bool = True,
) -> dict:
    """
    Bring *args* in line with the run manifest before phase neb starts, and
    record what this invocation changes. *selective_dynamics_of* is a
    callable returning the Selective Dynamics mask of image 00 once the
    structural flags are settled.

    A work directory without a manifest (yamatsumi 1.0.0a4 or earlier) is
    adopted: a manifest is written from the current flags, after checking
    that the number of image directories matches --num-images.

    With *write* False (MPI ranks other than 0, after rank 0 has written)
    the manifest is only read and applied.
    """
    from .directories import check_no_legacy_image_dirs

    work_dir = Path(work_dir)
    manifest = read_manifest(work_dir)
    if manifest is None:
        check_no_legacy_image_dirs(work_dir, args.num_images)
        if work_dir.is_dir():
            found = _image_dir_count(work_dir)
            if found and found != args.num_images + 2:
                raise NEBError(
                    f"{work_dir} holds {found} image directories, but --num-images "
                    f"{args.num_images} needs {args.num_images + 2}. This run has no "
                    f"{MANIFEST_NAME} to say how it was started; pass the "
                    "--num-images it was started with."
                )
        logger.warning(
            f"  {work_dir} has no {MANIFEST_NAME} (a run from yamatsumi 1.0.0a4 or "
            "earlier): adopting it with the current flags (docs/adr/0011)."
        )
        if work_dir.is_dir() and write:
            data = {
                "format": MANIFEST_FORMAT,
                "yamatsumi_version": __version__,
                "created": datetime.now().isoformat(timespec="seconds"),
                "flags": recorded_flags(args),
                "selective_dynamics_sha256": selective_dynamics_digest(
                    selective_dynamics_of()
                ),
                "history": [
                    _history_entry(
                        "neb (adopted)",
                        {},
                        resume=bool(args.resume),
                        start_iteration=start_iteration,
                    )
                ],
            }
            write_json_atomic(manifest_path(work_dir), data)
            return data
        return {}

    apply_structural(args, manifest)
    check_selective_dynamics(manifest, selective_dynamics_of(), "image 00")

    flags = manifest["flags"]
    changes = {}
    for dest, current in recorded_flags(args).items():
        if dest in STRUCTURAL_FLAGS:
            continue
        if dest not in flags:
            flags[dest] = current  # a flag added in a newer yamatsumi
            continue
        if args.resume and not _is_explicit(args, dest):
            setattr(args, dest, flags[dest])
        elif current != flags[dest]:
            changes[dest] = {"old": flags[dest], "new": current}
            flags[dest] = current
    for dest, change in changes.items() if write else ():
        logger.info(
            f"  --{dest.replace('_', '-')} changed from {change['old']} to "
            f"{change['new']} at iteration {start_iteration} (recorded in {MANIFEST_NAME})."
        )
    if write:
        manifest["history"].append(
            _history_entry(
                "neb",
                changes,
                resume=bool(args.resume),
                start_iteration=start_iteration,
            )
        )
        write_json_atomic(manifest_path(work_dir), manifest)
    return manifest
