"""
Per-iteration history of a run (plan item 2.3).

* history.jsonl: one JSON line per iteration with every image's energy and
  max|F_NEB|, the climbing image and each image's optimizer dt and alpha.
  convergence_history.csv keeps its columns beside it.
* history/iter_NNNN/XX.vasp: the image POSCARs evaluated in that
  iteration, every --snapshot-interval iterations, so an earlier path can
  be inspected or restored by copying files.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from .poscar import Poscar, write_poscar

HISTORY_JSONL = "history.jsonl"
SNAPSHOT_DIR = "history"


def append_history(
    work_dir: Path,
    iteration: int,
    image_dirs: Sequence[Path],
    energies: Sequence[float],
    neb_forces: Sequence[np.ndarray],
    ci_index: int,
    ci_active: bool,
    max_ci: float,
    max_path: Optional[float],
    rms_force: float,
    opt_states: Sequence,
) -> None:
    per_image = (
        [None]
        + [
            float(np.linalg.norm(np.asarray(f, dtype=float), axis=1).max())
            for f in neb_forces
        ]
        + [None]
    )
    record = dict(
        iteration=iteration,
        time=datetime.now().isoformat(timespec="seconds"),
        images=[Path(d).name for d in image_dirs],
        energies_eV=list(energies),
        max_force_per_image=per_image,
        ci_image=Path(image_dirs[ci_index]).name,
        ci_active=bool(ci_active),
        max_force_ci=max_ci,
        max_force_path=max_path,
        rms_force=rms_force,
        optimizer_dt=[float(getattr(s, "dt", float("nan"))) for s in opt_states],
        optimizer_alpha=[float(getattr(s, "alpha", float("nan"))) for s in opt_states],
    )
    with open(Path(work_dir) / HISTORY_JSONL, "a") as fh:
        fh.write(json.dumps(record) + "\n")


def write_snapshot(
    work_dir: Path, iteration: int, image_dirs: Sequence[Path], images: Sequence[Poscar]
) -> None:
    target = Path(work_dir) / SNAPSHOT_DIR / f"iter_{iteration:04d}"
    for idir, img in zip(image_dirs, images):
        write_poscar(str(target / f"{Path(idir).name}.vasp"), img)
