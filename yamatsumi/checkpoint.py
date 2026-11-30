"""
Optimizer checkpoint: <work-dir>/optimizer_state.json (ADR 0012).

Saved every iteration, right after the new image POSCARs are written and
before VASP runs on them, so that --resume continues the optimizer instead
of restarting it. The checkpoint carries a SHA-256 fingerprint of the
intermediate image POSCARs it belongs to. A run killed between writing the
POSCARs and writing the checkpoint leaves a fingerprint that does not match
the files on disk, and the checkpoint is then discarded with a warning
rather than applied to the wrong geometry.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import List, Optional

import numpy as np

from .run_manifest import write_json_atomic

logger = logging.getLogger(__name__)

CHECKPOINT_NAME = "optimizer_state.json"
CHECKPOINT_FORMAT = 1


def checkpoint_path(work_dir: Path) -> Path:
    return Path(work_dir) / CHECKPOINT_NAME


def digest_texts(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode())
        h.update(b"\0")
    return h.hexdigest()


def digest_files(paths: Sequence[Path]) -> Optional[str]:
    try:
        return digest_texts([Path(p).read_text() for p in paths])
    except OSError:
        return None


def save_checkpoint(
    work_dir: Path,
    iteration: int,
    optimizer: str,
    prev_ci: Optional[int],
    states: list,
    poscar_digest: str,
) -> None:
    data = {
        "format": CHECKPOINT_FORMAT,
        "iteration": iteration,
        "optimizer": optimizer,
        "prev_ci": prev_ci,
        "poscar_sha256": poscar_digest,
        "images": [
            {
                "velocity": np.asarray(st.velocity, dtype=float).tolist(),
                "dt": float(st.dt),
                "alpha": float(st.alpha),
                "n_pos": int(st.n_pos),
            }
            for st in states
        ],
    }
    write_json_atomic(checkpoint_path(work_dir), data)


def discard_checkpoint(work_dir: Path) -> None:
    path = checkpoint_path(work_dir)
    if path.exists():
        path.unlink()


def restore_checkpoint(
    work_dir: Path,
    states: list,
    optimizer: str,
    intermediate_poscars: List[Path],
) -> Optional[dict]:
    """
    Load the saved optimizer state into *states* if it belongs to the image
    POSCARs now on disk. Returns the checkpoint (for its prev_ci) or None
    if there is nothing usable, saying why.
    """
    path = checkpoint_path(work_dir)
    if not path.exists():
        logger.warning(
            f"  No {CHECKPOINT_NAME} in {work_dir} (a run from yamatsumi 1.0.0a4 or "
            "earlier, or killed before its first update): the optimizer starts afresh."
        )
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        logger.warning(f"  {path} is unreadable ({exc}): the optimizer starts afresh.")
        return None
    if data.get("optimizer") != optimizer:
        logger.info(
            f"  The run used --optimizer {data.get('optimizer')} until now and resumes with "
            f"{optimizer}: the saved optimizer state is discarded (docs/adr/0012)."
        )
        return None
    if len(data.get("images", [])) != len(states):
        logger.warning(f"  {path} holds a different number of images: discarded.")
        return None
    on_disk = digest_files(intermediate_poscars)
    if on_disk is None or on_disk != data.get("poscar_sha256"):
        logger.warning(
            f"  {path} does not belong to the image POSCARs on disk (the run was "
            "killed between writing them and writing the checkpoint): the optimizer "
            "starts afresh (docs/adr/0012)."
        )
        return None
    for st, saved in zip(states, data["images"]):
        velocity = np.asarray(saved["velocity"], dtype=float)
        if velocity.shape != st.velocity.shape:
            logger.warning(f"  {path} holds a different number of atoms: discarded.")
            return None
        st.velocity = velocity
        st.dt = float(saved["dt"])
        st.alpha = float(saved["alpha"])
        st.n_pos = int(saved["n_pos"])
    logger.info(
        f"  Optimizer state restored from iteration {data['iteration']} (docs/adr/0012)."
    )
    return data
