"""
Tests for examples/si7_vacancy_vasp/run_validation.py that need no VASP.

Criterion A2 must judge only the OUTCARs of the run being evaluated: archived
earlier attempts or diagnostic runs kept under the same work directory must
not decide it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = (
    Path(__file__).parent.parent / "examples" / "si7_vacancy_vasp" / "run_validation.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("si7_run_validation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a2_ignores_outcars_outside_the_current_run(tmp_path):
    script = _load_script()
    for rel in (
        "relax_init",
        "neb/00",
        "neb/03/phonon",
        "attempt2_metastable_endpoints/neb/03",
        "diag/c3v",
    ):
        d = tmp_path / rel
        d.mkdir(parents=True)
        (d / "OUTCAR").write_text("")
    found = sorted(
        str(p.relative_to(tmp_path)) for p in script.current_run_outcars(tmp_path)
    )
    assert found == ["neb/00/OUTCAR", "neb/03/phonon/OUTCAR", "relax_init/OUTCAR"]


def _old_script_perturbation(positions_list, lattice, max_ang, seed):
    """
    The perturbation the Si7 script itself carried until yamatsumi 1.0.0b1
    (used for attempt 4, 2026-09-30), kept here as the reference.
    """
    import numpy as np

    from yamatsumi.geometry import cartesian_to_direct, direct_to_cartesian

    rng = np.random.default_rng(seed)
    out = []
    for pos in positions_list:
        d = rng.normal(size=pos.shape)
        d *= (rng.uniform(0.0, 1.0, size=len(d)) / np.linalg.norm(d, axis=1))[:, None]
        d -= d.mean(axis=0)
        d *= max_ang / np.linalg.norm(d, axis=1).max()
        out.append(cartesian_to_direct(direct_to_cartesian(pos, lattice) + d, lattice))
    return out


def test_package_perturbation_reproduces_the_scripts_attempt_4_displacements():
    """
    The script now passes --perturb-images / --seed to yamatsumi; for an
    all-free cell the package must draw the same numbers in the same order,
    so that a rerun with seed 20260929 starts from the attempt-4 images.
    """
    import numpy as np

    from yamatsumi.interpolate import perturb_images
    from yamatsumi.poscar import Poscar

    script = _load_script()
    lattice = np.eye(3) * 5.431
    images = []
    for i in range(script.NUM_IMAGES + 2):
        pos = np.array([[0.25, 0.25, 0.25], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
        pos[0] += 0.1 * i
        images.append(Poscar("t", 1.0, lattice, ["Si"], [3], "Direct", pos))
    new = perturb_images(images, 0.05, seed=20260929)
    old = _old_script_perturbation([p.positions for p in images[1:-1]], lattice, 0.05, 20260929)
    for a, b in zip(new[1:-1], old):
        assert np.array_equal(a.positions, b)
    assert np.array_equal(new[0].positions, images[0].positions)
    assert np.array_equal(new[-1].positions, images[-1].positions)


def test_script_no_longer_carries_its_own_perturbation():
    script = _load_script()
    assert not hasattr(script, "perturb_images")
    assert "--perturb-images" in SCRIPT.read_text()
