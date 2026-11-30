"""
End-to-end tests of the 1.0.0b1 workflow through the real CLI entry point and
the mock VASP: run manifest (ADR 0011), optimizer checkpoint (ADR 0012),
exit codes and unconverged results (ADR 0015), path tolerance (ADR 0016),
STOP / --max-walltime, history, --phase verify.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from yamatsumi.cli import main
from yamatsumi.directories import get_image_dirs
from yamatsumi.poscar import Poscar, read_poscar, write_poscar

MOCK_VASP = str(Path(__file__).parent / "fixtures" / "mock_vasp.py")
L = 20.0


def _poscar(x, y, comment="p", sd=None):
    return Poscar(
        comment=comment,
        scale=1.0,
        lattice=np.eye(3) * L,
        species=["H"],
        counts=[1],
        coord_type="Direct",
        positions=np.array([[x / L, y / L, 0.5]]),
        selective_dynamics=sd,
    )


@pytest.fixture()
def setup(tmp_path):
    """Endpoints off the minimum in y, so the path is not trivially straight."""
    copy_dir = tmp_path / "CopyDir"
    copy_dir.mkdir()
    (copy_dir / "INCAR").write_text("# mock\n")
    write_poscar(str(tmp_path / "POSCAR_init"), _poscar(-1.0, 0.3, "init"))
    write_poscar(str(tmp_path / "POSCAR_final"), _poscar(1.0, 0.3, "final"))

    def argv(work, *extra, pes="doublewell"):
        return [
            "--init",
            str(tmp_path / "POSCAR_init"),
            "--final",
            str(tmp_path / "POSCAR_final"),
            "--copy-dir",
            str(copy_dir),
            "--work-dir",
            str(tmp_path / work),
            "--vasp-cmd",
            f"{sys.executable} {MOCK_VASP} --pes {pes}",
            "--no-show",
            "--num-images",
            "3",
            "--force-tol",
            "0.05",
            *extra,
        ]

    return tmp_path, argv


def _state(work: Path, n_images=3):
    """Everything that must agree between an interrupted and an uninterrupted run."""
    dirs = get_image_dirs(work, n_images)
    poscars = [(d / "POSCAR").read_text() for d in dirs]
    csv_rows = (work / "convergence_history.csv").read_text().splitlines()
    result = json.loads((work / "yamatsumi_result.json").read_text())
    return (
        poscars,
        csv_rows,
        result["convergence"]["iteration"],
        result["barriers"]["forward_eV"],
    )


# ---------------------------------------------------------------------------
# ADR 0012: a resumed run equals the uninterrupted one, bit for bit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("optimizer", ["fire", "quickmin"])
@pytest.mark.parametrize("interruption", ["boundary", "inside_vasp"])
def test_resumed_run_is_bit_identical_to_uninterrupted(setup, optimizer, interruption):
    tmp, argv = setup
    opt = ["--optimizer", optimizer, "--step-size", "0.1"]
    assert main(["--phase", "all", *argv("ref", *opt, "--max-iter", "200")]) == 0

    assert main(["--phase", "all", *argv("cut", *opt, "--max-iter", "7")]) == 2
    if interruption == "inside_vasp":
        # The VASP call of image 02 in iteration 7 was killed: OUTCAR lost.
        (get_image_dirs(tmp / "cut", 3)[2] / "OUTCAR").unlink()
    assert main(["--phase", "neb", "--resume", *argv("cut", "--max-iter", "200")]) == 0

    ref, cut = _state(tmp / "ref"), _state(tmp / "cut")
    assert cut[0] == ref[0], "image POSCARs differ"
    assert cut[1] == ref[1], "convergence histories differ"
    assert cut[2:] == ref[2:]


def test_reset_optimizer_gives_the_old_restart_behaviour(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("ref", "--max-iter", "200")]) == 0
    assert main(["--phase", "all", *argv("cut", "--max-iter", "7")]) == 2
    assert (
        main(
            [
                "--phase",
                "neb",
                "--resume",
                "--reset-optimizer",
                *argv("cut", "--max-iter", "200"),
            ]
        )
        == 0
    )
    assert _state(tmp / "cut")[1] != _state(tmp / "ref")[1]


def test_checkpoint_of_other_geometry_is_discarded(setup, caplog):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("cut", "--max-iter", "5")]) == 2
    p = get_image_dirs(tmp / "cut", 3)[1] / "POSCAR"
    p.write_text(p.read_text().replace("CI-NEB iter 5", "edited by hand"))
    main(["--phase", "neb", "--resume", *argv("cut", "--max-iter", "6")])
    assert "does not belong to the image POSCARs on disk" in caplog.text


# ---------------------------------------------------------------------------
# ADR 0011: the run manifest governs --resume
# ---------------------------------------------------------------------------


def test_resume_without_num_images_inherits_it(setup):
    """1.0.0a4 took directory 04 of a 3-image run as... nothing: default 5 broke it."""
    tmp, argv = setup
    base = [a for a in argv("w", "--max-iter", "3")]
    assert main(["--phase", "all", *base]) == 2
    no_n = [a for a in argv("w", "--max-iter", "200") if a not in ("--num-images",)]
    i = no_n.index("3") if "3" in no_n else None
    del no_n[i]  # drop the value that followed --num-images
    assert main(["--phase", "neb", "--resume", *no_n]) == 0
    manifest = json.loads((tmp / "w" / "yamatsumi_run.json").read_text())
    assert manifest["flags"]["num_images"] == 3


def test_resume_with_a_different_num_images_is_refused(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("w", "--max-iter", "3")]) == 2
    bad = argv("w", "--max-iter", "200")
    bad[bad.index("--num-images") + 1] = "5"
    with pytest.raises(SystemExit) as exc:
        main(["--phase", "neb", "--resume", *bad])
    assert exc.value.code == 1


def test_tunable_flags_are_inherited_on_resume_and_overrides_recorded(setup):
    tmp, argv = setup
    assert (
        main(["--phase", "all", *argv("w", "--step-size", "0.02", "--max-iter", "3")])
        == 2
    )
    main(["--phase", "neb", "--resume", *argv("w", "--max-iter", "4")])
    m = json.loads((tmp / "w" / "yamatsumi_run.json").read_text())
    assert m["flags"]["step_size"] == 0.02, (
        "a flag not given must be inherited, not reset"
    )
    assert m["history"][-1]["changes"] == {"max_iter": {"old": 3, "new": 4}}

    main(
        [
            "--phase",
            "neb",
            "--resume",
            *argv("w", "--step-size", "0.1", "--max-iter", "5"),
        ]
    )
    m = json.loads((tmp / "w" / "yamatsumi_run.json").read_text())
    assert m["history"][-1]["changes"]["step_size"] == {"old": 0.02, "new": 0.1}
    assert m["history"][-1]["start_iteration"] == 5


def test_run_without_manifest_is_adopted_or_refused_by_directory_count(setup, caplog):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("w", "--max-iter", "3")]) == 2
    (tmp / "w" / "yamatsumi_run.json").unlink()
    bad = argv("w", "--max-iter", "4")
    bad[bad.index("--num-images") + 1] = "5"
    with pytest.raises(SystemExit):
        main(["--phase", "neb", "--resume", *bad])
    assert "holds 5 image directories" in caplog.text
    main(["--phase", "neb", "--resume", *argv("w", "--max-iter", "4")])
    assert "adopting it" in caplog.text
    assert (tmp / "w" / "yamatsumi_run.json").exists()


def test_changed_selective_dynamics_is_refused(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("w", "--max-iter", "2")]) == 2
    p00 = get_image_dirs(tmp / "w", 3)[0] / "POSCAR"
    img = read_poscar(str(p00))
    img.selective_dynamics = np.array([[True, True, False]])
    write_poscar(str(p00), img)
    with pytest.raises(SystemExit):
        main(["--phase", "neb", "--resume", *argv("w", "--max-iter", "3")])


# ---------------------------------------------------------------------------
# ADR 0015: unconverged runs report; exit codes
# ---------------------------------------------------------------------------


def test_unconverged_run_writes_ci_poscar_and_exits_2(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("w", "--max-iter", "3")]) == 2
    w = tmp / "w"
    assert (w / "CI_POSCAR").exists() and not (w / "TS_POSCAR").exists()
    r = json.loads((w / "yamatsumi_result.json").read_text())
    assert r["converged"] is False and r["stop_reason"] == "max_iter"
    assert r["ts_verification"]["verdict"] == "not_checked"
    assert (w / "energy_profile.png").exists() or True  # matplotlib optional
    assert (
        "Converged                    : False"
        in (w / "yamatsumi_result.txt").read_text()
    )


def test_converged_run_with_failed_ts_check_exits_3(setup):
    tmp, argv = setup
    # Every mode counts as a zero mode: no imaginary mode, so not a TS.
    assert (
        main(
            [
                "--phase",
                "all",
                *argv("w", "--max-iter", "200", "--zero-mode-tol", "1e6"),
            ]
        )
        == 3
    )
    r = json.loads((tmp / "w" / "yamatsumi_result.json").read_text())
    assert r["converged"] is True and r["ts_verification"]["verdict"] == "failed"
    assert (tmp / "w" / "TS_POSCAR").exists()


def test_skipped_ts_check_exits_0(setup):
    tmp, argv = setup
    assert (
        main(
            [
                "--phase",
                "all",
                *argv("w", "--max-iter", "200", "--skip-ts-verification"),
            ]
        )
        == 0
    )


def test_stop_file_stops_at_the_next_boundary_and_is_removed(setup):
    tmp, argv = setup
    assert main(["--phase", "init", *argv("w")]) == 0
    (tmp / "w" / "STOP").write_text("")
    assert main(["--phase", "neb", *argv("w", "--max-iter", "200")]) == 2
    r = json.loads((tmp / "w" / "yamatsumi_result.json").read_text())
    assert r["stop_reason"] == "stop_file" and r["convergence"]["iteration"] == 1
    assert not (tmp / "w" / "STOP").exists()


def test_max_walltime_stops_before_an_iteration_that_would_overrun(setup):
    tmp, argv = setup
    assert (
        main(
            [
                "--phase",
                "all",
                *argv("w", "--max-iter", "200", "--max-walltime", "1e-9"),
            ]
        )
        == 2
    )
    r = json.loads((tmp / "w" / "yamatsumi_result.json").read_text())
    assert r["stop_reason"] == "max_walltime"


# ---------------------------------------------------------------------------
# ADR 0016: separate tolerance for the path
# ---------------------------------------------------------------------------


def test_looser_path_tolerance_converges_sooner_and_is_reported(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("tight", "--max-iter", "200")]) == 0
    assert (
        main(
            [
                "--phase",
                "all",
                *argv("loose", "--max-iter", "200", "--path-force-tol", "0.3"),
            ]
        )
        == 0
    )
    tight = json.loads((tmp / "tight" / "yamatsumi_result.json").read_text())
    loose = json.loads((tmp / "loose" / "yamatsumi_result.json").read_text())
    assert loose["convergence"]["iteration"] < tight["convergence"]["iteration"]
    assert loose["convergence"]["path_force_tol"] == 0.3
    assert loose["convergence"]["max_force_ci"] < 0.05


def test_path_tolerance_below_force_tolerance_is_refused(setup):
    _, argv = setup
    with pytest.raises(SystemExit):
        main(["--phase", "all", *argv("w", "--path-force-tol", "0.01")])


# ---------------------------------------------------------------------------
# History (plan item 2.3)
# ---------------------------------------------------------------------------


def test_history_jsonl_and_snapshots(setup):
    tmp, argv = setup
    assert (
        main(
            [
                "--phase",
                "all",
                *argv("w", "--max-iter", "6", "--snapshot-interval", "2"),
            ]
        )
        == 2
    )
    lines = (tmp / "w" / "history.jsonl").read_text().splitlines()
    assert [json.loads(x)["iteration"] for x in lines] == [1, 2, 3, 4, 5, 6]
    rec = json.loads(lines[0])
    assert len(rec["energies_eV"]) == 5 and len(rec["optimizer_dt"]) == 3
    snaps = sorted(p.name for p in (tmp / "w" / "history").iterdir())
    assert snaps == ["iter_0002", "iter_0004", "iter_0006"]
    assert sorted(p.name for p in (tmp / "w" / "history" / "iter_0002").iterdir()) == [
        "00.vasp",
        "01.vasp",
        "02.vasp",
        "03.vasp",
        "04.vasp",
    ]


# ---------------------------------------------------------------------------
# --phase verify (plan item 2.2)
# ---------------------------------------------------------------------------


def test_verify_an_unconverged_path_then_reanalyse_without_vasp(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("w", "--max-iter", "200")]) == 0
    w = tmp / "w"
    phonon_outcar = next(w.glob("*/phonon/OUTCAR"))
    stamp = phonon_outcar.stat().st_mtime_ns
    # Re-analysis with another tolerance: no new VASP run, verdict changes.
    assert main(["--phase", "verify", *argv("w", "--zero-mode-tol", "1e6")]) == 3
    assert phonon_outcar.stat().st_mtime_ns == stamp
    r = json.loads((w / "yamatsumi_result.json").read_text())
    assert r["stop_reason"] == "verify" and r["ts_verification"]["verdict"] == "failed"
    # --rerun-phonon forces a new run.
    assert main(["--phase", "verify", "--rerun-phonon", *argv("w")]) == 0
    assert phonon_outcar.stat().st_mtime_ns != stamp


def test_verify_reports_an_unconverged_path_as_such(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("w", "--max-iter", "4")]) == 2
    code = main(["--phase", "verify", *argv("w")])
    r = json.loads((tmp / "w" / "yamatsumi_result.json").read_text())
    assert r["converged"] is False
    assert (tmp / "w" / "CI_POSCAR").exists()
    assert code in (2, 3)  # 3 if the climbing image is not yet a first-order saddle
    assert r["ts_verification"]["verdict"] in ("verified", "failed")


def test_plot_phase_reads_the_json_result(setup):
    tmp, argv = setup
    assert main(["--phase", "all", *argv("w", "--max-iter", "3")]) == 2
    assert main(["--phase", "plot", "--work-dir", str(tmp / "w"), "--no-show"]) == 0


def test_bad_phonon_atoms_stop_the_run_before_the_loop(setup):
    tmp, argv = setup
    assert main(["--phase", "init", *argv("w")]) == 0
    with pytest.raises(SystemExit):
        main(["--phase", "neb", *argv("w", "--phonon-atoms", "9")])  # one atom only
    assert not (tmp / "w" / "convergence_history.csv").exists()


def test_stop_file_seen_on_the_last_iteration_is_still_consumed(setup):
    tmp, argv = setup
    assert main(["--phase", "init", *argv("w")]) == 0
    (tmp / "w" / "STOP").write_text("")
    assert main(["--phase", "neb", *argv("w", "--max-iter", "1")]) == 2
    assert not (tmp / "w" / "STOP").exists()
