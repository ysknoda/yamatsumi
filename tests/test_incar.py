"""Tests for the shared INCAR reader/editor (ADR 0013)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from yamatsumi.incar import (
    check_incar_tags_unique,
    duplicate_tags,
    edit_incar,
    get_tag,
)

from yamatsumi.errors import NEBError


def test_get_tag_reads_semicolon_separated_assignments():
    lines = ["ISMEAR = 0 ; SIGMA = 0.05 ! smearing\n", "nsw=0\n"]
    assert get_tag(lines, "SIGMA") == "0.05"
    assert get_tag(lines, "NSW") == "0"
    assert get_tag(lines, "IBRION") is None


def test_get_tag_ignores_text_after_hash_or_bang():
    lines = ["ENCUT = 400 # NSW = 5\n", "PREC = Accurate ! IBRION = 2\n"]
    assert get_tag(lines, "NSW") is None
    assert get_tag(lines, "IBRION") is None
    assert get_tag(lines, "ENCUT") == "400"


def test_duplicate_tags_are_found_across_lines_and_fragments():
    lines = ["NSW = 100\n", "ENCUT = 400 ; nsw = 0\n", "ISMEAR = 0\n"]
    assert duplicate_tags(lines) == {"NSW": [1, 2]}


def test_no_duplicates_in_an_ordinary_incar():
    assert duplicate_tags(["ENCUT = 400\n", "ISMEAR = 0 ; SIGMA = 0.05\n"]) == {}


def test_check_incar_tags_unique_names_tag_and_lines(tmp_path):
    (tmp_path / "INCAR").write_text("NSW = 100\nENCUT = 400\nNSW = 0\n")
    with pytest.raises(NEBError, match=r"NSW.*lines 1 and 3"):
        check_incar_tags_unique(tmp_path)


def test_check_incar_tags_unique_passes_without_incar(tmp_path):
    check_incar_tags_unique(tmp_path)  # a missing INCAR is reported elsewhere


def test_edit_keeps_the_neighbours_of_a_removed_tag():
    """Regression: the 1.0.0a4 filter dropped ENCUT with EDIFF on a ';' line."""
    out = edit_incar(["EDIFF = 1E-6 ; ENCUT = 400\n"], remove={"EDIFF"}, append=[])
    assert len(out) == 1
    assert "ENCUT = 400" in out[0]
    assert "EDIFF" not in out[0]


def test_edit_removes_a_tag_that_is_not_first_on_its_line():
    """Regression: 'ISMEAR = 0 ; SIGMA = 0.02 ; NSW = 0' kept NSW = 0."""
    out = edit_incar(
        ["ISMEAR = 0 ; SIGMA = 0.02 ; NSW = 0\n"], remove={"NSW"}, append=["NSW = 1\n"]
    )
    text = "".join(out)
    assert get_tag(out, "NSW") == "1"
    assert duplicate_tags(out) == {}
    assert "SIGMA = 0.02" in text


def test_edit_matches_whole_tag_names_only():
    """EDIFF must not remove EDIFFG (the old filter matched line prefixes)."""
    out = edit_incar(
        ["EDIFFG = -0.01\n", "EDIFF = 1E-6\n"], remove={"EDIFF"}, append=[]
    )
    assert get_tag(out, "EDIFFG") == "-0.01"
    assert get_tag(out, "EDIFF") is None


def test_edit_drops_a_fully_removed_line_with_its_comment_and_keeps_other_lines():
    lines = ["IBRION = 2 ! relax\n", "# a comment line\n", "\n", "PREC = Accurate\n"]
    out = edit_incar(lines, remove={"IBRION"}, append=["IBRION = 5\n"])
    assert out == ["# a comment line\n", "\n", "PREC = Accurate\n", "IBRION = 5\n"]


def test_edit_keeps_the_comment_of_a_partly_kept_line():
    out = edit_incar(
        ["ISMEAR = 1 ; NSW = 0 ! Methfessel-Paxton\n"], remove={"NSW"}, append=[]
    )
    assert out == ["ISMEAR = 1 ! Methfessel-Paxton\n"]


def test_phonon_incar_keeps_encut_on_a_semicolon_line(tmp_path):
    """End to end through verify_transition_state (ADR 0013)."""
    from yamatsumi.phonon import verify_transition_state
    from yamatsumi.poscar import Poscar

    copy_dir = tmp_path / "CopyDir"
    copy_dir.mkdir()
    (copy_dir / "INCAR").write_text(
        "EDIFF = 1E-6 ; ENCUT = 400\nISMEAR = 0 ; SIGMA = 0.02 ; NSW = 0\n"
    )
    image_dir = tmp_path / "03"
    image_dir.mkdir()
    poscar = Poscar(
        comment="t",
        scale=1.0,
        lattice=np.eye(3) * 10.0,
        species=["H"],
        counts=[1],
        coord_type="Direct",
        positions=np.array([[0.5, 0.5, 0.5]]),
    )
    with (
        patch("yamatsumi.phonon.run_vasp", return_value=True),
        patch("yamatsumi.phonon.parse_frequencies_from_outcar", return_value=[1.0]),
    ):
        verify_transition_state(poscar, image_dir, "fake_vasp", copy_dir)
    lines = (image_dir / "phonon" / "INCAR").read_text().splitlines(keepends=True)
    assert get_tag(lines, "ENCUT") == "400"
    assert get_tag(lines, "NSW") == "1"
    assert get_tag(lines, "EDIFF") == "1E-8"
    assert duplicate_tags(lines) == {}


def test_phases_refuse_a_duplicated_tag_even_with_allow_vasp_relaxation(tmp_path):
    from yamatsumi.cli import build_parser
    from yamatsumi.phases.init_phase import phase_init

    copy_dir = tmp_path / "CopyDir"
    copy_dir.mkdir()
    (copy_dir / "INCAR").write_text("NSW = 100\nNSW = 0\n")
    args = build_parser().parse_args(
        ["--copy-dir", str(copy_dir), "--work-dir", str(tmp_path / "w"), "--allow-vasp-relaxation"]
    )
    with pytest.raises(NEBError, match="more than once"):
        phase_init(args)
