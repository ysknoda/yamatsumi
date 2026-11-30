"""Phonon check: Cartesian-Hessian alignment (ADR 0014), partial Hessian (ADR 0017), settings."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from yamatsumi.errors import NEBError
from yamatsumi.phonon import (
    PhononSettings,
    hessian_frequencies_mev,
    parse_atom_list,
    select_phonon_atoms,
    verify_transition_state,
)
from yamatsumi.poscar import Poscar, write_poscar

MASSES = {"H": 1.0, "Cu": 63.55}


def _two_atom_poscar(sd=None):
    return Poscar(
        comment="t",
        scale=1.0,
        lattice=np.eye(3) * 10.0,
        species=["H", "Cu"],
        counts=[1, 1],
        coord_type="Direct",
        positions=np.array([[0.40, 0.5, 0.5], [0.60, 0.5, 0.5]]),
        selective_dynamics=sd,
    )


def _synthetic_hessian():
    """A 6x6 Cartesian Hessian (eV/Ang^2) with one negative mode coupling H and Cu."""
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    lam = np.array([-2.0, 1.0, 3.0, 4.0, 6.0, 8.0])
    return (q * lam) @ q.T


def _outcar_text(hessian, masses_per_dof, labels):
    """An OUTCAR with POMASS, the Hessian block (as -H) and a frequency list."""
    freqs = hessian_frequencies_mev(hessian, masses_per_dof)
    lines = [
        "   POMASS =   1.00 63.55\n",
        " SECOND DERIVATIVES (NOT SYMMETRIZED)\n",
        " ------------------------------------\n",
        "      " + "".join(f"{lb:>12}" for lb in labels) + "\n",
    ]
    for lb, row in zip(labels, -hessian):
        lines.append(f"  {lb:<4}" + "".join(f"{x:12.6f}" for x in row) + "\n")
    lines += [
        "\n",
        " Eigenvectors and eigenvalues of the dynamical matrix\n",
        " ----------------------------------------------------\n",
        "\n",
    ]
    for k, f in enumerate(freqs, start=1):
        tag = "f/i" if f < 0 else "f  "
        lines.append(
            f"  {k:2d} {tag}=    1.000000 THz    6.283185 2PiTHz   33.356410 cm-1   {abs(f):12.6f} meV\n"
        )
        lines.append(
            "             X         Y         Z           dx          dy          dz\n"
        )
        lines.append(
            "      4.000000  5.000000  5.000000     0.000000    0.000000    0.000000\n"
        )
        lines.append(
            "      6.000000  5.000000  5.000000     0.000000    0.000000    0.000000\n"
        )
        lines.append("\n")
    return "".join(lines)


def _run(tmp_path, outcar_text, poscar, tangent=None, **kw):
    copy_dir = tmp_path / "CopyDir"
    copy_dir.mkdir(exist_ok=True)
    (copy_dir / "INCAR").write_text("ENCUT = 400\n")
    image_dir = tmp_path / "03"
    image_dir.mkdir(exist_ok=True)

    def fake_run_vasp(phonon_dir, *a, **k):
        (Path(phonon_dir) / "OUTCAR").write_text(outcar_text)
        return True

    with patch("yamatsumi.phonon.run_vasp", side_effect=fake_run_vasp) as rv:
        result = verify_transition_state(
            poscar, image_dir, "fake", copy_dir, tangent=tangent, **kw
        )
    return result, rv


def test_alignment_is_one_along_the_cartesian_unstable_mode_for_unequal_masses(
    tmp_path,
):
    hess = _synthetic_hessian()
    m = np.array([1.0] * 3 + [63.55] * 3)
    labels = ["1X", "1Y", "1Z", "2X", "2Y", "2Z"]
    lam, vec = np.linalg.eigh(hess)
    tangent = vec[:, 0]  # the NEB path is tangent to the Cartesian unstable mode
    result, _ = _run(
        tmp_path, _outcar_text(hess, m, labels), _two_atom_poscar(), tangent=tangent
    )
    assert result["n_imaginary"] == 1
    assert result["hessian_negative_modes"] == 1
    assert result["alignment_source"] == "hessian"
    assert result["eigenvector_tangent_alignment"] == pytest.approx(1.0, abs=1e-6)

    # The mass-weighted (dynamical-matrix) eigenvector points elsewhere: the
    # quantity 1.0.0a4 used would not have been 1 here.
    inv = 1.0 / np.sqrt(m)
    _, dvec = np.linalg.eigh(hess * inv[:, None] * inv[None, :])
    assert abs(np.dot(dvec[:, 0], tangent)) < 0.99


def test_hessian_rows_are_mapped_by_poscar_atom_number(tmp_path):
    """Atom 2 free only: rows labelled 2X..2Z must land on 3N indices 3..5."""
    sd = np.array([[False] * 3, [True] * 3])
    h3 = np.array([[-1.0, 0.2, 0.0], [0.2, 2.0, 0.1], [0.0, 0.1, 3.0]])
    labels = ["2X", "2Y", "2Z"]
    tangent = np.zeros(6)
    tangent[3:] = np.linalg.eigh(h3)[1][:, 0]
    result, _ = _run(
        tmp_path,
        _outcar_text(h3, [63.55] * 3, labels),
        _two_atom_poscar(sd),
        tangent=tangent,
    )
    assert result["eigenvector_tangent_alignment"] == pytest.approx(1.0, abs=1e-6)
    assert result["verdict"] == "verified"  # every NEB-free atom was displaced


def test_count_mismatch_between_block_and_list_withholds_alignment(tmp_path, caplog):
    hess = _synthetic_hessian()
    labels = ["1X", "1Y", "1Z", "2X", "2Y", "2Z"]
    text = _outcar_text(hess, np.array([1.0] * 3 + [63.55] * 3), labels)
    text = text.replace("f/i=", "f  =")  # VASP's list now has no imaginary mode
    text = text.replace("  2 f  =", "  2 f/i=").replace("  3 f  =", "  3 f/i=")
    result, _ = _run(tmp_path, text, _two_atom_poscar(), tangent=np.ones(6))
    assert result["hessian_check"] == "mismatch"
    assert result["eigenvector_tangent_alignment"] is None


def test_partial_hessian_is_consistent_partial_not_verified(tmp_path):
    poscar = _two_atom_poscar()
    h3 = np.array([[-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    result, _ = _run(
        tmp_path,
        _outcar_text(h3, [1.0] * 3, ["1X", "1Y", "1Z"]),
        poscar,
        displaced_atoms={0},
    )
    assert result["is_transition_state"] is True
    assert result["verdict"] == "consistent_partial"
    assert (result["displaced_atoms"], result["free_atoms"]) == (1, 2)
    staged = (tmp_path / "03" / "phonon" / "POSCAR").read_text()
    assert "Selective dynamics" in staged
    assert staged.rstrip().splitlines()[-1].split()[-3:] == ["F", "F", "F"]


def test_phonon_settings_and_timeout_and_mpi_env_reach_the_run(tmp_path):
    h3 = np.diag([-1.0, 2.0, 3.0])
    sd = np.array([[True] * 3, [False] * 3])
    result, rv = _run(
        tmp_path,
        _outcar_text(h3, [1.0] * 3, ["1X", "1Y", "1Z"]),
        _two_atom_poscar(sd),
        vasp_timeout=7200.0,
        sanitize_mpi_env=True,
        settings=PhononSettings(potim=0.01, nfree=4, ediff=1e-7),
    )
    incar = (tmp_path / "03" / "phonon" / "INCAR").read_text()
    assert (
        "POTIM  = 0.01\n" in incar
        and "NFREE  = 4\n" in incar
        and "EDIFF  = 1E-7\n" in incar
    )
    assert rv.call_args.kwargs["timeout"] == 7200.0
    assert rv.call_args.kwargs["sanitize_mpi_env"] is True


@pytest.mark.parametrize(
    "isym,copied", [("0", True), ("-1", True), ("2", False), (None, False)]
)
def test_wavecar_is_reused_only_without_symmetry(tmp_path, isym, copied):
    copy_dir = tmp_path / "CopyDir"
    copy_dir.mkdir()
    (copy_dir / "INCAR").write_text(
        "ENCUT = 400\n" + (f"ISYM = {isym}\n" if isym else "")
    )
    image_dir = tmp_path / "03"
    image_dir.mkdir()
    (image_dir / "WAVECAR").write_bytes(b"wave")
    with (
        patch("yamatsumi.phonon.run_vasp", return_value=True),
        patch("yamatsumi.phonon.parse_frequencies_from_outcar", return_value=[1.0]),
    ):
        verify_transition_state(_two_atom_poscar(), image_dir, "fake", copy_dir)
    assert (image_dir / "phonon" / "WAVECAR").exists() is copied


def test_finished_phonon_run_is_reanalysed_without_vasp(tmp_path):
    h3 = np.diag([-1.0, 2.0, 3.0])
    sd = np.array([[True] * 3, [False] * 3])
    poscar = _two_atom_poscar(sd)
    text = _outcar_text(h3, [1.0] * 3, ["1X", "1Y", "1Z"])
    first, rv1 = _run(tmp_path, text, poscar)
    assert rv1.call_count == 1
    again, rv2 = _run(tmp_path, text, poscar, reuse_finished=True)
    assert rv2.call_count == 0
    assert again["n_imaginary"] == first["n_imaginary"] == 1
    # A different geometry is not reused.
    moved = poscar.with_positions(poscar.positions + 0.001)
    _, rv3 = _run(tmp_path, text, moved, reuse_finished=True)
    assert rv3.call_count == 1


def test_parse_atom_list():
    assert parse_atom_list("12,15-18") == [11, 14, 15, 16, 17]
    with pytest.raises(NEBError):
        parse_atom_list("0")
    with pytest.raises(NEBError):
        parse_atom_list("3-1")


def test_select_phonon_atoms_rejects_fixed_atoms_and_adds_neighbours_by_radius():
    sd = np.array([[True] * 3, [True] * 3, [False] * 3])
    p = Poscar(
        comment="t",
        scale=1.0,
        lattice=np.eye(3) * 10.0,
        species=["H"],
        counts=[3],
        coord_type="Direct",
        positions=np.array([[0.0, 0, 0], [0.95, 0, 0], [0.1, 0, 0]]),
        selective_dynamics=sd,
    )
    with pytest.raises(NEBError, match="fixed"):
        select_phonon_atoms(p, "3", None)
    # Atom 2 is 0.5 Ang from atom 1 across the cell boundary; atom 3 is fixed.
    assert select_phonon_atoms(p, "1", 0.6) == {0, 1}
    assert select_phonon_atoms(p, "1", 0.4) == {0}
    with pytest.raises(NEBError, match="needs --phonon-atoms"):
        select_phonon_atoms(p, None, 1.0)


def test_write_poscar_round_trip_keeps_partial_mask(tmp_path):
    p = _two_atom_poscar(np.array([[True, True, False], [False] * 3]))
    write_poscar(str(tmp_path / "P"), p)
    assert "T  T  F" in (tmp_path / "P").read_text()


# ---------------------------------------------------------------------------
# Real mixed-element output (ADR 0014 fact check, VASP 6.6.1, 2026-11-30):
# H2/Cu(111) climbing image, H and the upper two Cu layers free (30 dof),
# free Cu atoms interleaved with fixed ones in POSCAR order.
# ---------------------------------------------------------------------------

_X = Path(__file__).parent / "fixtures" / "real_vasp_excerpts"


def _real_mixed(tmp_path, tangent_kind):
    from yamatsumi.outcar import parse_eigenvectors_from_outcar, parse_second_derivatives
    from yamatsumi.poscar import read_poscar

    outcar_text = (
        (_X / "h2cu111_mixed_partial_ibrion5_vasp661_pomass.OUTCAR").read_text()
        + (_X / "h2cu111_mixed_partial_ibrion5_vasp661_hessian.OUTCAR").read_text()
    )
    poscar = read_poscar(str(_X / "h2cu111_mixed_partial_phonon.POSCAR"))
    hess_file = tmp_path / "H"
    hess_file.write_text(outcar_text)
    labels, block = parse_second_derivatives(hess_file)
    dofs = [3 * (a - 1) + c for a, c in labels]
    tangent = np.zeros(3 * poscar.n_atoms)
    if tangent_kind == "cartesian":
        lam, vec = np.linalg.eigh(-(block + block.T) / 2.0)
        tangent[dofs] = vec[:, np.argmin(lam)]
    else:  # VASP's printed (mass-weighted) eigenvector, as 1.0.0a4 used it
        modes = parse_eigenvectors_from_outcar(hess_file, poscar.n_atoms)
        tangent = next(v for f, v in modes if f < -1.0).ravel()
    result, _ = _run(tmp_path, outcar_text, poscar, tangent=tangent)
    return result, labels


def test_real_mixed_hessian_labels_are_poscar_atom_numbers(tmp_path):
    result, labels = _real_mixed(tmp_path, "cartesian")
    assert sorted({a for a, _ in labels}) == [1, 2, 5, 6, 9, 10, 13, 14, 17, 18]
    assert result["hessian_check"] == "ok"
    assert result["n_imaginary"] == result["hessian_negative_modes"] == 1
    assert result["verdict"] == "verified"  # every atom the NEB moves was displaced


def test_real_mixed_alignment_uses_the_cartesian_mode(tmp_path):
    cart, _ = _real_mixed(tmp_path, "cartesian")
    assert cart["eigenvector_tangent_alignment"] == pytest.approx(1.0, abs=1e-9)
    assert cart["alignment_source"] == "hessian"
    (tmp_path / "03").rename(tmp_path / "03_first")
    printed, _ = _real_mixed(tmp_path, "printed")
    # The mass-weighted eigenvector differs from the Cartesian unstable mode
    # by an overlap of 0.981 on this system: 1.0.0a4 could not report 1.
    assert printed["eigenvector_tangent_alignment"] == pytest.approx(0.9814, abs=1e-3)
