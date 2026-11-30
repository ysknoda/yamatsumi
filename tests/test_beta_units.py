"""Unit tests: profile and neb.dat (ADR 0018), perturbation (ADR 0019), warnings, validation."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

from yamatsumi.cli import build_parser
from yamatsumi.errors import NEBError
from yamatsumi.interpolate import perturb_images
from yamatsumi.phases.common import (
    entropy_warnings,
    intermediate_minimum_warnings,
    is_converged,
    residuals,
)
from yamatsumi.poscar import Poscar
from yamatsumi.profile import (
    forces_along_path,
    hermite_curve,
    path_coordinates,
    write_neb_dat,
)
from yamatsumi.validation import validate_args


def _img(xs, sd=None, lat=10.0):
    pos = np.array([[x / lat, 0.5, 0.5] for x in xs])
    return Poscar(
        comment="t",
        scale=1.0,
        lattice=np.eye(3) * lat,
        species=["H"],
        counts=[len(xs)],
        coord_type="Direct",
        positions=pos,
        selective_dynamics=sd,
    )


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


def test_path_coordinates_are_cumulative_3n_distances():
    images = [_img([0.0, 5.0]), _img([0.3, 5.4]), _img([0.6, 5.4])]
    s = path_coordinates(images)
    assert s == pytest.approx([0.0, 0.5, 0.8])  # sqrt(0.3^2+0.4^2) = 0.5, then 0.3


def test_hermite_curve_passes_through_nodes_with_the_given_slopes():
    s = [0.0, 0.7, 1.5, 2.0]
    e = [0.0, 0.4, 0.9, 0.1]
    slope = [0.3, 1.1, -0.2, -2.0]
    xs, ys = hermite_curve(s, e, slope, points_per_segment=4001)
    for si, ei, mi in zip(s, e, slope):
        k = int(np.argmin(np.abs(xs - si)))
        assert xs[k] == pytest.approx(si, abs=1e-12)
        assert ys[k] == pytest.approx(ei, abs=1e-12)
    # Finite-difference derivative at each node, one-sided at the ends and
    # inside each segment next to an interior node.
    for i, (si, mi) in enumerate(zip(s, slope)):
        k = int(np.argmin(np.abs(xs - si)))
        if i < len(s) - 1:
            d = (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k])
        else:
            d = (ys[k] - ys[k - 1]) / (xs[k] - xs[k - 1])
        assert d == pytest.approx(mi, abs=2e-3)


def test_hermite_curve_reproduces_a_cubic_exactly():
    f = lambda x: 0.5 * x**3 - x**2 + 0.2 * x
    df = lambda x: 1.5 * x**2 - 2 * x + 0.2
    s = [0.0, 0.4, 1.3, 2.0]
    xs, ys = hermite_curve(s, [f(x) for x in s], [df(x) for x in s])
    assert np.max(np.abs(ys - f(xs))) < 1e-12


def test_force_along_path_sign_follows_the_vtst_convention():
    """F.tau with tau towards higher image index: uphill means negative."""
    images = [_img([0.0]), _img([1.0]), _img([2.0])]
    forces = [
        np.array([[-1.0, 0, 0]]),
        np.array([[-2.0, 0, 0]]),
        np.array([[0.5, 0, 0]]),
    ]
    tangents = [np.array([1.0, 0.0, 0.0])]
    assert forces_along_path(images, forces, tangents) == pytest.approx(
        [-1.0, -2.0, 0.5]
    )


def test_force_along_path_ignores_fixed_components():
    sd = np.array([[False, True, True]])
    images = [_img([0.0], sd), _img([1.0], sd), _img([2.0], sd)]
    forces = [np.array([[-1.0, 0, 0]])] * 3
    assert forces_along_path(images, forces, [np.array([1.0, 0, 0])]) == [0.0, 0.0, 0.0]


def test_neb_dat_layout_matches_nebbarrier_pl(tmp_path):
    from pathlib import Path

    write_neb_dat(
        tmp_path / "neb.dat",
        [Path("00"), Path("01"), Path("02")],
        [0.0, 0.5, 1.25],
        [0.0, 0.31, -0.02],
        [0.1, 0.0, -0.3],
    )
    lines = (tmp_path / "neb.dat").read_text().splitlines()
    assert lines[1] == "  1     0.500000     0.310000     0.000000   1"
    assert all(
        re.fullmatch(r"[ \d]{3} [ \-\d.]{12} [ \-\d.]{12} [ \-\d.]{12} [ \d]{3}", ln)
        for ln in lines
    )


# ---------------------------------------------------------------------------
# Perturbation (ADR 0019)
# ---------------------------------------------------------------------------


def _chain(sd=None, n_atoms=4):
    xs = [1.0, 3.0, 5.0, 7.0][:n_atoms]
    return [_img(xs, sd), _img(xs, sd), _img(xs, sd), _img(xs, sd)]


def test_perturbation_moves_only_free_dofs_and_respects_the_amplitude():
    sd = np.array([[True] * 3, [True, True, False], [False] * 3, [True] * 3])
    chain = _chain(sd)
    out = perturb_images(chain, 0.05, seed=7)
    assert out[0] is chain[0] and out[-1] is chain[-1]
    for before, after in zip(chain[1:-1], out[1:-1]):
        d = (after.positions - before.positions) * 10.0  # Cartesian, cubic 10 Ang cell
        assert np.all(d[~sd] == 0.0)
        assert np.linalg.norm(d, axis=1).max() == pytest.approx(0.05, abs=1e-12)
        assert np.abs(d.mean(axis=0)).max() > 1e-6  # fixed atoms present: mean kept


def test_perturbation_removes_the_mean_when_every_atom_is_free():
    out = perturb_images(_chain(), 0.05, seed=3)
    d = (out[1].positions - _chain()[1].positions) * 10.0
    assert np.abs(d.mean(axis=0)).max() < 1e-12
    assert np.linalg.norm(d, axis=1).max() == pytest.approx(0.05, abs=1e-12)


def test_perturbation_is_reproducible_and_off_by_default():
    a = perturb_images(_chain(), 0.05, seed=11)
    b = perturb_images(_chain(), 0.05, seed=11)
    c = perturb_images(_chain(), 0.05, seed=12)
    assert np.array_equal(a[1].positions, b[1].positions)
    assert not np.array_equal(a[1].positions, c[1].positions)
    chain = _chain()
    assert perturb_images(chain, 0.0, seed=1) is chain
    assert build_parser().parse_args([]).perturb_images == 0.0


# ---------------------------------------------------------------------------
# Convergence (ADR 0016) and warnings (plan items 2.5, 2.6)
# ---------------------------------------------------------------------------


def _args(**kw):
    base = dict(force_tol=0.05, path_force_tol=None, intermediate_min_tol=10.0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_is_converged_with_and_without_a_path_tolerance():
    assert is_converged(0.04, 0.049, True, _args())
    assert not is_converged(0.04, 0.06, True, _args())
    assert is_converged(0.04, 0.2, True, _args(path_force_tol=0.3))
    assert not is_converged(0.06, 0.01, True, _args(path_force_tol=0.3))
    # Before the climbing image is active, every image is held to --force-tol.
    assert not is_converged(0.04, 0.2, False, _args(path_force_tol=0.3))


def test_residuals_split_the_climbing_image_from_the_rest():
    f = [
        np.array([[0.3, 0.4, 0.0]]),
        np.array([[0.0, 0.0, 0.1]]),
        np.array([[0.0, 0.2, 0.0]]),
    ]
    assert residuals(f, 2) == pytest.approx((0.1, 0.5))


def test_entropy_warning_threshold_is_one_mev_per_atom():
    from pathlib import Path

    out = entropy_warnings([Path("01"), Path("02")], [0.0009, 0.0012])
    assert len(out) == 1 and "image 02" in out[0]


def test_intermediate_minimum_warning():
    from pathlib import Path

    dirs = [Path(f"{i:02d}") for i in range(5)]
    assert (
        intermediate_minimum_warnings(dirs, [0.0, 0.5, 0.495, 0.6, 0.0], _args()) == []
    )
    out = intermediate_minimum_warnings(dirs, [0.0, 0.5, 0.45, 0.6, 0.0], _args())
    assert len(out) == 1 and "Image 02 lies 50.0 meV" in out[0]


# ---------------------------------------------------------------------------
# Validation of the new flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["--path-force-tol", "0.01"],
        ["--perturb-images", "-0.1"],
        ["--snapshot-interval", "-1"],
        ["--max-walltime", "0"],
        ["--phonon-timeout", "0"],
        ["--phonon-potim", "0"],
        ["--phonon-ediff=-1e-8"],
        ["--phonon-radius", "3.0"],
        ["--phonon-atoms", "0"],
        ["--intermediate-min-tol", "-1"],
    ],
)
def test_new_flags_reject_meaningless_values(argv):
    with pytest.raises(NEBError):
        validate_args(build_parser().parse_args(argv))


def test_phonon_nfree_accepts_only_two_or_four():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--phonon-nfree", "3"])
    assert build_parser().parse_args(["--phonon-nfree", "4"]).phonon_nfree == 4
