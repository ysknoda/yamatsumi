"""Parsers added for ADR 0014 (Hessian block, masses) and ADR 0018 (entropy, sigma->0)."""
from __future__ import annotations

import numpy as np

from yamatsumi.outcar import (
    parse_entropy_and_sigma0,
    parse_ionic_masses,
    parse_second_derivatives,
)

ENERGY_BLOCK = """\
  entropy T*S    EENTRO =        -0.00012000
  entropy T*S    EENTRO =        -0.00035262
  free  energy   TOTEN  =       -34.99592440 eV
  energy  without entropy=      -34.99557178  energy(sigma->0) =      -34.99574809
"""


def test_entropy_and_sigma0_take_the_last_values(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text(ENERGY_BLOCK)
    ts, e0 = parse_entropy_and_sigma0(p)
    assert ts == -0.00035262
    assert e0 == -34.99574809


def test_entropy_and_sigma0_absent_gives_none(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text("nothing here\n")
    assert parse_entropy_and_sigma0(p) == (None, None)


HESSIAN = """\
 SECOND DERIVATIVES (NOT SYMMETRIZED)
 ------------------------------------
               1X          1Y          1Z          5X
  1X    -1.166945    0.001056   -0.003373    0.880251
  1Y     0.000998   -3.690254    2.774786   -0.000224
  1Z    -0.003327    2.774718   -2.429094    0.000695
  5X     0.881140    0.000402    0.001070   -1.196497

"""


def test_second_derivatives_labels_and_matrix(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text(HESSIAN)
    labels, m = parse_second_derivatives(p)
    assert labels == [(1, 0), (1, 1), (1, 2), (5, 0)]
    assert m.shape == (4, 4)
    assert m[3, 3] == -1.196497


def test_second_derivatives_truncated_block_is_none(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text("\n".join(HESSIAN.splitlines()[:5]) + "\n")
    assert parse_second_derivatives(p) is None


def test_ionic_masses_prefer_the_summary_line(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text(
        "   POMASS =    1.000; ZVAL   =    1.000    mass and valenz\n"
        "   POMASS =   63.546; ZVAL   =   11.000    mass and valenz\n"
        "   POMASS =   1.00 63.55\n"
    )
    assert parse_ionic_masses(p) == [1.00, 63.55]


def test_hessian_of_real_si7_saddle_reproduces_vasp_frequencies():
    """Sign and units on real output: VASP 6.6.1 Si7, excerpt in fixtures."""
    from pathlib import Path

    from yamatsumi.outcar import parse_frequencies_from_outcar
    from yamatsumi.phonon import hessian_frequencies_mev

    fx = Path(__file__).parent / "fixtures" / "real_vasp_excerpts" / "si7_offaxis_saddle_ibrion5_vasp661_hessian.OUTCAR"
    labels, m = parse_second_derivatives(fx)
    masses = np.full(len(labels), 28.085)
    mine = np.sort(hessian_frequencies_mev(-(m + m.T) / 2.0, masses))
    vasp = np.sort(parse_frequencies_from_outcar(fx))
    assert np.max(np.abs(mine - vasp)) < 0.01  # meV
