"""
Energy profile along the path (ADR 0018).

The reaction coordinate is the cumulative distance between adjacent images
in 3N-dimensional Cartesian space (Ang). The curve through the image
energies is a cubic Hermite spline whose slope at each image is the
negative force along the path, dE/ds = -F.tau, as in the VTST script
nebspline.pl. The same numbers are written to neb.dat in the column layout
of the VTST script nebbarrier.pl:

    image  distance  energy-relative-to-image-0  force-along-path  directory

checked against the vtstscripts sources (nebbarrier.pl, nebforces.pl,
nebspline.pl): F.tau is the real force projected on a tangent pointing
towards increasing image index, the endpoints use the one-sided direction
to their neighbour, and printf "%3i %12.6f %12.6f %12.6f %3i".

Plain Cartesian differences are used between adjacent images: image
coordinates are never wrapped (ADR 0001), so they already are minimum-image
displacements.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .constraints import build_mask
from .geometry import direct_to_cartesian
from .poscar import Poscar


def path_coordinates(images: Sequence[Poscar]) -> np.ndarray:
    """Cumulative 3N-dimensional Cartesian distance of every image from image 0 (Ang)."""
    lat = images[0].lattice
    cart = [direct_to_cartesian(p.positions, lat).ravel() for p in images]
    steps = [0.0] + [
        float(np.linalg.norm(cart[i] - cart[i - 1])) for i in range(1, len(cart))
    ]
    return np.cumsum(steps)


def forces_along_path(
    images: Sequence[Poscar],
    true_forces: Sequence[np.ndarray],
    tangents: Sequence[np.ndarray],
) -> List[float]:
    """
    F.tau for every image (eV/Ang). Intermediate images use their NEB
    tangent; the endpoints use the unit vector to (from) their neighbour.
    Forces on fixed degrees of freedom are left out.
    """
    lat = images[0].lattice
    n = len(images)
    cart = [direct_to_cartesian(p.positions, lat).ravel() for p in images]

    def unit(v):
        norm = np.linalg.norm(v)
        return v / norm if norm > 1e-15 else np.zeros_like(v)

    out = []
    for i, (img, f) in enumerate(zip(images, true_forces)):
        mask = build_mask(img.selective_dynamics, (img.n_atoms, 3)).ravel()
        force = np.asarray(f, dtype=float).ravel() * mask
        if i == 0:
            tau = unit(cart[1] - cart[0])
        elif i == n - 1:
            tau = unit(cart[-1] - cart[-2])
        else:
            tau = np.asarray(tangents[i - 1], dtype=float).ravel()
        out.append(float(np.dot(force, tau)))
    return out


def hermite_curve(
    s: Sequence[float],
    e: Sequence[float],
    slope: Sequence[float],
    points_per_segment: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Piecewise cubic Hermite interpolation through (s, e) with derivative
    *slope* at every node. Segments of zero length (coinciding images) are
    skipped.
    """
    xs: List[float] = []
    ys: List[float] = []
    t = np.linspace(0.0, 1.0, points_per_segment)
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    for i in range(len(s) - 1):
        h = s[i + 1] - s[i]
        if h <= 1e-12:
            continue
        seg_t = t if not xs else t[1:]
        k = slice(None) if not xs else slice(1, None)
        xs.extend(s[i] + h * seg_t)
        ys.extend(
            (h00 * e[i] + h10 * h * slope[i] + h01 * e[i + 1] + h11 * h * slope[i + 1])[
                k
            ]
        )
    return np.asarray(xs), np.asarray(ys)


def write_neb_dat(
    path: Path,
    image_dirs: Sequence[Path],
    s: Sequence[float],
    e_rel: Sequence[float],
    f_along: Sequence[float],
) -> None:
    """neb.dat in the VTST nebbarrier.pl layout (no header)."""
    with open(path, "w") as fh:
        for i, (idir, si, ei, fi) in enumerate(zip(image_dirs, s, e_rel, f_along)):
            try:
                name = int(Path(idir).name)
            except ValueError:
                name = i
            fh.write(f"{i:3d} {si:12.6f} {ei:12.6f} {fi:12.6f} {name:3d}\n")


def profile_summary(
    images: Sequence[Poscar],
    energies: Sequence[float],
    true_forces: Optional[Sequence[np.ndarray]],
    tangents: Optional[Sequence[np.ndarray]],
    ci_index: int,
) -> dict:
    """
    Path coordinate, relative energies, force along the path and the
    maximum of the Hermite spline. Without forces and tangents only the
    first two are filled in.
    """
    s = path_coordinates(images)
    e_rel = [e - energies[0] for e in energies]
    result = dict(
        distance=[float(x) for x in s],
        energy_rel=e_rel,
        force_along_path=None,
        spline_max_eV=None,
        spline_max_distance=None,
    )
    if true_forces is None or tangents is None:
        return result
    f_along = forces_along_path(images, true_forces, tangents)
    xs, ys = hermite_curve(s, e_rel, [-f for f in f_along])
    result["force_along_path"] = f_along
    if len(ys):
        k = int(np.argmax(ys))
        result["spline_max_eV"] = float(ys[k])
        result["spline_max_distance"] = float(xs[k])
    return result
