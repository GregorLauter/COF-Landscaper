"""Peak-position correction with fixed reflection membership and native XRD intensities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pymatgen.core import Lattice, Structure
from scipy.optimize import least_squares

from .ild_ils_utils import _basal_frame

if TYPE_CHECKING:
    import pandas as pd
    from pymatgen.analysis.diffraction.xrd import XRDCalculator


class _SingleReciprocalPoint(Lattice):
    """Supply one genuine reciprocal point to the native powder calculator."""

    point: tuple

    def get_points_in_sphere(self, frac_points, center, r, zip_results=True):
        """Restrict the origin-centred powder enumeration to the requested HKL."""
        if not zip_results or np.any(center) or np.any(frac_points):
            raise ValueError(
                "Expected native powder enumeration about the reciprocal origin."
            )
        return [self.point] if self.point[1] <= r else []


class _IndexedLattice(Lattice):
    """Direct lattice with a selectable reciprocal point, local to one evaluation."""

    def __init__(self, matrix) -> None:
        super().__init__(matrix)
        self.points = _SingleReciprocalPoint(
            Lattice(matrix).reciprocal_lattice_crystallographic.matrix
        )

    @property
    def reciprocal_lattice_crystallographic(self):
        return self.points


def _bragg_angles(lengths, wavelength):
    """Return exact 2θ positions in degrees for reciprocal lengths in Å⁻¹."""
    sine = wavelength * lengths / 2
    if not np.all((sine > 0) & (sine < 1)):
        raise ValueError(
            "Selected reflection outside the physical Bragg domain."
        )
    return np.degrees(2 * np.arcsin(sine))


def _reflections(structure, cell, hkls, calculator):
    """Return exact angles and unscaled intensities of Friedel pairs.

    get_pattern normally merges overlapping lines and truncates weak lines.
    Restrict only its reciprocal enumeration, evaluating one signed HKL at
    a time. Its scattering factors, structure factor and polarization model
    are unchanged. Real scattering factors give equal Friedel intensities.
    """
    lattice = _IndexedLattice(cell)
    trial = Structure(
        lattice, structure.species_and_occu, structure.frac_coords
    )
    g = np.linalg.norm(np.asarray(hkls) @ lattice.points.matrix, axis=1)
    angles = _bragg_angles(g, calculator.wavelength)
    intensities = []
    for hkl, length in zip(hkls, g, strict=True):
        lattice.points.point = (hkl, length, 0, hkl)
        with np.errstate(
            invalid="ignore"
        ):  # A strictly extinct single line has zero maximum.
            pattern = calculator.get_pattern(
                trial, scaled=False, two_theta_range=None
            )
        intensities.append(2 * pattern.y[0] if len(pattern.y) else 0.0)
    return angles, np.asarray(intensities)


def _indexed_regions(structure, ranges, calculator):
    """Enumerate every positive native reflection in the initial windows once."""
    reciprocal = structure.lattice.reciprocal_lattice_crystallographic
    radius = (
        2
        * np.sin(np.radians(max(hi for _, hi in ranges) / 2))
        / calculator.wavelength
    )
    points = reciprocal.get_points_in_sphere(
        [[0, 0, 0]], [0, 0, 0], np.nextafter(radius, np.inf)
    )
    indices = []
    for point, length, _, _ in points:
        hkl = tuple(map(int, np.rint(point)))
        if hkl <= (0, 0, 0):
            continue
        theta = np.degrees(
            2 * np.arcsin(np.clip(length * calculator.wavelength / 2, 0, 1))
        )
        if any(lo <= theta <= hi for lo, hi in ranges):
            indices.append(hkl)
    if not indices:
        return []
    angles, intensities = _reflections(
        structure, structure.lattice.matrix, indices, calculator
    )
    return sorted(
        (float(q), h, float(i))
        for q, h, i in zip(angles, indices, intensities, strict=True)
        if i > 0
    )


def _fit_cell(
    structure: Structure,
    peaks: pd.DataFrame,
    model: str,
    basal: list[int],
    stacking: list[int],
    calculator: XRDCalculator,
):
    """Least-squares fit of equal-weight regional centroids in degrees 2θ."""
    cell = structure.lattice.matrix
    _, b, c = cell
    x, y, n = _basal_frame(cell)
    gamma = np.arctan2(b @ y, b @ x)
    height = c @ n
    keys = basal + stacking
    groups, observed = [], []
    hkls: list[tuple[int, int, int]] = []
    for key in keys:
        group = peaks[peaks["region"] == key]
        members = group.loc[group["source"] == "sim", "hkl"].tolist()
        if not members:
            raise ValueError(
                f"Region {key} is missing or has no positive indexed reflections."
            )
        if set(members).intersection(hkls):
            raise ValueError(
                "Selected regions share reflections; select independent, disjoint groups."
            )
        groups.append(slice(len(hkls), len(hkls) + len(members)))
        hkls.extend(members)
        observed.append(
            float(group.loc[group["source"] == "exp", "two_theta"].iloc[0])
        )
    obs = np.asarray(observed)

    def metric(p):
        new = cell.copy()
        if basal:
            if model == "scale":
                new[:2] *= np.exp(p[0])
            else:
                angle = gamma + p[0]
                new[1] = np.linalg.norm(b) * (
                    np.cos(angle) * x + np.sin(angle) * y
                )
        if stacking:
            new[2] = c + height * np.expm1(p[-1]) * n
        _basal_frame(new)
        return new

    def residual(p):
        angles, ints = _reflections(structure, metric(p), hkls, calculator)
        if any(ints[group].sum() <= 0 for group in groups):
            raise ValueError(
                "An assigned group has no intensity at the trial metric."
            )
        return (
            np.array([np.average(angles[g], weights=ints[g]) for g in groups])
            - obs
        )

    start = np.zeros(int(bool(basal)) + int(bool(stacking)))
    lo, hi = np.full_like(start, -np.inf), np.full_like(start, np.inf)
    if basal and model == "angle":
        lo[0], hi[0] = -gamma, np.pi - gamma
    before = residual(start)
    try:
        fit = least_squares(residual, start, jac="3-point", bounds=(lo, hi))
    except (
        ValueError,
        FloatingPointError,
        np.linalg.LinAlgError,
        OverflowError,
    ) as exc:
        raise ValueError(f"Peak-position optimisation failed: {exc}") from exc
    if not fit.success or not np.isfinite(fit.fun).all():
        raise ValueError(f"Peak-position optimisation failed: {fit.message}")
    # Central differences have O(epsilon**(2/3)) numerical resolution.
    sv = np.linalg.svd(fit.jac, compute_uv=False)
    resolution = np.finfo(float).eps ** (2 / 3) * max(
        1.0, np.max(abs(obs)), sv[0]
    )
    rank = int(np.count_nonzero(sv > resolution))
    final = metric(fit.x)

    # Positions alone need no additional powder-intensity calculations.
    def positions(matrix):
        reciprocal = Lattice(matrix).reciprocal_lattice_crystallographic.matrix
        return _bragg_angles(
            np.linalg.norm(hkls @ reciprocal, axis=1), calculator.wavelength
        )

    original_q, corrected_q = positions(cell), positions(final)
    return final, {
        "optimizer_message": fit.message,
        "evaluations": fit.nfev,
        "jacobian_rank": rank,
        "n_parameters": len(start),
        "singular_values": sv.tolist(),
        "warnings": (
            [
                "Ambiguous correction: insufficient independent peak-position information."
            ]
            if rank < len(start)
            else []
        ),
        "regions": [
            {
                "region": k,
                "group": "basal" if k in basal else "stacking",
                "hkls": hkls[g],
                "reflections": [
                    {
                        "hkl": h,
                        "original_deg": float(q0),
                        "corrected_deg": float(q1),
                    }
                    for h, q0, q1 in zip(
                        hkls[g], original_q[g], corrected_q[g], strict=True
                    )
                ],
                "original_span_deg": float(np.ptp(original_q[g])),
                "corrected_span_deg": float(np.ptp(corrected_q[g])),
                "experimental_deg": float(v),
                "original_centroid_deg": float(b0 + v),
                "corrected_centroid_deg": float(b1 + v),
                "delta_before_deg": float(b0),
                "delta_after_deg": float(b1),
            }
            for k, g, v, b0, b1 in zip(
                keys, groups, obs, before, fit.fun, strict=True
            )
        ],
        "rmse_before_deg": float(np.sqrt(np.mean(before**2))),
        "rmse_after_deg": float(np.sqrt(np.mean(fit.fun**2))),
    }


def _basal_warning(factor: float, *, compact: bool = False) -> str | None:
    """Apply the existing strict 3% and 10% advisory boundaries."""
    if 0.97 <= factor <= 1.03:
        return None
    large = not 0.9 <= factor <= 1.1
    if compact:
        direction = "contraction" if factor < 1 else "expansion"
        level = "Large basal" if large else "Basal"
        return f"{level} {direction} of {abs(100 * (factor - 1)):.2f}%. Check structure."
    level = (
        "Large correction exceeding 10%" if large else "Correction exceeds 3%"
    )
    return f"{level}: basal factor {factor:.8g} ({100 * (factor - 1):+.2f}%). Visually inspect for bond distortion and layer buckling."
