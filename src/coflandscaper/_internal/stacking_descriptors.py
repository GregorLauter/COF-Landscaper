"""Physical shortest-image descriptors and closure in the stored stacking cell."""

from __future__ import annotations

import json

import numpy as np
from ase import Atoms
from ase.geometry.minkowski_reduction import reduction_gauss

from .ild_ils_utils import _basal_frame
from .site_identity import SITE_ID, site_map

DETAIL_FIELDS = (
    "layers",
    "interface_ILD",
    "interface_ILS",
    "physical_xy",
    "inclined_xy",
    "inclined_magnitude",
    "stored_xy",
    "internal_xy",
    "internal_magnitudes",
    "mean_internal",
    "translation_rms",
    "physical_image_status",
    "internal_image_status",
)


class _BasalImages:
    """Closest and runner-up translations in the complete two-dimensional metric."""

    def __init__(self, basal: np.ndarray) -> None:
        self.basal = basal
        # Gauss-reduced basis: |u| <= |v| and |u.v| <= |u|²/2.
        u, v = reduction_gauss(
            np.vstack([basal, np.zeros(2)]), *np.eye(3, dtype=int)[:2]
        )
        self.transform = np.stack([u[:2], v[:2]])
        self.reduced = self.transform @ basal
        self.inverse = np.linalg.inv(self.reduced)
        self.shortest = np.linalg.norm(self.reduced[0])

    def closest(self, target: np.ndarray) -> tuple[np.ndarray, str]:
        """Return one shortest image, breaking metric ties in the original basis."""
        u, v = self.reduced
        j0 = round(float((target @ self.inverse)[1]))
        # Outside these three rows the transverse distance exceeds the two
        # nearest candidates in row j0, since v_perp >= sqrt(3)/2 * |u|.
        candidates = []
        for j in range(j0 - 1, j0 + 2):
            i0 = round(float((target - j * v) @ u / (u @ u)))
            for i in range(i0 - 1, i0 + 2):
                shift = np.array([i, j]) @ self.transform
                residual = target - shift @ self.basal
                candidates.append(
                    (float(np.linalg.norm(residual)), tuple(shift), residual)
                )
        candidates.sort(key=lambda item: item[0])
        best = candidates[0][0]
        # Roundoff in lengths/projections, separate from the CIF precision flag.
        tol = (
            64
            * np.finfo(float).eps
            * max(
                1.0,
                float(np.linalg.norm(self.basal)),
                float(np.linalg.norm(target)),
            )
        )
        tied = [x for x in candidates if x[0] - best <= tol]
        # Smallest translation gives largest residual fractional (a,b) pair.
        winner = min(tied, key=lambda item: item[1])
        status = "unique"
        if len(tied) > 1:
            status = "tie"
        elif candidates[1][0] - best <= 1e-6:
            status = "near-boundary"
        return winner[2], status


def stacking_metrics(
    atoms: Atoms, *, single_layer: bool = False
) -> dict[str, float | str]:
    """Fit corresponding heavy sites and return lengths in Å and vectors in (a, n×a) axes.

    Shortest physical slips are independent of basal images. Common inclination
    and internal offsets describe the stored c repeat. Their magnitudes are not
    additive contributions to physical ILS. The single-layer option is reserved
    for the explicit single-layer visualization entry point.
    """
    matrix = atoms.cell.array
    axes = _basal_frame(matrix)
    cell = matrix @ axes.T
    basal, c = cell[:2, :2], cell[2]
    images = _BasalImages(basal)
    index = None
    if SITE_ID in atoms.arrays:
        index = site_map(atoms.arrays[SITE_ID], atoms.get_chemical_symbols())
        layers = index.shape[1]
    elif single_layer:
        layers = 1
    else:
        raise ValueError(
            "Stacking analysis requires verified parent-site and layer identities."
        )
    if layers not in (1, 2):
        raise ValueError(
            f"Detailed stacking analysis supports one or two layers, found {layers}."
        )
    common = c[:2] / layers
    height = abs(c[2])
    internal = np.zeros(2)
    residual = 0.0
    int_status = "unique"
    gaps = [height]
    if layers == 2 and index is not None:
        pairs = index[atoms.numbers[index[:, 0]] != 1]
        if not len(pairs):
            raise ValueError(
                "No corresponding heavy atoms for stacking analysis."
            )
        if not np.isfinite(atoms.positions[pairs]).all():
            raise ValueError(
                "Nonfinite heavy-atom coordinates in stacking analysis."
            )
        f = atoms.get_scaled_positions(wrap=False)
        delta = f[pairs[:, 1]] - f[pairs[:, 0]]
        # Positive progression along the stored c repeat, including across its seam.
        dz = delta[:, 2] % 1.0
        if (
            np.any(np.minimum(dz, 1.0 - dz) * height <= 1e-6)
            or np.ptp(dz) >= 0.5
        ):
            raise ValueError(
                "Ambiguous periodic reconstruction of normal interface displacements."
            )
        xy = (delta[:, :2] % 1.0) @ basal + dz[:, None] * c[:2]
        # Reconstruct one local cloud relative to a known corresponding parent.
        # A cloud inside radius lambda_min/4 realizes every pairwise minimum
        # and hence the global least-squares fit, unique up to common translation.
        cloud = np.array([images.closest(v - xy[0])[0] for v in xy])
        center = cloud.mean(axis=0)
        spread = cloud - center
        if np.max(np.linalg.norm(spread, axis=1)) >= images.shortest / 4:
            raise ValueError(
                "Ambiguous periodic reconstruction of the heavy-atom displacement cloud."
            )
        gap = float(np.mean(dz) * height)
        gaps = [gap, height - gap]
        residual = float(
            np.sqrt(
                np.mean(np.sum(spread**2, axis=1) + (dz * height - gap) ** 2)
            )
        )
        internal, int_status = images.closest(xy[0] + center - common)
    first = common + internal
    stored = [first] if layers == 1 else [first, c[:2] - first]
    offsets = [v - common for v in stored]
    physical, statuses = zip(*(images.closest(v) for v in stored), strict=True)
    lens = np.linalg.norm(physical, axis=1)
    magnitudes = np.linalg.norm(offsets, axis=1)

    def array(values) -> str:
        return json.dumps(np.asarray(values).tolist(), allow_nan=False)

    return {
        "ILD": float(height / layers),
        "ILS": float(np.mean(lens)),
        "layers": layers,
        "interface_ILD": array(gaps),
        "interface_ILS": array(lens),
        "physical_xy": array(physical),
        "inclined_xy": array(common),
        "inclined_magnitude": float(np.linalg.norm(common)),
        "stored_xy": array(stored),
        "internal_xy": array(offsets),
        "internal_magnitudes": array(magnitudes),
        "mean_internal": float(np.mean(magnitudes)),
        "translation_rms": array([residual] * layers),
        "physical_image_status": array(statuses),
        "internal_image_status": int_status,
    }
