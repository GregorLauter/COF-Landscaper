"""Propose reviewable diffraction windows without changing the measured profile."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_opening
from scipy.signal import find_peaks


def _feature_windows(x, y, limits):
    """Detect local features on contiguous portions of a detection-only copy.

    Use the median angular step and split at gaps above five steps. Smooth
    with a 0.04° Gaussian sigma and remove a 3° morphological-opening
    background. Require prominence above four noise sigmas (first-difference
    MAD) and 1% of the segment's feature height. Use one measured full width
    at half prominence on each side, at least 0.4°, clipped at neighbouring
    midpoints and the data limits. Six raw angles are required by the fitter.
    All angular constants are empirical degrees 2θ, solely for suggestions.
    """
    valid = (
        np.isfinite(x) & np.isfinite(y) & (x >= limits[0]) & (x <= limits[1])
    )
    angles, idx = np.unique(x[valid], return_index=True)
    values = y[valid][idx]
    if len(angles) < 6:
        return []
    step = np.median(np.diff(angles))
    breaks = np.flatnonzero(np.diff(angles) > 5 * step) + 1
    windows = []
    for seg in np.split(np.arange(len(angles)), breaks):
        if len(seg) < 6:
            continue
        xx, yy = angles[seg], values[seg]
        grid = np.linspace(
            xx[0],
            xx[-1],
            max(2, round(np.ptp(xx) / np.median(np.diff(xx))) + 1),
        )
        dx = grid[1] - grid[0]
        smooth = gaussian_filter1d(
            np.interp(grid, xx, yy), 0.04 / dx, mode="nearest"
        )
        signal = smooth - grey_opening(
            smooth,
            size=min(len(grid), 2 * round(1.5 / dx) + 1),
            mode="nearest",
        )
        diffs = np.diff(yy)
        noise = 1.4826 * np.median(abs(diffs - np.median(diffs))) / np.sqrt(2)
        prominence = max(4 * noise, 0.01 * np.max(signal))
        if prominence <= 0:
            continue
        peaks, props = find_peaks(
            signal, prominence=prominence, width=(None, None)
        )
        centres = grid[peaks]
        edges = np.r_[xx[0], (centres[:-1] + centres[1:]) / 2, xx[-1]]
        for i, centre in enumerate(centres):
            half = max(0.4, props["widths"][i] * dx)
            lo = max(
                centre - half,
                edges[i] if i == 0 else np.nextafter(edges[i], np.inf),
            )
            hi = min(centre + half, edges[i + 1])
            if np.count_nonzero((xx >= lo) & (xx <= hi)) >= 6:
                windows.append((float(lo), float(hi)))
    return windows


def _classify_windows(windows, lines, *, refine_ild):
    """Suggest a family only when it supplies at least 2/3 of the window intensity.

    hk0 and 00l are candidate basal and stacking families respectively.
    Mixed hkl intensities remain in the denominator and in subsequent fits.
    This is a matching heuristic, not an assessment of correction reliability.
    """
    result = {}
    for lo, hi in windows:
        group = [(h, i) for q, h, i in lines if lo <= q <= hi]
        total = sum(i for _, i in group)
        if total <= 0:
            continue
        if sum(i for h, i in group if h[2] == 0) >= 2 * total / 3:
            family = "basal"
        elif (
            refine_ild
            and sum(i for h, i in group if h[:2] == (0, 0)) >= 2 * total / 3
        ):
            family = "stacking"
        else:
            continue
        result[len(result) + 1] = (family, (lo, hi))
    return result
