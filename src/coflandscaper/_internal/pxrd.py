"""Simulate and compare PXRD patterns and optionally correct a layered cell from peak positions.

This module provides utilities to simulate PXRD patterns from optimized COF
structures, compare simulated and experimental diffraction data, extract
reviewed or user-defined peak regions, fit optional basal and perpendicular-repeat corrections,
and compare the resulting candidates before and after fixed-cell relaxation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections.abc import Mapping
from itertools import batched
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from scipy.optimize import curve_fit

from . import utilities
from ._peak_cell import _basal_warning, _fit_cell, _indexed_regions
from ._peak_regions import _classify_windows, _feature_windows
from .ild_ils_utils import _basal_frame
from .site_identity import (
    layer_count,
    read_sites,
    read_structure_sites,
    write_sites,
)
from .stacking_descriptors import stacking_metrics
from .utilities import _NotebookTable, _warn

if TYPE_CHECKING:
    from pymatgen.analysis.diffraction.core import DiffractionPattern


_Region = tuple[str, tuple[float, float]] | None


def _fingerprint(path: Path) -> bytes:
    """Identify the exact input used for peak assignment and cell correction."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").digest()


class PXRD:
    """Simulate and compare PXRD patterns, with optional peak-position-based cell correction.

    The class provides the PXRD workflow used after COF structure optimization:

    - simulate PXRD patterns from optimized CIF structures;
    - extract simulated peak tables;
    - compare simulated and experimental PXRD patterns;
    - suggest reviewable regions and fit measured features within selected windows;
    - extract corresponding simulated reflections;
    - fit basal lengths or gamma and optionally the interlayer distance from selected regions;
    - generate corrected CIF candidates;
    - repeat PXRD analysis after fixed-cell relaxation.

    For standalone cell correction, put identified CIFs and one measured
    XY scan in input/. Use plot_sim_vs_exp() without a COF name to simulate
    and compare all inputs. Candidates go to corrected/ and reports to analysis/.

    Use ``screen_landscape`` separately to compare every matrix CIF with the
    experimental pattern before selecting structures for optimization.

    Default optimized-structure workflow:

    - input CIFs:
        ``{cof_name}/4_{cof_name}_optimization/{serr|incl}``
    - simulated XY files:
        ``{cof_name}/5_{cof_name}_analysis/pxrd_xy/{serr|incl}``
    - extracted peak tables:
        ``{cof_name}/5_{cof_name}_analysis/pxrd_peaks/{serr|incl}``
    - comparison plots:
        ``{cof_name}/5_{cof_name}_analysis/pxrd_plots/{serr|incl}``

    """

    def __init__(
        self,
        wavelength: str | float = "CuKa",
        two_theta_range: tuple[float, float] = (1.5, 30.0),
    ) -> None:
        """Initialize PXRD simulation settings.

        Args:
            wavelength: X-ray wavelength preset or wavelength in Å accepted by `XRDCalculator`.
                Defaults to `"CuKa"`.
            two_theta_range: Simulated 2-theta range in degrees.
                Defaults to `(1.5, 30.0)`.
        """
        self._wavelength = wavelength
        self._two_theta_range = two_theta_range
        self._peak_data_by_structure: dict[tuple[str, str], pd.DataFrame] = {}
        self._peak_workflow: Path | None = None
        self._peak_scan: (
            tuple[Path, bytes, str | float, tuple[float, float]] | None
        ) = None
        self._peak_cifs: dict[tuple[str, str], tuple[Path, bytes]] = {}

    def _resolve_modes(self, mode: str) -> list[str]:
        """Normalize mode selector to one or two concrete mode tags.

        Args:
            mode: Mode selector. Allowed values are `"incl"`, `"serr"`,
                or `"both"`.

        Returns:
            List of mode tags (`["incl"]`, `["serr"]`, or `["serr", "incl"]`).

        Raises:
            ValueError: If `mode` is invalid.
        """
        mode_lower = mode.lower()
        if mode_lower not in {"incl", "serr", "both"}:
            raise ValueError("mode must be 'incl', 'serr', or 'both'.")
        return ["serr", "incl"] if mode_lower == "both" else [mode_lower]

    @staticmethod
    def _read_xy(file_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Read a two-column PXRD `.xy` file with small header tolerance.

        Args:
            file_path: Path to `.xy` data file.

        Returns:
            Tuple `(x, y)` arrays.

        Raises:
            ValueError: If file cannot be parsed as numeric XY data.
        """
        for skip in (0, 1, 2):
            try:
                arr = np.loadtxt(file_path, skiprows=skip)
                if arr.ndim == 1 and arr.size >= 2:
                    arr = arr.reshape(-1, 2)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    return arr[:, 0], arr[:, 1]
            except Exception:
                continue
        raise ValueError(f"Could not parse XY data from {file_path}")

    def _read_simulated_profile(
        self, path: Path
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load the simulated XY samples in angle order, including the baseline."""
        x, y = self._read_xy(path)
        order = np.argsort(x, kind="stable")
        return x[order], y[order]

    @staticmethod
    def _resolve_exp_xy_file(
        exp_xy_file: str | Path | None,
        exp_dir: Path = Path("experimental_pxrd"),
    ) -> Path:
        """Return an explicit or automatically discovered experimental file.

        Args:
            exp_xy_file: Path to experimental .xy data. If None, find the
                single .xy file in exp_dir.
            exp_dir: Discovery folder, defaulting to experimental_pxrd/.

        Returns:
            Path to the experimental .xy file.

        Raises:
            FileNotFoundError: If the requested experimental data is missing.
            ValueError: If automatic discovery finds multiple files.
        """
        if exp_xy_file is not None:
            exp_path = Path(exp_xy_file)
            if not exp_path.is_file():
                raise FileNotFoundError(
                    f"Experimental .xy file not found: {exp_path}"
                )
            return exp_path

        if not exp_dir.is_dir():
            raise FileNotFoundError(
                f"Experimental folder not found: {exp_dir}"
            )
        exp_files = sorted(
            p
            for p in exp_dir.glob("*")
            if p.is_file() and p.suffix.lower() == ".xy"
        )
        if not exp_files:
            raise FileNotFoundError(
                f"No experimental .xy files found in: {exp_dir}"
            )
        if len(exp_files) != 1:
            raise ValueError(
                f"Expected exactly one experimental .xy file in {exp_dir}, "
                f"got {len(exp_files)}. Please specify the path explicitly "
                "using exp_xy_file parameter."
            )
        return exp_files[0]

    @staticmethod
    def _validate_peak_range(
        peak_range: tuple[float, float],
    ) -> tuple[float, float]:
        """Validate and normalize a manually selected 2-theta interval."""
        if len(peak_range) != 2:
            raise ValueError(
                "peak_range must contain exactly two 2-theta bounds."
            )
        lower, upper = map(float, peak_range)
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError(
                "peak_range must contain two finite bounds with lower < upper."
            )
        return lower, upper

    @staticmethod
    def _pseudo_voigt_with_baseline(
        x_vals: np.ndarray,
        amplitude: float,
        centre: float,
        fwhm: float,
        eta: float,
        slope: float,
        baseline: float,
    ) -> np.ndarray:
        """Evaluate a pseudo-Voigt diffraction feature with a linear baseline."""
        scaled_distance = (x_vals - centre) / fwhm
        gaussian = np.exp(-4.0 * np.log(2.0) * scaled_distance**2)
        lorentzian = 1.0 / (1.0 + 4.0 * scaled_distance**2)
        return (
            amplitude * (eta * lorentzian + (1.0 - eta) * gaussian)
            + slope * x_vals
            + baseline
        )

    @staticmethod
    def _visible_y_max(
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        xlim: tuple[float, float],
        fallback: float = 1.0,
    ) -> float:
        """Return max y value within the visible x-range.

        Args:
            x_vals: X coordinates.
            y_vals: Y values aligned with x_vals.
            xlim: Visible x-range (xmin, xmax).
            fallback: Value returned when no visible points are available.

        Returns:
            Maximum finite y value inside xlim, or fallback if unavailable.
        """
        x_arr = np.asarray(x_vals, dtype=float)
        y_arr = np.asarray(y_vals, dtype=float)
        mask = (x_arr >= float(xlim[0])) & (x_arr <= float(xlim[1]))
        if not np.any(mask):
            return float(fallback)

        visible = y_arr[mask]
        visible = visible[np.isfinite(visible)]
        if visible.size == 0:
            return float(fallback)

        vmax = float(np.max(visible))
        return vmax if vmax > 0 else float(fallback)

    @staticmethod
    def _sim_label(file_path: str | Path) -> str:
        """Create a human-readable label from a simulated file path.

        Args:
            file_path: Simulated `.xy` file path.

        Returns:
            Cleaned label string for plotting.
        """
        stem = Path(file_path).stem
        label = stem.replace("Inc_", "Inclined ")
        label = label.replace("Ser_", "Serrated ")
        label = label.replace("Serr_", "Serrated ")
        return label.replace("_", " ")

    def run(
        self,
        cof_name: str,
        mode: str = "both",
        input_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        *,
        export_hkl: bool = False,
        max_reflections: int = 10,
    ) -> dict[str, str]:
        """Simulate PXRD patterns for selected stacking mode(s).

        The method converts CIF structures into simulated ``.xy`` diffraction patterns
        using ``pymatgen.analysis.diffraction.xrd.XRDCalculator``.

        Stage 4 supplies the optimized CIFs. Patterns are written under
        ``{cof_name}/5_{cof_name}_analysis/pxrd_xy`` by default.

        Args:
            cof_name: COF name used for default path construction.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
                Defaults to ``"both"``.
            input_folder: Optional explicit input folder. For ``mode="both"``, this is
                treated as a parent folder containing the mode-specific subfolders.
                Defaults to ``None``.
            output_folder: Optional output root for generated XY files. A mode-specific
                ``serr`` or ``incl`` subfolder is always appended. Defaults to the
                stage-5 analysis folder.
            export_hkl: Write a two-row ``<stem>_hkl.csv`` beside each XY file.
            max_reflections: Positive number of strongest reflections to include
                when exporting Miller indices. Defaults to ten.

        Returns:
            Mapping from stacking mode to generated XY-folder path.

        Raises:
            ValueError: If ``mode`` is invalid.
        """
        modes = self._resolve_modes(mode)
        outputs: dict[str, str] = {}
        default_xy_root = Path(f"{cof_name}/5_{cof_name}_analysis/pxrd_xy")
        for selected_mode in modes:
            if input_folder is None:
                cif_dir = Path(
                    f"{cof_name}/4_{cof_name}_optimization/{selected_mode}"
                )
            elif len(modes) == 1:
                cif_dir = Path(input_folder)
            else:
                cif_dir = Path(input_folder) / selected_mode

            output_root = (
                default_xy_root
                if output_folder is None
                else Path(output_folder)
            )
            target_output = output_root / selected_mode

            outputs[selected_mode] = self.produce_xy(
                input_folder=cif_dir,
                output_folder=target_output,
                export_hkl=export_hkl,
                max_reflections=max_reflections,
            )

        return outputs

    def produce_xy(
        self,
        input_folder: str | Path,
        output_folder: str | Path | None = None,
        *,
        export_hkl: bool = False,
        max_reflections: int = 10,
    ) -> str:
        """Simulate PXRD patterns for all CIF structures in one folder.

        Each sorted, two-column file preserves the calculated reflection positions
        and intensities. A zero-intensity grid spans the configured 2-theta range
        in 0.01° steps. Zeros at ±0.008° from each reflection replace grid points
        inside that interval, including both flanks for reflections at a range limit.

        The optional headerless CSV has one column per selected reflection, sorted
        by increasing 2θ in degrees. The second row lists the signed Miller indices
        as supplied by pymatgen, with multiple families separated by `` | ``.
        Equal intensities at the selection cutoff favour the lower angle.

        Args:
            input_folder: Folder containing CIF files.
            output_folder: Optional folder for generated ``.xy`` files. Defaults to
                ``simulated_xy`` inside ``input_folder``.
            export_hkl: Write a two-row ``<stem>_hkl.csv`` beside each XY file.
            max_reflections: Positive number of strongest reflections to include
                when exporting Miller indices. Defaults to ten.

        Returns:
            Path to the folder containing the generated ``.xy`` files.

        Raises:
            FileNotFoundError: If the input folder is missing or contains no CIF files.
            ValueError: If Miller index export is enabled with an invalid reflection count.
        """
        if export_hkl and (
            isinstance(max_reflections, bool)
            or not isinstance(max_reflections, Integral)
            or max_reflections < 1
        ):
            raise ValueError("max_reflections must be a positive integer")

        cif_dir = Path(input_folder)
        if not cif_dir.exists() or not cif_dir.is_dir():
            raise FileNotFoundError(f"CIF folder not found: {cif_dir}")

        cifs = self._input_cifs(cif_dir)

        xy_dir = (
            Path(output_folder) if output_folder else cif_dir / "simulated_xy"
        )
        xy_dir.mkdir(parents=True, exist_ok=True)

        expected_hkl: set[str] = (
            {f"{p.stem}_hkl.csv" for p in cifs} if export_hkl else set()
        )
        if any(p.name not in expected_hkl for p in xy_dir.glob("*_hkl.csv")):
            _warn(
                f"Existing HKL files in {xy_dir} will not be refreshed by this run.",
                notebook_message=f"{xy_dir}: Some existing HKL files will not be refreshed.",
            )
        calculator = XRDCalculator(wavelength=self._wavelength)
        for cif_path in cifs:
            pattern = self._simulate_pattern(calculator, cif_path)
            self._continuous_xy(
                np.column_stack((pattern.x, pattern.y)),
                output_path=xy_dir / f"{cif_path.stem}.xy",
            )
            if export_hkl:
                self._write_hkl_csv(
                    xy_dir / f"{cif_path.stem}_hkl.csv",
                    pattern,
                    max_reflections,
                )

        return str(xy_dir)

    def _simulate_pattern(
        self, calculator: XRDCalculator, cif: Path | Structure
    ) -> DiffractionPattern:
        """Calculate the indexed reflection pattern for one CIF."""
        return calculator.get_pattern(
            cif
            if isinstance(cif, Structure)
            else Structure.from_file(str(cif)),
            two_theta_range=self._two_theta_range,
        )

    @staticmethod
    def _write_hkl_csv(
        path: Path, pattern: DiffractionPattern, max_reflections: int
    ) -> None:
        """Write 2θ positions and all contributing hkl families for the strongest peaks."""
        strongest = np.lexsort((pattern.x, -pattern.y))[:max_reflections]
        ordered = sorted(strongest, key=lambda index: pattern.x[index])
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(float(pattern.x[i]) for i in ordered)
            writer.writerow(
                " | ".join(
                    f"({' '.join(map(str, family['hkl']))})"
                    for family in pattern.hkls[i]
                )
                for i in ordered
            )

    def _continuous_xy(
        self, xy: np.ndarray, *, output_path: Path | None = None
    ) -> np.ndarray:
        """Build the sorted XY trace from reflections and optionally save it."""
        angles = xy[:, 0]
        lower, upper = self._two_theta_range
        grid = np.arange(np.floor(lower * 100), np.ceil(upper * 100) + 1) / 100
        grid = grid[(grid >= lower) & (grid <= upper)]

        left, right = angles - 0.008, angles + 0.008
        keep = np.ones(grid.size, dtype=bool)
        for start, stop in zip(
            grid.searchsorted(left, side="right"),
            grid.searchsorted(right),
            strict=True,
        ):
            keep[start:stop] = False

        zeros = np.setdiff1d(np.concatenate((grid[keep], left, right)), angles)
        baseline = np.column_stack((zeros, np.zeros_like(zeros)))
        profile = np.concatenate((xy, baseline))
        profile = profile[np.argsort(profile[:, 0], kind="stable")]
        if output_path is not None:
            np.savetxt(output_path, profile, fmt="%.17g")
        return profile

    def _read_reflections(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        """Read positive-intensity reflections from continuous or peak-only XY files."""
        angles, intensities = self._read_xy(path)
        peaks = intensities > 0
        return angles[peaks], intensities[peaks]

    def _experimental_profile(
        self, path: Path
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load an experimental profile and shift its minimum to zero."""
        x, y = self._read_xy(path)
        return x, y - np.nanmin(y)

    def _scale_simulated(
        self,
        x: np.ndarray,
        y: np.ndarray,
        xlim: tuple[float, float],
        exp_max: float,
    ) -> np.ndarray:
        """Scale the baseline-shifted profile to the experimental maximum within xlim."""
        shifted = y - np.nanmin(y)
        return shifted / self._visible_y_max(x, shifted, xlim) * exp_max

    def screen_landscape(
        self,
        cof_name: str,
        mode: str = "both",
        *,
        exp_xy_file: str | Path | None = None,
        export_xy: bool = False,
    ) -> dict[str, str]:
        """Compare all matrix CIFs with experiment in one paginated PDF per mode.

        Read CIFs from ``{cof_name}/2_{cof_name}_matrix/{mode}``. Within each
        report, panels run left to right in order of increasing ILS, then ILD.
        Each panel plots the continuous XY trace with peak heights scaled
        to the experimental pattern. The configured wavelength and two-theta
        range apply to all panels.
        This optional screening step can run directly after matrix generation.

        Args:
            cof_name: COF name used for matrix and landscape paths.
            mode: Inclined ("incl"), serrated ("serr"), or "both".
            exp_xy_file: Experimental XY path. Defaults to the single XY file
                in the working directory's ``experimental_pxrd/`` folder.
            export_xy: Also save each continuous simulated XY profile in the mode's
                ``xy/`` folder, with unscaled reflections and a zero baseline.

        Returns:
            Mapping from mode to PDF path under
            ``{cof_name}/3_{cof_name}_landscape/pxrd/{mode}/``.

        Raises:
            FileNotFoundError: If experimental data or a requested matrix is missing.
            ValueError: If a CIF lacks ILD/ILS tags or experimental input is ambiguous.
        """
        modes = self._resolve_modes(mode)
        x_exp, y_exp = self._experimental_profile(
            self._resolve_exp_xy_file(exp_xy_file)
        )
        xlim = self._two_theta_range
        exp_max = self._visible_y_max(x_exp, y_exp, xlim)
        root = Path(cof_name)
        calculator = XRDCalculator(wavelength=self._wavelength)
        outputs = {}
        for tag in modes:
            matrix = root / f"2_{cof_name}_matrix" / tag
            configs = []
            for cif in matrix.glob("*.cif"):
                tags = re.search(
                    r"_z(\d+)_(?:inc_|ser_)?L(-?\d+)(?:_(?:incl|serr))?$",
                    cif.stem,
                )
                if tags is None:
                    raise ValueError(
                        f"Missing ILD/ILS tags in matrix CIF: {cif}"
                    )
                ild, ils = (int(value) / 10 for value in tags.groups())
                configs.append((ils, ild, cif))
            if not configs:
                raise FileNotFoundError(f"No matrix CIFs found in: {matrix}")

            folder = root / f"3_{cof_name}_landscape" / "pxrd" / tag
            folder.mkdir(parents=True, exist_ok=True)
            expected_xy = (
                {f"{cif.stem}.xy" for _, _, cif in configs}
                if export_xy
                else set()
            )
            if any(
                p.name not in expected_xy for p in (folder / "xy").glob("*.xy")
            ):
                _warn(
                    f"Existing landscape XY files in {folder / 'xy'} will not be refreshed by this run.",
                    notebook_message=f"{cof_name} ({tag}): Some existing landscape XY files will not be refreshed.",
                )
            report = folder / f"{cof_name}_{tag}.pdf"
            with TemporaryDirectory(dir=folder) as temporary:
                staging = Path(temporary)
                with PdfPages(staging / report.name) as pdf:
                    for page in batched(sorted(configs), 9):
                        fig = Figure(figsize=(11.7, 8.3), layout="constrained")
                        axes = fig.subplots(3, 3)
                        for ax, (ils, ild, cif) in zip(
                            axes.flat, page, strict=False
                        ):
                            pattern = self._simulate_pattern(calculator, cif)
                            profile = self._continuous_xy(
                                np.column_stack((pattern.x, pattern.y)),
                                output_path=staging / f"{cif.stem}.xy"
                                if export_xy
                                else None,
                            )
                            x, y = profile.T
                            heights = self._scale_simulated(
                                x, y, xlim, exp_max
                            )
                            ax.plot(
                                x_exp,
                                y_exp,
                                color="red",
                                lw=0.8,
                                rasterized=True,
                            )
                            ax.plot(x, heights, color="black", lw=0.8)
                            ax.set(
                                xlim=xlim,
                                ylim=(0, 1.12 * exp_max),
                                yticks=[],
                                title=f"ILS {ils:g} Å   ILD {ild:g} Å",
                            )
                        for ax in axes.flat[len(page) :]:
                            ax.set_visible(False)
                        fig.supxlabel(r"2$\theta$ (°)")
                        fig.supylabel("Intensity (a.u.)")
                        fig.legend(
                            handles=[
                                Line2D(
                                    [], [], color="red", label="Experimental"
                                ),
                                Line2D(
                                    [], [], color="black", label="Simulated"
                                ),
                            ],
                            loc="outside upper center",
                            ncols=2,
                        )
                        pdf.savefig(fig, dpi=160)
                if export_xy:
                    xy_dir = folder / "xy"
                    xy_dir.mkdir(exist_ok=True)
                    for path in staging.glob("*.xy"):
                        path.replace(xy_dir / path.name)
                (staging / report.name).replace(report)
            outputs[tag] = str(report)
        return outputs

    def plot_xy(
        self,
        xy_folder: str | Path,
        output_path: str | Path,
        xlim: tuple[float, float] = (1.5, 30.0),
        show: bool = True,
        save: bool = True,
    ) -> str:
        """Plot simulated XY files as continuous traces in one stacked figure.

        Args:
            xy_folder: Folder containing simulated .xy files.
            output_path: Path for the output image file.
            xlim: X-axis bounds as (min_2theta, max_2theta) in degrees.
                Defaults to `(1.5, 30.0)`.
            show: If `True`, display the plot in the active notebook/session.
                Defaults to `True`.
            save: If `True`, write the figure to `output_path`.
                Defaults to `True`.

        Returns:
            Output image path as a string.

        Notes:
            Each subplot is labeled with its CIF stem in the top-right corner.
        """
        xy_dir = Path(xy_folder)
        if not xy_dir.exists() or not xy_dir.is_dir():
            raise FileNotFoundError(f"XY folder not found: {xy_dir}")

        xy_files = sorted(xy_dir.glob("*.xy"))
        if not xy_files:
            raise FileNotFoundError(f"No .xy files found in: {xy_dir}")

        figure_width = 9.0
        figure_height_per_pattern = 1.8
        line_color = "black"
        line_width = 0.9
        dpi = 300

        nrows = len(xy_files)
        figure_height = max(2.0, figure_height_per_pattern * nrows)
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=1,
            figsize=(figure_width, figure_height),
            sharex=True,
        )

        axes_list = [axes] if nrows == 1 else list(axes)

        for ax, xy_file in zip(axes_list, xy_files, strict=True):
            x_vals, y_vals = self._read_simulated_profile(xy_file)
            ax.plot(
                x_vals,
                y_vals,
                color=line_color,
                linewidth=line_width,
            )
            y_max = float(np.max(y_vals)) if y_vals.size else 1.0
            ax.set_ylim(0.0, y_max * 1.1)
            ax.text(
                0.98,
                0.88,
                xy_file.stem,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.6, "edgecolor": "none"},
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="x", labelbottom=True)
            ax.tick_params(axis="both", labelsize=11)

        axes_list[-1].set_xlim(*xlim)
        axes_list[-1].set_xlabel(r"2$\theta$ (°)", fontsize=14)
        fig.supylabel("Intensity (a.u.)", fontsize=14)
        fig.tight_layout(rect=(0.07, 0.03, 1.0, 1.0), h_pad=1.1)

        output = Path(output_path)
        if save:
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(output), dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

        return str(output)

    def extract_peaks(
        self,
        cof_name: str,
        mode: str = "both",
        xy_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        max_peaks: int = 100,
        min_relative_intensity: float = 1.0,
        print_peaks: bool = False,
        save_csv: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Extract simulated PXRD peak tables for selected stacking mode(s).

        Zero-intensity baseline points are excluded before filtering and ranking.
        For each simulated structure, intensities are normalized relative to the
        strongest reflection in the complete simulated pattern. Reflections below
        ``min_relative_intensity`` are discarded, the remaining reflections are ranked
        by relative intensity, and up to ``max_peaks`` entries are retained.

        When ``save_csv=True``, one structure-specific ``<structure>_all.csv`` file is
        written to the mode-specific peak folder.

        Args:
            cof_name: COF name used for default path construction.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
                Defaults to ``"both"``.
            xy_folder: Optional root folder containing simulated XY mode folders.
                Defaults to the stage-5 PXRD XY root.
            output_folder: Optional root folder for peak CSV files. Defaults to the
                stage-5 PXRD peak root.
            max_peaks: Maximum number of simulated reflections retained per structure.
                Defaults to ``100``.
            min_relative_intensity: Minimum relative intensity threshold in percent.
                Defaults to ``1.0``.
            print_peaks: Whether to print the extracted peak tables. Defaults to
                ``False``.
            save_csv: Whether to write structure-specific ``_all.csv`` files. Defaults
                to ``True``.

        Returns:
            Mapping from stacking mode to a DataFrame containing ``structure``,
            ``rank``, ``two_theta_deg``, and ``relative_intensity``.

        Raises:
            FileNotFoundError: If a required simulated XY folder is missing or empty.
        """
        modes = self._resolve_modes(mode)
        default_xy_root = Path(f"{cof_name}/5_{cof_name}_analysis/pxrd_xy")
        default_output_root = Path(
            f"{cof_name}/5_{cof_name}_analysis/pxrd_peaks"
        )

        outputs: dict[str, pd.DataFrame] = {}
        for selected_mode in modes:
            xy_root = default_xy_root if xy_folder is None else Path(xy_folder)
            output_root = (
                default_output_root
                if output_folder is None
                else Path(output_folder)
            )
            xy_dir = xy_root / selected_mode
            target_output = output_root / selected_mode

            outputs[selected_mode] = self._extract_peaks_from_folder(
                xy_dir=xy_dir,
                target_output=target_output,
                max_peaks=max_peaks,
                min_relative_intensity=min_relative_intensity,
                print_peaks=print_peaks,
                save_csv=save_csv,
            )

        return outputs

    def _extract_peaks_from_folder(
        self,
        xy_dir: Path,
        target_output: Path,
        max_peaks: int,
        min_relative_intensity: float,
        print_peaks: bool,
        save_csv: bool,
    ) -> pd.DataFrame:
        """Extract and optionally save normalized peak tables for one XY folder."""
        if not xy_dir.exists() or not xy_dir.is_dir():
            raise FileNotFoundError(f"XY folder not found: {xy_dir}")

        xy_files = sorted(xy_dir.glob("*.xy"))
        if not xy_files:
            raise FileNotFoundError(f"No .xy files found in: {xy_dir}")

        rows: list[dict[str, object]] = []
        for xy_file in xy_files:
            two_theta, intensity = self._read_reflections(xy_file)
            max_intensity = float(np.max(intensity)) if intensity.size else 0.0
            if max_intensity > 0.0:
                rel_intensity = (intensity / max_intensity) * 100.0
            else:
                rel_intensity = np.zeros_like(intensity, dtype=float)

            data = np.column_stack((two_theta, rel_intensity))
            data = data[data[:, 1] >= float(min_relative_intensity)]
            data = data[np.argsort(data[:, 1])[::-1]]
            if max_peaks > 0:
                data = data[:max_peaks]

            for rank, (theta, rel) in enumerate(data, start=1):
                rows.append(
                    {
                        "structure": xy_file.stem,
                        "rank": rank,
                        "two_theta_deg": float(theta),
                        "relative_intensity": float(rel),
                    }
                )

        df = pd.DataFrame(
            rows,
            columns=[
                "structure",
                "rank",
                "two_theta_deg",
                "relative_intensity",
            ],
        )

        if print_peaks:
            for structure, group in df.groupby("structure", sort=False):
                print(f"Structure: {structure}")
                print(group.to_string(index=False))
                print()

        if save_csv:
            target_output.mkdir(parents=True, exist_ok=True)
            for structure, structure_df in df.groupby("structure", sort=False):
                structure_df.to_csv(
                    target_output / f"{structure}_all.csv", index=False
                )

        return df

    def _fit_exp_peak(
        self,
        x_exp: np.ndarray,
        y_exp: np.ndarray,
        peak_range: tuple[float, float],
    ) -> float:
        """Fit a single pseudo-Voigt feature on a linear background; return its centre in degrees."""
        lower, upper = self._validate_peak_range(peak_range)
        x_exp = np.asarray(x_exp, dtype=float)
        y_exp = np.asarray(y_exp, dtype=float)
        mask = (
            (x_exp >= lower)
            & (x_exp <= upper)
            & np.isfinite(x_exp)
            & np.isfinite(y_exp)
        )
        x_local = x_exp[mask]
        y_local = y_exp[mask]
        if np.unique(x_local).size < 6:
            raise ValueError(
                "peak_range must contain at least six distinct finite experimental angles."
            )

        order = np.argsort(x_local)
        x_local = x_local[order]
        y_local = y_local[order]
        local_min = float(np.min(y_local))
        local_max = float(np.max(y_local))
        intensity_span = local_max - local_min
        if intensity_span <= 0.0:
            raise ValueError(
                "Experimental data in peak_range must vary in intensity."
            )

        peak_index = int(np.argmax(y_local))
        interval = upper - lower
        slope = float((y_local[-1] - y_local[0]) / (x_local[-1] - x_local[0]))
        baseline = float(y_local[0] - slope * x_local[0])
        peak_background = slope * x_local[peak_index] + baseline
        initial = (
            max(
                float(y_local[peak_index] - peak_background),
                intensity_span / 10.0,
            ),
            float(x_local[peak_index]),
            interval / 6.0,
            0.5,
            slope,
            baseline,
        )
        lower_bounds = (0.0, lower, interval / 1000.0, 0.0, -np.inf, -np.inf)
        upper_bounds = (
            10.0 * intensity_span,
            upper,
            interval,
            1.0,
            np.inf,
            np.inf,
        )
        try:
            params, _ = curve_fit(
                self._pseudo_voigt_with_baseline,
                x_local,
                y_local,
                p0=initial,
                bounds=(lower_bounds, upper_bounds),
                maxfev=10_000,
            )
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(
                f"Could not fit an experimental peak in range {peak_range}."
            ) from error

        return float(params[1])

    @staticmethod
    def _input_cifs(folder: Path) -> list[Path]:
        """Discover a flat batch without interpreting structure names."""
        files = sorted(
            p
            for p in folder.glob("*")
            if p.is_file() and p.suffix.lower() == ".cif"
        )
        if len({p.stem for p in files}) != len(files):
            raise ValueError(f"Duplicate structure names in {folder}.")
        if not files:
            raise FileNotFoundError(f"No .cif files found in: {folder}")
        return files

    def suggest_peak_regions(
        self,
        *,
        n_basal_regions: int | None = None,
        refine_ild: bool = False,
        exp_xy_file: str | Path | None = None,
        input_folder: str | Path = "input",
        show: bool = True,
        preview_file: str | Path | None = None,
    ) -> dict[int, _Region]:
        """Preview numbered experimental windows and propose indexed families.

        Find experimental features once and keep windows with the same
        family in every CIF in input_folder. Each CIF is independently
        indexed. n_basal_regions limits the basal windows in ascending 2θ
        order (None keeps all). Stacking windows are additional and only
        considered when refine_ild=True. Without one, ILD remains fixed.

        Detection uses 0.04° Gaussian smoothing, a 3° opening background
        and a prominence of at least four noise sigmas and 1% of the local
        segment's maximum feature height. Windows extend one full width at
        half prominence on each side (at least 0.4°), bounded by the data
        and adjacent features. Require a simulated line reaching 1% of the
        maximum in the measured range and at least two-thirds of the window
        intensity from hk0 or, with refine_ild=True, 00l. These empirical
        rules propose correspondences only. Broad, overlapping or weak peaks
        can be missed. Review the preview before assigning any windows.

        Returns a mapping of region ID to (family, (lower, upper)) in degrees
        2θ, possibly empty. Edit in place: regions[2] = None excludes region 2;
        regions[1] = ("basal", (4.0, 5.5)) adds or replaces region 1. Pass the
        mapping to generate_corrected_cif() or peak_position_diagnostics().
        The preview shows all profiles and can optionally be saved to a new file.
        Assignment warnings appear directly in notebooks. Scripts receive
        native Python warnings.
        """
        if n_basal_regions is not None and (
            isinstance(n_basal_regions, bool)
            or not isinstance(n_basal_regions, Integral)
            or n_basal_regions < 1
        ):
            raise ValueError(
                "n_basal_regions must be a positive integer or None."
            )
        folder = Path(input_folder)
        cifs = self._input_cifs(folder)
        exp = self._resolve_exp_xy_file(exp_xy_file, folder)
        x, y = self._read_xy(exp)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        limits = self._two_theta_range
        measured = x[(x >= limits[0]) & (x <= limits[1])]
        if not measured.size:
            raise ValueError(
                "No finite measured data in the simulated angular range."
            )
        windows = _feature_windows(x, y, limits)
        calc = XRDCalculator(wavelength=self._wavelength)
        common = (float(measured.min()), float(measured.max()))
        profiles = {}
        assignments = {}
        for cif in cifs:
            structure = read_structure_sites(cif)
            pattern = self._simulate_pattern(calc, structure)
            q, intensity = np.asarray(pattern.x), np.asarray(pattern.y)
            floor = 0.01 * self._visible_y_max(q, intensity, common)
            visible = q[intensity >= floor]
            eligible = [
                (lo, hi)
                for lo, hi in windows
                if np.any((visible >= lo) & (visible <= hi))
            ]
            lines = (
                _indexed_regions(structure, eligible, calc) if eligible else []
            )
            classified = _classify_windows(
                eligible, lines, refine_ild=refine_ild
            )
            assignments[cif.name] = {
                window: family for family, window in classified.values()
            }
            if show or preview_file is not None:
                profiles[cif.stem] = self._continuous_xy(
                    np.column_stack((q, intensity))
                )

        suggestions: list[tuple[str, tuple[float, float]]] = []
        count = 0
        for window in sorted(windows):
            families = {
                name: matches.get(window)
                for name, matches in assignments.items()
            }
            kinds = set(families.values())
            if len(kinds) > 1:
                detail = ", ".join(
                    f"{name}: {kind or 'unassigned'}"
                    for name, kind in families.items()
                )
                _warn(
                    f"Incompatible reflection assignments at {window[0]:.3f}-{window[1]:.3f}° ({detail}). Window excluded.",
                )
                continue
            family = kinds.pop()
            if family is None:
                continue
            if family == "basal":
                if n_basal_regions is not None and count >= n_basal_regions:
                    continue
                count += 1
            suggestions.append((family, window))
        if n_basal_regions is not None and count < n_basal_regions:
            _warn(
                f"Requested {n_basal_regions} basal regions but found {count} common to all structures.",
            )
        if refine_ild and not any(f == "stacking" for f, _ in suggestions):
            _warn(
                "No common stacking region detected. ILD will remain unchanged unless you supply a valid manual stacking assignment.",
                notebook_message="No common stacking region detected. ILD will remain unchanged unless you assign a suitable region manually.",
            )
        if show or preview_file is not None:
            y = y - np.min(y)
            fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
            try:
                ax.plot(x, y, color="red", label="Experimental")
                for name, profile in profiles.items():
                    scaled = self._scale_simulated(
                        profile[:, 0],
                        profile[:, 1],
                        common,
                        self._visible_y_max(x, y, common),
                    )
                    ax.plot(
                        profile[:, 0],
                        scaled,
                        color="black" if len(profiles) == 1 else None,
                        linewidth=1,
                        label=name,
                    )
                for key, (family, (lo, hi)) in enumerate(suggestions, 1):
                    ax.axvspan(
                        lo,
                        hi,
                        color="tab:blue"
                        if family == "basal"
                        else "tab:orange",
                        alpha=0.18,
                    )
                    ax.text(
                        (lo + hi) / 2,
                        0.96,
                        f"{key}",
                        ha="center",
                        va="top",
                        transform=ax.get_xaxis_transform(),
                    )
                ax.set(
                    xlim=limits,
                    xlabel="2θ (°)",
                    ylabel="Intensity (a.u.)",
                    title="Suggested regions (blue: basal, orange: stacking)",
                )
                ax.legend()
                if preview_file is not None:
                    path = Path(preview_file)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as handle:
                        fig.savefig(handle, format=path.suffix.lstrip("."))
                if show:
                    plt.show()
            finally:
                plt.close(fig)
        return dict(enumerate(suggestions, 1))

    def _extract_peak_regions(
        self,
        cof_name: str | None,
        mode: str,
        peak_regions: list[tuple[float, float]] | Mapping[int, _Region],
        exp_xy_file: str | Path | None = None,
        input_folder: str | Path | None = None,
    ) -> None:
        """Fit raw centres once, index each starting CIF and retain tables for region plots."""
        self._peak_data_by_structure.clear()
        self._peak_scan = None
        self._peak_cifs.clear()
        self._peak_workflow = None
        families: dict[int, str] = {}
        if isinstance(peak_regions, Mapping):
            bounds = {}
            for region_id, value in peak_regions.items():
                if type(region_id) is not int or region_id <= 0:
                    raise ValueError("Region IDs must be positive integers.")
                if value is not None:
                    family, window = value
                    if family not in {"basal", "stacking"}:
                        raise ValueError(
                            "Region family must be basal or stacking."
                        )
                    bounds[region_id] = self._validate_peak_range(window)
                    families[region_id] = family
        else:
            bounds = {
                i: self._validate_peak_range(v)
                for i, v in enumerate(peak_regions, 1)
            }
        if isinstance(peak_regions, Mapping) and not bounds:
            raise ValueError(
                "No reviewed regions remain. Skip correction or supply manual windows."
            )
        ranges = list(bounds.values())
        if not ranges or any(lo <= 0 or hi >= 180 for lo, hi in ranges):
            raise ValueError(
                "Select peak regions strictly inside (0, 180) degrees."
            )
        if cof_name is None:
            folder = Path(input_folder or "input").resolve()
            root = folder
            analysis = folder.parent / "analysis"
            modes = [""]
            exp = self._resolve_exp_xy_file(exp_xy_file, folder).resolve()
        else:
            root = Path(cof_name).resolve()
            folder = (
                Path(input_folder)
                if input_folder
                else root / f"4_{root.name}_optimization"
            )
            analysis = root / f"5_{root.name}_analysis" / "pxrd_peaks"
            modes = self._resolve_modes(mode)
            exp = self._resolve_exp_xy_file(exp_xy_file).resolve()
        scan = (
            exp,
            _fingerprint(exp),
            self._wavelength,
            self._two_theta_range,
        )
        x, y = self._read_xy(exp)
        centres = [self._fit_exp_peak(x, y, bounds) for bounds in ranges]
        calc = XRDCalculator(wavelength=self._wavelength)
        data = {}
        inputs = {}
        for tag in modes:
            for cif in self._input_cifs(folder / tag):
                key = tag, cif.stem
                inputs[key] = (cif.resolve(), _fingerprint(cif))
                lines = _indexed_regions(
                    read_structure_sites(cif), ranges, calc
                )
                rows = []
                for (idx, (lo, hi)), centre in zip(
                    bounds.items(), centres, strict=True
                ):
                    rows.append((idx, lo, hi, "exp", centre, None, None))
                    rows.extend(
                        (idx, lo, hi, "sim", q, i, hkl)
                        for q, hkl, i in lines
                        if lo <= q <= hi
                    )
                data[key] = pd.DataFrame(
                    rows,
                    columns=[
                        "region",
                        "region_min",
                        "region_max",
                        "source",
                        "two_theta",
                        "intensity",
                        "hkl",
                    ],
                )
        self._peak_workflow = root
        self._peak_scan = scan
        self._peak_cifs = inputs
        self._peak_data_by_structure = data
        self._check_peak_inputs(exp)
        for (tag, stem), table in data.items():
            out = analysis / tag
            out.mkdir(parents=True, exist_ok=True)
            if families or cof_name is None:
                # Keep distinct reviewed assignments and protect existing tables.
                stamp_data = (
                    bounds,
                    families,
                    scan[1].hex(),
                    inputs[tag, stem][1].hex(),
                    self._wavelength,
                )
                token = hashlib.sha256(
                    json.dumps(stamp_data, sort_keys=True).encode()
                ).hexdigest()[:20]
                target = out / f"{stem}_regions_{token}.csv"
                csv_text = table.to_csv(index=False)
                if target.exists():
                    if sorted(
                        target.read_text(encoding="utf-8").splitlines()
                    ) != sorted(csv_text.splitlines()):
                        raise FileExistsError(
                            f"Incompatible existing region table: {target}"
                        )
                else:
                    with target.open(
                        "x", encoding="utf-8", newline=""
                    ) as handle:
                        handle.write(csv_text)
            else:
                table.to_csv(out / f"{stem}_regions.csv", index=False)

    def _check_peak_inputs(self, exp: Path | None = None) -> Path:
        """Reject stale measured centres, wavelength, range or indexed structures."""
        if self._peak_scan is None:
            raise ValueError(
                "Run peak_position_diagnostics() or generate_corrected_cif() first."
            )
        path, stamp, wavelength, limits = self._peak_scan
        if (
            (exp is not None and exp.resolve() != path)
            or not path.is_file()
            or _fingerprint(path) != stamp
            or wavelength != self._wavelength
            or limits != self._two_theta_range
        ):
            raise ValueError(
                "Experimental scan or diffraction settings changed; repeat the peak-position analysis."
            )
        for cif, digest in self._peak_cifs.values():
            if not cif.is_file() or _fingerprint(cif) != digest:
                raise ValueError(
                    f"Indexed source CIF changed: {cif}. Repeat the peak-position analysis."
                )
        return path

    def peak_position_diagnostics(
        self,
        cof_name: str | None = None,
        mode: str = "both",
        *,
        peak_regions: list[tuple[float, float]] | Mapping[int, _Region],
        exp_xy_file: str | Path | None = None,
        input_folder: str | Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit and compare assigned peak positions without generating corrected structures.

        Supply reviewed suggestions or manual windows in degrees 2θ. A
        numbered mapping retains its IDs and skips None entries. A list of
        windows needs no family labels for diagnostics. Without a COF name,
        read CIFs and a single scan from input/ and write tables in analysis/.
        With a COF name, use stage 4 or input_folder with mode subdirectories
        and the scan in experimental_pxrd/. exp_xy_file overrides discovery.
        On this instance,
        plot_sim_vs_exp(xlim="region[1]", ...) can then show a fitted region.

        Each offset is the intensity-weighted centroid of retained simulated reflections
        minus the fitted experimental centre, in degrees 2θ. Positive offsets
        indicate a higher simulated angle. Interlayer regions are included.

        Returns:
            A pair of DataFrames. The first contains one row per structure and
            region, with region bounds, peak positions, signed offset and
            reflection count. Unmatched regions retain their experimental centre
            and have a missing offset. The second gives each comparable region
            equal weight in the count, mean, minimum and maximum per structure.
            With zero comparable regions the three statistics are missing.

        Raises:
            ValueError: If there are no usable windows or a measured fit fails.
        """
        self._extract_peak_regions(
            cof_name, mode, peak_regions, exp_xy_file, input_folder
        )
        rows = []
        for (tag, structure), data in sorted(
            self._peak_data_by_structure.items()
        ):
            for region, group in data.groupby("region", sort=True):
                exp = group.loc[group["source"] == "exp"].iloc[0]
                sim = group.loc[group["source"] == "sim"]
                centroid = (
                    float(
                        np.average(sim["two_theta"], weights=sim["intensity"])
                    )
                    if not sim.empty
                    else np.nan
                )
                rows.append(
                    {
                        "mode": tag,
                        "structure": structure,
                        "region": region,
                        "region_min": exp["region_min"],
                        "region_max": exp["region_max"],
                        "experimental_two_theta_deg": exp["two_theta"],
                        "simulated_centroid_deg": centroid,
                        "delta_two_theta_deg": centroid - exp["two_theta"],
                        "n_reflections": len(sim),
                    }
                )
        regions = pd.DataFrame(rows)
        summary = (
            regions.groupby(["mode", "structure"])["delta_two_theta_deg"]
            .agg(
                n_comparable="count",
                mean_delta_deg="mean",
                min_delta_deg="min",
                max_delta_deg="max",
            )
            .reset_index()
        )
        if cof_name is None:
            return regions.drop(columns="mode"), summary.drop(columns="mode")
        return regions, summary

    def generate_corrected_cif(
        self,
        *,
        peak_regions: Mapping[int, _Region],
        model: str = "scale",
        input_folder: str | Path = "input",
        exp_xy_file: str | Path | None = None,
    ) -> pd.DataFrame:
        """Fit all identified input CIFs against a single experimental scan.

        Use an edited mapping from suggest_peak_regions(), or supply numbered
        ("basal" or "stacking", (lower, upper)) windows in degrees 2θ. None
        excludes a region. Omit a family to hold its dimension fixed. The
        scan in input_folder can be overridden by exp_xy_file. The CIFs must
        have explicit parent and layer identities. No original calculator
        metadata or energies are required. Check warnings for mixed-family
        assignments. A window missing its requested family stops correction.

        "scale" fits a common basal length factor and "angle" fits gamma at
        fixed basal lengths. "both" fits each model to the original CIF using
        the same measured centres and indexed groups. Either model can also
        vary the perpendicular repeat. Regional offsets have equal weight.

        Return one row per candidate with lattice lengths and ILD/ILS in Å,
        angles and RMSE in degrees, and warnings. The compact notebook display
        omits alpha, beta and the detailed warning text. Write CIFs to corrected/
        and detailed reports and comparisons to analysis/ beside input_folder.
        Existing candidates are protected. Relaxation is a separate step.

        Notebooks print shared warnings once per structure, even when the
        result is assigned. Scripts receive native warnings for each model.
        Detailed reports retain the original warnings for each candidate.
        """
        if model not in {"scale", "angle", "both"}:
            raise ValueError("model must be 'scale', 'angle' or 'both'.")
        if not isinstance(peak_regions, Mapping):
            raise TypeError(
                "Correction requires numbered basal or stacking peak regions."
            )
        folder = Path(input_folder).resolve()
        out = folder.parent / "corrected"
        analysis = folder.parent / "analysis"
        models = ("scale", "angle") if model == "both" else (model,)
        if len({folder, out.resolve(), analysis.resolve()}) != 3:
            raise ValueError(
                "Input, corrected and analysis folders must be distinct."
            )
        for source in self._input_cifs(folder):
            read_sites(source, required=True)
            for kind in models:
                name = f"{source.stem}_{kind}"
                for target in (
                    out / f"{name}.cif",
                    analysis / f"{name}.json",
                    analysis / f"{name}_original.pdf",
                    analysis / f"{name}_corrected.pdf",
                ):
                    if target.exists():
                        raise FileExistsError(
                            f"Existing correction output: {target}"
                        )
        _, summary = self.peak_position_diagnostics(
            peak_regions=peak_regions,
            exp_xy_file=exp_xy_file,
            input_folder=folder,
        )
        summaries = summary.set_index("structure").to_dict(orient="index")
        exp = self._check_peak_inputs()
        basal = [
            k
            for k, v in peak_regions.items()
            if v is not None and v[0] == "basal"
        ]
        stack = [
            k
            for k, v in peak_regions.items()
            if v is not None and v[0] == "stacking"
        ]
        keys = basal + stack
        calculator = XRDCalculator(wavelength=self._wavelength)
        rows = []
        pending: list[tuple[Path, Path]] = []
        notebook = utilities._in_notebook()
        with TemporaryDirectory() as tmp:
            for (tag, stem), peaks in self._peak_data_by_structure.items():
                cif, digest = self._peak_cifs[tag, stem]
                atoms = read_sites(cif, required=True)
                structure: Structure = AseAtomsAdaptor.get_structure(atoms)
                # Manual windows may include mixed families. Preserve every
                # indexed component, but flag a weak assignment and never fit
                # a requested family when it has no member in the window.
                notes = {}
                windows = {}
                for key in keys:
                    group = peaks.loc[
                        (peaks["region"] == key) & (peaks["source"] == "sim")
                    ]
                    family = "basal" if key in basal else "stacking"
                    if not any(
                        h[2] == 0 if family == "basal" else h[:2] == (0, 0)
                        for h in group["hkl"]
                    ):
                        _warn(
                            f"{stem} ({', '.join(models)}): Incompatible {family} assignment in region {key}.",
                            notebook_message=f"{stem}\n\n  {' and '.join(models).capitalize()}: Incompatible {family} assignment in region {key}.",
                        )
                        raise ValueError(
                            f"{cif.name}: No matching {family} reflections in region {key}. Review the selected regions."
                        )
                    windows[key] = (
                        float(group.iloc[0]["region_min"]),
                        float(group.iloc[0]["region_max"]),
                    )
                    assigned = _classify_windows(
                        [windows[key]],
                        group[["two_theta", "hkl", "intensity"]].itertuples(
                            index=False, name=None
                        ),
                        refine_ild=True,
                    )
                    if not assigned or assigned[1][0] != family:
                        detail = f"Region {key} does not meet the automatic {family} classification. Check the manual assignment."
                        notes[detail] = (
                            f"Region {key} fails automatic {family} classification. Check assignment."
                        )
                grouped: dict[tuple[str, float | None, str], list[str]] = {}
                try:
                    for candidate_model in models:
                        cell, report = _fit_cell(
                            structure,
                            peaks,
                            candidate_model,
                            basal,
                            stack,
                            calculator,
                        )
                        report["warnings"].extend(notes)
                        summaries_by_warning = notes.copy()
                        corrected = atoms.copy()
                        corrected.set_cell(cell, scale_atoms=True)
                        n = layer_count(atoms)
                        for label, obj in (
                            ("original", atoms),
                            ("corrected", corrected),
                        ):
                            lattice = obj.cell.array
                            report[label] = {
                                "cell": obj.cell.cellpar().tolist(),
                                "ild_A": abs(
                                    float(
                                        lattice[2] @ _basal_frame(lattice)[2]
                                    )
                                )
                                / n,
                                "ils_A": None,
                            }
                            if n <= 2:
                                try:
                                    report[label]["ils_A"] = stacking_metrics(
                                        obj
                                    )["ILS"]
                                except ValueError as exc:
                                    report["warnings"].append(
                                        f"{label} ILS unavailable: {exc}"
                                    )
                        if n > 2:
                            detail = "Detailed ILS is unavailable for more than two layers."
                            report["warnings"].append(detail)
                            summaries_by_warning[detail] = (
                                f"ILS unavailable for {n} layers."
                            )
                        factor = (
                            report["corrected"]["cell"][0]
                            / report["original"]["cell"][0]
                        )
                        advisory = (
                            _basal_warning(factor)
                            if candidate_model == "scale" and basal
                            else None
                        )
                        if advisory:
                            report["warnings"].append(advisory)
                            summaries_by_warning[advisory] = _basal_warning(
                                factor, compact=True
                            )
                        for message in dict.fromkeys(report["warnings"]):
                            short = summaries_by_warning.get(message, message)
                            if not notebook:
                                _warn(f"{stem} ({candidate_model}): {short}")
                                continue
                            # Match the original diagnostic, never just its rounded caption.
                            value = factor if message == advisory else None
                            text = message if message in notes else short
                            grouped.setdefault(
                                (message, value, text), []
                            ).append(candidate_model)
                        report.update(
                            model=candidate_model,
                            peak_position_summary=summaries[stem],
                            layers=n,
                            wavelength_A=calculator.wavelength,
                            basal_length_factor=factor,
                            experimental=str(exp),
                            source_cif=str(cif),
                            cif_sha256=digest.hex(),
                            experimental_sha256=_fingerprint(exp).hex(),
                            two_theta_range=self._two_theta_range,
                            windows=windows,
                        )
                        limits = [*self._two_theta_range]
                        for region in report["regions"]:
                            region["n_reflections"] = len(
                                region["reflections"]
                            )
                            lo, hi = report["windows"][region["region"]]
                            limits.extend((lo, hi))
                            for line in region["reflections"]:
                                q = line["corrected_deg"]
                                line["outside_original_window"] = (
                                    not lo <= q <= hi
                                )
                                limits.append(q)
                        plot_range = (min(limits), max(limits))
                        report["comparison_range_deg"] = plot_range
                        comparison = PXRD(
                            wavelength=self._wavelength,
                            two_theta_range=plot_range,
                        )
                        name = f"{stem}_{candidate_model}"
                        scratch = Path(tmp) / name
                        scratch.mkdir(parents=True)
                        candidate = scratch / (name + ".cif")
                        write_sites(candidate, corrected)
                        report["cif"] = str(out / candidate.name)
                        report["corrected_sha256"] = _fingerprint(
                            candidate
                        ).hex()
                        pending.append((candidate, out / candidate.name))
                        for title, plotted in (
                            ("original", structure),
                            (
                                "corrected",
                                read_structure_sites(candidate, p1=True),
                            ),
                        ):
                            pattern = comparison._simulate_pattern(
                                calculator, plotted
                            )
                            xy = scratch / f"{title}.xy"
                            comparison._continuous_xy(
                                np.column_stack((pattern.x, pattern.y)),
                                output_path=xy,
                            )
                            pdf = scratch / f"{name}_{title}.pdf"
                            comparison._plot_sim_vs_exp_files(
                                [(xy, pdf)],
                                exp,
                                plot_range,
                                show_color_legend=True,
                                show=False,
                                save=True,
                                announce=False,
                            )
                            report[title + "_plot"] = str(analysis / pdf.name)
                            pending.append((pdf, analysis / pdf.name))
                        metadata = scratch / (name + ".json")
                        report["report"] = str(analysis / metadata.name)
                        metadata.write_text(
                            json.dumps(report, indent=2, allow_nan=False),
                            encoding="utf-8",
                        )
                        pending.append((metadata, analysis / metadata.name))
                        a, b, c, alpha, beta, gamma = report["corrected"][
                            "cell"
                        ]
                        rows.append(
                            {
                                "structure": stem,
                                "model": candidate_model,
                                "a_A": a,
                                "b_A": b,
                                "c_A": c,
                                "alpha_deg": alpha,
                                "beta_deg": beta,
                                "gamma_deg": gamma,
                                "ILD_A": report["corrected"]["ild_A"],
                                "ILS_A": report["corrected"]["ils_A"],
                                "rmse_before_deg": report["rmse_before_deg"],
                                "rmse_after_deg": report["rmse_after_deg"],
                                "warnings": " ".join(report["warnings"]),
                            }
                        )
                finally:
                    # Keep earlier diagnostics visible if a later candidate fails.
                    if grouped:
                        lines = [
                            f"  {' and '.join(kinds).capitalize()}: {text}"
                            for (_, _, text), kinds in grouped.items()
                        ]
                        _warn("\n\n".join([stem, *lines]))
            self._check_peak_inputs(exp)
            for _, dest in pending:
                if dest.exists():
                    raise FileExistsError(
                        f"Existing correction output: {dest}"
                    )
            for src, dest in pending:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with src.open("rb") as inp, dest.open("xb") as handle:
                    shutil.copyfileobj(inp, handle)
        table = pd.DataFrame(rows)
        if notebook:
            return _NotebookTable(table, self._correction_summary)
        return table

    @staticmethod
    def _correction_summary(
        table: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Select the notebook columns while retaining the full result."""
        labels = {
            "structure": "Structure",
            "model": "Model",
            "a_A": "a (Å)",
            "b_A": "b (Å)",
            "c_A": "c (Å)",
            "gamma_deg": "\N{GREEK SMALL LETTER GAMMA} (°)",
            "ILD_A": "ILD (Å)",
            "ILS_A": "ILS (Å)",
            "rmse_before_deg": "RMSE before (°)",
            "rmse_after_deg": "RMSE after (°)",
        }
        summary = table[list(labels)].rename(columns=labels)
        decimals = dict.fromkeys(summary.columns[2:], 3)
        decimals[labels["gamma_deg"]] = 2
        return summary, decimals

    def plot_sim(
        self,
        cof_name: str,
        mode: str = "both",
        xy_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        xlim: tuple[float, float] | None = None,
        show: bool = True,
        save: bool = True,
        show_stacking_values: bool = True,
    ) -> list[str]:
        """Plot the continuous simulated PXRD profiles without experimental data.

        This simulation-only plotting utility generates one PDF per simulated structure
        and is useful when experimental PXRD data are unavailable. The normal
        simulated-versus-experimental workflow should use ``plot_sim_vs_exp()``.

        Args:
            cof_name: COF name used for default path construction.
            mode: Stacking mode selector: ``"incl"``, ``"serr"``, or ``"both"``.
                Defaults to ``"both"``.
            xy_folder: Optional root folder containing simulated XY files.
            output_folder: Optional root folder for generated PDFs.
            xlim: Optional plotted 2-theta interval. Defaults to ``(1.5, 30.0)``.
            show: Whether to display generated figures. Defaults to ``True``.
            save: Whether to save PDF figures. Defaults to ``True``.
            show_stacking_values: Whether to display analyzed ILD and ILS values when
                available. Defaults to ``True``.

        Returns:
            List of generated PDF paths.
        """
        modes = self._resolve_modes(mode)
        default_xy_root = Path(f"{cof_name}/5_{cof_name}_analysis/pxrd_xy")
        if output_folder is None:
            output_root = Path(
                f"{cof_name}/5_{cof_name}_analysis/pxrd_plots/simulated"
            )
        else:
            output_root = Path(output_folder)

        plot_xlim = (1.5, 30.0) if xlim is None else xlim
        sim_files: list[tuple[str, Path]] = []
        for selected_mode in modes:
            xy_root = default_xy_root if xy_folder is None else Path(xy_folder)
            xy_dir = xy_root / selected_mode
            if not xy_dir.exists() or not xy_dir.is_dir():
                raise FileNotFoundError(f"XY folder not found: {xy_dir}")
            mode_files = sorted(xy_dir.glob("*.xy"))
            if not mode_files:
                raise FileNotFoundError(
                    f"No simulated .xy files found in: {xy_dir}"
                )
            sim_files.extend((selected_mode, path) for path in mode_files)

        plot_files = [
            (
                sim_file,
                output_root / selected_mode / f"{sim_file.stem}.pdf",
            )
            for selected_mode, sim_file in sim_files
        ]
        stacking_by_file: dict[Path, tuple[float, float]] = {}
        if show_stacking_values:
            for selected_mode, sim_file in sim_files:
                values = self._load_stacking_values(
                    analysis_root=Path(cof_name) / f"5_{cof_name}_analysis",
                    mode=selected_mode,
                    structure_filename=f"{sim_file.stem}.cif",
                )
                if values is not None:
                    stacking_by_file[sim_file] = values
        return self._plot_sim_files(
            plot_files=plot_files,
            xlim=plot_xlim,
            show=show,
            save=save,
            stacking_by_file=stacking_by_file,
        )

    def _plot_sim_files(
        self,
        plot_files: list[tuple[Path, Path]],
        xlim: tuple[float, float],
        show: bool,
        save: bool,
        stacking_by_file: dict[Path, tuple[float, float]] | None = None,
    ) -> list[str]:
        """Plot explicit simulated files with optional layer annotations."""
        stacking_by_file = {} if stacking_by_file is None else stacking_by_file
        figure_width = 15.0
        figure_height = 5.0
        dpi = 500
        outputs: list[str] = []

        for sim_file, output_path in plot_files:
            x_sim, y_sim = self._read_simulated_profile(sim_file)
            sim_shifted = y_sim - np.nanmin(y_sim)
            y_max = self._visible_y_max(x_sim, sim_shifted, xlim)

            fig, ax = plt.subplots(figsize=(figure_width, figure_height))
            ax.plot(
                x_sim,
                sim_shifted,
                color="black",
                linewidth=1.5,
                alpha=0.9,
            )

            handles: list[Line2D] = []
            stacking_values = stacking_by_file.get(sim_file)
            if stacking_values is not None:
                ild, ils = stacking_values
                handles.extend(
                    [
                        Line2D(
                            [],
                            [],
                            color="none",
                            label=f"ILD = {ild:.2f} Å",
                        ),
                        Line2D(
                            [],
                            [],
                            color="none",
                            label=f"ILS = {ils:.2f} Å",
                        ),
                    ]
                )
            if handles:
                ax.legend(
                    handles=handles,
                    loc="upper right",
                    fontsize=11,
                    frameon=False,
                    handletextpad=0.4,
                    borderaxespad=0.2,
                )

            ax.set_ylim(0.0, y_max * 1.15 if y_max > 0 else 1.0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_yticks([])
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(*xlim)
            ax.set_xlabel(r"2$\theta$ (°)", fontsize=14)
            ax.set_ylabel("Intensity (a.u.)", fontsize=14)
            ax.tick_params(axis="both", labelsize=11)
            fig.tight_layout()

            if save:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(str(output_path), dpi=dpi, bbox_inches="tight")
            if show:
                plt.show()
            plt.close(fig)
            outputs.append(str(output_path))
            print(f"Plotted simulated PXRD pattern for {sim_file.stem}.cif")

        return outputs

    def _load_stacking_values(
        self,
        analysis_root: Path,
        mode: str,
        structure_filename: str,
    ) -> tuple[float, float] | None:
        """Return analyzed ILD/ILS values for one plotted structure, if present."""
        csv_path = analysis_root / "final_structures.csv"
        if not csv_path.is_file():
            return None
        try:
            analysis = pd.read_csv(csv_path)
        except (OSError, pd.errors.ParserError):
            return None
        required = {"Stacking", "filename", "ILD", "ILS"}
        if not required.issubset(analysis.columns):
            return None
        matches = analysis[
            (analysis["Stacking"].fillna("") == mode)
            & (analysis["filename"] == structure_filename)
        ]
        if matches.empty:
            return None
        row = matches.iloc[0]
        try:
            ild = float(row["ILD"])
            ils = float(row["ILS"])
        except (TypeError, ValueError):
            return None
        if not np.isfinite(ild) or not np.isfinite(ils):
            return None
        return ild, ils

    def plot_sim_vs_exp(
        self,
        cof_name: str | None = None,
        mode: str = "both",
        exp_xy_file: str | Path | None = None,
        simulated_xy_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        xlim: tuple[float, float] | str | None = None,
        show_color_legend: bool = True,
        show_stacking_values: bool = True,
        show: bool = True,
        save: bool = True,
        *,
        input_folder: str | Path | None = None,
    ) -> list[str]:
        """Compare experimental PXRD data with each simulated structure.

        Both patterns are plotted as continuous XY profiles. Simulated intensities
        are rescaled within the displayed 2-theta window for visual comparison.

        If peak-region data have previously been generated with
        ``peak_position_diagnostics()`` or ``generate_corrected_cif()``, fitted experimental peak positions can be displayed
        as dashed indicators. ``xlim="region[N]"`` can also be used to focus the plot
        on one stored peak region.

        Without a COF name, simulate all CIFs in input_folder (default input/)
        and compare with the single scan in input/. Save distinguishable
        XY profiles and PDFs under analysis/ next to the folder. Set save=False
        to inspect results without writing files. With a COF name, compare
        existing simulated profiles from the standard workflow.

        Args:
            cof_name: Name for the standard stage-5 workflow, or None for flat inputs.
            input_folder: Standalone CIF folder, e.g. "corrected" or "optimized".
            mode: Stacking mode selector. Defaults to ``"both"``.
            exp_xy_file: Optional experimental ``.xy`` file. With stored assignments,
                the original scan is reused. Otherwise, omission requires exactly one
                ``.xy`` file in input/ (standalone) or experimental_pxrd/ (standard).
            simulated_xy_folder: Optional simulated XY folder override.
            output_folder: Override the analysis location. Only standard plots use mode subfolders.
            xlim: Plotted 2-theta interval, or ``"region[N]"`` to display a previously
                extracted peak region with 5% padding. Defaults to ``(1.5, 30.0)``.
            show_color_legend: Whether to display experimental/simulated legend entries.
                Defaults to ``True``.
            show_stacking_values: Whether to display analyzed ILD and ILS values when
                available. Defaults to ``True``.
            show: Whether to display generated figures. Defaults to ``True``.
            save: Whether to save PDF figures. Defaults to ``True``.

        Returns:
            List of generated PDF paths, one for each simulated structure.

        Raises:
            FileNotFoundError: If required experimental or simulated data are missing.
            ValueError: If ``mode``, a region selector, or stored
                peak-region state is invalid.
        """
        mode_lower = mode.lower()
        if mode_lower not in {"incl", "serr", "both"}:
            raise ValueError("mode must be 'incl', 'serr', or 'both'.")
        if cof_name is not None and input_folder is not None:
            raise ValueError(
                "input_folder is for standalone CIF comparison. Omit cof_name."
            )
        if (
            cof_name is not None
            and self._peak_data_by_structure
            and self._peak_workflow != Path(cof_name).resolve()
        ):
            raise ValueError(
                "Stored peak-region data belongs to a different COF or structure source. Run peak_position_diagnostics() or generate_corrected_cif() for this workflow."
            )

        region_selector: int | None = None
        if xlim is None:
            xlim = (
                (1.5, 30.0) if cof_name is not None else self._two_theta_range
            )
        elif isinstance(xlim, str):
            region_match = re.fullmatch(r"region\[(\d+)\]", xlim)
            if region_match is None:
                raise ValueError(
                    "xlim region selector must use the form 'region[N]'."
                )
            if not self._peak_data_by_structure:
                raise ValueError(
                    "No peak-region data available. Run peak_position_diagnostics() or generate_corrected_cif() first."
                )
            region_selector = int(region_match.group(1))

        suffix = (
            f"_region{region_selector}" if region_selector is not None else ""
        )
        plot_range = self._two_theta_range if isinstance(xlim, str) else xlim
        if cof_name is None:
            if simulated_xy_folder is not None:
                raise ValueError(
                    "Use cof_name with simulated_xy_folder, or input_folder for standalone CIFs."
                )
            folder = Path(input_folder or "input")
            analysis = folder.parent / "analysis"
            out = (
                Path(output_folder) if output_folder is not None else analysis
            )
            stage = "original" if folder.name == "input" else folder.name
            scan_dir = (
                folder.parent / "input"
                if stage in {"corrected", "optimized"}
                else folder
            )
            use_regions = self._peak_workflow == folder.resolve()
            exp_path = (
                self._check_peak_inputs(
                    Path(exp_xy_file) if exp_xy_file is not None else None
                )
                if use_regions
                else self._resolve_exp_xy_file(exp_xy_file, scan_dir)
            )
            with TemporaryDirectory() as tmp:
                scratch = Path(tmp)
                self.produce_xy(folder, scratch)
                plots = []
                tables = {}
                values_by_file = {}
                for xy in sorted(scratch.glob("*.xy")):
                    prefix = f"{stage}_{xy.stem}"
                    pdf = out / f"{prefix}{suffix}.pdf"
                    if save and pdf.exists():
                        raise FileExistsError(
                            f"Existing comparison: {pdf}. Use save=False to display only."
                        )
                    profile = out / f"{prefix}.xy"
                    if (
                        save
                        and profile.exists()
                        and profile.read_bytes() != xy.read_bytes()
                    ):
                        raise FileExistsError(
                            f"Incompatible existing XY profile: {profile}"
                        )
                    plots.append((xy, pdf))
                    if (
                        use_regions
                        and ("", xy.stem) in self._peak_data_by_structure
                    ):
                        tables[xy] = self._peak_data_by_structure["", xy.stem]
                    if show_stacking_values and stage == "optimized":
                        values = self._load_stacking_values(
                            analysis, "", f"{xy.stem}.cif"
                        )
                        if values is not None:
                            values_by_file[xy] = values
                results = self._plot_sim_vs_exp_files(
                    plots,
                    exp_path,
                    plot_range,
                    show_color_legend,
                    show,
                    save,
                    region_selector=region_selector,
                    region_data=tables,
                    stacking_by_file=values_by_file,
                )
                if save:
                    for xy, _ in plots:
                        profile = out / f"{stage}_{xy.name}"
                        if not profile.exists():
                            with profile.open("xb") as handle:
                                handle.write(xy.read_bytes())
                return results

        if self._peak_data_by_structure:
            exp_path = self._check_peak_inputs(
                Path(exp_xy_file) if exp_xy_file is not None else None
            )
        else:
            exp_path = self._resolve_exp_xy_file(exp_xy_file)

        sim_files: list[Path] = []
        if simulated_xy_folder is None:
            sim_root = Path(f"{cof_name}/5_{cof_name}_analysis/pxrd_xy")
            if mode_lower == "both":
                sim_dirs = [sim_root / "serr", sim_root / "incl"]
            else:
                sim_dirs = [sim_root / mode_lower]
        else:
            sim_root = Path(simulated_xy_folder)
            if mode_lower == "both":
                direct_files = (
                    sorted(sim_root.glob("*.xy")) if sim_root.is_dir() else []
                )
                if direct_files:
                    sim_files = direct_files
                    sim_dirs = []
                else:
                    sim_dirs = [sim_root / "serr", sim_root / "incl"]
            else:
                sim_dirs = [sim_root]

        if not sim_files:
            for sim_dir in sim_dirs:
                if not sim_dir.exists() or not sim_dir.is_dir():
                    raise FileNotFoundError(
                        f"Simulated XY folder not found: {sim_dir}"
                    )
                mode_files = sorted(sim_dir.glob("*.xy"))
                if not mode_files:
                    raise FileNotFoundError(
                        f"No simulated .xy files found in: {sim_dir}"
                    )
                sim_files.extend(mode_files)

        output_root = (
            Path(output_folder)
            if output_folder is not None
            else Path(cof_name) / f"5_{cof_name}_analysis" / "pxrd_plots"
        )
        plot_files = []
        region_data = {}
        mode_by_file = {}
        for sim_file in sim_files:
            tag = mode_lower if mode_lower != "both" else sim_file.parent.name
            if tag not in {"serr", "incl"}:
                tag = sim_file.stem.rsplit("_", 1)[-1]
                if tag not in {"serr", "incl"}:
                    raise ValueError(
                        "Ambiguous flat XY folder for mode='both'. Supply mode subfolders or select a single mode."
                    )
            mode_by_file[sim_file] = tag
            destination = output_root / tag
            plot_files.append(
                (sim_file, destination / f"{sim_file.stem}{suffix}.pdf")
            )
            key = (tag, sim_file.stem)
            if key in self._peak_data_by_structure:
                region_data[sim_file] = self._peak_data_by_structure[key]
        stacking_by_file: dict[Path, tuple[float, float]] = {}
        if show_stacking_values:
            for sim_file in sim_files:
                values = self._load_stacking_values(
                    analysis_root=Path(cof_name) / f"5_{cof_name}_analysis",
                    mode=mode_by_file[sim_file],
                    structure_filename=f"{sim_file.stem}.cif",
                )
                if values is not None:
                    stacking_by_file[sim_file] = values
        return self._plot_sim_vs_exp_files(
            plot_files=plot_files,
            exp_path=exp_path,
            xlim=plot_range,
            region_selector=region_selector,
            region_data=region_data,
            show_color_legend=show_color_legend,
            show=show,
            save=save,
            stacking_by_file=stacking_by_file,
        )

    def _plot_sim_vs_exp_files(
        self,
        plot_files: list[tuple[Path, Path]],
        exp_path: Path,
        xlim: tuple[float, float],
        show_color_legend: bool,
        show: bool,
        save: bool,
        region_selector: int | None = None,
        region_data: dict[Path, pd.DataFrame] | None = None,
        stacking_by_file: dict[Path, tuple[float, float]] | None = None,
        *,
        announce: bool = True,
    ) -> list[str]:
        """Compare explicit simulated files with a shared experimental profile."""
        stacking_by_file = {} if stacking_by_file is None else stacking_by_file
        x_exp, exp_shifted = self._experimental_profile(exp_path)
        figure_width = 15.0
        figure_height = 5.0
        dpi = 500
        outputs: list[str] = []

        for sim_file, output_path in plot_files:
            structure_peak_data = (
                region_data.get(sim_file) if region_data is not None else None
            )
            if region_selector is not None:
                if structure_peak_data is None:
                    raise ValueError(
                        f"No peak-region data available for structure "
                        f"'{sim_file.stem}'. Run peak_position_diagnostics() or generate_corrected_cif() first."
                    )
                selected_region = structure_peak_data[
                    structure_peak_data["region"] == region_selector
                ]
                if selected_region.empty:
                    raise ValueError(
                        f"Region {region_selector} does not exist for "
                        f"structure '{sim_file.stem}'."
                    )
                x_min = float(selected_region["region_min"].min())
                x_max = float(selected_region["region_max"].max())
                padding = 0.05 * (x_max - x_min)
                plot_xlim = (x_min - padding, x_max + padding)
            else:
                plot_xlim = xlim
            x_sim, y_sim = self._read_simulated_profile(sim_file)

            exp_max = self._visible_y_max(x_exp, exp_shifted, plot_xlim)
            y_sim_scaled = self._scale_simulated(
                x_sim, y_sim, plot_xlim, exp_max
            )
            fig, ax = plt.subplots(figsize=(figure_width, figure_height))

            ax.plot(
                x_exp,
                exp_shifted,
                color="red",
                linewidth=1.6,
                alpha=0.95,
            )
            ax.plot(
                x_sim,
                y_sim_scaled,
                color="black",
                linewidth=1.5,
                alpha=0.9,
            )

            if structure_peak_data is not None:
                exp_peaks = structure_peak_data[
                    structure_peak_data["source"] == "exp"
                ]
                for _, peak in exp_peaks.iterrows():
                    exp_centre = float(peak["two_theta"])
                    if not (plot_xlim[0] <= exp_centre <= plot_xlim[1]):
                        continue
                    exp_index = int(np.argmin(np.abs(x_exp - exp_centre)))
                    exp_intensity = float(exp_shifted[exp_index])
                    ax.vlines(
                        exp_centre,
                        0.0,
                        exp_intensity,
                        color="red",
                        linestyle="--",
                        linewidth=1.0,
                        alpha=0.8,
                    )

            handles: list[Line2D] = []
            if show_color_legend:
                handles.extend(
                    [
                        Line2D([], [], color="red", label="Experimental"),
                        Line2D([], [], color="black", label="Simulated"),
                    ]
                )
            stacking_values = stacking_by_file.get(sim_file)
            if stacking_values is not None:
                ild, ils = stacking_values
                handles.extend(
                    [
                        Line2D(
                            [],
                            [],
                            color="none",
                            label=f"ILD = {ild:.2f} Å",
                        ),
                        Line2D(
                            [],
                            [],
                            color="none",
                            label=f"ILS = {ils:.2f} Å",
                        ),
                    ]
                )
            if handles:
                ax.legend(
                    handles=handles,
                    loc="upper right",
                    fontsize=11,
                    frameon=False,
                    handletextpad=0.4,
                    borderaxespad=0.2,
                )

            y_max = max(
                self._visible_y_max(x_exp, exp_shifted, plot_xlim),
                self._visible_y_max(x_sim, y_sim_scaled, plot_xlim),
            )
            ax.set_ylim(0.0, y_max * 1.15 if y_max > 0 else 1.0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_yticks([])
            ax.tick_params(axis="y", length=0)

            ax.set_xlim(*plot_xlim)
            ax.set_xlabel(r"2$\theta$ (°)", fontsize=14)
            ax.set_ylabel("Intensity (a.u.)", fontsize=14)
            ax.tick_params(axis="both", labelsize=11)
            fig.tight_layout()

            if save:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(str(output_path), dpi=dpi, bbox_inches="tight")
            if show:
                plt.show()
            plt.close(fig)
            outputs.append(str(output_path))
            if announce:
                print(
                    "Plotted simulated and experimental PXRD pattern for "
                    f"{sim_file.stem}.cif"
                )

        return outputs


class PXRD3D:
    """Simulate and plot PXRD patterns for optimized 3D COF frameworks.

    The class reuses the PXRD simulation, peak extraction, and plotting routines
    without layer-stacking modes or in-plane scaling. Default input CIFs are
    read from ``{cof_name}/2_{cof_name}_optimization``. Simulated patterns, peak
    tables, and plots are written under ``{cof_name}/3_{cof_name}_analysis``.
    """

    def __init__(
        self,
        wavelength: str = "CuKa",
        two_theta_range: tuple[float, float] = (1.5, 30.0),
    ) -> None:
        """Initialize PXRD simulation settings.

        Args:
            wavelength: X-ray wavelength preset accepted by ``XRDCalculator``.
                Defaults to ``"CuKa"``.
            two_theta_range: Simulated and default plotted 2-theta range in
                degrees. Defaults to ``(1.5, 30.0)``.
        """
        self._pxrd = PXRD(
            wavelength=wavelength,
            two_theta_range=two_theta_range,
        )
        self._two_theta_range = two_theta_range

    @staticmethod
    def _analysis_root(cof_name: str) -> Path:
        """Return the default analysis folder for a 3D framework."""
        return Path(cof_name) / f"3_{cof_name}_analysis"

    @staticmethod
    def _xy_files(xy_dir: Path) -> list[Path]:
        """Return the simulated XY files in one folder, requiring at least one."""
        if not xy_dir.exists() or not xy_dir.is_dir():
            raise FileNotFoundError(f"XY folder not found: {xy_dir}")
        xy_files = sorted(xy_dir.glob("*.xy"))
        if not xy_files:
            raise FileNotFoundError(
                f"No simulated .xy files found in: {xy_dir}"
            )
        return xy_files

    def run(
        self,
        cof_name: str,
        input_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        *,
        export_hkl: bool = False,
        max_reflections: int = 10,
    ) -> str:
        """Export continuous two-column PXRD patterns for optimized 3D frameworks.

        Each file uses the same zero baseline and exact reflections as
        :meth:`PXRD.produce_xy`.

        Args:
            cof_name: COF name used for default path construction.
            input_folder: Optional folder containing CIF structures. Defaults
                to ``{cof_name}/2_{cof_name}_optimization``.
            output_folder: Optional folder for simulated XY patterns. Defaults
                to ``{cof_name}/3_{cof_name}_analysis/pxrd_xy``.
            export_hkl: Write a two-row ``<stem>_hkl.csv`` beside each XY file.
            max_reflections: Positive number of strongest reflections to include
                when exporting Miller indices. Defaults to ten.

        Returns:
            Path to the folder containing the generated ``.xy`` files.

        Raises:
            FileNotFoundError: If the input folder is missing or has no CIFs.
        """
        cif_dir = (
            Path(input_folder)
            if input_folder is not None
            else Path(cof_name) / f"2_{cof_name}_optimization"
        )
        xy_dir = (
            Path(output_folder)
            if output_folder is not None
            else self._analysis_root(cof_name) / "pxrd_xy"
        )
        return self._pxrd.produce_xy(
            cif_dir,
            xy_dir,
            export_hkl=export_hkl,
            max_reflections=max_reflections,
        )

    def extract_peaks(
        self,
        cof_name: str,
        xy_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        max_peaks: int = 100,
        min_relative_intensity: float = 1.0,
        print_peaks: bool = False,
        save_csv: bool = True,
    ) -> pd.DataFrame:
        """Extract normalized reflection tables for simulated 3D frameworks.

        Intensities are normalized against each complete simulated pattern,
        filtered by relative intensity, and ranked from strongest to weakest.
        When saving is enabled, each structure gets one ``<structure>_all.csv``.

        Args:
            cof_name: COF name used for default path construction.
            xy_folder: Optional folder of simulated XY patterns. Defaults to
                ``{cof_name}/3_{cof_name}_analysis/pxrd_xy``.
            output_folder: Optional folder for peak CSV files. Defaults to
                ``{cof_name}/3_{cof_name}_analysis/pxrd_peaks``.
            max_peaks: Maximum reflections retained per structure. Values
                less than or equal to zero retain all reflections. Defaults
                to ``100``.
            min_relative_intensity: Minimum relative intensity in percent.
                Defaults to ``1.0``.
            print_peaks: Whether to print each structure's table. Defaults
                to ``False``.
            save_csv: Whether to write the CSV files. Defaults to ``True``.

        Returns:
            DataFrame with columns ``structure``, ``rank``, ``two_theta_deg``,
            and ``relative_intensity`` for all simulated structures.

        Raises:
            FileNotFoundError: If the XY folder is missing or empty.
        """
        xy_dir = (
            Path(xy_folder)
            if xy_folder is not None
            else self._analysis_root(cof_name) / "pxrd_xy"
        )
        target_output = (
            Path(output_folder)
            if output_folder is not None
            else self._analysis_root(cof_name) / "pxrd_peaks"
        )
        return self._pxrd._extract_peaks_from_folder(
            xy_dir=xy_dir,
            target_output=target_output,
            max_peaks=max_peaks,
            min_relative_intensity=min_relative_intensity,
            print_peaks=print_peaks,
            save_csv=save_csv,
        )

    def plot_sim(
        self,
        cof_name: str,
        xy_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        xlim: tuple[float, float] | None = None,
        show: bool = True,
        save: bool = True,
    ) -> list[str]:
        """Plot one continuous simulated PXRD profile per 3D framework.

        Args:
            cof_name: COF name used for default path construction.
            xy_folder: Optional folder of simulated XY patterns. Defaults to
                ``{cof_name}/3_{cof_name}_analysis/pxrd_xy``.
            output_folder: Optional folder for structure-specific PDFs.
                Defaults to ``{cof_name}/3_{cof_name}_analysis/pxrd_plots/simulated``.
            xlim: Optional plotted 2-theta interval in degrees. Defaults to
                the range configured when constructing ``PXRD3D``.
            show: Whether to display figures. Defaults to ``True``.
            save: Whether to save PDF files. Defaults to ``True``.

        Returns:
            List of structure-specific PDF paths. Paths are returned even
            when ``save=False``.

        Raises:
            FileNotFoundError: If the XY folder is missing or empty.
        """
        xy_dir = (
            Path(xy_folder)
            if xy_folder is not None
            else self._analysis_root(cof_name) / "pxrd_xy"
        )
        output_root = (
            Path(output_folder)
            if output_folder is not None
            else self._analysis_root(cof_name) / "pxrd_plots" / "simulated"
        )
        plot_files = [
            (sim_file, output_root / f"{sim_file.stem}.pdf")
            for sim_file in self._xy_files(xy_dir)
        ]
        return self._pxrd._plot_sim_files(
            plot_files=plot_files,
            xlim=self._two_theta_range if xlim is None else xlim,
            show=show,
            save=save,
        )

    def plot_sim_vs_exp(
        self,
        cof_name: str,
        exp_xy_file: str | Path | None = None,
        simulated_xy_folder: str | Path | None = None,
        output_folder: str | Path | None = None,
        xlim: tuple[float, float] | None = None,
        show_color_legend: bool = True,
        show: bool = True,
        save: bool = True,
    ) -> list[str]:
        """Compare experimental PXRD data with each simulated 3D framework.

        Both patterns are plotted as continuous XY profiles. Simulated intensities
        are rescaled within the visible range for comparison.

        Args:
            cof_name: COF name used for default path construction.
            exp_xy_file: Optional experimental XY file. If omitted, exactly
                one XY file must exist in ``experimental_pxrd/``.
            simulated_xy_folder: Optional folder of simulated XY patterns.
                Defaults to ``{cof_name}/3_{cof_name}_analysis/pxrd_xy``.
            output_folder: Optional folder for structure-specific PDFs.
                Defaults to ``{cof_name}/3_{cof_name}_analysis/pxrd_plots``.
            xlim: Optional plotted 2-theta interval in degrees. Defaults to
                the range configured when constructing ``PXRD3D``.
            show_color_legend: Whether to display the experimental and
                simulated legend entries. Defaults to ``True``.
            show: Whether to display figures. Defaults to ``True``.
            save: Whether to save PDF files. Defaults to ``True``.

        Returns:
            List of structure-specific comparison PDF paths. Paths are
            returned even when ``save=False``.

        Raises:
            FileNotFoundError: If experimental or simulated data are missing.
            ValueError: If automatic experimental-file discovery finds
                multiple files.
        """
        exp_path = self._pxrd._resolve_exp_xy_file(exp_xy_file)
        xy_dir = (
            Path(simulated_xy_folder)
            if simulated_xy_folder is not None
            else self._analysis_root(cof_name) / "pxrd_xy"
        )
        output_root = (
            Path(output_folder)
            if output_folder is not None
            else self._analysis_root(cof_name) / "pxrd_plots"
        )
        plot_files = [
            (sim_file, output_root / f"{sim_file.stem}.pdf")
            for sim_file in self._xy_files(xy_dir)
        ]
        return self._pxrd._plot_sim_vs_exp_files(
            plot_files=plot_files,
            exp_path=exp_path,
            xlim=self._two_theta_range if xlim is None else xlim,
            show_color_legend=show_color_legend,
            show=show,
            save=save,
        )
